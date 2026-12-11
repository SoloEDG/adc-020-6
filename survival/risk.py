"""Dynamic risk-set competing-risks likelihood with exact tied-event groups.

Every event instant is scored as one observation whose probability is the sum
over *all* legal orderings of the tied event group.  A subject is eligible at
instant ``t`` iff ``entry < t <= exit``.  Therefore:

* a subject enrolled at ``t`` is not yet eligible at ``t`` (eligibility starts
  strictly after entry);
* an administrative censor at ``t`` is still in the risk set while the events
  at ``t`` are scored and leaves only afterwards (``exit == t`` is eligible);
* a subject whose event happened at an earlier instant has ``exit < t`` and is
  no longer eligible.

The hazard weight of subject ``r`` for cause ``c`` is
``a_r^c = weight_r * exp(beta_c . x_r)`` and the total removal weight is
``h_r = sum_c a_r^c``.  For an event group ``E`` at time ``t`` the probability
of observing exactly that tied group is

    P = sum_{pi in Perm(E)} prod_{k=1..|E|}
            n_{pi(k)} / (W - sum_{l<k} h_{pi(l)})

with ``n_j = a_j^{cause_j}`` and ``W = sum_{r in R(t)} h_r``.  This is the
Plackett-Luce/discrete-time partial likelihood; it depends on all eligible
subjects, including subjects owned by other institutions, through ``W`` only.
"""

from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Sequence, Tuple

# ---------------------------------------------------------------------------
# subjects and state


@dataclass(frozen=True)
class RiskSubject:
    id: str
    entry: float
    exit: float
    cause: int
    features: Tuple[float, ...]
    weight: float = 1.0
    institution: str = ""

    def __post_init__(self):
        object.__setattr__(self, "features", tuple(float(v) for v in self.features))
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("identity required")
        if type(self.cause) is not int or self.cause < 0:
            raise ValueError("cause must be a non-negative int")
        if not (math.isfinite(self.entry) and math.isfinite(self.exit)):
            raise ValueError("finite times required")
        if not 0 <= self.entry < self.exit:
            raise ValueError("observation bounds")
        if not self.features or any(not math.isfinite(v) for v in self.features):
            raise ValueError("finite fixed feature vector required")
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("positive finite weight required")


@dataclass(frozen=True)
class RiskState:
    """Relative-risk coefficients ``beta[cause][feature]`` plus optimiser state."""

    beta: Tuple[Tuple[float, ...], ...]
    velocity: Tuple[Tuple[float, ...], ...]
    step: int = 0

    def __post_init__(self):
        object.__setattr__(self, "beta", tuple(tuple(float(v) for v in row) for row in self.beta))
        object.__setattr__(self, "velocity", tuple(tuple(float(v) for v in row) for row in self.velocity))
        if not self.beta or not self.beta[0]:
            raise ValueError("state shape")
        if len(self.beta) != len(self.velocity):
            raise ValueError("state shape")
        k = len(self.beta[0])
        if any(len(r) != k for r in self.beta + self.velocity):
            raise ValueError("state shape")
        if type(self.step) is not int or self.step < 0:
            raise ValueError("step")
        if any(not math.isfinite(v) for row in self.beta + self.velocity for v in row):
            raise ValueError("finite state")

    @property
    def causes(self) -> int:
        return len(self.beta)

    @property
    def features(self) -> int:
        return len(self.beta[0])

    @property
    def fingerprint(self) -> str:
        raw = json.dumps([self.beta, self.velocity, self.step], separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()


# ---------------------------------------------------------------------------
# eligibility, grouping and local ("institution") aggregates


def eligible(subjects: Iterable[RiskSubject], t: float) -> Tuple[RiskSubject, ...]:
    """Risk set at event instant ``t`` (entry < t <= exit)."""
    return tuple(s for s in subjects if s.entry < t <= s.exit)


def event_groups(subjects: Sequence[RiskSubject]) -> Tuple[Tuple[float, Tuple[str, ...]], ...]:
    by_time: Dict[float, list] = {}
    for s in subjects:
        if s.cause > 0:
            by_time.setdefault(s.exit, []).append(s.id)
    return tuple((t, tuple(sorted(by_time[t]))) for t in sorted(by_time))


def eligible_digest(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def hazard_terms(subject: RiskSubject, beta: Sequence[Sequence[float]]) -> Tuple[Tuple[float, ...], float]:
    """Return ``(a^1..a^K, h)`` for one subject."""
    x = subject.features
    w = subject.weight
    terms = []
    for row in beta:
        if len(row) != len(x):
            raise ValueError("feature dimension mismatch")
        eta = 0.0
        for b, v in zip(row, x):
            eta += b * v
        terms.append(w * math.exp(eta))
    h = 0.0
    for v in terms:
        h += v
    if not math.isfinite(h) or h <= 0:
        raise ValueError("unrepresentable relative risk")
    return tuple(terms), h


def local_aggregate(
    subjects: Sequence[RiskSubject],
    beta: Sequence[Sequence[float]],
    times: Sequence[float],
) -> Dict[float, dict]:
    """Feature-side quantities a single institution can compute by itself.

    Only aggregate scalars/vectors leave the institution.  Event subjects are
    described by public scalars ``(cause, n, h)``; their feature vectors never
    leave.  Event membership per instant is public: it is exactly the set of
    subjects whose recorded exit instant is ``t`` with a positive cause.

    Cost is ``O(n log n + |times| * mean risk-set size)``: subjects are sorted
    by exit and ``entry`` so the risk set at each instant is a range scan; the
    ``weight * exp(beta . x)`` terms are computed once per subject and reused.
    """
    j = len(beta)
    p = len(beta[0])
    by_exit = sorted(subjects, key=lambda s: s.exit)
    exits = [s.exit for s in by_exit]
    # Precompute each subject's relative-risk terms once (features etc. fixed).
    cache = {}
    for s in subjects:
        cache[s.id] = hazard_terms(s, beta)
    out: Dict[float, dict] = {}
    for t in times:
        # eligibility is entry < t <= exit: scan every subject whose exit is
        # at or after t (sorted by exit so the tail is contiguous) and keep
        # those already enrolled strictly before t.
        at_risk = [s for s in by_exit[bisect_left(exits, t):] if s.entry < t]
        risk_ids = [s.id for s in at_risk]
        W = 0.0
        events = []
        for s in at_risk:
            a, h = cache[s.id]
            W += h
            if s.cause > 0 and s.exit == t:
                events.append(dict(id=s.id, institution=s.institution, cause=s.cause,
                                   n=a[s.cause - 1], h=h, eligible=True))
        # Non-event at-risk subjects enter the update only through ``W`` (their
        # removal weight and feature mass are handled by the coordinator's C
        # coefficient and the institution's own round-2 slice), so no feature
        # vectors or per-subject products leave the institution.
        out[t] = dict(time=t, W=W, events=tuple(events), risk_ids=tuple(risk_ids),
                      risk_digest=eligible_digest(risk_ids), risk_size=len(risk_ids))
    return out


def risk_set_digests(subjects, times) -> Dict[float, dict]:
    """Independent eligibility audit from a raw cohort.

    Returns ``{t: {"digest", "size", "ids"}}`` where the digest is over the
    sorted ids of subjects with ``entry < t <= exit``.  This is the check a
    separate audit role can run against a public timeline (ids and times only,
    never features); it is what makes "every eligible subject, no others" a
    verifiable claim rather than a promise.
    """
    out = {}
    for t in times:
        ids = tuple(sorted(s.id for s in subjects if s.entry < t <= s.exit))
        out[t] = dict(digest=eligible_digest(ids), size=len(ids), ids=ids)
    return out


# ---------------------------------------------------------------------------
# exact tied-group DP and its analytic gradient


def _subset_sums(h: Sequence[float]) -> list:
    d = len(h)
    sums = [0.0] * (1 << d)
    for mask in range(1, 1 << d):
        low = mask & -mask
        j = low.bit_length() - 1
        sums[mask] = sums[mask ^ low] + h[j]
    return sums


def group_dp(W: float, n: Sequence[float], h: Sequence[float]) -> dict:
    """Exact tied-group probability and its sensitivity coefficients.

    For the partial likelihood of the tied group with event-cause weights
    ``n_i`` and total removal weights ``h_i`` against a global risk denominator
    ``W``:

    * ``K_i = dlogP/dh_i``     (expected sum of ``1/D`` over denominators that
      still contain ``h_i``, i.e. after the other removals),
    * ``C   = -dlogP/dW``      (expected sum of ``1/D`` over all denominators),
    * ``dlogP/dn_i = 1``       (one numerator factor per ordering).

    Coefficients are ``O(d^2 2^d)``.  With a single event this reduces to
    ``P = n/W``, ``K = 0``, ``C = 1/W``.
    """
    d = len(n)
    W = float(W)
    n = [float(v) for v in n]
    h = [float(v) for v in h]
    if d == 0:
        raise ValueError("empty event group")
    if d > 20:
        raise ValueError("tied group too large for exact enumeration")
    if any(not math.isfinite(v) or v <= 0 for v in n + h):
        raise ValueError("unrepresentable tied event weight")
    for i in range(d):
        if n[i] > h[i]:
            raise ValueError("cause weight exceeds removal weight")
    H = _subset_sums(h)
    size = 1 << d
    f = [0.0] * size
    f[0] = 1.0
    for mask in range(1, size):
        s = 0.0
        mm = mask
        while mm:
            bit = mm & -mm
            j = bit.bit_length() - 1
            prev = mask ^ bit
            D = W - H[prev]
            if not math.isfinite(D) or D <= 0:
                raise ValueError("degenerate risk denominator")
            s += f[prev] * (n[j] / D)
            mm ^= bit
        f[mask] = s
    P = f[-1]
    if not math.isfinite(P) or P <= 0:
        raise ValueError("degenerate group probability")
    # Cont[mask] = total continuation weight of the remaining events, and
    # S[mask] = that same weight times the sum of 1/D over the steps of the
    # continuation.  These give both C and the per-event coefficients.
    Cont = [0.0] * size
    S = [0.0] * size
    Cont[-1] = 1.0
    for mask in range(size - 2, -1, -1):
        rem = (size - 1) ^ mask
        total = 0.0
        acc = 0.0
        mm = rem
        while mm:
            bit = mm & -mm
            j = bit.bit_length() - 1
            nxt = mask | bit
            D = W - H[mask]
            coef = n[j] / D
            total += coef * Cont[nxt]
            acc += coef * (Cont[nxt] / D + S[nxt])
            mm ^= bit
        Cont[mask] = total
        S[mask] = acc
    # logP = log(sum over orderings of prod n/D); every ordering carries the
    # sum of 1/D over its own steps, so C = S[empty] / P.
    C = S[0] / P
    # E_j = expected sum of 1/D over the denominators *after* j is removed,
    # weighted by the probability of reaching j.  It is the sensitivity of
    # log P to h_j (h_j lowers those denominators, raising P).
    E = [0.0] * d
    for j in range(d):
        bit = 1 << j
        free = (size - 1) ^ bit
        acc = 0.0
        sub = free
        while True:
            D = W - H[sub]
            if D > 0:
                acc += f[sub] * (n[j] / D) * S[sub | bit]
            if sub == 0:
                break
            sub = (sub - 1) & free
        E[j] = acc / P
    return dict(P=P, E=E, Cg=C)


def group_terms(W: float, events: Sequence[Mapping]) -> dict:
    """Tied-group probability and the coefficients the update needs.

    ``events`` entries need ``id``, ``n`` and ``h``.  Returns
    ``probability``, ``C_non_event`` (= -dlogP/dW, shared by every non-event
    risk-set member) and ``E`` (event id -> dlogP/dh_i, no longer needed by
    the optimizer but kept for diagnostics).  Cost is ``O(2^d d)``.
    """
    events = tuple(events)
    if not events:
        raise ValueError("empty event group")
    n = [float(e["n"]) for e in events]
    h = [float(e["h"]) for e in events]
    dp = group_dp(W, n, h)
    E = {e["id"]: dp["E"][i] for i, e in enumerate(events)}
    return dict(probability=dp["P"], C_non_event=dp["Cg"], E=E)


# ---------------------------------------------------------------------------
# independent high-precision reference (brute force over all legal orders)


def _decimals(subject: RiskSubject, beta) -> Tuple[Tuple, object]:
    from decimal import Decimal
    a = []
    for row in beta:
        eta = sum(Decimal(str(b)) * Decimal(str(x)) for b, x in zip(row, subject.features))
        a.append(Decimal(str(subject.weight)) * eta.exp())
    return tuple(a), sum(a)


def group_reference(W, events, beta, causes: int, prec: int = 80) -> dict:
    """Brute-force Decimal reference over every legal event order.

    ``events`` entries: ``id``, ``cause``, ``features``, ``weight``.  This is
    the independent high-precision oracle: it enumerates all ``d!`` legal
    orders literally, with no DP, memoisation or shared code path with
    :func:`group_dp`.

    Returns ``probability`` and the two coefficients used by the update:

    * ``C_float = -d log P / d W``  (denominators over the whole risk set),
    * ``E_float[i] = d log P / d h_i`` (denominators that still contain h_i).
    """
    from decimal import Decimal, localcontext
    from itertools import permutations

    with localcontext() as ctx:
        ctx.prec = prec
        terms = {}
        H = Decimal(0)
        order = []
        for r in events:
            sub = RiskSubject(r["id"], 0.0, 1.0, int(r["cause"]),
                              tuple(r["features"]), float(r.get("weight", 1.0)))
            a, h = _decimals(sub, beta)
            terms[r["id"]] = (a, h)
            H += h
            order.append(r["id"])
        P = Decimal(0)
        C = Decimal(0)
        E = {i: Decimal(0) for i in order}
        for perm in permutations(order):
            term = Decimal(1)
            removed = Decimal(0)
            dens = []
            for i in perm:
                den = W - removed
                dens.append(den)
                term *= terms[i][0][events[order.index(i)]["cause"] - 1] / den
                removed += terms[i][1]
            P += term
            C += term * sum((Decimal(1) / x for x in dens), Decimal(0))
            for pos, i in enumerate(perm):
                # h_i lowers every denominator in which it still appears.
                # Once i is removed it disappears, so only the denominators
                # of the steps after i's own carry h_i.
                E[i] += term * sum((Decimal(1) / x for x in dens[pos + 1:]), Decimal(0))
        C = C / P
        E = {k: v / P for k, v in E.items()}
        return dict(probability=P, C=C, E=E,
                    P_float=float(P), C_float=float(C),
                    E_float={k: float(v) for k, v in E.items()})
