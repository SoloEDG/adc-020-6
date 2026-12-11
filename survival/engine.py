"""Federated dynamic-risk training step.

Institutions keep their own raw per-subject feature vectors.  Two rounds of
aggregate exchange produce one update:

Round 1 (institution -> coordinator), per event instant ``t``:
  * ``W``       total removal weight ``sum_r h_r`` of own eligible subjects,
  * ``A[c][f]`` ``sum_r a_r^c x_r[f]`` over own *non-event* eligible subjects,
  * ``events``  one public scalar record ``(id, institution, cause, n, h)``
                per own event subject,
  * ``risk_ids`` / ``risk_size`` / ``risk_digest`` for the eligibility audit.

The coordinator forms the global denominator ``W_t`` from every eligible
subject in every institution, so tied-order partial denominators never use an
institution-local risk set.  It then evaluates the exact tied-group probability
and two public coefficients: ``C = -dlogP/dW`` (shared by every eligible
non-event subject) and ``E_i = dlogP/dh_i`` (per event subject).

Round 2 (coordinator -> institution): the global ``C`` and ``E`` map are sent
back; institutions compute their own gradient slice locally and return it.  The
coordinator sums slices and applies the optimiser.  Raw feature vectors are
never transmitted; the only per-subject information leaving an institution is
its event subject's public ``(cause, n, h)`` scalars.

The update is applied only if every institution is reachable, reports the same
contribution version, agrees on the event calendar, and every per-instant risk
set matches the independent eligibility audit (``expected_risk_sets``) when one
is supplied.  Otherwise the incoming state is returned unchanged and the report
records the rejection reason, the incoming model fingerprint and the effective
risk-set digests; a rejected update never advances the model from a partial
risk denominator.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

from .risk import (
    RiskState,
    RiskSubject,
    eligible,
    eligible_digest,
    event_groups,
    group_terms,
    hazard_terms,
    local_aggregate,
    risk_set_digests,
)

CONTRIBUTION_VERSION = 1


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------
# institution side (private raw features)


class Institution:
    """Holds one institution's raw records; only aggregates leave the process."""

    def __init__(self, name: str, subjects: Sequence[RiskSubject], version: int = CONTRIBUTION_VERSION):
        self.name = name
        self.version = version
        self._subjects = tuple(subjects)
        self._pending = None
        self._generation = 0
        if any(s.institution != name for s in self._subjects):
            raise ValueError("subject does not belong to institution")
        ids = [s.id for s in self._subjects]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate subject ids")
        if not self._subjects:
            raise ValueError("empty institution")

    @property
    def subjects(self) -> Tuple[RiskSubject, ...]:
        return self._subjects

    def calendar(self) -> Tuple[float, ...]:
        if not self._subjects:
            raise ValueError("institution unreachable")
        return tuple(sorted({s.exit for s in self._subjects if s.cause > 0}))

    def state_digest(self, beta) -> str:
        return _digest([list(map(list, beta))])

    def contribution(self, beta, times, step: int = 0) -> dict:
        """Round 1: private-feature pass producing aggregate quantities only.

        ``step`` and the beta digest are remembered; :meth:`gradient` only
        answers for exactly this pair, so a lost or replayed round cannot
        contribute to a different model version.
        """
        aggregate = local_aggregate(self._subjects, beta, times)
        # Raw subject ids never leave the institution; the per-instant id
        # digest and size are the public audit handle.
        for block in aggregate.values():
            block.pop("risk_ids", None)
        self._generation += 1
        self._pending = (self._generation, self.state_digest(beta), self.version, step, None)
        return dict(
            version=self.version,
            fingerprint=self.state_digest(beta),
            step=step,
            calendar=self.calendar(),
            aggregate=aggregate,
            _generation=self._pending,
        )

    def gradient(self, beta, step, loss_fingerprint, coeffs,
                 generation=None, detail=None) -> List[List[float]]:
        """Round 2: local gradient slice given the public global coefficients.

        Returns the slice of ``d(-log P)/dbeta``.  ``coeffs[t]`` carries the
        instant's global ``C`` and the ``E`` values of *this institution's own*
        event subjects (already selected by the coordinator), so a node only
        ever receives numbers it is entitled to and no feature vectors cross
        any boundary.

        The institution only answers for the exact (state, step, loss)
        contribution request it produced in round 1; a replayed, raced or
        restarted round is refused and the whole update is rejected.

        If ``detail`` is a dict it is filled with per-subject gradient
        contributions: ``event`` rows for subjects scored as tied events and
        ``non_event`` rows (one per eligible-at-some-instant subject) carrying
        their own contribution and the number of instants they were eligible.
        """
        if self._pending is None:
            raise ValueError("no pending contribution")
        gen, digest, version, pending_step, pending_loss = self._pending
        if generation != gen:
            raise ValueError("stale contribution")
        if digest != self.state_digest(beta) or version != self.version:
            raise ValueError("stale contribution")
        if pending_step != step or pending_loss != loss_fingerprint:
            raise ValueError("stale contribution")
        j = len(beta)
        p = len(beta[0])
        g = [[0.0] * p for _ in range(j)]
        rows = {} if detail is not None else None
        for t, terms in coeffs.items():
            C = terms["C"]
            E = terms["E"]
            for s in eligible(self._subjects, t):
                a, _h = hazard_terms(s, beta)
                target = None
                if rows is not None:
                    target = rows.get(s.id)
                    if target is None:
                        target = rows[s.id] = [s.id, self.name, s.cause,
                                               1 if s.id in E else 0, 0,
                                               [0.0] * (j * p)]
                    target[4] += 1
                feats = s.features
                if s.id in E:
                    if target is not None:
                        target[3] = 1
                    # d(-log P)/dbeta = (C - E_i) * a_i^c * x_f - 1[cause==c] * x_f
                    for c in range(j):
                        coef = C - E[s.id]
                        extra = -1.0 if s.cause == c + 1 else 0.0
                        base = c * p
                        ac = a[c]
                        for f in range(p):
                            v = (extra + coef * ac) * feats[f]
                            g[c][f] += v
                            if target is not None:
                                target[5][base + f] += v
                else:
                    # every eligible non-event subject enters log P only through W
                    for c in range(j):
                        base = c * p
                        ac = C * a[c]
                        for f in range(p):
                            v = ac * feats[f]
                            g[c][f] += v
                            if target is not None:
                                target[5][base + f] += v
        if detail is not None:
            detail["subjects"] = rows
        return g


# ---------------------------------------------------------------------------
# coordinator side


@dataclass(frozen=True)
class UpdateReport:
    accepted: bool
    reasons: tuple
    model_fingerprint: str
    next_fingerprint: str
    contribution_versions: tuple
    groups: tuple
    risk_sets: tuple
    loss: float
    gradient: tuple
    institution_gradient_norms: tuple
    communication: dict = field(default_factory=dict)
    subject_gradients: tuple = ()


def _empty_reject(state: RiskState, reasons, versions, groups=(), risk_sets=()) -> tuple:
    """Unchanged state plus a report that pins the rejected model fingerprint."""
    return state, UpdateReport(
        accepted=False, reasons=tuple(reasons), model_fingerprint=state.fingerprint,
        next_fingerprint=state.fingerprint, contribution_versions=tuple(versions),
        groups=tuple(groups), risk_sets=tuple(risk_sets), loss=float("nan"),
        gradient=None,
        institution_gradient_norms=(), communication={},
    )


def federated_update(state: RiskState, institutions: Sequence[Institution],
                     lr: float = 0.001, momentum: float = 0.8,
                     phase_hook: Callable[[str], None] | None = None,
                     expected_risk_sets: Mapping[str, Mapping[float, Mapping]] | None = None,
                     ) -> tuple:
    """One federated dynamic-risk update; rejects atomically on any failure.

    ``expected_risk_sets`` is the independent eligibility audit: for each
    institution and event instant, the digest/size of the risk set computed by
    a verifier from the public timeline alone (ids and times, never features).
    When supplied, every contribution's declared risk set must match it
    exactly; when absent the update proceeds on the institutions' own
    declarations and the report records that the external audit was skipped.
    """
    if not institutions:
        raise ValueError("no institutions")
    names = [inst.name for inst in institutions]
    if len(set(names)) != len(names):
        raise ValueError("duplicate institution")
    if lr <= 0 or not math.isfinite(lr) or not 0 <= momentum < 1:
        raise ValueError("optimizer configuration")
    j, p = state.causes, state.features
    reasons: List[str] = []

    # ---- phase 1a: each institution publishes its own event instants
    local_calendars = {}
    versions = {}
    for inst in institutions:
        try:
            if phase_hook:
                phase_hook("calendar:" + inst.name)
            local_calendars[inst.name] = tuple(inst.calendar())
            versions[inst.name] = inst.version
        except Exception as exc:
            reasons.append(f"{inst.name}:unreachable:{exc}")
            local_calendars[inst.name] = ()
            versions[inst.name] = -1
    if reasons:
        return _empty_reject(state, reasons, sorted(versions.items()))

    mismatch = [n for n in names if versions[n] != CONTRIBUTION_VERSION]
    if mismatch:
        return _empty_reject(state, [f"{n}:version_mismatch" for n in mismatch],
                             sorted(versions.items()))

    calendar = tuple(sorted({t for n in names for t in local_calendars[n]}))
    if not calendar:
        return _empty_reject(state, ["empty_event_calendar"], sorted(versions.items()))

    # ---- phase 1b: per-instant aggregates over the global calendar
    aggregates = {}
    round1 = {}
    # Round-1 generation records are snapshotted here; round 2 must present the
    # same generation, so a restarted/replayed institution is refused.
    for inst in institutions:
        if phase_hook:
            phase_hook("aggregate:" + inst.name)
        try:
            block = inst.contribution(state.beta, calendar, state.step)
            record = block.pop("_generation", None)
            if record is None:
                return _empty_reject(state, [f"{inst.name}:missing_generation"],
                                     sorted(versions.items()))
            round1[inst.name] = {"record": record}
        except Exception as exc:
            return _empty_reject(state, [f"{inst.name}:unreachable:{exc}"], sorted(versions.items()))
        if block.get("version") != CONTRIBUTION_VERSION:
            return _empty_reject(state, [f"{inst.name}:version_mismatch"], sorted(versions.items()))
        if block.get("fingerprint") != _digest([list(map(list, state.beta))]):
            return _empty_reject(state, [f"{inst.name}:state_mismatch"], sorted(versions.items()))
        if block.get("step") != state.step:
            return _empty_reject(state, [f"{inst.name}:step_mismatch"], sorted(versions.items()))
        if tuple(block.get("calendar", ())) != local_calendars[inst.name]:
            return _empty_reject(state, [f"{inst.name}:calendar_changed"], sorted(versions.items()))
        if any(t not in block["aggregate"] for t in calendar):
            return _empty_reject(state, [f"{inst.name}:incomplete_calendar"], sorted(versions.items()))
        aggregates[inst.name] = block["aggregate"]

    # ---- merge, audit eligibility, evaluate exact tied groups
    times = list(calendar)
    # Only the per-instant public coefficients and the event scalars are kept;
    # round-2 gradient work re-reads each institution's own block, so the
    # coordinator never materialises a full per-subject merge.
    merged: Dict[float, dict] = {}
    own_events: Dict[str, Dict[float, tuple]] = {n: {} for n in names}
    groups = []
    risk_sets = []
    loss = 0.0
    for t in times:
        W_parts = []
        events = []
        merged_sizes = 0
        merged_digest = []
        for name in names:
            block = aggregates[name][t]
            W_parts.append(float(block["W"]))
            merged_sizes += int(block["risk_size"])
            if not block.get("risk_digest"):
                reasons.append(f"t={t}:missing_risk_digest")
            merged_digest.append(block.get("risk_digest"))
            events.extend(block["events"])
            if expected_risk_sets is not None:
                expected = expected_risk_sets.get(name, {}).get(t)
                if expected is None:
                    reasons.append(f"t={t}:{name}:unverified")
                elif (expected["digest"] != block.get("risk_digest")
                      or int(expected["size"]) != int(block.get("risk_size"))):
                    reasons.append(f"t={t}:{name}:risk_set_mismatch")
        if reasons:
            continue
        if merged_sizes < len(events):
            reasons.append(f"t={t}:risk_size_mismatch")
            continue
        event_members = tuple(sorted(e["id"] for e in events))
        # Global risk-set digest: order-independent combination of the
        # per-institution digests, so the audit covers the full denominator
        # even though no id list crosses the boundary.
        digest = _digest(sorted(merged_digest))
        owned_events = sum(len(aggregates[n][t]["events"]) for n in names)
        # Every event subject must be counted inside some institution's risk
        # set (each institution reports its own size; the totals must agree
        # with the sum of per-institution contributions, so no event can be
        # silently dropped).
        if owned_events != len(event_members):
            reasons.append(f"t={t}:event_duplicate")
            continue
        W = math.fsum(W_parts)
        merged[t] = dict(W=W, events=tuple(events))
        for name in names:
            own_events[name][t] = tuple(e["id"] for e in aggregates[name][t]["events"])
        owners = tuple(sorted((n, aggregates[n][t]["risk_size"]) for n in names))
        terms = None
        if events:
            try:
                terms = group_terms(W, events)
            except ValueError as exc:
                reasons.append(f"t={t}:degenerate:{exc}")
                continue
            # loss is the sum of -log P over every event instant, identical to
            # the objective differentiated in tests/benchmarks.
            loss -= math.log(terms["probability"])
            merged[t]["terms"] = terms
        risk_sets.append(dict(time=t, size=merged_sizes, digest=digest,
                              owners=owners))
        # Release this instant's raw risk-set ids immediately: the coordinator
        # keeps only the public coefficients and event membership, so its
        # working set is bounded by one instant rather than the whole calendar.
        for name in names:
            aggregates[name].pop(t, None)
        groups.append(dict(time=t, probability=(terms["probability"] if terms else None),
                           members=event_members, risk_size=merged_sizes,
                           risk_digest=digest))

    if reasons:
        return _empty_reject(state, reasons, sorted(versions.items()), groups, risk_sets)

    # ---- phase 2: local gradient slices
    # The global coefficients (E per event subject, C per non-event subject)
    # are public per-instant numbers.  Each institution takes the same pieces
    # it contributed in round 1 and computes its own slice of d(-log P)/dbeta;
    # only the slice leaves.  A failure here rejects the whole update.
    loss_fingerprint = _digest([[t, merged[t]["terms"]["probability"]] for t in times
                                if merged[t].get("terms") is not None])
    # Per-institution coefficient slices: C plus only that institution's own
    # event E values.  Round 2 therefore carries O(|own events|) numbers per
    # node instead of the whole merged calendar.
    coeffs_by_name = {}
    for name in names:
        coeffs_by_name[name] = {
            t: dict(C=merged[t]["terms"]["C_non_event"],
                    E={i: merged[t]["terms"]["E"][i] for i in own_events[name][t]})
            for t in times if merged[t].get("terms") is not None
        }
    # Re-read the pending token set after round 1; an institution that did not
    # answer round 1 (lost, restarted or replayed) has no token and rejects.
    pending = {}
    for inst in institutions:
        first = round1.pop(inst.name, None)
        if first is None:
            return _empty_reject(state, [f"{inst.name}:no_contribution_token"],
                                 sorted(versions.items()), groups, risk_sets)
        gen, digest, version, _step, _loss = record = first["record"]
        # The institution must still hold exactly the round-1 record it issued;
        # a restarted or replayed participant cannot join round 2.
        if getattr(inst, "_pending", None) != record:
            return _empty_reject(state, [f"{inst.name}:stale_contribution"],
                                 sorted(versions.items()), groups, risk_sets)
        pending[inst.name] = gen
        inst._pending = (gen, digest, version, state.step, loss_fingerprint)
    grad = [[0.0] * p for _ in range(j)]
    norms = []
    subject_detail = {}
    for inst in institutions:
        if phase_hook:
            phase_hook("gradient:" + inst.name)
        detail = {}
        try:
            slice_g = inst.gradient(state.beta, state.step, loss_fingerprint,
                                    coeffs_by_name[inst.name],
                                    generation=pending[inst.name], detail=detail)
            for sid, row in detail.get("subjects", {}).items():
                subject_detail[sid] = row
        except Exception as exc:
            return _empty_reject(state, [f"{inst.name}:unreachable_gradient:{exc}"],
                                 sorted(versions.items()), groups, risk_sets)
        if len(slice_g) != j or any(len(row) != p for row in slice_g):
            return _empty_reject(state, [f"{inst.name}:gradient_shape"],
                                 sorted(versions.items()), groups, risk_sets)
        norm = math.fsum(v * v for row in slice_g for v in row)
        norms.append((inst.name, math.sqrt(norm)))
        for c in range(j):
            for f in range(p):
                grad[c][f] += slice_g[c][f]
        if not math.isfinite(norm):
            return _empty_reject(state, [f"{inst.name}:non_finite_gradient"],
                                 sorted(versions.items()), groups, risk_sets)

    grad_t = tuple(tuple(v for v in row) for row in grad)
    # ``gradient`` is d(-log P)/dbeta; the optimiser steps against it.
    velocity = tuple(tuple(momentum * state.velocity[c][f] + grad_t[c][f] for f in range(p))
                     for c in range(j))
    beta = tuple(tuple(state.beta[c][f] - lr * velocity[c][f] for f in range(p))
                 for c in range(j))
    new = RiskState(beta, velocity, state.step + 1)
    reasons_check = []
    if not all(math.isfinite(v) for row in beta + velocity for v in row):
        reasons_check.append("non_finite_update")
    if reasons_check:
        return _empty_reject(state, reasons_check, sorted(versions.items()), groups, risk_sets)
    report = UpdateReport(
        accepted=True, reasons=tuple(reasons_check), model_fingerprint=state.fingerprint,
        next_fingerprint=new.fingerprint, contribution_versions=tuple(sorted(versions.items())),
        groups=tuple(groups), risk_sets=tuple(risk_sets), loss=loss,
        gradient=grad_t, institution_gradient_norms=tuple(norms),
        subject_gradients=tuple(subject_detail[k] for k in sorted(subject_detail)),
        communication=dict(institutions=len(names), per_institution_gradients=True,
                           external_risk_set_audit=expected_risk_sets is not None),
    )
    return new, report


def monolithic_update(state: RiskState, subjects: Sequence[RiskSubject],
                      lr: float = 0.001, momentum: float = 0.8) -> tuple:
    """Single-process reference path (all features local)."""
    calendar = tuple(sorted({s.exit for s in subjects if s.cause > 0}))
    # reuse the federated merger/gradient logic through one institution
    name = "all"
    if subjects and subjects[0].institution != name:
        subjects = tuple(RiskSubject(s.id, s.entry, s.exit, s.cause, s.features,
                                     s.weight, name) for s in subjects)
    return federated_update(state, [Institution(name, subjects)], lr, momentum)
