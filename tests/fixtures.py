"""Shared fixtures for the dynamic risk-set tests and benchmarks.

Run tests/benchmarks with ``python3 -I`` and put the project root on
``sys.path`` explicitly, so the fixture module cannot shadow stdlib modules.

The default configuration is the benchmark configuration:
``seed=25, subjects=2000, features=16, institutions=4, causes=2, max_tie=8``.
"""

from __future__ import annotations

import math
import random

from survival.risk import RiskSubject

INSTITUTIONS = ("inst-0", "inst-1", "inst-2", "inst-3")

# Fixed true coefficients used by the synthetic generator (first four features
# carry signal, the rest are noise).
TRUE_BETA = (0.25, -0.20, 0.15, 0.10) + (0.0,) * 12

TIME_STEP = 0.02  # event/censor/entry grid: 500 slots on [0, 10]


def make_cohort(seed=25, subjects=2000, features=16, institutions=4, causes=2,
                max_tie=8, horizon=10, late_fraction=7, step=TIME_STEP,
                late_shift=None):
    """Synthetic competing-risks cohort with delayed entry and tied events.

    Times live on a fine grid so ties are genuine (whole-grid instants); at
    most ``max_tie`` subjects share an event instant (excess tied subjects are
    moved a grid step later and no longer tie).  Every seventh subject enrols
    late, which exercises the ``entry < t`` eligibility rule.
    """
    rng = random.Random(seed)
    names = tuple(f"inst-{i}" for i in range(institutions))
    slots = round(horizon / step)
    if late_shift is None:
        late_shift = max(1, slots // 10)
    if late_fraction and slots - late_shift < 3:
        raise ValueError("horizon too small for delayed enrolment")
    beta = (TRUE_BETA + (0.0,) * features)[:features]
    raw = []
    for i in range(subjects):
        inst = names[i % institutions]
        x = tuple(rng.gauss(0.0, 1.0) for _ in range(features))
        eta = math.fsum(b * v for b, v in zip(beta, x))
        entry_slot = 0
        if late_fraction and i % late_fraction == 0:
            entry_slot = rng.randint(0, slots - late_shift)
        entry = entry_slot * step
        u = rng.random()
        duration = -math.log(1.0 - u) / (0.6 * math.exp(eta))
        t_event = entry + duration
        if t_event >= horizon:
            censor_slot = slots if i % 5 else rng.randint(entry_slot + 1, slots)
            raw.append((f"s{i}", entry, censor_slot * step, 0, x, inst))
        else:
            slot = int(math.ceil(t_event / step))
            if slot * step <= entry:
                slot = entry_slot + 1
            raw.append((f"s{i}", entry, slot * step, 1 + (i % causes), x, inst))

    out = []
    counts = {}
    for sid, entry, t, cause, x, inst in raw:
        if cause == 0:
            out.append(RiskSubject(sid, entry, t, cause, x, 1.0, inst))
            continue
        # keep groups <= max_tie by spilling the excess to the next instants
        while counts.get(t, 0) >= max_tie:
            t = t + step
        counts[t] = counts.get(t, 0) + 1
        out.append(RiskSubject(sid, entry, t, cause, x, 1.0, inst))
    return tuple(out)


def split_by_institution(subjects, institutions=4):
    groups = [[] for _ in range(institutions)]
    for s in subjects:
        idx = int(s.institution.split("-")[1])
        groups[idx].append(s)
    return tuple(tuple(g) for g in groups)


def initial_state(features=16, causes=2):
    from survival.risk import RiskState
    return RiskState(tuple((0.0,) * features for _ in range(causes)),
                     tuple((0.0,) * features for _ in range(causes)))
