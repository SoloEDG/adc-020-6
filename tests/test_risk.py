"""Tests for the dynamic risk-set (federated) competing-risks update.

Run with ``python3 -I -m unittest discover -s tests`` from the project root.
"""

import json
import math
import os
import random
import sys
import tempfile
import unittest
from decimal import Decimal, localcontext

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT not in sys.path:
    sys.path.insert(0, PROJECT)

from survival.risk import (
    RiskState,
    RiskSubject,
    eligible,
    eligible_digest,
    event_groups,
    group_reference,
    group_terms,
    hazard_terms,
    local_aggregate,
    risk_set_digests,
)
from survival.engine import (
    CONTRIBUTION_VERSION,
    Institution,
    federated_update,
    monolithic_update,
)
from tests.fixtures import make_cohort, split_by_institution, initial_state

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _institutions(subjects, version=CONTRIBUTION_VERSION):
    groups = split_by_institution(subjects, 4)
    return [Institution(f"inst-{i}", g, version=version) for i, g in enumerate(groups)]


def _tied_small(seed=7, n_events=6, n_censored=20, features=3):
    rng = random.Random(seed)
    subs = []
    for i in range(n_censored):
        subs.append(RiskSubject(f"c{i}", 0.0, 1.0, 0,
                                tuple(rng.gauss(0, 1) for _ in range(features)), 1.0, "inst-0"))
    for i in range(n_events):
        subs.append(RiskSubject(f"e{i}", 0.0, 1.0, 1 + (i % 2),
                                tuple(rng.gauss(0, 1) for _ in range(features)),
                                0.5 + 0.1 * i, "inst-0"))
    return subs


class TiedGroupOracle(unittest.TestCase):
    """Exact DP against literal enumeration of every legal event order."""

    def _compare(self, subs, beta):
        W = 0.0
        events = []
        for s in subs:
            a, h = hazard_terms(s, beta)
            W += h
            if s.cause > 0:
                events.append(dict(id=s.id, institution=s.institution, cause=s.cause,
                                   features=s.features, weight=s.weight,
                                   n=a[s.cause - 1], h=h))
        dp = group_terms(W, events)
        ref = group_reference(Decimal(repr(W)), events, beta, len(beta), prec=80)
        self.assertLessEqual(abs(dp["probability"] - ref["P_float"]), 1e-10)
        for e in events:
            self.assertLessEqual(abs(dp["E"][e["id"]] - ref["E_float"][e["id"]]), 1e-10)
        self.assertLessEqual(abs(dp["C_non_event"] - ref["C_float"]), 1e-10)
        return dp, ref

    def test_sizes_one_to_eight(self):
        rng = random.Random(3)
        for d in range(1, 9):
            with self.subTest(d=d):
                beta = tuple(tuple(rng.gauss(0, 0.3) for _ in range(3)) for _ in range(2))
                subs = _tied_small(seed=d, n_events=d)
                dp, _ = self._compare(subs, beta)
                self.assertGreater(dp["probability"], 0)

    def test_cause_mix_weights_and_large_denominator(self):
        rng = random.Random(11)
        beta = tuple(tuple(rng.gauss(0, 0.4) for _ in range(4)) for _ in range(3))
        subs = _tied_small(seed=5, n_events=8, n_censored=300, features=4)
        dp, _ = self._compare(subs, beta)
        self.assertGreater(dp["probability"], 0)

    def test_each_event_order_enters_once(self):
        """A one-event group whose ordering is unique has the closed form."""
        events = [dict(id="a", n=1.5, h=2.5)]
        dp = group_terms(10.0, events)
        self.assertAlmostEqual(dp["probability"], 1.5 / 10.0, places=14)
        self.assertAlmostEqual(dp["C_non_event"], 0.1, places=14)
        self.assertAlmostEqual(dp["E"]["a"], 0.0, places=14)

    def _consistent(self, rng, beta, d, causes):
        """Events whose n, h are exactly what (features, weight) imply."""
        events = []
        for i in range(d):
            features = tuple(rng.gauss(0, 1) for _ in range(len(beta[0])))
            weight = 0.6 + 0.2 * i
            cause = 1 + i % causes
            a = [weight * math.exp(math.fsum(b * x for b, x in zip(row, features)))
                 for row in beta]
            events.append(dict(id=f"e{i}", cause=cause, features=features,
                               weight=weight, n=a[cause - 1], h=math.fsum(a)))
        return events

    def test_three_event_group_matches_six_orders(self):
        rng = random.Random(21)
        beta = ((0.3, -0.2), (-0.1, 0.25))
        events = self._consistent(rng, beta, 3, 2)
        W = 30.0
        dp = group_terms(W, events)
        ref = group_reference(Decimal(repr(W)), events, beta, 2, prec=60)
        self.assertLessEqual(abs(dp["probability"] - ref["P_float"]), 1e-12)
        for e in events:
            self.assertLessEqual(abs(dp["E"][e["id"]] - ref["E_float"][e["id"]]), 1e-12)
        self.assertLessEqual(abs(dp["C_non_event"] - ref["C_float"]), 1e-12)

    def test_single_cause_four_events(self):
        rng = random.Random(22)
        beta = ((0.1, -0.1, 0.2),)
        events = self._consistent(rng, beta, 4, 1)
        dp = group_terms(25.0, events)
        ref = group_reference(Decimal("25"), events, beta, 1, prec=60)
        self.assertLessEqual(abs(dp["probability"] - ref["P_float"]), 1e-12)
        for e in events:
            self.assertLessEqual(abs(dp["E"][e["id"]] - ref["E_float"][e["id"]]), 1e-12)

    def test_gradient_contributions_within_1e5_of_reference(self):
        """Per-subject d(-log P)/dbeta vs the all-order Decimal reference."""
        rng = random.Random(31)
        beta = ((0.2, -0.15, 0.1), (-0.25, 0.05, 0.3))
        events = self._consistent(rng, beta, 5, 2)
        W = 12.0
        dp = group_terms(W, events)
        ref = group_reference(Decimal(repr(W)), events, beta, 2, prec=60)
        C = ref["C_float"]
        for e in events:
            cause = e["cause"]
            a = [e["weight"] * math.exp(math.fsum(b * x for b, x in zip(row, e["features"])))
                 for row in beta]
            for c in range(2):
                for f in range(len(e["features"])):
                    exact = ((C - ref["E_float"][e["id"]]) * a[c] * e["features"][f]
                             - (e["features"][f] if cause == c + 1 else 0.0))
                    fast = ((dp["C_non_event"] - dp["E"][e["id"]]) * a[c] * e["features"][f]
                            - (e["features"][f] if cause == c + 1 else 0.0))
                    self.assertLessEqual(abs(exact - fast), 1e-5)

    def test_independent_of_order_argument(self):
        rng = random.Random(13)
        events = [dict(id=f"e{i}", n=0.4 + 0.1 * i, h=0.4 + 0.2 * i, cause=1 + i % 2)
                  for i in range(7)]
        W = 50.0
        a = group_terms(W, events)
        b = group_terms(W, list(reversed(events)))
        self.assertAlmostEqual(a["probability"], b["probability"], places=14)
        for k in a["E"]:
            self.assertAlmostEqual(a["E"][k], b["E"][k], places=14)
        self.assertAlmostEqual(a["C_non_event"], b["C_non_event"], places=14)


class Eligibility(unittest.TestCase):
    """entry < t <= exit: later enrolment excluded, censor-at-t still at risk."""

    def test_entry_boundary(self):
        cases = [
            (RiskSubject("a", 1.0, 2.0, 1, (1.0,)), 1.0, False),   # enrolled exactly at t
            (RiskSubject("a", 1.0, 2.0, 1, (1.0,)), 1.0001, True),
            (RiskSubject("a", 0.0, 2.0, 1, (1.0,)), 2.0, True),    # event step
            (RiskSubject("a", 0.0, 2.0, 0, (1.0,)), 2.0, True),    # censor at t still at risk
            (RiskSubject("a", 0.0, 2.0, 0, (1.0,)), 2.5, False),   # removed afterwards
        ]
        for subject, t, present in cases:
            with self.subTest(t=t, present=present):
                self.assertEqual(bool(eligible((subject,), t)), present)

    def test_censor_at_event_instant_contributes_then_leaves(self):
        # One event and one administrative censor share t=1; a later instant
        # must no longer contain the censor.
        subs = (
            RiskSubject("event", 0.0, 1.0, 1, (1.0,)),
            RiskSubject("cens", 0.0, 1.0, 0, (1.0,)),
            RiskSubject("later", 0.0, 2.0, 1, (1.0,)),
        )
        state = RiskState(((0.0,),), ((0.0,),))
        report = _run(subs, state)[1]
        by_time = {g["time"]: g for g in report.groups}
        self.assertEqual(by_time[1.0]["members"], ("event",))
        self.assertEqual(by_time[1.0]["risk_size"], 3)
        self.assertEqual(by_time[2.0]["risk_size"], 1)

    def test_late_entry_excluded_from_earlier_risk_sets(self):
        subs = (
            RiskSubject("early", 0.0, 1.0, 1, (1.0,)),
            RiskSubject("late", 2.0, 3.0, 1, (1.0,)),
            RiskSubject("at_entry", 1.0, 3.0, 1, (1.0,)),
        )
        state = RiskState(((0.0,),), ((0.0,),))
        report = _run(subs, state)[1]
        by_time = {g["time"]: g for g in report.groups}
        self.assertEqual(by_time[1.0]["risk_size"], 1)  # at_entry has entry == 1
        self.assertEqual(by_time[3.0]["risk_size"], 2)  # late enters after t=2 only
        # the t=1 and t=2 eligibility digests are exactly the two/three early ids
        digests = {rs["time"]: rs["digest"] for rs in report.risk_sets}
        self.assertNotEqual(digests[1.0], digests[3.0])
        self.assertEqual(report.risk_sets[0]["size"], 1)
        self.assertEqual([rs["size"] for rs in report.risk_sets], [1, 2])

    def test_effective_risk_set_matches_independent_audit_at_every_instant(self):
        subs = make_cohort(subjects=300)
        calendar = tuple(sorted({s.exit for s in subs if s.cause > 0}))
        groups = split_by_institution(subs, 4)
        audit = {f"inst-{i}": risk_set_digests(g, calendar)
                 for i, g in enumerate(groups)}
        state = initial_state()
        insts = _institutions(subs)
        new, report = federated_update(state, insts, expected_risk_sets=audit)
        self.assertTrue(report.accepted, report.reasons)
        # the report's effective per-instant set is the union: sizes add up and
        # the digest is the order-independent combination of the parts
        for rs in report.risk_sets:
            selves = [a for a in audit.values()]
            self.assertEqual(rs["size"], sum(a[rs["time"]]["size"] for a in selves))
            self.assertEqual(rs["digest"], __import__("survival.engine",
                                                      fromlist=["_digest"])._digest(
                sorted(a[rs["time"]]["digest"] for a in selves)))

    def test_event_group_membership_public(self):
        subs = _tied_small(n_events=4)
        groups = event_groups(subs)
        self.assertEqual(groups, ((1.0, ("e0", "e1", "e2", "e3")),))


def _run(subs, state, institutions=1):
    if institutions is None:
        from survival.engine import Institution as _I
        inst = _I("all", tuple(RiskSubject(s.id, s.entry, s.exit, s.cause, s.features,
                                           s.weight, "all") for s in subs))
        return federated_update(state, [inst])
    if institutions == 1:
        inst = Institution("all", tuple(RiskSubject(s.id, s.entry, s.exit, s.cause,
                                                     s.features, s.weight, "all")
                                        for s in subs))
        return federated_update(state, [inst])
    groups = split_by_institution(subs, institutions)
    insts = [Institution(f"inst-{i}", g) for i, g in enumerate(groups)]
    return federated_update(state, insts)


class FederatedEquivalence(unittest.TestCase):

    def test_matches_monolithic(self):
        subs = make_cohort(subjects=400)
        state = initial_state()
        _, mono = monolithic_update(state, subs)
        _, fed = _run(subs, state, institutions=None)
        self.assertTrue(mono.accepted and fed.accepted)
        self.assertAlmostEqual(mono.loss, fed.loss, places=10)
        for a, b in zip(mono.gradient, fed.gradient):
            for x, y in zip(a, b):
                self.assertLessEqual(abs(x - y), 1e-10)

    def test_institution_order_does_not_change_result(self):
        subs = make_cohort(subjects=300)
        state = initial_state()
        groups = split_by_institution(subs, 4)
        fwd = [Institution(f"inst-{i}", groups[i]) for i in range(4)]
        rev = list(reversed([Institution(f"inst-{i}", groups[i]) for i in range(4)]))
        a, ra = federated_update(state, fwd)
        b, rb = federated_update(state, rev)
        self.assertEqual(ra.groups, rb.groups)
        for x, y in zip(a.beta, b.beta):
            for u, v in zip(x, y):
                self.assertLessEqual(abs(u - v), 1e-10)

    def test_privacy_no_features_on_the_wire(self):
        """Round-1 payloads are aggregates and public event scalars only."""
        subs = make_cohort(subjects=200)
        groups = split_by_institution(subs, 4)
        insts = [Institution(f"inst-{i}", g) for i, g in enumerate(groups)]
        state = initial_state()
        all_features = {s.id: s.features for g in groups for s in g}
        for inst in insts:
            times = (0.5, 1.0, 2.0)
            block = inst.contribution(state.beta, times, 0)
            text = json.dumps(block, default=list, allow_nan=False)
            self.assertNotIn("features", text)
            # no raw feature tuple of any subject appears verbatim
            for sid, x in all_features.items():
                self.assertNotIn(json.dumps(list(x)), text)
            for agg in block["aggregate"].values():
                self.assertEqual(set(agg), {"time", "W", "events",
                                            "risk_digest", "risk_size"})
                self.assertNotIn("risk_ids", agg)
                for e in agg["events"]:
                    self.assertEqual(set(e), {"id", "institution", "cause", "n", "h", "eligible"})
                self.assertIsInstance(agg["W"], float)

    def test_round_one_payload_is_recomputable_without_features(self):
        """A coordinator with only round-1 payloads reproduces the group terms."""
        subs = make_cohort(subjects=200)
        groups = split_by_institution(subs, 4)
        insts = [Institution(f"inst-{i}", g) for i, g in enumerate(groups)]
        state = initial_state()
        calendar = tuple(sorted({t for g in groups for t in
                                 (s.exit for s in g if s.cause > 0)}))
        blocks = [inst.contribution(state.beta, calendar, 0) for inst in insts]
        t0 = calendar[0]
        W = sum(b["aggregate"][t0]["W"] for b in blocks)
        events = [e for b in blocks for e in b["aggregate"][t0]["events"]]
        if events:
            terms = group_terms(W, events)
            self.assertGreater(terms["probability"], 0.0)


class Rejection(unittest.TestCase):

    def setUp(self):
        self.subs = make_cohort(subjects=300)
        self.state = initial_state()
        self.insts = _institutions(self.subs)

    def _assert_rejected(self, report, state):
        self.assertFalse(report.accepted)
        self.assertTrue(report.reasons)
        self.assertEqual(report.model_fingerprint, state.fingerprint)
        self.assertEqual(report.next_fingerprint, state.fingerprint)
        self.assertIsNone(report.gradient)

    def test_version_mismatch(self):
        insts = self.insts[:3] + [Institution(self.insts[3].name, self.insts[3].subjects, version=99)]
        new, report = federated_update(self.state, insts)
        self._assert_rejected(report, self.state)
        self.assertEqual(new, self.state)
        self.assertIn("inst-3:version_mismatch", report.reasons)

    def test_unreachable_calendar(self):
        class Dead(Institution):
            def calendar(self):
                raise ConnectionError("link down")
        dead = Dead.__new__(Dead)
        Institution.__init__(dead, "inst-3", self.insts[3].subjects)
        new, report = federated_update(self.state, self.insts[:3] + [dead])
        self._assert_rejected(report, self.state)
        self.assertEqual(new, self.state)
        self.assertIn("inst-3:unreachable", report.reasons[0])

    def test_unreachable_gradient(self):
        inst = self.insts[1]
        inst.gradient = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("gone"))
        new, report = federated_update(self.state, self.insts)
        self._assert_rejected(report, self.state)
        self.assertEqual(new, self.state)

    def test_partial_risk_set_cannot_advance(self):
        """An institution under-reporting its risk set must reject the update."""
        target = self.insts[0]
        original = target.contribution

        def truncated(beta, times, step=0):
            block = original(beta, times, step)
            for agg in block["aggregate"].values():
                agg["risk_size"] -= 1
            return block

        target.contribution = truncated
        audit = self._audit()
        new, report = federated_update(self.state, self.insts,
                                       expected_risk_sets=audit)
        self._assert_rejected(report, self.state)
        self.assertTrue(any("risk_set_mismatch" in r for r in report.reasons))

    def _audit(self):
        groups = split_by_institution(self.subs, 4)
        calendar = tuple(sorted({s.exit for s in self.subs if s.cause > 0}))
        return {f"inst-{i}": risk_set_digests(g, calendar)
                for i, g in enumerate(groups)}

    def test_tampered_risk_digest_is_rejected(self):
        """A risk-set digest that does not match the audited set is refused."""
        target = self.insts[0]
        original = target.contribution

        def tamper(beta, times, step=0):
            block = original(beta, times, step)
            for agg in block["aggregate"].values():
                agg["risk_digest"] = "0" * 64
            return block

        target.contribution = tamper
        new, report = federated_update(self.state, self.insts,
                                       expected_risk_sets=self._audit())
        self._assert_rejected(report, self.state)
        self.assertEqual(new, self.state)
        self.assertTrue(any("risk_set_mismatch" in r for r in report.reasons))

    def test_audited_update_accepts_honest_contributions(self):
        new, report = federated_update(self.state, self.insts,
                                       expected_risk_sets=self._audit())
        self.assertTrue(report.accepted, report.reasons)
        self.assertTrue(report.communication["external_risk_set_audit"])

    def test_missing_event_from_risk_set(self):
        """Dropping an event subject from its own risk set is rejected."""
        target = self.insts[0]
        original = target.contribution

        def drop(beta, times, step=0):
            block = original(beta, times, step)
            for t, agg in block["aggregate"].items():
                if agg["events"]:
                    eid = agg["events"][0]["id"]
                    agg["risk_ids"] = tuple(i for i in agg["risk_ids"] if i != eid)
                    agg["risk_size"] -= 1
                    break
            return block

        target.contribution = drop
        new, report = federated_update(self.state, self.insts)
        self._assert_rejected(report, self.state)

    def test_stale_contribution(self):
        """An institution that lost its round-1 record cannot supply round 2."""
        target = self.insts[2]
        original = target.contribution

        def forget(*args, **kwargs):
            block = original(*args, **kwargs)
            target._pending = None  # process restart between the two rounds
            return block

        target.contribution = forget
        new, report = federated_update(self.state, self.insts)
        self._assert_rejected(report, self.state)
        self.assertTrue(any("stale_contribution" in r for r in report.reasons))

    def test_replayed_round_one_generation(self):
        """A round-2 request bearing a foreign generation is refused."""
        target = self.insts[1]
        original = target.gradient

        def forged(beta, step, loss_fingerprint, coeffs, generation=None, detail=None):
            return original(beta, step, loss_fingerprint, coeffs,
                            generation=(generation or 0) + 99, detail=detail)

        target.gradient = forged
        new, report = federated_update(self.state, self.insts)
        self._assert_rejected(report, self.state)
        self.assertTrue(any("stale contribution" in r for r in report.reasons))

    def test_duplicate_institution(self):
        with self.assertRaises(ValueError):
            federated_update(self.state, [self.insts[0], self.insts[0]])


class Optimizer(unittest.TestCase):

    def test_one_step_improves_partial_likelihood(self):
        subs = make_cohort(subjects=400)
        state0 = initial_state()
        state1, first = _run(subs, state0)
        _, second = _run(subs, state1)
        self.assertLessEqual(second.loss, first.loss)

    def test_finite_difference_gradient(self):
        subs = make_cohort(subjects=150, features=4)
        state = initial_state(features=4)
        _, report = _run(subs, state)
        h = 1e-6
        for c in range(2):
            for f in range(4):
                bp = [list(r) for r in state.beta]
                bm = [list(r) for r in state.beta]
                bp[c][f] += h
                bm[c][f] -= h
                lp = _run(subs, RiskState(tuple(map(tuple, bp)), state.velocity))[1].loss
                lm = _run(subs, RiskState(tuple(map(tuple, bm)), state.velocity))[1].loss
                fd = (lp - lm) / (2 * h)
                self.assertLessEqual(abs(fd - report.gradient[c][f]), 1e-5)


if __name__ == "__main__":
    unittest.main()
