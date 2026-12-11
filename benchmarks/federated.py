"""Federated dynamic-risk benchmark.

Configuration: seed 25, 2000 subjects, 16 fixed features, 4 real worker
processes (one per institution), tied event groups of at most 8.

For **one complete update** this reports:

* median wall time of the federated update (repeats, median),
* peak working set of every node (each institution process, plus the
  coordinator) measured with ``tracemalloc`` inside that process,
* communication time and bytes (JSON payloads over pipes) separately,
* start-up time (process spawn + first handshake) separately.

It then runs a semantically equivalent **high-precision legal-grouping
reference**: one process, all raw feature vectors, ``decimal`` arithmetic at
40 significant digits, and for every event instant an exact subset DP over all
legal event orders (the same algebra the tests cross-check against literal
``d!`` enumeration).  The federated median time and the largest per-node peak
working set must not exceed the reference's corresponding totals.

The privacy contract is executable here: institution processes only send the
aggregate payload described in :mod:`survival.engine` — never feature vectors.

Usage (project root):

    python3 -I benchmarks/federated.py [--repeats 5] [--check]
"""

from __future__ import annotations

import argparse
import ast
import json
import multiprocessing as mp
import os
import platform
import statistics
import sys
import time
import tracemalloc
from decimal import Decimal, localcontext

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from survival.engine import CONTRIBUTION_VERSION, federated_update  # noqa: E402
from survival.risk import RiskState, group_terms  # noqa: E402
from tests.fixtures import make_cohort, split_by_institution  # noqa: E402

SEED = 25
SUBJECTS = 2000
FEATURES = 16
INSTITUTIONS = 4
MAX_TIE = 8
PRECISION = 40


# ---------------------------------------------------------------------------
# worker node (owns raw features)


def _worker(conn, name, rows, version):
    from survival.engine import Institution
    node = Institution(name, tuple(rows), version=version)
    peak = 0

    def measure(fn, *args, **kwargs):
        nonlocal peak
        tracemalloc.start()
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        dt = time.perf_counter() - t0
        _, pk = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak = max(peak, pk)
        return out, dt

    def send(obj):
        conn.send_bytes(json.dumps(_encode(obj), default=list).encode())

    try:
        while True:
            raw = json.loads(conn.recv_bytes())
            msg = _decode(raw)
            del raw
            kind = msg["kind"]
            if kind == "stop":
                send(dict(ok=True, peak=peak))
                break
            if kind == "calendar":
                send(dict(ok=True, calendar=list(node.calendar()), peak=peak))
            elif kind == "contribute":
                block, dt = measure(node.contribution, msg["beta"], tuple(msg["times"]),
                                    msg["step"])
                send(dict(ok=True, block=block, compute=dt, peak=peak))
            elif kind == "gradient":
                record = node._pending
                gen, digest, ver = record[:3]
                if gen != msg["generation"] or digest != node.state_digest(msg["beta"]):
                    raise ValueError("stale contribution")
                node._pending = (gen, digest, ver, msg["step"], msg["loss_fingerprint"])
                detail = {}
                out, dt = measure(node.gradient, msg["beta"], msg["step"],
                                  msg["loss_fingerprint"], msg["coeffs"],
                                  msg["generation"], detail)
                rows = detail.get("subjects", {})
                send(dict(ok=True, slice=out, compute=dt, peak=peak,
                          subjects=[tuple(r) for r in rows.values()]))
            else:
                send(dict(ok=False, error="unknown message"))
    except Exception as exc:  # transport/validation failure path
        try:
            send(dict(ok=False, error=repr(exc) + "\n" + __import__("traceback").format_exc(),
                      peak=peak))
        except Exception:
            pass
    finally:
        conn.close()


def _encode(value):
    """Turn non-string dict keys into a JSON-safe, reversible representation."""
    if isinstance(value, dict):
        return {"__k": [[repr(k), _encode(v)] for k, v in value.items()]}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    return value


def _decode(value):
    if isinstance(value, dict):
        if "__k" in value and len(value) == 1:
            out = {}
            for k, v in value["__k"]:
                key = repr(k)
                # keys were written with repr(); the JSON layer always gives
                # back *strings*, so recover the original python literal.
                try:
                    key = ast.literal_eval(k) if isinstance(k, str) else k
                except (ValueError, SyntaxError):
                    key = k
                out[key] = _decode(v)
            return out
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    return value


def _is_float(text):
    try:
        float(text)
        return text not in ("True", "False")
    except (TypeError, ValueError):
        return False


class Remote:
    """Coordinator handle.  Each call is exactly one aggregate exchange."""

    def __init__(self, name, rows, version=CONTRIBUTION_VERSION):
        self.version = version
        ctx = mp.get_context("spawn")
        self._parent, child = ctx.Pipe()
        self._proc = ctx.Process(target=_worker,
                                 args=(child, name, rows, version), daemon=True)
        self.name = name
        t0 = time.perf_counter()
        self._proc.start()
        self.startup = time.perf_counter() - t0
        self.bytes_out = 0
        self.bytes_in = 0
        self.comm_seconds = 0.0
        self.compute_seconds = 0.0
        self.peak = 0
        self._pending = None

    def _roundtrip(self, message):
        t0 = time.perf_counter()
        payload = json.dumps(_encode(message), default=list).encode()
        self.bytes_out += len(payload)
        self._parent.send_bytes(payload)
        raw = self._parent.recv_bytes()
        self.bytes_in += len(raw)
        reply = _decode(json.loads(raw))
        compute = reply.get("compute", 0.0)
        # Communication is the exchange itself: serialise, send, receive and
        # parse, excluding the worker's own compute time.
        self.comm_seconds += max(0.0, time.perf_counter() - t0 - compute)
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error", "node failure"))
        self.compute_seconds += compute
        self.peak = max(self.peak, reply.get("peak", 0))
        return reply

    def calendar(self):
        t0 = time.perf_counter()
        payload = json.dumps(dict(kind="calendar")).encode()
        self._parent.send_bytes(payload)
        raw = self._parent.recv_bytes()
        self.startup += time.perf_counter() - t0
        self.bytes_out += len(payload)
        self.bytes_in += len(raw)
        reply = _decode(json.loads(raw))
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error") or ("calendar failure: " + raw[:400].decode(errors="replace")))
        return tuple(reply["calendar"])

    def contribution(self, beta, times, step=0):
        reply = self._roundtrip(dict(kind="contribute", beta=beta,
                                     times=list(times), step=step))
        block = reply["block"]
        # JSON object keys are strings; restore the float instant keys.
        block["aggregate"] = {float(k): v for k, v in block["aggregate"].items()}
        block["_generation"] = tuple(block["_generation"])
        self._pending = block["_generation"]
        return block

    def gradient(self, beta, step, loss_fingerprint, coeffs, generation=None,
                 detail=None):
        reply = self._roundtrip(dict(kind="gradient", beta=beta, step=step,
                                     loss_fingerprint=loss_fingerprint,
                                     coeffs=coeffs,
                                     generation=generation))
        if detail is not None and "subjects" in reply:
            detail["subjects"] = {r[0]: r for r in reply["subjects"]}
        return reply["slice"]

    def __getattr__(self, item):
        raise AttributeError(item)

    def stop(self):
        try:
            self._parent.send_bytes(json.dumps(dict(kind="stop")).encode())
            raw = self._parent.recv_bytes()
            self.peak = max(self.peak, _decode(json.loads(raw)).get("peak", 0))
        except (BrokenPipeError, OSError, EOFError):
            pass
        finally:
            self._proc.join(timeout=10)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=5)
            self._parent.close()


class Proxy:
    """Coordinator-side object with the Institution protocol."""

    version = CONTRIBUTION_VERSION

    def __init__(self, remote):
        self.name = remote.name
        self._remote = remote
        self._pending = None
        self.version = remote.version

    def calendar(self):
        return self._remote.calendar()

    def contribution(self, beta, times, step=0):
        block = self._remote.contribution(beta, times, step)
        self._pending = block["_generation"]
        return block

    def gradient(self, beta, step, loss_fingerprint, coeffs, generation=None,
                 detail=None):
        return self._remote.gradient(beta, step, loss_fingerprint, coeffs, generation,
                                     detail)


def run_federated(state, groups, lr=0.001, momentum=0.8):
    remotes = [Remote(f"inst-{i}", rows) for i, rows in enumerate(groups)]
    proxies = [Proxy(r) for r in remotes]
    startup = sum(r.startup for r in remotes)
    try:
        tracemalloc.start()
        t0 = time.perf_counter()
        new, report = federated_update(state, proxies, lr=lr, momentum=momentum)
        seconds = time.perf_counter() - t0
        _, coordinator_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return dict(
            state=new, report=report, seconds=seconds, startup_seconds=startup,
            communication_seconds=sum(r.comm_seconds for r in remotes),
            worker_compute_seconds=sum(r.compute_seconds for r in remotes),
            communication_bytes=sum(r.bytes_out + r.bytes_in for r in remotes),
            node_peaks={r.name: r.peak for r in remotes},
            coordinator_peak=coordinator_peak,
        )
    finally:
        for remote in remotes:
            remote.stop()


# ---------------------------------------------------------------------------
# high-precision legal-grouping reference (one process, all features)


def _decimal_dp(W, n, h):
    """Exact subset DP over legal orders with Decimal, returning P, C and E."""
    d = len(n)
    size = 1 << d
    H = [Decimal(0)] * size
    for mask in range(1, size):
        low = mask & -mask
        H[mask] = H[mask ^ low] + h[low.bit_length() - 1]
    f = [Decimal(0)] * size
    a = [Decimal(0)] * size
    f[0] = Decimal(1)
    for mask in range(1, size):
        total = Decimal(0)
        acc = Decimal(0)
        mm = mask
        while mm:
            bit = mm & -mm
            j = bit.bit_length() - 1
            prev = mask ^ bit
            D = W - H[prev]
            coef = n[j] / D
            total += f[prev] * coef
            acc += (a[prev] + f[prev] / D) * coef
            mm ^= bit
        f[mask] = total
        a[mask] = acc
    P = f[-1]
    C = a[-1] / P
    # Cont[mask]: continuation weight after ``mask`` removed.
    # S[mask]:    that same weight times the sum of 1/D over its steps.
    Cont = [Decimal(0)] * size
    S = [Decimal(0)] * size
    Cont[-1] = Decimal(1)
    for mask in range(size - 2, -1, -1):
        D = W - H[mask]
        total = Decimal(0)
        acc = Decimal(0)
        mm = (size - 1) ^ mask
        while mm:
            bit = mm & -mm
            j = bit.bit_length() - 1
            nxt = mask | bit
            coef = n[j] / D
            total += coef * Cont[nxt]
            acc += coef * (Cont[nxt] / D + S[nxt])
            mm ^= bit
        Cont[mask] = total
        S[mask] = acc
    # dlogP/dh_i = expected sum of 1/D over denominators still containing h_i,
    # i.e. the continuations after i's own removal.
    E = [Decimal(0)] * d
    for j in range(d):
        bit = 1 << j
        free = (size - 1) ^ bit
        acc = Decimal(0)
        sub = free
        while True:
            D = W - H[sub]
            acc += f[sub] * (n[j] / D) * S[sub | bit]
            if sub == 0:
                break
            sub = (sub - 1) & free
        E[j] = acc / P
    return P, C, E


def run_reference(state, subjects, lr=0.001, momentum=0.8, precision=PRECISION):
    """One complete update, exact high-precision legal grouping, one process."""
    tracemalloc.start()
    t0 = time.perf_counter()
    with localcontext() as ctx:
        ctx.prec = precision
        z = Decimal(0)
        one = Decimal(1)
        beta_d = [[Decimal(str(v)) for v in row] for row in state.beta]
        terms = {}
        for s in subjects:
            xs = [Decimal(str(v)) for v in s.features]
            ac = []
            for row in beta_d:
                eta = z
                for b, x in zip(row, xs):
                    eta += b * x
                ac.append(Decimal(str(s.weight)) * eta.exp())
            terms[s.id] = (ac, sum(ac, z), xs)
        calendar = sorted({s.exit for s in subjects if s.cause > 0})
        j = state.causes
        p = state.features
        grad = [[z] * p for _ in range(j)]
        loss = z
        # Same required outputs as the federated path: every subject's own
        # d(-log P)/dbeta contribution, including the non-event subjects.
        rows = {s.id: [s.id, s.institution, s.cause, 0, 0, [z] * (j * p)]
                for s in subjects}
        by_exit = sorted(subjects, key=lambda s: s.exit)
        for t in calendar:
            risk = [s for s in by_exit if s.exit >= t and s.entry < t]
            W = sum((terms[s.id][1] for s in risk), z)
            events = [s for s in risk if s.cause > 0 and s.exit == t]
            if events:
                n = [terms[s.id][0][s.cause - 1] for s in events]
                h = [terms[s.id][1] for s in events]
                P, C, E = _decimal_dp(W, n, h)
                loss -= P.ln()
                e_by_id = {s.id: E[i] for i, s in enumerate(events)}
            else:
                C = z
                e_by_id = {}
            for s in risk:
                ac, _h, xs = terms[s.id]
                row = rows[s.id]
                row[4] += 1
                if s.id in e_by_id:
                    row[3] = 1
                    ei = e_by_id[s.id]
                    for c in range(j):
                        coef = C - ei
                        extra = -one if s.cause == c + 1 else z
                        acx = ac[c]
                        base = c * p
                        for f in range(p):
                            v = (extra + coef * acx) * xs[f]
                            grad[c][f] += v
                            row[5][base + f] += v
                else:
                    for c in range(j):
                        acx = C * ac[c]
                        base = c * p
                        for f in range(p):
                            v = acx * xs[f]
                            grad[c][f] += v
                            row[5][base + f] += v
        grad_f = tuple(tuple(float(v) for v in row) for row in grad)
        velocity = tuple(tuple(float(momentum * state.velocity[c][f] + grad_f[c][f])
                               for f in range(p)) for c in range(j))
        beta = tuple(tuple(state.beta[c][f] - lr * v for f, v in enumerate(velocity[c]))
                     for c in range(j))
        loss_f = float(loss)
        subject_rows = tuple(
            (r[0], r[1], r[2], r[3], r[4], tuple(float(v) for v in r[5]))
            for r in (rows[k] for k in sorted(rows)))
    seconds = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return dict(state=RiskState(beta, velocity, state.step + 1), loss=loss_f,
                gradient=grad_f, seconds=seconds, peak=peak,
                subject_rows=subject_rows)


def oracle_check(state, subjects, sample=8):
    """Cross-check sampled tied groups against literal d! enumeration."""
    from survival.risk import local_aggregate, group_reference
    calendar = tuple(sorted({s.exit for s in subjects if s.cause > 0}))
    aggregate = local_aggregate(subjects, state.beta, calendar)
    worst_p = worst_c = worst_e = 0.0
    checked = 0
    for t in sorted(calendar, key=lambda t: -len(aggregate[t]["events"])):
        events = aggregate[t]["events"]
        if not events:
            continue
        dp = group_terms(aggregate[t]["W"], events)
        payload = []
        for e in events:
            s = next(x for x in subjects if x.id == e["id"])
            payload.append(dict(id=e["id"], cause=e["cause"], features=s.features,
                                weight=s.weight))
        ref = group_reference(Decimal(repr(aggregate[t]["W"])), payload, state.beta,
                              state.causes, prec=PRECISION + 20)
        worst_p = max(worst_p, abs(dp["probability"] - ref["P_float"]))
        worst_c = max(worst_c, abs(dp["C_non_event"] - ref["C_float"]))
        for e in events:
            worst_e = max(worst_e, abs(dp["E"][e["id"]] - ref["E_float"][e["id"]]))
        checked += 1
        if checked >= sample:
            break
    return dict(groups_checked=checked, max_probability_error=worst_p,
                max_C_error=worst_c, max_E_error=worst_e)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    subjects = make_cohort(seed=SEED, subjects=SUBJECTS, features=FEATURES,
                           institutions=INSTITUTIONS, max_tie=MAX_TIE)
    groups = split_by_institution(subjects, INSTITUTIONS)
    state = RiskState(tuple((0.0,) * FEATURES for _ in range(2)),
                      tuple((0.0,) * FEATURES for _ in range(2)))
    ties = {}
    for s in subjects:
        if s.cause > 0:
            ties.setdefault(s.exit, []).append(s.id)

    runs = [run_federated(state, groups) for _ in range(args.repeats)]
    federated_times = [r["seconds"] for r in runs]
    last = runs[-1]
    node_peaks = {k: max(r["node_peaks"][k] for r in runs) for k in last["node_peaks"]}
    coordinator_peak = max(r["coordinator_peak"] for r in runs)

    reference = run_reference(state, subjects)
    federated_rows = tuple(last["report"].subject_gradients)
    reference_rows = reference["subject_rows"]
    row_error = 0.0
    for a, b in zip(federated_rows, reference_rows):
        if (a[0], a[1], a[2], a[3], a[4]) != (b[0], b[1], b[2], b[3], b[4]):
            row_error = max(row_error, 1e9)
            continue
        for x, y in zip(a[5], b[5]):
            row_error = max(row_error, abs(x - y))
    non_event_rows = sum(1 for r in federated_rows if r[3] == 0)
    event_rows = sum(1 for r in federated_rows if r[3] == 1)

    out = dict(
        python=sys.version.split()[0],
        platform=platform.platform(),
        seed=SEED,
        subjects=len(subjects),
        features=FEATURES,
        institutions=INSTITUTIONS,
        max_tie=max(len(v) for v in ties.values()),
        repeats=args.repeats,
        federated=dict(
            accepted=last["report"].accepted,
            seconds=federated_times,
            median_seconds=statistics.median(federated_times),
            startup_seconds=statistics.median(r["startup_seconds"] for r in runs),
            communication_seconds=statistics.median(r["communication_seconds"] for r in runs),
            worker_compute_seconds=statistics.median(r["worker_compute_seconds"] for r in runs),
            communication_bytes=statistics.median(r["communication_bytes"] for r in runs),
            node_peak_bytes=node_peaks,
            max_node_peak_bytes=max(node_peaks.values()),
            coordinator_peak_bytes=coordinator_peak,
            loss=last["report"].loss,
            groups=len(last["report"].groups),
            non_event_gradient_rows=non_event_rows,
            event_gradient_rows=event_rows,
            model_fingerprint=last["report"].model_fingerprint,
            next_fingerprint=last["report"].next_fingerprint,
        ),
        reference=dict(
            seconds=reference["seconds"],
            peak_bytes=reference["peak"],
            subject_rows=len(reference_rows),
            loss=reference["loss"],
            precision_digits=PRECISION,
        ),
    )
    out["subject_gradient_check"] = dict(
        rows=len(federated_rows), max_abs_error=row_error,
        non_event_rows=non_event_rows, event_rows=event_rows,
    )
    out["within_reference"] = dict(
        time=out["federated"]["median_seconds"] <= reference["seconds"],
        node_memory=out["federated"]["max_node_peak_bytes"] <= reference["peak"],
        coordinator_memory=coordinator_peak <= reference["peak"],
    )
    out["within_reference"]["all"] = all(out["within_reference"].values())
    if args.check:
        out["oracle"] = oracle_check(state, subjects)
    text = json.dumps(out, indent=2, allow_nan=False)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
