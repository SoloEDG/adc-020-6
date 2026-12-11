import argparse
import json
import math

from .checkpoint import load, save
from .diagnostics import exposure_report
from .engine import Institution, federated_update
from .observations import Cohort
from .prediction import predict
from .risk import RiskState, RiskSubject, risk_set_digests
from .stream import RecordStream
from .timeline import Grid
from .training import State, train_step


def _legacy(args):
    cohort = Cohort(args.causes)
    stream = RecordStream(cohort)
    with open(args.input, 'rb') as f:
        for block in iter(lambda: f.read(8192), b''):
            stream.feed(block)
    stream.finish()
    grid = Grid(tuple(map(float, args.ends.split(','))))
    rows = cohort.snapshot()
    state = State(tuple((math.log(0.1),) * args.causes for _ in grid.ends),
                  tuple((0.0,) * args.causes for _ in grid.ends))
    history = []
    for _ in range(args.steps):
        state, r = train_step(state, grid, rows, args.workers)
        history.append(r)
    if args.checkpoint:
        save(args.checkpoint, state, grid)
        restored, g = load(args.checkpoint)
        if restored != state or g != grid:
            raise RuntimeError('checkpoint mismatch')
    print(json.dumps(dict(history=history,
                          prediction=predict(state, grid, 0, grid.ends[-1]),
                          diagnostics=exposure_report(grid, rows, args.causes)),
                     allow_nan=False))


def _dynamic(args):
    """Federated dynamic risk-set demo over the NDJSON records.

    Records must carry an ``institution`` and a fixed ``x`` feature vector; the
    institution field partitions the cohort into independent holders.
    """
    by_institution = {}
    with open(args.input, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            features = tuple(float(v) for v in row.pop('x'))
            institution = row.pop('institution')
            subject = RiskSubject(features=features, institution=institution, **row)
            by_institution.setdefault(institution, []).append(subject)
    institutions = [Institution(name, tuple(rows))
                    for name, rows in sorted(by_institution.items())]
    state = RiskState(tuple((0.0,) * args.features for _ in range(args.causes)),
                      tuple((0.0,) * args.features for _ in range(args.causes)))
    calendar = tuple(sorted({s.exit for inst in institutions for s in inst.subjects
                             if s.cause > 0}))
    audit = {inst.name: risk_set_digests(inst.subjects, calendar) for inst in institutions}
    history = []
    for _ in range(args.steps):
        state, report = federated_update(state, institutions, lr=args.lr,
                                         expected_risk_sets=audit)
        if not report.accepted:
            raise SystemExit('update rejected: %r' % (report.reasons,))
        history.append(dict(loss=report.loss, source=report.model_fingerprint,
                            next=report.next_fingerprint,
                            groups=len(report.groups), subjects=len(report.subject_gradients)))
    print(json.dumps(dict(
        history=history,
        coefficients=state.beta,
        events=[dict(time=g['time'], probability=g['probability'],
                     members=list(g['members']), risk_size=g['risk_size'],
                     risk_digest=g['risk_digest']) for g in report.groups],
        non_event_gradient_rows=sum(1 for r in report.subject_gradients if r[3] == 0),
    ), allow_nan=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('--ends', default='1,2,4,8')
    p.add_argument('--causes', type=int, default=2)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--steps', type=int, default=3)
    p.add_argument('--checkpoint')
    p.add_argument('--dynamic', action='store_true',
                   help='federated dynamic risk-set path (records need institution and x)')
    p.add_argument('--features', type=int, default=16)
    p.add_argument('--lr', type=float, default=0.001)
    args = p.parse_args()
    return _dynamic(args) if args.dynamic else _legacy(args)


if __name__ == '__main__':
    main()
