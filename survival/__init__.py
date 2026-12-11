"""Competing-risks training bench.

The package exposes two model families:

* the piecewise-intensity pipeline (:mod:`survival.objective`,
  :mod:`survival.training`, :mod:`survival.prediction`), and
* the federated dynamic risk-set trainer with exact tied-event groups
  (:mod:`survival.risk`, :mod:`survival.engine`), which is the one that
  accepts fixed feature vectors, delayed entry, ties and per-institution
  aggregation.

See ``README.md`` for the contracts and ``benchmarks/federated.py`` for the
seed-25 workload.
"""

__all__ = ["risk", "engine"]
