PYTHON ?= python3
.PHONY: check demo bench bench-dynamic

check:
	$(PYTHON) -m compileall -q survival tests benchmarks
	$(PYTHON) -m unittest discover -s tests -v

demo:
	$(PYTHON) -m survival data/demo.jsonl --workers 2 --checkpoint /tmp/adc020-demo.json

bench:
	$(PYTHON) benchmarks/baseline.py

bench-dynamic:
	$(PYTHON) -I benchmarks/federated.py --repeats 3 --check
