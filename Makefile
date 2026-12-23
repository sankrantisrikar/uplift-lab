# make demo     open the lab with synthetic customers
# make test     every test (browser tests are skipped if no browser is installed)
# make lint     check the code and that the docs match the saved results
# make data     download the public e-mail test (needed only for make bench)
# make bench    rerun every benchmark, about 25 minutes, and refresh the tables in the docs
# make mutants  plant bugs one at a time and check that the tests notice
# make record   re-record the screenshot, video and static replay
PY := .venv/bin/python

.PHONY: demo test lint data bench mutants record
demo: .venv/ready
	$(PY) -m uplift.server

test: .venv/dev
	$(PY) -m pytest -q

lint: .venv/dev
	$(PY) -m ruff check .
	$(PY) -m bench.report --check

data: .venv/ready
	$(PY) -m scripts.download_hillstrom

bench: data
	$(PY) -m bench.benchmark
	$(PY) -m bench.coverage
	$(PY) -m bench.power
	$(PY) -m bench.hillstrom
	$(PY) -m bench.report

mutants: .venv/dev
	$(PY) -m scripts.mutation_check

record: .venv/dev
	$(PY) -m scripts.record_demo

.venv/ready: requirements.txt
	python3 -m venv .venv
	$(PY) -m pip install -q --disable-pip-version-check -r requirements.txt
	touch $@

.venv/dev: .venv/ready requirements-dev.txt
	$(PY) -m pip install -q --disable-pip-version-check -r requirements-dev.txt
	touch $@
