.PHONY: install lint format test demo bench clean

PY ?= python

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests
	black --check src tests

format:
	ruff check --fix src tests
	black src tests

test:
	pytest --cov=watchtower --cov-report=term-missing

demo:
	bash scripts/run_demo.sh

bench:
	mkdir -p results
	$(PY) -m watchtower.bench --n-incidents 500 --n-cameras 4 \
		--frames-per-cam 125 --report results/bench.json
	@cat results/bench.json | $(PY) -m json.tool

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
	rm -f *.db
	rm -rf demo_audit.db results
	find . -type d -name __pycache__ -exec rm -rf {} +
