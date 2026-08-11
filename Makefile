# AEGIS — common tasks. Run `make help` for the list.
PY ?= python3
N  ?= 300
SEED ?= 42

.DEFAULT_GOAL := help
.PHONY: help install install-dev install-all test bench sweep demo mine gateway report lint clean docker-build docker-bench

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Install the core package (numpy-only)
	$(PY) -m pip install -e .

install-dev:  ## Install with dev + serve extras (tests, gateway)
	$(PY) -m pip install -e ".[dev]"

install-all:  ## Install everything (serve, fast, embed, cache, graph)
	$(PY) -m pip install -e ".[dev,fast,embed,cache,graph]"

test:  ## Run the full test suite
	$(PY) -m pytest -q

bench:  ## Run the end-to-end benchmark (N=$(N), SEED=$(SEED)) -> artifacts/
	$(PY) -m aegis.cli bench --n $(N) --seed $(SEED)

demo:  ## Run the benchmark and open the HTML report
	bash scripts/demo.sh $(N)

sweep:  ## Multi-seed sweep with across-seed CIs (SEEDS=$(SEEDS))
	$(PY) -m aegis.cli sweep --n $(N) --seed $(SEED) --seeds $(or $(SEEDS),10)

mine:  ## Mine policies from a trace db (DB=aegis.sqlite)
	$(PY) -m aegis.cli mine --db $(or $(DB),aegis.sqlite)

gateway:  ## Serve the OpenAI-compatible gateway on :8080 (needs serve extra)
	$(PY) -m aegis.cli gateway --port 8080

report:  ## Re-render the HTML dashboard from artifacts/kpis.json
	$(PY) -m aegis.cli report --kpis artifacts/kpis.json --out artifacts/report.html

lint:  ## Byte-compile every module (fast sanity check)
	$(PY) -m compileall -q aegis dashboard

clean:  ## Remove caches, build outputs, and run artifacts
	rm -rf artifacts *.sqlite .pytest_cache **/__pycache__ *.egg-info build dist
	find . -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true

docker-build:  ## Build the Docker image
	docker build -t aegis:latest .

docker-bench:  ## Run the benchmark inside Docker
	docker run --rm -v $(PWD)/artifacts:/app/artifacts aegis:latest
