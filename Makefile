# AEGIS — common tasks. Run `make help` for the list.
PY ?= python3
CONFIG ?= aegis.toml
N  ?= 300
SEED ?= 42
BFCL_PY ?= benchmarks/bfcl/.venv/bin/python
PRESET ?=
BFCL_MODEL ?= $(if $(filter qwen,$(PRESET)),groq-qwen-qwen3-8-27b,groq-openai-gpt-oss-120b)
BFCL_LIMIT ?= 2
PRESET_ARG = $(if $(PRESET),--preset $(PRESET),)

.DEFAULT_GOAL := help
.PHONY: help install install-dev install-all test bench sweep demo mine gateway report lint clean docker-build docker-bench live-check tool-agent live-bench bfcl-register bfcl-direct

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
	$(PY) -m aegis.cli --config $(CONFIG) gateway --host 127.0.0.1 --port 8080

live-check:  ## Smoke-check the configured real provider + gateway (PRESET=qwen to swap)
	$(PY) scripts/live_check.py $(PRESET_ARG)

tool-agent:  ## Run the simple tool-calling agent via AEGIS (PRESET=qwen to swap models)
	$(PY) scripts/tool_agent_live.py $(PRESET_ARG)

live-bench:  ## Strict labelled real-provider benchmark (needs .env + --oracle)
	bash scripts/real_run.sh --strict --oracle exact data/live_eval.jsonl artifacts/live

bfcl-register:  ## List BFCL v3 direct/AEGIS model IDs (PRESET=qwen to swap)
	BFCL_PROJECT_ROOT="$(PWD)/artifacts/bfcl_direct" $(BFCL_PY) benchmarks/bfcl/aegis_bfcl.py register $(PRESET_ARG)

bfcl-direct:  ## Tiny BFCL v3 direct-Groq smoke (BFCL_LIMIT=$(BFCL_LIMIT))
	BFCL_PROJECT_ROOT="$(PWD)/artifacts/bfcl_direct" $(BFCL_PY) benchmarks/bfcl/aegis_bfcl.py generate \
	  --model $(BFCL_MODEL)-direct-FC --test-category simple --limit $(BFCL_LIMIT) --allow-overwrite
	BFCL_PROJECT_ROOT="$(PWD)/artifacts/bfcl_direct" $(BFCL_PY) benchmarks/bfcl/aegis_bfcl.py evaluate \
	  --model $(BFCL_MODEL)-direct-FC --test-category simple

report:  ## Re-render the HTML dashboard from artifacts/kpis.json
	$(PY) -m aegis.cli report --kpis artifacts/kpis.json --out artifacts/report.html

lint:  ## Byte-compile every module (fast sanity check)
	$(PY) -m compileall -q aegis tests scripts benchmarks/bfcl/aegis_bfcl.py

clean:  ## Remove caches, build outputs, and run artifacts
	rm -rf artifacts *.sqlite .pytest_cache **/__pycache__ *.egg-info build dist
	find . -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true

docker-build:  ## Build the Docker image
	docker build -t aegis:latest .

docker-bench:  ## Run the benchmark inside Docker
	docker run --rm -v $(PWD)/artifacts:/app/artifacts aegis:latest
