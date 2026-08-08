# Reproducibility entrypoints. The demo runs on a reviewer's machine, so every
# step below must work from a clean checkout with no undocumented manual setup.

PY := .venv/bin/python
VENV := .venv

.DEFAULT_GOAL := help
.PHONY: help bootstrap ingest index reindex serve ask ask-bedrock compare bedrock-check costs preflight test test-all lint typecheck check clean clean-index clean-usage eval-retrieval eval eval-all scan-corpus security-check

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

bootstrap:  ## One-command setup: pinned Python 3.12 + all dependencies
	@command -v uv >/dev/null 2>&1 || { echo "uv not found. Install: brew install uv"; exit 1; }
	uv python install 3.12
	uv venv --python 3.12
	uv pip install -e ".[dev]"
	@echo ""
	@echo "Next: ollama pull qwen2.5:7b-instruct  &&  make ingest"

ingest:  ## Rebuild the index from the dataset (full rebuild, idempotent)
	$(PY) -m crm_assistant.ingest --pretty

index:  ## Build the hybrid retrieval index (BM25 + vectors) from the chunks
	$(PY) -m crm_assistant.retrieval

reindex: ingest index  ## Full rebuild after the dataset changes

serve:  ## Start the HTTP API on :8000 (docs at /docs)
	$(PY) -m uvicorn crm_assistant.api:app --host 127.0.0.1 --port 8000

ask:  ## Interactive CLI session (local mode)
	$(PY) -m crm_assistant.cli

ask-bedrock:  ## Interactive CLI session against AWS Bedrock
	$(PY) -m crm_assistant.cli --mode bedrock

compare:  ## Same question, both modes, identical retrieval: make compare Q="..."
	$(PY) -m crm_assistant.cli --compare $(Q)

bedrock-check:  ## Verify Bedrock with one real 1-token call (~$$0.00002)
	$(PY) scripts/preflight.py --probe

costs:  ## Measured AWS spend so far, from the usage ledger
	@$(PY) -c "from crm_assistant.generation.ledger import report; print(report())"

eval-retrieval:  ## Measure hybrid vs dense-only vs sparse-only recall
	$(PY) eval/retrieval_eval.py

# EVAL_MODE=local (default) | bedrock | compare. A Bedrock run costs ~$0.12.
# Deliberately not called MODE: make exports command-line variables into the
# environment, and MODE is the application's own setting -- `make eval MODE=compare`
# would quietly set the assistant's default mode to a value that is not a mode.
EVAL_MODE ?= local
eval:  ## Answer-level evaluation, 8 categories: make eval [EVAL_MODE=compare]
	$(PY) eval/answer_eval.py --mode $(EVAL_MODE) --json eval/report_$(EVAL_MODE).json

eval-all: eval-retrieval eval  ## Retrieval recall + answer quality

scan-corpus:  ## Injection patterns and source disagreements in the dataset
	@$(PY) scripts/scan_corpus.py

security-check:  ## Verify the Part 6 security requirements mechanically
	@$(PY) scripts/security_check.py

preflight:  ## Check this machine can actually run a demo (no AWS calls)
	$(PY) scripts/preflight.py

test:  ## Deterministic tests only (no LLM, no AWS, no network)
	$(PY) -m pytest -q

test-all:  ## Include e2e tests that need a running Ollama
	$(PY) -m pytest -q -m "not aws"

lint:  ## Style and import hygiene
	$(PY) -m ruff check src tests scripts eval

typecheck:  ## Strict static typing on application code
	$(PY) -m mypy src

check: lint typecheck test security-check  ## Everything CI would run

clean-index:  ## Drop the generated index (rebuild with `make ingest`)
	rm -rf .index

clean-usage:  ## Reset the local Bedrock spend ledger (does NOT touch AWS)
	rm -rf .usage

clean: clean-index clean-usage  ## Also drop caches and the virtualenv
	rm -rf $(VENV) .pytest_cache .mypy_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	@echo ""
	@echo "Local artefacts removed. AWS teardown is separate -- see iam/README.md:"
	@echo "  delete the IAM access key and user created for Bedrock mode."
