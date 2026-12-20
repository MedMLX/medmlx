.DEFAULT_GOAL := qa
.PHONY: check-env loc clean
TESTS ?= tests
CORE_TESTS ?= packages/core/tests
PYTEST_ARGS ?=
SOURCE_DIRS ?= src tests tools/readme_memory.py tools/provider_index.py tools/extraction/tests
export PYTHONNOUSERSITE := 1
PYTHON ?= .venv/bin/python

.PHONY: readme-memory env lint typecheck test qa qa-core test-core test-extract env-convert qa-convert test-convert qualify-convert

RUN := $(PYTHON)

env:
	uv lock --check
	uv sync --locked --extra all --extra mcp

check-env:
	@command -v "$(PYTHON)" >/dev/null || { echo "Missing project Python: run make env explicitly, or set PYTHON to its existing interpreter" >&2; exit 1; }

lint: check-env
	$(RUN) -m ruff check src tests tools/check_compatibility.py tools/readme_memory.py tools/provider_index.py tools/extraction/tests

typecheck: check-env
	@command -v node >/dev/null || { echo "Maintained host Node is required for Pyright" >&2; exit 1; }
	PYRIGHT_PYTHON_NODEJS_WHEEL=0 PYRIGHT_PYTHON_GLOBAL_NODE=1 $(PYTHON) -m pyright --project . --warnings --pythonpath "$(PYTHON)"
	$(RUN) -m ruff check --select TID251,ANN401 --ignore-noqa src tests typings tools/readme_memory.py tools/provider_index.py tools/extraction/tests

test: check-env
	$(RUN) -m pytest $(TESTS) $(PYTEST_ARGS)

test-extract: check-env
	$(RUN) -m unittest discover -s tools/extraction/tests

qa: lint typecheck

qa-core: check-env
	cd packages/core && "$(abspath $(PYTHON))" -m ruff check .
	$(RUN) -m ruff check --config packages/core/pyproject.toml --select TID251,ANN401 --ignore-noqa packages/core/src packages/core/scripts packages/core/tests
	@command -v node >/dev/null || { echo "Maintained host Node is required for Pyright" >&2; exit 1; }
	PYRIGHT_PYTHON_NODEJS_WHEEL=0 PYRIGHT_PYTHON_GLOBAL_NODE=1 $(PYTHON) -m pyright --project packages/core --pythonpath "$(PYTHON)" --warnings

test-core: check-env
	$(RUN) -m pytest -c packages/core/pyproject.toml $(CORE_TESTS) $(PYTEST_ARGS)

env-convert:
	$(MAKE) -C conversion env

qa-convert:
	$(MAKE) -C conversion qa

test-convert:
	$(MAKE) -C conversion test

qualify-convert:
	$(MAKE) -C conversion qualify

loc:
	@find $(wildcard $(SOURCE_DIRS)) -type f \( -name '*.py' -o -name '*.pyi' -o -name '*.sh' -o -name '*.ts' -o -name '*.tsx' -o -name '*.js' -o -name '*.jsx' -o -name '*.rs' \) -print0 | xargs -0 wc -l

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -name .venv -prune -o -type d -name __pycache__ -prune -exec rm -rf {} +

# Rebuild the memory table in docs/models.md from the versions uv.lock resolves.
readme-memory:
	uv run --locked --isolated --extra all --extra mcp python tools/readme_memory.py

# Only the locked provider distributions supply offline install hints.
.PHONY: provider-index check-provider-index
PROVIDER_INDEX = uv run --locked --isolated --no-dev --extra all python tools/provider_index.py
provider-index:
	$(PROVIDER_INDEX)

check-provider-index:
	$(PROVIDER_INDEX) --check

# Install wheels outside the workspace. The published check gates the minimum core.
.PHONY: test-published test-candidate test-all-candidates
test-published: check-env
	$(RUN) tools/check_compatibility.py

test-candidate: check-env
	$(RUN) tools/check_compatibility.py --local-core

LOCAL_PROVIDERS ?= nnunet-mlx totalsegmentator-mlx musclemap-mlx synthseg-mlx \
	segresnet-mlx unest-mlx swin-unetr-mlx mlx-segment-ct mlx-radiomics

# Generate offline references from the provider checkout, using the candidate core.
NNUNET_DIR ?= ../nnunet-mlx
EXPORT_CATALOG = PYTHONPATH="$(NNUNET_DIR)/src:packages/core/src" "$(PYTHON)" \
    "$(NNUNET_DIR)/scripts/export_checkpoints.py" src/medmlx/_nnunet.json

.PHONY: catalog check-catalog
catalog:
	$(EXPORT_CATALOG)

check-catalog:
	$(EXPORT_CATALOG) --check

test-all-candidates: check-env
	@test -n "$(strip $(LOCAL_PROVIDERS))" || { echo "Set LOCAL_PROVIDERS to sibling provider repo names or paths" >&2; exit 1; }
	$(RUN) tools/check_compatibility.py --local-providers $(LOCAL_PROVIDERS)

.PHONY: test-providers
test-providers: check-env
	MEDMLX_CHECK_DECLARATIONS=1 $(RUN) -m pytest tests/test_providers.py $(PYTEST_ARGS)
