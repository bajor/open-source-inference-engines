# Local gate; CI runs `make check`. Tools come from requirements-dev.txt: make
# uses .venv when it exists, so local runs match CI's pinned versions.
# Run `make actionlint` (actionlint 1.7.12) too when workflows change.
VENV ?= .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
export PYTHONPATH := scripts

.PHONY: check python-version lint typecheck test readme readme-check analyses-check online site \
	actionlint

check: python-version lint typecheck test readme-check analyses-check

# CI installs the version in .python-version. Require the same major.minor:
# validation depends on the interpreter's Unicode tables.
python-version:
	@$(PYTHON) -c 'import sys; want = tuple(map(int, open(".python-version").read().split(".")[:2])); sys.exit(0 if sys.version_info[:2] == want else f"Python {want} required, got {sys.version}")'

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
	node --check site/app.js

typecheck:
	# Pass the interpreter: the PyPI pyright wrapper otherwise uses python3 on PATH.
	$(PYTHON) -m pyright --pythonpath "$$($(PYTHON) -c 'import sys; print(sys.executable)')"

test:
	$(PYTHON) -m unittest discover --start-directory tests --verbose

readme:
	$(PYTHON) scripts/build.py

# Validates the catalog and fails when README.md does not match it.
readme-check:
	$(PYTHON) scripts/build.py --check

# Validates analyses/: the queue, the report links and that figures are safe SVG.
analyses-check:
	$(PYTHON) scripts/analyses.py check

# Also checks every repository on GitHub; needs GITHUB_TOKEN=$(gh auth token).
online:
	$(PYTHON) scripts/build.py --check --online

# Builds the GitHub Pages site into _site with current GitHub data; needs GITHUB_TOKEN.
site:
	$(PYTHON) scripts/build.py --check --site _site

actionlint:
	actionlint
