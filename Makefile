.PHONY: setup data test lint run run-fast

setup:
	@if ! python3 -m venv .venv; then \
		python3 -m venv --without-pip .venv || exit 1; \
		bootstrap=$$(mktemp) || exit 1; \
		trap 'rm -f "$$bootstrap"' EXIT; \
		curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$$bootstrap" || exit 1; \
		.venv/bin/python "$$bootstrap" || exit 1; \
	fi
	.venv/bin/pip install -e '.[dev]'
	.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu

data:
	.venv/bin/python scripts/download_data.py

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check .

run:
	.venv/bin/python scripts/run_pipeline.py

run-fast:
	.venv/bin/python scripts/run_pipeline.py --fast
