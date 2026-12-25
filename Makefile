.PHONY: setup data test lint run

setup:
	python3 -m venv .venv
	.venv/bin/pip install -e '.[dev]'
	.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu

data:
	.venv/bin/python scripts/download_data.py

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check .

run:
	@echo 'Pipeline is not implemented yet.'
