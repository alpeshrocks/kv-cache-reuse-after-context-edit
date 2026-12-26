.PHONY: setup lint typecheck test check results report demo notebook

THREADS := OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4

setup:  ## install dependencies (add --extra colab for the PyTorch backend tests)
	uv sync --extra colab

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	$(THREADS) uv run --extra colab pytest

check: lint typecheck test

results:  ## rerun every measurement that is missing, then rebuild the tables
	sh scripts/results.sh

report:  ## rebuild results/RESULTS.md and the README tables from stored rows
	uv run scr report

demo:  ## one edit, five cache policies; uses the local Qwen 0.5B weights if present
	uv run scr demo

notebook:  ## regenerate the self-contained Colab notebook from src/
	uv run python scripts/build_colab_notebook.py
