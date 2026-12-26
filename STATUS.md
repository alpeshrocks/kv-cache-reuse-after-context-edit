# Status

Finished. Heavy budget 45 minutes; used about 31 (queue log).

## Done
- results/sweep.jsonl: qwen-0.5b 135 of 135 cases, qwen-1.5b 54 of 54 cases. No duplicate rows.
- results/agent.jsonl: qwen-1.5b 6 of 6 episodes, 80 rows each, no duplicates.
- results/RESULTS.md and README tables rebuilt by `uv run scr report`; README findings and limits written from them.
- `make check`: ruff and format clean, mypy strict clean (12 files), 97 tests pass. `make demo` works offline (docs/demo.txt).
- Colab notebook notebooks/colab_scr_sweep.ipynb regenerated from current src; not run (needs an L4 or A100).

## Next (owner)
- Run the Colab notebook, copy scr_colab_rows.jsonl to results/colab/, run `make report`.
