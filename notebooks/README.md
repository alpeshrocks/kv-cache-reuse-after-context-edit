# Colab notebook

`colab_scr_sweep.ipynb` runs the edit sweep on `Qwen/Qwen2.5-7B-Instruct`, a model too large
for the Mac the local study runs on. It uses the PyTorch backend in `src/scr/torch_engine.py`
instead of MLX. The cases, policies and row schema are the same as the local runs.

Do not edit the notebook by hand. It is generated from the files in `src/scr/`:

```bash
uv run python scripts/build_colab_notebook.py
```

Rerun that after any change to `protocol.py`, `tasks.py`, `sweep.py` or `torch_engine.py`.
`tests/test_colab_builder.py` checks that the inlined files match the sources and runs the
notebook's sweep cell on a tiny random model.

## What it does

1. Installs the pinned `transformers` version used locally, plus `accelerate` and `numpy`.
   It uses the PyTorch that Colab already has (transformers needs 2.6 or newer).
2. Writes the `scr` package (`__init__.py`, `protocol.py`, `tasks.py`, `sweep.py`,
   `torch_engine.py`) from inline `%%writefile` cells. The repository is not on GitHub, so
   nothing is cloned.
3. Downloads and loads the 7B model from Hugging Face in bf16 on the GPU (float16 on a GPU
   without bf16). This is the only cell that names the model; swap it to try another
   Qwen2-family model. Set `CASE_LIMIT = 2` there for a quick dry run.
4. Runs `scr.tasks.grid(seeds=range(2))` through `scr.sweep.run_sweep` and appends raw rows to
   `scr_colab_rows.jsonl`, one case at a time. Each row has `"model": "qwen-7b"` and
   `"hardware": "colab-<gpu name>"`, for example `colab-nvidia-l4`. Rerunning the cell skips
   cases already in the file.
5. The last cell prints the row count, names the output file and offers it as a download.

## GPU

A 7B model in bf16 needs about 16 GB for its weights alone, plus room for the KV cache and
activations. Pick an **L4 (24 GB)** or an **A100**. A **T4 (16 GB) is not enough** in bf16 and
cannot run bf16 natively.

## Expected time (an estimate, not measured)

The grid is 90 cases (3 edit types x 5 positions x 3 sizes x 2 seeds). That gives 150
questions, each answered under 5 policies: 750 answer calls and 750 rows. Each memory file is
about 1,000 tokens with the Qwen2.5 tokenizer, so a case prefills about 3,000 tokens across
its policies and decodes a few tokens per answer.

From those counts, I expect roughly 10 to 15 minutes of sweep on an L4 and 5 to 8 on an A100,
plus 5 to 10 minutes to download and load the model. Plan for about 30 minutes on an L4. These
numbers are estimates from the case count, not timings; the real per-case time is recorded in
each row's `case_seconds`.

## Getting the results back

1. When the last cell finishes, download `scr_colab_rows.jsonl` (the cell starts the download;
   the Colab file browser works too).
2. Copy it into `results/colab/scr_colab_rows.jsonl` in the repository.
3. Run `make report`. The Colab table reads that file when it is present and says "not yet
   run" when it is absent.

Colab deletes local files when the runtime is recycled. If a long run might be cut off,
download the partial file first; the rows are complete per case, and a rerun in a fresh
runtime can start from a copy uploaded back into the working folder.
