"""Generate the self-contained Colab notebook that runs the SCR sweep on a 7B model.

The repository is not on GitHub, so the notebook cannot clone it. Instead every source file the
sweep needs is copied into a ``%%writefile`` cell at generation time. Rerun this script after
changing anything in ``src/scr`` and the notebook picks the change up.

The model-loading cell is separate and tagged ``load-model`` so the tests can swap in the tiny
random engine and run the real source and sweep cells on a CPU.
"""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "scr"
DEFAULT_OUT = ROOT / "notebooks" / "colab_scr_sweep.ipynb"

# Only the backend-neutral files and the torch engine: the MLX engine would fail to import.
SOURCES = ("__init__.py", "protocol.py", "tasks.py", "sweep.py", "torch_engine.py")
OUTPUT_FILE = "scr_colab_rows.jsonl"
MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
MODEL_NAME = "qwen-7b"

INTRO = f"""# Suffix Cache Reuse sweep on a 7B model

This notebook runs the same edit sweep as the local MLX study, on `{MODEL_REPO}` in bf16 on
one GPU. It is self-contained: the cells below write the `scr` package to disk, load the model,
run `scr.tasks.grid(seeds=range(2))` and append raw rows to `{OUTPUT_FILE}`.

Use a GPU runtime with at least 24 GB (L4 or A100). Rerunning the sweep cell skips cases that
are already in the file, so a stopped run can be resumed while the runtime is alive.
"""

INSTALL = """%pip install -q "transformers=={transformers}" "accelerate>=1.1.0" "numpy>=2,<3"
import os

os.makedirs("scr", exist_ok=True)
"""

LOAD = f"""# Swap this cell to change the model. CASE_LIMIT = 2 gives a quick dry run.
import torch

from scr.torch_engine import load_torch_engine

assert torch.cuda.is_available(), "Pick a GPU runtime: Runtime > Change runtime type"
GPU_NAME = torch.cuda.get_device_name(0)
engine = load_torch_engine("{MODEL_REPO}", name="{MODEL_NAME}")
CASE_LIMIT = None
GPU_NAME, str(engine.device)
"""

RUN = f"""import logging
from pathlib import Path

import scr.sweep as sweep
from scr.tasks import grid

logging.basicConfig(level=logging.INFO)
OUT = Path("{OUTPUT_FILE}")
HARDWARE = "colab-" + GPU_NAME.lower().replace(" ", "-")
_local_machine = sweep.machine


def colab_machine():
    # Rows keep the local schema; only the hardware label changes.
    return _local_machine() | {{"hardware": HARDWARE}}


sweep.machine = colab_machine
engine.name = "{MODEL_NAME}"
cases = grid(seeds=range(2))
if CASE_LIMIT:
    cases = cases[:CASE_LIMIT]
ran, left = sweep.run_sweep(engine, cases, OUT)
f"ran {{ran}} cases now, {{left}} left, of {{len(cases)}}"
"""

FINAL = f"""# Output: {OUTPUT_FILE}
from pathlib import Path

try:
    from google.colab import files

    files.download("{OUTPUT_FILE}")
except ImportError:
    pass
rows = sum(1 for line in Path("{OUTPUT_FILE}").read_text().splitlines() if line.strip())
message = (
    f"{OUTPUT_FILE} holds {{rows}} rows. Copy it into results/colab/ in the repository, "
    "then run `make results`."
)
message
"""


def _lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def _cell(kind: str, text: str, tag: str, cell_id: str | None = None) -> dict[str, Any]:
    """One nbformat 4.5 cell; the tag lets tests find cells by role rather than by index.

    Hand-written cells drop the final newline, as Jupyter stores them, so ruff's notebook
    formatter accepts them. Source cells keep the file text byte for byte.
    """
    if tag != "write-source":
        text = text.rstrip("\n")
    cell: dict[str, Any] = {
        "cell_type": kind,
        "id": cell_id or tag,
        "metadata": {"tags": [tag]},
        "source": _lines(text),
    }
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def source_cell(name: str) -> dict[str, Any]:
    """A ``%%writefile`` cell holding the exact current text of ``src/scr/<name>``."""
    body = (SRC / name).read_text()
    stem = name.removesuffix(".py").strip("_").replace("_", "-")
    return _cell("code", f"%%writefile scr/{name}\n{body}", "write-source", f"source-{stem}")


def build_notebook() -> dict[str, Any]:
    cells = [
        _cell("markdown", INTRO, "intro"),
        _cell("code", INSTALL.format(transformers=version("transformers")), "install"),
        *(source_cell(name) for name in SOURCES),
        _cell("code", LOAD, "load-model"),
        _cell("code", RUN, "run-sweep"),
        _cell("code", FINAL, "output"),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }


def write_notebook(out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build_notebook(), indent=1) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="notebook path to write")
    args = parser.parse_args(argv)
    path = write_notebook(args.out)
    print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
