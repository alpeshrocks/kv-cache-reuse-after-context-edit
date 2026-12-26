"""The Colab notebook generator: valid JSON, exact copies of the sources, and a sweep that runs.

The 7B model is never loaded here. The notebook keeps model loading in its own tagged cell, so
the last test swaps that cell for the tiny random engine and runs the real source and sweep
cells in a fresh interpreter.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "build_colab_notebook", ROOT / "scripts" / "build_colab_notebook.py"
    )
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


builder = _load_builder()


@pytest.fixture(scope="module")
def notebook(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    out = tmp_path_factory.mktemp("nb") / "colab.ipynb"
    assert builder.main(["--out", str(out)]) == 0
    nb: dict[str, Any] = json.loads(out.read_text())
    return nb


def _text(cell: dict[str, Any]) -> str:
    return "".join(cell["source"])


def _tagged(nb: dict[str, Any], tag: str) -> list[dict[str, Any]]:
    return [c for c in nb["cells"] if tag in c["metadata"].get("tags", [])]


def _sources(nb: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for cell in _tagged(nb, "write-source"):
        first, _, body = _text(cell).partition("\n")
        magic, path = first.split()
        assert magic == "%%writefile"
        out[path] = body
    return out


def test_valid_nbformat4(notebook: dict[str, Any]) -> None:
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] >= 5
    assert notebook["metadata"]["kernelspec"]["language"] == "python"
    ids = [c["id"] for c in notebook["cells"]]
    assert len(ids) == len(set(ids))
    for cell in notebook["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        assert isinstance(cell["source"], list)
        assert all(isinstance(line, str) for line in cell["source"])
        assert isinstance(cell["metadata"], dict)
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
    # Round-trips as JSON with nothing lost.
    assert json.loads(json.dumps(notebook)) == notebook


def test_inlined_files_equal_current_sources(notebook: dict[str, Any]) -> None:
    sources = _sources(notebook)
    assert sorted(sources) == sorted(f"scr/{name}" for name in builder.SOURCES)
    for name in builder.SOURCES:
        assert sources[f"scr/{name}"] == (ROOT / "src" / "scr" / name).read_text()


def test_no_mlx_and_no_local_paths(notebook: dict[str, Any]) -> None:
    text = json.dumps(notebook)
    assert str(Path.home()) not in text
    assert str(ROOT) not in text
    for body in _sources(notebook).values():
        assert "import mlx" not in body


def test_installs_pinned_transformers(notebook: dict[str, Any]) -> None:
    from importlib.metadata import version

    install = _text(_tagged(notebook, "install")[0])
    assert f'"transformers=={version("transformers")}"' in install


def test_last_cell_names_output(notebook: dict[str, Any]) -> None:
    last = _text(notebook["cells"][-1])
    assert "scr_colab_rows.jsonl" in last
    assert "results/colab/" in last


def test_model_cell_is_separate(notebook: dict[str, Any]) -> None:
    load = _tagged(notebook, "load-model")
    assert len(load) == 1
    assert "Qwen/Qwen2.5-7B-Instruct" in _text(load[0])
    assert "Qwen2.5-7B" not in _text(_tagged(notebook, "run-sweep")[0])


def test_notebook_sweep_runs_on_tiny_engine(notebook: dict[str, Any], tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    for path, body in _sources(notebook).items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body)
    # Stand-in for the load-model cell. Short memory files keep the byte-level tiny model fast;
    # the run cell itself is executed unchanged.
    swap = (
        "from scr.torch_engine import tiny_torch_engine\n"
        "import scr.tasks\n"
        "_grid = scr.tasks.grid\n"
        "scr.tasks.grid = lambda **kw: _grid(n_lines=14, **kw)\n"
        "GPU_NAME = 'Test GPU'\n"
        "engine = tiny_torch_engine()\n"
        "CASE_LIMIT = 1\n"
    )
    script = "\n".join(
        [
            "import sys",
            f"sys.path.insert(0, {str(tmp_path)!r})",
            "import scr",
            f"assert scr.__file__.startswith({str(tmp_path)!r}), scr.__file__",
            swap,
            _text(_tagged(notebook, "run-sweep")[0]),
            _text(_tagged(notebook, "output")[0]),
            "print(message)",
        ]
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["OMP_NUM_THREADS"] = "4"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "results/colab/" in proc.stdout
    rows = [
        json.loads(line) for line in (tmp_path / "scr_colab_rows.jsonl").read_text().splitlines()
    ]
    assert rows
    assert {r["hardware"] for r in rows} == {"colab-test-gpu"}
    assert {r["model"] for r in rows} == {"qwen-7b"}
    assert len({r["case_id"] for r in rows}) == 1
    assert {r["n_lines"] for r in rows} == {14}
    assert {r["policy"] for r in rows} == {"full", "prefix", "scr_rope", "scr_norope", "append"}
