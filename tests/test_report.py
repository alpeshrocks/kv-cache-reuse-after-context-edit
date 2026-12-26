import json

import pytest

from scr.cli import main
from scr.models import tiny_engine
from scr.report import build, frac, replace_block, wilson, write_report
from scr.sweep import run_case
from scr.tasks import make_case

README = """# x

<!-- sweep:begin -->
old
<!-- sweep:end -->

<!-- agent:begin -->
old
<!-- agent:end -->

<!-- colab:begin -->
old
<!-- colab:end -->
"""


@pytest.fixture(scope="module")
def rows():
    eng = tiny_engine()
    out = []
    for p in (0.1, 0.9):
        for t in ("update", "delete"):
            out += run_case(eng, make_case(t, p, 1, 0, n_lines=8), max_new=1)
    return out


def _agent_rows(model: str, episodes: int) -> list[dict]:
    info_edit = {
        "valid_commands": 3,
        "events": 4,
        "file_facts_correct": 2,
        "facts_alive": 3,
        "decision_prompt_tokens": 100,
        "decode_tokens": 20,
        "edit_tokens_prefix_reuse": 50,
        "edit_tokens_scr": 10,
        "edit_tokens_no_reuse": 90,
    }
    info_base = {"prefill_tokens": 70, "decode_tokens": 5}
    out = []
    for e in range(episodes):
        for pol in ("self_edit_exact", "self_edit_scr_rope", "window", "summarize"):
            info = info_base if pol in ("window", "summarize") else info_edit
            out.append(
                {
                    "model": model,
                    "episode": e,
                    "policy": pol,
                    "changed": e == 0,
                    "correct": pol != "window",
                    "episode_info": info,
                }
            )
    return out


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_wilson_and_frac():
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi
    assert wilson(0, 0) == (0.0, 0.0)
    assert frac(0, 0) == "no rows"
    assert frac(3, 4).startswith("3 of 4 (75%")


def test_empty_results_say_not_yet_run(tmp_path):
    blocks = build(tmp_path)
    assert blocks["sweep"].endswith("not yet run")
    assert blocks["agent"] == "not yet run"
    assert blocks["colab"].endswith("not yet run")


def test_partial_run_is_labelled_partial(tmp_path, rows):
    for r in rows:
        r["model"] = "qwen-0.5b"
    _write(tmp_path / "sweep.jsonl", rows)
    _write(tmp_path / "agent.jsonl", _agent_rows("qwen-1.5b", 1))
    readme = tmp_path / "README.md"
    readme.write_text(README)
    assert write_report(tmp_path, readme)
    text = readme.read_text()
    assert "qwen-0.5b: 4 of 135 planned cases (partial)" in text
    assert "1 of 6 planned episodes (partial)" in text
    assert "SCR, keys re-rotated" in text
    assert "not yet run" in text  # no colab rows yet
    assert "<!-- sweep:end -->" in text
    assert (tmp_path / "RESULTS.md").exists()
    assert not write_report(tmp_path, readme)  # idempotent


def test_complete_run_and_colab_rows(tmp_path, rows, monkeypatch):
    import scr.report as report

    monkeypatch.setitem(report.PLANNED_CASES, "qwen-0.5b", 4)
    for r in rows:
        r["model"] = "qwen-0.5b"
    _write(tmp_path / "sweep.jsonl", rows)
    colab = [dict(r, model="qwen-7b", hardware="colab-nvidia-l4") for r in rows]
    _write(tmp_path / "colab" / "scr_colab_rows.jsonl", colab)
    _write(tmp_path / "agent.jsonl", _agent_rows("qwen-1.5b", 6))
    blocks = build(tmp_path)
    assert "4 of 4 planned cases (complete)" in blocks["sweep"]
    assert "6 of 6 planned episodes (complete)" in blocks["agent"]
    assert "qwen-7b: 4 of 90 planned cases (partial)" in blocks["colab"]
    assert "130 (10 on edits)" in blocks["agent"]
    assert "with SCR" in blocks["agent_notes"]


def test_replace_block_and_cli(tmp_path):
    assert "new" in replace_block(README, "sweep", "new")
    readme = tmp_path / "README.md"
    readme.write_text(README)
    assert main(["report", "--results", str(tmp_path), "--readme", str(readme)]) == 0
