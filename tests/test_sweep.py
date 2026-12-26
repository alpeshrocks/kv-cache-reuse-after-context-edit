import json

import pytest

from scr.models import tiny_engine
from scr.sweep import POLICIES, build_policies, run_case, run_sweep
from scr.tasks import make_case


@pytest.fixture(scope="module")
def engine():
    return tiny_engine()


def _len(engine, facts):
    return sum(len(engine.tokenizer.encode(f.line())) for f in facts)


@pytest.mark.parametrize("edit_type", ["update", "insert", "delete"])
def test_prefill_counts_match_policy_definitions(engine, edit_type):
    c = make_case(edit_type, 0.5, 2, seed=1, n_lines=12)
    b = build_policies(engine, c)
    assert b["full"].prefill_tokens == b["full"].context_tokens
    assert b["prefix"].prefill_tokens == _len(engine, c.new[c.start :])
    assert b["scr_rope"].prefill_tokens == _len(engine, c.new[c.start : c.start + c.inserted])
    assert b["scr_norope"].prefill_tokens == b["scr_rope"].prefill_tokens
    assert b["append"].prefill_tokens == _len(engine, c.appended)
    for name in ("prefix", "scr_rope", "scr_norope"):
        assert b[name].context_tokens == b["full"].context_tokens
    if edit_type == "delete":
        assert b["scr_rope"].prefill_tokens == 0


def test_run_case_rows(engine):
    rows = run_case(engine, make_case("insert", 0.3, 1, seed=0, n_lines=10), max_new=2)
    assert len(rows) == 2 * len(POLICIES)
    by = {(r["policy"], r["query_kind"]): r for r in rows}
    assert by[("full", "edited")]["kl_vs_full"] == 0.0
    assert by[("prefix", "edited")]["kl_vs_full"] < 1e-4
    assert by[("prefix", "edited")]["top1_agrees_full"]
    assert all(r["shared_machine"] for r in rows)


def test_sweep_resumes(engine, tmp_path):
    out = tmp_path / "rows.jsonl"
    cases = [make_case("delete", p, 1, 0, n_lines=8) for p in (0.1, 0.9)]
    assert run_sweep(engine, cases[:1], out, max_new=1) == (1, 0)
    assert run_sweep(engine, cases, out, max_new=1) == (1, 0)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len({r["case_id"] for r in rows}) == 2
    assert run_sweep(engine, cases, out, max_seconds=-1) == (0, 0)
