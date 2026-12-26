import json

import pytest

from scr.agent import (
    FileCache,
    apply_command,
    file_line,
    make_episode,
    oracle_reply,
    run_agent,
    run_episode,
)
from scr.engine import Engine
from scr.models import tiny_engine
from scr.protocol import kl_divergence


@pytest.fixture(scope="module")
def engine():
    return tiny_engine()


def test_apply_command_cases():
    lines = [file_line("A-100", "11111"), file_line("B-200", "22222")]
    new, idx, rem, ins, ok = apply_command(lines, "SET B-200 33333")
    assert (idx, rem, ins, ok) == (1, 1, 1, True)
    assert new[1] == file_line("B-200", "33333")
    new, idx, _, ins, ok = apply_command(lines, "set c-300 44444")
    assert (idx, ins, ok) == (2, 1, True)
    assert new[-1] == file_line("C-300", "44444")
    new, idx, rem, ins, ok = apply_command(lines, "DELETE A-100")
    assert (idx, rem, ins, ok) == (0, 1, 0, True)
    assert new == lines[1:]
    assert apply_command(lines, "DELETE Z-999")[1:] == (None, 0, 0, True)
    assert apply_command(lines, "I think we should update it")[4] is False
    assert apply_command(lines, "SET A-100")[4] is False


def test_episode_shape():
    ep = make_episode(0)
    assert len(ep.events) == 40
    assert len(ep.questions) == 10
    assert len(set(ep.questions)) == 10
    assert all(k in ep.truth for k in ep.questions)
    assert ep.changed <= set(ep.questions)
    lines: list[str] = []
    for ev in ep.events:
        lines = apply_command(lines, oracle_reply(ev))[0]
    assert sorted(lines) == sorted(file_line(k, v) for k, v in ep.truth.items())


def test_exact_file_cache_matches_fresh_prefill(engine: Engine):
    tok = engine.tokenizer
    head = tok.encode("HEAD\n")
    lines = [file_line(f"A-{i}00", f"{i}1111") for i in range(1, 6)]
    exact = FileCache(engine, head, lines, scr=False)
    scr = FileCache(engine, head, lines, scr=True)
    new, idx, rem, ins, _ = apply_command(lines, "DELETE A-200")
    assert idx is not None
    exact.edit(new, idx, rem, ins)
    scr.edit(new, idx, rem, ins)
    fresh = FileCache(engine, head, new, scr=False)
    q = tok.encode("Q?")
    ref, _ = engine.answer(fresh.segs, q)
    got, _ = engine.answer(exact.segs, q)
    assert kl_divergence(ref, got) < 1e-6
    assert sum(len(s) for s in scr.segs) == sum(len(s) for s in fresh.segs)


def test_episode_rows_and_resume(engine, tmp_path, monkeypatch):
    import scr.agent as agent

    monkeypatch.setattr(
        agent, "make_episode", lambda e: make_episode(e, lockers=6, changes=4, questions=3)
    )
    rows = run_episode(engine, agent.make_episode(0), window=4, summarize_at=6)
    pols = {r["policy"] for r in rows}
    assert len(pols) == 8
    oracle = [r for r in rows if r["policy"] == "oracle_edit_exact"]
    info = oracle[0]["episode_info"]
    assert info["valid_commands"] == info["events"]
    assert info["file_facts_correct"] == info["facts_alive"]
    assert (
        info["edit_tokens_scr"] <= info["edit_tokens_prefix_reuse"] <= info["edit_tokens_no_reuse"]
    )
    out = tmp_path / "agent.jsonl"
    monkeypatch.setattr(
        agent, "run_episode", lambda eng, ep: [{"model": eng.name, "episode": ep.episode}]
    )
    assert run_agent(engine, out, range(2)) == (2, 0)
    assert run_agent(engine, out, range(3)) == (1, 0)
    assert len(out.read_text().splitlines()) == 3
    assert json.loads(out.read_text().splitlines()[0])["episode"] == 0
