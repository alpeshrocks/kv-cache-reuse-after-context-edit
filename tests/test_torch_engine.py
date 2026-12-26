"""The PyTorch backend must behave like the MLX one, checked on a tiny float32 Qwen2."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb  # noqa: E402

from scr.sweep import POLICIES, run_case  # noqa: E402
from scr.tasks import make_case  # noqa: E402
from scr.torch_engine import (  # noqa: E402
    ByteTokenizer,
    HFTokenizer,
    Segment,
    rotate,
    tiny_torch_engine,
)

TEXT = "The quick brown fox jumps over the lazy dog, then naps in the warm sun."


@pytest.fixture(scope="module")
def engine():
    return tiny_torch_engine(seed=0, layers=2)


def test_prefix_reuse_matches_one_shot(engine) -> None:
    toks = engine.tokenizer.encode(TEXT)
    whole, logits = engine.prefill(toks)
    head, _ = whole.split([20, len(toks) - 20])
    tail, logits2 = engine.prefill(toks[20:], [head])
    assert tail.pos0 == 20
    torch.testing.assert_close(logits2, logits, rtol=1e-5, atol=1e-5)
    for li in range(engine.n_layers):
        torch.testing.assert_close(
            torch.cat([head.keys[li], tail.keys[li]], dim=2), whole.keys[li], rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            torch.cat([head.values[li], tail.values[li]], dim=2),
            whole.values[li],
            rtol=1e-5,
            atol=1e-5,
        )


def test_split_rejects_wrong_lengths(engine) -> None:
    seg, _ = engine.prefill(engine.tokenizer.encode("abc"))
    with pytest.raises(ValueError, match="lengths sum"):
        seg.split([1, 1])


@pytest.mark.parametrize("delta", [7, -5, 300])
def test_rotation_composes_with_model_rope(engine, delta: int) -> None:
    torch.manual_seed(1)
    head_dim = engine.hidden // engine.n_heads
    x = torch.randn(1, engine.n_kv_heads, 6, head_dim)
    rope = engine.model.model.rotary_emb
    pos = torch.arange(400, 406)[None]

    def at(p: torch.Tensor) -> torch.Tensor:
        cos, sin = rope(x, p)
        _, k = apply_rotary_pos_emb(x, x, cos, sin)
        out: torch.Tensor = k
        return out

    moved = rotate(at(pos), delta, engine.inv_freq)
    torch.testing.assert_close(moved, at(pos + delta), rtol=1e-4, atol=1e-4)


def test_rotation_keeps_dtype(engine) -> None:
    x = torch.randn(1, 2, 3, 16, dtype=torch.bfloat16)
    assert rotate(x, 3, engine.inv_freq).dtype == torch.bfloat16
    assert rotate(x, 0, engine.inv_freq) is x


def test_deletion_rope_fix_matches_fresh_layer0_keys(engine) -> None:
    # Layer-0 keys depend only on the token and its position, so after a deletion the shifted
    # suffix must equal a fresh prefill exactly when its keys are re-rotated.
    a = engine.tokenizer.encode("Alpha line one.\n")
    b = engine.tokenizer.encode("Bravo line two, to be deleted.\n")
    c = engine.tokenizer.encode("Charlie line three survives.\n")
    whole, _ = engine.prefill(a + b + c)
    sa, _, sc = whole.split([len(a), len(b), len(c)])
    fresh, _ = engine.prefill(a + c)
    want = fresh.keys[0][:, :, len(a) :, :]
    fixed = engine.materialize([sa, sc], rope_fix=True).layers[0].keys[:, :, len(a) :, :]
    stale = engine.materialize([sa, sc], rope_fix=False).layers[0].keys[:, :, len(a) :, :]
    torch.testing.assert_close(fixed, want, rtol=1e-4, atol=1e-4)
    assert (stale - want).abs().max().item() > 1e-2


def test_materialize_does_not_mutate_segments(engine) -> None:
    seg, _ = engine.prefill(engine.tokenizer.encode(TEXT))
    head, tail = seg.split([10, len(seg) - 10])
    before = tail.keys[0].clone()
    engine.answer([head, tail], engine.tokenizer.encode("?"), max_new=2)
    torch.testing.assert_close(tail.keys[0], before, rtol=0, atol=0)


def test_answer_types_and_counter(engine) -> None:
    engine.counter.by_tag.clear()
    seg, _ = engine.prefill(engine.tokenizer.encode(TEXT), tag="ctx")
    calls = engine.counter.calls
    logp, out = engine.answer([seg], engine.tokenizer.encode("Q?"), max_new=3)
    assert isinstance(logp, np.ndarray)
    assert logp.dtype == np.float64
    assert logp.shape == (257,)
    assert np.isclose(np.exp(logp).sum(), 1.0)
    assert all(isinstance(t, int) for t in out)
    assert len(out) <= 3
    assert engine.counter.calls == calls + 1
    assert engine.counter.by_tag["ctx"] == len(seg)
    assert engine.counter.by_tag["query"] == 2
    assert engine.counter.prefill_flops > 0


def test_answer_stops_at_eos(engine, monkeypatch: pytest.MonkeyPatch) -> None:
    seg, _ = engine.prefill(engine.tokenizer.encode(TEXT))
    query = engine.tokenizer.encode("Q?")
    _, out = engine.answer([seg], query, max_new=1)
    assert out, "the random model should not pick end of sequence first"
    first = out[0]

    class StopOnFirst(ByteTokenizer):
        @property
        def eos_ids(self) -> set[int]:
            return {0, first}

    monkeypatch.setattr(engine, "tokenizer", StopOnFirst())
    _, stopped = engine.answer([seg], query, max_new=4)
    assert stopped == []


def test_answer_stops_at_stop_text(engine) -> None:
    seg, _ = engine.prefill(engine.tokenizer.encode(TEXT))
    query = engine.tokenizer.encode("Q?")
    _, out = engine.answer([seg], query, max_new=1, stop_text="")
    assert out
    stop = engine.tokenizer.decode(out)
    _, stopped = engine.answer([seg], query, max_new=6, stop_text=stop)
    assert stopped == out


def test_hf_tokenizer_adds_im_end() -> None:
    class Fake:
        eos_token_id = 7
        unk_token_id = None

        def convert_tokens_to_ids(self, token: str) -> int:
            return 9 if token == "<|im_end|>" else -1

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            assert not add_special_tokens
            return [ord(ch) for ch in text]

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(i) for i in ids)

    tok = HFTokenizer(Fake())
    assert tok.eos_ids == {7, 9}
    assert tok.decode(tok.encode("hi")) == "hi"


def test_run_case_end_to_end(engine) -> None:
    case = make_case("insert", 0.5, 2, seed=0, n_lines=6)
    rows = run_case(engine, case, max_new=4)
    assert {r["policy"] for r in rows} == set(POLICIES)
    assert len(rows) == len(case.queries) * len(POLICIES)
    by_policy = {r["policy"]: r for r in rows if r["query_kind"] == "suffix"}
    assert by_policy["full"]["kl_vs_full"] == 0.0
    assert by_policy["scr_rope"]["prefill_tokens"] < by_policy["full"]["prefill_tokens"]
    assert by_policy["scr_norope"]["prefill_tokens"] == by_policy["scr_rope"]["prefill_tokens"]
    assert all(r["model"] == "tiny-random-torch" for r in rows)


def test_segment_len() -> None:
    seg = Segment(tokens=[1, 2, 3], keys=[], values=[], pos0=4)
    assert len(seg) == 3
