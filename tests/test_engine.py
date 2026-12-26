import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from scr.engine import ConcatCache, RopeSpec, Segment, rotate
from scr.models import ByteTokenizer, tiny_engine
from scr.protocol import kl_divergence, prefill_flops


@pytest.fixture(scope="module")
def engine():
    return tiny_engine()


@pytest.mark.parametrize("traditional", [False, True])
@pytest.mark.parametrize(("start", "delta"), [(7, -3), (0, 12), (40, -40), (5, 0)])
def test_rotate_moves_keys_by_delta(traditional, start, delta):
    rope = nn.RoPE(32, traditional=traditional, base=10000.0)
    spec = RopeSpec(32, 10000.0, traditional, 1.0)
    x = mx.random.normal((1, 2, 6, 32))
    moved = rotate(rope(x, offset=start), delta, spec)
    assert float(mx.abs(moved - rope(x, offset=start + delta)).max()) < 1e-4


def test_prefix_reuse_matches_one_shot_prefill(engine):
    toks = list(range(1, 80))
    full, logits_full = engine.prefill(toks)
    a, _ = engine.prefill(toks[:30])
    b, logits_b = engine.prefill(toks[30:], [a])
    assert float(mx.abs(logits_full - logits_b).max()) < 1e-4
    for li in range(engine.n_layers):
        assert float(mx.abs(full.keys[li][:, :, 30:] - b.keys[li]).max()) < 1e-4


def test_split_keeps_positions_and_lengths(engine):
    seg, _ = engine.prefill(list(range(1, 21)))
    parts = seg.split([5, 10, 5])
    assert [len(p) for p in parts] == [5, 10, 5]
    assert [p.pos0 for p in parts] == [0, 5, 15]
    with pytest.raises(ValueError, match="lengths sum"):
        seg.split([3, 3])


def test_unedited_splice_is_exact(engine):
    toks = list(range(1, 50))
    seg, _ = engine.prefill(toks)
    q = [3, 4, 5]
    ref, _ = engine.answer([seg], q)
    spliced, _ = engine.answer(seg.split([10, 39]), q)
    assert kl_divergence(ref, spliced) < 1e-6


def test_layer0_keys_after_deletion_need_rerotation(engine):
    # Layer-0 keys depend only on the token and its position, so after deleting a span the
    # re-rotated stale suffix keys must equal freshly computed ones, and unrotated ones must not.
    toks = list(range(1, 61))
    old, _ = engine.prefill(toks)
    head, _gone, tail = old.split([20, 10, 30])
    fresh, _ = engine.prefill(toks[:20] + toks[30:])
    fixed = engine.materialize([head, tail], rope_fix=True)[0].keys
    stale = engine.materialize([head, tail], rope_fix=False)[0].keys
    assert float(mx.abs(fixed - fresh.keys[0]).max()) < 1e-4
    assert float(mx.abs(stale - fresh.keys[0]).max()) > 1e-2


def test_counter_and_flops(engine):
    before = engine.counter.prefill
    engine.prefill([1, 2, 3], tag="t")
    assert engine.counter.prefill - before == 3
    assert engine.counter.by_tag["t"] >= 3
    a = prefill_flops(10, 0, 2, 64, 4, 2, 128)
    assert prefill_flops(10, 100, 2, 64, 4, 2, 128) > a > prefill_flops(5, 0, 2, 64, 4, 2, 128)


def test_mask_and_empty_prefill(engine):
    c = ConcatCache(mx.zeros((1, 2, 4, 8)), mx.zeros((1, 2, 4, 8)))
    m = c.make_mask(3)
    assert m is not None
    assert m.shape == (3, 7)
    assert c.make_mask(1) is None
    with pytest.raises(ValueError, match="nothing"):
        engine.prefill([])
    assert engine.materialize([])[0].offset == 0


def test_kl_and_tokenizer():
    p = np.log(np.array([0.5, 0.25, 0.25]))
    q = np.log(np.array([0.25, 0.5, 0.25]))
    assert kl_divergence(p, p) == pytest.approx(0.0)
    assert kl_divergence(p, q) > 0
    tok = ByteTokenizer()
    assert tok.decode(tok.encode("Locker A-123")) == "Locker A-123"
    assert isinstance(Segment([], [], [], 0), Segment)
