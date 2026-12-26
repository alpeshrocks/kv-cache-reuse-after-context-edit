"""A small KV-cache engine that keeps the cache as a list of token segments.

Keeping segments separate is what makes the three reuse policies easy to state: a policy is
just a choice of which segments to keep and which to prefill again. Each segment remembers the
position its keys were rotated for, so a later splice can either re-rotate them to their new
position (as the Context Language Models paper does) or leave them where they were.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

from scr.protocol import Counter, Tokenizer, prefill_flops, rope_inv_freq


@dataclass
class Segment:
    """KV entries for a run of tokens, rotated as if they started at ``pos0``."""

    tokens: list[int]
    keys: list[mx.array]
    values: list[mx.array]
    pos0: int

    def __len__(self) -> int:
        return len(self.tokens)

    def split(self, lengths: Sequence[int]) -> list[Segment]:
        if sum(lengths) != len(self):
            raise ValueError(f"lengths sum to {sum(lengths)}, segment has {len(self)} tokens")
        out: list[Segment] = []
        start = 0
        for n in lengths:
            out.append(
                Segment(
                    tokens=self.tokens[start : start + n],
                    keys=[k[:, :, start : start + n, :] for k in self.keys],
                    values=[v[:, :, start : start + n, :] for v in self.values],
                    pos0=self.pos0 + start,
                )
            )
            start += n
        return out


class ConcatCache:
    """Per-layer cache that grows by concatenation, so shared prefixes are never mutated."""

    def __init__(self, keys: mx.array | None = None, values: mx.array | None = None) -> None:
        self.keys = keys
        self.values = values
        self.offset = 0 if keys is None else int(keys.shape[2])

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        if self.keys is None or self.values is None:
            self.keys, self.values = keys, values
        else:
            self.keys = mx.concatenate([self.keys, keys], axis=2)
            self.values = mx.concatenate([self.values, values], axis=2)
        self.offset += int(keys.shape[2])
        return self.keys, self.values

    def make_mask(self, n: int, **_: Any) -> mx.array | None:
        if n == 1:
            return None
        rows = mx.arange(self.offset, self.offset + n)[:, None]
        cols = mx.arange(self.offset + n)[None]
        return rows >= cols


@dataclass(frozen=True)
class RopeSpec:
    dims: int
    base: float
    traditional: bool
    scale: float


def rotate(x: mx.array, delta: int, spec: RopeSpec) -> mx.array:
    """Rotate every position of already-rotated keys by the same ``delta`` positions.

    ``nn.RoPE(offset=d)`` rotates token i by d + i, so it cannot shift a block uniformly.
    Rotations compose, so one extra rotation by ``delta`` moves a
    key from position p to p + delta exactly (up to float rounding).
    """
    if delta == 0:
        return x
    half = spec.dims // 2
    inv = rope_inv_freq(spec.dims, spec.base)
    ang = mx.array((delta * spec.scale * inv).astype(np.float32))
    cos, sin = mx.cos(ang), mx.sin(ang)
    xf = x.astype(mx.float32)
    rot, rest = xf[..., : spec.dims], xf[..., spec.dims :]
    if spec.traditional:
        a, b = rot[..., 0::2], rot[..., 1::2]
        ra, rb = a * cos - b * sin, a * sin + b * cos
        rot = mx.stack([ra, rb], axis=-1).reshape(rot.shape)
    else:
        a, b = rot[..., :half], rot[..., half:]
        rot = mx.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)
    out = mx.concatenate([rot, rest], axis=-1) if rest.shape[-1] else rot
    return out.astype(x.dtype)


class Engine:
    def __init__(self, model: Any, tokenizer: Tokenizer, name: str = "model") -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.name = name
        layers = model.layers
        self.n_layers = len(layers)
        attn = layers[0].self_attn
        rope = attn.rope
        self.rope = RopeSpec(
            dims=int(rope.dims),
            base=float(rope.base),
            traditional=bool(rope.traditional),
            scale=float(rope.scale),
        )
        args = model.args
        self.hidden = int(args.hidden_size)
        self.n_heads = int(args.num_attention_heads)
        self.n_kv_heads = int(args.num_key_value_heads)
        self.intermediate = int(args.intermediate_size)
        self.counter = Counter()

    # ----- cost model -------------------------------------------------------------------------
    def prefill_flops(self, n_new: int, n_before: int) -> float:
        return prefill_flops(
            n_new,
            n_before,
            self.n_layers,
            self.hidden,
            self.n_heads,
            self.n_kv_heads,
            self.intermediate,
        )

    # ----- core operations --------------------------------------------------------------------
    def materialize(self, segments: Sequence[Segment], rope_fix: bool = True) -> list[ConcatCache]:
        """Lay segments end to end. With ``rope_fix`` each is re-rotated to where it now sits."""
        if not segments:
            return [ConcatCache() for _ in range(self.n_layers)]
        keys: list[list[mx.array]] = [[] for _ in range(self.n_layers)]
        values: list[list[mx.array]] = [[] for _ in range(self.n_layers)]
        pos = 0
        for seg in segments:
            delta = pos - seg.pos0 if rope_fix else 0
            for li in range(self.n_layers):
                keys[li].append(rotate(seg.keys[li], delta, self.rope))
                values[li].append(seg.values[li])
            pos += len(seg)
        return [
            ConcatCache(mx.concatenate(k, axis=2), mx.concatenate(v, axis=2))
            for k, v in zip(keys, values, strict=True)
        ]

    def prefill(
        self,
        tokens: Sequence[int],
        prefix: Sequence[Segment] = (),
        rope_fix: bool = True,
        tag: str = "prefill",
    ) -> tuple[Segment, mx.array]:
        """Prefill ``tokens`` on top of ``prefix``; return their KV and last-position logits."""
        if not tokens:
            raise ValueError("nothing to prefill")
        cache = self.materialize(prefix, rope_fix)
        start = cache[0].offset
        logits = self.model(mx.array([list(tokens)]), cache=cache)
        last = logits[0, -1].astype(mx.float32)
        n = len(tokens)
        seg = Segment(
            tokens=list(tokens),
            keys=[c.keys[:, :, start:, :] for c in cache if c.keys is not None],
            values=[c.values[:, :, start:, :] for c in cache if c.values is not None],
            pos0=start,
        )
        mx.eval(last, *seg.keys, *seg.values)
        self._count(n, start, tag)
        return seg, last

    def _count(self, n: int, before: int, tag: str) -> None:
        self.counter.prefill += n
        self.counter.calls += 1
        self.counter.prefill_flops += self.prefill_flops(n, before)
        self.counter.by_tag[tag] = self.counter.by_tag.get(tag, 0) + n

    def answer(
        self,
        segments: Sequence[Segment],
        query: Sequence[int],
        max_new: int = 8,
        rope_fix: bool = True,
        stop_text: str = "\n",
    ) -> tuple[np.ndarray, list[int]]:
        """Prefill ``query`` after the context and decode greedily.

        Returns the log-probabilities of the first answer token (for KL) and the tokens.
        """
        cache = self.materialize(segments, rope_fix)
        before = cache[0].offset
        logits = self.model(mx.array([list(query)]), cache=cache)[0, -1].astype(mx.float32)
        self._count(len(query), before, "query")
        first = logits - mx.logsumexp(logits)
        mx.eval(first)
        out: list[int] = []
        eos = self.tokenizer.eos_ids
        nxt = int(np.asarray(mx.argmax(logits)))
        for _ in range(max_new):
            if nxt in eos:
                break
            out.append(nxt)
            if stop_text and stop_text in self.tokenizer.decode(out):
                break
            logits = self.model(mx.array([[nxt]]), cache=cache)[0, -1]
            self.counter.decode += 1
            nxt = int(np.asarray(mx.argmax(logits)))
        return np.array(first, dtype=np.float64), out
