"""PyTorch + Hugging Face backend with the same CacheEngine contract as the MLX engine.

The local study runs on MLX, but a 7B model does not fit this Mac. This module lets the same
sweep run on a Colab GPU. It imports only torch, transformers, numpy and ``scr.protocol`` so the
notebook can write it to disk next to the backend-neutral files and run it without MLX.

The semantics deliberately mirror ``scr.engine``: a segment holds post-RoPE keys and values for a
run of tokens plus the position they were rotated for; ``materialize`` lays segments end to end
and, with ``rope_fix``, re-rotates each one to where it now sits; the counter is charged the same
way, so rows from both backends can sit in one table.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM

from scr.protocol import Counter, Tokenizer, prefill_flops

MAX_CPU_THREADS = 4


def cap_threads(limit: int = MAX_CPU_THREADS) -> None:
    """Keep CPU runs to a few threads: the build Mac is shared and already swapping."""
    if torch.get_num_threads() > limit:
        torch.set_num_threads(limit)


@dataclass
class Segment:
    """KV entries for a run of tokens, rotated as if they started at ``pos0``.

    Keys and values are one tensor per layer, shaped [batch, kv_heads, tokens, head_dim], the
    layout transformers keeps in its cache layers.
    """

    tokens: list[int]
    keys: list[torch.Tensor]
    values: list[torch.Tensor]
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


def rotate(x: torch.Tensor, delta: int, inv_freq: torch.Tensor) -> torch.Tensor:
    """Rotate every position of already-rotated keys by the same ``delta`` positions.

    HF Qwen2 uses the rotate_half layout: the first half of each head pairs with the second half.
    Rotations compose, so one extra rotation by ``delta`` moves a key from position p to
    p + delta. The angle is formed in float64 and the rotation done in float32, because bf16
    rounding of cos and sin at large angles would add error the fresh prefill does not have.
    """
    if delta == 0:
        return x
    ang = delta * inv_freq.to(device=x.device, dtype=torch.float64)
    cos = torch.cos(ang).to(torch.float32)
    sin = torch.sin(ang).to(torch.float32)
    dims = 2 * int(inv_freq.shape[0])
    xf = x.to(torch.float32)
    rot, rest = xf[..., :dims], xf[..., dims:]
    a, b = rot[..., : dims // 2], rot[..., dims // 2 :]
    rot = torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
    out = torch.cat([rot, rest], dim=-1) if rest.shape[-1] else rot
    return out.to(x.dtype)


class HFTokenizer:
    """Adapter from a Hugging Face tokenizer to ``scr.protocol.Tokenizer``.

    ``<|im_end|>`` is added to the stop set because Qwen chat turns end with it, while the
    tokenizer's own eos is ``<|endoftext|>``; without it greedy decoding runs past the answer.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        eos: set[int] = set()
        raw = getattr(inner, "eos_token_id", None)
        if isinstance(raw, int):
            eos.add(raw)
        elif isinstance(raw, list | tuple | set):
            eos.update(int(i) for i in raw)
        im_end = inner.convert_tokens_to_ids("<|im_end|>")
        unk = getattr(inner, "unk_token_id", None)
        if isinstance(im_end, int) and im_end >= 0 and im_end != unk:
            eos.add(im_end)
        self._eos = eos

    def encode(self, text: str) -> list[int]:
        return [int(i) for i in self._inner.encode(text, add_special_tokens=False)]

    def decode(self, ids: Sequence[int]) -> str:
        return str(self._inner.decode(list(ids)))

    @property
    def eos_ids(self) -> set[int]:
        return self._eos


class ByteTokenizer:
    """One token per byte, used with the random test model. Token 0 is end of sequence.

    A copy of the MLX side's tokenizer, kept here so this module never imports MLX.
    """

    def encode(self, text: str) -> list[int]:
        return [b + 1 for b in text.encode()]

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(i - 1 for i in ids if 0 < i < 257).decode(errors="replace")

    @property
    def eos_ids(self) -> set[int]:
        return {0}


def _new_kv(cache: DynamicCache, start: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Per-layer KV of the tokens added after ``start``.

    Slices are cloned so a segment does not pin the whole cache tensor in memory. Only plain
    full-attention layers are accepted: a sliding-window or linear-attention layer would not
    hold every position, and splicing segments from it would be wrong.
    """
    keys: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    for layer in cache.layers:
        k = getattr(layer, "keys", None)
        v = getattr(layer, "values", None)
        sliding = bool(getattr(layer, "is_sliding", False))
        if sliding or not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
            raise TypeError(f"{type(layer).__name__} does not keep full keys and values")
        keys.append(k[:, :, start:, :].clone())
        values.append(v[:, :, start:, :].clone())
    return keys, values


class TorchEngine:
    """CacheEngine over a Hugging Face Qwen2-family causal LM."""

    def __init__(self, model: Any, tokenizer: Tokenizer, name: str = "model") -> None:
        cap_threads()
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.name = name
        cfg = model.config.get_text_config(decoder=True)
        self.config = cfg
        self.n_layers = int(cfg.num_hidden_layers)
        self.hidden = int(cfg.hidden_size)
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv_heads = int(cfg.num_key_value_heads or cfg.num_attention_heads)
        self.intermediate = int(cfg.intermediate_size)
        # The model's own frequencies, so a re-rotation matches what a fresh prefill computes.
        self.inv_freq: torch.Tensor = model.model.rotary_emb.inv_freq.detach().clone()
        self.device: torch.device = model.device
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
    def materialize(self, segments: Sequence[Segment], rope_fix: bool = True) -> DynamicCache:
        """Lay segments end to end. With ``rope_fix`` each is re-rotated to where it now sits.

        ``DynamicLayer.update`` grows by ``torch.cat``, so the segment tensors handed in are
        never written to and can be shared across policies.
        """
        if not segments:
            return DynamicCache(config=self.config)
        keys: list[list[torch.Tensor]] = [[] for _ in range(self.n_layers)]
        values: list[list[torch.Tensor]] = [[] for _ in range(self.n_layers)]
        pos = 0
        for seg in segments:
            delta = pos - seg.pos0 if rope_fix else 0
            for li in range(self.n_layers):
                keys[li].append(rotate(seg.keys[li], delta, self.inv_freq))
                values[li].append(seg.values[li])
            pos += len(seg)
        data = [
            (torch.cat(k, dim=2), torch.cat(v, dim=2)) for k, v in zip(keys, values, strict=True)
        ]
        return DynamicCache(data, config=self.config)

    def _forward(self, ids: Sequence[int], cache: DynamicCache) -> torch.Tensor:
        """Run ``ids`` after the cache; positions continue from the cache length."""
        inp = torch.tensor([list(ids)], dtype=torch.long, device=self.device)
        out = self.model(input_ids=inp, cache=cache, use_cache=True)
        logits: torch.Tensor = out.logits[0, -1].to(torch.float32)
        return logits

    @torch.inference_mode()
    def prefill(
        self,
        tokens: Sequence[int],
        prefix: Sequence[Segment] = (),
        rope_fix: bool = True,
        tag: str = "prefill",
    ) -> tuple[Segment, torch.Tensor]:
        """Prefill ``tokens`` on top of ``prefix``; return their KV and last-position logits."""
        if not tokens:
            raise ValueError("nothing to prefill")
        cache = self.materialize(prefix, rope_fix)
        start = cache.get_seq_length()
        last = self._forward(tokens, cache)
        keys, values = _new_kv(cache, start)
        seg = Segment(tokens=list(tokens), keys=keys, values=values, pos0=start)
        self._count(len(tokens), start, tag)
        return seg, last

    def _count(self, n: int, before: int, tag: str) -> None:
        self.counter.prefill += n
        self.counter.calls += 1
        self.counter.prefill_flops += self.prefill_flops(n, before)
        self.counter.by_tag[tag] = self.counter.by_tag.get(tag, 0) + n

    @torch.inference_mode()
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
        before = cache.get_seq_length()
        logits = self._forward(query, cache)
        self._count(len(query), before, "query")
        first = torch.log_softmax(logits, dim=-1)
        out: list[int] = []
        eos = self.tokenizer.eos_ids
        nxt = int(torch.argmax(logits).item())
        for _ in range(max_new):
            if nxt in eos:
                break
            out.append(nxt)
            if stop_text and stop_text in self.tokenizer.decode(out):
                break
            logits = self._forward([nxt], cache)
            self.counter.decode += 1
            nxt = int(torch.argmax(logits).item())
        return first.cpu().numpy().astype(np.float64), out


def default_device_map() -> str:
    """One GPU if there is one; the whole model goes on it, no offloading."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_torch_engine(
    repo: str,
    name: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str | None = None,
) -> TorchEngine:
    """Load a Hugging Face checkpoint (Colab downloads it; this Mac never calls this).

    bf16 on a GPU that supports it, float16 otherwise: a 7B model in float32 does not fit a
    24 GB card. transformers 5.x names the argument ``dtype``; ``torch_dtype`` is deprecated.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dtype == torch.bfloat16 and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        dtype = torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=dtype, device_map=device_map or default_device_map()
    )
    tok = AutoTokenizer.from_pretrained(repo)
    return TorchEngine(model, HFTokenizer(tok), name=name or repo)


def tiny_config(layers: int = 2) -> Qwen2Config:
    """A Qwen2 config small enough to build on a CPU in a fraction of a second."""
    return Qwen2Config(
        vocab_size=257,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        max_position_embeddings=8192,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        tie_word_embeddings=False,
    )


def tiny_torch_engine(
    seed: int = 0, layers: int = 2, dtype: torch.dtype = torch.float32
) -> TorchEngine:
    """A randomly initialised Qwen2-shaped model: same code path, no download, CPU only."""
    cap_threads()
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(tiny_config(layers)).to(dtype=dtype)
    return TorchEngine(model, ByteTokenizer(), name="tiny-random-torch")
