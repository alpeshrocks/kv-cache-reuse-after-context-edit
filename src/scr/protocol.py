"""Backend-neutral pieces shared by the MLX engine and the PyTorch engine used on Colab.

Nothing here imports MLX or PyTorch, so the sweep and the agent run on either backend.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...

    @property
    def eos_ids(self) -> set[int]: ...


@dataclass
class Counter:
    """Tokens actually pushed through the model, split by why they were pushed."""

    prefill: int = 0
    decode: int = 0
    prefill_flops: float = 0.0
    calls: int = 0
    by_tag: dict[str, int] = field(default_factory=dict)


class CacheEngine(Protocol):
    """What the sweep and the agent need from a backend.

    Segments are opaque to callers apart from ``len()`` and ``split(lengths)``.
    """

    name: str
    tokenizer: Tokenizer
    counter: Counter

    def prefill(
        self,
        tokens: Sequence[int],
        prefix: Sequence[Any] = (),
        rope_fix: bool = True,
        tag: str = "prefill",
    ) -> tuple[Any, Any]: ...

    def answer(
        self,
        segments: Sequence[Any],
        query: Sequence[int],
        max_new: int = 8,
        rope_fix: bool = True,
        stop_text: str = "\n",
    ) -> tuple[np.ndarray, list[int]]: ...


def kl_divergence(p_log: np.ndarray, q_log: np.ndarray) -> float:
    """KL(p || q) in nats from two log-probability vectors."""
    p = np.exp(p_log)
    return float(np.sum(p * (p_log - q_log)))


def rope_inv_freq(dims: int, base: float) -> np.ndarray:
    return np.asarray(base ** (-np.arange(0, dims // 2, dtype=np.float64) * 2.0 / dims))


def prefill_flops(
    n_new: int, n_before: int, layers: int, hidden: int, heads: int, kv_heads: int, inter: int
) -> float:
    """Nominal dense FLOPs to prefill ``n_new`` tokens after ``n_before`` cached ones.

    Counted from the config, so 4-bit storage does not change it. Embeddings and the output
    head are left out; they cost the same under every policy per token prefilled.
    """
    head_dim = hidden // heads
    attn = hidden * (heads + 2 * kv_heads) * head_dim + heads * head_dim * hidden
    body = layers * (attn + 3 * hidden * inter)
    ctx = n_new * n_before + n_new * (n_new + 1) / 2
    return 2.0 * body * n_new + 4.0 * layers * hidden * ctx
