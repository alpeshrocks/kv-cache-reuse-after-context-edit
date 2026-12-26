"""Model loading: the local MLX Qwen checkpoints, and a tiny random model for tests."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx

from scr.engine import Engine

MODELS = {
    "qwen-0.5b": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
    "qwen-1.5b": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
}


class HFTokenizer:
    def __init__(self, inner: Any) -> None:
        self._inner = inner
        ids = getattr(inner, "eos_token_ids", None) or {inner.eos_token_id}
        self._eos = {int(i) for i in ids}
        im_end = inner.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            self._eos.add(im_end)

    def encode(self, text: str) -> list[int]:
        return list(self._inner.encode(text, add_special_tokens=False))

    def decode(self, ids: Sequence[int]) -> str:
        return str(self._inner.decode(list(ids)))

    @property
    def eos_ids(self) -> set[int]:
        return self._eos


class ByteTokenizer:
    """One token per byte, used with the random test model. Token 0 is end of sequence."""

    def encode(self, text: str) -> list[int]:
        return [b + 1 for b in text.encode()]

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(i - 1 for i in ids if 0 < i < 257).decode(errors="replace")

    @property
    def eos_ids(self) -> set[int]:
        return {0}


def snapshot(repo: str) -> Path | None:
    """The local snapshot folder holding the weights, or None if they are not on disk."""
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    snaps = hub / ("models--" + repo.replace("/", "--")) / "snapshots"
    found = sorted(snaps.glob("*/model.safetensors"))
    return found[0].parent if found else None


def is_cached(repo: str) -> bool:
    return snapshot(repo) is not None


def load_engine(name: str) -> Engine:
    """Load a checkpoint that is already on disk. Never downloads."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    repo = MODELS.get(name, name)
    path = snapshot(repo)
    if path is None:
        raise FileNotFoundError(f"{repo} is not in the local Hugging Face cache")
    from mlx_lm import load

    model, tok = load(str(path))[:2]
    return Engine(model, HFTokenizer(tok), name=name)


def tiny_engine(seed: int = 0, layers: int = 2) -> Engine:
    """A randomly initialised Qwen2-shaped model: same code path, no weights needed."""
    from mlx_lm.models.qwen2 import Model, ModelArgs

    mx.random.seed(seed)
    args = ModelArgs(
        model_type="qwen2",
        hidden_size=64,
        num_hidden_layers=layers,
        intermediate_size=128,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=257,
        num_key_value_heads=2,
        rope_theta=10000.0,
    )
    model = Model(args)
    mx.eval(model.parameters())
    return Engine(model, ByteTokenizer(), name="tiny-random")
