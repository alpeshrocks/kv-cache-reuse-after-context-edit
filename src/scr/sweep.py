"""The edit sweep: for each case, rebuild the cache five ways and ask the same questions.

Rows are appended to a JSONL file one case at a time, so a run that is stopped keeps what it
finished and a rerun skips those cases.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from scr.protocol import CacheEngine, kl_divergence
from scr.tasks import Case, chat_pieces, first_code, question_text

log = logging.getLogger(__name__)

POLICIES = ("full", "prefix", "scr_rope", "scr_norope", "append")


@dataclass
class Built:
    segments: list[Any]
    rope_fix: bool
    prefill_tokens: int
    prefill_flops: float
    context_tokens: int


def _flat(parts: Iterable[list[int]]) -> list[int]:
    return [t for p in parts for t in p]


def build_policies(engine: CacheEngine, case: Case) -> dict[str, Built]:
    """Prefill the old file once, apply the edit, then rebuild the cache under each policy."""
    tok = engine.tokenizer
    pre, _ = chat_pieces()
    head = tok.encode(pre)
    old_lines = [tok.encode(f.line()) for f in case.old]
    new_lines = [tok.encode(f.line()) for f in case.new]
    old_seg, _ = engine.prefill(head + _flat(old_lines), tag="old")
    parts = old_seg.split([len(head)] + [len(x) for x in old_lines])
    head_seg, line_segs = parts[0], parts[1:]
    s, r, i = case.start, case.removed, case.inserted
    keep_prefix = [head_seg, *line_segs[:s]]
    suffix = line_segs[s + r :]

    out: dict[str, Built] = {}

    def timed(name: str, fn: Callable[[], tuple[list[Any], bool]]) -> None:
        c = engine.counter
        t0, f0 = c.prefill, c.prefill_flops
        segs, rope_fix = fn()
        out[name] = Built(
            segs, rope_fix, c.prefill - t0, c.prefill_flops - f0, sum(len(x) for x in segs)
        )

    def full() -> tuple[list[Any], bool]:
        seg, _ = engine.prefill(head + _flat(new_lines), tag="full")
        return [seg], True

    def prefix() -> tuple[list[Any], bool]:
        rest = _flat(new_lines[s:])
        seg, _ = engine.prefill(rest, keep_prefix, tag="prefix")
        return [*keep_prefix, seg], True

    inserted: list[Any] = []

    def scr(rope_fix: bool) -> Callable[[], tuple[list[Any], bool]]:
        def run() -> tuple[list[Any], bool]:
            if i and not inserted:
                seg, _ = engine.prefill(_flat(new_lines[s : s + i]), keep_prefix, tag="scr")
                inserted.append(seg)
            return [*keep_prefix, *inserted, *suffix], rope_fix

        return run

    def append() -> tuple[list[Any], bool]:
        extra = _flat(tok.encode(f.line()) for f in case.appended)
        seg, _ = engine.prefill(extra, [head_seg, *line_segs], tag="append")
        return [head_seg, *line_segs, seg], True

    timed("full", full)
    timed("prefix", prefix)
    timed("scr_rope", scr(True))
    # The no-shift variant reuses the same inserted KV; it costs the same tokens as scr_rope.
    timed("scr_norope", scr(False))
    out["scr_norope"].prefill_tokens = out["scr_rope"].prefill_tokens
    out["scr_norope"].prefill_flops = out["scr_rope"].prefill_flops
    timed("append", append)
    return out


def machine() -> dict[str, Any]:
    return {
        "hardware": f"{platform.machine()}-{platform.system().lower()}",
        "load_avg_1m": round(os.getloadavg()[0], 2),
        "shared_machine": True,
    }


def run_case(engine: CacheEngine, case: Case, max_new: int = 8) -> list[dict[str, Any]]:
    t0 = time.time()
    built = build_policies(engine, case)
    _, post = chat_pieces()
    rows: list[dict[str, Any]] = []
    for q in case.queries:
        qtok = engine.tokenizer.encode(question_text(q.key) + post)
        answers: dict[str, tuple[np.ndarray, str]] = {}
        for name in POLICIES:
            b = built[name]
            logp, out = engine.answer(b.segments, qtok, max_new=max_new, rope_fix=b.rope_fix)
            answers[name] = (logp, engine.tokenizer.decode(out))
        ref_logp, ref_text = answers["full"]
        ref_code = first_code(ref_text)
        for name in POLICIES:
            logp, text = answers[name]
            code = first_code(text)
            b = built[name]
            rows.append(
                {
                    "model": engine.name,
                    "case_id": case.case_id,
                    "edit_type": case.edit_type,
                    "position": case.position,
                    "size": case.size,
                    "n_lines": len(case.old),
                    "policy": name,
                    "query_kind": q.kind,
                    "gold": q.gold,
                    "old_value": q.old,
                    "answer_text": text,
                    "answer_code": code,
                    "correct": code == q.gold,
                    "stale": q.old is not None and code == q.old,
                    "agrees_full": code == ref_code,
                    "top1_agrees_full": int(np.argmax(logp)) == int(np.argmax(ref_logp)),
                    "kl_vs_full": max(0.0, kl_divergence(ref_logp, logp)),
                    "prefill_tokens": b.prefill_tokens,
                    "prefill_flops": b.prefill_flops,
                    "context_tokens": b.context_tokens,
                    "full_prefill_tokens": built["full"].prefill_tokens,
                    "query_tokens": len(qtok),
                }
            )
    meta = machine() | {"case_seconds": round(time.time() - t0, 2)}
    for row in rows:
        row.update(meta)
    return rows


def done_cases(path: Path, model: str) -> set[str]:
    if not path.exists():
        return set()
    seen: set[str] = set()
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("model") == model:
                seen.add(row["case_id"])
    return seen


def run_sweep(
    engine: CacheEngine, cases: list[Case], out: Path, max_seconds: float = 1e9, max_new: int = 8
) -> tuple[int, int]:
    """Run cases not yet in ``out``. Returns (cases run now, cases still left)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_cases(out, engine.name)
    todo = [c for c in cases if c.case_id not in done]
    start = time.time()
    ran = 0
    for case in todo:
        if time.time() - start > max_seconds:
            break
        rows = run_case(engine, case, max_new)
        with out.open("a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        ran += 1
        log.info("%s %s done (%d/%d)", engine.name, case.case_id, ran, len(todo))
    return ran, len(todo) - ran
