"""A small self-managing memory agent, against a sliding window and a summarize baseline.

An episode streams locker events at the agent (a locker gets a code, its code changes, or it
is emptied). Three ways of keeping memory are compared:

* ``self_edit``: the model reads its memory file and the event, then issues one command,
  ``SET <locker> <code>`` or ``DELETE <locker>``. SET replaces the locker's line in place or
  appends a new line; DELETE removes the line. Edits land mid-file, which is where suffix
  cache reuse matters. Decisions are made on an exact cache (prefix reuse). A second cache is
  kept alongside it the way SCR would: only the edited line is prefilled and every later line
  keeps its stale KV, so staleness piles up over the whole episode. The final questions are
  answered on the exact cache and on the SCR caches, with and without RoPE re-rotation.
* ``window``: the raw event log, keeping only the last ``window`` lines.
* ``summarize``: the raw event log; when it grows past ``summarize_at`` lines the model rewrites
  it as one line per locker.

Every model call goes through the engine counter, so the token costs are measured counts.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from scr.protocol import CacheEngine
from scr.sweep import machine
from scr.tasks import WINGS, first_code

log = logging.getLogger(__name__)

SYSTEM = "You keep a memory file about lockers up to date and answer questions from it."
HEAD = "MEMORY FILE (one line per locker)\n"
DECIDE = (
    "\nNew event: {event}\n"
    "Update the memory file. Reply with exactly one command and nothing else:\n"
    "SET <locker> <code>   (record the locker's current code)\n"
    "DELETE <locker>       (the locker was emptied)"
)
SUMMARIZE = (
    "\nRewrite the log above as a memory file with exactly one line per locker that still "
    "holds a code, in the form '- Locker <locker> holds code <code>.' using the latest code. "
    "Leave out emptied lockers. Reply with the lines only."
)
ASK = "\nQuestion: what code does locker {key} hold? Reply with the five digits only."
POST = "<|im_end|>\n<|im_start|>assistant\n"

CMD = re.compile(r"\b(SET|DELETE)\s+([A-Z]-\d{3})(?:\s+(\d{5}))?", re.IGNORECASE)
LINE = re.compile(r"Locker\s+([A-Z]-\d{3})\s+holds code\s+(\d{5})", re.IGNORECASE)


@dataclass(frozen=True)
class Event:
    kind: Literal["set", "change", "empty"]
    key: str
    code: str | None
    wing: str
    shelf: int

    def text(self) -> str:
        where = f"({self.wing} wing, shelf {self.shelf})"
        if self.kind == "set":
            return f"locker {self.key} {where} was assigned code {self.code}."
        if self.kind == "change":
            return f"locker {self.key} {where} now holds code {self.code} instead."
        return f"locker {self.key} {where} was emptied."


@dataclass
class Episode:
    episode: int
    events: list[Event]
    truth: dict[str, str]
    questions: list[str]
    changed: set[str] = field(default_factory=set)


def make_episode(
    episode: int, lockers: int = 20, changes: int = 20, questions: int = 10
) -> Episode:
    rng = random.Random(f"agent-{episode}")
    keys: list[str] = []
    while len(keys) < lockers:
        k = f"{rng.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}-{rng.randint(100, 999)}"
        if k not in keys:
            keys.append(k)
    place = {k: (rng.choice(WINGS), rng.randint(1, 9)) for k in keys}
    truth: dict[str, str] = {}
    events: list[Event] = []
    for k in keys:
        truth[k] = str(rng.randint(10000, 99999))
        events.append(Event("set", k, truth[k], *place[k]))
    changed: set[str] = set()
    for _ in range(changes):
        k = rng.choice([x for x in keys if x in truth])
        if rng.random() < 0.2 and len(truth) > questions + 2:
            del truth[k]
            events.append(Event("empty", k, None, *place[k]))
        else:
            truth[k] = str(rng.randint(10000, 99999))
            changed.add(k)
            events.append(Event("change", k, truth[k], *place[k]))
    alive = list(truth)
    early = [k for k in alive if k not in changed]
    late = [k for k in alive if k in changed]
    rng.shuffle(early)
    rng.shuffle(late)
    half = questions // 2
    picked = late[:half] + early[: questions - min(half, len(late))]
    picked = (picked + [k for k in alive if k not in picked])[:questions]
    return Episode(episode, events, truth, picked, changed & set(picked))


def file_line(key: str, code: str) -> str:
    return f"- Locker {key} holds code {code}.\n"


def apply_command(lines: list[str], reply: str) -> tuple[list[str], int | None, int, int, bool]:
    """Apply one command. Returns (new lines, edit index, removed, inserted, valid)."""
    m = CMD.search(reply)
    if not m:
        return lines, None, 0, 0, False
    op, key, code = m.group(1).upper(), m.group(2).upper(), m.group(3)
    idx = next((i for i, x in enumerate(lines) if f"Locker {key} " in x), None)
    if op == "SET":
        if code is None:
            return lines, None, 0, 0, False
        new = file_line(key, code)
        if idx is None:
            return [*lines, new], len(lines), 0, 1, True
        return [*lines[:idx], new, *lines[idx + 1 :]], idx, 1, 1, True
    if idx is None:
        return lines, None, 0, 0, True
    return [*lines[:idx], *lines[idx + 1 :]], idx, 1, 0, True


class FileCache:
    """Segments for head + one per file line, kept either exactly or the SCR way."""

    def __init__(self, engine: CacheEngine, head: list[int], lines: list[str], scr: bool) -> None:
        self.engine, self.scr = engine, scr
        tok = engine.tokenizer
        self.lines = list(lines)
        seg, _ = engine.prefill(head + [t for x in lines for t in tok.encode(x)], tag="init")
        self.segs = seg.split([len(head)] + [len(tok.encode(x)) for x in lines])

    def edit(self, lines: list[str], idx: int, removed: int, inserted: int) -> None:
        tok = self.engine.tokenizer
        prefix = self.segs[: 1 + idx]
        if self.scr:
            new = lines[idx : idx + inserted]
            mid: list[Any] = []
            if new:
                toks = [t for x in new for t in tok.encode(x)]
                seg, _ = self.engine.prefill(toks, prefix, tag="scr_edit")
                mid = seg.split([len(tok.encode(x)) for x in new])
            self.segs = [*prefix, *mid, *self.segs[1 + idx + removed :]]
        else:
            rest = lines[idx:]
            if rest:
                toks = [t for x in rest for t in tok.encode(x)]
                seg, _ = self.engine.prefill(toks, prefix, tag="exact_edit")
                self.segs = [*prefix, *seg.split([len(tok.encode(x)) for x in rest])]
            else:
                self.segs = list(prefix)
        self.lines = list(lines)


def _decode(engine: CacheEngine, segs: Sequence[Any], prompt: str, max_new: int, rope: bool) -> str:
    _, out = engine.answer(
        segs, engine.tokenizer.encode(prompt + POST), max_new=max_new, rope_fix=rope, stop_text=""
    )
    return engine.tokenizer.decode(out)


def _ask(engine: CacheEngine, segs: Sequence[Any], key: str, rope: bool = True) -> str | None:
    _, out = engine.answer(segs, engine.tokenizer.encode(ASK.format(key=key) + POST), rope_fix=rope)
    return first_code(engine.tokenizer.decode(out))


def _head(engine: CacheEngine, head: str) -> list[int]:
    return engine.tokenizer.encode(
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{head}"
    )


def _cost(engine: CacheEngine, t0: tuple[int, int]) -> dict[str, int]:
    return {
        "prefill_tokens": engine.counter.prefill - t0[0],
        "decode_tokens": engine.counter.decode - t0[1],
    }


def _snap(engine: CacheEngine) -> tuple[int, int]:
    return engine.counter.prefill, engine.counter.decode


def oracle_reply(ev: Event) -> str:
    return f"DELETE {ev.key}" if ev.kind == "empty" else f"SET {ev.key} {ev.code}"


def run_self_edit(
    engine: CacheEngine, ep: Episode, oracle: bool = False
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Model-decided (or, with ``oracle``, scripted) edits to the memory file."""
    head = _head(engine, HEAD)
    exact = FileCache(engine, head, [], scr=False)
    scr = FileCache(engine, head, [], scr=True)
    t0 = _snap(engine)
    lines: list[str] = []
    valid = 0
    full_equiv = 0
    replies: list[str] = []
    for ev in ep.events:
        if oracle:
            reply = oracle_reply(ev)
        else:
            reply = _decode(engine, exact.segs, DECIDE.format(event=ev.text()), 16, True)
        replies.append(reply.strip())
        new, idx, rem, ins, ok = apply_command(lines, reply)
        valid += int(ok)
        if idx is not None:
            exact.edit(new, idx, rem, ins)
            scr.edit(new, idx, rem, ins)
            lines = new
            # a server without any reuse would prefill the whole file again after each edit
            full_equiv += sum(len(s) for s in exact.segs)
    tags = engine.counter.by_tag
    file_ok = sum(1 for k, v in ep.truth.items() if file_line(k, v) in lines)
    info = {
        "valid_commands": valid,
        "events": len(ep.events),
        "file_lines": len(lines),
        "file_facts_correct": file_ok,
        "facts_alive": len(ep.truth),
        "first_replies": replies[:3],
        "decision_prompt_tokens": tags.get("query", 0),
        "decode_tokens": engine.counter.decode - t0[1],
        "edit_tokens_prefix_reuse": tags.get("exact_edit", 0),
        "edit_tokens_scr": tags.get("scr_edit", 0),
        "edit_tokens_no_reuse": full_equiv,
    }
    rows = []
    stem = "oracle_edit" if oracle else "self_edit"
    for variant, segs, rope in (
        (f"{stem}_exact", exact.segs, True),
        (f"{stem}_scr_rope", scr.segs, True),
        (f"{stem}_scr_norope", scr.segs, False),
    ):
        for key in ep.questions:
            rows.append(_row(ep, variant, key, _ask(engine, segs, key, rope)))
    return rows, info


def _log_line(ev: Event) -> str:
    return f"- Event: {ev.text()}\n"


def run_window(
    engine: CacheEngine, ep: Episode, window: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    head = _head(engine, "EVENT LOG (most recent events only)\n")
    tok = engine.tokenizer
    t0 = _snap(engine)
    log_lines: list[str] = []
    segs: list[Any] = []
    for ev in ep.events:
        log_lines.append(_log_line(ev))
        if len(log_lines) > window:
            log_lines = log_lines[-window:]
            seg, _ = engine.prefill(head + [t for x in log_lines for t in tok.encode(x)], tag="win")
            segs = [seg]
        else:
            prefix = segs
            if not prefix:
                seg, _ = engine.prefill(head + tok.encode(log_lines[-1]), tag="win")
            else:
                seg, _ = engine.prefill(tok.encode(log_lines[-1]), prefix, tag="win")
            segs = [*prefix, seg]
    info = _cost(engine, t0) | {"file_lines": len(log_lines)}
    rows = [_row(ep, "window", k, _ask(engine, segs, k)) for k in ep.questions]
    return rows, info


def run_summarize(
    engine: CacheEngine, ep: Episode, summarize_at: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    head = _head(engine, "MEMORY FILE AND EVENT LOG\n")
    tok = engine.tokenizer
    t0 = _snap(engine)
    lines: list[str] = []
    seg, _ = engine.prefill(head, tag="sum")
    segs = [seg]
    rewrites = 0
    for ev in ep.events:
        lines.append(_log_line(ev))
        seg, _ = engine.prefill(tok.encode(lines[-1]), segs, tag="sum")
        segs = [*segs, seg]
        if len(lines) > summarize_at:
            text = _decode(engine, segs, SUMMARIZE, 32 * 14, True)
            lines = [file_line(k.upper(), c) for k, c in LINE.findall(text)]
            rewrites += 1
            seg, _ = engine.prefill(head + [t for x in lines for t in tok.encode(x)], tag="sum")
            segs = [seg]
    info = _cost(engine, t0) | {"file_lines": len(lines), "rewrites": rewrites}
    rows = [_row(ep, "summarize", k, _ask(engine, segs, k)) for k in ep.questions]
    return rows, info


def _row(ep: Episode, policy: str, key: str, code: str | None) -> dict[str, Any]:
    return {
        "episode": ep.episode,
        "policy": policy,
        "key": key,
        "changed": key in ep.changed,
        "gold": ep.truth[key],
        "answer_code": code,
        "correct": code == ep.truth[key],
    }


def run_episode(
    engine: CacheEngine, ep: Episode, window: int = 20, summarize_at: int = 30
) -> list[dict[str, Any]]:
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    infos: dict[str, dict[str, Any]] = {}
    runs: list[tuple[str, Callable[[], tuple[list[dict[str, Any]], dict[str, Any]]]]] = [
        ("oracle_edit", lambda: run_self_edit(engine, ep, oracle=True)),
        ("self_edit", lambda: run_self_edit(engine, ep)),
        ("window", lambda: run_window(engine, ep, window)),
        ("summarize", lambda: run_summarize(engine, ep, summarize_at)),
    ]
    for name, fn in runs:
        engine.counter.by_tag.clear()
        r, info = fn()
        rows.extend(r)
        infos[name] = info
    meta = machine() | {"model": engine.name, "episode_seconds": round(time.time() - t0, 1)}
    for row in rows:
        row.update(meta)
        row["episode_info"] = infos[row["policy"].split("_scr")[0].replace("_exact", "")]
    return rows


def run_agent(
    engine: CacheEngine, out: Path, episodes: range, max_seconds: float = 1e9
) -> tuple[int, int]:
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[int] = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("model") == engine.name:
                    done.add(int(row["episode"]))
    todo = [e for e in episodes if e not in done]
    start, ran = time.time(), 0
    for e in todo:
        if time.time() - start > max_seconds:
            break
        rows = run_episode(engine, make_episode(e))
        with out.open("a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        ran += 1
        log.info("%s episode %d done", engine.name, e)
    return ran, len(todo) - ran
