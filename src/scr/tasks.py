"""Synthetic self-edit cases: a memory file of locker codes, one mid-file edit, then questions.

Every fact is one line, and lines are tokenised one at a time, so an edit always replaces whole
segments and the token boundaries are identical across every policy.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Literal

EditType = Literal["update", "insert", "delete"]
EDIT_TYPES: tuple[EditType, ...] = ("update", "insert", "delete")

WINGS = ("north", "south", "east", "west")
SYSTEM = "You are a careful assistant. Answer from the memory file only."
HEAD = (
    "Below is my memory file. Each line records the code stored in one locker. "
    "If a locker appears more than once, the last line about it is the current one.\n\n"
    "MEMORY FILE\n"
)


@dataclass(frozen=True)
class Fact:
    key: str
    wing: str
    shelf: int
    code: str  # five digits, or "removed" for a tombstone line

    def line(self) -> str:
        # Short lines: in a development probe the 0.5B model retrieved 13 of 20 codes from
        # these and 7 of 20 from longer lines that also named the wing and shelf.
        if self.code == "removed":
            return f"- Locker {self.key}: emptied, no code\n"
        return f"- Locker {self.key}: code {self.code}\n"


@dataclass(frozen=True)
class Query:
    kind: Literal["edited", "suffix"]
    key: str
    gold: str
    old: str | None = None  # the value before the edit, to spot stale answers


@dataclass
class Case:
    case_id: str
    edit_type: EditType
    position: float
    size: int
    old: list[Fact]
    new: list[Fact]
    start: int  # first edited line index (same in old and new)
    removed: int  # lines removed from old at ``start``
    inserted: int  # lines inserted into new at ``start``
    appended: list[Fact] = field(default_factory=list)  # the append-only equivalent
    queries: list[Query] = field(default_factory=list)


def question_text(key: str) -> str:
    return f"\nQuestion: what code does locker {key} hold? Reply with the five digits only."


def chat_pieces(system: str = SYSTEM) -> tuple[str, str]:
    """Qwen chat format split around the file: (text before the file, text after the question)."""
    pre = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{HEAD}"
    post = "<|im_end|>\n<|im_start|>assistant\n"
    return pre, post


def first_code(text: str) -> str | None:
    m = re.search(r"\d{5}", text)
    return m.group(0) if m else None


def _new_fact(rng: random.Random, used: set[str]) -> Fact:
    while True:
        key = f"{rng.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}-{rng.randint(100, 999)}"
        if key not in used:
            used.add(key)
            return Fact(key, rng.choice(WINGS), rng.randint(1, 9), _code(rng))


def _code(rng: random.Random) -> str:
    return str(rng.randint(10000, 99999))


def make_case(
    edit_type: EditType, position: float, size: int, seed: int, n_lines: int = 60
) -> Case:
    """One case. ``position`` in [0, 1] places the edit; at least one line always follows it."""
    rng = random.Random(f"{edit_type}-{position}-{size}-{seed}-{n_lines}")
    used: set[str] = set()
    old = [_new_fact(rng, used) for _ in range(n_lines)]
    span = size if edit_type in ("update", "delete") else 0
    start = round(position * (n_lines - span - 1))
    start = max(0, min(start, n_lines - span - 1))
    case = Case(
        case_id=f"{edit_type}-p{position:.1f}-s{size}-{seed}",
        edit_type=edit_type,
        position=position,
        size=size,
        old=old,
        new=[],
        start=start,
        removed=span,
        inserted=0,
    )
    suffix_old = old[start + span :]
    if edit_type == "update":
        changed = []
        for f in old[start : start + size]:
            code = _code(rng)
            while code == f.code:
                code = _code(rng)
            changed.append(Fact(f.key, f.wing, f.shelf, code))
        case.new = old[:start] + changed + suffix_old
        case.inserted = size
        case.appended = changed
        target = rng.randrange(size)
        case.queries.append(
            Query("edited", changed[target].key, changed[target].code, old[start + target].code)
        )
    elif edit_type == "insert":
        added = [_new_fact(rng, used) for _ in range(size)]
        case.new = old[:start] + added + suffix_old
        case.inserted = size
        case.appended = added
        t = added[rng.randrange(size)]
        case.queries.append(Query("edited", t.key, t.code))
    else:
        gone = old[start : start + size]
        case.new = old[:start] + suffix_old
        case.appended = [Fact(f.key, f.wing, f.shelf, "removed") for f in gone]
    # The suffix fact closest to the edit is the one most exposed to stale context.
    near = suffix_old[0]
    case.queries.append(Query("suffix", near.key, near.code))
    return case


def grid(
    positions: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9),
    sizes: tuple[int, ...] = (1, 4, 12),
    seeds: range = range(4),
    n_lines: int = 60,
) -> list[Case]:
    return [
        make_case(t, p, s, seed, n_lines)
        for seed in seeds
        for t in EDIT_TYPES
        for p in positions
        for s in sizes
    ]
