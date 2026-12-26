"""Turn the raw JSONL rows in ``results/`` into RESULTS.md and the README tables.

Every table states how many cases it covers out of the planned number, so a partial run reads
as partial. Colab rows are read from ``results/colab/`` when present.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from statistics import mean, median
from typing import Any

Row = dict[str, Any]

# What `make results` asks for; used only to say how complete each table is.
PLANNED_CASES = {"qwen-0.5b": 135, "qwen-1.5b": 54, "qwen-7b": 90}
PLANNED_EPISODES = {"qwen-1.5b": 6}
POLICY_NAMES = {
    "full": "Full re-prefill (exact)",
    "prefix": "Prefix-only reuse",
    "scr_rope": "SCR, keys re-rotated",
    "scr_norope": "SCR, keys not re-rotated",
    "append": "Append the edit instead",
}
AGENT_NAMES = {
    "oracle_edit_exact": "Scripted edits, exact cache",
    "oracle_edit_scr_rope": "Scripted edits, SCR cache (re-rotated)",
    "oracle_edit_scr_norope": "Scripted edits, SCR cache (not re-rotated)",
    "self_edit_exact": "Model edits its file, exact cache",
    "self_edit_scr_rope": "Model edits its file, SCR cache (re-rotated)",
    "self_edit_scr_norope": "Model edits its file, SCR cache (not re-rotated)",
    "window": "Sliding window of the last 20 events",
    "summarize": "Event log, model summarizes past 30 lines",
}


def load(path: Path) -> list[Row]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def load_dir(path: Path) -> list[Row]:
    rows: list[Row] = []
    for p in sorted(path.glob("*.jsonl")) if path.exists() else []:
        rows.extend(load(p))
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def frac(k: int, n: int) -> str:
    if n == 0:
        return "no rows"
    lo, hi = wilson(k, n)
    return f"{k} of {n} ({100 * k / n:.0f}%, {100 * lo:.0f}-{100 * hi:.0f}%)"


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.0f}% ({n})" if n else "-"


def table(head: list[str], body: Iterable[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def _count(rows: list[Row], key: Callable[[Row], bool]) -> int:
    return sum(1 for r in rows if key(r))


def coverage(rows: list[Row], model: str) -> str:
    cases = len({r["case_id"] for r in rows if r["model"] == model})
    planned = PLANNED_CASES.get(model)
    tail = f" of {planned} planned" if planned else ""
    state = "complete" if planned and cases >= planned else "partial"
    return f"{model}: {cases}{tail} cases ({state})"


def policy_table(rows: list[Row], model: str) -> str:
    mine = [r for r in rows if r["model"] == model]
    body = []
    for pol, label in POLICY_NAMES.items():
        rs = [r for r in mine if r["policy"] == pol]
        if not rs:
            continue
        # cost is per case, not per question: take one row per case
        per_case = {r["case_id"]: r for r in rs}.values()
        tok = mean(r["prefill_tokens"] for r in per_case)
        full_tok = mean(r["full_prefill_tokens"] for r in per_case)
        full_flops = {r["case_id"]: r["prefill_flops"] for r in mine if r["policy"] == "full"}
        flops = sum(r["prefill_flops"] for r in per_case)
        ref = sum(full_flops[r["case_id"]] for r in per_case)
        kls = [r["kl_vs_full"] for r in rs]
        agree = (
            "-"
            if pol in ("full", "append")
            else frac(_count(rs, lambda r: r["agrees_full"]), len(rs))
        )
        body.append(
            [
                label,
                frac(_count(rs, lambda r: r["correct"]), len(rs)),
                agree,
                "-" if pol == "full" else f"{mean(kls):.4f} / {median(kls):.4f}",
                f"{tok:.0f} ({100 * tok / full_tok:.0f}%)",
                f"{100 * flops / ref:.0f}%" if ref else "-",
            ]
        )
    head = [
        "Policy after the edit",
        "Correct answers (95% interval)",
        "Same answer as exact (95% interval)",
        "KL to exact, mean / median (nats)",
        "Tokens prefilled to rebuild (share of full)",
        "Nominal prefill FLOPs (share of full)",
    ]
    return table(head, body)


def position_table(rows: list[Row], model: str, policy: str) -> str:
    mine = [r for r in rows if r["model"] == model and r["policy"] == policy]
    positions = sorted({r["position"] for r in mine})
    groups = sorted({(r["edit_type"], r["query_kind"]) for r in mine})
    body = []
    for et, qk in groups:
        cells = []
        for p in positions:
            rs = [
                r
                for r in mine
                if r["edit_type"] == et and r["query_kind"] == qk and r["position"] == p
            ]
            cells.append(pct(_count(rs, lambda r: r["agrees_full"]), len(rs)))
        body.append(
            [f"{et}, asks about {'the edited fact' if qk == 'edited' else 'the next fact'}", *cells]
        )
    return table(["Edit, question", *[f"edit at {p:.0%}" for p in positions]], body)


def size_table(rows: list[Row], model: str) -> str:
    mine = [r for r in rows if r["model"] == model]
    sizes = sorted({r["size"] for r in mine})
    body = []
    for pol in ("prefix", "scr_rope", "scr_norope"):
        for et in ("update", "insert", "delete"):
            cells = []
            for s in sizes:
                rs = [
                    r
                    for r in mine
                    if r["policy"] == pol and r["edit_type"] == et and r["size"] == s
                ]
                cells.append(pct(_count(rs, lambda r: r["agrees_full"]), len(rs)))
            alls = [r for r in mine if r["policy"] == pol and r["edit_type"] == et]
            cells.append(f"{_count(alls, lambda r: r['agrees_full'])} of {len(alls)}")
            body.append([POLICY_NAMES[pol], et, *cells])
    head = ["Policy", "Edit", *[f"{s} line(s) edited" for s in sizes], "All sizes"]
    return table(head, body)


def stale_line(rows: list[Row], model: str) -> str:
    rs = [
        r
        for r in rows
        if r["model"] == model and r["edit_type"] == "update" and r["query_kind"] == "edited"
    ]
    parts = []
    for pol in ("full", "scr_rope", "append"):
        sub = [r for r in rs if r["policy"] == pol]
        parts.append(f"{POLICY_NAMES[pol]}: {_count(sub, lambda r: r['stale'])} of {len(sub)}")
    return "Answers that gave the old, overwritten code: " + "; ".join(parts) + "."


def flip_line(rows: list[Row], model: str) -> str:
    """Paired view: where SCR changed an answer, did it break a right one or alter a wrong one?"""
    mine = [r for r in rows if r["model"] == model]
    full = {(r["case_id"], r["query_kind"]): r["correct"] for r in mine if r["policy"] == "full"}
    parts = []
    for pol in ("prefix", "scr_rope", "scr_norope"):
        rs = [r for r in mine if r["policy"] == pol]
        right = [r for r in rs if full.get((r["case_id"], r["query_kind"]))]
        wrong = [r for r in rs if not full.get((r["case_id"], r["query_kind"]), True)]
        parts.append(
            f"{POLICY_NAMES[pol]} kept {_count(right, lambda r: r['correct'])} of {len(right)} "
            f"answers the exact cache got right and fixed "
            f"{_count(wrong, lambda r: r['correct'])} of {len(wrong)} it got wrong"
        )
    return "Paired with the exact cache: " + "; ".join(parts) + "."


def agent_table(rows: list[Row]) -> str:
    if not rows:
        return "not yet run"
    out = []
    for model in sorted({r["model"] for r in rows}):
        mine = [r for r in rows if r["model"] == model]
        eps = sorted({r["episode"] for r in mine})
        planned = PLANNED_EPISODES.get(model)
        body = []
        for pol, label in AGENT_NAMES.items():
            rs = [r for r in mine if r["policy"] == pol]
            if not rs:
                continue
            ch = [r for r in rs if r["changed"]]
            body.append(
                [
                    label,
                    frac(_count(rs, lambda r: r["correct"]), len(rs)),
                    pct(_count(ch, lambda r: r["correct"]), len(ch)),
                    _agent_cost(rs, pol),
                ]
            )
        state = "complete" if planned and len(eps) >= planned else "partial"
        of = f" of {planned} planned" if planned else ""
        out.append(
            f"{model}: {len(eps)}{of} episodes ({state})\n\n"
            + table(
                [
                    "Memory policy",
                    "Correct answers (95% interval)",
                    "Correct on lockers whose code changed",
                    "Model tokens per episode to keep memory current",
                ],
                body,
            )
        )
    return "\n\n".join(out)


def _agent_cost(rs: list[Row], pol: str) -> str:
    infos = {r["episode"]: r["episode_info"] for r in rs}.values()
    if pol in ("window", "summarize"):
        return f"{mean(i['prefill_tokens'] + i['decode_tokens'] for i in infos):.0f}"
    key = {
        "exact": "edit_tokens_prefix_reuse",
        "rope": "edit_tokens_scr",
        "norope": "edit_tokens_scr",
    }[pol.rsplit("_", 1)[-1]]
    edit = mean(i[key] for i in infos)
    decide = mean(i["decision_prompt_tokens"] + i["decode_tokens"] for i in infos)
    return f"{edit + decide:.0f} ({edit:.0f} on edits)"


def agent_notes(rows: list[Row]) -> str:
    out = []
    for model in sorted({r["model"] for r in rows}):
        infos = {
            r["episode"]: r["episode_info"]
            for r in rows
            if r["model"] == model and r["policy"] == "self_edit_exact"
        }.values()
        if not infos:
            continue
        valid = sum(i["valid_commands"] for i in infos)
        events = sum(i["events"] for i in infos)
        ok = sum(i["file_facts_correct"] for i in infos)
        alive = sum(i["facts_alive"] for i in infos)
        none = sum(i["edit_tokens_no_reuse"] for i in infos)
        pre = sum(i["edit_tokens_prefix_reuse"] for i in infos)
        scr = sum(i["edit_tokens_scr"] for i in infos)
        out.append(
            f"{model}: the model issued a well-formed command for {valid} of {events} events; "
            f"its final files held {ok} of {alive} current codes exactly. Tokens prefilled to "
            f"apply its edits: {none} with no reuse, {pre} with prefix reuse, {scr} with SCR."
        )
    return "\n\n".join(out)


def sweep_section(rows: list[Row], heading: str) -> str:
    if not rows:
        return f"{heading}\n\nnot yet run"
    parts = [heading]
    for model in sorted({r["model"] for r in rows}):
        parts += [
            f"Coverage: {coverage(rows, model)}",
            policy_table(rows, model),
            flip_line(rows, model),
            stale_line(rows, model),
        ]
    return "\n\n".join(parts)


def build(results: Path) -> dict[str, str]:
    sweep = load(results / "sweep.jsonl")
    colab = load_dir(results / "colab")
    agent = load(results / "agent.jsonl")
    blocks = {
        "sweep": sweep_section(sweep, "Single edit, then a question (local MLX models)"),
        "agent": agent_table(agent),
        "colab": sweep_section(colab, "Same sweep on a 7B model (Colab GPU)"),
    }
    detail = []
    for model in sorted({r["model"] for r in sweep}):
        detail.append(f"### {model}: same answer as exact, SCR with re-rotation, by edit position")
        detail.append(position_table(sweep, model, "scr_rope"))
        detail.append(f"### {model}: same answer as exact, by edit size")
        detail.append(size_table(sweep, model))
    blocks["detail"] = "\n\n".join(detail) if detail else "not yet run"
    blocks["agent_notes"] = agent_notes(agent) if agent else "not yet run"
    return blocks


def replace_block(text: str, name: str, body: str) -> str:
    pat = re.compile(rf"(<!-- {name}:begin -->\n).*?(\n<!-- {name}:end -->)", re.S)
    return pat.sub(lambda m: m.group(1) + body + m.group(2), text)


def write_report(results: Path, readme: Path) -> bool:
    blocks = build(results)
    md = ["# Results", "", "Generated by `make results` from the JSONL files in this folder.", ""]
    for name in ("sweep", "detail", "agent", "agent_notes", "colab"):
        md += [blocks[name], ""]
    (results / "RESULTS.md").write_text("\n".join(md))
    if not readme.exists():
        return False
    old = readme.read_text()
    new = old
    for name in ("sweep", "agent", "colab"):
        new = replace_block(new, name, blocks[name])
    if new != old:
        readme.write_text(new)
    return new != old
