"""Command line entry points: sweep, agent, report, demo."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from scr.models import load_engine, tiny_engine
from scr.sweep import run_sweep
from scr.tasks import grid

MORE_LEFT = 10  # exit code meaning "stopped at the time limit, run again to continue"


def _seeds(text: str) -> range:
    lo, _, hi = text.partition("-")
    return range(int(lo), int(hi or lo) + 1)


def cmd_sweep(a: argparse.Namespace) -> int:
    engine = tiny_engine() if a.model == "tiny" else load_engine(a.model)
    positions = tuple(float(x) for x in a.positions.split(","))
    cases = grid(positions=positions, seeds=_seeds(a.seeds), n_lines=a.lines)
    ran, left = run_sweep(engine, cases, Path(a.out), max_seconds=a.max_seconds)
    print(f"{engine.name}: ran {ran} cases, {left} left -> {a.out}")
    return MORE_LEFT if left else 0


def cmd_agent(a: argparse.Namespace) -> int:
    from scr.agent import run_agent

    engine = tiny_engine() if a.model == "tiny" else load_engine(a.model)
    ran, left = run_agent(
        engine, Path(a.out), episodes=_seeds(a.episodes), max_seconds=a.max_seconds
    )
    print(f"{engine.name}: ran {ran} episodes, {left} left -> {a.out}")
    return MORE_LEFT if left else 0


def cmd_report(a: argparse.Namespace) -> int:
    from scr.report import write_report

    changed = write_report(Path(a.results), Path(a.readme))
    print(f"wrote {a.results}/RESULTS.md; README tables {'updated' if changed else 'unchanged'}")
    return 0


def cmd_demo(a: argparse.Namespace) -> int:
    from scr.demo import run_demo

    return run_demo(prefer=a.model)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(prog="scr")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sweep", help="edit sweep over the synthetic memory file")
    s.add_argument("--model", default="qwen-0.5b")
    s.add_argument("--seeds", default="0-3")
    s.add_argument("--lines", type=int, default=60)
    s.add_argument("--positions", default="0.1,0.3,0.5,0.7,0.9")
    s.add_argument("--out", default="results/sweep.jsonl")
    s.add_argument("--max-seconds", type=float, default=360.0)
    s.set_defaults(fn=cmd_sweep)

    g = sub.add_parser("agent", help="self-managing memory agent against two baselines")
    g.add_argument("--model", default="qwen-1.5b")
    g.add_argument("--episodes", default="0-5")
    g.add_argument("--out", default="results/agent.jsonl")
    g.add_argument("--max-seconds", type=float, default=360.0)
    g.set_defaults(fn=cmd_agent)

    r = sub.add_parser("report", help="rebuild results/RESULTS.md and the README tables")
    r.add_argument("--results", default="results")
    r.add_argument("--readme", default="README.md")
    r.set_defaults(fn=cmd_report)

    d = sub.add_parser("demo", help="one edit, five cache policies, offline")
    d.add_argument("--model", default="qwen-0.5b")
    d.set_defaults(fn=cmd_demo)

    a = p.parse_args(argv)
    code: int = a.fn(a)
    return code


if __name__ == "__main__":
    sys.exit(main())
