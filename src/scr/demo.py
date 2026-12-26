"""One mid-file edit, five cache policies, offline. Prints what each policy cost and answered."""

from __future__ import annotations

from scr.engine import Engine
from scr.models import MODELS, is_cached, load_engine, tiny_engine
from scr.sweep import POLICIES, run_case
from scr.tasks import make_case


def pick_engine(prefer: str) -> Engine:
    if prefer != "tiny" and is_cached(MODELS.get(prefer, prefer)):
        return load_engine(prefer)
    print(f"{prefer} weights are not on disk; using a tiny random model (answers are noise).")
    return tiny_engine()


def run_demo(prefer: str = "qwen-0.5b") -> int:
    engine = pick_engine(prefer)
    case = make_case("insert", 0.3, 4, seed=7, n_lines=40)
    print(
        f"model {engine.name}: memory file of {len(case.old)} lines; "
        f"{case.inserted} lines inserted after line {case.start}."
    )
    rows = run_case(engine, case)
    for q in case.queries:
        print(f"\nQuestion about the {q.kind} fact, locker {q.key}, true code {q.gold}")
        print(f"{'policy':<12}{'prefilled':>10}{'KL to exact':>13}  answer")
        for pol in POLICIES:
            r = next(x for x in rows if x["policy"] == pol and x["query_kind"] == q.kind)
            kl = "-" if pol == "full" else f"{r['kl_vs_full']:.4f}"
            print(f"{pol:<12}{r['prefill_tokens']:>10}{kl:>13}  {r['answer_text'].strip()!r}")
    return 0
