"""Aggregate results/*.json into markdown tables (overall, per type, timing)."""
import json
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"
ARMS = ["random", "bm25_session", "bm25_turn", "fts5_turn", "dense_turn", "hybrid_turn", "mem0_turn"]


def load(name):
    p = R / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def f(x):
    return "n/a" if x is None else f"{x[0]:.2f} ({x[1]:.2f}-{x[2]:.2f})"


def overall(suffix=""):
    print(f"| arm{suffix} | s5 | s10 | t10 | median s/question |")
    print("|---|---|---|---|---|")
    for a in ARMS:
        d = load(a + suffix)
        if not d:
            continue
        med = st.median(r["total_s"] for r in d["rows"])
        print(f"| {a} | {f(d.get('s5'))} | {f(d.get('s10'))} | {f(d.get('t10'))} | {med:.3f} |")


def per_type(arm, suffix=""):
    d = load(arm + suffix)
    types = sorted({r["type"] for r in d["rows"]})
    print(f"| type | s5 | s10 | t10 |")
    print("|---|---|---|---|")
    for t in types:
        rs = [r for r in d["rows"] if r["type"] == t]
        m = lambda k: st.mean(r[k] for r in rs) if rs and rs[0].get(k) is not None else float("nan")
        print(f"| {t} (n={len(rs)}) | {m('s5'):.2f} | {m('s10'):.2f} | {m('t10'):.2f} |")


if __name__ == "__main__":
    print("## S split, 60 questions\n")
    overall()
    print("\n## Padded to 500 sessions (lexical arms)\n")
    overall("_pad500")
    for a in ["bm25_turn", "dense_turn", "hybrid_turn", "mem0_turn"]:
        print(f"\n### per type: {a}\n")
        per_type(a)
