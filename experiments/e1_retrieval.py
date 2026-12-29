"""E1: retrieval recall on a seeded LongMemEval-S subset. One arm per invocation, results to results/<arm>.json.

Usage: python e1_retrieval.py --arm bm25_turn [--per-type 10] [--data PATH]
Arms: random bm25_session bm25_turn fts5_turn dense_turn hybrid_turn mem0_turn
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import shutil
import sqlite3
import tempfile
import time

import numpy as np

from common import bootstrap_ci, flatten_turns, hit_at_k, load_sample, rrf, session_ranking, sessions_text, tokenize

EMB = "BAAI/bge-small-en-v1.5"
TOP = 60
HERE = os.path.dirname(os.path.abspath(__file__))
_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding

        _embedder = TextEmbedding(EMB, threads=4)
    return _embedder


def order(scores) -> list[int]:
    return [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")[:TOP]]


def bm25_scores(docs: list[str], query: str) -> np.ndarray:
    from rank_bm25 import BM25Okapi

    toks = [tokenize(d) or ["_"] for d in docs]
    bm = BM25Okapi(toks)
    return np.asarray(bm.get_scores(tokenize(query) or ["_"]))


def fts5_rank(turns: list[dict], question: str) -> tuple[list[int], bool]:
    """Hermes path: implicit-AND over the question words, then any-term OR if AND is empty. Rank = FTS5 bm25."""
    con = sqlite3.connect(":memory:")
    con.execute("CREATE VIRTUAL TABLE m USING fts5(content)")
    con.executemany("INSERT INTO m(rowid, content) VALUES (?, ?)", [(i + 1, t["text"]) for i, t in enumerate(turns)])
    words = [w for w in re.findall(r"[A-Za-z0-9_]+", question) if w not in {"AND", "OR", "NOT", "NEAR"}]
    used_or = False
    rows = []
    if words:
        sql = "SELECT rowid FROM m WHERE m MATCH ? ORDER BY rank LIMIT ?"
        rows = con.execute(sql, (" ".join(words), TOP)).fetchall()
        if not rows and len(words) >= 2:
            used_or = True
            rows = con.execute(sql, (" OR ".join(words), TOP)).fetchall()
    con.close()
    return [r[0] - 1 for r in rows], used_or


CACHE_PATH = os.environ.get("EMB_CACHE", os.path.join(tempfile.gettempdir(), "lme_emb_cache.pkl"))
_cache: dict | None = None


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        _cache = pickle.load(open(CACHE_PATH, "rb")) if os.path.exists(CACHE_PATH) else {}
    return _cache


def save_cache() -> None:
    if _cache is not None:
        pickle.dump(_cache, open(CACHE_PATH + ".tmp", "wb"))
        os.replace(CACHE_PATH + ".tmp", CACHE_PATH)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed with fastembed; identical texts (same model) are embedded once and reused across questions and arms."""
    cache = _load_cache()
    missing = list(dict.fromkeys(t for t in texts if t not in cache))
    if missing:
        for t, v in zip(missing, get_embedder().embed(missing, batch_size=32)):
            cache[t] = np.asarray(v, dtype=np.float32)
    return np.stack([cache[t] for t in texts])


def embed_turns(turns: list[dict]) -> np.ndarray:
    vecs = embed_texts([t["text"] for t in turns])
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def dense_rank(turns: list[dict], question: str) -> tuple[list[int], list[int]]:
    tv = embed_turns(turns)
    qv = embed_texts([question])[0]
    qv = qv / np.linalg.norm(qv)
    return order(tv @ qv), order(tv @ qv)


def mem0_rank(q: dict, turns: list[dict], tmp: str) -> tuple[list[int], dict]:
    from e0_mem0_smoke import make_memory

    m = make_memory(tmp, collection="c_" + q["question_id"].replace("-", "_"))
    uid = q["question_id"]
    # Same model, same vectors: serve Mem0's embed() calls from the shared cache so CPU time is not spent twice.
    m.embedding_model.embed = lambda text, action=None: embed_texts([text])[0].tolist()
    for ix, t in enumerate(turns):
        m.add([{"role": t["role"], "content": t["text"]}], user_id=uid, metadata={"tix": ix}, infer=False)
    res = m.search(q["question"], filters={"user_id": uid}, top_k=TOP)["results"]
    ranked = [int(r["metadata"]["tix"]) for r in res if r.get("metadata") and "tix" in r["metadata"]]
    info = {"n_returned": len(res), "bm25_slot": bool(getattr(m.vector_store, "_has_bm25_slot", False))}
    m.vector_store.client.close()
    return ranked, info


def run(arm: str, per_type: int, data: str, limit: int | None, pad_to: int | None = None) -> dict:
    qs = load_sample(data, per_type=per_type, pad_to=pad_to)
    suffix = f"_pad{pad_to}" if pad_to else ""
    if limit:
        qs = qs[:limit]
    rows = []
    rng = np.random.default_rng(0)
    for n, q in enumerate(qs):
        gold_s = set(q["answer_session_ids"])
        turns = flatten_turns(q)
        gold_t = {i for i, t in enumerate(turns) if t["ans"]}
        extra = {}
        t0 = time.perf_counter()
        if arm == "random":
            sess = list(dict.fromkeys(t["sid"] for t in turns))
            rng.shuffle(sess)
            ranked_s, ranked_t = sess, [int(i) for i in rng.permutation(len(turns))[:TOP]]
        elif arm == "bm25_session":
            sids, texts = sessions_text(q)
            ranked_s = [sids[i] for i in order(bm25_scores(texts, q["question"]))]
            ranked_t = []
        elif arm == "bm25_turn":
            ranked_t = order(bm25_scores([t["text"] for t in turns], q["question"]))
            ranked_s = session_ranking(ranked_t, turns)
        elif arm == "fts5_turn":
            ranked_t, used_or = fts5_rank(turns, q["question"])
            ranked_s = session_ranking(ranked_t, turns)
            extra = {"used_or": used_or, "n_returned": len(ranked_t)}
        elif arm in ("dense_turn", "hybrid_turn"):
            ranked_t, _ = dense_rank(turns, q["question"])
            if arm == "hybrid_turn":
                b = order(bm25_scores([t["text"] for t in turns], q["question"]))
                ranked_t = rrf([b, ranked_t])[:TOP]
            ranked_s = session_ranking(ranked_t, turns)
        elif arm == "mem0_turn":
            tmp = tempfile.mkdtemp()
            try:
                ranked_t, extra = mem0_rank(q, turns, tmp)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            ranked_s = session_ranking(ranked_t, turns)
        else:
            raise SystemExit(f"unknown arm {arm}")
        el = time.perf_counter() - t0
        if arm in ("dense_turn", "hybrid_turn", "mem0_turn"):
            save_cache()
        row = {
            "qid": q["question_id"],
            "type": q["question_type"],
            "n_turns": len(turns),
            "s5": hit_at_k(ranked_s, gold_s, 5),
            "s10": hit_at_k(ranked_s, gold_s, 10),
            "t10": hit_at_k(ranked_t, gold_t, 10) if (gold_t and ranked_t) else None,
            "total_s": round(el, 3),
            **extra,
        }
        rows.append(row)
        print(arm, n + 1, len(qs), row["type"], row["s5"], row["s10"], row["t10"], row["total_s"], flush=True)
    out = {"arm": arm, "per_type": per_type, "seed": 42, "emb": EMB, "pad_to": pad_to, "rows": rows}
    for k in ("s5", "s10", "t10"):
        vals = [r[k] for r in rows if r[k] is not None]
        if vals:
            out[k] = bootstrap_ci(vals)
    os.makedirs(os.path.join(HERE, "..", "results"), exist_ok=True)
    with open(os.path.join(HERE, "..", "results", f"{arm}{suffix}.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--per-type", type=int, default=10)
    ap.add_argument("--data", default=os.path.join(HERE, "..", "experiments", "data", "longmemeval_s_cleaned.json"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--pad-to", type=int, help="grow each haystack to N sessions with distractors (M-like scale)")
    a = ap.parse_args()
    o = run(a.arm, a.per_type, a.data, a.limit, a.pad_to)
    print({k: o[k] for k in ("s5", "s10", "t10") if k in o})
