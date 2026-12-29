"""Shared helpers: data loading, sampling, retrieval metrics, bootstrap CI."""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict

import numpy as np

TYPES = [
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
]
STOP = set(
    "a an the and or but if of to in on at by for with from is are was were be been am i you he she it we they "
    "my your his her its our their me him us them this that these those what which who whom when where why how "
    "do does did done have has had can could would should will shall may might about as into than then so not no "
    "yes just also very there here up out over again".split()
)
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


def pad_haystacks(data: list[dict], qs: list[dict], pad_to: int, seed: int = 7) -> None:
    """Grow each question's haystack to pad_to sessions with distractors drawn from other questions.
    Sessions that carry an evidence turn (has_answer) are never used as distractors. Mimics LongMemEval-M scale."""
    pool: dict[str, list] = {}
    for q in data:
        for sid, sess in zip(q["haystack_session_ids"], q["haystack_sessions"]):
            if not any(t.get("has_answer") for t in sess):
                pool.setdefault(sid, sess)
    ids = sorted(pool)
    rng = random.Random(seed)
    for q in qs:
        have = set(q["haystack_session_ids"])
        need = pad_to - len(have)
        if need <= 0:
            continue
        extra = []
        while len(extra) < need:
            sid = ids[rng.randrange(len(ids))]
            if sid not in have:
                have.add(sid)
                extra.append(sid)
        q["haystack_session_ids"] = list(q["haystack_session_ids"]) + extra
        q["haystack_sessions"] = list(q["haystack_sessions"]) + [pool[s] for s in extra]


def load_sample(path: str, per_type: int = 10, seed: int = 42, pad_to: int | None = None) -> list[dict]:
    """Seeded stratified sample of non-abstention questions."""
    with open(path) as f:
        data = json.load(f)
    by_type = defaultdict(list)
    for q in data:
        if q["question_id"].endswith("_abs"):
            continue
        by_type[q["question_type"]].append(q)
    rng = random.Random(seed)
    out = []
    for t in TYPES:
        pool = sorted(by_type[t], key=lambda q: q["question_id"])
        out.extend(rng.sample(pool, per_type))
    if pad_to:
        pad_haystacks(data, out, pad_to)
    return out


def flatten_turns(q: dict) -> list[dict]:
    """One dict per turn: text, session id, turn index, has_answer flag."""
    turns = []
    for sid, sess in zip(q["haystack_session_ids"], q["haystack_sessions"]):
        for i, t in enumerate(sess):
            turns.append(
                {"sid": sid, "i": i, "role": t["role"], "text": t["content"], "ans": bool(t.get("has_answer"))}
            )
    return turns


def sessions_text(q: dict) -> tuple[list[str], list[str]]:
    sids, texts = [], []
    for sid, sess in zip(q["haystack_session_ids"], q["haystack_sessions"]):
        sids.append(sid)
        texts.append("\n".join(f"{t['role']}: {t['content']}" for t in sess))
    return sids, texts


def session_ranking(ranked_turn_idx: list[int], turns: list[dict]) -> list[str]:
    """Distinct sessions in order of their best-ranked turn."""
    seen, out = set(), []
    for ix in ranked_turn_idx:
        sid = turns[ix]["sid"]
        if sid not in seen:
            seen.add(sid)
            out.append(sid)
    return out


def hit_at_k(ranked_ids: list, gold: set, k: int) -> float:
    """Recall-any@k: 1 if any gold item is in the top k, else 0."""
    return float(any(r in gold for r in ranked_ids[:k]))


def bootstrap_ci(values: list[float], n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n, len(arr)), replace=True).mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion of several rankings of item indexes."""
    score = defaultdict(float)
    for r in rankings:
        for pos, ix in enumerate(r):
            score[ix] += 1.0 / (k + pos + 1)
    return sorted(score, key=lambda i: -score[i])
