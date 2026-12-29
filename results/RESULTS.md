# RESULTS: agent memory retrieval, BM25 vs dense vs Mem0 (CPU only)

Setup (all runs): LongMemEval S split (longmemeval_s_cleaned), 60 questions = 10 per type x 6 types, abstention excluded, seed 42. Linux, 4 CPU, 7.7 GB RAM, Python 3.12.3, no GPU, no LLM calls, no paid calls. Versions: mem0ai 2.2.1, fastembed 0.10.0 (BAAI/bge-small-en-v1.5), bm25s 0.3.18, qdrant-client 1.21.0, numpy 2.6.0, SQLite FTS5. 95% CIs are bootstrap, 10,000 resamples, seed 0. Metrics: s5 and s10 are session recall-any at 5 and 10 (a session counts if any of its turns is retrieved in rank order); t10 is turn recall-any at 10 on the turns marked has_answer.

## Headline table, S split (about 50 sessions, about 115k tokens per question)

| arm | s5 | s10 | t10 |
|---|---|---|---|
| random | 0.15 (0.07-0.25) | 0.37 (0.25-0.50) | 0.10 (0.03-0.18) |
| BM25 over whole sessions | 1.00 | 1.00 | n/a |
| BM25 over turns | 0.95 (0.88-1.00) | 0.98 (0.95-1.00) | 0.87 (0.78-0.95) |
| SQLite FTS5 over turns (Hermes session_search path) | 0.92 (0.83-0.98) | 0.98 (0.95-1.00) | 0.85 (0.75-0.93) |
| dense bge-small over turns | 0.98 (0.95-1.00) | 1.00 | 0.93 (0.87-0.98) |
| hybrid BM25 + dense, RRF k=60 | 1.00 | 1.00 | 0.90 (0.82-0.97) |
| Mem0 2.2.1, add(infer=False), BM25 slot active on 60/60 | 1.00 | 1.00 | 0.90 (0.82-0.97) |

## Sanity row (scale probe)

The paper (arXiv 2410.10813, Table 9, very likely the M split, about 500 sessions) reports BM25 session Recall@5 0.634 and Recall@10 0.710. My S-split BM25 session value is 1.00, so it does not match: S is far easier than M. To probe scale I padded each haystack to 500 sessions with distractor sessions from other questions (never sessions that carry has_answer turns), lexical arms only:

| arm, padded to 500 sessions | s5 | s10 | t10 |
|---|---|---|---|
| random | 0.08 (0.02-0.17) | 0.08 | 0.02 |
| BM25 over whole sessions | 0.85 (0.75-0.93) | 0.97 (0.92-1.00) | n/a |
| BM25 over turns | 0.85 (0.75-0.93) | 0.87 (0.77-0.95) | 0.73 (0.62-0.83) |
| FTS5 over turns | 0.83 (0.73-0.92) | 0.87 (0.77-0.95) | 0.77 (0.65-0.87) |

Sanity verdict: still above the paper's 0.634. Likely causes (not tested): my distractors come from other questions' haystacks, so they are topically distinct and easier than the paper's M haystacks; my sample is 60 questions and excludes abstention. Not tuned to match. Dense, hybrid and Mem0 were not run padded: embedding 500 sessions on 4 CPUs is about 4 turns/s, too slow.

## Per type (S split)

Turn-level t10 is the weak spot. All per-type numbers below are S split, turn recall t10, n=10 per type. Preference questions: BM25 0.70, Mem0 0.70, hybrid 0.80, dense 0.90. Temporal reasoning: dense 0.80, hybrid 0.80, Mem0 0.90. With n=10 per type, one question is 0.10, so type gaps are not significant.

## Timing (condition matters)

Median seconds per question, S split, about 500 turns: BM25 turn 0.046, FTS5 0.014, hybrid 0.080 (embeddings cached, so excludes embedding time), Mem0 22.6 (embeddings cached, includes qdrant ingest and search), dense 129 (cold embedding on 4 CPUs). Do not compare the cached rows with the cold dense row as like for like. Padded 500 sessions medians are listed in the E0 evidence section above, in seconds.

## E0 smoke test evidence (Mem0 entity store)

E0 smoke test (experiments/e0_mem0_smoke.py): add() of 3 raw messages with infer=False, then search(). The dog-name turn ranked first (score 0.38) and the Mem0 entity store was empty afterwards, so the entity boost (weight 0.5 in the source) had nothing to act on. Also, the Mem0 BM25 slot was active on 60 of 60 questions in the E1 run (bm25_slot true in every row). LongMemEval LICENSE: MIT, confirmed from the repo LICENSE file (V8 closed).

Padded-run median seconds per question (not recall): BM25 session 0.853, BM25 turn 0.585, FTS5 0.212.

## What this does NOT show

- Mem0 default mode (LLM fact extraction, update/dedupe) was not tested: it needs an LLM and the user chose no paid calls. Only raw-turn storage plus Mem0's hybrid scoring was tested.
- Mem0's BM25 only re-ranks the semantic candidates, so it cannot rescue a miss from the embedding.
- The Hermes curated memory files (MEMORY.md 2,200 chars, USER.md 1,375 chars) cannot hold a history; they are a different job from retrieval. Capacity arithmetic below.
- Retrieval recall is not answer accuracy: no reader model was run.
- One embedder, one seed, 60 questions.

## Capacity arithmetic (Hermes curated memory)

The S split is about 115k tokens per question. MEMORY.md holds 2,200 characters, about 800 tokens (vendor docs, H), so it fits well under 1 percent of one question's history. It is a notebook for stable facts, not a store for past chats; past chats go through session_search (FTS5, BM25 rank).
