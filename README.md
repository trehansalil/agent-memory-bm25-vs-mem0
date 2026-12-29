# agent-memory-bm25-vs-mem0

Small CPU-only benchmark: is BM25 enough for agent memory, or do you need dense retrieval, Mem0 or Hermes-style memory?

Data: LongMemEval S (cleaned), 60 questions (10 per type x 6 types, abstention excluded), seed 42. No LLM calls, no paid APIs. Mem0 is tested as a raw-turn store (add with infer=False); its LLM fact extraction and update logic are NOT tested.

![headline](fig1-headline.png)

## Reproduce

    pip install -r experiments/requirements.txt
    bash download_data.sh
    cd experiments
    pytest -q
    python e1_retrieval.py --arm bm25_turn           # also: random bm25_session fts5_turn dense_turn hybrid_turn mem0_turn
    python e1_retrieval.py --arm bm25_session --pad-to 500   # padded sanity probe, lexical arms only
    python e3_report.py > ../results/REPORT.md

Results from my run are in results/ (one JSON per arm, per-question rows plus bootstrap CIs, 10,000 resamples, seed 0).
Machine: Linux, 4 CPU, 7.7 GB RAM, Python 3.12. Versions are pinned in experiments/requirements.txt.

## Caveats

- The S split is near ceiling; padded runs (500 sessions, distractors from other questions) are a scale probe, not the paper's M split. My padded BM25 session recall at 5 is 0.85; the paper's Table 9 (very likely M) reports 0.634. Not tuned to match.
- Hybrid and Mem0 timings reuse cached embeddings and exclude embedding time.
- One seed, one embedder (BAAI/bge-small-en-v1.5), 60 questions.

Blog post: https://www.saliltrehan.com/post/agent-memory-bm25-vs-mem0
LongMemEval is MIT licensed (Di Wu et al.); data is downloaded, not redistributed here.
