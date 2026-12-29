## S split, 60 questions

| arm | s5 | s10 | t10 | median s/question |
|---|---|---|---|---|
| random | 0.15 (0.07-0.25) | 0.37 (0.25-0.50) | 0.10 (0.03-0.18) | 0.000 |
| bm25_session | 1.00 (1.00-1.00) | 1.00 (1.00-1.00) | n/a | 0.044 |
| bm25_turn | 0.95 (0.88-1.00) | 0.98 (0.95-1.00) | 0.87 (0.78-0.95) | 0.046 |
| fts5_turn | 0.92 (0.83-0.98) | 0.98 (0.95-1.00) | 0.85 (0.75-0.93) | 0.014 |
| dense_turn | 0.98 (0.95-1.00) | 1.00 (1.00-1.00) | 0.93 (0.87-0.98) | 129.401 |
| hybrid_turn | 1.00 (1.00-1.00) | 1.00 (1.00-1.00) | 0.90 (0.82-0.97) | 0.080 |
| mem0_turn | 1.00 (1.00-1.00) | 1.00 (1.00-1.00) | 0.90 (0.82-0.97) | 22.579 |

## Padded to 500 sessions (lexical arms)

| arm_pad500 | s5 | s10 | t10 | median s/question |
|---|---|---|---|---|
| random | 0.08 (0.02-0.17) | 0.08 (0.02-0.17) | 0.02 (0.00-0.05) | 0.001 |
| bm25_session | 0.85 (0.75-0.93) | 0.97 (0.92-1.00) | n/a | 0.853 |
| bm25_turn | 0.85 (0.75-0.93) | 0.87 (0.77-0.95) | 0.73 (0.62-0.83) | 0.585 |
| fts5_turn | 0.83 (0.73-0.92) | 0.87 (0.77-0.95) | 0.77 (0.65-0.87) | 0.212 |

### per type: bm25_turn

| type | s5 | s10 | t10 |
|---|---|---|---|
| knowledge-update (n=10) | 1.00 | 1.00 | 0.90 |
| multi-session (n=10) | 0.90 | 1.00 | 0.90 |
| single-session-assistant (n=10) | 1.00 | 1.00 | 0.90 |
| single-session-preference (n=10) | 0.80 | 0.90 | 0.70 |
| single-session-user (n=10) | 1.00 | 1.00 | 0.90 |
| temporal-reasoning (n=10) | 1.00 | 1.00 | 0.90 |

### per type: dense_turn

| type | s5 | s10 | t10 |
|---|---|---|---|
| knowledge-update (n=10) | 1.00 | 1.00 | 1.00 |
| multi-session (n=10) | 1.00 | 1.00 | 1.00 |
| single-session-assistant (n=10) | 1.00 | 1.00 | 1.00 |
| single-session-preference (n=10) | 1.00 | 1.00 | 0.90 |
| single-session-user (n=10) | 1.00 | 1.00 | 0.90 |
| temporal-reasoning (n=10) | 0.90 | 1.00 | 0.80 |

### per type: hybrid_turn

| type | s5 | s10 | t10 |
|---|---|---|---|
| knowledge-update (n=10) | 1.00 | 1.00 | 1.00 |
| multi-session (n=10) | 1.00 | 1.00 | 1.00 |
| single-session-assistant (n=10) | 1.00 | 1.00 | 0.90 |
| single-session-preference (n=10) | 1.00 | 1.00 | 0.80 |
| single-session-user (n=10) | 1.00 | 1.00 | 0.90 |
| temporal-reasoning (n=10) | 1.00 | 1.00 | 0.80 |

### per type: mem0_turn

| type | s5 | s10 | t10 |
|---|---|---|---|
| knowledge-update (n=10) | 1.00 | 1.00 | 1.00 |
| multi-session (n=10) | 1.00 | 1.00 | 1.00 |
| single-session-assistant (n=10) | 1.00 | 1.00 | 0.90 |
| single-session-preference (n=10) | 1.00 | 1.00 | 0.70 |
| single-session-user (n=10) | 1.00 | 1.00 | 0.90 |
| temporal-reasoning (n=10) | 1.00 | 1.00 | 0.90 |
