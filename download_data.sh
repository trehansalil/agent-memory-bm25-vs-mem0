#!/usr/bin/env bash
# Downloads LongMemEval S (cleaned, MIT licence, upstream: xiaowu0162/LongMemEval). About 277 MB.
set -euo pipefail
mkdir -p data
curl -L -o data/longmemeval_s_cleaned.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
python -m spacy download en_core_web_sm
