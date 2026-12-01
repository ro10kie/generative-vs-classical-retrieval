#!/usr/bin/env bash
# Download the OTTO data from Kaggle.
#
# Layout:
#   data/raw/otto-recsys-train.jsonl         train sessions (dataset otto/recsys-dataset)
#   data/raw/competition/test.jsonl          truncated test sessions, for Kaggle late submissions
#   data/raw/competition/sample_submission.csv
#   data/heldout/otto-recsys-test.jsonl      full test-week sessions; contains the test labels.
#                                            Read only by the organizers'-protocol yardstick
#                                            (docs/design.md, section 4.5).
#
# Needs Kaggle API credentials configured outside the repository and the competition rules
# accepted on kaggle.com.
set -euo pipefail

DATA="${DATA_DIR:-data}"
mkdir -p "$DATA/raw/competition" "$DATA/heldout"

if [[ ! -f "$DATA/raw/otto-recsys-train.jsonl" ]]; then
  uv run kaggle datasets download otto/recsys-dataset -p "$DATA/raw" --unzip
  mv "$DATA/raw/otto-recsys-test.jsonl" "$DATA/heldout/otto-recsys-test.jsonl"
fi

for f in test.jsonl sample_submission.csv; do
  if [[ ! -f "$DATA/raw/competition/$f" ]]; then
    uv run kaggle competitions download otto-recommender-system -f "$f" -p "$DATA/raw/competition"
    if [[ -f "$DATA/raw/competition/$f.zip" ]]; then
      unzip -o -q "$DATA/raw/competition/$f.zip" -d "$DATA/raw/competition"
      rm "$DATA/raw/competition/$f.zip"
    fi
  fi
done

ls -l "$DATA/raw" "$DATA/raw/competition" "$DATA/heldout"
