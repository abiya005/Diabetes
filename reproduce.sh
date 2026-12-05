#!/usr/bin/env bash
# Reproduce every result in the paper from the raw data, then check it against the paper.
# Runtime: about 20 minutes on a 2-core CPU. Output goes to ./reproduction (git-ignored).
#
#   bash reproduce.sh            full run (10 seeds, 1,000 bootstrap/permutation resamples)
#   SEEDS="0 1" bash reproduce.sh   fewer seeds, for a quick check (will not match the paper)
set -euo pipefail

OUT="${OUT:-reproduction}"
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
D15=data/brfss2015.csv
D21=data/brfss2021.csv

echo "== Checking input data checksums"
(cd data && sha256sum -c SHA256SUMS)

run() { python -m dfr.run "$D15" "$D21" "$OUT/results" "$@"; }

echo "== Stage 1/5: equal-budget hyperparameter tuning"
run tune
echo "== Stage 2/5: training and evaluation over seeds: $SEEDS"
run seed $SEEDS
echo "== Stage 3/5: seed-0 inference and duplicate-retention sensitivity"
run extras 1000 1000
echo "== Stage 4/5: collecting results"
run collect
echo "== Stage 5/5: tables, figures and reported numbers"
python -m dfr.tables  "$OUT/results" "$OUT/paper_outputs"
python -m dfr.figures "$OUT/results" "$OUT/paper_outputs"

echo "== Verifying against the paper"
python scripts/verify.py "$OUT/paper_outputs"
