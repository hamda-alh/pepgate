#!/usr/bin/env bash
# full grid: 3 models x 2 experiments x 5 seeds, 8 at a time on 2 threads each
set -euo pipefail
cd "$(dirname "$0")/.."

JOBS=${JOBS:-8}
SEEDS=${SEEDS:-"0 1 2 3 4"}

for model in absolute delta_concat delta_antisym; do
  for experiment in identity scaffold; do
    for seed in $SEEDS; do
      echo "$model $experiment $seed"
    done
  done
done | xargs -P "$JOBS" -n 3 bash -c \
  'OMP_NUM_THREADS=2 python pipeline/train.py --model "$0" --experiment "$1" --seed "$2" --threads 2'
