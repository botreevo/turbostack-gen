#!/bin/sh
# rebuild.sh <dir> [threads]: trains a turbostack network from random weights, with no imported games or labels.
#
# Phase 1, 2,750 generations: greedy self-play (no lookahead), 20 games a generation, each played afterstate
#   fitted to its TD(lambda = 0.95) return, Adam at lr 1e-3 on the last 4 generations' positions, 2 epochs.
# Phase 2, to generation 11,900: the same, but each afterstate's target is its value averaged over all 7 next
#   pieces (TD(0) with an expected backup), which takes the piece luck out of the target.
#
# Phase 1 is about 40 single-core minutes; phase 2 about 8.6 single-core seconds a generation, about 22 core-hours
# in all (about 5.5 hours on 4 cores). The evaluation games each 10th generation add to that.
# With one thread (the default) a run is deterministic: the same commands reproduce every generation exactly. More
# threads change the order positions are gathered and summed in, and so the run; runs differ by thousands of points.
# The result is <dir>/latest.weights; play it with `ts play <dir>/latest.weights 1 1000 look=3`.
set -e
dir=$1 threads=${2:-1}
here=$(cd "$(dirname "$0")" && pwd)
gcc -O3 -march=native -fopenmp "$here/az.c" -lm -o "$here/az"
python3 "$here/randinit.py" "$here/weights/v10.weights" "$dir.init.weights" 1
"$here/az" new "$dir" "$dir.init.weights" > /dev/null
export OMP_NUM_THREADS=$threads AZ_SEED=40000000 AZ_GAMES=20 AZ_LOOK=0 AZ_DEEP=0 AZ_LR=1e-3 \
  AZ_RANK=0 AZ_LEVEL=1 AZ_ONLYPLAYED=1 AZ_EVAL=100 AZ_EVALEVERY=10
AZ_LAMBDA=.95 "$here/az" run "$dir" 2750 | tee -a "$dir/log"
AZ_LAMBDA=0 AZ_EXPECT=1 "$here/az" run "$dir" 11900 | tee -a "$dir/log"
