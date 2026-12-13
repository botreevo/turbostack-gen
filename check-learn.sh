#!/bin/sh
# Exercise checkpoints across different thread counts and a partial write.
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
${CC:-gcc} -O3 -march="${MARCH:-native}" -fopenmp learn.c -lm -o "$tmp/learn"
cd "$tmp"
export OMP_NUM_THREADS=2
./learn new full 3 1 2 2
OMP_NUM_THREADS=1 ./learn new split 1 1 2 2
echo incomplete >split.tmp
./learn resume split 3
cmp full split
./learn eval split 1 10
if ./learn new split 4 1 2 2 2>/dev/null; then exit 1; fi
echo incomplete >bad
if ./learn resume bad 4 2>/dev/null; then exit 1; fi
echo "ok: checkpoint, restart and thread determinism"
./learn calibrate full policy.score 2000000 32
OMP_NUM_THREADS=1 ./learn calibrate split again.score 2000000 32
cmp policy.score again.score
./learn depth full policy.score 1 10 >depths
actual=$(./learn eval full 1 10 | awk '{print $2}')
awk -v actual="$actual" 'NR>1 && ($1 != NR-2 || $5 != actual) {exit 1}
  END {if (NR != 385 || $2 != actual || $3 != actual || $4 != actual) exit 1}' depths
./learn new other 1 2 2 2
if ./learn depth other policy.score 1 10 2>/dev/null; then exit 1; fi
echo "ok: score model, policy binding and terminal depth"
for mode in single dual; do
  export LEARN_OBJECTIVE=$mode
  ./learn new "$mode" 2 1 2 1
  OMP_NUM_THREADS=1 ./learn new first 1 1 2 1
  ./learn resume first 2
  cmp "$mode" first
  rm first
done
if LEARN_OBJECTIVE=typo ./learn resume full 4 2>/dev/null; then exit 1; fi
echo "ok: both return objectives resume deterministically"
