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
