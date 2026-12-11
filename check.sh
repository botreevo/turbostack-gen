#!/bin/sh
# Build and check against the wac port's published games (seeds 1-3 of docs/runs/one-piece-1-200.txt and
# docs/runs/spatial.tsv on voltrevo/turbostack): exits non-zero on any difference.
set -eu
cd "$(dirname "$0")"
${CC:-gcc} -O3 -march=${MARCH:-native} -o ts ts.c -lm
expected="1 26580 350 132 20
2 31400 353 133 25
3 16640 214 72 13"
for mode in "" exact; do
  got=$(./ts play weights/v10.weights 1 3 $mode)
  [ "$got" = "$expected" ] || { echo "v10 $mode: expected\n$expected\ngot\n$got" >&2; exit 1; }
done
echo "ok: v10 seeds 1-3 match the wac port, fast and exact"
