#!/bin/sh
set -eu
cd "$(dirname "$0")"
root=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PATH="$tmp:$PATH" OMP_NUM_THREADS=2
gcc -O3 -march=native -fopenmp search/main.c -lm -o "$tmp/search-train"
cd "$tmp"
run() { "$root/search/run.sh" "$1" "$root/weights/search-v1.bin" smoke; }
for d in 2 3; do
  mkdir "$d"
  cd "$tmp/$d"
  run "$d"
  [ "$(wc -l <2/eval/d3.games)" -eq 1 ]
  [ "$(wc -l <2/eval/d-1.games)" -eq 2 ]
  sha256sum 2/model.bin >expected
  rm -rf 2 1/eval
  mkdir pending
  echo partial >pending/model.bin
  run "$d"
  sha256sum -c expected
  [ -s 1/eval/drift ]
  if run "$((5-d))"; then exit 1; fi
  cd "$tmp"
done
cmp 2/0/model.bin 3/0/model.bin
if cmp -s 2/2/model.bin 3/2/model.bin; then exit 1; fi
rm -rf 2/2
echo damaged >>2/1/replay
cd 2
if run 2; then exit 1; fi
echo 'search checks passed'
