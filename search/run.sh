#!/bin/sh
# One process per data directory. Only numbered directories are committed rounds.
set -eu
depth=$1
case "$depth" in 2|3) ;; *) exit 2 ;; esac
seed=$2
limit=500 games=128 interval=20 wide=100 tests=1000 expensive=150 probes=100
mode=${3:-full}
case "$mode" in
  smoke) limit=2 games=2 interval=1 wide=2 tests=2 expensive=1 probes=1 ;;
  full) ;;
  *) exit 2 ;;
esac
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
key="search-v1 $mode $depth $(sha256sum "$seed" | cut -d' ' -f1)"
if [ ! -d 0 ]; then
  [ ! -e 1 ] || exit 1
  mkdir -p pending
  cp "$seed" pending/model.bin
  echo "$key" >pending/config
  echo 0 >pending/cpu
  (cd pending && sha256sum model.bin config cpu >checks)
  mv pending 0
fi
[ "$(cat 0/config)" = "$key" ] || { echo "wrong teacher, mode or weights" >&2; exit 1; }
r=0
while [ -d "$((r+1))" ]; do r=$((r+1)); done
[ "$r" -le "$limit" ]
(cd 0 && sha256sum -c --status checks)
[ "$r" -eq 0 ] || (cd "$r" && sha256sum -c --status checks)
echo "teacher=$depth resume=$r"
evaluate() {
  dir=$r/evaluating
  mkdir -p "$dir"
  for level in -1 0 1 2 3; do
    count=$tests
    if [ "$level" -eq 3 ]; then
      [ $((r%wide)) -eq 0 ] || continue
      count=$expensive
    fi
    file=$dir/d$level
    search-train eval "$r/model.bin" "$r" "$level" "$count" >"$file.games" 2>"$file.stats" || { cat "$file.stats" >&2; exit 1; }
    [ "$(wc -l <"$file.games")" -eq "$count" ]
    mean=$(awk '{s+=$2}END{print s/NR}' "$file.games")
    echo "teacher=$depth round=$r depth=$level score=$mean $(cat "$file.stats")"
  done
  search-train probe "$r/model.bin" "$r" 0 "$probes" >"$dir/drift"
  [ -s "$dir/drift" ]
  mv "$dir" "$r/eval"
}
while :; do
  # Latest three batches plus the next generation make a four-round window.
  if [ "$r" -ge 4 ]; then rm -f "$((r-3))/replay"; fi
  if [ $((r%interval)) -eq 0 ] && [ ! -d "$r/eval" ]; then evaluate; fi
  [ "$r" -lt "$limit" ] || break
  for i in "$r" "$((r-1))" "$((r-2))"; do
    [ "$i" -le 0 ] || (cd "$i" && sha256sum -c --status replay.sha256)
  done
  mkdir -p pending
  search-train train "$r/model.bin" "$r" "$depth" "$games" >pending/fit 2>pending/time || { cat pending/time >&2; exit 1; }
  [ "$(wc -l <pending/games)" -eq "$games" ]
  awk -F'[ =]' -v prev="$(cat "$r/cpu")" '$3=="round_cpu" && $4>0 {print sprintf("%.3f",prev+$4); ok=1} END{exit !ok}' pending/time >pending/cpu
  (cd pending && sha256sum replay >replay.sha256 && sha256sum model.bin fit games time cpu >checks)
  r=$((r+1))
  mv pending "$r"
  echo "teacher=$depth round=$r $(cat "$r/fit") $(cat "$r/time") total_cpu=$(cat "$r/cpu")"
done
echo "teacher=$depth completed $limit rounds"
