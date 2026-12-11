#!/bin/sh
# Generate labelled turbostack positions forever: WORKERS processes, each playing v10 games on its own seeds and
# writing one file per game under $DATA/games/<seed / 1000>/<seed>.bin. A game already written is skipped, so a
# restart carries on where it stopped (an unfinished game is lost and redone). Stops writing at DATA_CAP_MB.
#
#   WORKERS       processes (default 2)
#   T3_FRACTION   share of positions also given a three-piece target (default 0.1)
#   FIRST_SEED    first seed (default 1000000, clear of every seed used for evaluation)
#   DATA          output directory (default /data)
#   DATA_CAP_MB   stop when the games use this much (default 20000)
set -eu
TS=${TS:-/usr/local/bin/ts}
WEIGHTS=${WEIGHTS:-/usr/local/share/turbostack/v10.weights}
WORKERS=${WORKERS:-2}
T3=${T3_FRACTION:-0.1}
FIRST=${FIRST_SEED:-1000000}
DATA=${DATA:-/data}
CAP=${DATA_CAP_MB:-20000}
mkdir -p "$DATA/games"

worker() {
  w=$1
  seed=$((FIRST + w))
  while true; do
    dir="$DATA/games/$((seed / 1000))"
    f="$dir/$seed.bin"
    if [ ! -e "$f" ]; then
      used=$(du -sm "$DATA/games" | cut -f1)
      if [ "$used" -ge "$CAP" ]; then
        echo "worker $w: $used MB used, cap $CAP MB reached; idle"
        while true; do sleep 3600; done
      fi
      mkdir -p "$dir"
      rm -f "$f.tmp"
      line=$("$TS" gen "$WEIGHTS" "$seed" "$f" "$T3" 3)
      echo "$(date -u +%FT%TZ) $line" >> "$DATA/games.log"
    fi
    seed=$((seed + WORKERS))
  done
}

echo "turbostack-gen: $WORKERS workers, three-piece share $T3, from seed $FIRST, cap $CAP MB"
i=0
while [ $i -lt "$WORKERS" ]; do
  worker $i &
  i=$((i + 1))
done
wait
