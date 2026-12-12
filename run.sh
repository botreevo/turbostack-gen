#!/bin/sh
# Generate labelled turbostack positions forever: WORKERS processes, each playing v10 games on its own seeds and
# writing one file per game under $DATA/games/<seed / 1000>/<seed>.bin. A game already written is skipped, so a
# restart carries on where it stopped (an unfinished game is lost and redone). Stops writing at DATA_CAP_MB
# (checked every 50 games a worker), and starts again if space is freed. A game that fails is logged and skipped.
#
#   WORKERS       processes (default 2)
#   ROLL_N        rollout sequences per depth-12 and depth-24 target (default 49)
#   FIRST_SEED    first seed (default 1000000, clear of every seed used for evaluation)
#   DATA          output directory (default /data)
#   DATA_CAP_MB   stop when the games use this much (default 20000)
set -eu
TS=${TS:-/usr/local/bin/ts}
WEIGHTS=${WEIGHTS:-/usr/local/share/turbostack/v10.weights}
WORKERS=${WORKERS:-2}
ROLL=${ROLL_N:-49}
FIRST=${FIRST_SEED:-1000000}
DATA=${DATA:-/data}
CAP=${DATA_CAP_MB:-20000}
mkdir -p "$DATA/games"

worker() {
  w=$1
  seed=$((FIRST + w))
  played=0
  while true; do
    dir="$DATA/games/$((seed / 1000))"
    f="$dir/$seed.bin"
    if [ ! -e "$f" ]; then
      # Measuring walks every file, so only every 50 games: the cap can be passed by at most WORKERS x 50 games
      # (~1.4 MB each worker). At the cap, check again hourly, so space freed by a copy-out is used without a restart.
      if [ $((played % 50)) -eq 0 ]; then
        said=""
        while used=$(du -sm "$DATA/games" | cut -f1); [ "$used" -ge "$CAP" ]; do
          [ -n "$said" ] || echo "worker $w: $used MB used, cap $CAP MB reached; checking hourly"
          said=1
          sleep 3600
        done
      fi
      played=$((played + 1))
      mkdir -p "$dir"
      rm -f "$f.tmp"
      # A game that fails is logged and skipped, so one bad seed can't stop this worker for good.
      if line=$("$TS" gen "$WEIGHTS" "$seed" "$f" "$ROLL" 3); then
        echo "$(date -u +%FT%TZ) $line" >> "$DATA/games.log"
      else
        echo "$(date -u +%FT%TZ) $seed failed (exit $?), skipped" >> "$DATA/games.log"
        rm -f "$f.tmp"
      fi
    fi
    seed=$((seed + WORKERS))
  done
}

echo "turbostack-gen: $WORKERS workers, $ROLL rollouts a target, from seed $FIRST, cap $CAP MB"
i=0
while [ $i -lt "$WORKERS" ]; do
  worker $i &
  i=$((i + 1))
done
wait
