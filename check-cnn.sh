#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
build() {
  source_file="$1"; output_file="$2"; shift 2
  ${CC:-gcc} -O3 -march="${MARCH:-native}" -fopenmp -I. "$@" "$source_file" -lm -o "$output_file"
}
build cnn.c "$tmp/cnn"
export OMP_NUM_THREADS=2
unset CNN_LOSS CNN_DEPTH CNN_GAMES CNN_PLAYER
"$tmp/cnn" new "$tmp/full" 3 1 2 2
OMP_NUM_THREADS=1 "$tmp/cnn" new "$tmp/split" 1 1 2 2
"$tmp/cnn" resume "$tmp/split" 3
cmp "$tmp/full" "$tmp/split"
CNN_DEPTH=1 "$tmp/cnn" eval "$tmp/full" 1 20 2>"$tmp/depth"
awk 'END {if(NR!=384 || $3!=$4)exit 1}' "$tmp/depth"
cat >"$tmp/gradient.c" <<'C'
#define main trainer_main
#include "cnn.c"
#undef main

static void check(Board *b,float *weight,float gradient) {
  float old=*weight, h=.0005f;
  *weight=old+h;
  build(&s.net,&online);
  float plus=value(b);
  *weight=old-h;
  build(&s.net,&online);
  float minus=value(b);
  *weight=old;
  float numerical=(plus-minus)/(2000*h);
  if (!isfinite(numerical) || fabsf(gradient-numerical)>.001f+.01f*fabsf(gradient))
    fail("gradient mismatch");
}
int main(int argc,char **argv) {
  initTables();
#ifdef CNN_RBF
  initBasis();
#endif
  load(argv[1]);
  build(&s.net,&online);
  Board b={.linesMax=130};
  for(int i=0;i<8;i++)advance(&b,i%7,NULL);
  Cache c;
  Net g={0};
  Table dt={0};
  forward(&b,&s.net,&online,&c);
  back(&b,&c,1,&g,&dt);
  kernelGradient(&g,&dt);
  for(int j=0;j<H;j++){
    check(&b,&s.net.kernel[9][j],g.kernel[9][j]);
    check(&b,&s.net.kernel[j%9][j],g.kernel[j%9][j]);
    check(&b,&s.net.dense[F-2][j],g.dense[F-2][j]);
    check(&b,&s.net.out[j],g.out[j]);
#ifdef CNN_RBF
    check(&b,&s.net.dense[F-3][j],g.dense[F-3][j]);
#endif
  }
#ifdef CNN_RBF
  // With just one line left the active kernels must move toward the low end.
  b.linesCleared = 129;
  forward(&b,&s.net,&online,&c);
  if (c.x[4*H+2] < .95f || c.x[F-3] > .01f) fail("bad endgame encoding");
  b.finished = 1;
  if (value(&b) != 0) fail("nonzero terminal value");
#endif
  return 0;
}
C
build "$tmp/gradient.c" "$tmp/gradient"
"$tmp/gradient" "$tmp/full"
echo "ok: resumed weights, depth report and gradients"

CNN_GAMES="$tmp/games" "$tmp/cnn" eval "$tmp/full" 1 20 >"$tmp/summary"
"$tmp/cnn" eval "$tmp/full" 1 20 | cmp - "$tmp/summary"
awk 'NF!=9 || $1!=NR || $7>$6 {exit 1} END {if(NR!=20)exit 1}' "$tmp/games"
if CNN_LOSS=unknown "$tmp/cnn" resume "$tmp/full" 4 2>/dev/null; then exit 1; fi
for mode in equal absolute; do
  export CNN_LOSS=$mode
  "$tmp/cnn" new "$tmp/$mode" 3 1 2 2
  "$tmp/cnn" new "$tmp/$mode-part" 1 1 2 2
  OMP_NUM_THREADS=1 "$tmp/cnn" resume "$tmp/$mode-part" 3
  cmp "$tmp/$mode" "$tmp/$mode-part"
  if cmp -s "$tmp/$mode" "$tmp/full"; then exit 1; fi
done
if cmp -s "$tmp/equal" "$tmp/absolute"; then exit 1; fi
echo "ok: loss variants and per-game diagnostics"

build cnn.c "$tmp/rbf" -DCNN_RBF
build "$tmp/gradient.c" "$tmp/gradient-rbf" -DCNN_RBF
export CNN_LOSS=absolute
"$tmp/rbf" new "$tmp/rbf-full" 3 1 2 2
OMP_NUM_THREADS=1 "$tmp/rbf" new "$tmp/rbf-part" 1 1 2 2
"$tmp/rbf" resume "$tmp/rbf-part" 3
cmp "$tmp/rbf-full" "$tmp/rbf-part"
"$tmp/gradient-rbf" "$tmp/rbf-full"
if "$tmp/cnn" eval "$tmp/rbf-full" 1 1 2>/dev/null; then exit 1; fi
if "$tmp/rbf" eval "$tmp/full" 1 1 2>/dev/null; then exit 1; fi
echo "ok: smooth encoding, gradients, restart and checkpoint isolation"
