#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
compile() {
  ${CC:-gcc} -O3 -march="${MARCH:-native}" -fopenmp -I. "$@" -lm
}
cat >"$tmp/test.c" <<'C'
#define main trainer_main
#include "cnn.c"
#undef main

static void check(Board *b, const char *name, float *param, float analytic) {
  float old = *param, h = .00025f;
  *param = old + h;
  build(&s.net, &online);
  float plus = value(b);
  *param = old - h;
  build(&s.net, &online);
  float minus = value(b);
  *param = old;
  float numeric = (plus - minus) / (2000*h);
  if (!isfinite(numeric) || !isfinite(analytic) || fabsf(numeric-analytic) > .001f + .015f*fabsf(analytic)) {
    fprintf(stderr, "%s numerical %.7f analytic %.7f\n", name, numeric, analytic);
    exit(1);
  }
}

int main(void) {
  _Static_assert(sizeof(Net) == 51833*sizeof(float), "unexpected spatial network size");
  initBasis();
  Pieces rng = {42};
  initSpatial(&s.net, &rng);
  // Keep empty patches away from the leaky ReLU kink for central differences.
  for (int i = 0; i < H; i++) s.net.kernel[Bits][i] = .04f*(uniform(&rng)-.5f);
  for (int i = 0; i < D; i++) s.net.out[i] = .2f*(uniform(&rng)-.5f);
  Board b = {.linesMax=130, .linesCleared=118};
  b.rows[18] = 513;
  b.rows[19] = 362;
  if (window(&b,17,0) != (1 | (3<<3) | (5<<6) | (7<<9))) fail("bad window");
  build(&s.net,&online);
  Cache c;
  Net g = {0};
  Table dt = {0};
  forward(&b,&s.net,&online,&c);
  back(&b,&c,1,&g,&dt);
  kernelGradient(&g,&dt);
#define CHECK(field) check(&b,#field,&s.net.field,g.field)
  CHECK(kernel[11][2]); CHECK(kernel[12][3]);
  CHECK(rows[5][3]); CHECK(rows[160][7]);
  CHECK(cols[286][8]); CHECK(cols[288][0]);
  CHECK(dense[480][9]); CHECK(dense[Spatial+7][5]); CHECK(dense[F][3]);
  CHECK(residual[52][1]); CHECK(residual[D][15]);
  CHECK(out[2]); CHECK(out[D]);
  b.finished = 1;
  if (value(&b) != 0) fail("terminal value");
}
C
compile -DCNN_SPATIAL "$tmp/test.c" -o "$tmp/test"
"$tmp/test"
compile -DCNN_SPATIAL cnn.c -o "$tmp/spatial"
compile -DCNN_RBF cnn.c -o "$tmp/small"
export CNN_LOSS=absolute OMP_NUM_THREADS=2
unset CNN_DEPTH CNN_GAMES CNN_PLAYER
"$tmp/spatial" new "$tmp/full" 2 1 1 1
OMP_NUM_THREADS=1 "$tmp/spatial" new "$tmp/split" 1 1 1 1
"$tmp/spatial" resume "$tmp/split" 2
cmp "$tmp/full" "$tmp/split"
if "$tmp/small" eval "$tmp/full" 1 1 2>/dev/null; then exit 1; fi
"$tmp/small" new "$tmp/control" 1 1 1 1
if "$tmp/spatial" eval "$tmp/control" 1 1 2>/dev/null; then exit 1; fi
echo "ok: spatial gradients, restart, threads and checkpoint isolation"

# The player setting applies to all move choices and to eval, never to Adam.
if CNN_PLAYER=typo "$tmp/spatial" eval "$tmp/full" 1 1 2>/dev/null; then exit 1; fi
export CNN_PLAYER=ema
"$tmp/spatial" new "$tmp/ema" 3 1 2 1
OMP_NUM_THREADS=1 "$tmp/spatial" new "$tmp/part" 1 1 2 1
"$tmp/spatial" resume "$tmp/part" 3
cmp "$tmp/ema" "$tmp/part"
cat >"$tmp/reference.c" <<'C'
#define main trainer_main
#include "cnn.c"
#undef main
int main(int argc, char **argv) {
  if (argc != 3) return 1;
  initTables();
  initBasis();
  load(argv[1]);
  if (!memcmp(&s.net, &s.target, sizeof(Net))) fail("identical checkpoints");
  build(&s.net, &online);
  build(&s.target, &slow);
  Actor start = s.actor[0];
  emaPlayer = 1;
  collect(0);
  Actor end = s.actor[0];
  Pair expected[B];
  memcpy(expected, batch, sizeof batch);
  // Independently reproduce every player decision by replacing the online weights.
  s.actor[0] = start;
  s.net = s.target;
  build(&s.net, &online);
  save(argv[2]);
  emaPlayer = 0;
  collect(0);
  if (memcmp(&s.actor[0], &end, sizeof end) || memcmp(expected, batch, sizeof batch))
    fail("EMA collection disagrees with reference");
}
C
compile -DCNN_SPATIAL "$tmp/reference.c" -o "$tmp/reference"
"$tmp/reference" "$tmp/ema" "$tmp/copy"
CNN_GAMES="$tmp/a" "$tmp/spatial" eval "$tmp/ema" 50001 20 >"$tmp/ea"
CNN_PLAYER=online CNN_GAMES="$tmp/b" "$tmp/spatial" eval "$tmp/copy" 50001 20 >"$tmp/eb"
cmp "$tmp/a" "$tmp/b"
cmp "$tmp/ea" "$tmp/eb"
echo "ok: EMA player, rollout targets, evaluation and deterministic resume"
