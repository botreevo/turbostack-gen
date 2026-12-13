// Compile with gcc -O3 -march=native -fopenmp learn.c -lm -o learn
#define TS_BOARD_ONLY
#include "ts.c"
#include <omp.h>
#include <unistd.h>
// One batch advances each persistent game by 16 decisions.
enum { F = 32, H = 32, A = 128, B = 2048 };

typedef struct {
  float x[F];
} X;
typedef struct {
  Board b;
  Pieces rng;
} Actor;
typedef struct {
  X a, b;
  double u, v;
} Pair;
typedef struct {
  float w[F + 1][H];
} Net;
typedef struct {
  int magic, iter, depth, reps;
  Net net, m, v;
  Actor actor[A];
} State;
static State s;
static Pair batch[B];

// Structural features only. The learned weights decide how to trade height, holes,
// surface differences, wells and row occupancy against each other.
static X features(const Board *b) {
  X f = {0};
  if (b->finished)
    return f;
  // x[18] and x[24] are unused zero bins in one-based histograms.
  float *x = f.x;
  x[0] = 1;
  x[1] = linesRemaining(b) / 130.f;
  int h[12] = {16}, hi = 0, lo = 16;
  h[11] = 16;
  for (int j = 1; j <= 10; j++) {
    unsigned c = b->cols[j - 1];
    int t = h[j] = bitLength(c), holes = t - __builtin_popcount(c);
    if (t > hi)
      hi = t;
    if (t < lo)
      lo = t;
    x[2] += t * .01f;
    x[3] += holes * .2f;
    x[4] += (holes > 0) * .25f;
    x[5] += __builtin_popcount((c >> 1) & ~c) * .25f;
    x[6] += bitLength((~c) & ((1u << t) - 1)) * .05f;
  }
  x[7] = hi * .1f;
  x[8] = lo * .1f;
  x[9] = hi * hi * .005f;
  for (int j = 1; j <= 10; j++) {
    int a = h[j - 1], t = h[j], c = h[j + 1], d = (a < c ? a : c) - t;
    if (j < 10) {
      int k = abs(c - t);
      x[10] += .05f * k;
      x[11 + (k > 4 ? 4 : k)] += .2f;
    }
    if (d > 0) {
      x[16] += .1f * d;
      x[17] += .02f * d * d;
      x[18 + (d > 4 ? 4 : d)] += .5f;
      if (j == 1 || j == 10)
        x[23] += .1f * d;
    }
  }
  for (int i = 20 - hi; i < 20; i++) {
    int r = b->rows[i], g = 10 - __builtin_popcount(r);
    x[24 + (g > 5 ? 5 : g)] += .2f;
    x[30] += __builtin_popcount(((r << 1) | 1) ^ (r | 1024)) * .02f;
  }
  x[31] = (130 - b->linesCleared < 5);
  return f;
}

static float forward(X f, float *h) {
  for (int j = 0; j < H; j++)
    h[j] = 0;
  for (int i = 0; i < F; i++) {
#pragma omp simd
    for (int j = 0; j < H; j++)
      h[j] += f.x[i] * s.net.w[i][j];
  }
  float v = 0;
#pragma omp simd reduction(+ : v)
  for (int j = 0; j < H; j++) {
    h[j] = h[j] > 0 ? h[j] : .05f * h[j];
    v += s.net.w[F][j] * h[j];
  }
  return v;
}

static float value(X f) {
  float h[H];
  return 1000 * forward(f, h);
}

static int rankMoves(Board *c, int n, int *second) {
  float best = -1e30f, next = -1e30f;
  int k = 0;
  for (int i = 0; i < n; i++) {
    float q = c[i].score + value(features(c + i));
    if (q > best) {
      next = best;
      *second = k;
      best = q;
      k = i;
    } else if (q > next) {
      next = q;
      *second = i;
    }
  }
  return k;
}

static void advance(Board *b, int p) {
  Board cs[MAXC];
  int n = choices(b, p, cs), j;
  if (!n)
    b->finished = 1;
  else
    *b = cs[rankMoves(cs, n, &j)];
}

// Optional training objectives, chosen independently of the checkpoint.
enum { Paired, Single, Dual };
enum { Horizon = 384, ReturnGames = 64 };
static int objective;
static double calibratedValue(const Board *b);
static X anchors[B];
static float returns[B];

// Remaining score from an afterstate. The root clear is already known to the player.
static double simulate(Board b, Pieces rng) {
  int start = b.score;
  for (int i = 0; i < s.depth && !b.finished; i++)
    advance(&b, nextPiece(&rng));
  return b.score - start + (objective == Dual ? calibratedValue(&b) : value(features(&b)));
}

// Half the challengers are runners-up, half uniform alternatives. Pair the
// future piece streams so that both moves face the same draws.
static void collect(int a) {
  Actor *r = &s.actor[a];
  Board c[MAXC];
  for (int i = a; i < B; i += A) {
    int n;
    do {
      if (r->b.finished)
        r->b = (Board){.linesMax = 130};
      n = choices(&r->b, nextPiece(&r->rng), c);
      if (n < 2) {
        if (n)
          r->b = c[0];
        else
          r->b.finished = 1;
      }
    } while (n < 2);
    int j = 0, k = rankMoves(c, n, &j);
    if (uniform(&r->rng) < .5)
      j = (k + 1 + (int)(uniform(&r->rng) * (n - 1))) % n;
    Pair p = {features(c + k), features(c + j), 0, 0};
    for (int t = 0; t < s.reps; t++) {
      Pieces stream = {(uint32_t)(uniform(&r->rng) * 4294967296.)};
      p.u += simulate(c[k], stream) / s.reps;
      p.v += simulate(c[j], stream) / s.reps;
    }
    batch[i] = p;
    r->b = c[uniform(&r->rng) < .04 ? j : k];
  }
}

static void back(Net *g, X x, float *h, float e) {
  for (int j = 0; j < H; j++) {
    g->w[F][j] += e * h[j];
    h[j] = e * s.net.w[F][j] * (h[j] > 0 ? 1 : .05f);
  }
  for (int i = 0; i < F; i++)
    for (int j = 0; j < H; j++)
      g->w[i][j] += x.x[i] * h[j];
}

// Sample one afterstate per stratum from each complete greedy trajectory.
// Each minibatch sees 64 independent games, with staggered stages of play.
static void anchorGame(int i, int first) {
  Pieces p = {first + i};
  Board b = {.linesMax = 130};
  X x[Horizon];
  int score[Horizon], n = 0;
  while (!b.finished) {
    advance(&b, nextPiece(&p));
    if (!b.finished) {
      x[n] = features(&b);
      score[n++] = b.score;
    }
  }
  for (int j = 0; j < B / ReturnGames; j++) {
    int k = ReturnGames * j + i;
    int t = ((j + i) % (B / ReturnGames)) * n / (B / ReturnGames);
    anchors[k] = x[t];
    returns[k] = .001f * (b.score - score[t]);
  }
}

// Adam without bias correction on squared differences of prediction errors plus 5% individual error.
// All targets come from the same frozen network before the first update.
static void fit(void) {
  for (int epoch = 0; epoch < 4; epoch++)
    for (int start = 0; start < B; start += 64) {
      Net g = {0};
      for (int i = start; i < start + 64; i++) {
        Pair p = batch[i];
        float a[H], b[H];
        float u = forward(p.a, a) - p.u * .001, v = forward(p.b, b) - p.v * .001;
        back(&g, p.a, a, u - v + .05f * u);
        back(&g, p.b, b, v - u + .05f * v);
        if (objective == Single) {
          float error = forward(anchors[i], a) - returns[i];
          back(&g, anchors[i], a, .05f * error);
        }
      }
      for (int i = 0; i <= F; i++)
        for (int j = 0; j < H; j++) {
          float d = g.w[i][j];
          float m = s.m.w[i][j] = .9f * s.m.w[i][j] + .1f * d;
          float v = s.v.w[i][j] = .999f * s.v.w[i][j] + .001f * d * d;
          s.net.w[i][j] -= .002f * m / (sqrtf(v) + 1e-6f);
        }
    }
}

static double evaluate(int start, int n, int log) {
  double score = 0, lines = 0, tets = 0, done = 0;
#pragma omp parallel for reduction(+ : score, lines, tets, done) schedule(dynamic)
  for (int i = 0; i < n; i++) {
    Pieces p = {start + i};
    Board b = {.linesMax = 130};
    while (!b.finished)
      advance(&b, nextPiece(&p));
    score += b.score;
    lines += b.linesCleared;
    tets += b.tetrises;
    done += b.linesCleared >= 130;
  }
  if (log) {
    printf("%d %.2f %.3f %.3f %.4f\n", s.iter, score / n, lines / n, tets / n, done / n);
    fflush(stdout);
  }
  return score / n;
}

// Local same-build snapshots. Save optimizer, active games and RNGs as well as weights.
#define MAGIC 0x54535031
static void fail(const char *msg) {
  fprintf(stderr, "%s\n", msg);
  exit(1);
}

static int number(const char *p, int max) {
  char *end;
  long n = strtol(p, &end, 10);
  if (*end || n < 1 || n > max)
    fail("invalid positive integer or out of range");
  return (int)n;
}

static void save(const char *path) {
  char tmp[4096];
  if (snprintf(tmp, sizeof tmp, "%s.tmp", path) >= (int)sizeof tmp)
    fail("path too long");
  FILE *f = fopen(tmp, "wb");
  if (!f || fwrite(&s, sizeof s, 1, f) != 1 || fclose(f) || rename(tmp, path))
    fail("cannot save checkpoint");
}

static void load(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f || fread(&s, sizeof s, 1, f) != 1 || fgetc(f) != EOF || fclose(f) || s.magic != MAGIC ||
      s.iter < 0 || s.iter > 10000000 || s.depth < 1 || s.depth > 256 || s.reps < 1 || s.reps > 256)
    fail("missing or incompatible checkpoint");
}
#include "score.h"

int main(int argc, char **argv) {
  initTables();
  if (argc == 6 && (!strcmp(argv[1], "calibrate") || !strcmp(argv[1], "depth"))) {
    load(argv[2]);
    scoreRun(number(argv[4], 2000000000), number(argv[5], 10000000), argv[3], !strcmp(argv[1], "calibrate"));
    return 0;
  }
  if (argc == 5 && !strcmp(argv[1], "eval")) {
    load(argv[2]);
    evaluate(number(argv[3], 2000000000), number(argv[4], 10000000), 1);
    return 0;
  }
  if (argc == 7 && !strcmp(argv[1], "new")) {
    if (access(argv[2], F_OK) == 0)
      fail("checkpoint already exists, use resume");
    s.magic = MAGIC;
    int seed = number(argv[4], 400000);
    s.depth = number(argv[5], 256);
    s.reps = number(argv[6], 256);
    for (int a = 0; a < A; a++) {
      s.actor[a].rng.state = seed * 10000u + a;
      s.actor[a].b.linesMax = 130;
    }
    Pieces init = {seed};
    for (int i = 0; i < F; i++)
      for (int j = 0; j < H; j++)
        s.net.w[i][j] = .5 * (uniform(&init) - .5);
  } else if (argc == 4 && !strcmp(argv[1], "resume"))
    load(argv[2]);
  else
    fail("learn new FILE UNTIL SEED DEPTH SAMPLES | resume FILE UNTIL | eval FILE FIRST COUNT | calibrate/depth FILE MODEL FIRST COUNT");
  int until = number(argv[3], 10000000);
  if (until <= s.iter)
    fail("UNTIL must exceed current iteration");
  const char *mode = getenv("LEARN_OBJECTIVE");
  if (mode && !strcmp(mode, "single"))
    objective = Single;
  else if (mode && !strcmp(mode, "dual"))
    objective = Dual;
  else if (mode && strcmp(mode, "paired"))
    fail("unknown LEARN_OBJECTIVE");
  evaluate(1001, 100, 1);
  while (s.iter < until) {
    int first = 1100000000 + ReturnGames * s.iter;
    if (objective == Single) {
#pragma omp parallel for schedule(dynamic)
      for (int i = 0; i < ReturnGames; i++)
        anchorGame(i, first);
    } else if (objective == Dual) {
      scoreRun(first, ReturnGames, NULL, 1);
    }
#pragma omp parallel for schedule(dynamic)
    for (int a = 0; a < A; a++)
      collect(a);
    Net old = s.net;
    fit();
    s.iter++;
    // Select a step using paired games, fresh each iteration. Keep Adam moments
    // and advance the actors even when the current weights win.
    Net proposed = s.net;
    int start = 10000000 + 100 * s.iter;
    double best = evaluate(start, 48, 0);
    Net winner = proposed;
    int choice = 0;
    for (int k = 1; k <= 2; k++) {
      for (int i = 0; i <= F; i++)
        for (int j = 0; j < H; j++)
          s.net.w[i][j] = k == 2 ? old.w[i][j] : .5f * (old.w[i][j] + proposed.w[i][j]);
      double r = evaluate(start, 48, 0);
      if (r >= best) {
        best = r;
        winner = s.net;
        choice = k;
      }
    }
    if (getenv("LEARN_TRACE"))
      fprintf(stderr, "iteration %d: step %.1f, selection score %.2f\n", s.iter, 1.0 - .5 * choice, best);
    s.net = winner;
    save(argv[2]);
    if (s.iter % 5 == 0 || s.iter == until)
      evaluate(1001, 100, 1);
  }
}
