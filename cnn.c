// Raw-board afterstate value learner. See README for build and evaluation.
#define TS_BOARD_ONLY
#include "ts.c"
#include <omp.h>
#include <unistd.h>

#ifdef CNN_SPATIAL
#ifndef CNN_RBF
#define CNN_RBF
#endif
#endif

// Optional smooth encoding alongside the original scalar. Log spacing gives
// finer resolution near game end. One centre spacing per standard deviation.
#ifdef CNN_RBF
enum { Extra = 14 };
#ifdef CNN_SPATIAL
#define MAGIC 0x434e4e33
#else
#define MAGIC 0x434e4e32
#endif
static float basis[131][Extra];
static void initBasis(void) {
  for (int left = 0; left <= 130; left++) {
    double position = (Extra - 1) * log1p(left) / log1p(130);
    for (int j = 0; j < Extra; j++) {
      double d = position - j;
      basis[left][j] = exp(-.5 * d * d);
    }
  }
}
#else
enum { Extra = 0 };
#define MAGIC 0x434e4e31
#endif

enum { H = 16, A = 64, B = 512 };
#ifdef CNN_SPATIAL
enum { Bits = 12, R = 24, D = 64, Spatial = 18 * R + 10 * H, F = Spatial + Extra + 1 };
// Last row of each matrix holds the biases.
typedef struct {
  float kernel[Bits+1][H], rows[10*H+1][R], cols[18*H+1][H];
  float dense[F+1][D], residual[D+1][D], out[D+1];
} Net;
typedef struct {
  float x[F], h[D], branch[D];
} Cache;
#else
enum { Bits = 9, F = 4 * H + 2 + Extra };
typedef struct {
  float kernel[10][H], dense[F][H], out[H];
} Net;
typedef struct {
  float x[F], h[H];
} Cache;
#endif
enum { Patterns = 1 << Bits };
typedef struct {
  Board b;
  Pieces rng;
} Actor;
typedef struct {
  int magic, iter, depth, reps;
  Net net, target, m, v;
  Actor actor[A];
} State;
typedef struct {
  Board a, b;
  double u, v;
} Pair;
typedef struct {
  float t[Patterns][H];
} Table;
static State s;
static Table online, slow;
// Set once before starting workers. Training still differentiates s.net only.
static int emaPlayer;
static Pair batch[B];

static float act(float x) { return x > 0 ? x : .05f * x; }
static float deriv(float x) { return x > 0 ? 1 : .05f; }
// All binary receptive fields. Shared convolution, including bias.
static void build(const Net *net, Table *table) {
  for (int p = 0; p < Patterns; p++)
    for (int j = 0; j < H; j++) {
      float a = net->kernel[Bits][j];
      for (int i = 0; i < Bits; i++)
        if (p >> i & 1)
          a += net->kernel[i][j];
      table->t[p][j] = act(a);
    }
}
// Solid walls and floor, open ceiling.
static inline int row(const Board *b, int y) { return y == 20 ? 4095 : 2049 | (y < 0 ? 0 : b->rows[y] << 1); }
static inline int patch(int a, int b, int c, int j) {
  return ((a >> j) & 7) | (((b >> j) & 7) << 3) | (((c >> j) & 7) << 6);
}
#ifdef CNN_SPATIAL
#include "spatial.h"
#else
static float forward(const Board *b, const Net *net, const Table *table, Cache *c) {
  if (b->finished)
    return 0;
  memset(c, 0, sizeof *c);
  for (int y = 0; y < 20; y++) {
    int r = row(b, y - 1), m = row(b, y), t = row(b, y + 1);
    float *z = c->x + (y / 5) * H;
    for (int j = 0; j < 10; j++) {
      const float *w = table->t[patch(r, m, t, j)];
#pragma omp simd
      for (int k = 0; k < H; k++)
        z[k] += w[k];
    }
  }
  for (int i = 0; i < 4 * H; i++)
    c->x[i] *= .1f;
  int left = linesRemaining(b);
#ifdef CNN_RBF
  memcpy(c->x + 4 * H, basis[left], sizeof basis[left]);
#endif
  c->x[F - 2] = left / 130.f;
  c->x[F - 1] = 1;
  for (int i = 0; i < F; i++) {
#pragma omp simd
    for (int j = 0; j < H; j++)
      c->h[j] += c->x[i] * net->dense[i][j];
  }
  float v = 0;
#pragma omp simd reduction(+ : v)
  for (int j = 0; j < H; j++) {
    c->h[j] = act(c->h[j]);
    v += c->h[j] * net->out[j];
  }
  return v;
}
static void back(const Board *b, Cache *c, float e, Net *g, Table *dt) {
  if (b->finished)
    return;
  for (int j = 0; j < H; j++) {
    g->out[j] += e * c->h[j];
    c->h[j] = e * s.net.out[j] * deriv(c->h[j]);
  }
  for (int i = 0; i < F; i++) {
    float grad = 0;
#pragma omp simd reduction(+ : grad)
    for (int j = 0; j < H; j++) {
      g->dense[i][j] += c->x[i] * c->h[j];
      grad += s.net.dense[i][j] * c->h[j];
    }
    c->x[i] = grad * .1f;
  }
  for (int y = 0; y < 20; y++) {
    int r = row(b, y - 1), m = row(b, y), t = row(b, y + 1);
    float *z = c->x + (y / 5) * H;
    for (int j = 0; j < 10; j++) {
      float *w = dt->t[patch(r, m, t, j)];
#pragma omp simd
      for (int k = 0; k < H; k++)
        w[k] += z[k];
    }
  }
}
#endif
static float value(const Board *b) {
  Cache c;
  if (emaPlayer)
    return 1000 * forward(b, &s.target, &slow, &c);
  return 1000 * forward(b, &s.net, &online, &c);
}
static int rankMoves(Board *c, int n, int *second) {
  float best = -1e30f, next = -1e30f;
  int k = 0;
  for (int i = 0; i < n; i++) {
    float q = c[i].score + value(c + i);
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

typedef struct {
  int points, lines, tetrises, at129, canFinish, skipped, entryScore;
  float prediction;
} Result;

// At one line left, even the best possible continuation earns at most 1200.
// Sample once at first entry so long stalls do not dominate the mean.
static void advance(Board *b, int piece, Result *r) {
  if (r && b->linesCleared == 129 && !r->at129) {
    r->at129 = 1;
    r->prediction = value(b);
    r->entryScore = b->score;
  }
  Board cs[MAXC];
  int n = choices(b, piece, cs), second;
  if (!n) {
    b->finished = 1;
    return;
  }
  int k = rankMoves(cs, n, &second);
  if (r && b->linesCleared == 129) {
    for (int j = 0; j < n; j++) {
      if (cs[j].linesCleared >= 130) {
        r->canFinish++;
        r->skipped += cs[k].linesCleared < 130;
        break;
      }
    }
  }
  *b = cs[k];
}

static double simulate(Board b, Pieces rng, int depth) {
  int start = b.score;
  Cache c;
  for (int i = 0; i < depth && !b.finished; i++)
    advance(&b, nextPiece(&rng), NULL);
  return b.score - start + 1000 * forward(&b, &s.target, &slow, &c);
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
    Pair p = {c[k], c[j], 0, 0};
    for (int t = 0; t < s.reps; t++) {
      Pieces stream = {(uint32_t)(uniform(&r->rng) * 4294967296.)};
      // One geometric stopping time and piece stream for both candidates.
      // No legal game can last 384 pieces, even with the stack full.
      int depth = 1;
      while (depth < 384 && uniform(&r->rng) >= 1.0 / s.depth)
        depth++;
      p.u += simulate(c[k], stream, depth) / s.reps;
      p.v += simulate(c[j], stream, depth) / s.reps;
    }
    batch[i] = p;
    r->b = c[uniform(&r->rng) < .04 ? j : k];
  }
}

static void step(float *x, float *m, float *v, float d) {
  *m = .9f * *m + .1f * d;
  *v = .999f * *v + .001f * d * d;
  *x -= .0015f * *m / (sqrtf(*v) + 1e-6f);
}
// Accumulate gradients by patch before differentiating the shared filters.
static void kernelGradient(Net *g, const Table *dt) {
  for (int p = 0; p < Patterns; p++)
    for (int j = 0; j < H; j++) {
      float d = dt->t[p][j] * deriv(online.t[p][j]);
      g->kernel[Bits][j] += d;
      for (int i = 0; i < Bits; i++)
        if (p >> i & 1)
          g->kernel[i][j] += d;
    }
}

enum Loss { Paired, Equal, Absolute };

// Three passes on fixed targets, then one moving-average update. No evaluation
// games influence the weights. Both actors and rollout moves use the selected player.
// For errors u,v the loss (up to a common factor) is
// pairWeight * (u-v)^2 + weight * (u^2 + v^2). Keep sampling identical.
static void fit(enum Loss loss) {
  for (int epoch = 0; epoch < 3; epoch++)
    for (int start = 0; start < B; start += 64) {
      Net g = {0};
      Table dt = {0};
      for (int i = start; i < start + 64; i++) {
        Pair *p = batch + i;
        Cache a, b;
        float u = forward(&p->a, &s.net, &online, &a) - p->u * .001;
        float v = forward(&p->b, &s.net, &online, &b) - p->v * .001;
        float weight = loss == Paired ? .05f : 1.f;
        float diff = loss == Absolute ? 0.f : u - v;
        back(&p->a, &a, diff + weight * u, &g, &dt);
        back(&p->b, &b, -diff + weight * v, &g, &dt);
      }
      kernelGradient(&g, &dt);
#define UPDATE(x) step(&s.net.x, &s.m.x, &s.v.x, g.x)
#ifdef CNN_SPATIAL
      SPATIAL_PARAMS(UPDATE);
#else
      for (int j = 0; j < H; j++) {
        UPDATE(out[j]);
        for (int i = 0; i < F; i++)
          UPDATE(dense[i][j]);
        for (int i = 0; i < 10; i++)
          UPDATE(kernel[i][j]);
      }
#endif
#undef UPDATE
      build(&s.net, &online);
    }
#define EMA(x) s.target.x += .1f * (s.net.x - s.target.x)
#ifdef CNN_SPATIAL
  SPATIAL_PARAMS(EMA);
#else
  for (int j = 0; j < H; j++) {
    EMA(out[j]);
    for (int i = 0; i < F; i++)
      EMA(dense[i][j]);
    for (int i = 0; i < 10; i++)
      EMA(kernel[i][j]);
  }
#endif
#undef EMA
  build(&s.target, &slow);
}
// Mean predicted final score at each depth. Retain completed games at final score.
static void evaluate(int start, int n, FILE *games) {
  Result *results = games ? calloc(n, sizeof *results) : NULL;
  if (games && !results) {
    perror("game results");
    exit(1);
  }
  double score = 0, lines = 0, tets = 0, done = 0, stuck = 0, totals[384] = {0};
#pragma omp parallel for schedule(dynamic) reduction(+ : score, lines, tets, done, stuck, totals[ : 384])
  for (int i = 0; i < n; i++) {
    Pieces p = {start + i};
    Board b = {.linesMax = 130};
    for (int d = 0; d < 384; d++) {
      if (!b.finished)
        advance(&b, nextPiece(&p), games ? results + i : NULL);
      totals[d] += b.score + value(&b);
    }
    if (games) {
      results[i].points = b.score;
      results[i].lines = b.linesCleared;
      results[i].tetrises = b.tetrises;
    }
    score += b.score;
    lines += b.linesCleared;
    tets += b.tetrises;
    done += b.linesCleared >= 130;
    stuck += b.linesCleared == 125;
  }
  if (games) {
    for (int i = 0; i < n; i++) {
      Result r = results[i];
      fprintf(games, "%d %d %d %d %d %d %d %.3f %d\n", start + i, r.points, r.lines, r.tetrises, r.at129,
              r.canFinish, r.skipped, r.prediction, r.at129 ? r.points - r.entryScore : 0);
    }
    free(results);
  }
  double err = 0;
  for (int d = 0; d < 384; d++)
    err += (totals[d] - score) * (totals[d] - score);
  if (getenv("CNN_DEPTH"))
    for (int d = 0; d < 384; d++)
      fprintf(stderr, "%d %d %.3f %.3f\n", s.iter, d, totals[d] / n, score / n);
  printf("%d %.2f %.3f %.3f %.4f %.4f %.1f %.1f\n", s.iter, score / n, lines / n, tets / n, done / n,
         stuck / n, (totals[0] - score) / n, sqrt(err / 384) / n);
  fflush(stdout);
}
// Local same-build snapshots. Save optimizer, active games and RNGs as well as weights.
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
#ifndef CNN_LIBRARY
int main(int argc, char **argv) {
  const char *player = getenv("CNN_PLAYER");
  if (player && strcmp(player, "online") && strcmp(player, "ema"))
    fail("CNN_PLAYER must be online or ema");
  emaPlayer = player && !strcmp(player, "ema");
  initTables();
#ifdef CNN_RBF
  initBasis();
#endif
  if (argc == 5 && !strcmp(argv[1], "eval")) {
    load(argv[2]);
    if (emaPlayer)
      build(&s.target, &slow);
    else
      build(&s.net, &online);
    int start = number(argv[3], 2000000000), n = number(argv[4], 10000000);
    const char *path = getenv("CNN_GAMES");
    FILE *games = path ? fopen(path, "wx") : NULL;
    if (path && !games)
      fail("cannot create CNN_GAMES file");
    evaluate(start, n, games);
    if (games && (ferror(games) || fclose(games)))
      fail("cannot write game results");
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
#ifdef CNN_SPATIAL
    initSpatial(&s.net, &init);
#else
    for (int j = 0; j < H; j++) {
      for (int i = 0; i < 10; i++)
        s.net.kernel[i][j] = .7 * (uniform(&init) - .5);
      // Zero the new connections so shared parameters and initial predictions
      // match the scalar-only run, including its RNG sequence.
      for (int i = 0; i < F; i++)
        if (i < 4 * H || i >= F - 2)
          s.net.dense[i][j] = .3 * (uniform(&init) - .5);
    }
#endif
    s.target = s.net;
  } else if (argc == 4 && !strcmp(argv[1], "resume"))
    load(argv[2]);
  else
    fail("cnn new FILE UNTIL SEED MEAN_DEPTH SAMPLES | resume FILE UNTIL | eval FILE FIRST COUNT");
  enum Loss loss = Paired;
  const char *mode = getenv("CNN_LOSS");
  if (mode && !strcmp(mode, "equal"))
    loss = Equal;
  else if (mode && !strcmp(mode, "absolute"))
    loss = Absolute;
  else if (mode && strcmp(mode, "paired"))
    fail("CNN_LOSS must be paired, equal or absolute");
  int until = number(argv[3], 10000000);
  if (until <= s.iter)
    fail("UNTIL must exceed current iteration");
  build(&s.net, &online);
  build(&s.target, &slow);
  evaluate(1001, 50, NULL);
  while (s.iter < until) {
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < A; i++)
      collect(i);
    fit(loss);
    s.iter++;
    save(argv[2]);
    if (s.iter % 10 == 0 || s.iter == until)
      evaluate(1001, 50, NULL);
  }
}
#endif
