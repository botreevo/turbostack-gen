// Joint small-network expert iteration. Reuse the smooth value network and board rules.
#define CNN_LIBRARY
#define CNN_RBF
#include "../cnn.c"
#include "policy.h"
#include "search.h"
#include <sys/resource.h>
#include <time.h>

enum { MBS = 128, Games = 128, MaxMoves = 400, Keep = 4, FirstSeed = 910769 };
typedef struct {
  Policy p, m, v;
  Net onlineNet, mv, vv;
} Learn;
static Learn learn;
// Store at most three policy targets. Reconstruct both afterstates on demand.
typedef struct {
  Board b;
  int piece, n, z, best, rival;
  float diff;
  unsigned char idx[3];
  unsigned short mass[3];
} Example;
typedef struct {
  int length;
  Example x[MaxMoves];
} Game;
static Game history[Keep * Games];
static Example *replay[Keep * Games * MaxMoves];
static void loadModel(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f || fread(&s, sizeof s, 1, f) != 1 || fread(&learn, sizeof learn, 1, f) != 1 || fgetc(f) != EOF ||
      ferror(f) || fclose(f) || s.magic != MAGIC)
    fail("invalid search checkpoint");
  policy = learn.p;
  build(&s.target, &slow);
}
static void saveModel(void) {
  FILE *f = fopen("pending/model.bin", "wb");
  if (!f || fwrite(&s, sizeof s, 1, f) != 1 || fwrite(&learn, sizeof learn, 1, f) != 1 || fclose(f))
    fail("cannot write model");
}
#include "update.h"

// Teacher uses only the candidates surviving to the deepest common horizon.
static int target(Example *x, Record *r, Board *cs, int k, Pieces *rng, int step) {
  int d = r->level[k], count = 0, rival = -1;
  float total = 0;
  for (int i = 0; i < x->n; i++)
    if (r->level[i] == d) {
      float q = d ? r->search[i] - r->search[k] : r->q[i] - r->q[k];
      if (q > .01f || count >= 3 || !isfinite(q))
        fail("invalid search scores");
      x->idx[count] = i;
      float mass = x->mass[count++] = lroundf(60000 * expf(q / 100));
      total += mass * mass;
      if (i != k && d && (rival < 0 || r->search[i] > r->search[rival]))
        rival = i;
    }
  x->best = k;
  x->rival = rival;
  if (rival >= 0)
    x->diff = r->search[k] - r->search[rival] - (cs[k].score - cs[rival].score);
  if (step < 16) {
    float y = uniform(rng) * total;
    for (int i = 0; i < count; i++)
      if ((y -= (float)x->mass[i] * x->mass[i]) < 0)
        return x->idx[i];
  }
  return k;
}
static int policyMove(Board *b, int p, int n) {
  Input f;
  Hidden h;
  features(b, &f);
  encode(&f, &h);
  Move m[MAXC];
  if (legal(b, p, m) != n)
    fail("invalid move count");
  int best = 0;
  float top = logit(&h, m[0]);
  for (int i = 1; i < n; i++) {
    float v = logit(&h, m[i]);
    if (v > top) {
      top = v;
      best = i;
    }
  }
  return best;
}
static void play(int seed, int depth, Game *game, FILE *out) {
  Pieces rng = {seed}, explore = {0x9e3779b9u * (seed + 12345u)};
  Board b = {.linesMax = 130};
  int steps = 0;
  while (!b.finished) {
    Board cs[MAXC];
    int p = nextPiece(&rng), n = choices(&b, p, cs);
    if (!n)
      break;
    Record r = {0};
    int k = depth < 0 ? policyMove(&b, p, n) : decide(cs, n, 175, depth, game ? &r : NULL);
    if (game) {
      if (steps >= MaxMoves)
        fail("too many moves");
      Example *x = &game->x[steps];
      *x = (Example){.b = b, .piece = p, .n = n};
      k = target(x, &r, cs, k, &explore, steps);
    }
    b = cs[k];
    steps++;
  }
  if (game) {
    game->length = steps;
    for (int i = 0; i < steps; i++)
      game->x[i].z = b.score - game->x[i].b.score;
  }
  if (fprintf(out, "%d %d %d %d %d\n", seed, b.score, steps, b.linesCleared, b.tetrises) < 0)
    fail("cannot log game");
}
static void roundTrain(int r, int depth, int games, int steps) {
  clock_t t = clock();
  FILE *out = fopen("pending/games", "w");
  if (!out)
    fail("cannot log games");
  deepMargin = 27;
  int first = r >= Keep ? r - Keep + 1 : 0;
  Game *batch = history + (r - first) * games;
#pragma omp parallel for schedule(dynamic)
  for (int j = 0; j < games; j++)
    play(FirstSeed + r * Games + j, depth, batch + j, out);
  if (fclose(out))
    fail("cannot close games");
  double gen = (clock() - t) / (double)CLOCKS_PER_SEC;
  int n = 0;
  for (int i = first; i <= r; i++) {
    char path[80];
    snprintf(path, sizeof path, "%d/replay", i + 1);
    FILE *f = i == r ? fopen("pending/replay", "wb") : fopen(path, "rb");
    if (!f)
      fail("missing replay");
    Game *g = history + (i - first) * games;
    if (i == r) {
      if (fwrite(g, sizeof(Game), games, f) != (size_t)games)
        fail("cannot write replay");
    } else if (fread(g, sizeof(Game), games, f) != (size_t)games || fgetc(f) != EOF || ferror(f))
      fail("invalid replay");
    if (fclose(f))
      fail("cannot close replay");
    for (int j = 0; j < games; j++) {
      if (g[j].length < 1 || g[j].length > MaxMoves)
        fail("invalid game length");
      for (int k = 0; k < g[j].length; k++)
        replay[n++] = &g[j].x[k];
    }
  }
  update(r, steps, n);
  struct rusage usage;
  getrusage(RUSAGE_SELF, &usage);
  fprintf(stderr, "generation_cpu=%.3f round_cpu=%.3f rss_kib=%ld\n", gen,
          (clock() - t) / (double)CLOCKS_PER_SEC, usage.ru_maxrss);
}
// Recreate identical reference boards from the frozen warm start at each evaluation.
static void probe(const char *model, int games) {
  Board b0[700];
  int count = 0;
  for (int i = 0; i < games; i++) {
    Pieces rng = {890001 + i};
    Board b = {.linesMax = 130};
    for (int j = 0; j <= 300 && !b.finished; j++) {
      if (j % 50 == 0)
        b0[count++] = b;
      Board cs[MAXC];
      int n = choices(&b, nextPiece(&rng), cs);
      if (!n)
        break;
      b = cs[decide(cs, n, 175, 1, NULL)];
    }
  }
  loadModel(model);
#pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < count; i++) {
    Board *b = b0 + i;
    printf("%d %d %.2f %.2f %.2f\n", i, linesRemaining(b), b->score + value(b), estimate(b, 1),
           estimate(b, 2));
  }
}
int main(int argc, char **argv) {
  if (argc != 6)
    return 2;
  setup();
  initBasis();
  emaPlayer = 1;
  width = 1;
  deepMargin = -1;
  int r = atoi(argv[3]), d = atoi(argv[4]), n = atoi(argv[5]);
  if (r < 0 || r > 500 || n < 1 || n > 1000)
    return 2;
  if (!strcmp(argv[1], "probe")) {
    if (n > 100)
      return 2;
    loadModel("0/model.bin");
    probe(argv[2], n);
  } else {
    loadModel(argv[2]);
    if (!strcmp(argv[1], "train")) {
      if ((d != 2 && d != 3) || (n != Games && n != 2))
        return 2;
      roundTrain(r, d, n, n == Games ? 512 : 4);
    } else if (!strcmp(argv[1], "eval")) {
      if (d < -1 || d > 3)
        return 2;
      if (d == 3) {
        width = 3;
        threshold = 175;
      }
#pragma omp parallel for schedule(dynamic)
      for (int i = 0; i < n; i++)
        play(50001 + i, d, NULL, stdout);
      Board b = {.linesMax = 130};
      fprintf(stderr, "prediction=%.2f cpu=%.3f\n", value(&b), (double)clock() / CLOCKS_PER_SEC);
    } else
      return 2;
  }
  if (fflush(stdout) || ferror(stdout) || fflush(stderr) || ferror(stderr))
    return 1;
  return 0;
}
