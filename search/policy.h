
typedef struct {
  int grid, row, col, x, o;
} Move;
static int orientation[28], offset[28];
static void setup(void) {
  initTables();
  int n = 0;
  for (int s = 0; s < 28; s++) {
    int first = s / 4 * 4 + FIRST[s];
    orientation[s] = s == first ? n++ : orientation[first];
    offset[s] = 4;
    for (int j = 0; j < 4; j++)
      if (CELLS[s * 8 + 2 * j + 1] < offset[s])
        offset[s] = CELLS[s * 8 + 2 * j + 1];
  }
  if (n != 19)
    abort();
}
static int legal(const Board *b, int piece, Move *out) {
  int pg[MAXC], pr[MAXC], pc[MAXC], h[10];
  int n = placements(b, piece, pg, pr, pc, h);
  for (int k = 0; k < n; k++) {
    int slot = piece * 4;
    while (GRIDS[slot] != pg[k])
      slot++;
    int x = pc[k] + offset[slot];
    int tuck = !clearAboveAt(slot, pr[k], pc[k], h);
    out[k] = (Move){pg[k], pr[k], pc[k], x, orientation[slot] + 19 * tuck};
  }
  return n;
}

enum { X = 64, K = 48, O = 38 };
typedef struct {
  float w[X + O][K];
} Policy;
static Policy policy;
typedef struct {
  float x[10][X];
} Input;
typedef struct {
  float h[10][K];
} Hidden;
static void features(const Board *b, Input *f) {
  int h[10], hi = 0, lo = 20, holes = 0;
  for (int j = 0; j < 10; j++) {
    int t = h[j] = bitLength(b->cols[j]);
    hi = t > hi ? t : hi;
    lo = t < lo ? t : lo;
    holes += t - __builtin_popcount(b->cols[j]);
  }
  memset(f, 0, sizeof *f);
  for (int j = 0; j < 10; j++) {
    float *x = f->x[j];
    for (int d = -1; d <= 4; d++) {
      if (!d)
        continue;
      int k = j + d, i = (d < 0 ? 0 : d) * 9;
      if (k < 0 || k >= 10) {
        x[i + 8] = 1;
        continue;
      }
      int v = h[k] - h[j];
      x[i + (v < -2 ? 0 : v > 2 ? 6 : v + 3)] = 1;
      x[i + 7] = v * .25f;
    }
    x[45] = 1;
    x[46] = hi * .1f;
    x[47] = holes * .5f;
    x[48] = h[j] * .1f;
    x[49] = (hi - h[j]) * .25f;
    x[50] = h[j] == lo;
    x[51] = j == 0;
    x[52] = j == 9;
    x[53] = linesRemaining(b) <= 4;
    for (int d = 0; d < 4 && j + d < 10; d++) {
      int k = j + d;
      x[54 + d] = h[k] - __builtin_popcount(b->cols[k]);
      x[58 + d] = h[j] + d < 20 ? __builtin_popcount(b->rows[19 - h[j] - d]) * .125f : 0;
    }
    x[62] = j > 1 ? (h[j - 2] - h[j]) * .25f : 1;
    x[63] = j * .1f;
  }
}
static inline void encode(const Input *f, Hidden *a) {
  memset(a, 0, sizeof *a);
  for (int c = 0; c < 10; c++) {
    float *h = a->h[c];
    for (int l = 0; l < X; l++)
      if (f->x[c][l]) {
#pragma omp simd
        for (int j = 0; j < K; j++)
          h[j] += f->x[c][l] * policy.w[l][j];
      }
    for (int j = 0; j < K; j++)
      h[j] = act(h[j]);
  }
}
static inline float logit(const Hidden *a, Move m) {
  float z = 0;
#pragma omp simd reduction(+ : z)
  for (int j = 0; j < K; j++)
    z += a->h[m.x][j] * policy.w[X + m.o][j];
  return z;
}
