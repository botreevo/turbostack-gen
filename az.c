// Expert iteration in the style of AlphaZero for turbostack's V10 network: self-play with the player's own search, train
// the network toward the search's choices between candidates (the policy target) and what the player went on to score
// (the value target), and repeat. See README.md ("AlphaZero-style self-play").
//
//   az new    <dir> <init.weights>      start a run from a V10 checkpoint (both heads are trained)
//   az run    <dir> <generations>       continue until that many generations are done
//   az check  <init.weights>            gradient and forward checks
//   az fit    <weights> <held-out samples> <steps> <every> <training samples...>
//                                         fit offline and print held-out errors; build with -DHID=128 (or 256 ...)
//                                         to widen V10's dense layers first, keeping its function
//
// Settings come from the environment (AZ_*, below) and are printed at the start of every run.
#ifndef HID
#define HID 64
#endif
#define TS_LIBRARY
#include "ts.c"
#include <errno.h>
#include <omp.h>
#include <sys/stat.h>
#include <time.h>

static int envInt(const char *k, int d) { const char *v = getenv(k); return v ? atoi(v) : d; }
static double envDouble(const char *k, double d) { const char *v = getenv(k); return v ? atof(v) : d; }

// ---------------- parameters ----------------
enum { NVAR = 12 };
static int varN[NVAR], varOff[NVAR], nParams;
static float *params;  // every V[k].data points into this
static void flattenParams(void) {
  nParams = 0;
  for (int k = 0; k < NVAR; k++) { varOff[k] = nParams; varN[k] = V[k].n; nParams += (V[k].n + 15) & ~15; }
  params = aligned_alloc(64, sizeof(float) * nParams);
  memset(params, 0, sizeof(float) * nParams);
  for (int k = 0; k < NVAR; k++) { memcpy(params + varOff[k], V[k].data, 4 * V[k].n); free(V[k].data); V[k].data = params + varOff[k]; }
}

// Write the current weights in the format of `tmpl` (same variables and shapes), atomically.
static void saveWeights(const char *tmpl, const char *path) {
  FILE *f = fopen(tmpl, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", tmpl); exit(1); }
  fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
  uint8_t *buf = malloc(len);
  if (fread(buf, 1, len, f) != (size_t)len) exit(1);
  fclose(f);
  long at = 12;
  for (int k = 0; k < NVAR; k++) {
    uint32_t nl; memcpy(&nl, buf + at, 4); at += 4 + nl;
    uint32_t rank; memcpy(&rank, buf + at, 4); at += 4 + 4 * rank;
    memcpy(buf + at, V[k].data, 4 * V[k].n); at += 4 * V[k].n;
  }
  char tmp[1024]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
  f = fopen(tmp, "wb");
  if (!f || fwrite(buf, 1, len, f) != (size_t)len || fclose(f) || rename(tmp, path)) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
  free(buf);
}

// ---------------- forward with cache, and backward ----------------
// The forward pass is valueNetFast's, keeping what the backward pass needs. Gradients are taken in the network's own
// units (thousands of points), for both heads.
typedef struct {
  int wr[21];
  float a[18 * 10 * CH];
  float joined[640];
  float h1[HID], g2[HID], h2[HID];
  float out[2];
} Cache;


#ifndef NFEAT
#define NFEAT 0
#endif
#define NIN (595 + NFEAT)
// Probe features (NFEAT 14): one-hot well column (lowest column, rightmost on ties), well depth, rows ready to clear
// (nine cells full, the tenth open from above), holes and max height, all scaled to about 0..1.
static void boardFeatures(const uint16_t *rows, float *f) {
  int h[10], holes = 0, maxh = 0;
  for (int x = 0; x < 10; x++) {
    int top = 20;
    for (int y = 0; y < 20; y++) if ((rows[y] >> (9 - x)) & 1) { top = y; break; }
    h[x] = 20 - top;
    for (int y = top; y < 20; y++) if (!((rows[y] >> (9 - x)) & 1)) holes++;
    if (h[x] > maxh) maxh = h[x];
  }
  int w = 0;
  for (int x = 1; x < 10; x++) if (h[x] <= h[w]) w = x;
  int l = w ? h[w - 1] : 20, r = w < 9 ? h[w + 1] : 20;
  int depth = (l < r ? l : r) - h[w];
  int ready = 0;
  for (int y = 0; y < 20; y++) {
    int filled = __builtin_popcount(rows[y]);
    if (filled != 9) continue;
    int gap = 9 - __builtin_ctz((~rows[y]) & 0x3FF);
    if (20 - y > h[gap]) ready++;
  }
  for (int x = 0; x < 10; x++) f[x] = x == w;
  f[10] = depth / 20.0f; f[11] = ready / 4.0f; f[12] = holes / 20.0f; f[13] = maxh / 20.0f;
}

// Transposed copies for the backward pass, rebuilt with the fast tables after every step.
static float K2T[10][32][CH];  // rows kernel: [x][o][c]
static float K4T[18][16][CH];  // cols kernel: [y][o][c]
static float K6T[HID][592];     // dense1, spatial inputs only: [o][i]
static float K8T[HID][HID];      // dense2: [o][i]
static void rebuild(void) {
  nets[0].V = V; initFast(&nets[0]);
  for (int x = 0; x < 10; x++) for (int o = 0; o < 32; o++) for (int c = 0; c < CH; c++) K2T[x][o][c] = o < 24 ? V[2].data[(x * CH + c) * 24 + o] : 0;
  for (int y = 0; y < 18; y++) for (int o = 0; o < 16; o++) for (int c = 0; c < CH; c++) K4T[y][o][c] = V[4].data[(y * CH + c) * 16 + o];
  for (int o = 0; o < HID; o++) for (int i = 0; i < 592; i++) K6T[o][i] = V[6].data[i * HID + o];
  for (int o = 0; o < HID; o++) for (int i = 0; i < HID; i++) K8T[o][i] = V[8].data[i * HID + o];
}

static inline vec dlrelu(vec post) { ivec m = post > (vec){0}; vec one = splat(1), small = splat(0.01f); return (vec)(((ivec)one & m) | ((ivec)small & ~m)); }

static void forwardCache(const uint16_t *rows, int left, Cache *c) {
  for (int i = 0; i < 20; i++) c->wr[i] = 0x801 | (rows[i] << 1);
  c->wr[20] = 0xFFF;
  float *a = c->a;
  for (int y = 0; y < 18; y++)
    for (int x = 0; x < 10; x++)
      for (int h = 0; h < NVC; h++) {
        vec acc = ld(V[1].data + h * VW);
        for (int dy = 0; dy < 4; dy++) acc += ld(nets[0].T1[dy][(c->wr[y + dy] >> (9 - x)) & 7] + h * VW);
        st(a + (y * 10 + x) * CH + h * VW, vlrelu(acc));
      }
  float *joined = c->joined;
  for (int y = 0; y < 18; y++) {
    vec acc[RP][32 / VW];
    for (int r = 0; r < RP; r++) for (int h = 0; h < 32 / VW; h++) acc[r][h] = (vec){0};
    const float *ay = a + y * 10 * CH;
    for (int i = 0; i < 10 * CH; i += RP)
      for (int r = 0; r < RP; r++) {
        vec v = splat(ay[i + r]);
        for (int h = 0; h < 32 / VW; h++) acc[r][h] += v * ld(nets[0].W2p + (i + r) * 32 + h * VW);
      }
    float tmp[32];
    for (int h = 0; h < 32 / VW; h++) {
      vec t = ld(nets[0].B3p + h * VW);
      for (int r = 0; r < RP; r++) t += acc[r][h];
      st(tmp + h * VW, vlrelu(t));
    }
    memcpy(joined + y * 24, tmp, 24 * 4);
  }
  for (int x0 = 0; x0 < 10; x0 += XB)
    for (int h = 0; h < NV16; h++) {
      vec acc[XB];
      for (int x = 0; x < XB; x++) acc[x] = (vec){0};
      for (int y = 0; y < 18; y++)
        for (int ch = 0; ch < CH; ch++) {
          vec w = ld(V[4].data + (y * CH + ch) * 16 + h * VW);
          for (int x = 0; x < XB; x++) acc[x] += splat(a[(y * 10 + x0 + x) * CH + ch]) * w;
        }
      for (int x = 0; x < XB; x++) st(joined + 432 + (x0 + x) * 16 + h * VW, vlrelu(acc[x] + ld(V[5].data + h * VW)));
    }
  joined[592] = (float)left / 130.0f;
  joined[593] = (float)(left < 10 ? left : 10) / 10.0f;
  joined[594] = left <= 4 ? 1.0f : 0.0f;
  if (NFEAT) boardFeatures(rows, joined + 595);
  vec hh[2][HID / VW];
  for (int q = 0; q < HID / VW; q++) { hh[0][q] = (vec){0}; hh[1][q] = (vec){0}; }
  for (int i = 0; i < NIN; i++) {
    vec v = splat(joined[i]);
    const float *w = V[6].data + i * HID;
    for (int q = 0; q < HID / VW; q++) hh[i & 1][q] += v * ld(w + q * VW);
  }
  for (int q = 0; q < HID / VW; q++) st(c->h1 + q * VW, vlrelu(hh[0][q] + hh[1][q] + ld(V[7].data + q * VW)));
  vec g[HID / VW];
  for (int q = 0; q < HID / VW; q++) g[q] = (vec){0};
  for (int i = 0; i < HID; i++) {
    vec v = splat(c->h1[i]);
    const float *w = V[8].data + i * HID;
    for (int q = 0; q < HID / VW; q++) g[q] += v * ld(w + q * VW);
  }
  for (int q = 0; q < HID / VW; q++) {
    vec g2 = vlrelu(g[q] + ld(V[9].data + q * VW));
    st(c->g2 + q * VW, g2);
    st(c->h2 + q * VW, g2 + ld(c->h1 + q * VW));
  }
  for (int hd = 0; hd < 2; hd++) {
    float s = 0;
    for (int i = 0; i < HID; i++) s += c->h2[i] * V[10].data[i * 2 + hd];
    c->out[hd] = s + V[11].data[hd];
  }
}

// Gradient buffer: the parameters' layout, except the rows kernel padded to 32 outputs (G2P) and the first convolution
// accumulated by 3-cell pattern (GT1) and folded into the kernel at the end of a batch.
typedef struct {
  float *g;              // nParams
  float G2P[10 * CH * 32];
  float GT1[4][8][CH];
} Grad;

// Add the gradient of 0.5 (e0^2 + e1^2), e = output - target, for one cached sample.
static void backward(const Cache *c, float e0, float e1, Grad *G) {
  float *g = G->g;
  float *G0 = g + varOff[0], *G1 = g + varOff[1], *G3 = g + varOff[3], *G4 = g + varOff[4], *G5 = g + varOff[5];
  float *G6 = g + varOff[6], *G7 = g + varOff[7], *G8 = g + varOff[8], *G9 = g + varOff[9], *G10 = g + varOff[10], *G11 = g + varOff[11];
  (void)G0;
  float dh2[HID];
  for (int i = 0; i < HID; i++) {
    dh2[i] = V[10].data[i * 2] * e0 + V[10].data[i * 2 + 1] * e1;
    G10[i * 2] += c->h2[i] * e0;
    G10[i * 2 + 1] += c->h2[i] * e1;
  }
  G11[0] += e0; G11[1] += e1;
  // dense2 (residual): h2 = lrelu(h1 K8 + b9) + h1
  float dp2[HID], dh1[HID], dp1[HID];
  for (int q = 0; q < HID / VW; q++) {
    vec d = ld(dh2 + q * VW) * dlrelu(ld(c->g2 + q * VW));
    st(dp2 + q * VW, d);
    st(G9 + q * VW, ld(G9 + q * VW) + d);
    st(dh1 + q * VW, ld(dh2 + q * VW));
  }
  for (int i = 0; i < HID; i++) {
    vec v = splat(c->h1[i]);
    for (int q = 0; q < HID / VW; q++) st(G8 + i * HID + q * VW, ld(G8 + i * HID + q * VW) + v * ld(dp2 + q * VW));
  }
  for (int o = 0; o < HID; o++) {
    vec d = splat(dp2[o]);
    for (int q = 0; q < HID / VW; q++) st(dh1 + q * VW, ld(dh1 + q * VW) + d * ld(K8T[o] + q * VW));
  }
  // dense1
  for (int q = 0; q < HID / VW; q++) {
    vec d = ld(dh1 + q * VW) * dlrelu(ld(c->h1 + q * VW));
    st(dp1 + q * VW, d);
    st(G7 + q * VW, ld(G7 + q * VW) + d);
  }
  vec d1[HID / VW];
  for (int q = 0; q < HID / VW; q++) d1[q] = ld(dp1 + q * VW);
  for (int i = 0; i < NIN; i++) {
    vec v = splat(c->joined[i]);
    float *w = G6 + i * HID;
    for (int q = 0; q < HID / VW; q++) st(w + q * VW, ld(w + q * VW) + v * d1[q]);
  }
  float dj[592];
  for (int i = 0; i < 592; i += VW) st(dj + i, (vec){0});
  for (int o = 0; o < HID; o++) {
    vec d = splat(dp1[o]);
    for (int i = 0; i < 592; i += VW) st(dj + i, ld(dj + i) + d * ld(K6T[o] + i));
  }
  for (int i = 0; i < 592; i += VW) st(dj + i, ld(dj + i) * dlrelu(ld(c->joined + i)));  // now pre-activation grads
  float da[18 * 10 * CH];
  memset(da, 0, sizeof da);
  // rows: per y, 160 -> 24
  for (int y = 0; y < 18; y++) {
    float dr[32];
    for (int o = 0; o < 32; o++) dr[o] = o < 24 ? dj[y * 24 + o] : 0;
    for (int o = 0; o < 24; o++) G3[o] += dr[o];
    vec drv[32 / VW];
    for (int h = 0; h < 32 / VW; h++) drv[h] = ld(dr + h * VW);
    const float *ay = c->a + y * 10 * CH;
    for (int i = 0; i < 10 * CH; i++) {
      vec v = splat(ay[i]);
      float *w = G->G2P + i * 32;
      for (int h = 0; h < 32 / VW; h++) st(w + h * VW, ld(w + h * VW) + v * drv[h]);
    }
    for (int x = 0; x < 10; x++) {
      float *dax = da + (y * 10 + x) * CH;
      vec acc[NVC];
      for (int h = 0; h < NVC; h++) acc[h] = ld(dax + h * VW);
      for (int o = 0; o < 24; o++) {
        vec d = splat(dr[o]);
        for (int h = 0; h < NVC; h++) acc[h] += d * ld(K2T[x][o] + h * VW);
      }
      for (int h = 0; h < NVC; h++) st(dax + h * VW, acc[h]);
    }
  }
  // cols: per x, 288 -> 16
  for (int x = 0; x < 10; x++) {
    const float *dc = dj + 432 + x * 16;
    for (int h = 0; h < NV16; h++) st(G5 + h * VW, ld(G5 + h * VW) + ld(dc + h * VW));
    for (int y = 0; y < 18; y++) {
      const float *ayx = c->a + (y * 10 + x) * CH;
      float *dax = da + (y * 10 + x) * CH;
      for (int ch = 0; ch < CH; ch++) {
        vec v = splat(ayx[ch]);
        float *w = G4 + (y * CH + ch) * 16;
        for (int h = 0; h < NV16; h++) st(w + h * VW, ld(w + h * VW) + v * ld(dc + h * VW));
      }
      vec acc[NVC];
      for (int h = 0; h < NVC; h++) acc[h] = ld(dax + h * VW);
      for (int o = 0; o < 16; o++) {
        vec d = splat(dc[o]);
        for (int h = 0; h < NVC; h++) acc[h] += d * ld(K4T[y][o] + h * VW);
      }
      for (int h = 0; h < NVC; h++) st(dax + h * VW, acc[h]);
    }
  }
  // first convolution, by pattern
  for (int y = 0; y < 18; y++)
    for (int x = 0; x < 10; x++)
      for (int h = 0; h < NVC; h++) {
        vec d = ld(da + (y * 10 + x) * CH + h * VW) * dlrelu(ld(c->a + (y * 10 + x) * CH + h * VW));
        st(G1 + h * VW, ld(G1 + h * VW) + d);
        for (int dy = 0; dy < 4; dy++) {
          float *t = G->GT1[dy][(c->wr[y + dy] >> (9 - x)) & 7] + h * VW;
          st(t, ld(t) + d);
        }
      }
}

static void gradZero(Grad *G) { memset(G->g, 0, sizeof(float) * nParams); memset(G->G2P, 0, sizeof G->G2P); memset(G->GT1, 0, sizeof G->GT1); }
// Fold the padded and per-pattern parts into G->g.
static void gradFold(Grad *G) {
  float *G0 = G->g + varOff[0], *G2 = G->g + varOff[2];
  for (int i = 0; i < 10 * CH; i++) for (int o = 0; o < 24; o++) G2[i * 24 + o] += G->G2P[i * 32 + o];
  for (int dy = 0; dy < 4; dy++)
    for (int pat = 0; pat < 8; pat++)
      for (int dx = 0; dx < 3; dx++)
        if (pat & (4 >> dx))
          for (int ch = 0; ch < CH; ch++) G0[(dy * 3 + dx) * CH + ch] += G->GT1[dy][pat][ch];
  memset(G->G2P, 0, sizeof G->G2P); memset(G->GT1, 0, sizeof G->GT1);
}

// ---------------- samples and self-play ----------------
#pragma pack(push, 1)
typedef struct {
  uint16_t rows[20];
  uint8_t left;     // lines remaining
  uint8_t flags;    // low bits 0: the board played, otherwise a candidate valued by the search; 0x80: two-piece search
  float target;     // points still to come (thousands)
} Sample;
#pragma pack(pop)

// AZ_LEAF=F: per decision, F boards (on average) from inside a look=3 search of it get a one-piece expected-backup
// target and are trained on too: a shortlist root (top 3 by head 0), a random next piece, and (AZ_LEAFMODE) 0 a
// uniformly random placement of it, 1 its best placement by head 1, 2 the shortlist root itself.
static double leafF = 0; static int leafMode = 0;
enum { MAXL = 4 };
static int searchK = 3, randomExtra = 1, onlyPlayed = 0, expectB = 0;  // AZ_EXPECT=1: bootstrap from the expectation over the next piece  // AZ_ONLYPLAYED=1: train on the played afterstate alone (all candidates of an AZ_DEEP decision)
static double lambda = 1.0, explore = 0.03, deepP = 0, shallowRank = 1;
static inline uint64_t xs64(uint64_t *r) { *r ^= *r << 13; *r ^= *r >> 7; *r ^= *r << 17; return *r; }

// The teacher for the decisions picked by AZ_DEEP: two-piece search (teachN 0) or paired rollouts, teachN sequences of
// teachD pieces shared by every candidate, the first two pieces enumerated and every later depth holding each piece
// teachN/7 times in a random order (ts's roll=N,D,2b), placed greedily by head 1 and ended with head 1's value.
static int teachN = 0, teachD = 0, teachK2 = 2;  // AZ_K2: replies a piece for the two-piece teacher
// AZ_DANGER=H,P,K: when the stack is H or higher before the move, the teacher searches P pieces ahead with K replies a
// piece instead (ts's danger=H,P,K).
static int teachDangerH = -1, teachDangerP = 0;
static __thread int dangerNow;
static float rolloutOne(const Board *c, const unsigned char *seq) {
  Board b = *c, cs[MAXC];
  float last = 0;
  int moved = 0;
  for (int step = 0; step < teachD; step++) {
    if (b.finished) return (float)b.score;
    int n = choices(&b, seq[step], cs);
    if (n == 0) return (float)b.score;
    int best = 0; float bv = -1.0e30f;
    for (int j = 0; j < n; j++) {
      float q = cs[j].finished ? (float)cs[j].score : finalScore(&cs[j], 1);
      if (q > bv) { bv = q; best = j; }
    }
    b = cs[best]; last = bv; moved = 1;
  }
  return moved ? last : (b.finished ? (float)b.score : finalScore(&b, 1));
}
static void makeSequences(unsigned char *seqs, uint64_t *rng) {
  for (int i = 0; i < teachN; i++) { seqs[i * 64] = i % 7; seqs[i * 64 + 1] = (i / 7) % 7; }
  for (int d = 2; d < teachD; d++) {
    for (int i = 0; i < teachN; i++) seqs[i * 64 + d] = i % 7;
    for (int i = teachN - 1; i > 0; i--) {
      int j = (int)(xs64(rng) % (uint64_t)(i + 1));
      unsigned char t = seqs[i * 64 + d]; seqs[i * 64 + d] = seqs[j * 64 + d]; seqs[j * 64 + d] = t;
    }
  }
}
static float teacherValue(const Board *c, const unsigned char *seqs) {
  if (c->finished) return (float)c->score;
  if (dangerNow) return expectAhead(c, teachDangerP);
  if (!teachN) return (float)((double)c->score + (double)lookTarget(c, teachK2));
  double sum = 0;
  for (int i = 0; i < teachN; i++) sum += rolloutOne(c, seqs + i * 64);
  return (float)(sum / teachN);
}

// Per decision: the candidates whose values the search knows. [0] is the one played.
enum { MAXK = 8 };
typedef struct {
  Board b[MAXK];
  float q[MAXK];  // the search's estimate of the final score
  int n, explored, deep;
  float best;     // the best candidate's q
  float expect;   // AZ_EXPECT: the played afterstate's value averaged over the next piece (onePiece)
  Board lb[MAXL]; float lq[MAXL]; int nl;  // AZ_LEAF: searched boards and their targets
} Decision;

// One search decision, as ts's `choose` with look=searchK. With probability `explore` the runner-up is played instead.
// Also values `randomExtra` placements outside the shortlist the same way, for training only.
static void decide(Board *cs, int n, Decision *d, uint64_t *rng) {
  float v[MAXC], out[MAXC] = {0};
  int top[MAXC];
  for (int i = 0; i < n; i++) v[i] = finalScore(&cs[i], 0);
  // look 0 is greedy: candidates are valued by the network alone, with no lookahead (two kept, for exploration)
  int k = topk(v, n, searchK ? searchK : 2, top);
  for (int i = 0; i < n; i++) out[i] = -1.0e30f;
  for (int t = 0; t < k; t++) {
    Board *c = &cs[top[t]];
    out[top[t]] = c->finished ? (float)c->score : searchK ? onePiece(c, NULL, NULL, NULL) : v[top[t]];
  }
  // On a fraction of decisions, value the same candidates two pieces deep (ts's deep=2), and play by that.
  d->deep = deepP > 0 && (double)(xs64(rng) >> 11) / 9007199254740992.0 < deepP;
  static __thread unsigned char seqs[4096 * 64];
  if (d->deep) {
    if (teachN) makeSequences(seqs, rng);
    for (int t = 0; t < k; t++) out[top[t]] = teacherValue(&cs[top[t]], seqs);
  }
  int b = argmaxf(out, n), played = b;
  d->best = out[b];
  d->explored = 0;
  if (k >= 2 && (double)(xs64(rng) >> 11) / 9007199254740992.0 < explore) {
    int second = -1;
    for (int t = 0; t < k; t++) if (top[t] != b && (second < 0 || out[top[t]] > out[second])) second = top[t];
    d->explored = 1;
    played = second;
  }
  d->n = 0;
  d->expect = !expectB ? 0 : cs[played].finished ? (float)cs[played].score : onePiece(&cs[played], NULL, NULL, NULL);
  d->b[d->n] = cs[played]; d->q[d->n++] = out[played];
  for (int t = 0; t < k; t++) if (top[t] != played) { d->b[d->n] = cs[top[t]]; d->q[d->n++] = out[top[t]]; }
  d->nl = 0;
  if (leafF > 0) {
    int top3[MAXC], k3 = topk(v, n, 3, top3);
    int want = (int)leafF;
    if ((double)(xs64(rng) >> 11) / 9007199254740992.0 < leafF - want) want++;
    Board ls[MAXC];
    for (int i = 0; i < want && d->nl < MAXL; i++) {
      Board *root = &cs[top3[xs64(rng) % (uint64_t)k3]];
      Board L;
      if (leafMode == 2 || root->finished) L = *root;
      else {
        int m = choices(root, (int)(xs64(rng) % 7), ls);
        if (m == 0) continue;
        int j = 0;
        if (leafMode == 0) j = (int)(xs64(rng) % (uint64_t)m);
        else { float bv = -1.0e30f; for (int q = 0; q < m; q++) { float x = ls[q].finished ? (float)ls[q].score : finalScore(&ls[q], 1); if (x > bv) { bv = x; j = q; } } }
        L = ls[j];
      }
      if (L.finished) continue;
      d->lb[d->nl] = L; d->lq[d->nl++] = onePiece(&L, NULL, NULL, NULL);
    }
  }
  for (int r = 0; r < randomExtra && n > k; r++) {
    int i = (int)(xs64(rng) % (uint64_t)n);
    if (out[i] > -1.0e29f || d->n >= MAXK) continue;  // in the shortlist already
    Board *c = &cs[i];
    out[i] = c->finished ? (float)c->score : d->deep ? teacherValue(c, seqs) : searchK ? onePiece(c, NULL, NULL, NULL) : v[i];
    d->b[d->n] = *c; d->q[d->n++] = out[i];
  }
}

// One self-play game; appends its samples to out (room for MAXK * 2500) and returns their count. *score gets the final
// score. The played afterstate's target is the lambda-return of the game (lambda 1: what the player went on to score),
// cut at an exploratory move; every other candidate valued at that decision gets the same, shifted by the search's
// difference between it and the one played.
static int selfPlay(uint32_t seed, Sample *out, int *score) {
  Board b; memset(&b, 0, sizeof b); b.linesMax = 130;
  Pieces pc = {seed};
  uint64_t rng = 0x9E3779B97F4A7C15ull * (seed + 1);
  static __thread Decision path[2500];
  int T = 0;
  Board cs[MAXC];
  while (T < 2500) {
    if (b.finished || maxHeight(&b) > 15) break;
    int n = choices(&b, nextPiece(&pc), cs);
    if (n == 0) break;
    dangerNow = teachDangerH >= 0 && maxHeight(&b) >= teachDangerH;
    decide(cs, n, &path[T], &rng);
    b = path[T++].b[0];
  }
  double F = b.score;
  int m = 0;
  for (int t = T - 1; t >= 0; t--) {
    if (t < T - 1) {
      double B = expectB ? path[t].expect : path[t + 1].best;  // what afterstate t is worth a piece on
      F = path[t + 1].explored ? B : lambda * F + (1 - lambda) * B;
    }
    const Decision *d = &path[t];
    for (int i = 0; i < d->nl && i < MAXK - d->n; i++) {  // each its own group
      Sample *s = &out[m++];
      memcpy(s->rows, d->lb[i].rows, 40);
      s->left = (uint8_t)linesRemaining(&d->lb[i]);
      s->flags = 0;
      s->target = (float)((d->lq[i] - d->lb[i].score) / 1000.0);
    }
    if (d->b[0].finished) continue;  // no value to learn, and the group needs its anchor
    for (int j = 0; j < (onlyPlayed && !d->deep ? 1 : d->n); j++) {  // the search's candidates are kept
      const Board *x = &d->b[j];
      if (x->finished) continue;
      double final = j == 0 ? F : F + (d->q[j] - d->q[0]);
      Sample *s = &out[m++];
      memcpy(s->rows, x->rows, 40);
      s->left = (uint8_t)linesRemaining(x);
      s->flags = (uint8_t)(j | (d->deep ? 0x80 : 0));
      s->target = (float)((final - x->score) / 1000.0);
    }
  }
  *score = b.score;
  return m;
}

// The evaluation player: exactly `ts play` with look=searchK (look 0: greedy on the network's value).
static int evalGame(uint32_t seed) {
  Board b; memset(&b, 0, sizeof b); b.linesMax = 130;
  Pieces pc = {seed};
  Board cs[MAXC];
  while (1) {
    if (b.finished || maxHeight(&b) > 15) break;
    int n = choices(&b, nextPiece(&pc), cs);
    if (n == 0) break;
    float v[MAXC], out[MAXC]; int top[MAXC];
    for (int i = 0; i < n; i++) v[i] = finalScore(&cs[i], 0);
    int k = topk(v, n, searchK ? searchK : 1, top);
    for (int i = 0; i < n; i++) out[i] = -1.0e30f;
    for (int t = 0; t < k; t++)
      out[top[t]] = cs[top[t]].finished ? (float)cs[top[t]].score : searchK ? onePiece(&cs[top[t]], NULL, NULL, NULL) : v[top[t]];
    b = cs[argmaxf(out, n)];
  }
  return b.score;
}

// ---------------- training ----------------
typedef struct { float *m, *v; long step; } Adam;
static Adam adam;
static double lr = 1e-4, headW0 = 1, headW1 = 1;
static int batchSize = 512;

static Grad *grads;  // one per thread
static int nThreads;

static void adamStep(const float *g, double scale) {
  adam.step++;
  const double b1 = .9, b2 = .999, eps = 1e-8;
  double c1 = 1 - pow(b1, adam.step), c2 = 1 - pow(b2, adam.step);
  for (int k = 0; k < NVAR; k++)
    for (int i = varOff[k]; i < varOff[k] + varN[k]; i++) {
      double gi = g[i] * scale;
      adam.m[i] = b1 * adam.m[i] + (1 - b1) * gi;
      adam.v[i] = b2 * adam.v[i] + (1 - b2) * gi * gi;
      params[i] -= lr * (adam.m[i] / c1) / (sqrt(adam.v[i] / c2) + eps);
    }
}

// The loss for one decision's group (the board played first, then the other candidates the search valued), per head:
//   rank * sum_j ((y_j - y_0) - (t_j - t_0))^2  +  level * sum_j (y_j - t_j)^2
// The differences t_j - t_0 come from the search alone, so the first term carries the move choice without the game's
// luck in it (the analogue of AlphaZero's policy target); the second fits the level to what was actually scored (its
// value target), and is noisy. Errors go to e[j][head]. Returns the two sums of squares (head 1) in *r and *l.
static double wRank = 1, wLevel = .05;
static void groupLoss(const Sample *g, int n, const float (*y)[2], float (*e)[2], double *r, double *l) {
  for (int j = 0; j < n; j++) e[j][0] = e[j][1] = 0;
  for (int h = 0; h < 2; h++) {
    for (int j = 0; j < n; j++) {
      float lv = y[j][h] - g[j].target;
      e[j][h] += (float)wLevel * lv;
      if (h) *l += lv * lv;
      if (j == 0) continue;
      float d = (y[j][h] - y[0][h]) - (g[j].target - g[0].target);
      float w = (float)(g[0].flags & 0x80 ? wRank : wRank * shallowRank);
      e[j][h] += w * d;
      e[0][h] -= w * d;
      if (h) *r += d * d;
    }
  }
}

// Group starts in a buffer: a group is a sample with flags 0 and the samples after it with flags > 0.
static long groupsOf(const Sample *buf, long n, long **starts) {
  long m = 0;
  for (long i = 0; i < n; i++) if ((buf[i].flags & 0x7f) == 0) m++;
  *starts = malloc(sizeof(long) * (m + 1));
  m = 0;
  for (long i = 0; i < n; i++) if ((buf[i].flags & 0x7f) == 0) (*starts)[m++] = i;
  (*starts)[m] = n;
  return m;
}

// Train on `steps` minibatches of groups drawn uniformly from the buffer. *rank and *level get the mean squared
// errors seen (thousands^2, head 1): per pair, and per board.
static void train(const Sample *buf, long n, long steps, uint64_t seed, double *rank, double *level) {
  long *starts, ng = groupsOf(buf, n, &starts);
  double rs = 0, ls = 0; long pairs = 0, boards = 0;
  uint32_t *idx = malloc(sizeof(uint32_t) * batchSize);
  for (long s = 0; s < steps; s++) {
    for (int i = 0; i < batchSize; i++) idx[i] = (uint32_t)(xs64(&seed) % (uint64_t)ng);
    double r = 0, l = 0; long np = 0, nb = 0;
#pragma omp parallel reduction(+ : r, l, np, nb)
    {
      Grad *G = &grads[omp_get_thread_num()];
      gradZero(G);
      static __thread Cache c[MAXK];
      float y[MAXK][2], e[MAXK][2];
#pragma omp for schedule(static)
      for (int i = 0; i < batchSize; i++) {
        const Sample *g = &buf[starts[idx[i]]];
        int m = (int)(starts[idx[i] + 1] - starts[idx[i]]);
        for (int j = 0; j < m; j++) { forwardCache(g[j].rows, g[j].left, &c[j]); y[j][0] = c[j].out[0]; y[j][1] = c[j].out[1]; }
        groupLoss(g, m, (const float (*)[2])y, e, &r, &l);
        for (int j = 0; j < m; j++) backward(&c[j], (float)headW0 * e[j][0], (float)headW1 * e[j][1], G);
        np += m - 1; nb += m;
      }
      gradFold(G);
    }
    for (int t = 1; t < nThreads; t++) {
      float *a = grads[0].g, *b = grads[t].g;
      for (int i = 0; i < nParams; i++) a[i] += b[i];
    }
    adamStep(grads[0].g, 1.0 / batchSize);
    rebuild();
    rs += r; ls += l; pairs += np; boards += nb;
  }
  free(idx); free(starts);
  *rank = rs / (pairs ? pairs : 1); *level = ls / (boards ? boards : 1);
}

// The same errors for the current network on a set of samples, without training.
static void measure(const Sample *buf, long n, double *rank, double *level) {
  long *starts, ng = groupsOf(buf, n, &starts);
  double r = 0, l = 0; long np = 0, nb = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : r, l, np, nb)
  for (long q = 0; q < ng; q++) {
    static __thread Cache c[MAXK];
    float y[MAXK][2], e[MAXK][2];
    const Sample *g = &buf[starts[q]];
    int m = (int)(starts[q + 1] - starts[q]);
    for (int j = 0; j < m; j++) { forwardCache(g[j].rows, g[j].left, &c[j]); y[j][0] = c[j].out[0]; y[j][1] = c[j].out[1]; }
    groupLoss(g, m, (const float (*)[2])y, e, &r, &l);
    np += m - 1; nb += m;
  }
  free(starts);
  *rank = r / (np ? np : 1); *level = l / (nb ? nb : 1);
}

// ---------------- checks ----------------
static void widen(void);
static int check(const char *weights) {
  if (!loadWeights(weights, V, 12)) return 1;
  nets[0].V = V; initFast(&nets[0]);
  // a few boards from a real game, valued by ts's own code with the unwidened weights
  static Sample xs[MAXK * 2500]; int score;
  int m = selfPlay(7, xs, &score);
  static float ref[MAXK * 2500][2];
  for (int i = 0; i < m; i += 37) {
    Board b; memset(&b, 0, sizeof b); b.linesMax = 130; b.linesCleared = 130 - xs[i].left;
    for (int r = 0; r < 20; r++) for (int j = 0; j < 10; j++) if ((xs[i].rows[r] >> (9 - j)) & 1) flip(&b, r, j);
    valueNetFast(&b, ref[i]);
  }
  widen();
  flattenParams(); rebuild();
  Grad G; G.g = calloc(nParams, sizeof(float)); gradZero(&G);
  double maxDiff = 0;
  for (int i = 0; i < m; i += 37) {
    Cache c; forwardCache(xs[i].rows, xs[i].left, &c);
    for (int h = 0; h < 2; h++) { double d = fabs(ref[i][h] - 1000.0 * c.out[h]); if (d > maxDiff) maxDiff = d; }
  }
  printf("forward vs valueNetFast: max difference %.6f points over %d boards (game of %d samples, score %d)\n", maxDiff, (m + 36) / 37, m, score);
  // Gradient of head 0's output, against central differences: per parameter where the gradient is large enough for a
  // float forward pass to resolve, and along the whole gradient direction.
  const Sample *x = &xs[m / 2];
  Cache c; forwardCache(x->rows, x->left, &c);
  backward(&c, 1, 0, &G);
  gradFold(&G);
  double worst = 0; int checked = 0;
  for (int k = 0; k < NVAR; k++) {
    for (int s = 0, tries = 0; s < 6 && tries < 2000; tries++) {
      int i = varOff[k] + (int)((uint64_t)(tries * 2654435761u + k * 40503u) % (uint64_t)varN[k]);
      if (fabs(G.g[i]) < 0.02) continue;
      s++;
      float keep = params[i];
      double h = envDouble("AZ_H", 1e-3);
      params[i] = keep + h; rebuild(); forwardCache(x->rows, x->left, &c); double lp = c.out[0];
      params[i] = keep - h; rebuild(); forwardCache(x->rows, x->left, &c); double lm = c.out[0];
      params[i] = keep; rebuild();
      double num = (lp - lm) / (2 * h), an = G.g[i];
      double rel = fabs(num - an) / (fabs(num) + fabs(an));
      if (rel > worst) worst = rel;
      if (rel > 0.02) printf("  var %d param %d: numeric %.6g analytic %.6g\n", k, i - varOff[k], num, an);
      checked++;
    }
  }
  printf("gradient: %d parameters, worst relative difference %.4f (informational: a parameter feeding many units\n"
         "  crosses activation kinks within the step; the directional checks below decide)\n", checked, worst);
  worst = 0;
  double norm2 = 0;
  for (int i = 0; i < nParams; i++) norm2 += (double)G.g[i] * G.g[i];
  float *keep = malloc(sizeof(float) * nParams); memcpy(keep, params, sizeof(float) * nParams);
  double eps = 1e-3 / sqrt(norm2), outs[2];
  for (int sgn = 0; sgn < 2; sgn++) {
    for (int i = 0; i < nParams; i++) params[i] = keep[i] + (sgn ? -eps : eps) * G.g[i];
    rebuild(); forwardCache(x->rows, x->left, &c); outs[sgn] = c.out[0];
  }
  memcpy(params, keep, sizeof(float) * nParams); rebuild();
  double dir = (outs[0] - outs[1]) / (2 * eps * norm2);
  printf("directional derivative / |g|^2: %.5f (1 if right)\n", dir);
  if (fabs(dir - 1) > 0.01) worst = 1;
  // the same, one variable at a time
  for (int k = 0; k < NVAR; k++) {
    double n2 = 0;
    for (int i = varOff[k]; i < varOff[k] + varN[k]; i++) n2 += (double)G.g[i] * G.g[i];
    double e = 1e-3 / sqrt(n2);
    for (int sgn = 0; sgn < 2; sgn++) {
      for (int i = varOff[k]; i < varOff[k] + varN[k]; i++) params[i] = keep[i] + (sgn ? -e : e) * G.g[i];
      rebuild(); forwardCache(x->rows, x->left, &c); outs[sgn] = c.out[0];
    }
    memcpy(params, keep, sizeof(float) * nParams); rebuild();
    double d = (outs[0] - outs[1]) / (2 * e * n2);
    printf("  var %2d: %.4f\n", k, d);
    if (fabs(d - 1) > 0.05) worst = 1;
  }
  return worst < 0.05 && maxDiff < 0.05 ? 0 : 1;
}

// ---------------- the loop ----------------
static char dir[512];
static void pathIn(char *out, size_t n, const char *name) { snprintf(out, n, "%s/%s", dir, name); }
static int readInt(const char *name) {
  char p[1024]; pathIn(p, sizeof p, name);
  FILE *f = fopen(p, "r"); int v = -1;
  if (!f || fscanf(f, "%d", &v) != 1) { fprintf(stderr, "cannot read %s\n", p); exit(1); }
  fclose(f); return v;
}
static void writeInt(const char *name, int v) {
  char p[1024], t[1100]; pathIn(p, sizeof p, name); snprintf(t, sizeof t, "%s.tmp", p);
  FILE *f = fopen(t, "w"); if (!f || fprintf(f, "%d\n", v) < 0 || fclose(f) || rename(t, p)) { fprintf(stderr, "cannot write %s\n", p); exit(1); }
}
static void saveAdam(void) {
  char p[1024], t[1100]; pathIn(p, sizeof p, "adam.bin"); snprintf(t, sizeof t, "%s.tmp", p);
  FILE *f = fopen(t, "wb");
  if (!f || fwrite(&adam.step, sizeof adam.step, 1, f) != 1 || fwrite(adam.m, 4, nParams, f) != (size_t)nParams ||
      fwrite(adam.v, 4, nParams, f) != (size_t)nParams || fclose(f) || rename(t, p)) { fprintf(stderr, "cannot write %s\n", p); exit(1); }
}
static void loadAdam(void) {
  char p[1024]; pathIn(p, sizeof p, "adam.bin");
  FILE *f = fopen(p, "rb");
  if (!f) return;  // a new run
  if (fread(&adam.step, sizeof adam.step, 1, f) != 1 || fread(adam.m, 4, nParams, f) != (size_t)nParams ||
      fread(adam.v, 4, nParams, f) != (size_t)nParams) { fprintf(stderr, "bad %s\n", p); exit(1); }
  fclose(f);
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static int run(int generations) {
  int gen = readInt("gen");
  char p[1024], tmpl[1024];
  pathIn(tmpl, sizeof tmpl, "init.weights");
  pathIn(p, sizeof p, "latest.weights");
  if (!loadWeights(p, V, 12)) return 1;
  flattenParams(); rebuild();
  adam.m = calloc(nParams, 4); adam.v = calloc(nParams, 4);
  loadAdam();
  nThreads = omp_get_max_threads();
  grads = calloc(nThreads, sizeof(Grad));
  for (int t = 0; t < nThreads; t++) grads[t].g = aligned_alloc(64, sizeof(float) * nParams);

  int games = envInt("AZ_GAMES", 400), keep = envInt("AZ_KEEP", 4), evalN = envInt("AZ_EVAL", 200), evalEvery = envInt("AZ_EVALEVERY", 1);
  double epochs = envDouble("AZ_EPOCHS", 2);
  uint32_t seedBase = (uint32_t)envInt("AZ_SEED", 10000000);  // self-play game g of generation gen: seedBase + gen*100000 + g
  searchK = envInt("AZ_LOOK", 3); lambda = envDouble("AZ_LAMBDA", .95); explore = envDouble("AZ_EXPLORE", .03);
  randomExtra = envInt("AZ_RANDOM", 1); onlyPlayed = envInt("AZ_ONLYPLAYED", 0); expectB = envInt("AZ_EXPECT", 0); leafF = envDouble("AZ_LEAF", 0); leafMode = envInt("AZ_LEAFMODE", 0); deepP = envDouble("AZ_DEEP", 0); teachK2 = envInt("AZ_K2", 2);
  if (getenv("AZ_DANGER") && (sscanf(getenv("AZ_DANGER"), "%d,%d,%d", &teachDangerH, &teachDangerP, &deep) != 3 || teachDangerP < 1)) {
    fprintf(stderr, "AZ_DANGER=H,P,K\n"); return 1;
  } shallowRank = envDouble("AZ_SHALLOW", 1);
  if (getenv("AZ_TEACH") && (sscanf(getenv("AZ_TEACH"), "%d,%d", &teachN, &teachD) != 2 || teachN % 49 || teachN > 4096 ||
                             teachD < 2 || teachD > 64)) { fprintf(stderr, "AZ_TEACH=N,D: N a multiple of 49, D in 2..64\n"); return 1; }
  lr = envDouble("AZ_LR", 1e-4); batchSize = envInt("AZ_BATCH", 128);
  wRank = envDouble("AZ_RANK", 1); wLevel = envDouble("AZ_LEVEL", .01);
  printf("# az: games %d keep %d epochs %g look %d lambda %g explore %g random %d deep %g teach %d,%d shallow %g rank %g level %g lr %g batch %d groups eval %d threads %d leaf %g,%d\n",
         games, keep, epochs, searchK, lambda, explore, randomExtra, deepP, teachN, teachD, shallowRank, wRank, wLevel, lr, batchSize, evalN, nThreads, leafF, leafMode);
  printf("# gen selfplay-mean samples buffer | fresh, before training: rank-mse level-mse | while training: rank-mse level-mse | eval-mean(seeds 100001+) eval-se seconds\n");
  fflush(stdout);

  Sample *fresh = malloc(sizeof(Sample) * (size_t)games * 2500);
  for (; gen < generations; gen++) {
    double t0 = now();
    // 1. self-play with the current network and search
    long nFresh = 0; double scoreSum = 0;
    int *counts = calloc(games, sizeof(int));
    Sample *per = malloc(sizeof(Sample) * MAXK * 2500 * (size_t)nThreads);
#pragma omp parallel for schedule(dynamic) reduction(+ : scoreSum)
    for (int g = 0; g < games; g++) {
      Sample *mine = per + MAXK * 2500 * (size_t)omp_get_thread_num();
      int score;
      int m = selfPlay(seedBase + (uint32_t)gen * 100000u + (uint32_t)g, mine, &score);
      scoreSum += score;
#pragma omp critical
      {
        if (nFresh + m > (long)games * 2500) m = (int)((long)games * 2500 - nFresh);
        memcpy(fresh + nFresh, mine, sizeof(Sample) * m);
        nFresh += m;
      }
      counts[g] = m;
    }
    free(per); free(counts);
    char name[64]; snprintf(name, sizeof name, "samples-%04d.bin", gen);
    pathIn(p, sizeof p, name);
    FILE *f = fopen(p, "wb");
    if (!f || fwrite(fresh, sizeof(Sample), nFresh, f) != (size_t)nFresh || fclose(f)) { fprintf(stderr, "cannot write %s\n", p); return 1; }
    // 2. the replay buffer: this generation and the `keep - 1` before it
    long nBuf = 0, cap = 0; Sample *buf = NULL;
    for (int g = gen - keep + 1; g <= gen; g++) {
      if (g < 0) continue;
      snprintf(name, sizeof name, "samples-%04d.bin", g);
      pathIn(p, sizeof p, name);
      f = fopen(p, "rb");
      if (!f) continue;
      fseek(f, 0, SEEK_END); long n = ftell(f) / sizeof(Sample); fseek(f, 0, SEEK_SET);
      if (nBuf + n > cap) { cap = nBuf + n; buf = realloc(buf, sizeof(Sample) * cap); }
      if (fread(buf + nBuf, sizeof(Sample), n, f) != (size_t)n) { fprintf(stderr, "short %s\n", p); return 1; }
      fclose(f); nBuf += n;
    }
    // 3. train: `epochs` passes' worth of the fresh samples, drawn from the whole buffer
    // held-out errors: the current network on this generation's samples, before training on them
    double preRank, preLevel, rank, level;
    measure(fresh, nFresh, &preRank, &preLevel);
    long steps = (long)(epochs * nFresh / (batchSize * 4.0));  // about four boards a group
    train(buf, nBuf, steps, 0xC0FFEEull + gen, &rank, &level);
    free(buf);
    // 4. evaluate on fixed held-out seeds and save (the last column is the time without this evaluation)
    double tTrain = now() - t0;
    double es = 0, es2 = 0;
    int evalNow = (gen + 1) % evalEvery == 0 ? evalN : 0;  // AZ_EVALEVERY: evaluate only every k-th generation
#pragma omp parallel for schedule(dynamic) reduction(+ : es, es2)
    for (int i = 0; i < evalNow; i++) { double s = evalGame(100001 + i); es += s; es2 += s * s; }
    double em = evalNow ? es / evalN : NAN, ese = evalNow ? sqrt(fmax(0, es2 / evalN - em * em) / evalN) : NAN;
    snprintf(name, sizeof name, "gen-%04d.weights", gen + 1);
    pathIn(p, sizeof p, name); saveWeights(tmpl, p);
    pathIn(p, sizeof p, "latest.weights"); saveWeights(tmpl, p);
    saveAdam();
    writeInt("gen", gen + 1);
    printf("%d %.1f %ld %ld %.4f %.4f %.4f %.4f %.1f %.1f %.0f %.1f\n", gen + 1, scoreSum / games, nFresh, nBuf, preRank, preLevel, rank, level, em, ese, now() - t0, tTrain);
    fflush(stdout);
  }
  return 0;
}


// Net2net widening of v10's two dense layers to HID units: copies of each unit, their outgoing weights shared out, so
// the wider network computes the same function; a little noise on the copies' incoming weights breaks the symmetry.
static void widen(void) {
  if (V[6].shape[1] == HID) return;
  if (V[6].shape[1] != 64 || HID % 64) { fprintf(stderr, "can only widen 64 to a multiple of 64\n"); exit(1); }
  int k = HID / 64;
  uint64_t r = 12345;
  float *w6 = malloc(4 * 595 * HID), *b7 = malloc(4 * HID), *w8 = malloc(4 * HID * HID), *b9 = malloc(4 * HID), *w10 = malloc(4 * HID * 2);
  for (int i = 0; i < 595; i++) for (int j = 0; j < HID; j++)
    w6[i * HID + j] = V[6].data[i * 64 + j % 64] + (j >= 64 ? 1e-3f * ((float)(xs64(&r) >> 40) / 16777216.0f - .5f) : 0);
  for (int j = 0; j < HID; j++) { b7[j] = V[7].data[j % 64]; b9[j] = V[9].data[j % 64]; }
  for (int i = 0; i < HID; i++) for (int j = 0; j < HID; j++) w8[i * HID + j] = V[8].data[(i % 64) * 64 + j % 64] / k;
  for (int i = 0; i < HID; i++) for (int h = 0; h < 2; h++) w10[i * 2 + h] = V[10].data[(i % 64) * 2 + h] / k;
  float *nw[5] = {w6, b7, w8, b9, w10}; int idx[5] = {6, 7, 8, 9, 10}, n[5] = {595 * HID, HID, HID * HID, HID, HID * 2};
  for (int t = 0; t < 5; t++) { free(V[idx[t]].data); V[idx[t]].data = nw[t]; V[idx[t]].n = n[t]; }
  V[6].shape[1] = HID; V[7].shape[0] = HID; V[8].shape[0] = V[8].shape[1] = HID; V[9].shape[0] = HID; V[10].shape[0] = HID;
}

static long loadSamples(const char *path, Sample **buf, long have) {
  FILE *f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
  fseek(f, 0, SEEK_END); long n = ftell(f) / sizeof(Sample); fseek(f, 0, SEEK_SET);
  *buf = realloc(*buf, sizeof(Sample) * (have + n));
  if (fread(*buf + have, sizeof(Sample), n, f) != (size_t)n) exit(1);
  fclose(f);
  return have + n;
}

// az fit <weights> <held-out samples> <steps> <every> <train samples...>: fit offline, printing held-out errors.
// AZ_OUT=<path> saves the result.
static int fit(int argc, char **argv) {
  if (!loadWeights(argv[2], V, 12)) return 1;
  widen();
  if (NFEAT) {  // extra dense1 inputs, zero weights: starts as the loaded network
    float *w6 = calloc(NIN * V[6].shape[1], 4);
    memcpy(w6, V[6].data, 4 * 595 * V[6].shape[1]);
    free(V[6].data); V[6].data = w6; V[6].n = NIN * V[6].shape[1]; V[6].shape[0] = NIN;
  }
  flattenParams(); rebuild();
  adam.m = calloc(nParams, 4); adam.v = calloc(nParams, 4);
  nThreads = omp_get_max_threads();
  grads = calloc(nThreads, sizeof(Grad));
  for (int t = 0; t < nThreads; t++) grads[t].g = aligned_alloc(64, sizeof(float) * nParams);
  lr = envDouble("AZ_LR", 1e-4); batchSize = envInt("AZ_BATCH", 128);
  wRank = envDouble("AZ_RANK", 1); wLevel = envDouble("AZ_LEVEL", .01);
  Sample *hold = NULL, *buf = NULL;
  long nh = loadSamples(argv[3], &hold, 0), nb = 0;
  for (int i = 6; i < argc; i++) nb = loadSamples(argv[i], &buf, nb);
  long steps = atol(argv[4]), every = atol(argv[5]);
  printf("# fit: HID %d params %d lr %g batch %d; %ld training samples, %ld held out\n", HID, nParams, lr, batchSize, nb, nh);
  printf("# step heldout-rank heldout-level train-rank train-level seconds\n");
  double r, l, tr = 0, tl = 0, t0 = now();
  measure(hold, nh, &r, &l);
  printf("0 %.5f %.4f - - 0\n", r, l); fflush(stdout);
  uint64_t fitSeed = 0xF17ull + 0x100000000ull * (uint64_t)envInt("AZ_FITSEED", 0);  // batch order; 0 is the original
  for (long s = 0; s < steps; s += every) {
    train(buf, nb, every, fitSeed + s, &tr, &tl);
    measure(hold, nh, &r, &l);
    printf("%ld %.5f %.4f %.5f %.4f %.0f\n", s + every, r, l, tr, tl, now() - t0); fflush(stdout);
  }
  const char *out = getenv("AZ_OUT");  // save the fitted network (v10's shape only)
  if (out) {
    if (HID != 64 || NFEAT) { fprintf(stderr, "AZ_OUT needs HID 64 and NFEAT 0\n"); return 1; }
    saveWeights(argv[2], out);
  }
  return 0;
}

int main(int argc, char **argv) {
  initTables();
  if (argc == 3 && !strcmp(argv[1], "check")) return check(argv[2]);
  if (argc >= 7 && !strcmp(argv[1], "fit")) return fit(argc, argv);
  if (argc == 4 && !strcmp(argv[1], "new")) {
    snprintf(dir, sizeof dir, "%s", argv[2]);
    if (mkdir(dir, 0755) && errno != EEXIST) { perror(dir); return 1; }
    char p[1024];
    if (!loadWeights(argv[3], V, 12)) return 1;
    pathIn(p, sizeof p, "init.weights");
    // copy the template byte for byte
    FILE *in = fopen(argv[3], "rb"), *out = fopen(p, "wb");
    int ch; while ((ch = fgetc(in)) != EOF) fputc(ch, out);
    fclose(in); if (fclose(out)) return 1;
    pathIn(p, sizeof p, "latest.weights");
    in = fopen(argv[3], "rb"); out = fopen(p, "wb");
    while ((ch = fgetc(in)) != EOF) fputc(ch, out);
    fclose(in); if (fclose(out)) return 1;
    writeInt("gen", 0);
    return 0;
  }
  if (argc == 4 && !strcmp(argv[1], "run")) {
    snprintf(dir, sizeof dir, "%s", argv[2]);
    return run(atoi(argv[3]));
  }
  fprintf(stderr, "usage: az new <dir> <init.weights> | az run <dir> <generations> | az check <init.weights>\n");
  return 1;
}
