// Native turbostack player and training-data generator: the rules, value network and one-piece search of turbostack's
// wac port (github.com/voltrevo/turbostack, branch `wac`), in C, for bulk games.
//
//   ts play  <dual.weights> <from> <to> [opts]   one line a game: seed score positions lines tetrises
//     look=K        root candidates searched one piece deeper (default 3; 0 plays greedily by head 0)
//     endroll=L,N[,K] once L or fewer lines remain, value the shortlist by N rollouts to the end, played greedy by
//                   head 1, or with K > 0 as look=K
//     danger=H,P,K  when the stack is H high or more, search P pieces ahead with K replies a piece
//     boost=N[,M]   from position N on (for M moves), the danger search on every move
//     holepen=P     P points off a move for each hole it adds (root only; negative for a bonus)
//     burnpen=P     P points off a move for each line it clears without a tetris (root only)
//     boostnet=F    with boost=: on boosted moves use network F instead of the danger search (a control) (with danger=H,P,K; for post-mortems)
//     blend=A       with deep=, value each candidate as search + A*(head 0 - search)
//     margin=M      only candidates within M points of the best are searched (voltrevo/turbostack#2)
//     spatial=F     the residual CNN correction from voltrevo/turbostack#4
//     deep=K2       two pieces ahead (`deepLook` 3:K2)
//     ply=P         P pieces ahead, shortlisting the K2 (deep=K2, default 2) best by head 0 before the last piece
//     end=L,P,K     once L or fewer lines remain, P pieces ahead with a shortlist of K instead
//     roll=N,D[,S]  stochastic search: each candidate valued by N rollouts D pieces deep, the first S pieces enumerated
//                   (default 1; N a multiple of 7^S), placed greedily by head 1; add `b` to balance later depths
//     exact         the networks summed in the wac port's order, rather than the faster vector code
//   ts gen   <dual.weights> <seed> <out> <N> <look>   one game, every position labelled, rollouts of N sequences (README.md)
//   ts label <dual.weights> <200-char board> <lines cleared> <score>   one board's two- and three-piece targets
//   ts probe <dual.weights> <from> <to> <every> <N> <R> [balance]   candidate values by search and by rollouts
//
// The fast (default) and exact arithmetic sum in different orders. On seeds 1-200 both play every game exactly as
// the wac port does (docs/runs/one-piece-1-200.txt there).
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef HID
#define HID 64  // dense width; the network file must match
#endif

// ---------------- board ----------------
static const int GRIDS[28] = {
  0x00F0, 0x2222, 0x00F0, 0x2222, 0x0660, 0x0660, 0x0660, 0x0660, 0x0E20, 0x44C0, 0x8E00, 0x6440,
  0x0E80, 0xC440, 0x2E00, 0x4460, 0x06C0, 0x4620, 0x06C0, 0x4620, 0x0C60, 0x2640, 0x0C60, 0x2640,
  0x0E40, 0x4C40, 0x4E00, 0x4640,
};
static int CELLS[28 * 8];
static int FIRST[28];
static const int LINE_SCORES[5] = {0, 40, 100, 300, 1200};

static void initTables(void) {
  for (int s = 0; s < 28; s++) {
    int g = GRIDS[s], n = 0;
    for (int k = 0; k < 16; k++)
      if (g & (1 << (15 - k))) { CELLS[s * 8 + 2 * n] = k / 4; CELLS[s * 8 + 2 * n + 1] = k % 4; n++; }
    int base = (s / 4) * 4;
    FIRST[s] = s - base;
    for (int r = 0; r < 4; r++) if (GRIDS[base + r] == g) { FIRST[s] = r; break; }
  }
}

typedef struct {
  uint32_t cols[10];
  uint16_t rows[20];
  int linesCleared, linesMax, finished, score, tetrises;
} Board;

static int bitLength(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }
static int getCell(const Board *b, int i, int j) { return (b->rows[i] >> (9 - j)) & 1; }
static void flip(Board *b, int i, int j) { b->rows[i] ^= 1 << (9 - j); b->cols[j] ^= 1u << (19 - i); }
static int linesRemaining(const Board *b) { int r = b->linesMax - b->linesCleared; return r > 0 ? r : 0; }
static inline int maxHeight(const Board *b) { int h = 0; for (int j = 0; j < 10; j++) { int x = bitLength(b->cols[j]); if (x > h) h = x; } return h; }

static int solid(const Board *b, int i, int j) {
  if (j < 0 || j >= 10 || i >= 20) return 1;
  if (i < 0) return 0;
  return getCell(b, i, j);
}
static int overlapsAt(const Board *b, int slot, int row, int col) {
  for (int c = 0; c < 4; c++) if (solid(b, row + CELLS[slot * 8 + 2 * c], col + CELLS[slot * 8 + 2 * c + 1])) return 1;
  return 0;
}
static int clearAboveAt(int slot, int row, int col, const int *h) {
  for (int c = 0; c < 4; c++) {
    int i = row + CELLS[slot * 8 + 2 * c];
    if (i < 0) continue;
    if (i > 20) return 0;
    if (20 - i <= h[col + CELLS[slot * 8 + 2 * c + 1]]) return 0;
  }
  return 1;
}
static int canFitAt(const Board *b, int piece, int slot, int row, int col, const int *h) {
  if (overlapsAt(b, slot, row, col)) return 0;
  if (clearAboveAt(slot, row, col, h)) return 1;
  int idx = FIRST[slot];
  int cw = piece * 4 + (idx + 1) % 4, ccw = piece * 4 + (idx + 3) % 4;
  if (!overlapsAt(b, cw, row, col) && clearAboveAt(cw, row, col, h)) return 1;
  if (!overlapsAt(b, ccw, row, col) && clearAboveAt(ccw, row, col, h)) return 1;
  if (!overlapsAt(b, slot, row, col - 1) && clearAboveAt(slot, row, col - 1, h)) return 1;
  if (!overlapsAt(b, slot, row, col + 1) && clearAboveAt(slot, row, col + 1, h)) return 1;
  return 0;
}

static void removeRow(Board *b, int i) {
  for (int r = i; r >= 1; r--) b->rows[r] = b->rows[r - 1];
  b->rows[0] = 0;
  uint32_t keep = (1u << (19 - i)) - 1;
  for (int j = 0; j < 10; j++) { uint32_t v = b->cols[j]; b->cols[j] = (~keep & (v >> 1)) | (keep & v); }
}
static void clearLines(Board *b) {
  int n = 0;
  for (int i = 0; i < 20; i++) if (b->rows[i] == 0x3FF) { removeRow(b, i); n++; }
  b->score += LINE_SCORES[n];
  if (n == 4) b->tetrises++;
  b->linesCleared += n;
  if (b->linesCleared >= b->linesMax) b->finished = 1;
}
static Board after(const Board *src, int grid, int row, int col) {
  Board b = *src;
  for (int k = 0; k < 16; k++) {
    if (!(grid & (1 << (15 - k)))) continue;
    int i = row + k / 4;
    if (i < 0) continue;
    flip(&b, i, col + k % 4);
  }
  clearLines(&b);
  for (int j = 0; j < 10; j++) if (20 - bitLength(b.cols[j]) < 5) b.finished = 1;
  return b;
}

#define MAXC 128
// Share placement order between policy logits and materialized afterstates.
static int placements(const Board *b, int piece, int *pg, int *pr, int *pc, int *h) {
  int rest[2 * 200], nr = 0;
  for (int j = 0; j < 10; j++) {
    uint32_t v = b->cols[j];
    int hh = bitLength(v);
    h[j] = hh;
    if (hh != 20) { rest[nr++] = 19 - hh; rest[nr++] = j; }
    if (v == (1u << hh) - 1) continue;
    for (int i = 21 - hh; i < 20; i++) {
      int empty = (v & (1u << (19 - i))) == 0;
      int floor = i == 19 || (v & (1u << (18 - i))) != 0;
      if (empty && floor) { rest[nr++] = i; rest[nr++] = j; }
    }
  }
  int64_t keys[MAXC];
  int n = 0;
  for (int r = 0; r < 4; r++) {
    int slot = piece * 4 + r, grid = GRIDS[slot];
    for (int c = 0; c < 4; c++) {
      int ci = CELLS[slot * 8 + 2 * c], cj = CELLS[slot * 8 + 2 * c + 1];
      for (int p = 0; p < nr; p += 2) {
        int row = rest[p] - ci, col = rest[p + 1] - cj;
        if (!canFitAt(b, piece, slot, row, col, h)) continue;
        int64_t key = ((int64_t)piece * 65536 + grid) * 200 + (10 * row + col);
        int at = -1;
        for (int q = 0; q < n; q++) if (keys[q] == key) at = q;
        if (at >= 0) { pg[at] = grid; pr[at] = row; pc[at] = col; }
        else {
          if (n >= MAXC) { fprintf(stderr, "too many placements\n"); exit(2); }
          keys[n] = key; pg[n] = grid; pr[n] = row; pc[n] = col; n++;
        }
      }
    }
  }
  return n;
}

// Every board `piece` makes from `b`, in the original's order. Returns the count.
static int choices(const Board *b, int piece, Board *out) {
  int pg[MAXC], pr[MAXC], pc[MAXC], h[10];
  int n = placements(b, piece, pg, pr, pc, h);
  for (int k = 0; k < n; k++) out[k] = after(b, pg[k], pr[k], pc[k]);
  return n;
}

// mulberry32
typedef struct { uint32_t state; } Pieces;
static double uniform(Pieces *p) {
  p->state += 0x6D2B79F5u;
  int32_t a = (int32_t)p->state;
  int32_t t = (int32_t)((uint32_t)(a ^ (int32_t)((uint32_t)a >> 15)) * (uint32_t)(1 | a));
  t = (int32_t)((uint32_t)t + (uint32_t)(t ^ (int32_t)((uint32_t)t >> 7)) * (uint32_t)(61 | t)) ^ t;
  uint32_t v = (uint32_t)(t ^ (int32_t)((uint32_t)t >> 14));
  return (double)v / 4294967296.0;
}
static int nextPiece(Pieces *p) { return (int)floor(uniform(p) * 7.0); }

#ifndef TS_BOARD_ONLY
// ---------------- weights ----------------
typedef struct { float *data; int n; int shape[8]; int rank; } Var;

static int loadWeights(const char *path, Var *vs, int count) {
  FILE *f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path); return 0; }
  fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
  uint8_t *buf = malloc(len);
  if (fread(buf, 1, len, f) != (size_t)len) { fclose(f); return 0; }
  fclose(f);
  if (memcmp(buf, "WTCK", 4)) { fprintf(stderr, "%s: not a checkpoint\n", path); return 0; }
  uint32_t c; memcpy(&c, buf + 8, 4);
  if ((int)c != count) { fprintf(stderr, "%s: %u variables, expected %d\n", path, c, count); return 0; }
  long at = 12;
  for (int k = 0; k < count; k++) {
    uint32_t nl; memcpy(&nl, buf + at, 4); at += 4 + nl;
    uint32_t rank; memcpy(&rank, buf + at, 4); at += 4;
    int n = 1;
    vs[k].rank = rank;
    for (uint32_t d = 0; d < rank; d++) { uint32_t s; memcpy(&s, buf + at, 4); at += 4; vs[k].shape[d] = s; n *= s; }
    vs[k].n = n;
    vs[k].data = malloc(4 * n);
    memcpy(vs[k].data, buf + at, 4 * n);
    at += 4 * n;
  }
  free(buf);
  if (at != len) { fprintf(stderr, "%s: trailing bytes\n", path); return 0; }
  return 1;
}

// ---------------- value network (dual) ----------------
static Var V[12];
static float lrelu(float x) { return x > 0 ? x : 0.01f * x; }

// Both heads of the network's value for `b`, in points (score not included); zero when finished.
static void valueNet(const Board *b, float out[2]) {
  if (b->finished) { out[0] = out[1] = 0; return; }
  float in[21][12];
  for (int i = 0; i < 20; i++) {
    in[i][0] = in[i][11] = 1;
    for (int j = 0; j < 10; j++) in[i][j + 1] = getCell(b, i, j);
  }
  for (int j = 0; j < 12; j++) in[20][j] = 1;
  // conv 4x3 valid, 16 channels -> [18][10][16]
  static __thread float a[18][10][16];
  const float *k0 = V[0].data, *b0 = V[1].data;
  for (int y = 0; y < 18; y++)
    for (int x = 0; x < 10; x++) {
      float acc[16];
      for (int c = 0; c < 16; c++) acc[c] = 0;
      for (int dy = 0; dy < 4; dy++)
        for (int dx = 0; dx < 3; dx++) {
          float v = in[y + dy][x + dx];
          if (v == 0) continue;
          const float *w = k0 + (dy * 3 + dx) * 16;
          for (int c = 0; c < 16; c++) acc[c] += w[c];
        }
      for (int c = 0; c < 16; c++) a[y][x][c] = lrelu(acc[c] + b0[c]);
    }
  float joined[595];
  // rows: kernel [1,10,16,24]
  const float *k2 = V[2].data, *b2 = V[3].data;
  for (int y = 0; y < 18; y++) {
    float acc[24];
    for (int o = 0; o < 24; o++) acc[o] = 0;
    for (int x = 0; x < 10; x++)
      for (int c = 0; c < 16; c++) {
        float v = a[y][x][c];
        const float *w = k2 + (x * 16 + c) * 24;
        for (int o = 0; o < 24; o++) acc[o] += v * w[o];
      }
    for (int o = 0; o < 24; o++) joined[y * 24 + o] = lrelu(acc[o] + b2[o]);
  }
  // cols: kernel [18,1,16,16]
  const float *k4 = V[4].data, *b4 = V[5].data;
  for (int x = 0; x < 10; x++) {
    float acc[16];
    for (int o = 0; o < 16; o++) acc[o] = 0;
    for (int y = 0; y < 18; y++)
      for (int c = 0; c < 16; c++) {
        float v = a[y][x][c];
        const float *w = k4 + (y * 16 + c) * 16;
        for (int o = 0; o < 16; o++) acc[o] += v * w[o];
      }
    for (int o = 0; o < 16; o++) joined[432 + x * 16 + o] = lrelu(acc[o] + b4[o]);
  }
  int l = linesRemaining(b);
  joined[592] = (float)l / 130.0f;
  joined[593] = (float)(l < 10 ? l : 10) / 10.0f;
  joined[594] = l <= 4 ? 1.0f : 0.0f;
  float h1[HID], h2[HID];
  const float *k6 = V[6].data, *b6 = V[7].data;
  for (int o = 0; o < HID; o++) h1[o] = 0;
  for (int i = 0; i < 595; i++) { float v = joined[i]; const float *w = k6 + i * HID; for (int o = 0; o < HID; o++) h1[o] += v * w[o]; }
  for (int o = 0; o < HID; o++) h1[o] = lrelu(h1[o] + b6[o]);
  const float *k8 = V[8].data, *b8 = V[9].data;
  for (int o = 0; o < HID; o++) h2[o] = 0;
  for (int i = 0; i < HID; i++) { float v = h1[i]; const float *w = k8 + i * HID; for (int o = 0; o < HID; o++) h2[o] += v * w[o]; }
  for (int o = 0; o < HID; o++) h2[o] = lrelu(h2[o] + b8[o]) + h1[o];
  const float *k10 = V[10].data, *b10 = V[11].data;
  for (int hd = 0; hd < 2; hd++) {
    float s = 0;
    for (int i = 0; i < HID; i++) s += h2[i] * k10[i * 2 + hd];
    s += b10[hd];
    out[hd] = (float)((double)s * 1000.0);
  }
}


// Fast versions of both networks in GCC's portable vector extension, VW floats a vector: 16 (AVX-512) where the
// compiler targets it, otherwise 8 (AVX2). Accumulators are blocked so they fit the target's registers. They sum in a
// different order from the plain versions, so a rare near-tie can go the other way.
#ifdef __AVX512F__
#define VW 16
#define XB 10   // output pixels accumulated at once
#define RP 4    // partial sums in the long reductions
#else
#define VW 8
#define XB 5
#define RP 2
#endif
typedef float vec __attribute__((vector_size(VW * 4)));
typedef int ivec __attribute__((vector_size(VW * 4)));
static inline vec ld(const float *p) { vec v; memcpy(&v, p, sizeof v); return v; }
static inline void st(float *p, vec v) { memcpy(p, &v, sizeof v); }
static inline vec splat(float x) { return (vec){0} + x; }
static inline vec vmax(vec a, vec b) { ivec m = a > b; return (vec)(((ivec)a & m) | ((ivec)b & ~m)); }
static inline vec vlrelu(vec x) { return vmax(x, x * 0.01f); }
#define NV16 (16 / VW)
#ifndef CH
#define CH 16   // first-convolution channels
#endif
#define NVC (CH / VW)

// One network's weights and the fast path's tables built from them. ens=FILE adds networks whose values are averaged.
typedef struct {
  Var *V;
  float T1[4][8][CH];   // conv1: per kernel row, the contribution of each 3-cell pattern
  float W2p[10 * CH * 32], B3p[32];  // rows kernel and bias padded to 32 outputs
  int ready;
} Net;
#define MAXNETS 4
static Net nets[MAXNETS];
static int nNets = 1;
static void initFast(Net *n) {
  Var *V = n->V;
  for (int dy = 0; dy < 4; dy++)
    for (int pat = 0; pat < 8; pat++)
      for (int c = 0; c < CH; c++) {
        float s = 0;
        for (int dx = 0; dx < 3; dx++) if (pat & (4 >> dx)) s += V[0].data[(dy * 3 + dx) * CH + c];
        n->T1[dy][pat][c] = s;
      }
  for (int i = 0; i < 10 * CH; i++) for (int o = 0; o < 32; o++) n->W2p[i * 32 + o] = o < 24 ? V[2].data[i * 24 + o] : 0;
  for (int o = 0; o < 32; o++) n->B3p[o] = o < 24 ? V[3].data[o] : 0;
  n->ready = 1;
}
static void valueNetOne(Net *n, const Board *b, float out[2]) {
  if (!n->ready) initFast(n);
  const Var *V = n->V;
  int wr[21];  // walled rows, 12 bits: left wall at bit 11, right wall at bit 0; row 20 the floor
  for (int i = 0; i < 20; i++) wr[i] = 0x801 | (b->rows[i] << 1);
  wr[20] = 0xFFF;
  float a[18 * 10 * CH];
  for (int y = 0; y < 18; y++)
    for (int x = 0; x < 10; x++)
      for (int h = 0; h < NVC; h++) {
        vec acc = ld(V[1].data + h * VW);
        for (int dy = 0; dy < 4; dy++) acc += ld(n->T1[dy][(wr[y + dy] >> (9 - x)) & 7] + h * VW);
        st(a + (y * 10 + x) * CH + h * VW, vlrelu(acc));
      }
  float joined[608];
  // rows: per board row, 160 inputs to 24 outputs (padded to 32)
  for (int y = 0; y < 18; y++) {
    vec acc[RP][32 / VW];
    for (int r = 0; r < RP; r++) for (int h = 0; h < 32 / VW; h++) acc[r][h] = (vec){0};
    const float *ay = a + y * 10 * CH;
    for (int i = 0; i < 10 * CH; i += RP)
      for (int r = 0; r < RP; r++) {
        vec v = splat(ay[i + r]);
        for (int h = 0; h < 32 / VW; h++) acc[r][h] += v * ld(n->W2p + (i + r) * 32 + h * VW);
      }
    float tmp[32];
    for (int h = 0; h < 32 / VW; h++) {
      vec t = ld(n->B3p + h * VW);
      for (int r = 0; r < RP; r++) t += acc[r][h];
      st(tmp + h * VW, vlrelu(t));
    }
    memcpy(joined + y * 24, tmp, 24 * 4);
  }
  // cols: per column, 18 rows x 16 channels to 16 outputs; XB columns at once
  for (int x0 = 0; x0 < 10; x0 += XB)
    for (int h = 0; h < NV16; h++) {
      vec acc[XB];
      for (int x = 0; x < XB; x++) acc[x] = (vec){0};
      for (int y = 0; y < 18; y++)
        for (int c = 0; c < CH; c++) {
          vec w = ld(V[4].data + (y * CH + c) * 16 + h * VW);
          for (int x = 0; x < XB; x++) acc[x] += splat(a[(y * 10 + x0 + x) * CH + c]) * w;
        }
      for (int x = 0; x < XB; x++) st(joined + 432 + (x0 + x) * 16 + h * VW, vlrelu(acc[x] + ld(V[5].data + h * VW)));
    }
  int l = linesRemaining(b);
  joined[592] = (float)l / 130.0f;
  joined[593] = (float)(l < 10 ? l : 10) / 10.0f;
  joined[594] = l <= 4 ? 1.0f : 0.0f;
  // dense1: 595 -> HID, two interleaved partial sums
  vec hh[2][HID / VW];
  for (int q = 0; q < HID / VW; q++) { hh[0][q] = (vec){0}; hh[1][q] = (vec){0}; }
  for (int i = 0; i < 595; i++) {
    vec v = splat(joined[i]);
    const float *w = V[6].data + i * HID;
    for (int q = 0; q < HID / VW; q++) hh[i & 1][q] += v * ld(w + q * VW);
  }
  float h1[HID], h2[HID];
  for (int q = 0; q < HID / VW; q++) st(h1 + q * VW, vlrelu(hh[0][q] + hh[1][q] + ld(V[7].data + q * VW)));
  vec g[HID / VW];
  for (int q = 0; q < HID / VW; q++) g[q] = (vec){0};
  for (int i = 0; i < HID; i++) {
    vec v = splat(h1[i]);
    const float *w = V[8].data + i * HID;
    for (int q = 0; q < HID / VW; q++) g[q] += v * ld(w + q * VW);
  }
  for (int q = 0; q < HID / VW; q++) st(h2 + q * VW, vlrelu(g[q] + ld(V[9].data + q * VW)) + ld(h1 + q * VW));
  for (int hd = 0; hd < 2; hd++) {
    float s = 0;
    for (int i = 0; i < HID; i++) s += h2[i] * V[10].data[i * 2 + hd];
    s += V[11].data[hd];
    out[hd] = (float)((double)s * 1000.0);
  }
}
static Net boostNet;     // boostnet=FILE: the network used on boosted moves (a post-mortem control)
static int boostNow = 0;
static void valueNetFast(const Board *b, float out[2]) {
  if (b->finished) { out[0] = out[1] = 0; return; }
  if (boostNow && boostNet.V) { valueNetOne(&boostNet, b, out); return; }
  if (!nets[0].V) nets[0].V = V;
  valueNetOne(&nets[0], b, out);
  if (nNets > 1) {
    float sum[2] = {out[0], out[1]}, o[2];
    for (int k = 1; k < nNets; k++) { valueNetOne(&nets[k], b, o); sum[0] += o[0]; sum[1] += o[1]; }
    out[0] = sum[0] / nNets; out[1] = sum[1] / nNets;
  }
}
static int useFast = 1;

static long valued = 0;
// finalScoresOf: score + head's value, as f32.
static float finalScore(const Board *b, int head) {
  float v[2];
  if (useFast) valueNetFast(b, v); else valueNet(b, v);
  valued++;
  return (float)((double)b->score + (double)v[head]);
}

static int argmaxf(const float *v, int n) { int best = 0; for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i; return best; }

// ---------------- spatial CNN (PR #4) ----------------
static Var S[22];
static int haveSpatial = 0;

static void conv3same(const float *in, int cin, float *out, const Var *k, const Var *bias) {
  // in [15][10][cin], out [15][10][16], kernel [3][3][cin][16]
  for (int y = 0; y < 15; y++)
    for (int x = 0; x < 10; x++) {
      float acc[16];
      for (int o = 0; o < 16; o++) acc[o] = bias->data[o];
      for (int dy = -1; dy <= 1; dy++) {
        int yy = y + dy; if (yy < 0 || yy >= 15) continue;
        for (int dx = -1; dx <= 1; dx++) {
          int xx = x + dx; if (xx < 0 || xx >= 10) continue;
          const float *src = in + (yy * 10 + xx) * cin;
          const float *w = k->data + ((dy + 1) * 3 + (dx + 1)) * cin * 16;
          for (int c = 0; c < cin; c++) { float v = src[c]; for (int o = 0; o < 16; o++) acc[o] += v * w[c * 16 + o]; }
        }
      }
      for (int o = 0; o < 16; o++) out[(y * 10 + x) * 16 + o] = acc[o];
    }
}
static float spatialCorrection(const Board *b) {
  if (b->finished) return 0;
  float x[450];
  int n = linesRemaining(b);
  for (int i = 0; i < 150; i++) {
    x[3 * i] = getCell(b, 5 + i / 10, i % 10);
    x[3 * i + 1] = (float)n / 130.0f;
    x[3 * i + 2] = (float)(n < 10 ? n : 10) / 10.0f;
  }
  static __thread float h[2400], t[2400], u[2400];
  conv3same(x, 3, h, &S[0], &S[1]);
  for (int i = 0; i < 2400; i++) h[i] = h[i] > 0 ? h[i] : 0;
  for (int l = 1; l <= 7; l += 2) {
    conv3same(h, 16, t, &S[2 * l], &S[2 * l + 1]);
    for (int i = 0; i < 2400; i++) t[i] = t[i] > 0 ? t[i] : 0;
    conv3same(t, 16, u, &S[2 * (l + 1)], &S[2 * (l + 1) + 1]);
    for (int i = 0; i < 2400; i++) { float v = h[i] + u[i]; h[i] = v > 0 ? v : 0; }
  }
  float hid[32];
  for (int o = 0; o < 32; o++) hid[o] = S[19].data[o];
  for (int i = 0; i < 2400; i++) { float v = h[i]; const float *w = S[18].data + i * 32; for (int o = 0; o < 32; o++) hid[o] += v * w[o]; }
  float s = S[21].data[0];
  for (int o = 0; o < 32; o++) s += (hid[o] > 0 ? hid[o] : 0) * S[20].data[o];
  return 100.0f * s;
}


// Spatial CNN, vector version: input zero-padded to [17][12][cin], XB output pixels of a row accumulated at once.
static void conv3fast(const float *pin, int cin, float *out, const Var *k, const Var *bias) {
  for (int y = 0; y < 15; y++)
    for (int x0 = 0; x0 < 10; x0 += XB)
      for (int h = 0; h < NV16; h++) {
        vec acc[XB];
        vec bv = ld(bias->data + h * VW);
        for (int x = 0; x < XB; x++) acc[x] = bv;
        for (int dy = 0; dy < 3; dy++)
          for (int dx = 0; dx < 3; dx++) {
            const float *row = pin + ((y + dy) * 12 + dx + x0) * cin;
            const float *w = k->data + (dy * 3 + dx) * cin * 16 + h * VW;
            for (int c = 0; c < cin; c++) {
              vec wv = ld(w + c * 16);
              for (int x = 0; x < XB; x++) acc[x] += splat(row[x * cin + c]) * wv;
            }
          }
        for (int x = 0; x < XB; x++) st(out + (y * 10 + x0 + x) * 16 + h * VW, acc[x]);
      }
}
static void padInto(float *pin, const float *in, int cin) {
  memset(pin, 0, sizeof(float) * 17 * 12 * cin);
  for (int y = 0; y < 15; y++) memcpy(pin + ((y + 1) * 12 + 1) * cin, in + y * 10 * cin, sizeof(float) * 10 * cin);
}
static void reluInPlace(float *p, int n) { for (int i = 0; i < n; i += VW) st(p + i, vmax(ld(p + i), (vec){0})); }
static float spatialCorrectionFast(const Board *b) {
  if (b->finished) return 0;
  float x[450];
  int n = linesRemaining(b);
  for (int i = 0; i < 150; i++) {
    x[3 * i] = getCell(b, 5 + i / 10, i % 10);
    x[3 * i + 1] = (float)n / 130.0f;
    x[3 * i + 2] = (float)(n < 10 ? n : 10) / 10.0f;
  }
  static __thread float pin[17 * 12 * 16], h[2400], t[2400], u[2400];
  padInto(pin, x, 3);
  conv3fast(pin, 3, h, &S[0], &S[1]);
  reluInPlace(h, 2400);
  for (int l = 1; l <= 7; l += 2) {
    padInto(pin, h, 16);
    conv3fast(pin, 16, t, &S[2 * l], &S[2 * l + 1]);
    reluInPlace(t, 2400);
    padInto(pin, t, 16);
    conv3fast(pin, 16, u, &S[2 * (l + 1)], &S[2 * (l + 1) + 1]);
    for (int i = 0; i < 2400; i += VW) st(h + i, vmax(ld(h + i) + ld(u + i), (vec){0}));
  }
  vec acc[RP][32 / VW];
  for (int r = 0; r < RP; r++) for (int q = 0; q < 32 / VW; q++) acc[r][q] = (vec){0};
  for (int i = 0; i < 2400; i += RP)
    for (int r = 0; r < RP; r++) {
      vec v = splat(h[i + r]);
      for (int q = 0; q < 32 / VW; q++) acc[r][q] += v * ld(S[18].data + (i + r) * 32 + q * VW);
    }
  float hid[32];
  for (int q = 0; q < 32 / VW; q++) {
    vec t2 = ld(S[19].data + q * VW);
    for (int r = 0; r < RP; r++) t2 += acc[r][q];
    st(hid + q * VW, t2);
  }
  float s = S[21].data[0];
  for (int o = 0; o < 32; o++) s += (hid[o] > 0 ? hid[o] : 0) * S[20].data[o];
  return 100.0f * s;
}

// ---------------- search ----------------
static int look = 3;
static int margin = -1;
static int deep = 0;
static FILE *genOut = NULL;
static long rootSearched = 0, moves = 0;

// top-k indices of v in stable order
static int topk(const float *v, int n, int k, int *top) {
  if (k > n) k = n;
  char taken[MAXC] = {0};
  for (int t = 0; t < k; t++) {
    int best = -1;
    for (int i = 0; i < n; i++) if (!taken[i] && (best < 0 || v[i] > v[best])) best = i;
    taken[best] = 1; top[t] = best;
  }
  return k;
}

// One-piece lookahead value of board c (not finished): mean over pieces of best head-1 final score.
// Optionally records the best reply per piece (for spatial).
static float onePiece(const Board *c, Board *bestReply, float *bestScore, float *correction) {
  double total = 0;
  Board cs[MAXC];
  for (int p = 0; p < 7; p++) {
    int n = choices(c, p, cs);
    double best;
    if (n == 0) {
      best = (double)c->score;
      if (bestReply) { bestReply[p] = *c; bestReply[p].finished = 1; bestScore[p] = (float)c->score; }
    } else {
      best = -1.0e30; int bi = 0;
      for (int j = 0; j < n; j++) {
        double q = cs[j].finished ? (double)cs[j].score : (double)finalScore(&cs[j], 1);
        if (q > best) { best = q; bi = j; }
      }
      if (bestReply) { bestReply[p] = cs[bi]; bestScore[p] = (float)best; }
    }
    total += best;
  }
  return (float)(total / 7.0);
}

// dualLook(choices, k): values of choices; the k best by head 0 valued a piece deeper.
static void dualLook(Board *cs, int n, int k, float *out) {
  float v[MAXC];
  for (int i = 0; i < n; i++) v[i] = finalScore(&cs[i], 0);
  int top[MAXC];
  k = topk(v, n, k, top);
  for (int i = 0; i < n; i++) out[i] = -1.0e30f;
  for (int t = 0; t < k; t++) {
    Board *c = &cs[top[t]];
    out[top[t]] = c->finished ? (float)c->score : onePiece(c, NULL, NULL, NULL);
  }
}

// lookTargets([b], look2): mean over pieces of (best dualLook estimate - score).
static float lookTarget(const Board *b, int k2) {
  double total = 0;
  Board cs[MAXC]; float v[MAXC];
  for (int p = 0; p < 7; p++) {
    int n = choices(b, p, cs);
    if (n == 0) continue;
    dualLook(cs, n, k2, v);
    total += (double)v[argmaxf(v, n)] - (double)b->score;
  }
  return (float)(total / 7.0);
}

static void writeRecord(const Board *b, float score, float target) {
  uint32_t buf[23];
  memcpy(&buf[0], &score, 4); memcpy(&buf[1], &target, 4);
  buf[2] = b->finished ? 0 : (uint32_t)linesRemaining(b);
  for (int i = 0; i < 20; i++) buf[3 + i] = b->rows[i];
  fwrite(buf, 4, 23, genOut);
}


// ---------------- stochastic search ----------------
// Each root candidate valued by rollouts: rollN piece sequences of rollD pieces, the same sequences for every candidate,
// the first rollStrat pieces enumerated exactly (so rollN is a multiple of 7^rollStrat) and the rest drawn at random
// from a stream of the search's own. Each piece is placed greedily by head 1; a sequence is worth the score it reaches
// plus head 1's value of its last board, or its final score if the game ends.
static int rollN = 0, rollD = 0, rollStrat = 1, rollBalance = 0, rollLook = 0;  // rollLook K>0: rollouts play look=K
static uint64_t searchRng = 0x2545F4914F6CDD1Dull;
static uint32_t srand32(void) { searchRng ^= searchRng << 13; searchRng ^= searchRng >> 7; searchRng ^= searchRng << 17; return (uint32_t)(searchRng >> 32); }

static float rollout(const Board *c, const unsigned char *seq) {
  Board b = *c;
  Board cs[MAXC];
  float last = 0;
  int moved = 0;
  for (int step = 0; step < rollD; step++) {
    if (b.finished) return (float)b.score;
    int n = choices(&b, seq[step], cs);
    if (n == 0) return (float)b.score;
    int best = 0; float bv = -1.0e30f;
    if (rollLook > 0) {
      float v[MAXC]; int top[MAXC];
      for (int j = 0; j < n; j++) v[j] = finalScore(&cs[j], 0);
      int k = topk(v, n, rollLook, top);
      for (int t = 0; t < k; t++) {
        Board *x = &cs[top[t]];
        float q = x->finished ? (float)x->score : onePiece(x, NULL, NULL, NULL);
        if (q > bv) { bv = q; best = top[t]; }
      }
    } else
    for (int j = 0; j < n; j++) {
      float q = cs[j].finished ? (float)cs[j].score : finalScore(&cs[j], 1);
      if (q > bv) { bv = q; best = j; }
    }
    b = cs[best]; last = bv; moved = 1;
  }
  return moved ? last : (b.finished ? (float)b.score : finalScore(&b, 1));
}

static void rolloutValues(Board *cs, int k, const int *top, float *out) {
  static unsigned char seqs[4096 * 64];
  for (int i = 0; i < rollN; i++) {
    int x = i;
    for (int d = 0; d < rollD; d++) {
      if (d < rollStrat) { seqs[i * 64 + d] = x % 7; x /= 7; }
      else seqs[i * 64 + d] = (unsigned char)(((uint64_t)srand32() * 7) >> 32);
    }
  }
  // Balanced: past the enumerated pieces, each depth holds every piece exactly N/7 times, in a random order.
  if (rollBalance)
    for (int d = rollStrat; d < rollD; d++) {
      for (int i = 0; i < rollN; i++) seqs[i * 64 + d] = i % 7;
      for (int i = rollN - 1; i > 0; i--) {
        int j = (int)(((uint64_t)srand32() * (uint64_t)(i + 1)) >> 32);
        unsigned char t = seqs[i * 64 + d]; seqs[i * 64 + d] = seqs[j * 64 + d]; seqs[j * 64 + d] = t;
      }
    }
  for (int t = 0; t < k; t++) {
    Board *c = &cs[top[t]];
    if (c->finished) { out[top[t]] = (float)c->score; continue; }
    double sum = 0;
    for (int i = 0; i < rollN; i++) sum += rollout(c, seqs + i * 64);
    out[top[t]] = (float)(sum / rollN);
  }
}

// Expectimax `plies` pieces ahead of an unfinished board c, as a final-score estimate: the mean over the next piece of
// its best placement. One piece ahead every placement is valued by head 1 (onePiece); further out only the `deep`
// best by head 0 are searched (default 2), so plies=2 is deep=K2. Unplaceable pieces count as the game ending.
static int plies = 0;
// end=L,P,K: once L or fewer lines remain (counted before the move), search P pieces ahead with K replies a piece.
static int endLines = -1, endPlies = 0, endK = 2, curLeft = 130;
// danger=H,P,K: when the stack is H or higher (before the move), search P pieces ahead with K replies a piece.
static int dangerH = -1, dangerPlies = 0, dangerK = 2, curHeight = 0;
static int endRollLines = -1, endRollN = 0, endRollLook = 0;  // endroll=L,N: last L lines valued by N rollouts to the end
static float blend = 0;  // blend=A: final value = search + A*(head 0 - search)
static float expectAhead(const Board *c, int d) {
  if (d <= 1) return onePiece(c, NULL, NULL, NULL);
  double total = 0;
  Board cs[MAXC];
  for (int p = 0; p < 7; p++) {
    int n = choices(c, p, cs);
    if (n == 0) { total += (double)c->score; continue; }
    float v[MAXC]; int top[MAXC];
    for (int i = 0; i < n; i++) v[i] = finalScore(&cs[i], 0);
    int k = topk(v, n, deep ? deep : 2, top);
    float best = -1.0e30f;
    for (int t = 0; t < k; t++) {
      Board *x = &cs[top[t]];
      float q = x->finished ? (float)x->score : expectAhead(x, d - 1);
      if (q > best) best = q;
    }
    total += (double)best;
  }
  return (float)(total / 7.0);
}

// Pick a move among cs[0..n).
// holepen=P: P points off a candidate for each hole it adds, at the root (shortlist and final choice)
static float holePen = 0;
static int curHoles = 0;
static int countHoles(const Board *b);
static float burnPen = 0;   // burnpen=P: P points off a candidate for each line it clears without a tetris
static int curLines = 0;
static float holePenalty(const Board *c) {
  float p = 0;
  if (holePen != 0) { int d = countHoles(c) - curHoles; if (d > 0) p += holePen * d; }
  if (burnPen != 0) { int k = c->linesCleared - curLines; if (k > 0 && k < 4) p += burnPen * k; }
  return p;
}
static int argmaxPen(float *out, Board *cs, int n) {
  if (holePen != 0 || burnPen != 0) for (int i = 0; i < n; i++) if (out[i] > -1.0e29f) out[i] -= holePenalty(&cs[i]);
  return argmaxf(out, n);
}
static int choose(Board *cs, int n) {
  float v[MAXC];
  for (int i = 0; i < n; i++) v[i] = finalScore(&cs[i], 0) - holePenalty(&cs[i]);
  if (look == 0) return argmaxf(v, n);
  int k = look;
  if (margin >= 0) {
    float best = v[0];
    for (int i = 0; i < n; i++) if (v[i] > best) best = v[i];
    int m = 0;
    for (int i = 0; i < n; i++) if (best - v[i] <= (float)margin) m++;
    k = m < k ? m : k;
    moves++;
    if (k == 1) return argmaxf(v, n);
    rootSearched += k;
  }
  int top[MAXC];
  k = topk(v, n, k, top);
  float out[MAXC];
  for (int i = 0; i < n; i++) out[i] = -1.0e30f;
  if (rollN > 0) {
    rolloutValues(cs, k, top, out);
    return argmaxPen(out, cs, n);
  }
  if (endRollLines >= 0 && curLeft <= endRollLines) {
    rollN = endRollN; rollD = 64; rollStrat = endRollN % 49 ? 1 : 2; rollBalance = 1; rollLook = endRollLook;
    rolloutValues(cs, k, top, out);
    rollN = 0; rollLook = 0;
    return argmaxPen(out, cs, n);
  }
  int endgame = endLines >= 0 && curLeft <= endLines;
  if (dangerH >= 0 && curHeight >= dangerH) {
    for (int t = 0; t < k; t++) {
      Board *c = &cs[top[t]];
      int keep = deep; deep = dangerK;
      out[top[t]] = c->finished ? (float)c->score : expectAhead(c, dangerPlies);
      deep = keep;
    }
    return argmaxPen(out, cs, n);
  }
  for (int t = 0; t < k; t++) {
    Board *c = &cs[top[t]];
    if (endgame) {
      int keep = deep; deep = endK;
      out[top[t]] = c->finished ? (float)c->score : expectAhead(c, endPlies);
      deep = keep;
      continue;
    }
    if (plies) {
      out[top[t]] = c->finished ? (float)c->score : expectAhead(c, plies);
      continue;
    }
    if (deep) {
      out[top[t]] = c->finished ? (float)c->score : (float)((double)c->score + (double)lookTarget(c, deep));
      if (blend != 0) out[top[t]] += blend * (v[top[t]] - out[top[t]]);
      continue;
    }
    if (!haveSpatial && !genOut) {
      out[top[t]] = c->finished ? (float)c->score : onePiece(c, NULL, NULL, NULL);
      continue;
    }
    // Spatial / gen: the PR's `choose`, one reply per piece, corrected before the mean.
    Board reply[7]; float sc[7];
    if (c->finished) {
      for (int p = 0; p < 7; p++) { reply[p] = *c; sc[p] = (float)c->score; }
    } else {
      onePiece(c, reply, sc, NULL);
    }
    double sum = 0;
    for (int p = 0; p < 7; p++) {
      float d = haveSpatial ? (useFast ? spatialCorrectionFast(&reply[p]) : spatialCorrection(&reply[p])) : 0;
      sum += (double)sc[p] + (double)d;
      if (genOut) {
        float target = sc[p];
        if (!c->finished) {
          Board bs[MAXC]; float tv[MAXC];
          int nb = choices(c, p, bs);
          if (nb > 0) { dualLook(bs, nb, 2, tv); target = tv[argmaxf(tv, nb)]; }
        }
        writeRecord(&reply[p], sc[p], target);
      }
    }
    out[top[t]] = (float)(sum / 7.0);
  }
  return argmaxPen(out, cs, n);
}


// ---------------- training data (gen) ----------------
// deepLook(choices, 3, k2) best estimate for one piece's choices.
static float bestDeep(Board *cs, int n, int k2) {
  float v[MAXC];
  for (int i = 0; i < n; i++) v[i] = finalScore(&cs[i], 0);
  int top[MAXC];
  int k = topk(v, n, 3, top);
  float best = -1.0e30f;
  for (int t = 0; t < k; t++) {
    Board *c = &cs[top[t]];
    float x = c->finished ? (float)c->score : (float)((double)c->score + (double)lookTarget(c, k2));
    if (x > best) best = x;
  }
  return best;
}
// Points still to come from b under the two-piece player (3:2): a three-piece target.
static float lookTarget3(const Board *b) {
  double total = 0;
  Board cs[MAXC];
  for (int p = 0; p < 7; p++) {
    int n = choices(b, p, cs);
    if (n == 0) continue;
    total += (double)bestDeep(cs, n, 2) - (double)b->score;
  }
  return (float)(total / 7.0);
}

// A board's value by rollouts, as points still to come: N sequences of D pieces (the first two enumerated, every later
// depth holding each piece exactly N/7 times), each placed greedily by head 1, then head 1's value of the last board.
static float rolloutTarget(Board *b, int N, int D, uint64_t stream) {
  rollN = N; rollD = D; rollStrat = 2; rollBalance = 1;
  searchRng = 0x9E3779B97F4A7C15ull * stream ^ 0xD1B54A32D192ED03ull;
  int top[1] = {0}; float out[1];
  rolloutValues(b, 1, top, out);
  rollN = 0; rollBalance = 0;
  return out[0] - (float)b->score;
}

#pragma pack(push, 1)
typedef struct {
  uint32_t seed, move;
  uint16_t rows[20];
  int32_t linesCleared, score;
  float v0, v1;   // the network's heads: points still to come
  float t2;       // lookTargets(b, 3): points to come under one-piece lookahead (exact over two pieces)
  float r12, r24; // points to come by rollouts 12 and 24 pieces deep (rolloutTarget)
  float ret;      // points v10 actually went on to score in this game from b
} Record;
#pragma pack(pop)

// One v10 game on `seed`, every non-final board on its path labelled, rollouts of `N` sequences; writes to f.
static void genGame(int seed, int N, FILE *f) {
  Board b; memset(&b, 0, sizeof b); b.linesMax = 130;
  Pieces pc = {(uint32_t)seed};
  Record *rs = malloc(sizeof(Record) * 2600);
  int nrec = 0, positions = 0;
  Board cs[MAXC];
  while (1) {
    positions++;
    if (b.finished || maxHeight(&b) > 15) break;
    if (positions > 1) {
      Record *r = &rs[nrec++];
      memset(r, 0, sizeof *r);
      r->seed = seed; r->move = positions - 1;
      memcpy(r->rows, b.rows, 40);
      r->linesCleared = b.linesCleared; r->score = b.score;
      float v[2]; valueNet(&b, v); r->v0 = v[0]; r->v1 = v[1];
      r->t2 = lookTarget(&b, 3);
      uint64_t stream = (uint64_t)seed * 7919 + (uint64_t)positions * 4;
      r->r12 = rolloutTarget(&b, N, 12, stream + 1);
      r->r24 = rolloutTarget(&b, N, 24, stream + 2);
    }
    int n = choices(&b, nextPiece(&pc), cs);
    if (n == 0) break;
    b = cs[choose(cs, n)];
  }
  for (int i = 0; i < nrec; i++) rs[i].ret = (float)(b.score - rs[i].score);
  fwrite(rs, sizeof(Record), nrec, f);
  free(rs);
  printf("%d %d %d %d %d %d\n", seed, b.score, positions, b.linesCleared, b.tetrises, nrec);
  fflush(stdout);
}


// ---------------- probe: how candidate values compare across searches ----------------
// Plays v10 on `seed`; at every `every`-th move, for the top 3 candidates by head 0, prints one line per candidate:
//   seed move cand score one two r(D=2)x R ... r(D=24)x R
// one: v10's one-piece value; two: the two-piece (3:2) value; then rollouts, N sequences, first 2 pieces exact,
// at depths 2 3 6 12 24, each R times with independent streams.
static const int PROBE_D[] = {2, 3, 6, 12, 24};
static void probeGame(int seed, int every, int N, int R) {
  Board b; memset(&b, 0, sizeof b); b.linesMax = 130;
  Pieces pc = {(uint32_t)seed};
  int positions = 0;
  Board cs[MAXC];
  while (1) {
    positions++;
    if (b.finished || maxHeight(&b) > 15) break;
    int n = choices(&b, nextPiece(&pc), cs);
    if (n == 0) break;
    if (positions % every == 0 && n >= 3) {
      float v[MAXC]; int top[3];
      for (int i = 0; i < n; i++) v[i] = finalScore(&cs[i], 0);
      topk(v, n, 3, top);
      float vals[5][8][3];
      for (int di = 0; di < 5; di++)
        for (int r = 0; r < R; r++) {
          rollN = N; rollD = PROBE_D[di]; rollStrat = 2;
          searchRng = 0x9E3779B97F4A7C15ull * (uint64_t)(seed * 4099 + positions * 131 + r * 7 + di + 1) ^ 0xD1B54A32D192ED03ull;
          float out[MAXC];
          rolloutValues(cs, 3, top, out);
          for (int t = 0; t < 3; t++) vals[di][r][t] = out[top[t]];
        }
      rollN = 0;
      for (int t = 0; t < 3; t++) {
        Board *c = &cs[top[t]];
        float one = c->finished ? (float)c->score : onePiece(c, NULL, NULL, NULL);
        float two = c->finished ? (float)c->score : (float)((double)c->score + (double)lookTarget(c, 2));
        printf("%d %d %d %d %.2f %.2f", seed, positions, t, c->score, one, two);
        for (int di = 0; di < 5; di++) for (int r = 0; r < R; r++) printf(" %.2f", vals[di][r][t]);
        printf("\n");
      }
      fflush(stdout);
    }
    b = cs[choose(cs, n)];
  }
}

static int traceMoves = 0;
static int countHoles(const Board *b) {
  int holes = 0;
  for (int x = 0; x < 10; x++) for (int y = 20 - bitLength(b->cols[x]); y < 20; y++) if (!getCell(b, y, x)) holes++;
  return holes;
}
static int boostFrom = 0, boostFor = 1 << 30, auditMoves = 0;
static void playGame(int seed) {
  Board b; memset(&b, 0, sizeof b); b.linesMax = 130;
  Pieces pc = {(uint32_t)seed};
  searchRng = 0xD1B54A32D192ED03ull ^ ((uint64_t)(uint32_t)seed * 0x9E3779B97F4A7C15ull);
  int positions = 0;
  Board cs[MAXC];
  while (1) {
    positions++;
    if (b.finished || maxHeight(&b) > 15) break;
    if (positions == 2500) { fprintf(stderr, "trap\n"); exit(3); }
    curLeft = linesRemaining(&b); curHeight = maxHeight(&b);
    if (holePen != 0) curHoles = countHoles(&b);
    curLines = b.linesCleared;
    boostNow = boostFrom > 0 && positions >= boostFrom && positions < boostFrom + boostFor;
    if (boostNow && !boostNet.V) curHeight = 99;  // boost=N[,M]: the danger search on every move from position N (for M moves)
    int piece = nextPiece(&pc);
    int n = choices(&b, piece, cs);
    if (n == 0) break;
    Board before = b;
    b = cs[choose(cs, n)];
    if (auditMoves) {  // TS_AUDIT: seed position piece height holes lines-before choices non-clearing best-clear cleared
      int holes = 0, n0 = 0, best = 0;
      for (int x = 0; x < 10; x++) for (int y = 20 - bitLength(before.cols[x]); y < 20; y++) if (!getCell(&before, y, x)) holes++;
      for (int k = 0; k < n; k++) { int c = cs[k].linesCleared - before.linesCleared; if (c == 0) n0++; if (c > best) best = c; }
      // and: holes after the move, placements leaving no more holes than before, the chosen and best root values (head 0)
      // over all placements and over those placements
      int ha = countHoles(&b), nk = 0; float vc = finalScore(&b, 0), va = -1e30f, vk = -1e30f;
      for (int k = 0; k < n; k++) {
        float v = finalScore(&cs[k], 0); if (v > va) va = v;
        if (countHoles(&cs[k]) <= holes) { nk++; if (v > vk) vk = v; }
      }
      fprintf(stderr, "A %d %d %d %d %d %d %d %d %d %d %d %d %.0f %.0f %.0f\n", seed, positions, piece, maxHeight(&before), holes, before.linesCleared,
              n, n0, best, b.linesCleared - before.linesCleared, ha, nk, vc, va, nk ? vk : -1e9f);
    }
    if (traceMoves) {  // TS_TRACE: one line a move to stderr: seed, position, lines, max height, holes, head 0, head 1
      int holes = 0;
      for (int x = 0; x < 10; x++) for (int y = 20 - bitLength(b.cols[x]); y < 20; y++) if (!getCell(&b, y, x)) holes++;
      float v[2]; valueNetFast(&b, v);
      fprintf(stderr, "T %d %d %d %d %d %.0f %.0f\n", seed, positions, b.linesCleared, maxHeight(&b), holes, b.score + v[0], b.score + v[1]);
    }
  }
  printf("%d %d %d %d %d\n", seed, b.score, positions, b.linesCleared, b.tetrises);
  fflush(stdout);
}

#ifndef TS_LIBRARY
int main(int argc, char **argv) {
  initTables();
  traceMoves = getenv("TS_TRACE") != NULL;
  auditMoves = getenv("TS_AUDIT") != NULL;
  if (argc == 6 && !strcmp(argv[1], "label")) {
    // ts label <dual.weights> <compact 200 chars> <linesCleared> <score>: print t2 and t3 for one board
    if (!loadWeights(argv[2], V, 12)) return 1;
    Board b; memset(&b, 0, sizeof b); b.linesMax = 130;
    for (int x = 0; x < 200; x++) if (argv[3][x] == '1') flip(&b, x / 10, x % 10);
    b.linesCleared = atoi(argv[4]); b.score = atoi(argv[5]);
    printf("t2 %.6f t3 %.6f\n", lookTarget(&b, 3), lookTarget3(&b));
    return 0;
  }
  if ((argc == 8 || argc == 9) && !strcmp(argv[1], "probe")) {
    // ts probe <dual.weights> <from> <to> <every> <N> <R> [balance]
    if (!loadWeights(argv[2], V, 12)) return 1;
    if (argc == 9) rollBalance = atoi(argv[8]);
    for (int sd = atoi(argv[3]); sd <= atoi(argv[4]); sd++) probeGame(sd, atoi(argv[5]), atoi(argv[6]), atoi(argv[7]));
    return 0;
  }
  if (argc == 7 && !strcmp(argv[1], "gen")) {
    // ts gen <dual.weights> <seed> <out file> <rollout sequences> <look>: one labelled game, written atomically
    if (!loadWeights(argv[2], V, 12)) return 1;
    look = atoi(argv[6]);
    char tmp[600]; snprintf(tmp, sizeof tmp, "%s.tmp", argv[4]);
    FILE *f = fopen(tmp, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", tmp); return 1; }
    genGame(atoi(argv[3]), atoi(argv[5]), f);
    if (fclose(f) != 0 || rename(tmp, argv[4]) != 0) { fprintf(stderr, "cannot finish %s\n", argv[4]); return 1; }
    return 0;
  }
  if (argc < 5 || strcmp(argv[1], "play")) {
    fprintf(stderr, "usage: ts play <dual.weights> <from> <to> [look=K] [margin=M] [spatial=F] [deep=K2] [gen=DIR]\n");
    return 1;
  }
  if (!loadWeights(argv[2], V, 12)) return 1;
  int from = atoi(argv[3]), to = atoi(argv[4]);
  const char *genDir = NULL;
  for (int i = 5; i < argc; i++) {
    if (!strncmp(argv[i], "look=", 5)) look = atoi(argv[i] + 5);
    else if (!strncmp(argv[i], "margin=", 7)) margin = atoi(argv[i] + 7);
    else if (!strncmp(argv[i], "blend=", 6)) blend = (float)atof(argv[i] + 6);
    else if (!strncmp(argv[i], "danger=", 7)) {
      if (sscanf(argv[i] + 7, "%d,%d,%d", &dangerH, &dangerPlies, &dangerK) != 3 || dangerPlies < 1) { fprintf(stderr, "danger=H,P,K\n"); return 1; }
    }
    else if (!strncmp(argv[i], "endroll=", 8)) {
      if (sscanf(argv[i] + 8, "%d,%d,%d", &endRollLines, &endRollN, &endRollLook) < 2 || endRollN % 7 || endRollN > 4096) { fprintf(stderr, "endroll=L,N[,K] with N a multiple of 7\n"); return 1; }
    }
    else if (!strncmp(argv[i], "deep=", 5)) deep = atoi(argv[i] + 5);
    else if (!strncmp(argv[i], "ply=", 4)) plies = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "end=", 4)) {
      if (sscanf(argv[i] + 4, "%d,%d,%d", &endLines, &endPlies, &endK) != 3 || endPlies < 1) { fprintf(stderr, "end=L,P,K\n"); return 1; }
    }
    else if (!strncmp(argv[i], "boost=", 6)) sscanf(argv[i] + 6, "%d,%d", &boostFrom, &boostFor);
    else if (!strncmp(argv[i], "boostnet=", 9)) {
      boostNet.V = calloc(12, sizeof(Var));
      if (!loadWeights(argv[i] + 9, boostNet.V, 12)) return 1;
    }
    else if (!strncmp(argv[i], "burnpen=", 8)) burnPen = (float)atof(argv[i] + 8);
    else if (!strncmp(argv[i], "holepen=", 8)) holePen = (float)atof(argv[i] + 8);
    else if (!strncmp(argv[i], "ens=", 4)) {
      if (nNets >= MAXNETS) { fprintf(stderr, "at most %d networks\n", MAXNETS); return 1; }
      Var *w = calloc(12, sizeof(Var));
      if (!loadWeights(argv[i] + 4, w, 12)) return 1;
      nets[nNets++].V = w;
    }
    else if (!strncmp(argv[i], "spatial=", 8)) { if (!loadWeights(argv[i] + 8, S, 22)) return 1; haveSpatial = 1; }
    else if (!strncmp(argv[i], "gen=", 4)) genDir = argv[i] + 4;
    else if (!strcmp(argv[i], "fast")) useFast = 1;
    else if (!strcmp(argv[i], "exact")) useFast = 0;
    else if (!strncmp(argv[i], "roll=", 5)) {
      // roll=N,D[,S]: N sequences of D pieces, the first S enumerated (default 1)
      if (sscanf(argv[i] + 5, "%d,%d,%d", &rollN, &rollD, &rollStrat) < 2) { fprintf(stderr, "roll=N,D[,S]\n"); return 1; }
      int m = 1; for (int q = 0; q < rollStrat; q++) m *= 7;
      char *b3 = strchr(argv[i] + 5, 'b'); if (b3) rollBalance = 1;
      if (rollN % m || rollN > 4096 || rollD > 64 || rollD < 1) { fprintf(stderr, "roll: N a multiple of 7^S, at most 4096; D in 1..64\n"); return 1; }
    }
    else { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
  }
  for (int s = from; s <= to; s++) {
    if (genDir) {
      char path[512]; snprintf(path, sizeof path, "%s/%d", genDir, s);
      genOut = fopen(path, "wb");
    }
    playGame(s);
    if (genOut) { fclose(genOut); genOut = NULL; }
  }
  if (margin >= 0 && moves) fprintf(stderr, "root placements searched per move: %f\n", (double)rootSearched / moves);
  return 0;
}
#endif  // TS_LIBRARY
#endif
