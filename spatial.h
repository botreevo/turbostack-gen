// Included by cnn.c for the V10-sized, single-head experiment.
// Visit each scalar for Adam and EMA, including the bias rows.
#define MATRIX_PARAMS(op, field, n, m) \
  for (int i = 0; i <= (n); i++) \
    for (int j = 0; j < (m); j++) op(field[i][j])
#define SPATIAL_PARAMS(op) do { \
  MATRIX_PARAMS(op, kernel, Bits, H); \
  MATRIX_PARAMS(op, rows, 10*H, R); \
  MATRIX_PARAMS(op, cols, 18*H, H); \
  MATRIX_PARAMS(op, dense, F, D); \
  MATRIX_PARAMS(op, residual, D, D); \
  for (int i = 0; i <= D; i++) op(out[i]); \
} while (0)

static void initSpatial(Net *net, Pieces *rng) {
  // Uniform fan-in scaling. Biases and the scalar readout start at zero.
  memset(net, 0, sizeof *net);
#define INIT(field,n,m) do { \
  double scale = sqrt(6.0 / (n)); \
  for (int i = 0; i < (n); i++) \
    for (int j = 0; j < (m); j++) \
      net->field[i][j] = scale * (uniform(rng) - .5); \
} while (0)
  INIT(kernel, Bits, H);
  INIT(rows, 10*H, R);
  INIT(cols, 18*H, H);
  INIT(dense, F, D);
  INIT(residual, D, D);
#undef INIT
}

// Index the shared table with V10's valid 4x3 window, including walls and floor.
static inline int window(const Board *b, int y, int x) {
  return patch(row(b,y), row(b,y+1), row(b,y+2), x) | (((row(b,y+3) >> x) & 7) << 9);
}

static inline void project(int n, int m, const float w[][m], const float *x, float *restrict z) {
  memcpy(z, w[n], m * sizeof(float));
  for (int i = 0; i < n; i++) {
#pragma omp simd
    for (int j = 0; j < m; j++)
      z[j] += x[i] * w[i][j];
  }
  for (int j = 0; j < m; j++)
    z[j] = act(z[j]);
}

static float forward(const Board *b, const Net *net, const Table *table, Cache *c) {
  if (b->finished) return 0;
  float columns[10][18*H];
  for (int y = 0; y < 18; y++) {
    float cells[10*H];
    for (int x = 0; x < 10; x++) {
      const float *a = table->t[window(b,y,x)];
      memcpy(cells + x*H, a, H*sizeof(float));
      memcpy(columns[x] + y*H, a, H*sizeof(float));
    }
    project(10*H, R, net->rows, cells, c->x + y*R);
  }
  for (int x = 0; x < 10; x++)
    project(18*H, H, net->cols, columns[x], c->x + 18*R + x*H);
  int left = linesRemaining(b);
  memcpy(c->x + Spatial, basis[left], sizeof basis[left]);
  c->x[F-1] = left / 130.f;
  project(F, D, net->dense, c->x, c->h);
  project(D, D, net->residual, c->h, c->branch);
  float v = net->out[D];
#pragma omp simd reduction(+ : v)
  for (int j = 0; j < D; j++)
    v += (c->h[j] + c->branch[j]) * net->out[j];
  return v;
}

// Accumulate the outer product and propagate the input derivative.
static inline float pull(int m, const float *w, float *g, float input, const float *dz) {
  float d = 0;
#pragma omp simd reduction(+ : d)
  for (int j = 0; j < m; j++) {
    g[j] += input * dz[j];
    d += w[j] * dz[j];
  }
  return d;
}

static void back(const Board *b, Cache *c, float e, Net *g, Table *dt) {
  if (b->finished) return;
  float db[D], dh[D], dx[Spatial];
  g->out[D] += e;
  for (int j = 0; j < D; j++) {
    g->out[j] += e * (c->h[j] + c->branch[j]);
    db[j] = e * s.net.out[j] * deriv(c->branch[j]);
    g->residual[D][j] += db[j];
  }
  for (int j = 0; j < D; j++) {
    float d = pull(D, s.net.residual[j], g->residual[j], c->h[j], db);
    dh[j] = (d + e * s.net.out[j]) * deriv(c->h[j]);
    g->dense[F][j] += dh[j];
  }
  for (int i = 0; i < F; i++) {
    float d = pull(D, s.net.dense[i], g->dense[i], c->x[i], dh);
    if (i < Spatial) dx[i] = d * deriv(c->x[i]);
  }
  for (int i = 0; i < 18*R; i++) g->rows[10*H][i%R] += dx[i];
  for (int i = 0; i < 10*H; i++) g->cols[18*H][i%H] += dx[18*R+i];
  for (int y = 0; y < 18; y++)
    for (int x = 0; x < 10; x++) {
      int p = window(b,y,x);
      for (int k = 0; k < H; k++) {
        int i = x*H+k, j = y*H+k;
        float a = online.t[p][k];
        dt->t[p][k] += pull(R, s.net.rows[i], g->rows[i], a, dx+y*R)
                      + pull(H, s.net.cols[j], g->cols[j], a, dx+18*R+x*H);
      }
    }
}
