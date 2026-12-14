static int selectMoves(const Board *b, int piece, const Hidden *a, Board *out) {
  enum { cap = 3, gap = 99 };
  Move m[MAXC];
  int n = legal(b, piece, m), k = 0, idx[MAXC];
  float v[MAXC];
  for (int i = 0; i < n; i++) {
    float q = v[i] = logit(a, m[i]);
    if (k && (q < v[idx[0]] - gap || (k == cap && q <= v[idx[k - 1]])))
      continue;
    int j = k < cap ? k++ : k - 1;
    while (j && q > v[idx[j - 1]]) {
      idx[j] = idx[j - 1];
      j--;
    }
    idx[j] = i;
  }
  while (k > 1 && v[idx[k - 1]] < v[idx[0]] - gap)
    k--;
  for (int j = 0; j < k; j++) {
    Move t = m[idx[j]];
    out[j] = after(b, t.grid, t.row, t.col);
  }
  return k;
}
static int width;
static float threshold;
static float deepMargin;

static float estimate(const Board *b, int depth) {
  if (b->finished)
    return b->score;
  Hidden a;
  if (depth == 1) {
    Input f;
    features(b, &f);
    encode(&f, &a);
  }
  double sum = 0;
  for (int p = 0; p < 7; p++) {
    Board cs[MAXC];
    int n = depth == 1 ? selectMoves(b, p, &a, cs) : choices(b, p, cs);

    if (!n) {
      sum += b->score;
      continue;
    }
    if (depth == 1) {
      int second;
      int k = rankMoves(cs, n, &second);
      sum += cs[k].score + value(cs + k);
      continue;
    }
    // Rank all legal responses to this draw before observing any further draws.
    int ids[4], m = 0;
    float v[MAXC];
    for (int i = 0; i < n; i++) {
      v[i] = cs[i].score + value(cs + i);
      if (m == width && v[i] <= v[ids[m - 1]])
        continue;
      int j = m < width ? m++ : m - 1;
      while (j && v[i] > v[ids[j - 1]]) {
        ids[j] = ids[j - 1];
        j--;
      }
      ids[j] = i;
    }
    while (m > 1 && v[ids[0]] - v[ids[m - 1]] > threshold)
      m--;

    // Compare whole expectations, never choose a different response per later draw.
    float q = estimate(cs + ids[0], depth - 1), best = q;
    for (int i = 1; i < m; i++) {
      float t = estimate(cs + ids[i], depth - 1);
      if (t > best)
        best = t;
    }

    sum += best;
  }
  return sum / 7;
}
typedef struct {
  float q[MAXC], search[MAXC];
  int level[MAXC];
} Record;
static int decide(Board *cs, int n, float margin, int limit, Record *rec) {
  int ids[3], m = 0;
  float v[MAXC];
  for (int i = 0; i < n; i++) {
    v[i] = cs[i].score + value(cs + i);
    if (rec)
      rec->q[i] = v[i];
    if (m == 3 && v[i] <= v[ids[2]])
      continue;
    int j = m < 3 ? m++ : 2;
    while (j && v[i] > v[ids[j - 1]]) {
      ids[j] = ids[j - 1];
      j--;
    }
    ids[j] = i;
  }
  for (int depth = 1; depth <= limit && m >= 2; depth++) {
    if (depth > 1) {
      if (v[ids[0]] - v[ids[1]] > margin)
        break;
      if (m == 3 && v[ids[0]] - v[ids[2]] > 50)
        m--;
      margin = depth == 2 && deepMargin >= 0 ? deepMargin : margin / 3;
    }

    for (int i = 0; i < m; i++)
      v[ids[i]] = estimate(cs + ids[i], depth);
    if (rec)
      for (int i = 0; i < m; i++) {
        rec->search[ids[i]] = v[ids[i]];
        rec->level[ids[i]] = depth;
      }
    for (int i = 1; i < m; i++) {
      int j = i, k = ids[i];
      while (j && v[k] > v[ids[j - 1]]) {
        ids[j] = ids[j - 1];
        j--;
      }
      ids[j] = k;
    }
  }
  return ids[0];
}
