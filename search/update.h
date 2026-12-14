static void adam(float *x, float *m, float *v, float g, float lr) {
  g /= MBS;
  *m = .9f * (*m) + .1f * g;
  *v = .999f * (*v) + .001f * g * g;
  *x -= lr * (*m) / (sqrtf(*v) + 1e-7f);
}
static float policyGrad(Example *r, Policy *g) {
  Input f;
  Hidden h, dh = {0};
  features(&r->b, &f);
  encode(&f, &h);
  Move m[MAXC];
  int n = legal(&r->b, r->piece, m), total = 0;
  int weights[MAXC] = {0};
  for (int i = 0; i < 3; i++)
    weights[r->idx[i]] += r->mass[i];
  if (n != r->n || n < 1)
    abort();
  float v[MAXC], top = -1e30f, z = 0, loss = 0;
  for (int i = 0; i < n; i++) {
    v[i] = logit(&h, m[i]);
    if (v[i] > top)
      top = v[i];
    total += weights[i];
  }
  if (!total)
    abort();
  for (int i = 0; i < n; i++)
    z += v[i] = expf(v[i] - top);
  for (int i = 0; i < n; i++) {
    float y = (float)weights[i] / total, e = v[i] / z - y;
    loss -= y * logf(v[i] / z + 1e-30f);
    int c = m[i].x, l = X + m[i].o;
    for (int j = 0; j < K; j++) {
      g->w[l][j] += e * h.h[c][j];
      dh.h[c][j] += e * policy.w[l][j];
    }
  }
  for (int c = 0; c < 10; c++) {
    for (int j = 0; j < K; j++)
      dh.h[c][j] *= deriv(h.h[c][j]);
    for (int l = 0; l < X; l++)
      if (f.x[c][l]) {
#pragma omp simd
        for (int j = 0; j < K; j++)
          g->w[l][j] += dh.h[c][j] * f.x[c][l];
      }
  }
  return loss;
}
static void update(int r, int steps, int n) {
  const float lambda = 100;
  s.net = learn.onlineNet;
  build(&s.net, &online);
  Pieces rng = {54321u + 6 + r};
  double loss = 0, mse = 0, pairMse = 0;
  int count = 0;
  for (int t = 0; t < steps; t++) {
    Policy pg = {0};
    Net vg = {0};
    Table dt = {0};
    for (int j = 0; j < MBS; j++) {
      Example *x = replay[(int)(uniform(&rng) * n)];
      loss += policyGrad(x, &pg);
      Cache c;
      float err = forward(&x->b, &s.net, &online, &c) - x->z * .001f;
      mse += err * err;
      back(&x->b, &c, err, &vg, &dt);
      if (x->rival >= 0) {
        Board cs[MAXC];
        if (choices(&x->b, x->piece, cs) != x->n)
          fail("invalid replay");
        Board *winner = cs + x->best, *other = cs + x->rival;
        Cache a, b;
        float va = forward(winner, &s.net, &online, &a);
        float vb = forward(other, &s.net, &online, &b);
        float e = va - vb - .001f * x->diff;
        pairMse += e * e;
        count++;
        back(winner, &a, lambda * e, &vg, &dt);
        back(other, &b, -lambda * e, &vg, &dt);
      }
    }
    kernelGradient(&vg, &dt);
    for (int i = 0; i < X + O; i++)
      for (int j = 0; j < K; j++)
        adam(&policy.w[i][j], &learn.m.w[i][j], &learn.v.w[i][j], pg.w[i][j], .0004f);
#define PARAM(x)                                                                                             \
  {                                                                                                          \
    adam(&s.net.x, &learn.mv.x, &learn.vv.x, vg.x, .0002f);                                                  \
    s.target.x += .02f * (s.net.x - s.target.x);                                                             \
  }
    for (int j = 0; j < H; j++) {
      PARAM(out[j])
      for (int i = 0; i < F; i++)
        PARAM(dense[i][j])
      for (int i = 0; i < 10; i++)
        PARAM(kernel[i][j])
    }
#undef PARAM
    build(&s.net, &online);
    s.iter++;
  }
  learn.p = policy;
  learn.onlineNet = s.net;
  if (!isfinite(mse + pairMse + loss))
    fail("nonfinite training loss");
  saveModel();
  build(&s.target, &slow);
  Board b = {.linesMax = 130};
  printf("%d %d %.4f %.2f %.1f %.2f\n", r + 1, n, loss / (MBS * steps), 1000 * sqrt(mse / (MBS * steps)),
         value(&b), count ? 1000 * sqrt(pairMse / count) : 0);
}
