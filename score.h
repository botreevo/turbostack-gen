// Estimate the frozen greedy policy's return. Never feed this prediction back
// into rankMoves: changing the policy would change the quantity being fitted.
// 129 cleared lines and 15 occupied rows bound nonterminal play at 360 pieces.
enum { Width = 2 * F + 1 + 9, Block = 32 };
typedef struct {
  double x[Width], points;
} Sample;
typedef struct {
  double m[Width][Width + 1];
} Fit;

static Sample observe(const Board *b) {
  Sample a = {.points = b->score};
  X f = features(b);
  double left = f.x[1];
  for (int j = 0; j < F; j++) {
    a.x[j] = f.x[j];
    a.x[F + j] = left * f.x[j];
  }
  a.x[2 * F] = value(f) / 1000.;
  for (int j = 1; j <= 9; j++)
    a.x[2 * F + j] = fmax(0, left - j * .1);
  return a;
}

static double critic[Width];
static double calibratedValue(const Board *b) {
  Sample a = observe(b);
  double v = 0;
  for (int j = 0; j < Width; j++) v += a.x[j] * critic[j];
  return 1000 * v;
}

static void addObservation(Fit *fit, Sample a, double weight) {
  for (int i = 0; i < Width; i++) {
    double w = weight * a.x[i];
    for (int j = 0; j < Width; j++)
      fit->m[i][j] += w * a.x[j];
    fit->m[i][Width] += w * a.points / 1000.;
  }
}

// Normal equations with ridge to handle redundant board features.
static void solve(Fit fit, double *w) {
  for (int i = 0; i < Width; i++)
    fit.m[i][i] += .1;
  for (int i = 0; i < Width; i++) {
    double d = fit.m[i][i];
    for (int j = i; j <= Width; j++)
      fit.m[i][j] /= d;
    for (int k = 0; k < Width; k++)
      if (k != i) {
        double v = fit.m[k][i];
        for (int j = i; j <= Width; j++)
          fit.m[k][j] -= v * fit.m[i][j];
      }
  }
  for (int i = 0; i < Width; i++)
    w[i] = fit.m[i][Width];
}

// Stream full games in bounded batches. Depth zero follows the first placement.
// Finished games contribute their final score at all subsequent depths.
typedef struct {
  double raw, returns, calibrated, actual;
} Summary;
// Training with a null path refreshes the in-memory rollout critic.
static void scoreRun(int first, int count, const char *path, int train) {
  static Sample games[Block][Horizon];
  Sample mean[Horizon] = {0};
  Fit fit = {0};
  double w[2][Width];
  Summary totals[Horizon] = {0};
  if (!train) {
    Net policy;
    FILE *f = fopen(path, "rb");
    if (!f || fread(&policy, sizeof policy, 1, f) != 1 || memcmp(&policy, &s.net, sizeof policy) ||
        fread(w, sizeof w, 1, f) != 1 || fgetc(f) != EOF || fclose(f))
      fail("missing or mismatched score model");
  }
  for (int start = 0; start < count; start += Block) {
    int n = count - start < Block ? count - start : Block;
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n; i++) {
      Pieces p = {first + start + i};
      Board b = {.linesMax = 130};
      for (int d = 0; d < Horizon; d++) {
        if (!b.finished)
          advance(&b, nextPiece(&p));
        games[i][d] = observe(&b);
      }
    }
    for (int i = 0; i < n; i++) {
      double final = games[i][Horizon - 1].points;
      for (int d = 0; d < Horizon; d += train ? 4 : 1) {
        Sample a = games[i][d];
        if (train) {
          a.points = final - a.points;
          addObservation(&fit, a, 1);
          for (int j = 0; j < Width; j++)
            mean[d].x[j] += a.x[j] / count;
          mean[d].points += a.points / count;
        } else {
          Summary *t = &totals[d];
          t->actual += final;
          t->raw += a.points + 1000 * a.x[2 * F];
          t->returns += a.points;
          t->calibrated += a.points;
          for (int j = 0; j < Width; j++) {
            t->returns += 1000 * w[0][j] * a.x[j];
            t->calibrated += 1000 * w[1][j] * a.x[j];
          }
        }
      }
    }
  }
  if (train) {
    solve(fit, w[0]);
    // Penalize drift in the *mean* predicted final score from the opening.
    // Individual paths should still respond to new information.
    for (int d = 8; d < Horizon; d += 8) {
      Sample delta = mean[d];
      delta.points -= mean[0].points;
      for (int j = 0; j < Width; j++)
        delta.x[j] -= mean[0].x[j];
      addObservation(&fit, delta, 10. * count);
    }
    solve(fit, w[1]);
    if (!path) {
      memcpy(critic, w[1], sizeof critic);
      return;
    }
    FILE *f = fopen(path, "wbx");
    if (!f || fwrite(&s.net, sizeof s.net, 1, f) != 1 || fwrite(w, sizeof w, 1, f) != 1 || fclose(f))
      fail("cannot create score model");
  } else {
    puts("depth raw returns calibrated actual");
    for (int d = 0; d < Horizon; d++) {
      Summary t = totals[d];
      printf("%d %.3f %.3f %.3f %.3f\n", d, t.raw / count, t.returns / count, t.calibrated / count,
             t.actual / count);
    }
  }
}
