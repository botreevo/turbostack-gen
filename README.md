# turbostack-gen

A native C player for [turbostack's wac port](https://github.com/voltrevo/turbostack/tree/wac) (`ts.c`), and a loop
that uses it to label training positions with deeper search than the network was trained on (`run.sh`).

The port plays in wac at about 170 ms a move. This plays the same games about 50 times faster on one core. On seeds
1–200 it plays every game exactly as the port does: v10 with one piece of lookahead, and the spatial CNN of
[voltrevo/turbostack#4](https://github.com/voltrevo/turbostack/pull/4).

```sh
./check.sh                                                   # build, and check seeds 1-3 against the port
./ts play weights/v10.weights 1 200                          # v10, one piece ahead: seed score positions lines tetrises
./ts play weights/v10.weights 1 200 spatial=spatial.weights  # with #4's correction
./ts play weights/v10.weights 1 200 deep=2                   # two pieces ahead (deepLook 3:2)
./ts play weights/v10.weights 1 200 ply=3                    # three pieces ahead, expectimax (below)
./ts play weights/v10.weights 1 200 roll=49,6,2b             # stochastic search: 49 rollouts 6 pieces deep
TS=./ts WEIGHTS=weights/v10.weights DATA=out ./run.sh        # generate forever into out/
```

`weights/v10.weights` is `models/self-taught-dual.weights` from the port's `wac` branch at `d6365e9`.

## How it's fast

The game and search are a straight translation. The networks are where the time goes, and the vector code
(the default) restructures them: the first convolution reads from tables, because its input is all 0s and 1s, and
the rest are broadcast-and-multiply-add over contiguous output channels, with accumulators blocked to fit the CPU's
registers. It's written with GCC's portable vector types, so it builds for AVX-512 or AVX2. It sums in a different
order from the port, and `exact` keeps the port's order. On seeds 1–200 the two play identical games.

## The data

`run.sh` plays v10 games on fresh seeds (from 1,000,000) and labels every position on each game's path, i.e. every
board v10 chose apart from the last. One file per game, `games/<seed / 1000>/<seed>.bin`: packed little-endian
records of 80 bytes, one per position.

| Field | Type | |
|---|---|---|
| seed, move | u32, u32 | the game, and which move made this board (1 = the first) |
| rows | 20 × u16 | row 0 at the top; column j is bit 9 − j |
| lines cleared, score | i32, i32 | so far; a game is 130 lines |
| v0, v1 | f32, f32 | v10's two outputs: points still to come, greedy and with lookahead |
| t2 | f32 | points still to come under one-piece lookahead, exact over the next two pieces: `lookTargets(b, 3)`, head 1's training target |
| r12, r24 | f32, f32 | points still to come by rollouts 12 and 24 pieces deep (below) |
| ret | f32 | what v10 actually went on to score from here in this game |

The rollout targets look much further ahead than `t2` at a similar cost, at the price of sampling noise: `ROLL_N`
sequences (default 49), the first two pieces enumerated exactly and every later depth holding each piece exactly
`ROLL_N / 7` times in a random order. Each piece is placed greedily by head 1, and a sequence is worth the points it
collects plus head 1's value of its last board (or nothing more, if the game ends). v10's network undervalues the
future by up to ~9,000 points at the start of a game, and `t2` inherits nearly all of that, because it values boards
with the same network two pieces down; the deeper targets and `ret` see past it.

```python
import numpy as np
record = np.dtype([("seed", "<u4"), ("move", "<u4"), ("rows", "<u2", 20), ("lines", "<i4"), ("score", "<i4"),
                   ("v0", "<f4"), ("v1", "<f4"), ("t2", "<f4"), ("r12", "<f4"), ("r24", "<f4"), ("ret", "<f4")])
positions = np.fromfile("games/1000/1000000.bin", record)
```

`ts label` prints one board's two- and three-piece targets. On three boards they agree with the port's `lookTargets`
and `deepLook` to the last printed digit.

## Paired rollout experiment

`learn.c` trains a small greedy player from empty boards, random hidden weights and zero initial predictions.
It shares the native rules and piece generator with ts.c. It needs neither the v10 weights nor a labelled dataset.

```sh
gcc -O3 -march=native -fopenmp learn.c -lm -o learn
export OMP_NUM_THREADS=4
./check-learn.sh
./learn new run.ckpt 120 1 8 1       # stop at update 120, seed 1, depth 8, one stream per pair
./learn resume run.ckpt 220          # absolute update number
./learn eval run.ckpt 1 1000         # first game seed and count
```

Output columns are update, mean score, mean lines, mean tetrises and fraction reaching 130 lines.
Training reports seeds 1001–1100 every five updates and at the start and end. Set LEARN_TRACE=1
for the selected step and selection score on stderr. Each update atomically replaces the checkpoint,
including Adam moments, active boards and random streams. Use trusted local files with the same build,
one writer per path. Copy the file at milestones to retain older models. An interrupted update can be
repeated from the last checkpoint. Different CPU vector widths can change the training trajectory.

### One update

1. Advance 128 ongoing games by 16 decisions each. Compare the greedy placement with the runner-up or a
   random alternative, equally often in expectation. Play the alternative 4% of the time.
2. For each pair draw a shared future piece sequence. Play both continuations greedily with the frozen
   network. A target is the points collected after the root placement plus the predicted value at the
   horizon, zero continuation at game end. Average over streams if using more than one. Immediate
   placement points are added explicitly at decision time and cancel from the prediction error.
3. Fit four passes over this batch. For residuals u and v in thousands of points the loss is
   (u − v)² + 0.05(u² + v²). The network is a 32-unit leaky ReLU layer and a linear output over
   hand-designed board features. The feature set is a substantial prior. No survival reward, artificial
   starting boards, staged curriculum or pretrained policy is used.
4. Compare the full update, halfway weights and unchanged weights on the same 48 new games. Continue
   with the highest mean, preferring smaller steps on ties. Optimizer moments and games always advance.
   This is noisy selection, so the independent monitoring score can still drop.

For a longer experiment, run separate seeds and compare the same fixed milestones. Use the same depth
and sample count throughout each run. Reserve fresh seeds for final evaluation. Greedy score is the
metric here, so compare against other greedy players. The trainer does not change the generator service.

### Fixed-policy score calibration

The training network ranks moves. Its raw output can systematically understate or overstate expected
score. At a checkpoint, freeze that player and fit a separate predictor for the score it will achieve.

```sh
./learn calibrate run.ckpt run.score 2000000 4000
./learn depth run.ckpt run.score 50001 2000 > depth.txt
```

Both take a first seed and game count. Keep the two game sets disjoint. Use a new score filename each
time. The local, same-build model is bound to the exact policy weights. Refit after policy changes.
Calibration plays extra games only at requested checkpoints. It leaves the trainer, its rollout
bootstrap and move selection untouched.

The two ridge regressions predict remaining points using board features, the player's raw value,
interactions with lines remaining and a piecewise linear function of lines remaining. Both fit actual
returns every fourth placement, starting at move one. The second adds a penalty every eight pieces
on the squared difference between the mean predicted final score then and at move one. This tests
consistency in expectation without forcing individual games to ignore good or bad draws.

Each output row reports depth after move one, then mean predicted final score using the raw player,
returns alone, and returns with the consistency penalty, followed by the actual mean. Finished games
stay in the average with their actual score. This diagnostic measures marginal bias under one policy.
It cannot establish calibration for every starting board or for a different search policy.

At update 220 with seeds 1 and 2, depth 8 and one sequence per pair, the commands above gave these
RMS errors of depth-wise means over depths 0–383, in points. These are not individual game errors.

| Training seed | Raw | Returns | Returns + consistency |
|---|---:|---:|---:|
| 1 | 1,969 | 77 | 70 |
| 2 | 1,853 | 61 | 58 |

### Training against completed games

Set LEARN_OBJECTIVE for each new or resume command. It is deliberately separate from the checkpoint
so different objectives can start with identical weights, optimizer moments, games and random streams.
Omitting it selects the original paired objective.

* `paired` uses the playing network for move ranking and rollout endpoints.
* `single` adds supervised returns to the same scalar. Each update plays 64 complete greedy games
  before fitting. Each minibatch takes one position per game, cycling through 32 stages. With paired
  rollout errors u and v and completed-game error e, the loss is
  (u − v)² + 0.05(u² + v² + e²). All three errors are in thousands of points.
* `dual` plays the same 64 game seeds, fits the depth-regularized regression described above from scratch
  and uses it at rollout endpoints only. The neural network still plays the games. The critic is rebuilt
  every update and needs no checkpoint. Its small training set makes it noisier than the 4,000-game fit.

For a controlled continuation from update 220, copy the same checkpoint three times in a fresh directory.

```sh
for mode in paired single dual; do
  cp run.ckpt "$mode.ckpt"
  LEARN_OBJECTIVE=$mode ./learn resume "$mode.ckpt" 260
  ./learn eval "$mode.ckpt" 50001 1000
done
```

The training modes share the same 48-game step selection rule. It rewards gameplay only. The two
experimental modes incur extra compute and use disjoint seeds for completed returns and step selection.
To inspect the final dual critic, run calibrate with first seed 1100000000 + 64 times the final update
and count 64. This is the critic that would be used in the next update. Compare the calibrated column
of depth for that critic and the raw column for the neural network.

## Continuous raw-board CNN

The separate `cnn.c` experiment trains one scalar from random hidden weights and a zero readout.
The only inputs are occupancy and the fraction of lines remaining. Games start empty. Each update is
accepted unconditionally. There is no external data, artificial reward, model selection or training schedule.

```sh
gcc -O3 -march=native -fopenmp cnn.c -lm -o cnn
export OMP_NUM_THREADS=4
./check-cnn.sh
./cnn new seed1.ckpt 150 1 16 1   # stop at update 150, seed 1, mean depth 16, one stream per pair
./cnn resume seed1.ckpt 400
CNN_DEPTH=1 ./cnn eval seed1.ckpt 50001 1000 2>depth.txt
```

Each row gives update, mean score, lines, tetrises, completion fraction, fraction ending at exactly
125 lines, opening bias and RMS error across depth means. The last two are points. Positive bias
means overprediction. `CNN_DEPTH` adds update, depth after move one, predicted final score and
actual score to stderr, all averaged across the same games including those already finished.
By default evaluation uses greedy play with online estimates. Training monitors games 1001–1050.
Checkpoints include both weight sets, Adam moments, active boards and RNG states. Use local trusted
files and the same build. These checkpoints are specific to the CNN. Copy them before resuming
if you want to retain earlier versions.

### Implementation

* Sixteen learned 3×3 filters run over the board with solid wall and floor padding. Cache the 512
  binary patch responses and accumulate gradients by patch. Pool each channel over four bands of
  five rows, concatenate remaining lines, then use a 16-unit dense layer and scalar readout.
  Both hidden layers use leaky ReLU. Pooling discards the locations of patterns within each band.
* Advance 64 persistent games by eight decisions each. Pair the best move with the runner-up or
  a uniform alternative with equal probability. Take the alternative 4% of the time.
* Each sample uses one shared piece stream and a shared geometric horizon on 1, 2, … with stop
  probability 1/mean. The 384-piece cap exceeds the longest possible game. Both continuations use
  the selected player (online by default). The target is points earned after placement plus the moving-average network
  at the horizon, with zero future value at termination.
* As in paired training, fit (u − v)² + 0.05(u² + v²) for the two prediction errors in thousands of
  points. Use three passes over 512 pairs in batches of 64. After fitting, move the target weights
  10% toward the online weights. Only the online weights are optimized directly.

An update here uses a quarter as many pairs as the earlier feature model. Matching update numbers
between these experiments does not match compute or training volume.

### CNN loss comparison

Use `CNN_LOSS` on **both** new and resume. The option is per invocation and is not stored in
the checkpoint. Keep the same seed, mean depth and sample count when comparing objectives.
Every mode generates the same kinds of pairs and bootstraps with the moving-average network.
Here u and v are the two errors against those rollout targets, in thousands of points.

| CNN_LOSS | Loss | Weight on half-difference vs mean error |
|---|---|---:|
| paired (default) | (u − v)² + 0.05(u² + v²) | 41 to 1 |
| equal | (u − v)² + (u² + v²) | 3 to 1 |
| absolute | u² + v² | 1 to 1 |

The last column follows by substituting u = m + d and v = m − d. Absolute here means fitting
the individual values with squared error. No mode uses supervised returns from completed games.

```sh
export OMP_NUM_THREADS=2
for mode in paired equal absolute; do
  for seed in 1 2; do
    run=$mode$seed
    CNN_LOSS=$mode ./cnn new "$run.ckpt" 600 "$seed" 16 1 > "$run.log"
    CNN_GAMES="$run.games" CNN_DEPTH=1 ./cnn eval "$run.ckpt" 50001 1000 2>"$run.depth"
  done
done
```

For eval, CNN_GAMES names a new file with one space-separated record per game in seed order.
Columns are seed, score, lines, tetrises, reached 129 with play continuing (0/1), number of
decisions at 129 where a clear was available, how often it was declined, predicted remaining
points on first reaching 129 and actual points thereafter. The last two are zero placeholders
when the flag is zero. Compare each game's prediction just once. A player that stays at 129
for a long time should not dominate the mean. Waiting for a larger clear can be rational.
A prediction above 1,200 at 129 is impossible under these rules.

### Smooth remaining-line inputs

Compile with `-DCNN_RBF` to add 14 overlapping Gaussian radial basis functions to the scalar
lines-remaining input. For L lines left, set z = 13 log(1 + L) / log(131). Input j is
exp(−(z − j)² / 2) for j = 0 through 13. Log spacing gives more resolution near the end.
The basis is tabulated once for all legal line counts. No output bound or reward shaping is used.
The additional 224 connections start at zero, so the 1,232 shared parameters have the same
initialization as the original model. The resulting 1,456-parameter network has a distinct
checkpoint format. Use the matching executable to resume or evaluate.

```sh
gcc -O3 -march=native -fopenmp -DCNN_RBF cnn.c -lm -o cnn-rbf
export OMP_NUM_THREADS=2 CNN_LOSS=absolute
./cnn-rbf new smooth.ckpt 600 1 16 1
CNN_GAMES=smooth.games CNN_DEPTH=1 ./cnn-rbf eval smooth.ckpt 50001 1000 2>smooth.depth
```

Repeat with training seed 2 and different filenames. For the control, omit the compile-time flag
and keep CNN_LOSS=absolute. The comparison changes both the input encoding and parameter count.

### V10-sized single-head spatial experiment

`CNN_SPATIAL` enables the smooth inputs automatically. The 51,833 parameters are
trained from scratch. No V10 weights, labels or game files enter training.

```sh
gcc -O3 -march=native -fopenmp -DCNN_SPATIAL cnn.c -lm -o cnn-spatial
export OMP_NUM_THREADS=2 CNN_LOSS=absolute
./cnn-spatial new spatial1.ckpt 500 1 16 1
CNN_DEPTH=1 CNN_GAMES=spatial1.games ./cnn-spatial eval spatial1.ckpt 50001 1000 2>spatial1.depth
./cnn-spatial resume spatial1.ckpt 1000
```

Use separate paths for seed 2. For comparison to smooth-v1, evaluate every 500
updates through 10,000 on the same games. Compare with V10 using
`./ts play weights/v10.weights 50001 51000 look=0`. The experiment matches updates
and rollout sampling. Expect substantially more CPU time per update.

Like V10, apply 16 valid 4×3 filters to the board with walls and floor. Look up
the 4,096 possible binary windows per weight snapshot. Each of the 18 rows
projects to 24 features and each of the 10 columns to 16, sharing weights
within each axis. Concatenate 592 spatial and 15 remaining-line features,
then apply a 64-unit hidden layer, a 64-unit residual layer and a scalar
readout. Hidden activations retain the small trainer's leaky slope of 0.05.
Hidden weights start uniformly in ±sqrt(1.5 / fan-in). Biases and readout
start at zero. The rollout, loss, optimizer and EMA code is shared.

Run `./check-spatial.sh` for gradient, restart and checkpoint compatibility
checks. The new checkpoint format is separate from both smaller models.

### EMA self-play

Set `CNN_PLAYER=ema` on **new and resume** to use the moving-average network
for actor move rankings, rollout moves and training monitor games. The 4%
exploration rule, paired alternatives and rollout endpoints are unchanged.
Adam always trains the online weights. The same 10% EMA update follows each
training round. The default `CNN_PLAYER=online` reproduces the original setup.
Like CNN_LOSS, the player selection is per invocation and is not saved in the
checkpoint. Both sets of weights are already present in existing checkpoints.

```sh
export OMP_NUM_THREADS=2 CNN_LOSS=absolute CNN_PLAYER=ema
./cnn-spatial new ema1.ckpt 500 1 16 1
for player in ema online; do
  CNN_PLAYER=$player CNN_GAMES=$player.games CNN_DEPTH=1 \
    ./cnn-spatial eval ema1.ckpt 50001 1000 >$player.summary 2>$player.depth
done
./cnn-spatial resume ema1.ckpt 1000
```

Evaluation uses the selected weights both for greedy play and for score
predictions. Compare EMA against the earlier run's EMA at matched updates
to isolate the change in training policy. Compare online against EMA within
one checkpoint to measure the effect of weight averaging at inference.

## AlphaZero-style self-play

`az.c` is expert iteration for V10's network: play games with the player's own search, train the network toward
what the search decided and what the games scored, and repeat. It keeps V10's shape, so `ts play` uses any checkpoint
it writes. The forward pass is `valueNetFast`'s, with conv1 from tables and GCC vector types. The backward pass is
written the same way, with transposed weights, so it also builds for AVX-512 or AVX2. `az check` compares the forward
pass with `ts`'s and the gradient with central differences.

```sh
gcc -O3 -march=native -fopenmp az.c -lm -o az
./az check weights/v10.weights
./az new run weights/v10.weights   # start from v10 (or any V10-shaped checkpoint)
./az run run 20                    # until 20 generations are done; resumable
./ts play run/gen-0010.weights 1 200
```

### One generation

1. **Self-play.** 400 games (seeds from 10,000,000) with `ts`'s default player: the top 3 placements by head 0,
   each valued by one-piece expectimax with head 1. 3% of moves play the search's runner-up. At each move the
   trainer keeps the placement played, the two other placements the search valued, and one random placement, which
   it values the same way.
2. **Targets.** The played placement's target is the λ-return of the search's values (λ 0.95). It is cut at an
   exploratory move. Each other placement gets the same target, shifted by the search's difference between it and the
   one played. The differences come from the search alone, so the luck of the game cancels.
3. **Loss**, per move, for both heads, in thousands of points: `Σ ((y_j − y_0) − (t_j − t_0))² + 0.01 Σ (y_j − t_j)²`.
   The first term carries the move choice and plays the role of AlphaZero's policy target. The second sets the level
   from what was actually scored, which is AlphaZero's value target. Adam, lr 1e-4, batches of 128 moves, two passes'
   worth of the new moves, drawn from the last four generations.
4. **Monitor.** 200 games on seeds 100001–100200 with the same player, then save `gen-N.weights`.

`AZ_*` variables change these settings, and the run prints them at the start.

| Variable | Default | Meaning |
|---|---|---|
| `AZ_GAMES` | 400 | self-play games per generation |
| `AZ_EPOCHS` | 2 | training on this many passes' worth of the new moves |
| `AZ_KEEP` | 4 | generations in the replay buffer |
| `AZ_LAMBDA` | 0.95 | λ of the played placement's return (1: the game's actual result) |
| `AZ_RANK`, `AZ_LEVEL` | 1, 0.01 | the loss's two weights |
| `AZ_EXPLORE` | 0.03 | moves that play the runner-up |
| `AZ_RANDOM` | 1 | random placements valued per move |
| `AZ_DEEP` | 0 | moves searched, and played, by a stronger teacher |
| `AZ_TEACH` | two-piece | that teacher: unset for `deep=2`, or `N,D` for paired rollouts like `roll=N,D,2b` |
| `AZ_SHALLOW` | 1 | weight on the first term for moves the stronger teacher didn't search |
| `AZ_LR`, `AZ_BATCH` | 1e-4, 128 | Adam's step and moves per batch |
| `AZ_LOOK` | 3 | placements searched |

One generation takes about 4 minutes on 4 cores. Self-play takes most of it.

### Results

No version reached 30,000. Run from v10 with the defaults, generation 10 scored, on seeds 1–200 with the
unmodified `ts play`:

| Network | One piece ahead (default) | Two pieces ahead (`deep=2`) |
|---|---:|---:|
| v10 | 28,590 ± 264 | 29,008 ± 292 |
| `az` generation 10 | 28,724 ± 286 | 29,240 ± 321 |

The gains over v10 are +134 ± 338 and +233 ± 348 (paired, one standard error): within the noise. Generations 5, 7
and 8 scored 28,500, 28,421 and 28,204 on the same seeds. On the monitor seeds (v10: 28,026) generations 1–10 scored between 28,126 and
28,967, with no trend after generation 5. The first term's held-out error fell from 0.0151 to
about 0.010 (≈100 points RMS), then flattened.

Variants that did worse:

- **The game's result as every board's target** (λ 1, squared error per board, siblings shifted by the search,
  lr 3e-5) fell from 27,585 to 26,257 on the monitor seeds in four generations. The noise in a game's result is
  about 1,700 points. The differences that choose a move are about 100.
- **Without the siblings**, a stress test of 40 passes over 40 games' played boards collapsed to 445 points. Nothing
  tells the network that placements it never plays are bad. With the siblings, 10 passes kept 3,303.
- **A two-piece teacher on 12% of moves** (`AZ_DEEP=0.12 AZ_SHALLOW=0.3`, continuing from generation 10) stayed at
  28,000–28,400 on the monitor seeds for five generations.
- **The two-piece search playing and teaching every move** (`AZ_DEEP=1`, 100 games a generation, about 11 minutes
  each, continuing from generation 10) scored 27,663, 27,772, 28,491 and 28,244 on the monitor seeds in four
  generations. Generation 10 itself scored 28,568. The held-out error against that teacher stayed at about 0.021.

**Is the network too small?** `az fit` checks offline. It trains on generations 7–9 of the run above (1.5M
boards) and measures the first term's error on generation 10's self-play, which it never trains on. Builds with
`-DHID=128` or `256` first widen v10's two dense layers by splitting each unit, so they start out computing what v10
does (within 3 points). All start from v10 and use the same batches.

| Dense width | Parameters | Held out, 12,000 steps | Held out, 48,000 steps | Training, 48,000 steps | Minutes |
|---:|---:|---:|---:|---:|---:|
| 64 (v10) | 51,152 | 0.0119 | 0.0098 | 0.0074 | 4 |
| 128 | | 0.0116 | | | |
| 256 | 227,600 | 0.0116 | 0.0096 | 0.0070 | 16 |

Width buys 2%. Both sizes keep improving on their training boards while the held-out error stays flat, so the
network stops generalising before it runs out of capacity in these layers. More boards or better inputs would be
the next things to try, not wider layers. The convolution's 16 channels are untested.

**Is it short of data?** The same check with more positions: 12.6M from 10,000 games of v10's own search
(`AZ_EPOCHS=0`, so the network doesn't change), with the last 2.5M held out. All three fits start from v10 at
width 64 and run 96,000 steps. The held-out error at the start (v10 itself) is 0.0153.

| Training positions | Held out | Training |
|---:|---:|---:|
| 1.5M | 0.0102 | 0.0069 |
| 5M | 0.0095 | 0.0083 |
| 10M | 0.0095 | 0.0088 |

More data buys 7%, all of it by 5M. That held-out error is about where the main run's networks were, and they played
no better than v10. So I don't expect this one to either, and didn't spend a self-play run finding out. Lowering the
error against one-piece search seems to have little to do with playing strength past this point.

**Is it short of inputs?** Building az with `-DNFEAT=14` appends hand-made board features to the dense layer's
input: a one-hot well column (the lowest, rightmost on ties), well depth, rows ready to clear (nine cells full, the
tenth open from above), holes and maximum height. Their weights start at zero, so the fit starts exactly at v10.
On the same 5M positions and 96,000 steps it reaches 0.00925 held out, against 0.00954 without them. That's 3%,
and it was ahead at every checkpoint, but it's the same size as the gains from width and data. The convolutions
already find most of what these features say. The player doesn't read them, so this is a probe only.

Rollout search makes a poor teacher here. As a player on seeds 1–40, where v10 scores 29,361 one piece ahead and
29,889 two pieces ahead, `roll=49,6,2b` scores 29,272 and `roll=49,12,2b` 26,627. A greedy head-1 rollout plays
much worse than the search it's meant to judge.

Most of v10's 30 incomplete games on seeds 1–200 end at 123–129 lines, gambling on one last tetris, so they lose
little. The gap to 30,000 is the tetris rate: games that reach 130 lines average 22.6 tetrises, and 30,000 needs
about 24.

## More search instead of more training

With no limit on time per move, more search is the most direct lever. v10, on seeds 1–200, with the unmodified
`ts play` (the paired column is against `deep=2` on the same seeds):

| Search | Score | vs `deep=2` | Core time a game |
|---|---:|---:|---:|
| one piece ahead (default) | 28,590 ± 264 | −418 ± 326 | 1 s |
| `deep=2`: two pieces ahead, 2 replies per piece searched | 29,008 ± 292 | | 15 s |
| `deep=4`: the same with 4 | **29,531 ± 235** | **+523 ± 253** | 30 s |
| `deep=8` | 29,517 ± 236 | +510 ± 267 | about 2.5 min |

`deep=8` makes nearly the same moves as `deep=4` (−13 ± 77 between them, paired). The best setting is
`look=3 deep=4`: 941 points above v10's standard player, 469 short of 30,000. Its completed games average 23.5
tetrises.

Settings that did no better:

- **A wider root.** `look=5 deep=2` scored 29,228 on seeds 1–40 and `look=8 deep=4` scored 28,667, where
  `deep=2` scores 29,889. More root candidates give the search more chances to pick one head 1 overvalues.
- **Three pieces ahead.** `ply=3` scored 30,687 on seeds 1–40 (+798 ± 650 over `deep=2`). Over the first 79 seeds
  it scored 29,419: −373 ± 534 against `deep=2` and −616 ± 519 against `deep=4` on the same seeds. I stopped it
  there, at about 4 core-minutes a game. The shortlist of 2 by head 0 at each piece may be what holds it back.

## Small-network search teachers

Compare two teachers with the same policy and value initialization. Both run 500 more
rounds of 128 games. The two-piece teacher extends the best three greedy moves one
draw, then searches another draw when the top two are within 175 points. Drop the
third move if it trails by more than 50 at extension. The three-piece teacher also
extends to a third draw within 27 points. Intermediate play is greedy, with the
policy shortlisting three placements at the last draw. Average uniformly over seven
possible pieces without looking ahead at the actual sequence.

Build on x86-64 Linux with GCC and run each command in a separate terminal, once
per data directory. Run `./check-search.sh` for a short restart test.

```sh
gcc -O3 -march=native -fopenmp search/main.c -lm -o /tmp/search-train
root=$PWD
export PATH="/tmp:$PATH" OMP_NUM_THREADS=2
mkdir -p depth2 depth3
(cd depth2 && "$root/search/run.sh" 2 "$root/weights/search-v1.bin")
(cd depth3 && "$root/search/run.sh" 3 "$root/weights/search-v1.bin")
python3 search/summary.py depth2 depth3 > results.csv
```

The native seed is the width-16 pilot after six rounds on seeds 910001–910768,
with the smooth seed-2 value initialization. It concatenates the CNN State and
Learn structs, including both optimizers and the averaged value player. The
1,456-weight value and 4,896-weight policy continue learning. Both arms start
with empty replay and use the same new seeds from 910769. Each round uses 512 Adam
steps of 128 positions sampled uniformly from the latest four rounds available.
Policy targets are softmax scores at temperature 100 over surviving moves at equal
depth. Sample squared probabilities for the first 16 placements, then play the
best. Value targets combine actual points remaining with a weight-100 loss on
the best versus runner-up score gap after removing immediate rewards. Learning
rates are 0.0004 for policy and 0.0002 for value. Update the value EMA by 2% per step.

Rerun the same command to resume. Each numbered directory is published by rename.
Keep the matching binary format, seed and teacher. The latest three replay files
are required to continue after round four. All models are retained. Round CPU
seconds include generation and optimization, excluding separate evaluations,
shell overhead and interrupted attempts. Compare both equal games and equal CPU.

Round 0 and every 20 rounds evaluate seeds 50001–51000 with policy alone (-1),
greedy value (0), one draw (1) and two draws (2). Every 100 rounds including
zero also evaluate wide three-draw search on the first 150 seeds (up to three
intermediate moves within 175 points, root extension margin divided by three).
The wide evaluation differs from the selective training teacher. The CSV reports
prediction minus mean score and one- and two-draw changes from the unsearched
estimate on fixed boards from 100 warm-start games (seeds 890001–890100).
Standard errors cover game variation only. For paired analysis join the raw
`eval/d*.games` rows by seed, as parallel completion order varies. Fields are
seed, score, placements, lines and tetrises. The `fit` row contains round, replay
positions, policy cross-entropy, value RMSE, starting prediction and gap RMSE.

### Where the points go

Games split into those that reach 130 lines and those that end early (seeds 1–200):

| Search | Completed | Their mean | Tetrises in them | Ended early | Before 120 lines | Their mean, lines |
|---|---:|---:|---:|---:|---:|---:|
| one piece ahead | 170 | 29,177 | 22.6 | 30 | 6 | 25,265 at 117.9 |
| `deep=2` | 180 | 29,737 | 23.1 | 20 | 6 | 22,441 at 109.0 |
| `deep=4` | 178 | 30,088 | 23.5 | 22 | 3 | 25,018 at 119.8 |
| `deep=8` | 179 | 30,032 | 23.4 | 21 | 4 | 25,129 at 118.9 |

`deep=4`'s completed games already average over 30,000. Its gap is the 11% of games that top out, nearly all in the
last 10–15 lines, each about 5,000 points short. So searching deeper near the end, or valuing end-game risk better,
should pay more than a higher tetris rate.

`ply=3`'s −616 ± 519 against `deep=4` on seeds 1–79 isn't a broad shortfall. 8 of the 79 games lose more than
5,000 points (up to 15,000). Without them it's +473 over the other 71. Three pieces ahead plays better on most games
and sometimes blows up, probably when its narrow shortlist of 2 misses the only safe reply.

## Compute vs strength

Every player measured so far. Each score is over the largest seed set that player has played with `ts play` (±
one standard error), and the Seeds column says which. Comparisons in the notes are paired over the seeds both
players share. The time is core-seconds a game, measured on seeds 1–8 on one core of an AVX-512 Xeon ("about"
means it came from the wall time of a four-core run). ★ marks the frontier: nothing else is both stronger and
cheaper. Add rows as they're measured, and replace a score when a player is run on more seeds.

| Player | Weights | Seeds | Score | s/game | |
|---|---|---|---:|---:|---|
| `look=0` (greedy by head 0) | v10 | 1–200 | 24,422 ± 374 | 0.06 | ★ |
| `look=3` (default) | v10 | 1–1000 | 28,039 ± 147 | 1.07 | |
| `look=3` | az generation 10 | 1–200 | 28,724 ± 286 | 1.07 | (+134 ± 338 over v10: within noise) |
| `look=3` | dist1 | 1–1000 | 28,966 ± 141 | 1.07 | (+927 ± 173 over v10) |
| `look=3` | dist2 | 1–1000 | 29,108 ± 151 | 1.07 | (+1,069 ± 181 over v10, +142 ± 179 over dist1) |
| `look=3` | dist3 | 1–1000 | 29,258 ± 142 | 1.07 | (+1,219 ± 180 over v10, +150 ± 173 over dist2) |
| `look=3` | dist4z | 1–1000 | 29,280 ± 138 | 1.07 | (+22 ± 166 over dist3) |
| `look=3` | dist5 | 1–1000 | **29,650 ± 122** | 1.07 | ★ (+392 ± 156 over dist3, +370 ± 158 over dist4z) |
| `look=3` | dist3, 32 channels | 1–1000 | 29,332 ± 145 | about 1.7 | (+73 ± 179 over dist3: within noise) |
| `deep=2` | v10 | 1–200 | 29,008 ± 292 | 15.8 | |
| `deep=2` | az generation 10 | 1–200 | 29,240 ± 321 | 15.8 | (+233 ± 348 over v10: within noise) |
| `deep=2` | dist1 | 1–200 | 29,638 ± 319 | 15.9 | (+630 ± 355 over v10) |
| `deep=2` | dist2 | 1–200 | 29,736 ± 277 | 16.7 | ★ (+99 ± 375 over dist1) |
| `deep=4` | v10 | 1–400 | 29,222 ± 174 | 30.2 | |
| `deep=4` | dist1 | 1–200 | 29,567 ± 335 | about 30 | (+36 ± 347 over v10 on 1–200) |
| `deep=4` | dist2 | 1–800 | 29,733 ± 143 | 31.9 | (+533 ± 232 over v10 on 1–400) |
| `deep=4` | dist3 | 1–400 | 29,634 ± 227 | about 32 | (+411 ± 235 over v10, −121 ± 221 under dist2) |
| `deep=8` | v10 | 1–200 | 29,517 ± 236 | about 150 | (−14 over `deep=4` with v10 on 1–200) |
| `ply=3` | v10 | 1–79 | 29,419 | about 260 | (−616 ± 519 under `deep=4` with v10 on 1–79) |
| `deep=4 end=15,3,2` | v10 | 1–200 | 29,576 ± 231 | about 53 | (+45 ± 59 over `deep=4` with v10) |
| `deep=4 margin=300` | v10 | 1–200 | 29,074 ± 276 | about 24 | (−456 ± 147 under `deep=4` with v10) |
| `deep=4 margin=150` | v10 | 1–200 | 28,419 ± 350 | about 16 | (−1,112 ± 324 under `deep=4` with v10) |
| `deep=4 blend=0.3` | v10 | 1–200 | 28,652 ± 300 | about 32 | (−878 ± 299 under `deep=4` with v10) |
| `deep=4 blend=-0.2` | v10 | 1–200 | 29,568 ± 257 | about 32 | (+38 ± 271 over `deep=4` with v10: within noise) |
| `deep=4 endroll=20,49` | dist2 | 1–400 | 29,274 ± 197 | about 65 | (−481 ± 63 under `deep=4` with dist2) |
| `deep=4 endroll=8,49` | dist2 | 1–400 | 29,708 ± 198 | about 40 | (−47 ± 30 under `deep=4` with dist2) |
| `deep=4 endroll=15,7,3` | dist2 | 1–40 | 29,068 | about 93 | (−1,116 ± 183 under `deep=4` with dist2) |
| `deep=4 endroll=8,7,3` | dist2 | 1–40 | 29,522 | about 39 | (−661 ± 137 under `deep=4` with dist2) |
| `deep=4 danger=14,3,2` | dist2 | 1–800 | 29,849 ± 142 | 54.4 | (+116 ± 85 over `deep=4` with dist2 on 1–800) |
| `deep=4` | dist4z | 1–800 | **29,976 ± 145** | 33.9 | (+243 ± 163 over `deep=4` with dist2, +127 ± 163 over `danger=14,3,2` with dist2) |
| `deep=4` | dist5 | 1–1600 | **30,355 ± 94** | 34.9 | ★ (1–800: 30,173 ± 144, +197 ± 156 over dist4z, +440 ± 163 over dist2; fresh seeds 801–1600: 30,537 ± 120) |
| `deep=4 danger=14,3,2` | dist4z | 1–400 | 29,961 ± 208 | 45.5 | (+23 ± 155 over `deep=4` with dist4z) |
| `deep=4` | dist5, 32 channels | 1–400 | 29,977 ± 192 | 61.0 | (−158 ± 224 under `deep=4` with dist5) |
| `deep=4` | dist6 | 1–400 | 30,128 ± 246 | 35 | (−8 ± 226 under `deep=4` with dist5) |
| `deep=4` | dist6a | 1–400 | 30,030 ± 193 | 35 | (−106 ± 205 under `deep=4` with dist5) |

On seeds 1–200 alone `deep=4` with v10 scored 29,531 ± 235, and the 1–200 comparisons above are against that.
Seeds 201–400 ran lower for every player tried on them, so a 1–200 score isn't directly comparable with a 1–400 one.

### Distilling `deep=4` into the network

The first training change here that plays clearly better. Self-play with `AZ_DEEP=1 AZ_K2=4 AZ_EPOCHS=0` plays every
move by `deep=4` and labels the shortlist (and one random placement) with `deep=4` values, without training: 800
games, about 1M positions, 2.3 hours on four cores. Then `az fit` from v10 for 48,000 steps (three minutes), with the
last 200,000 positions held out, and `AZ_OUT` saves the result. That's `weights/dist1.weights`.

Against the `deep=4` labels, v10's held-out rank error is 0.032, twice its error against one-piece labels, and the
fit brings it to 0.018. In play at `look=3`:

| Seeds | v10 | dist1 | Paired |
|---|---:|---:|---:|
| 1–200 | 28,590 ± 264 | 29,008 ± 300 | +418 ± 282 |
| 201–1000 | 27,902 | 28,956 | +1,054 ± 204 |
| 1–1000 | 28,039 ± 147 | 28,966 ± 141 | |

So the one-second player now scores what `deep=2` with v10 did at fifteen times the cost. Inside `deep=4` it's no
better (+36 ± 347): the network has learned to imitate `deep=4`, and `deep=4` on top of that finds nothing new.
`deep=2` with dist1 scores 29,638 ± 319, level with `deep=4` on v10 (+107 ± 321, paired) at half the time, and the
best mean so far. So distillation moves the whole frontier left by about one doubling of search, but not up.

A second round (dist2): 800 more games played and labelled by `deep=4` with dist1, then `az fit` from dist1 for
96,000 steps on all 1.6M training positions from both rounds (held-out rank error 0.0176 to 0.0133). At `look=3` on
seeds 1–1000 it scores 29,108 ± 151, +142 ± 179 over dist1 and +1,069 ± 181 over v10. At `deep=2` it scores
29,736 ± 277, the best mean yet but within noise of dist1 (+99 ± 375) and of `deep=4` on v10 (+206 ± 306). The
cheap player is levelling off about 400 points below the `deep=4` teacher, which is where you'd expect imitation
to stop. `deep=4` with dist2 scores 29,835 ± 275, the best yet, +304 ± 310 over `deep=4` with v10. To check it, both
played seeds 201–400 too: 29,675 against 28,914 (+761 ± 344). Over seeds 1–400 that's 29,755 ± 198 against
29,222, +533 ± 232 paired, so the top of the frontier has moved as well.

A third round (dist3) did the same again: 800 games by `deep=4` with dist2, then a fit from dist2 on all 2.46M
training positions from the three rounds (held-out rank error 0.0136 to 0.0118). The cheap player gained again:
`look=3` scores 29,258 ± 142 on seeds 1–1000, +150 ± 173 over dist2 and +1,219 ± 180 over v10. The top didn't:
`deep=4` with dist3 scores 29,634 ± 227 on seeds 1–400, −121 ± 221 against dist2. The self-play games (`deep=4`
with each round's network, exploring 3% of moves, monitor seeds) went 27,402 → 28,045 → 28,444 over the last
generation of each round, so the labels are coming from a slightly stronger player each time, but `deep=4` itself
seems to have stopped at about 29,700.

Width doesn't look like the limit with these labels either. The same round-3 fit at dense width 128 (`-DHID=128`,
widened from dist2 by net2net) reaches 0.01152 held out against 0.01177 at width 64: 2%, the same as width bought
against one-piece labels. `ts` only plays width 64, so it wasn't played. The
earlier runs with `deep=2` labels (r3, r4) trained online at every generation and found nothing. I haven't separated
the stronger teacher from the offline fit.

### Where `deep=4` with dist2 loses its points

Over seeds 1–400 it completes 354 games, which average 30,513 at 23.9 tetrises. The other 46 cost 757 points of the
mean: 25 games ending at 125–129 lines (average 27,903) cost 163, 11 ending at 100–124 (23,613) cost 190, and 10
ending before 100 lines (14,326) cost 405. So the biggest single share is mid-game blowups, not the end-game.

### End-game rollouts

`endroll=L,N` values the shortlist by N rollouts to the end of the game once L or fewer lines remain, instead of by
the search: the same piece sequences for every candidate, the first two pieces enumerated, then greedy by head 1
(`roll=`'s machinery, up to 64 pieces). `deep=4 endroll=20,49` with dist2 scored 29,274 ± 197 on seeds 1–400, −481
± 63 against plain `deep=4` (paired), at about twice the time. It ended 74 games early against 46. The rollouts
measure what the greedy rollout player would score from each candidate, and that player is far weaker than
`deep=4`, so it steers away from positions only a strong player can finish.

Over the last 8 lines only (`endroll=8,49`) it's nearly level: −47 ± 30. Playing the rollouts with the strong cheap
player instead (`endroll=L,N,K` rolls out with `look=K`), seven rollouts a candidate to pay for it, is worse still:
on seeds 1–40, −1,116 ± 183 over the last 15 lines and −661 ± 137 over the last 8, ending 11 and 10 games early
against 2. Seven samples are too few: the candidate with the highest noisy estimate tends to be the risky one.
Rollouts are out.

### End-game search

`end=L,P,K` switches to P pieces ahead, with K replies a piece, once L or fewer lines remain. `deep=4 end=15,3,2`
(three pieces ahead for the last 15 lines) scored 29,576 ± 231: level with `deep=4` (+45 ± 59, paired) at nearly
twice the time. So the late top-outs aren't moves a deeper search would avoid. More likely they're deliberate
gambles on a last tetris that sometimes fail.

### Pruning the root by head 0

`margin=M` searches only the shortlisted placements within M points of head 0's best, so moves head 0 is sure
about skip the search. With `deep=4` it saves less than hoped and costs a lot: margin=300 played 137 of 200 games
identically and still lost 456 ± 147 points (paired) for about a fifth less time, and margin=150 lost 1,112 ± 324
at about half the time, below plain `deep=2`. Head 0 is confidently wrong often enough that the search earns its
keep even on "obvious" moves. (Times for the margin rows come from the 200-game run, four games at a time on four
cores, so they're a little less precise than the others.)

### Head 0 as a prior

`blend=A` values each searched candidate as the search value plus A times (head 0 − search value), so head 0's
opinion counts for something in the final choice. At A=0.3 with `deep=4` it lost 878 ± 299 points (paired). As with
pruning, giving head 0 any say over the search makes the player worse.
Pushing the other way (A=−0.2, away from head 0) was level with plain `deep=4` (+38 ± 271), so there's no gain on
either side of A=0.

### Searching deeper when the stack is high

Traces of the games that end before 100 lines show the same pattern each time: the stack sits at height 13–15
(the limit is 15) for 10–20 moves while holes pile up, and the network keeps predicting an ordinary finish (about
22,900 at height 14 in seed 155, which ends at 3,920). Ordinary games spend about 10% of their moves at height 14
or more, so searching harder there is cheap.

`danger=H,P,K` searches P pieces ahead, with K replies a piece, whenever the stack is at height H or more.
On seeds 1–400, `deep=4 danger=14,3,2` scored 30,042 ± 176, +287 ± 130 over plain `deep=4` with dist2 (paired), at
about 1.7× the time. It rescued 4 of the 10 games that `deep=4` lost before 100 lines (seed 155: 3,920 → 29,820;
seed 8: 19,660 → 34,520) and created one new one (seed 306: 27,520 → 17,380). `danger=14,2,4` plays exactly like
plain `deep=4`, as a check.

Seeds 401–800 didn't hold that up: −56 ± 108 there. Over 1–800 it scores **29,849 ± 142** against 29,733 ± 143 for
plain `deep=4` (+116 ± 85, paired), with 22 games ending before 100 lines against 21. So it's at best a small gain,
and the 30,042 on seeds 1–400 was mostly those seeds being kind to it. Searching deeper at play time catches some
blowups and causes others.

### 32 channels in the first convolution

Build ts and az with `-DCH=32` for a first convolution of 32 channels instead of 16. `widen_conv.py` widens a
16-channel network: the new channels get random kernels and zero outgoing weights, so it plays exactly as before.
Fitted from dist2 on the same labels and steps as dist3, its held-out rank error ends at 0.01089 against dist3's
0.01177, 7% lower (training error 0.00942 against 0.01057). That's more than a wider dense layer (2%) or the extra
input features (3%) gave, so the convolution was a real limit on fitting the labels. It doesn't show up in play:
`look=3` scores 29,332 ± 145 on seeds 1–1000, +73 ± 179 over dist3 (paired), and every position costs about 1.6×
as much to value.

### Teaching the network the danger search

`AZ_DANGER=H,P,K` makes az's teacher search like ts's `danger=H,P,K`. 400 self-play games played and labelled by
`deep=4 danger=14,3,2` from dist2 gave 503,635 positions (a third round was lost to a restart). The labels disagree
with dist2 more than plain `deep=4` labels did (held-out rank error 0.0179–0.0215 against 0.0154), mostly on the high
stacks. dist4z is dist2 fitted for 96,000 steps on all the `deep=4` labels plus these, the danger labels counted
twice.

`look=3` with it is unchanged (+22 ± 166 over dist3 on seeds 1–1000). `deep=4` with it scores **29,976 ± 145** on
seeds 1–800: +243 ± 163 over `deep=4` with dist2 and +127 ± 163 over the danger player, at the cost of plain
`deep=4`. So the network has picked up some of what the danger search knew, though not significantly yet.
Adding the danger search on top of dist4z gains nothing more (+23 ± 155 over plain `deep=4` with dist4z on seeds
1–400, with 13 games ending before 100 lines against 9), so the two don't stack.

### A fifth round: more labels from dist4z

With `AZ_SEED` set, az's self-play uses seeds no earlier round used. From dist4z, 400 games labelled by plain
`deep=4` and 400 by `deep=4 danger=14,3,2` gave 1,027,000 more positions. dist5 is dist4z fitted for 144,000 steps on
everything so far (5.0M positions, the danger labels counted twice). Its held-out rank error is 0.0108, against
0.0118 for dist3 and 0.0122 for dist4z on the same positions.

`deep=4` with dist5 scores **30,173 ± 144** on seeds 1–800 (30,136 on 1–400, 30,211 on 401–800), +197 ± 156 over
dist4z and +440 ± 163 over dist2, paired. 19 games end before 100 lines, against 22 with dist4z. It's the first
player whose largest seed set puts it over 30,000, by about one standard error.

Seeds 1–800 also chose dist5 among the networks tried, so its score there may be flattered. On seeds 801–1600, which no
choice has used, it scores 30,537 ± 120 (10 games end before 100 lines), and over all 1,600 seeds **30,355 ± 94**.

### Post-mortem of the early endings

19 of the 800 `deep=4` dist5 games on seeds 1–800 end before 100 lines, costing about 500 points of the average. To
see whether they were savable, `boost=N,M` replays a game exactly up to position N and then searches harder for M
moves; `boostnet=F` instead plays those moves with another network, as a control. Games saved (100 lines or more), of 19:

| Boosted moves start | `danger=99,4,2` | `danger=99,3,4` | control: dist5b | control: dist4z |
|---|---|---|---|---|
| 10 pieces before the end | 3 | 2 | | |
| 20 pieces before the end | 11 | 8 | 4 | 8 |
| 30 pieces before the end | 11 | 9 | 9 | 12 |

The control networks are no stronger than dist5 (dist5b is weaker), yet changing the moves 30 pieces out saves as
many games as searching harder. So most early endings are a bad run of pieces meeting one particular stack: any
different path through the same pieces usually avoids it. Twenty pieces before the end, 17 of the 19 stacks are
already 12–15 high. A stronger search buys at most a few of these games, so survival isn't where the next points are.

### How much of dist5 is a lucky fit

`AZ_FITSEED=k` changes the order in which `az fit` draws batches (0, the default, is the old order). Four more fits made
exactly like dist5 except for that seed reach the same held-out error (0.0106–0.0114) but all play worse with `look=3`
on seeds 1–1000: −220 ± 152, −380 ± 160, −114 ± 157 and −259 ± 156 against dist5. So the batch order alone moves play
by a few hundred points, dist5 is the best of five draws, and a single refit losing to it (dist6 above, for instance)
doesn't show that the change made training worse. Averaging the five fits' weights (`soup.py`) plays like a typical
fit, not like the best one: −333 ± 159 against dist5, and dist5 averaged with its best rival −145 ± 150. Averaging
their values (`ens=`) did no better. dist5's score on seeds it wasn't chosen on (above) says its lead is real.

### Where the tetrises go

`TS_AUDIT=1` prints one line a move: seed, position, piece, stack height and holes before the move, lines so far, the
number of placements, how many clear nothing, the most lines any clears, the lines cleared, holes after, how many
placements add no hole, and the root values (head 0) of the move played, the best placement, and the best placement
that adds no hole. `audit.py` buckets every non-tetris clear of the games that reach 130 lines. For `deep=4` with dist5
on seeds 1–400 (366 such games, 30,710 on average, 24.1 tetrises), points lost against clearing the same lines as
tetrises, a game:

| Clears (first bucket that fits) | Lines | Points lost |
|---|---|---|
| from line 110 on | 4.9 | 1,203 |
| forced (every placement clears) | 0 | 0 |
| with holes in the stack | 18.7 | 4,700 |
| stack 10–15 high, no holes | 9.8 | 2,395 |
| stack under 10, no holes | 2.4 | 606 |

The end of the game isn't wasteful (242 points a line from line 110 on, against 231 before), and the burns on a clean
high stack don't follow droughts of I pieces (the next I is on average 7.0 pieces away, as by chance). About 11 moves a
game make a hole without clearing a line; on seeds 1–200, 3.8 of those are forced and 3.7 had a placement with no new
hole that the network valued less than 50 points lower. But steering away from holes is much worse: `holepen=P`, P
points off a move for each hole it adds, costs `look=3` 1,134 ± 170 at P = 50 and 6,327 ± 255 at P = 400 on seeds
1–1000, with fewer tetrises and more early endings. The holes the network makes are mostly worth making.

The other direction loses too, so this isn't a bias with a known sign: a bonus for each hole (`holepen=-15`) costs
384 ± 134, and `holepen=-30` 2,727 ± 154. `burnpen=P` takes P points off a move for each line it clears without a
tetris: `burnpen=15` costs 309 ± 139, `burnpen=30` 423 ± 167, and the bonus `burnpen=-15` 129 ± 124. dist5's root
values sit at the best point along both corrections, so the losses in the table above are what this player pays for
playing for tetrises without a preview, not a mistake a play-time correction can remove.

The same fit with 32 channels reaches a held-out rank error of 0.0101, 7% lower again, but it doesn't play better:
`deep=4` with it scores 29,977 ± 192 on seeds 1–400, −158 ± 224 against dist5, at 61 s a game instead of 35.
So far the lower label error of the wider network hasn't turned into points.

### A sixth round: diminishing returns

From dist5, 800 self-play games labelled by `deep=4 danger=14,3,2` on fresh seeds gave 1,016,000 more positions.
dist6 is dist5 fitted for 192,000 steps on all 7.0M positions (danger labels counted twice). Its held-out rank error
barely moves (0.0105–0.0108 across the fit), and `deep=4` with it scores 30,128 ± 246 on seeds 1–400, −8 ± 226
against dist5. dist6a, dist6 fitted for another 96,000 steps at a fifth of the learning rate, has the lowest held-out
error so far (0.0104) but plays worse: `look=3` on seeds 1–1000 scores 29,364 ± 149, −286 ± 155 against dist5, with
47 games ending before 100 lines against 24; `deep=4` on 1–400 is −106 ± 205. So the held-out error has stopped
predicting play, and dist5 stays the network to use. Two refits from dist5 with every label counted once didn't change that:
at the usual learning rate `look=3` scores −66 ± 156 against dist5 on seeds 1–1000, and at 3e-5 +16 ± 146.

### Averaging networks

`ens=FILE` (repeatable, up to three) adds networks to the fast path. The value is the mean of every network's value,
so the cost a position grows with the count. An ensemble of a network with itself plays the same games as the network
alone. Averaging dist5 with weaker networks doesn't help: `look=3` on seeds 1–1000 with dist5 and dist4z
scores −50 ± 143 against dist5 alone, and with dist3 added −168 ± 153.


## From scratch

Every network above descends from v10 or from games it labelled. This section starts from random weights
(`randinit.py`: He-normal kernels, the output kernel scaled down 100×, zero biases; only v10's shapes are read) and
uses nothing else. `rebuild.sh <dir>` runs the best recipe so far. Compute is counted as single-core seconds of
self-play and training, excluding the evaluation games (`az run` prints both).

### What made it cheap

The first attempt was AlphaZero-shaped: 200 `look=3` self-play games a generation, every position labelled by
`deep=4`, Adam at 1e-4 on the last 4 generations. After 5 core-hours it scored 1,814 (200 games, `look=3`).
lr 1e-3 got to 6,573 in the same compute, and dropping the `deep=4` labels (training on the search's own values)
to 3,085 in half a core-hour. The rest came from making a generation cheaper:

| change | effect, at equal compute |
|---|---|
| greedy self-play, `AZ_LOOK=0` (new) | `look=1` isn't greedy: it averages over all 7 next pieces, ~200 network evaluations per placement |
| 20 games a generation, not 200 | about 6× faster (greedy, 64-wide: ~4k against ~600 at 200 s) |
| TD(λ = 0.95) | λ = 0.875 slower, λ = 1 much slower (614 against 3,942 at 200 s) |
| loss on the played afterstate only, `AZ_RANK=0 AZ_LEVEL=1 AZ_ONLYPLAYED=1` (new) | 14,230 against 9,365 at 10 min, but within run-to-run spread (below) |

The last row matters because the default loss weights the differences between candidates at 1 and their level at
0.01. With search labels the differences are what the search learned; with greedy self-play they are the network's
own values from when the move was played, so they only hold the network to its old move choices.
Things that didn't help: 8 epochs a generation (same progress per generation, 4× the cost), 5 games a generation
(fast, then unstable), a 16-wide dense layer (level with 64 early, plateaus near 12.5k), a 32-generation buffer,
lr 1e-4 or 3e-4 late, no exploration.

### The curve

Greedy play on 100 games every 10th generation (seeds 100001+), against single-core training minutes from random
weights:

| minutes | 5 | 10 | 20 | 40 | 60 | 80 |
|---|---|---|---|---|---|---|
| phase 1: greedy TD(0.95) | 7,564 | 14,230 | 16,282 | 19,818 | | |
| phase 2: + expected backup, TD(0) | | | | | 22,631 | 22,761 (mean of last 1,000 games) |

**These curves are one run each, and runs vary a lot.** On one thread a run is deterministic, but the same recipe
with other self-play seeds (`AZ_SEED=41000000` … `44000000`) gives, at 10, 20, 30 and 40 minutes:

| run | 10 | 20 | 30 | 40 |
|---|---|---|---|---|
| seed 40M (above) | 14,230 | 16,282 | 18,553 | 19,818 |
| seed 41M | 6,391 | 9,746 | 9,944 | 11,403 |
| seed 42M | 5,608 | 10,194 | 12,788 | 9,957 |
| seed 43M | 9,099 | 11,877 | 14,435 | 14,475 |
| seed 44M | 7,695 | 13,484 | 17,005 | 15,148 |

The first run was lucky: a typical run reaches about 13k at 40 minutes, not 20k. The comparisons in the table of
changes above are single runs too, so differences under about 2× in it may not be real; the big ones (greedy play,
small generations, λ < 1) are well clear of this spread. `rebuild.sh` with 4 threads (another trajectory) reached
11,563 at the end of phase 1 and 18,890 after phase 2.

Phase 2 bootstraps each afterstate from its value averaged over the 7 next pieces (`AZ_EXPECT=1`), which costs about
7× more a move and takes the piece luck out of the target. From the phase-1 network λ = 0, 0.5 and 0.8 all reach
22–23k; λ = 0 is the best by a little. From random weights λ ≤ 0.5 never gets going (every game scores 1), and
λ = 0.8 is slower than phase 1 (12,310 at 40 min).

With `look=3` on seeds 1–1000 the 80-minute network scores **25,672 ± 105** (15 games end before 100 lines, 19.5
tetrises a game). dist5 scores 29,650 ± 122 there with 23.1 tetrises; four more tetrises instead of 16 single clears
is about the whole gap. Played greedily, dist5 scores 27,037 ± 360 (200 games) against 22,761, so the gap is in the
values, not the search. Every TD variant tried tops out at 21–23k greedy; 8 generations of `deep=4`-labelled
self-play from the phase-1 network (about 15 core-minutes a generation) didn't move greedy play (21,223 ± 397).

### Training longer

Phase 2 kept improving, slowly. Continuing it on 4 threads (about 8.4 single-core seconds a generation, about 2.2
wall seconds), `look=3` on seeds 1–1000, paired by seed against dist5:

| generation | core-hours from random weights | greedy (last 1,000 games) | `look=3`, seeds 1–1000 | against dist5 | tetrises |
|---|---|---|---|---|---|
| 3,030 | 1.3 | 22,761 | 25,672 ± 105 | | 19.5 |
| 6,080 | 8 | 25,160 | 27,472 (1–400) | −1,979 ± 219 (1–400) | 21.3 |
| 8,800 | 15 | 27,015 | 29,138 ± 129 | −512 ± 159 | 22.6 |
| 11,900 | 22 | 27,043 | 29,436 ± 123 | −215 ± 148 | 22.9 |

At 11,900 generations the from-scratch network is level with dist5 within the noise, with no imported games or
labels, in about a third of the compute dist5's `deep=4` labels took (and dist5 also needed v10 to start from).
With `deep=4` it scores **30,021 ± 177** on seeds 1–400 (23.4 tetrises), against 30,136 for dist5 there
(−115 ± 228). Greedy play has flattened at about 27k; `look=3` still gained 298 ± 154 over the last 3,100 generations. The extra
score is the tetrises: 19.5 a game at 3,030 generations, 22.9 at 11,900.

These generations ran on 4 threads, so `rebuild.sh` won't retrace them exactly. A second run of `rebuild.sh` from
random weights, on 4 threads throughout, scored 29,491 ± 132 at `look=3` on seeds 1–1000 (23.0 tetrises): +56 ± 156
against the first run and −159 ± 150 against dist5, paired by seed. Its greedy play was 23.2k at generation 3,000,
26.5k at 7,600 and 27.0k at 10,700, close to the first run throughout, so phase 2 seems to wash out phase 1's spread. Sparse `deep=4` labels didn't speed it up: from generation 3,030, labelling 2%
or 5% of decisions with `deep=4` (and giving only those the candidate-difference loss) gained +437 ± 229 and
+340 ± 197 at `look=3` over 40 core-minutes, against +520 ± 245 for the same 40 minutes without them.
