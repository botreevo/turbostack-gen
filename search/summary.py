"""Emit one CSV row per completed evaluation and search setting."""
import csv
import sys
from pathlib import Path
from statistics import mean, stdev

out = csv.writer(sys.stdout)
out.writerow(["teacher", "round", "training_games", "training_cpu_s", "depth", "games",
              "mean", "se", "prediction", "bias", "drift1", "drift2", "eval_cpu_us_per_move"])
for arg in sys.argv[1:]:
    root = Path(arg)
    _, mode, teacher, _ = (root / "0/config").read_text().split()
    for ev in sorted(root.glob("[0-9]*/eval"), key=lambda p: int(p.parent.name)):
        r = int(ev.parent.name)
        cpu = float((ev.parent / "cpu").read_text())
        rows = [list(map(float, line.split())) for line in (ev / "drift").read_text().splitlines()]
        drift = [round(mean(x[i] - x[2] for x in rows), 2) for i in (3, 4)]
        for path in sorted(ev.glob("d*.games")):
            stats = dict(x.split("=") for x in path.with_suffix(".stats").read_text().split())
            prediction = float(stats["prediction"])
            games = [list(map(int, line.split())) for line in path.read_text().splitlines()]
            scores = [x[1] for x in games]
            us = 1e6 * float(stats["cpu"]) / sum(x[2] for x in games)
            se = round(stdev(scores) / len(scores)**0.5, 2) if len(scores) > 1 else ""
            out.writerow([teacher, r, r * (128 if mode == "full" else 2), cpu, path.stem[1:],
                          len(scores), round(mean(scores), 2), se, prediction,
                          round(prediction - mean(scores), 2), *drift, round(us, 2)])
