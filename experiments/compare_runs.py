"""Compare Connect Four training runs on the standard measures, against games played.

Reads each run's curves.jsonl (written by experiments/c4_curves.py). A round-five run folder that only has
log.jsonl (games_run.py) is also accepted; it has the ladder and the finer yardstick only, the other measures are
left blank.

    python experiments/compare_runs.py --root swarm/agents/games/runs/r6 --runs base_s1 base_s2 s42_s1 \
        --baseline base_s1 base_s2 --out swarm/agents/games/out/round6_curves.png [--at 800 1600 2400 3000]

One picture: one panel per measure, one line per run (runs of the same design share a colour). Prints, for each
run, a table of every measure at the chosen numbers of games, then for every run outside --baseline a verdict
against the baseline runs: AHEAD / LEVEL / BEHIND, where the spread is the absolute difference of the baseline
runs' levels (floor 0.03) and the level is the mean ladder score over the last three scored points.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

MEASURES = [  # key, panel title, higher is better
    ("ladder", "Solver ladder score (no search)", True),
    ("d1", "Win rate vs solver looking 1 move ahead", True),
    ("d2", "Win rate vs solver looking 2 moves ahead", True),
    ("vs_random", "Win rate vs random player", True),
    ("unique_states", "Distinct positions seen in self-play", None),
    ("states_per_move", "Search: positions examined per move", None),
    ("dead", "Share of ReLU units never firing (dead)", False),
    ("blown", "Share of ReLU units with output > 10 (blown up)", False),
    ("dead_detectors", "Share of conv detectors dead everywhere", False),
    ("policy_loss", "Move loss (training)", False),
    ("value_loss", "Value loss (training)", False),
    ("train_cpu_s", "Processor seconds, self-play + training", None),
]


def load_run(path: Path) -> list[dict]:
    """rows with at least 'games' and the measures available"""
    cur = path / "curves.jsonl"
    if cur.exists():
        return [json.loads(x) for x in open(cur)]
    old = path / "log.jsonl"
    rows = []
    if old.exists():
        for x in open(old):
            r = json.loads(x)
            c = r.get("c4")
            if not isinstance(c, dict) or "ladder" not in c:
                continue
            fine = c.get("fine", {})
            rows.append({"games": r["total_games"]["c4"], "ladder": c["ladder"], "d1": fine.get("d1"),
                         "d2": fine.get("d2"), "train_cpu_s": r.get("elapsed_s")})
    return rows


def series(rows, key):
    xs = [r["games"] for r in rows if r.get(key) is not None]
    ys = [r[key] for r in rows if r.get(key) is not None]
    return np.array(xs, float), np.array(ys, float)


def at(rows, key, g):
    """value at exactly g games (None if that point was not scored)"""
    for r in rows:
        if r["games"] == g and r.get(key) is not None:
            return r[key]
    return None


def level(rows, k=3):
    xs, ys = series(rows, "ladder")
    return float(np.mean(ys[-k:])) if len(ys) >= k else None


def area(rows, key="ladder", lo=1000):
    """mean of the measure over every scored point from lo games on (less noisy than the last three points)"""
    xs, ys = series(rows, key)
    sel = ys[xs >= lo]
    return float(np.mean(sel)) if len(sel) else None


def games_to(rows, target=0.20, key="ladder"):
    xs, ys = series(rows, key)
    for i in range(1, len(ys)):
        if ys[i] >= target > ys[i - 1]:
            return float(xs[i - 1] + (target - ys[i - 1]) / (ys[i] - ys[i - 1]) * (xs[i] - xs[i - 1]))
    return None if (len(ys) == 0 or ys[-1] < target) else float(xs[0])


def design_of(name: str) -> str:
    return re.sub(r"_s\d+$", "", name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--baseline", nargs="*", default=[])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--at", nargs="*", type=int, default=[800, 1600, 2400, 3000])
    a = ap.parse_args()
    runs = {n: load_run(a.root / n) for n in a.runs}
    runs = {n: r for n, r in runs.items() if r}
    if not runs:
        raise SystemExit("no rows found")

    if a.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        designs = sorted({design_of(n) for n in runs}, key=lambda d: (d != "base", d))
        cmap = plt.get_cmap("tab10")
        col = {d: cmap(i % 10) for i, d in enumerate(designs)}
        fig, axes = plt.subplots(3, 4, figsize=(22, 13))
        for ax, (key, title, _) in zip(axes.flat, MEASURES):
            for n, rows in runs.items():
                xs, ys = series(rows, key)
                if len(xs) == 0:
                    continue
                d = design_of(n)
                ls = "-" if n.endswith("_s1") or not re.search(r"_s\d+$", n) else ("--" if n.endswith("_s2") else ":")
                ax.plot(xs, ys, ls, color=col[d], lw=1.8, label=n)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("self-play games played")
            ax.grid(alpha=0.3)
        axes.flat[0].legend(fontsize=7, ncol=2)
        fig.suptitle("Connect Four self-play from random weights: one line per run "
                     "(solid = seed 1, dashed = seed 2, dotted = seed 3)", fontsize=12)
        fig.tight_layout()
        a.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.out, dpi=90)
        print(f"picture: {a.out}")

    def fmt(v, key):
        if v is None:
            return "  -  "
        if key in ("unique_states", "train_cpu_s"):
            return f"{v:,.0f}"
        return f"{v:.3f}"
    print(f"\nTable at set numbers of games (columns: {', '.join(str(g) for g in a.at)})")
    for key, title, _ in MEASURES:
        print(f"\n{title}  [{key}]")
        print(f"{'run':14s}" + "".join(f"{g:>10d}" for g in a.at))
        for n, rows in runs.items():
            print(f"{n:14s}" + "".join(f"{fmt(at(rows, key, g), key):>10s}" for g in a.at))

    base = [b for b in a.baseline if b in runs]
    print("\nLevel (mean ladder score over last three scored points) and games until ladder first reaches 0.20")
    print(f"{'run':14s}{'level':>8s}{'g->0.20':>9s}{'g->0.30':>9s}{'mean>=1000':>11s}{'weights':>9s}")
    for n, rows in runs.items():
        lv, g2, g3 = level(rows), games_to(rows, 0.20), games_to(rows, 0.30)
        w = next((r.get("weights") for r in rows if r.get("weights")), None)
        print(f"{n:14s}{(f'{lv:.3f}' if lv is not None else '-'):>8s}{(f'{g2:,.0f}' if g2 else '-'):>9s}"
              f"{(f'{g3:,.0f}' if g3 else '-'):>9s}{(f'{area(rows):.3f}' if area(rows) is not None else '-'):>11s}"
              f"{(f'{w:,}' if w else '-'):>9s}")
    if len(base) >= 2:
        lvs = [level(runs[b]) for b in base]
        spread = max(max(lvs) - min(lvs), 0.03)
        mean_b = float(np.mean(lvs))
        print(f"\nBaseline runs {base}: levels {[round(x, 3) for x in lvs]}, mean {mean_b:.3f}; spread (floor 0.03) {spread:.3f}")
        for n, rows in runs.items():
            if n in base:
                continue
            lv = level(rows)
            if lv is None:
                continue
            diff = lv - mean_b
            word = "AHEAD" if diff > spread else "BEHIND" if diff < -spread else "LEVEL"
            # first point from which the run stays outside the band for all later points, per baseline mean curve
            print(f"  {n:14s} level {lv:.3f}, {diff:+.3f} against baseline mean: {word}")
        ars = [area(runs[b]) for b in base]
        sp2 = max(max(ars) - min(ars), 0.03)
        print(f"Same test on the mean over all scored points from 1,000 games on: baselines {[round(x, 3) for x in ars]}, spread {sp2:.3f}")
        for n, rows in runs.items():
            if n not in base and area(rows) is not None:
                d = area(rows) - float(np.mean(ars))
                print(f"  {n:14s} {area(rows):.3f}, {d:+.3f}: {'AHEAD' if d > sp2 else 'BEHIND' if d < -sp2 else 'LEVEL'}")
        # games at which a run is first outside the band of the baseline pair at the same point and stays so
        print("\nGames from which a run stays outside the band spanned by the baselines (by at least the spread/2):")
        gs = sorted({r['games'] for r in runs[base[0]] if r.get('ladder') is not None})
        for n, rows in runs.items():
            if n in base:
                continue
            first = None
            state = None
            for g in gs:
                v = at(rows, "ladder", g)
                bs = [at(runs[b], "ladder", g) for b in base]
                if v is None or None in bs:
                    continue
                lo, hi = min(bs) - spread / 2, max(bs) + spread / 2
                s = "AHEAD" if v > hi else "BEHIND" if v < lo else "LEVEL"
                if s != state:
                    state = s
                    first = g if s != "LEVEL" else None
            print(f"  {n:14s} {'level throughout' if first is None else f'{state} from {first:,} games to the end'}")


if __name__ == "__main__":
    main()
