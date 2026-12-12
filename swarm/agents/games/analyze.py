"""Carry-over table from runs/*/log.jsonl.
Crossing rule (registered in exp-060): first Connect Four cycle at which the mean of that cycle's and the previous
cycle's ladder score is at least the threshold; games counted are Connect Four games trained in that run
(small-game games not counted).   python swarm/agents/games/analyze.py"""
import json, glob, os, statistics as st
R = os.path.join(os.path.dirname(__file__), "runs")
def load(n):
    f = f"{R}/{n}/log.jsonl"
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else []
def curve(n):
    return [(r["total_games"]["c4"], r["c4"]["ladder"]) for r in load(n) if r["game"] in ("c4",) or (r["game"].startswith("mix") and "c4" in r)] if True else []
def cross(c, thr):
    s0 = [x for x in c if x[0] > 0]
    for i in range(1, len(s0)):
        if (s0[i][1] + s0[i-1][1]) / 2 >= thr: return s0[i][0]
    return None
def small_games(n):
    rows = [r for r in load(n) if r["game"] == "small"]
    return (rows[-1]["total_games"]["small"], rows[-1]["small"]["exact"]) if rows else None
print("run            small-game(games, exact)   ladder at 800 / 1600 / 2400 games    games to 0.10 / 0.20 / 0.30")
for seed in (1, 2, 3):
    for arm in ("scratch", "carry"):
        n = f"{arm}_s{seed}"; c = curve(n); d = dict(c)
        at = lambda g: f"{d[g]:.3f}" if g in d else "  -  "
        print(f"{n:13s} {str(small_games(n) or ''):26s} {at(800)} / {at(1600)} / {at(2400)}    "
              + " / ".join(str(cross(c, t)) for t in (0.10, 0.20, 0.30)), f" (n cycles {len(c)})")
for thr in (0.10, 0.20, 0.30):
    sc = [cross(curve(f"scratch_s{s}"), thr) for s in (1, 2, 3)]
    ca = [cross(curve(f"carry_s{s}"), thr) for s in (1, 2, 3)]
    print(f"threshold {thr}: scratch {sc}  carry {ca}")

print("\nSmall-game exact score (share of 23,930 positions kept) while training Connect Four")
for n in ("carry_s1", "carry_s2", "carry_s3", "scratch_s3", "mix_s1"):
    rows = load(n)
    pts = []
    for r in rows:
        if r["game"] == "small" and r["total_games"]["c4"] == 0:
            last = r["small"]["exact"]
        elif "small" in r and (r["game"] == "c4" or r["game"].startswith("mix")):
            pts.append((r["total_games"]["c4"], round(r["small"]["exact"], 3)))
    pre = [r for r in rows if r["game"] == "small"]
    head = f"after small-game training {pre[-1]['small']['exact']:.3f}" if pre else "no small-game training"
    pick = [p for p in pts if p[0] in (200, 400, 800, 1600, 2400)]
    print(f"{n:11s} {head};  (Connect Four games, small exact): {pick}")
