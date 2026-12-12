"""Table of method against score at equal core-hours. Reads runs/*/scores.jsonl (policy gradient),
the openings control cycle records (search recipe from nothing, wall hours on a loaded machine),
and the head-start run's cycle records. Usage: python analyze.py"""
import glob, json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
OPEN = os.path.join(H, "..", "openings", "runs")
def control_curve():
    out = []
    for s in (101, 102, 103):
        cum, pts = 0, []
        for f in sorted(glob.glob(f"{OPEN}/control-s{s}/store/cycles/ri-control-s{s}/*.json")):
            r = json.load(open(f)); cum += r["wall_seconds"] / 3600
            pts.append((cum, r["evaluation"]["score"], r["cumulative_games"]))
        out.append(pts)
    return out
def at(pts, h):  # last finished cycle at or before h hours; None if none
    ok = [p for p in pts if p[0] <= h]
    return ok[-1][1] if ok else None
print("== search recipe from nothing (control seeds 101-103; wall hours incl. scoring, same loaded machine) ==")
cc = control_curve()
for h in (0.25, 0.5, 1, 2, 3, 4):
    v = [at(p, h) for p in cc]
    vv = [x for x in v if x is not None]
    print(f"  {h:>4} h: " + (f"mean {np.mean(vv):.3f}  seeds {[None if x is None else round(x,3) for x in v]}" if vv else "no cycle finished yet"))
print("== policy gradient: score of record (standard 14 openings) / fresh / take / block ==")
rows = {}
for f in sorted(glob.glob(f"{H}/runs/*/scores.jsonl")):
    name = os.path.basename(os.path.dirname(f))
    for line in open(f):
        r = json.loads(line)
        rows.setdefault(name, []).append(r)
        print(f"  {name:18s} {r['core_hours']:.2f} core-h  games {r['games']:>7}  std {r['standard']:.3f}  fresh {r['fresh']:.3f}  take {r['take_rate']:.2f}  block {r['block_rate']:.2f}")
print("== head start: search recipe from PG weights, per cycle (200 games each) ==")
for f in sorted(glob.glob(f"{H}/runs/hs-*/store/cycles/*")):
    cum = 0
    for c in sorted(glob.glob(f + "/*.json")):
        r = json.load(open(c)); cum += r["wall_seconds"] / 3600
        print(f"  {os.path.basename(f)} cycle {r['cycle']} games {r['cumulative_games']} wall {cum:.2f} h score {r['evaluation']['score']:.3f}")
print("  control, same cycle numbers (mean of 3 seeds):", [round(float(np.mean([p[c][1] for p in cc if len(p) > c])), 3) for c in range(8)])
