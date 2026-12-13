"""Round-five tables from runs/*/log.jsonl.   python swarm/agents/games/analyze5.py
For each run: Connect Four games -> (ladder, fine d1, fine d2, small-game exact, repair steps so far).
Fine yardstick = win rate (draw counts half) against the depth-1 and depth-2 solvers over 400 games each."""
import json
import os
import statistics as st

R = os.path.join(os.path.dirname(__file__), "runs")


def load(n):
    f = f"{R}/{n}/log.jsonl"
    return [json.loads(x) for x in open(f)] if os.path.exists(f) else []


def curve(n):
    out = {}
    for r in load(n):
        c = r.get("c4")
        if not c or r["game"] in ("small", "start") and r["total_games"]["c4"] == 0:
            continue
        g = r["total_games"]["c4"]
        out[g] = dict(ladder=c["ladder"], d1=c.get("fine", {}).get("d1"), d2=c.get("fine", {}).get("d2"),
                      small=r.get("small", {}).get("exact"), before=r.get("exact_before_repair"),
                      rep=r.get("repair_steps_total"), small_games=r["total_games"]["small"])
    return out


def f(x):
    return "  -  " if x is None else f"{x:.3f}"


for arm in ("scratch", "carry", "mix", "ml"):
    for s in (1, 2, 3):
        n = f"{arm}_s{s}"
        c = curve(n)
        if not c:
            continue
        print(f"\n{n}")
        print("c4 games  ladder  fine_d1 fine_d2  small_exact  small_before_repair  repair_steps  small_games")
        for g in sorted(c):
            v = c[g]
            print(f"{g:7d}   {f(v['ladder'])}  {f(v['d1'])}  {f(v['d2'])}   {f(v['small'])}      {f(v['before'])}           {v['rep'] if v['rep'] is not None else '-'}      {v['small_games']}")


def cross(c, thr):
    gs = sorted(g for g in c if g > 0)
    for i in range(1, len(gs)):
        if (c[gs[i]]["ladder"] + c[gs[i - 1]]["ladder"]) / 2 >= thr:
            return gs[i]
    return None


print("\nGames to ladder threshold (mean of two consecutive scores), small + Connect Four games counted")
for thr in (0.10, 0.15, 0.20):
    row = []
    for arm in ("scratch", "ml"):
        for s in (1, 2, 3):
            c = curve(f"{arm}_s{s}")
            x = cross(c, thr)
            if x is not None and arm == "ml":
                x += 3000   # pre-training small-game games (exp-060, same init weights as carry_sN)
            row.append(f"{arm}_s{s}={x}")
    print(f"  {thr}: " + "  ".join(row))
