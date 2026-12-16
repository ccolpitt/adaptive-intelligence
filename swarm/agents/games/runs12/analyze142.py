import json, sys, os
import numpy as np
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
D = "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs12/exp142/"
SEEDS = [12610, 12611, 12612, 12613]
NAMES = ["ttt", "d43k3", "d44k3", "d44k4"]
def L(mode, s):
    f = f"{D}{mode}-s{s}.json"
    return json.load(open(f)) if os.path.exists(f) else None
def fmt(v):
    x = [t for t in v if t is not None]
    if not x: return "none reached"
    s = f"{np.median(x):.5g} ({min(x):.5g} to {max(x):.5g})"
    if len(x) < len(v): s += f"; {len(v)-len(x)} of {len(v)} never"
    return s
res = {"alone_sum": {}, "fixed_order": {}, "chooser": {}}
for T, tag in (("090", "090"), ("095", "095")):
    al = [L("alone", s) for s in SEEDS]
    res["alone_sum"]["games_all_four_" + tag] = [a["all_0." + tag[1:] if False else ("all_0.9" if tag == "090" else "all_0.95")] for a in al if a]
    for arm, mode in (("fixed_order", "fixed"), ("chooser", "chooser")):
        rs = [L(mode + tag, s) for s in SEEDS]; rs = [r for r in rs if r]
        res[arm]["games_all_four_" + tag] = [r["games_all_four"] for r in rs]
        res[arm]["games_played_" + tag] = [r["total_games"] for r in rs]
        res[arm]["exposures_" + tag] = [r["rows"] for r in rs]
        for n in NAMES:
            res[arm][f"final_{n}_{tag}"] = [r["final_scores"][n] for r in rs]
        res[arm]["forgotten_max_" + tag] = [max(r["peak_scores"][n] - r["final_scores"][n] for n in NAMES) for r in rs]
        if arm == "chooser":
            res[arm]["revisits_" + tag] = [r["revisits"] for r in rs]
    if tag == "090":
        res["alone_sum"]["exposures_090"] = [a["rows_0.9"] for a in al if a]
for k in sorted({k for a in res.values() for k in a}):
    print(k, "|", " | ".join(f"{a}: {fmt(res[a][k])}" if k in res[a] else f"{a}: -" for a in res))
if "--report" in sys.argv:
    from swarm import protocol
    protocol.report("exp-142-games-several-games-one-network", {"arms": res}, agent="games", notes="per-run files swarm/agents/games/runs12/exp142/; chooser095 v1 discarded (see handoff)")
