import json, sys
import numpy as np
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
D = "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs12/exp143/"
SEEDS = range(12620, 12626)
ARMS = {"A": "A_from_nothing", "B10": "B10k", "B30": "B30k", "B100": "B100k"}
def g(r):
    c = r["game"]["cross"].get("0.9"); return c
res = {}
for a, n in ARMS.items():
    rs = [json.load(open(f"{D}{a}-s{s}.json")) for s in SEEDS]
    d = {}
    d["parts_exposures"] = [r["parts_exposures"] for r in rs]
    d["parts_heldback_min"] = [min(r["parts"]["heldback"]) if "parts" in rs[0] else None for r in rs]
    d["score_before_game"] = [r["score_before_game"] for r in rs]
    d["games_to_090"] = [g(r)[0] if g(r) else None for r in rs]
    d["game_rows_to_090"] = [g(r)[1] if g(r) else None for r in rs]
    d["total_rows_to_090"] = [(g(r)[1] + r["parts_exposures"]) if g(r) else None for r in rs]
    d["score_after_later_game"] = [r.get("first_score_after_later") for r in rs]
    d["rows_to_relearn_090"] = [r.get("again", {}).get("rows") for r in rs]
    res[n] = d
def fmt(v):
    x = [t for t in v if t is not None]
    if not x: return "none reached"
    s = f"{np.median(x):.4g} ({min(x):.4g} to {max(x):.4g})"
    if len(x) < len(v): s += f"; {len(v)-len(x)} of {len(v)} never"
    return s
keys = list(res["B10k"])
print("measure | " + " | ".join(res))
for k in keys:
    print(k, "|", " | ".join(fmt(res[n][k]) for n in res))
if "--report" in sys.argv:
    from swarm import protocol
    protocol.report("exp-143-games-how-few-part-exposures", {"arms": res}, agent="games", notes="per-run files swarm/agents/games/runs12/exp143/")
