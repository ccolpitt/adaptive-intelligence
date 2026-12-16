import json, sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
from swarm import protocol
D = "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs12/"
w = [json.load(open(f"{D}exp144/chooser090w-s{s}.json")) for s in range(12630, 12634)]
n = [json.load(open(f"{D}exp142/chooser090-s{s}.json")) for s in range(12610, 12614)]
res = {"chooser_wide": {"games_all_four_090": [r["games_all_four"] for r in w], "exposures": [r["rows"] for r in w], "work": [r["work"] for r in w]},
       "chooser_small": {"games_all_four_090": [r["games_all_four"] for r in n], "exposures": [r["rows"] for r in n], "work": [r["work"] for r in n]}}
print(res)
protocol.report("exp-144-games-wider-network-for-four-games", {"arms": res}, agent="games", notes="per-run files swarm/agents/games/runs12/exp144/")
r = protocol.experiments()
for k in ("exp-142-games-several-games-one-network", "exp-144-games-wider-network-for-four-games"):
    print(k, r[k]["result"]["verdict"], [p.get("verdict") for p in r[k]["result"]["judge"]["parts"]])
