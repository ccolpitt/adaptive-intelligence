"""Analyse exp-141 (two-arm test). usage: analyze141.py [--report]"""
import json, sys, glob
import numpy as np
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
D = "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/games/runs12/exp141/"
SEEDS = range(12600, 12606)
ARMS = {"A": "A_from_nothing", "B": "B_parts_first", "C": "C_coinflip_parts"}
INF = None


def load(a):
    return [json.load(open(f"{D}{a}-s{s}.json")) for s in SEEDS]


def get(r, key):
    g = r.get("game", {})
    c = g.get("cross", {}).get("0.9")
    if key == "game_rows_to_090": return c[1] if c else None
    if key == "games_to_090": return c[0] if c else None
    if key == "total_rows_to_090": return (c[1] + r["parts_exposures"]) if c else None
    if key == "score_before_game": return r["score_before_game"]
    if key == "score_after_later_game": return r.get("first_score_after_later")
    if key == "share_kept_after_later_game": return r.get("durability_share_of_before")
    if key == "rows_to_relearn_090": return r.get("again", {}).get("rows")
    if key == "relearning_saving": return r.get("relearning_saving")
    if key == "later_game_rows_to_090": return r.get("later", {}).get("cross", {}).get("0.9", [None, None])[1]


KEYS = ["score_before_game", "games_to_090", "game_rows_to_090", "total_rows_to_090", "later_game_rows_to_090",
        "score_after_later_game", "share_kept_after_later_game", "rows_to_relearn_090", "relearning_saving"]
res = {}
for a, name in ARMS.items():
    rs = load(a)
    res[name] = {k: [get(r, k) for r in rs] for k in KEYS}
    res[name]["parts_exposures"] = [r["parts_exposures"] for r in rs]
    if a == "B":
        res[name]["parts_heldback_min"] = [min(r["parts"]["heldback"]) for r in rs]
        res[name]["make_four_right"] = [r["parts"]["make_four_right"] for r in rs]
        res[name]["stop_four_right"] = [r["parts"]["stop_four_right"] for r in rs]


def fmt(v):
    x = [t for t in v if t is not None]
    if not x: return "none reached"
    s = f"{np.median(x):.4g} ({min(x):.4g} to {max(x):.4g})"
    if len(x) < len(v): s += f"; {len(v) - len(x)} of {len(v)} never"
    return s


lines = []
for k in KEYS + ["parts_exposures", "parts_heldback_min", "make_four_right", "stop_four_right"]:
    row = [k]
    for name in ARMS.values():
        row.append(fmt(res[name][k]) if k in res[name] else "-")
    lines.append(" | ".join(row))
print("measure | A | B | C\n" + "\n".join(lines))
for name in ARMS.values():
    print(name, "per-seed game rows:", res[name]["game_rows_to_090"])
if "--report" in sys.argv:
    from swarm import protocol
    protocol.report("exp-141-games-parts-first-four-in-a-row", {"arms": res}, agent="games",
                    notes="Tables in swarm/agents/games/handoff-round12.md; per-run files swarm/agents/games/runs12/exp141/")
