"""Writes the outcomes of l006, l007, l008, l009 to the experiment record (once each). Verdicts are computed by swarm/protocol.py.
Command: .venv/bin/python growing_networks/work/ladder/l6_report.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from swarm import protocol
R = json.loads((HERE / "l6_results.json").read_text())
for k in list(R):
    if k.startswith("climbc:") or k.startswith("climbnc:"):
        R[k.replace("climbc:", "climb:", 1).replace("climbnc:", "climbn:", 1)] = R[k]
S = range(200, 210)


def kept(rows):
    return 16 if all(r["mastered"] for r in rows) and rows[-1]["all_kept_at_end"] else sum(r["mastered"] for r in rows)


def alone(s):
    c = [R[f"alone:{k}:ce:20000|{s}"]["rows"] for k in ("flat", "deep")]
    return min(c, key=lambda rows: sum(r["P"] for r in rows))


def arm(a, with_ratio=False):
    d = dict(hidden_end=[], tasks_kept=[], ratio_P=[])
    for s in S:
        rows = R[f"{a}|{s}"]["rows"]
        d["hidden_end"].append(rows[-1]["hidden"]); d["tasks_kept"].append(kept(rows))
        d["ratio_P"].append(sum(r["P"] for r in rows) / sum(r["P"] for r in alone(s)))
    return d


which = sys.argv[1:] or ["l006-ce-climb", "l007-pilot-keep-best", "l008-shared-outputs-ladder", "l009-bracket-common-core"]
for i in which:
    if i == "l006-ce-climb":
        res = {"arms": {"climb_ce": arm("climb:all:all")}}
    elif i == "l007-pilot-keep-best":
        res = {"arms": {"climb_best": arm("climb:8:8"), "climb_all": arm("climb:all:all"),
                        "climb_best_noown": arm("climbn:8:8")}}
    elif i == "l008-shared-outputs-ladder":
        res = {"arms": {"shared_all": arm("shared:all:all"), "climb_all": arm("climb:all:all")}}
    else:
        O = json.loads((HERE / "l6_overlap.json").read_text())
        res = {"arms": {"climb_all": {"share_b4_also_b3": [v["b4_and_b3"] / max(1, v["b4"]) for v in O.values()]}}}
    e = protocol.report(i, res, agent="ladder")
    print(i, e["verdict"], e["judge"])
