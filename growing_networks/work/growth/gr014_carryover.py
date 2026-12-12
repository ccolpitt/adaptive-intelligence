"""gr014: carry-over as a number. Six related pairs (B can be read off a node A builds) and six unrelated pairs."""
import argparse, json
import numpy as np
from share2 import *

EXP = "gr014-carry-over"
SEEDS = list(range(1200, 1220))
ARMS = {"scratch": "B alone on a fresh network", "plain": "A then B, B trained alone, node when stalled",
        "freeze_read": "A then B, nodes A depends on frozen, B may read them",
        "keep_apart": "A then B, A's nodes frozen and unreadable by B, new node from inputs only"}
MEAS = ["steps", "mastered", "new_nodes", "a_kept"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    pred = {"all": [
        {"measure": "steps_rel", "arm": "freeze_read", "is": "<", "than_arm": "scratch", "times": 0.2, "stat": "mean"},
        {"measure": "steps_rel", "arm": "plain", "is": "<", "than_arm": "scratch", "times": 0.2, "stat": "mean"},
        {"measure": "steps_rel", "arm": "keep_apart", "is": ">=", "than_arm": "scratch", "times": 0.9, "stat": "mean"},
        {"measure": "steps_unrel", "arm": "freeze_read", "is": ">=", "than_arm": "scratch", "times": 0.9, "stat": "mean"},
        {"measure": "new_nodes_rel", "arm": "freeze_read", "is": "<", "value": 0.2, "stat": "mean"},
        {"measure": "new_nodes_rel", "arm": "keep_apart", "is": ">=", "value": 0.95, "stat": "mean"},
        {"measure": "a_kept", "arm": "plain", "is": ">=", "value": 0.999, "stat": "mean"},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="How many steps does a later skill B need after skill A, for rules that share nodes and rules that keep apart, when B is a function of what A built and when it is not?",
            hypothesis="Rules that let B read A's node learn related B in under a fifth of the steps scratch needs (new nodes about 0), and save nothing on unrelated B. Keeping apart saves nothing on either.",
            prediction=pred, arms=ARMS, tasks=sorted({t.name for p in list(REL.values()) + list(UNREL.values()) for t in p}), representation=REP.key, seeds=SEEDS,
            budget={"steps": 5000, "max_hidden": 6, "rate": 0.5}, command="cd growing_networks/work/growth && python gr014_carryover.py",
            script="growing_networks/work/growth/gr014_carryover.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr006-transfer"]))
    res = {"arms": {k: {} for k in ARMS}}
    table = {}
    for arm in ARMS:
        r = res["arms"][arm]
        for tag, group in (("rel", REL), ("unrel", UNREL)):
            per = {m: [] for m in MEAS}
            for pn, (A, B) in group.items():
                rr = [pair(arm, A, B, s) for s in SEEDS]
                for m in MEAS:
                    per[m].append([x[m] for x in rr])
                table[f"{arm}|{pn}"] = {m: float(np.mean([x[m] for x in rr])) for m in MEAS}
            for m in MEAS:   # per-seed value = mean over the six pairs
                r[f"{m}_{tag}"] = np.mean(per[m], axis=0).tolist()
        r["a_kept"] = [(x + y) / 2 for x, y in zip(r["a_kept_rel"], r["a_kept_unrel"])]
        print(arm, {k: round(float(np.mean(v)), 3) for k, v in r.items()}, flush=True)
    for k, v in table.items():
        print(k, {m: round(x, 2) for m, x in v.items()})
    r2 = {"arms": {k: {**v, "steps_rel": v["steps_rel"], "steps_unrel": v["steps_unrel"]} for k, v in res["arms"].items()}}
    j = protocol.judge(pred, r2); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, r2); json.dump(dict(res=r2, table=table), open("gr014_results.json", "w"))


if __name__ == "__main__":
    main()
