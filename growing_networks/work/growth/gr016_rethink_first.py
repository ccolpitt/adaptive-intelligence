"""gr016: a rethink rule that needs no node cap. When the newest skill stalls, first try to fit it by training
every skill so far jointly (everything unfrozen, rate 0.2, up to 8000 steps, no growth); add a node only if that fails."""
import argparse, json, time
import numpy as np
from share import *

EXP = "gr016-rethink-before-growing"
SEEDS = list(range(1400, 1410))
ARMS = {"freeze_read": "round-one rule, one skill at a time, node when stalled (control)",
        "rethink_first": "freeze-and-read while learning; at each stall try a joint rethink of all skills so far (rate 0.2, 8000 steps, no growth) before adding a node; cap 6"}
MEAS = ["mastered_each", "kept_mean", "kept_min", "all_kept", "hidden", "conn_nonzero", "examples", "extra", "wins"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    pred = {"all": [
        {"measure": "hidden", "arm": "rethink_first", "is": "<", "than_arm": "freeze_read", "stat": "mean"},
        {"measure": "hidden", "arm": "rethink_first", "is": "<=", "value": 3.5, "stat": "mean"},
        {"measure": "all_kept", "arm": "rethink_first", "is": ">=", "value": 0.8, "stat": "mean"},
        {"measure": "mastered_each", "arm": "rethink_first", "is": ">=", "value": 0.8, "stat": "mean"},
        {"measure": "examples", "arm": "rethink_first", "is": ">", "than_arm": "freeze_read", "times": 10.0, "stat": "mean"},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="Without being told the node cap, does trying a joint rethink at each stall before adding a node reach fewer nodes than learning one skill at a time, and at what cost?",
            hypothesis="Trying a joint rethink first ends with fewer than four nodes on the four skills (3 or fewer on average 3.5 or less), keeps all four skills on at least 80% of seeds and masters each on at least 80%, and costs more than ten times the examples. Pilot (seed 0 only, budget 12000) showed it can win with 2 nodes on the three equality skills and then fail on parity because the network is left saturated, so the prediction is uncertain.",
            prediction=pred, arms=ARMS, tasks=[t.name for t in SEQ4], representation=REP.key, seeds=SEEDS,
            budget={"steps_per_skill": 5000, "max_hidden": 6, "rethink_rate": 0.2, "rethink_steps": 8000},
            command="cd growing_networks/work/growth && python gr016_rethink_first.py",
            script="growing_networks/work/growth/gr016_rethink_first.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr012-sharing-four-skills"]))
    res = {"arms": {k: {} for k in ARMS}}
    for arm in ARMS:
        t0 = time.time()
        rr = [run_sequence("freeze_read", s)[0] if arm == "freeze_read" else run_rethink_first(s, budget=8000)[0] for s in SEEDS]
        res["arms"][arm] = {m: [r.get(m, 0) for r in rr] for m in MEAS}
        r = res["arms"][arm]
        print(f"{arm:14s} mastered {np.mean(r['mastered_each']):.2f} kept {np.mean(r['kept_mean']):.3f} all-kept {np.mean(r['all_kept']):.2f} hidden {np.bincount(r['hidden']).tolist()} "
              f"nz {np.median(r['conn_nonzero']):.0f} examples {np.median(r['examples']):.0f} tries {np.mean(r['extra']):.1f} wins {np.mean(r['wins']):.1f}  {time.time()-t0:.0f}s", flush=True)
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res); json.dump(res, open("gr016_results.json", "w"))


if __name__ == "__main__":
    main()
