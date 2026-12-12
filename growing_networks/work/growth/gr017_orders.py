"""gr017: does the rethink-when-full rule depend on the order of the four skills? Random order per seed, cap 3."""
import argparse, json, time
import numpy as np
from share import *

EXP = "gr017-rethink-any-order"
SEEDS = list(range(1500, 1520))
ARMS = {"cap_freeze": "cap 3, freeze-and-read, a skill that stalls on the full network is not learned (control)",
        "cap_rethink": "cap 3, freeze-and-read while room; on a stall at the cap unfreeze everything and train all skills so far jointly at rate 0.2 (12000 steps max)"}
MEAS = ["mastered_each", "kept_mean", "kept_min", "all_kept", "hidden", "conn_nonzero", "examples", "extra"]


def order(seed):
    r = np.random.default_rng(seed + 11)
    return [SEQ4[i] for i in r.permutation(4)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    pred = {"all": [
        {"measure": "hidden", "arm": "cap_rethink", "is": "<=", "value": 3, "stat": "max"},
        {"measure": "all_kept", "arm": "cap_rethink", "is": ">=", "value": 0.8, "stat": "mean"},
        {"measure": "all_kept", "arm": "cap_freeze", "is": "<=", "value": 0.3, "stat": "mean"},
        {"measure": "all_kept", "arm": "cap_rethink", "is": ">", "than_arm": "cap_freeze", "stat": "mean"},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="Does the rethink-when-full rule reach three hidden nodes with all four skills kept whatever the order the skills arrive in?",
            hypothesis="Yes: with a cap of 3 and the four skills in a random order per seed, rethinking when the newest skill stalls on the full network keeps all four on at least 80% of seeds; the same cap without rethinking keeps all four on at most 30%.",
            prediction=pred, arms=ARMS, tasks=[t.name for t in SEQ4], representation=REP.key, seeds=SEEDS,
            budget={"steps_per_skill": 5000, "cap": 3, "rethink_rate": 0.2, "rethink_steps": 12000},
            command="cd growing_networks/work/growth && python gr017_orders.py", script="growing_networks/work/growth/gr017_orders.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr012-sharing-four-skills"]))
    res = {"arms": {k: {} for k in ARMS}}
    for arm in ARMS:
        t0 = time.time()
        rr = [run_sequence(arm, s, seq=order(s))[0] for s in SEEDS]
        res["arms"][arm] = {m: [r[m] for r in rr] for m in MEAS}
        r = res["arms"][arm]
        print(f"{arm:12s} mastered {np.mean(r['mastered_each']):.2f} kept {np.mean(r['kept_mean']):.3f} worst {np.min(r['kept_min']):.2f} all-kept {np.mean(r['all_kept']):.2f} hidden {np.bincount(r['hidden']).tolist()} "
              f"nz {np.median(r['conn_nonzero']):.0f} examples {np.median(r['examples']):.0f}  {time.time()-t0:.0f}s", flush=True)
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res); json.dump(res, open("gr017_results.json", "w"))


if __name__ == "__main__":
    main()
