"""gr012: four skills (same_ab, same_bc, same_ac, parity3) on one network. Which rules protect old skills
AND let skills share hidden nodes? Proven smallest: 3 hidden nodes (tasks agent, verify_multi.py)."""
import argparse, json, os, time
import numpy as np
from share import *

EXP = "gr012-sharing-four-skills"
SEEDS = list(range(1000, 1020))
ARMS = {
    "plain": "skills learned in order, each trained alone; new node when stalled (round-two fixed trainer); nothing protected",
    "freeze_read": "round-one rule: before each new skill freeze the incoming connections of every hidden node whose silencing lowers an old skill; new skill may read them",
    "graded": "plasticity into a node = 1 minus its largest silencing drop (0.5 for a node that is needed): lowered in proportion to dependence, not all-or-nothing",
    "pull_freeze": "freeze nodes whose one-pass sensitivity (sum of |d old output / d connection| over a node's incoming connections, max over old skills) exceeds 5% of the largest",
    "keep_apart": "all old nodes frozen, new node fed by inputs only, new output may not read old nodes (search agent's s000 rule)",
    "plain_prune": "plain, then joint removal: each hidden node, then each connection, kept removed if all four skills are re-mastered within 300 joint steps",
    "plain_merge": "plain, then merge two hidden nodes whose answers correlate above 0.9 in absolute value (kept if re-mastered within 300 joint steps)",
    "joint": "all four skills trained together from the start with the growth rule (cap 6 nodes)",
    "cap_freeze": "freeze_read with a cap of 3 hidden nodes (a skill that stalls on the full network is simply not learned)",
    "cap_unfreeze": "cap 3; when stalled on the full network unfreeze the least depended-on node and revisit only the skills that depend on it",
    "cap_rethink": "cap 3, freeze_read while room; when the new skill stalls on the full network unfreeze every node and train all skills so far jointly at rate 0.2 (up to 12000 steps, no growth)",
    "cap_rethink_plain": "cap_rethink without the freezing while room",
}
MEAS = ["mastered_each", "kept_mean", "kept_min", "all_kept", "hidden", "connections", "conn_nonzero", "examples", "extra",
        "hidden_over_yard", "conn_over_yard"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--arms", default=",".join(ARMS)); a = ap.parse_args()
    seeds = SEEDS[:a.seeds]
    pred = {"all": [
        # protection
        {"measure": "kept_mean", "arm": "plain", "is": "<", "value": 0.999, "stat": "mean"},
        {"measure": "kept_mean", "arm": "freeze_read", "is": ">=", "value": 0.999, "stat": "mean"},
        {"measure": "kept_mean", "arm": "keep_apart", "is": ">=", "value": 0.999, "stat": "mean"},
        {"measure": "kept_mean", "arm": "graded", "is": ">=", "value": 0.999, "stat": "mean"},
        {"measure": "kept_mean", "arm": "pull_freeze", "is": ">=", "value": 0.999, "stat": "mean"},
        # no sequential rule shares: one node per skill
        {"measure": "hidden", "arm": "freeze_read", "is": ">=", "value": 3.9, "stat": "mean"},
        {"measure": "hidden", "arm": "keep_apart", "is": ">=", "value": 3.9, "stat": "mean"},
        {"measure": "hidden", "arm": "plain_prune", "is": ">=", "value": 3.5, "stat": "mean"},
        {"measure": "extra", "arm": "plain_merge", "is": "<", "value": 0.5, "stat": "mean"},
        {"measure": "mastered_each", "arm": "joint", "is": "<=", "value": 0.2, "stat": "mean"},
        # keep-apart is the cheapest in connections that carry weight
        {"measure": "conn_nonzero", "arm": "keep_apart", "is": "<", "than_arm": "freeze_read", "stat": "mean"},
        # rethink on the full network reaches the proven size and keeps all four
        {"measure": "hidden", "arm": "cap_rethink", "is": "<=", "value": 3, "stat": "max"},
        {"measure": "all_kept", "arm": "cap_rethink", "is": ">=", "value": 0.8, "stat": "mean"},
        {"measure": "examples", "arm": "cap_rethink", "is": ">", "than_arm": "freeze_read", "times": 10.0, "stat": "mean"},
        {"measure": "all_kept", "arm": "cap_freeze", "is": "<=", "value": 0.2, "stat": "mean"},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="For four skills (same_ab, same_bc, same_ac, parity3) on one network, which rules keep old skills, how many hidden nodes and connections do they end with against the proven three-node network, and what do they cost in examples?",
            hypothesis="Rules that learn one skill at a time (plain with the slip fixed, freezing, graded freezing, one-pass pull, keeping apart) keep skills but end with one hidden node per skill (4). Removing afterwards or merging does not reach 3. Training all four together from the start with growth fails. Only revisiting everything jointly at a low rate once the full network stalls reaches 3 nodes, at a cost of more than ten times the examples.",
            prediction=pred, arms=ARMS, tasks=[t.name for t in SEQ4], representation=REP.key, seeds=seeds,
            budget={"steps_per_skill": 5000, "max_hidden": 6, "cap": 3, "rate": 0.5, "rethink_rate": 0.2, "rethink_steps": 12000},
            command="cd growing_networks/work/growth && python gr012_sharing.py",
            script="growing_networks/work/growth/gr012_sharing.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr008-skill-sequence", "gr011-slip-fix"]))
    res = {"arms": {k: {} for k in ARMS}}
    cache = "gr012_cache.json"
    done = json.load(open(cache)) if os.path.exists(cache) else {}
    for arm in a.arms.split(","):
        if arm not in done:
            t0 = time.time()
            rr = [run_sequence(arm, s)[0] for s in seeds]
            done[arm] = {m: [r[m] for r in rr] for m in MEAS}
            json.dump(done, open(cache, "w"))
            print(f"{arm}: {time.time()-t0:.0f}s", flush=True)
        r = done[arm]
        res["arms"][arm] = r
        print(f"{arm:18s} mastered {np.mean(r['mastered_each']):.2f} kept {np.mean(r['kept_mean']):.3f} (worst {np.min(r['kept_min']):.2f}) all-kept {np.mean(r['all_kept']):.2f} "
              f"hidden {np.bincount(r['hidden']).tolist()} conn {np.median(r['connections']):.0f} nz {np.median(r['conn_nonzero']):.0f} examples median {np.median(r['examples']):.0f} extra {np.mean(r['extra']):.2f}", flush=True)
    if len(res["arms"]) == len(ARMS):
        j = protocol.judge(pred, res); print("verdict:", j["verdict"])
        if not a.dry:
            protocol.report(EXP, res); json.dump(res, open("gr012_results.json", "w"))


if __name__ == "__main__":
    main()
