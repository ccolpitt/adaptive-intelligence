"""gr022: four skills (same_ab, same_bc, same_ac, parity3; proven smallest shared network 3 hidden nodes, 31 connections)
in three nodes, at under ten times the work of one skill per node.

All arms use the non-fading error ('ce') and the stall rule 'no fall in the number of wrong questions for 100 steps',
except the control arms marked core_error. Representation signed. Work = connection uses (see r3grow.py).
Skill order: the fixed order of round two, and a random order per seed (half of the seeds each)."""
import argparse, json, time
import numpy as np
from r3grow import *
from share import protocol
from ma2 import SAME_AB, SAME_BC, SAME_AC, PARITY3

EXP = "gr022-cheap-sharing-four-skills"
SEEDS = list(range(4000, 4020))
SEQ = [SAME_AB, SAME_BC, SAME_AC, PARITY3]


def number_of(task):
    """truth-table number as in tasks.boolean_function"""
    return sum((1 << k) for k, (_, w) in enumerate(task.cases) if w[0])


NUMS = [number_of(t) for t in SEQ]
ARMS = {
    "one_skill_per_node": ("seq", "apart", dict()),
    "freeze_and_read": ("seq", "freeze_read", dict()),
    "freeze_rethink": ("seq", "freeze_rethink", dict(rethink_mode="restart", rethink_tries=2, rethink_steps=300)),
    "freeze_rethink_keep_old_strengths": ("seq", "freeze_rethink", dict(rethink_steps=600)),
    "freeze_rethink_core_error": ("seq", "freeze_rethink", dict(mode="sq", rethink_mode="restart", rethink_tries=2, rethink_steps=300, rethink_rule="sgd", rethink_rate=0.5)),
    "joint_from_start": ("joint", None, dict()),
    "joint_fixed_3_nodes": ("joint3", None, dict()),
}


def order_for(seed):
    if seed % 2 == 0:
        return list(NUMS)
    return [NUMS[i] for i in np.random.default_rng(seed).permutation(4)]


def run(arm, seed):
    kind, ra, kw = ARMS[arm]
    nums = order_for(seed)
    if kind == "seq":
        r, net = run_many(ra, seed, n_in=3, n_skills=4, marks=(1, 2, 3, 4), nums=nums, max_hidden=12, **kw)
        return dict(hidden=r["hidden"], kept=r["kept_mean"], all_kept=r["all_kept"] if r["mastered_each"] else 0, work=r["work"], conn=r["connections"],
                    mastered=r["mastered_each"], rethinks=r["rethinks"], wins=r["rethink_wins"])
    if kind == "joint":
        r, net = run_joint(seed, n_in=3, n_skills=4, nums=nums, max_hidden=12, **kw)
        return dict(hidden=r["hidden"], kept=r["kept_mean"], all_kept=r["all_kept"], work=r["work"], conn=r["connections"], mastered=r["mastered"], rethinks=0, wins=0)
    if kind == "joint3":
        rng = np.random.default_rng(seed)
        tk = [boolfun(3, k) for k in nums]
        use_rep("signed")
        x = REPX.inputs(tk[0]); Y = np.stack([REPX.targets(t)[:, 0] for t in tk], 1)
        net = fresh_x(3, 4, rng)
        for _ in range(3):
            add_connected_node(net, rng, scale=0.3)
        led = Ledger()
        st = learn(net, tk, [0, 1, 2, 3], rng, led, mode="ce", rule="adam", rate=0.02, max_steps=6000, grow=False, x=x, Y=Y)
        k = kept_all(net, x, Y, 4)
        return dict(hidden=3, kept=float(np.mean(k)), all_kept=int(min(k) == 1.0), work=led.work, conn=net.n_connections, mastered=int(st is not None), rethinks=0, wins=0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    pred = {"all": [
        {"measure": "hidden", "arm": "joint_from_start", "is": "<=", "value": 3, "stat": "median"},
        {"measure": "all_kept", "arm": "joint_from_start", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "work", "arm": "joint_from_start", "is": "<", "than_arm": "one_skill_per_node", "times": 10.0, "stat": "median"},
        {"measure": "hidden", "arm": "freeze_rethink", "is": "<=", "value": 3, "stat": "median"},
        {"measure": "all_kept", "arm": "freeze_rethink", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "work", "arm": "freeze_rethink", "is": "<", "than_arm": "one_skill_per_node", "times": 10.0, "stat": "median"},
        {"measure": "hidden", "arm": "freeze_and_read", "is": ">=", "value": 4, "stat": "median"},
        {"measure": "all_kept", "arm": "freeze_rethink", "is": ">", "than_arm": "freeze_rethink_core_error", "stat": "mean"},
        {"measure": "hidden", "arm": "freeze_rethink_keep_old_strengths", "is": ">=", "value": 4, "stat": "median"},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="Can four skills (same_ab, same_bc, same_ac, parity3) share three hidden nodes at under ten times the work (connection uses) of one skill per node, with the non-fading error?",
            hypothesis="With the non-fading error, teaching the four skills together from the start with growth ends at 3 hidden nodes with all four kept on at least 90% of seeds, at under 10 times the work of one skill per node (whose work is small, but whose size is 4); a rethink before growing in a sequence (hidden strengths redrawn, all skills so far taught together for 300 steps, twice, before a node is added) also reaches 3 nodes at under 10 times that work; the core error does not keep all four as often; a rethink that keeps the old strengths does not get below 4; freeze-and-read alone stays at 4.",
            prediction=pred, arms={k: f"{v[0]} {v[1]} {v[2]}" for k, v in ARMS.items()},
            tasks=[t.name for t in SEQ], representation="signed@0.1", seeds=SEEDS,
            budget={"max_steps_per_skill": 4000, "joint_steps": 20000, "rethink_steps": 600, "max_hidden": 12, "orders": "fixed order on even seeds, random order on odd seeds"},
            command="cd growing_networks/work/growth && python gr022_cheap_sharing.py", script="growing_networks/work/growth/gr022_cheap_sharing.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr012-sharing-four-skills", "gr016-rethink-before-growing", "gr020-wall-one-fixed-size"]))
    res = {"arms": {}}
    for arm in ARMS:
        t0 = time.time(); A = res["arms"].setdefault(arm, {})
        for s in SEEDS:
            r = run(arm, s)
            for k, v in r.items():
                A.setdefault(k, []).append(v)
        print(f"{arm:26s} hidden {np.bincount(A['hidden']).tolist()} mastered {sum(A['mastered'])}/{len(SEEDS)} all kept {sum(A['all_kept'])}/{len(SEEDS)} "
              f"conn median {np.median(A['conn']):.0f} work median {np.median(A['work']):.3e} rethinks {np.mean(A['rethinks']):.1f} wins {np.mean(A['wins']):.1f} {time.time()-t0:.0f}s", flush=True)
    base = np.median(res["arms"]["one_skill_per_node"]["work"])
    print("work relative to one skill per node:", {k: round(float(np.median(v["work"]) / base), 2) for k, v in res["arms"].items()})
    j = protocol.judge(pred, res); print("verdict:", j["verdict"], [(p.get("measure"), p["verdict"], p.get("left"), p.get("right")) for p in j["parts"]])
    if not a.dry:
        protocol.report(EXP, res); json.dump(dict(res=res), open("gr022_results.json", "w"))


if __name__ == "__main__":
    main()
