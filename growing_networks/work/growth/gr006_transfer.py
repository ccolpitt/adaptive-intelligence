"""gr006: does knowing A make B cheaper? Related and unrelated B after the same A (same_ab)."""
import argparse, json
from ma import *

EXP = "gr006-transfer"
SEEDS = list(range(400, 420))
T = {
    "different_ab": boolean_task("different_ab", 3, lambda a, b, c: a != b, "opposite of same_ab"),
    "same_ab_and_c": boolean_task("same_ab_and_c", 3, lambda a, b, c: (a == b) and c),
    "same_ab_or_c": boolean_task("same_ab_or_c", 3, lambda a, b, c: (a == b) or c),
    "same_ab_xor_c": boolean_task("same_ab_xor_c", 3, lambda a, b, c: (a == b) != c),
    "same_bc": SAME_BC,
    "or3": OR3,
}
A_TASK = SAME_AB
ARMS = {
    "scratch": "B learned on a fresh network, gate+aligned grow rule",
    "after_A": "B learned after A, nothing protected; gate+aligned grow rule",
    "after_A_frozen": "B learned after A with A's hidden nodes (dependence > 0) frozen; gate+aligned grow rule, no node added in advance",
}


def run(arm, tn, seed):
    tb = T[tn]
    rng = np.random.default_rng(seed)
    net = fresh(3, 2, rng)
    if arm != "scratch":
        st = train_mt(net, {0: A_TASK}, rng, aligned=True, connect_all=True)
        assert st is not None
        if arm == "after_A_frozen":
            for n, imp in importance(net, A_TASK, 0).items():
                if imp > 0:
                    set_plasticity_into(net, n, 0.0)
    h0 = net.n_hidden
    steps = train_mt(net, {1: tb}, rng, aligned=True, connect_all=True)
    return dict(steps=steps, new_nodes=net.n_hidden - h0, a_kept=score_col(net, A_TASK, 0) if arm != "scratch" else None,
                examples=None if steps is None else steps * len(tb.cases))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    pred = {"all": (
        [{"measure": f"steps:{t}", "arm": "after_A_frozen", "is": "<", "than_arm": "scratch", "times": 0.2} for t in ("different_ab", "same_ab_and_c", "same_ab_or_c")]
        + [{"measure": f"new_nodes:{t}", "arm": "after_A_frozen", "is": "<=", "value": 0, "stat": "max"} for t in ("different_ab", "same_ab_and_c", "same_ab_or_c")]
        + [{"measure": "steps:same_bc", "arm": "after_A_frozen", "is": ">=", "than_arm": "scratch", "times": 0.9},
           {"measure": "a_kept:same_ab_and_c", "arm": "after_A_frozen", "is": ">=", "value": 0.99, "stat": "mean"}])}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="After learning same_ab, is a related B (a function of same_ab) learned in fewer examples than from scratch, and is an unrelated B (same_bc) not helped?",
            hypothesis="If B is readable from a node A already built (different_ab, same_ab AND c, same_ab OR c), a frozen A node lets B be learned with no new node and a small fraction of the examples. If B needs a feature A does not have (same_bc), there is no saving.",
            prediction=pred, arms=ARMS, tasks=["same_ab"] + list(T), representation=REP.key, seeds=SEEDS,
            budget={"steps": 5000, "max_hidden": 6, "rate": 0.5},
            command="cd growing_networks/work/growth && python gr006_transfer.py",
            script="growing_networks/work/growth/gr006_transfer.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr003-second-skill", "gr005-aligned-new-node"]))
    res = {"arms": {k: {} for k in ARMS}}
    for arm in ARMS:
        for tn in T:
            rr = [run(arm, tn, s) for s in SEEDS]
            for m in ("steps", "new_nodes", "a_kept", "examples"):
                res["arms"][arm][f"{m}:{tn}"] = [r[m] for r in rr]
    for tn in T:
        print(tn)
        for arm in ARMS:
            r = res["arms"][arm]
            st = sorted(np.inf if s is None else s for s in r[f"steps:{tn}"])
            ak = [v for v in r[f"a_kept:{tn}"] if v is not None]
            print(f"  {arm:<15} B mastered {sum(s is not None for s in r['steps:'+tn])}/20 median steps {st[len(st)//2]} (examples {st[len(st)//2]*8}) new nodes {np.bincount(r['new_nodes:'+tn]).tolist()} A kept {np.mean(ak) if ak else '-'}")
    j = protocol.judge(pred, res); print("verdict:", j["verdict"])
    if not a.dry:
        protocol.report(EXP, res); json.dump(res, open("gr006_results.json", "w"))


if __name__ == "__main__":
    main()
