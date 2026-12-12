"""v006: do regions form? After 32 tasks of three clearly different skills, do hidden nodes with similar vectors group by skill?

Tasks (6 inputs, a = x0..x2 and b = x3..x5 as 3-bit numbers, signed code, complete question lists), 32 per run in a random order:
  skill 0 (11 tasks): random logic on a only,   skill 1 (11 tasks): random logic on b only,
  skill 2 (10 tasks): arithmetic and comparison of a and b (a>b, a+b bit j, a*b bit j, ...).
Per node h its vector is V[h, :] (attribution record per task). Statistics:
  share[h, s]  = the node's attribution summed over the tasks of skill s, each task's column first divided by its largest entry and then each skill
                 by its number of tasks, then the row divided by its sum (how the node's reliance divides over the three skills).
  specialisation = mean over nodes of max_s share[h, s]   (1/3 = no preference; 1 = every node serves one skill).
  null: the same statistic with the skill labels shuffled over tasks (same group sizes), 300 shuffles; p = share of shuffles with specialisation at least as large.
  clusters: k-means (k = 3, 20 starts, lowest inertia) on the unit-length rows of the task-normalised V; reported with the mean share per skill and
            the share of the cluster's input weight that lands on the a-inputs.
  tasks side: mean cosine between the columns of V (over nodes) of two tasks of the same skill and of different skills.
"""
import argparse, json, sys, time
import numpy as np
from vrun import *
from swarm_import import protocol

EXP = "v006-regions"
SEEDS = list(range(8000, 8010))
ARMS = {"freeze_all": dict(wiring="all", protection="freeze"), "freeze_inputs": dict(wiring="inputs", protection="freeze"),
        "open_vec": dict(wiring="all", protection="vec", lam=1000.0)}


def kmeans(X, k, rng, starts=20, iters=50):
    best, bl = None, None
    for _ in range(starts):
        c = X[rng.choice(len(X), k, replace=False)].copy()
        for _ in range(iters):
            d = ((X[:, None, :] - c[None]) ** 2).sum(2)
            lab = d.argmin(1)
            for j in range(k):
                if (lab == j).any():
                    c[j] = X[lab == j].mean(0)
        inertia = float(((X - c[lab]) ** 2).sum())
        if best is None or inertia < best:
            best, bl = inertia, lab.copy()
    return bl


def share_matrix(Vn, skill, S=3):
    out = np.zeros((Vn.shape[0], S))
    for s in range(S):
        cols = np.where(skill == s)[0]
        out[:, s] = Vn[:, cols].sum(1) / max(len(cols), 1)
    return out / (out.sum(1, keepdims=True) + 1e-12)


def analyse(net, skill, rng, n_in=6):
    H = net.H
    V = net.V[:H, :]
    Vn = V / (V.max(0, keepdims=True) + 1e-12)
    sh = share_matrix(Vn, skill)
    spec = float(sh.max(1).mean())
    null = []
    for _ in range(300):
        null.append(float(share_matrix(Vn, rng.permutation(skill)).max(1).mean()))
    null = np.array(null)
    p = float((null >= spec).mean())
    U = Vn / (np.linalg.norm(Vn, axis=1, keepdims=True) + 1e-12)
    lab = kmeans(U, 3, rng) if H >= 3 else np.zeros(H, int)
    # input weight on a-inputs for each node
    Wm = np.abs(net.W * net.M)
    wa = np.array([Wm[0:3, net.h_idx(h)].sum() / (Wm[0:6, net.h_idx(h)].sum() + 1e-12) for h in range(H)])
    clusters = []
    for j in range(3):
        mk = lab == j
        clusters.append(dict(size=int(mk.sum()), share=[float(v) for v in sh[mk].mean(0)] if mk.any() else [0, 0, 0],
                             a_input_weight=float(wa[mk].mean()) if mk.any() else None))
    # tasks side
    Vt = V / (np.linalg.norm(V, axis=0, keepdims=True) + 1e-12)
    cos = Vt.T @ Vt
    same, diff = [], []
    for i in range(len(skill)):
        for j in range(i + 1, len(skill)):
            (same if skill[i] == skill[j] else diff).append(cos[i, j])
    # dominant skill per node, and how it divides: number of nodes per dominant skill
    dom = sh.argmax(1)
    return dict(hidden=H, spec=spec, null_mean=float(null.mean()), p=p, clusters=clusters, cos_same=float(np.mean(same)), cos_diff=float(np.mean(diff)),
                dominant_counts=[int((dom == s).sum()) for s in range(3)],
                cluster_purity=float(sum(max(((lab == j) & (dom == s)).sum() for s in range(3)) for j in range(3)) / max(H, 1)),
                a_weight_by_dominant=[float(wa[dom == s].mean()) if (dom == s).any() else None for s in range(3)])


def one(arm, seed):
    Y, skill = structured_tasks(np.random.default_rng(10_000 + seed))
    kw = dict(ARMS[arm]); w = kw.pop("wiring"); pr = kw.pop("protection")
    r, net = run_sequence(seed, Y, 6, wiring=w, protection=pr, **kw)
    o = analyse(net, skill, np.random.default_rng(seed))
    o["kept"] = r["snaps"][32]["kept"]
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pilot", action="store_true"); a = ap.parse_args()
    seeds = list(range(0, 4)) if a.pilot else SEEDS
    pred = {"all": []}
    for arm in ARMS:
        pred["all"].append({"measure": "spec_minus_null", "arm": arm, "is": ">=", "value": 0.10, "stat": "median"})
        pred["all"].append({"measure": "cos_gap", "arm": arm, "is": ">=", "value": 0.10, "stat": "median"})
    if not a.pilot and EXP not in protocol.experiments():
        protocol.register(dict(
            id=EXP, agent="vectors",
            question="After 32 tasks from three clearly different skills, do hidden nodes with similar vectors fall into groups that match the skills?",
            hypothesis="Yes: the mean over nodes of the largest share of a node's reliance that falls on one skill exceeds what shuffled skill labels give by at least 0.10, and the vectors of two tasks of the same skill are more alike (cosine) than those of two tasks of different skills by at least 0.10 (medians over 10 runs, each of the three protection settings). Refuted if either gap is below 0.10 in any setting.",
            prediction=pred, arms={k: str(v) for k, v in ARMS.items()}, tasks=["struct6_x32"], representation="signed, complete question lists, one output node per task",
            seeds=seeds, budget={"max_steps_per_task": 3000, "max_hidden": 64},
            command="cd growing_networks/work/vectors && taskset -c 4 ../../../.venv/bin/python v006_regions.py", script="growing_networks/work/vectors/v006_regions.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"]), follows=["v002-wiring-by-vector"]))
    res = {"arms": {}}
    for arm in ARMS:
        A = res["arms"].setdefault(arm, {})
        t0 = time.time(); allc = []
        for s in seeds:
            o = one(arm, s)
            o["spec_minus_null"] = o["spec"] - o["null_mean"]; o["cos_gap"] = o["cos_same"] - o["cos_diff"]
            allc.append(o["clusters"])
            for k, v in o.items():
                if k != "clusters":
                    A.setdefault(k, []).append(v)
            A.setdefault("clusters", []).append(o["clusters"])
        md = lambda k: float(np.median(A[k]))
        print(f"{arm:14s} hidden {md('hidden'):.0f} kept {np.mean(A['kept']):.1f}/32 specialisation {md('spec'):.3f} (shuffled {md('null_mean'):.3f}, p<0.05 in {sum(p < 0.05 for p in A['p'])} of {len(seeds)} runs) "
              f"cos same {md('cos_same'):.2f} diff {md('cos_diff'):.2f} purity {md('cluster_purity'):.2f} {time.time()-t0:.0f}s", flush=True)
        # one table for the first run
        for j, c in enumerate(A["clusters"][0]):
            print(f"    run {seeds[0]} cluster {j}: {c['size']:2d} nodes, share of reliance on skill 0/1/2 = {c['share'][0]:.2f}/{c['share'][1]:.2f}/{c['share'][2]:.2f}, input weight on a-inputs {c['a_input_weight']}")
    if not a.pilot:
        j = protocol.judge(pred, res)
        print("verdict:", j["verdict"], [(q["arm"], q["measure"], p["verdict"], p.get("left")) for q, p in zip(pred["all"], j["parts"])])
        protocol.report(EXP, res)
        json.dump(res, open("v006_results.json", "w"))


if __name__ == "__main__":
    main()
