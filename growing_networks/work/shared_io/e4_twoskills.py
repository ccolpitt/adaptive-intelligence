"""s004: two skills, one yes/no output node. Skill A: 8 logic tasks. Skill B: 8 yes/no tasks on two
small numbers (0..3). One network, one question input of 9 nodes (3 logic + 6 number), one output
node (in the control, one per task). Do the two skills end up using different parts of the network?

A node 'is used by' a task if setting that hidden node's contribution to zero lowers the task's
accuracy (ablation effect D(v,T) > 0, wiki/Formal definitions.md). Same definition for every arm.
Selectivity of node v = |share of logic tasks that use v - share of number tasks that use v|,
between 0 (both skills use it equally) and 1 (only one skill does). Null: same number computed
with the 16 task labels shuffled between the skills (average of 200 shuffles).

Run: taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e4_twoskills.py [--table | --picture]
"""
import argparse, json, sys, statistics as st
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import sio

ARMS = ["sep", "inputs", "gate", "gates", "vector", "vectors"]
H = 16
SEEDS = list(range(10))
OUT = HERE / "e4_runs.jsonl"


def tasks_all():
    return sio.TASKS8 + sio.number_tasks()


def ablation_matrix(net, X, Y, tid, base_acc):
    """used[task, node] = accuracy of the task drops when the node's output is cut."""
    used = np.zeros((net.T, net.H), dtype=bool)
    w2 = net.p["W2"].detach().clone()
    for v in range(net.H):
        with torch.no_grad():
            net.p["W2"][v] = 0
            acc, _ = sio.evaluate(net, X, Y, tid, hard=True)
            net.p["W2"].copy_(w2)
        used[:, v] = (base_acc - acc.numpy()) > 1e-9
    return used


def task_loss(net, X, Y, tid):
    with torch.no_grad():
        out, _ = net.forward(X, tid, hard=True)
        l = torch.nn.functional.binary_cross_entropy_with_logits(out, Y, reduction="none")
        return (torch.zeros(net.T).index_add_(0, tid, l) / torch.bincount(tid, minlength=net.T).float()).numpy()


def ablation_loss(net, X, Y, tid, thr=0.05):
    """Second, more sensitive definition: node used by task if cutting it raises the task's loss by > thr."""
    base = task_loss(net, X, Y, tid)
    used = np.zeros((net.T, net.H), dtype=bool)
    w2 = net.p["W2"].detach().clone()
    for v in range(net.H):
        with torch.no_grad():
            net.p["W2"][v] = 0
            l = task_loss(net, X, Y, tid)
            net.p["W2"].copy_(w2)
        used[:, v] = (l - base) > thr
    return used


def selectivity(used, n_logic, rng=None):
    if rng is not None:
        used = used[rng.permutation(len(used))]
    pl, pn = used[:n_logic].mean(0), used[n_logic:].mean(0)
    return float(np.abs(pl - pn).mean())


def run(arm, seed):
    tasks = tasks_all(); n = len(tasks); nl = len(sio.TASKS8)
    X, Y, tid, w = sio.pack(tasks)
    net = sio.Net(arm, n, seed, hid=H)
    r = sio.train(net, X, Y, tid, w, lr=0.1, max_steps=1500)
    acc, _ = sio.evaluate(net, X, Y, tid, hard=True)
    used = ablation_matrix(net, X, Y, tid, acc.numpy())
    used_l = ablation_loss(net, X, Y, tid)
    rng = np.random.default_rng(seed)
    null = float(np.mean([selectivity(used, nl, rng) for _ in range(200)]))
    sel = selectivity(used, nl)
    null_l = float(np.mean([selectivity(used_l, nl, rng) for _ in range(200)])); sel_l = selectivity(used_l, nl)
    jl = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))
    jw_l = float(np.mean([jl(used_l[i], used_l[j]) for i in range(n) for j in range(i + 1, n) if (i < nl) == (j < nl)]))
    jb_l = float(np.mean([jl(used_l[i], used_l[j]) for i in range(nl) for j in range(nl, n)]))
    pl, pn = used[:nl].mean(0), used[nl:].mean(0)
    only_l = int(((pl >= 0.5) & (pn <= 0.125)).sum()); only_n = int(((pn >= 0.5) & (pl <= 0.125)).sum())
    nodes_per_task = used.sum(1)
    def jac(a, b):
        u = (a | b).sum(); return float((a & b).sum() / u) if u else float("nan")
    within = [jac(used[i], used[j]) for i in range(n) for j in range(i + 1, n) if (i < nl) == (j < nl)]
    between = [jac(used[i], used[j]) for i in range(nl) for j in range(nl, n)]
    W1 = net.p["W1"].detach().abs()[:9]
    chan_l = (W1[:3].sum(0) / W1.sum(0)).numpy()
    row = dict(arm=arm, seed=seed, learned=int((acc == 1).sum()), n=n, steps=r["steps"], compute=r["compute"],
               memory=net.n_params(), fire=float(sio.firing_share(net, None).mean()),
               nodes_used_per_task=float(nodes_per_task.mean()), selectivity=sel, selectivity_null=null,
               only_logic_nodes=only_l, only_number_nodes=only_n,
               jaccard_within=float(np.nanmean(within)), jaccard_between=float(np.nanmean(between)),
               used=used.astype(int).tolist(), used_loss=used_l.astype(int).tolist(), selectivity_loss=sel_l, selectivity_loss_null=null_l,
               nodes_used_loss=float(used_l.sum(1).mean()), jaccard_within_loss=jw_l, jaccard_between_loss=jb_l, input_channel_logic_share=chan_l.tolist())
    return row


def table():
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    print("(second block uses the more sensitive loss-based definition of 'used')")
    print("arm      all 16 learned  nodes used per task (of 16)  selectivity (null)  only-logic/only-number nodes  overlap of node sets within skill / between skills  fire")
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        if not rs: continue
        print(f"{arm:<9}{sum(r['learned'] == r['n'] for r in rs):>4}/{len(rs):<10}{st.mean(r['nodes_used_per_task'] for r in rs):>12.1f}"
              f"{st.mean(r['selectivity'] for r in rs):>20.3f} ({st.mean(r['selectivity_null'] for r in rs):.3f})"
              f"{st.mean(r['only_logic_nodes'] for r in rs):>12.1f}/{st.mean(r['only_number_nodes'] for r in rs):<8.1f}"
              f"{st.mean(r['jaccard_within'] for r in rs):>12.2f} / {st.mean(r['jaccard_between'] for r in rs):<8.2f}{st.mean(r['fire'] for r in rs):>6.2f}")


def table_loss():
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    print("loss-based use: arm  nodes used per task  selectivity (null)  overlap within / between")
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        if rs: print(f"{arm:<9}{st.mean(r['nodes_used_loss'] for r in rs):>8.1f}{st.mean(r['selectivity_loss'] for r in rs):>12.3f} ({st.mean(r['selectivity_loss_null'] for r in rs):.3f})"
                     f"{st.mean(r['jaccard_within_loss'] for r in rs):>10.2f} / {st.mean(r['jaccard_between_loss'] for r in rs):.2f}")


def picture(arm="gates", seed=0, key="used"):
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    r = [x for x in rows if x["arm"] == arm and x["seed"] == seed][0]
    names = [t.name for t in tasks_all()]
    print(f"arm {arm}, run {seed}: '#' = hidden node used by the task (cutting it lowers accuracy); columns = 16 hidden nodes")
    for nm, u in zip(names, r[key]):
        print(f"{nm:<18}" + "".join("#" if x else "." for x in u))
    print("input weight share on the logic channel, per node (1 = reads only logic inputs):")
    print(" " * 18 + " ".join(f"{v:.1f}" for v in r["input_channel_logic_share"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--table", action="store_true"); ap.add_argument("--picture", default=None)
    a = ap.parse_args()
    if a.table: table(); table_loss(); sys.exit()
    if a.picture: picture(a.picture, key="used_loss"); sys.exit()
    for arm in ARMS:
        for seed in SEEDS:
            row = run(arm, seed)
            with OUT.open("a") as f: f.write(json.dumps(row) + "\n")
    print("done")
