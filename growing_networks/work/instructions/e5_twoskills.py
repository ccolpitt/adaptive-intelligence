"""i005-two-skills: logic (32 three-input combinations) and number relations (40 tasks) on ONE network, ONE shared yes/no output.
Question channel is the same 10 nodes (4 logic bits, 6 number-thermometer nodes); instruction = 18 nodes (7 logic part nodes then 11 number part nodes; the other skill's nodes are 0).
6 logic and 10 number combinations held back. Arms: direct gate, key gate (vector size 16), instruction as inputs; at least 1000 steps; H = 48.
Questions: (1) zero-shot mastery of each skill when both are on one network; (2) do the task vectors / gate rows fall into two groups; (3) do the neurons.
 Task grouping = mean cosine between the gate rows (direct: the tanh gate over all 48 neurons; key: the task vector z) of two tasks of the same skill minus of different skills.
 Neuron grouping = for each neuron, the share of logic tasks that switch it on minus the share of number tasks that do; 'specialised' = |difference| > 0.5.
 Both are compared with the same numbers after shuffling which tasks are called logic or number.
Run: taskset -c 11 .venv/bin/python growing_networks/work/instructions/e5_twoskills.py [--register|--table|--report]"""
import sys, argparse, statistics as st, numpy as np, torch
from expkit import *
import inst
EID = "i005-two-skills"; OUT = HERE / "e5_runs.jsonl"; SEEDS = list(range(500, 510)); H = 48
ARMS = [("direct", 8), ("key", 16), ("input", 8)]


def groups(net, order, rng):
    n = len(order); idx = torch.arange(n)
    with torch.no_grad():
        g = net.gates(idx); on = (g.abs() > 0.5).float() if g is not None else torch.ones(n, H)
        vec = torch.tanh(net.task_vec(idx) @ net.p["e"].T + net.p["th"]) if net.arm == "key" else (g if g is not None else on)
    v = vec.numpy(); vn = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9); cs = vn @ vn.T
    lab = np.array([t.skill == "logic" for t in order]); iu = np.triu_indices(n, 1)

    def gap(l):
        same = (l[:, None] == l[None, :])[iu]; return float(cs[iu][same].mean() - cs[iu][~same].mean())
    res = dict(task_gap=gap(lab), task_gap_shuffled=float(np.mean([gap(rng.permutation(lab)) for _ in range(50)])))
    o = on.numpy(); sel = o[lab].mean(0) - o[~lab].mean(0)
    res["neurons_logic"] = int((sel > 0.5).sum()); res["neurons_number"] = int((sel < -0.5).sum()); res["neurons_shared"] = int((np.abs(sel) <= 0.5).sum())
    sh = []
    for _ in range(50):
        l = rng.permutation(lab); s = o[l].mean(0) - o[~l].mean(0); sh.append(int((np.abs(s) > 0.5).sum()))
    res["neurons_specialised_shuffled"] = float(np.mean(sh)); res["mean_abs_selectivity"] = float(np.abs(sel).mean())
    return res


def run(arm, k, seed):
    lg = inst.logic_family(inst.BASES3, 3, False, 18); nm = inst.number_family(18)
    hl, tl = inst.split(lg, 6, seed); hn, tn = inst.split(nm, 10, seed)
    tr, ho = tl + tn, hl + hn; order = tr + ho
    net = inst.Net(arm, [t.code for t in order], seed, H=H, k=k, hard_gate=True)
    X, Y, tid, w = inst.pack(tr); r = inst.train(net, X, Y, tid, w, len(order), steps=2000, min_steps=1000)
    per = inst.evaluate(net, list(range(len(tr), len(order))), ho)
    row = dict(arm=arm, seed=seed, train_learned=int((r["acc"][:len(tr)] == 1).sum()), n_train=len(tr), compute=r["compute"], memory=net.n_params(),
               logic_acc=float(per[:6].mean()), number_acc=float(per[6:].mean()), logic_exact=int((per[:6] == 1).sum()), number_exact=int((per[6:] == 1).sum()))
    if arm != "input": row.update(groups(net, order, np.random.default_rng(seed)))
    return row


def prediction():
    return {"all": [{"measure": "logic_acc", "arm": "direct", "is": ">", "value": 0.8}, {"measure": "number_acc", "arm": "direct", "is": ">", "value": 0.8},
                    {"measure": "task_gap", "arm": "direct", "is": ">", "than_arm": "direct_shuffled", "times": 2.0}]}


def results():
    out = {"arms": {}}
    for r in rows(OUT):
        a = out["arms"].setdefault(r["arm"], {})
        for k in ("logic_acc", "number_acc", "task_gap"):
            if k in r: a.setdefault(k, []).append(r[k])
        if "task_gap_shuffled" in r: out["arms"].setdefault(r["arm"] + "_shuffled", {}).setdefault("task_gap", []).append(r["task_gap_shuffled"])
    return out


def table():
    rs = rows(OUT)
    print("arm | runs | trained learned (of 56) | held-back logic acc (6 combos) | held-back number acc (10 combos) | whole logic / number combos right | compute M | memory | task-group gap (shuffled) | neurons logic/number/shared (specialised after shuffling)")
    for arm, k in ARMS:
        q = [r for r in rs if r["arm"] == arm]
        if not q: continue
        s = f"{arm} | {len(q)} | {st.mean(r['train_learned'] for r in q):.1f} | {st.mean(r['logic_acc'] for r in q):.3f} | {st.mean(r['number_acc'] for r in q):.3f} | {st.mean(r['logic_exact'] for r in q):.1f} / {st.mean(r['number_exact'] for r in q):.1f} | {st.median(r['compute'] for r in q)/1e6:.0f} | {q[0]['memory']}"
        if arm != "input": s += f" | {st.mean(r['task_gap'] for r in q):.2f} ({st.mean(r['task_gap_shuffled'] for r in q):.2f}) | {st.mean(r['neurons_logic'] for r in q):.1f}/{st.mean(r['neurons_number'] for r in q):.1f}/{st.mean(r['neurons_shared'] for r in q):.1f} ({st.mean(r['neurons_specialised_shuffled'] for r in q):.1f})"
        print(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("table", "register", "report"): ap.add_argument(f"--{k}", action="store_true")
    A = ap.parse_args()
    if A.register:
        register(id=EID, question="With logic and number relations on one network and one shared yes/no output, are both skills mastered zero-shot, and do task vectors and neurons fall into two groups?",
                 hypothesis="Both skills read different question nodes, so the neurons will split by skill largely because of the inputs they read. I expect both skills above 0.8 on held-back combinations and the gate rows of tasks to be much more alike within a skill than across (gap more than twice the gap after shuffling skill labels).",
                 prediction=prediction(), arms={a[0]: f"{a[0]} gate" for a in ARMS}, tasks=[t.name for t in inst.logic_family(inst.BASES3, 3, False, 18)] + [t.name for t in inst.number_family(18)],
                 representation="10 question nodes (4 logic bits, 6 number thermometer nodes), 18 instruction nodes, one shared output logit", seeds=SEEDS, budget=dict(max_steps=2000, min_steps=1000, H=H),
                 command="taskset -c 11 .venv/bin/python growing_networks/work/instructions/e5_twoskills.py", script="growing_networks/work/instructions/e5_twoskills.py", source="s004")
    elif A.table: table()
    elif A.report: report(EID, prediction(), results(), "rows: growing_networks/work/instructions/e5_runs.jsonl")
    else:
        done = {(r["arm"], r["seed"]) for r in rows(OUT)}
        for a in ARMS:
            for s in SEEDS:
                if (a[0], s) not in done: append(OUT, run(a[0], a[1], s))
