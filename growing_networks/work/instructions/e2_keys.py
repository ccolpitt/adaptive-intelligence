"""i002-keys-vs-direct: neuron vectors used as keys, against the direct gate, on the 32 logic combinations (26 trained, 6 held back).
Run: taskset -c 11 .venv/bin/python growing_networks/work/instructions/e2_keys.py [--register|--table|--report]   (env: one thread)
Regimes: 'early' = stop at the first step every trained task is right; 'long' = train at least 1000 steps (a named change; work is reported)."""
import sys, argparse, statistics as st, numpy as np, torch
from expkit import *
import inst
EID = "i002-keys-vs-direct"; OUT = HERE / "e2_runs.jsonl"; SEEDS = list(range(200, 210))
ARMS = [("input", 8, "early"), ("direct", 8, "early"), ("key", 16, "early"), ("keymlp", 16, "early"),
        ("input", 8, "long"), ("direct", 8, "long"), ("key", 16, "long"), ("keymlp", 16, "long")]


def similarity(net, order):
    """Do neurons with similar vectors do similar jobs? Job of neuron v = its contribution to the answer logit,
    gate * tanh(input) * W2, for every question of every one of the 32 tasks. Pearson correlation of jobs for each pair of neurons,
    binned by the cosine of their vectors e_v."""
    X, Y, tid, _ = inst.pack(order)
    with torch.no_grad():
        h = torch.tanh(X @ net.p["W1"] + net.p["b1"]); g = net.gates(tid); g = (g.abs() > 0.5).float() * torch.sign(g)
        job = (h * g * net.p["W2"][:, 0]).T.numpy()   # (H, questions)
        e = net.p["e"].numpy()
    en = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9); cos = en @ en.T
    jn = job - job.mean(1, keepdims=True); jn = jn / (np.linalg.norm(jn, axis=1, keepdims=True) + 1e-9); cor = jn @ jn.T
    iu = np.triu_indices(len(e), 1); c, r = cos[iu], cor[iu]; ok = np.isfinite(r)
    bins = [(-1.01, -0.5), (-0.5, 0.0), (0.0, 0.5), (0.5, 1.01)]
    out = {}
    for i, (lo, hi) in enumerate(bins):
        m = ok & (c >= lo) & (c < hi)
        out[f"bin{i}"] = (float(np.mean(r[m])) if m.any() else None, int(m.sum()))
    out["pearson_cos_vs_jobcorr"] = float(np.corrcoef(c[ok], r[ok])[0, 1])
    return out


def prediction():
    return {"all": [
        {"measure": "heldout_acc", "arm": "direct_early", "is": ">", "value": 0.80},
        {"measure": "heldout_acc", "arm": "key_long", "is": ">", "than_arm": "direct_long", "times": 1.0},
        {"measure": "heldout_acc", "arm": "keymlp_long", "is": ">", "than_arm": "direct_long", "times": 1.0}]}


def results():
    out = {"arms": {}}
    for r in rows(OUT):
        a = out["arms"].setdefault(f"{r['arm']}_{r['regime']}", {})
        for k in ("heldout_acc", "heldout_exact", "compute", "memory", "train_learned", "fire", "steps"): a.setdefault(k, []).append(r[k])
    return out


def table():
    rs = rows(OUT)
    print("arm regime n | train_learned of 26 | held-back acc mean (min..max) | fully right of 6 | maj nn | compute (millions) | memory | firing share | steps")
    for a in ARMS:
        q = [r for r in rs if r["arm"] == a[0] and r["regime"] == a[2]]
        if not q: continue
        acc = [r["heldout_acc"] for r in q]
        print(f"{a[0]:<7}{a[2]:<6}{len(q):>3} | {st.mean(r['train_learned'] for r in q):.1f} | {st.mean(acc):.3f} ({min(acc):.2f}..{max(acc):.2f}) | {st.mean(r['heldout_exact'] for r in q):.2f} | {st.mean(r['maj'] for r in q):.2f} {st.mean(r['nn'] for r in q):.2f} | {st.median(r['compute'] for r in q)/1e6:.2f} | {q[0]['memory']} | {st.mean(r['fire'] for r in q):.2f} | {st.median(r['steps'] for r in q):.0f}")
    print("\nneuron-vector similarity (key arms, long): mean correlation of jobs for neuron pairs whose vectors have cosine in bin [pairs]")
    for arm in ("key", "keymlp"):
        q = [r["sim"] for r in rs if r["arm"] == arm and r["regime"] == "long" and "sim" in r]
        if not q: continue
        d = {}
        for b, lab in zip(("bin0", "bin1", "bin2", "bin3"), ("<-0.5", "-0.5..0", "0..0.5", ">0.5")):
            v = [s[b][0] for s in q if s[b][0] is not None]
            d[f"cos {lab}"] = (round(float(np.mean(v)), 3) if v else None, int(np.mean([s[b][1] for s in q])))
        print(arm, d, "corr(cos,jobcorr)=", round(float(np.mean([s["pearson_cos_vs_jobcorr"] for s in q])), 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("table", "register", "report"): ap.add_argument(f"--{k}", action="store_true")
    A = ap.parse_args()
    if A.register:
        register(id=EID, question="Does using each neuron's own vector as a key (gate = match between a task vector computed from the instruction and the neuron's vector) beat one learned gate row per neuron on never-trained combinations?",
                 hypothesis="The person's hypothesis: tasks with similar instructions get similar vectors and so switch on similar neurons, so unseen combinations work. I expect the key arms to match the direct gate but not clearly beat it, because the direct gate is already a linear map of the instruction (a key with a linear map is a rank-k version of it). The prediction below states the person's hypothesis (key beats direct); I expect it refuted.",
                 prediction=prediction(), arms={f"{a[0]}_{a[2]}": f"{a[0]} gate, vector size {a[1]}, regime {a[2]}" for a in ARMS}, tasks=[t.name for t in inst.logic_family(inst.BASES3, 3, False, 7)],
                 representation="logic bits +-1 (4 nodes, one 0), number nodes 0; instruction 7 nodes +-1 (4 base one-hot, 3 flips); one shared output logit; cross-entropy; hard -1/0/+1 gates",
                 seeds=SEEDS, budget=dict(max_steps=2000, H=32, n_train=26, n_hold=6), command="taskset -c 11 .venv/bin/python growing_networks/work/instructions/e2_keys.py", script="growing_networks/work/instructions/e2_keys.py", source="s009, wiki/Node vectors and steering.md")
    elif A.table: table()
    elif A.report: report(EID, prediction(), results(), "rows: growing_networks/work/instructions/e2_runs.jsonl")
    else:
        tasks = inst.logic_family(inst.BASES3, 3, False, 7); done = {(r["arm"], r["regime"], r["seed"]) for r in rows(OUT)}
        for a in ARMS:
            for s in SEEDS:
                if (a[0], a[2], s) in done: continue
                ho, tr = inst.split(tasks, 6, s)
                r, net, order, per = inst.run_zero_shot(a[0], tr, ho, s, k=a[1], hard_gate=True, min_steps=1000 if a[2] == "long" else 0)
                r["regime"] = a[2]
                if a[0] in ("key", "keymlp"): r["sim"] = similarity(net, order)
                append(OUT, r)
