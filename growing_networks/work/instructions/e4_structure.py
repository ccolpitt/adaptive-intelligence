"""i004-learn-the-structure: no instruction is handed over. Each task has only a free learned vector (or a mixture of a few learned part vectors).
A held-back four-input task (16 questions) is found by fitting ONLY its own vector from 8 of its questions with the network fixed, then asked the other 8.
Controls: (a) fresh small network taught the same 8 questions; (b) nearest-table lookup: copy the trained task whose answers agree most on the 8 shown questions;
(c) majority answer of the trained tasks. Reference: the structured instruction, zero-shot (no questions shown).
Arms: free vectors of size 16, 4, 2; parts: each task's vector is a softmax mixture (temperature 1.0) of 8 or 16 learned part vectors of size 8.
Run: taskset -c 11 .venv/bin/python growing_networks/work/instructions/e4_structure.py [--register|--table|--report]  (one thread)"""
import sys, argparse, statistics as st, numpy as np, torch
from expkit import *
import inst
EID = "i004-learn-the-structure"; OUT = HERE / "e4_runs.jsonl"; SEEDS = list(range(400, 410)); NHO = 30; NTR = 114; H = 48
ARMS = [("free", 16, 8), ("free", 4, 8), ("free", 2, 8), ("parts", 8, 8), ("parts", 8, 16), ("direct", 8, 0)]


def fit_rows(net, ho, shown, steps=300, lr=0.1):
    """Fit only the held-back tasks' own vectors (free: Z rows; parts: A rows) on the shown questions; everything else fixed."""
    key = "Z" if net.arm == "free" else "A"
    idx0 = net.p[key].shape[0] - len(ho)
    with torch.no_grad():
        trained_mean = net.p[key][:idx0].mean(0)
        net.p[key][idx0:] = trained_mean
    X = np.concatenate([t.X[shown[j]] for j, t in enumerate(ho)]); Y = np.concatenate([t.y[shown[j]] for j, t in enumerate(ho)])
    tid = np.concatenate([np.full(len(shown[j]), idx0 + j) for j in range(len(ho))])
    X, Y, tid = torch.tensor(X), torch.tensor(Y), torch.tensor(tid)
    mask = torch.zeros_like(net.p[key]); mask[idx0:] = 1
    opt = torch.optim.Adam([net.p[key]], lr=lr)
    for _ in range(steps):
        out, _ = net.forward(X, tid)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, Y)
        opt.zero_grad(); loss.backward(); net.p[key].grad *= mask; opt.step()
    return steps * 3 * net.fwd_count(X, tid, net.gates(tid).detach()) / 1.0


def fresh_net_acc(t, shown, rest, seed, h=8, steps=300):
    g = torch.Generator().manual_seed(seed)
    W1 = (torch.randn(inst.D_IN, h, generator=g) / 3 ** 0.5).requires_grad_(); b1 = torch.zeros(h, requires_grad=True); W2 = (torch.randn(h, 1, generator=g) / h ** 0.5).requires_grad_()
    X, Y = torch.tensor(t.X[shown]), torch.tensor(t.y[shown]); opt = torch.optim.Adam([W1, b1, W2], lr=0.1)
    for _ in range(steps):
        out = (torch.tanh(X @ W1 + b1) @ W2)[:, 0]; loss = torch.nn.functional.binary_cross_entropy_with_logits(out, Y)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): out = (torch.tanh(torch.tensor(t.X[rest]) @ W1 + b1) @ W2)[:, 0]
    return float(((out > 0).float().numpy() == t.y[rest]).mean()), steps * 3 * (inst.D_IN + 1) * h


def run(arm, k, npart, seed):
    tasks = inst.logic_family(inst.BASES4, 4, True, 11)
    ho, tr = inst.split(tasks, NHO, seed, n_train=NTR); order = tr + ho
    rng = np.random.default_rng(seed + 77)
    shown, rest = [], []
    for t in ho:
        p = rng.permutation(16); shown.append(np.sort(p[:8])); rest.append(np.sort(p[8:]))
    net = inst.Net(arm, [t.code for t in order], seed, H=H, k=k, n_free=len(order), n_parts=npart or 8)
    X, Y, tid, w = inst.pack(tr)
    r = inst.train(net, X, Y, tid, w, len(order), steps=2000, min_steps=1000)
    row = dict(arm=arm, k=k, parts=npart, seed=seed, train_learned=int((r["acc"][:len(tr)] == 1).sum()), compute_train=r["compute"], memory=net.n_params())
    if arm == "direct":
        per = inst.evaluate(net, list(range(len(tr), len(order))), ho)
        row["zero_shot_acc_all16"] = float(per.mean()); row["fit_acc"] = None; row["fit_compute"] = 0.0
    else:
        fc = fit_rows(net, ho, shown)
        idx = torch.arange(len(tr), len(order))
        accs = []
        with torch.no_grad():
            for j, t in enumerate(ho):
                out, _ = net.forward(torch.tensor(t.X[rest[j]]), idx[j].repeat(len(rest[j])), hard=True)
                accs.append(float(((out > 0).float().numpy() == t.y[rest[j]]).mean()))
        row["fit_acc"] = float(np.mean(accs)); row["fit_exact_share"] = float(np.mean([a == 1 for a in accs])); row["fit_compute"] = fc
    ctrl = [fresh_net_acc(t, shown[j], rest[j], seed + j) for j, t in enumerate(ho)]
    row["fresh_acc"] = float(np.mean([c[0] for c in ctrl])); row["fresh_compute"] = float(np.mean([c[1] for c in ctrl]))
    tab = np.array([t.y for t in tr]); look, maj = [], []
    for j, t in enumerate(ho):
        agree = (tab[:, shown[j]] == t.y[shown[j]]).mean(1); nb = tab[int(np.argmax(agree))]
        look.append(float((nb[rest[j]] == t.y[rest[j]]).mean())); maj.append(float(((tab.mean(0) > 0.5).astype(float)[rest[j]] == t.y[rest[j]]).mean()))
    row["lookup_acc"] = float(np.mean(look)); row["maj_acc"] = float(np.mean(maj))
    if arm in ("free", "parts"):   # do held-back vectors of tasks with the same base function sit closer together than others?
        with torch.no_grad():
            z = net.task_vec(torch.arange(len(order))).numpy()
        zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9); cs = zn @ zn.T
        same = np.array([[a.meta["base"] == b.meta["base"] for b in order] for a in order]); iu = np.triu_indices(len(order), 1)
        row["cos_same_base"] = float(cs[iu][same[iu]].mean()); row["cos_diff_base"] = float(cs[iu][~same[iu]].mean())
    return row


def prediction():
    return {"all": [{"measure": "fit_acc", "arm": "free16", "is": ">", "than_arm": "lookup", "times": 1.0},
                    {"measure": "fit_acc", "arm": "parts8_8", "is": ">", "than_arm": "free16", "times": 1.0},
                    {"measure": "fit_acc", "arm": "parts8_8", "is": ">", "than_arm": "fresh", "times": 1.1}]}


def results():
    out = {"arms": {}}
    for r in rows(OUT):
        nm = r["arm"] + (f"{r['k']}" if r["arm"] == "free" else (f"{r['k']}_{r['parts']}" if r["arm"] == "parts" else ""))
        for tgt, key in ((nm, "fit_acc"), ("lookup", "lookup_acc"), ("fresh", "fresh_acc"), ("maj", "maj_acc")):
            if r.get(key) is not None and (tgt in ("lookup", "fresh", "maj") or key == "fit_acc"):
                out["arms"].setdefault(tgt, {}).setdefault("fit_acc" if tgt in (nm,) else "fit_acc", []).append(r[key])
    # lookup/fresh/maj are the same under any arm: keep one value per seed (from the first arm)
    for tgt, key in (("lookup", "lookup_acc"), ("fresh", "fresh_acc"), ("maj", "maj_acc")):
        out["arms"][tgt] = {"fit_acc": [r[key] for r in rows(OUT) if r["arm"] == "free" and r["k"] == 16]}
    return out


def table():
    rs = rows(OUT)
    print("arm | runs | train tasks learned (of 114) | accuracy on the 8 held-back questions never shown, vector fitted from the 8 shown | whole tasks right | fit compute (k) | same-base cos | diff-base cos")
    for a in ARMS:
        q = [r for r in rs if (r["arm"], r["k"], r["parts"]) == (a[0], a[1], a[2] if a[0] != "direct" else 0)]
        if not q: continue
        if a[0] == "direct": print(f"direct (structured instruction, zero-shot, all 16 questions) | {len(q)} | {st.mean(r['train_learned'] for r in q):.0f} | {st.mean(r['zero_shot_acc_all16'] for r in q):.3f}"); continue
        print(f"{a[0]} k={a[1]} parts={a[2]} | {len(q)} | {st.mean(r['train_learned'] for r in q):.0f} | {st.mean(r['fit_acc'] for r in q):.3f} ({min(r['fit_acc'] for r in q):.2f}..{max(r['fit_acc'] for r in q):.2f}) | {st.mean(r['fit_exact_share'] for r in q):.2f} | {st.mean(r['fit_compute'] for r in q)/1e3:.0f} | {st.mean(r['cos_same_base'] for r in q):.2f} | {st.mean(r['cos_diff_base'] for r in q):.2f}")
    q = [r for r in rs if r["arm"] == "free" and r["k"] == 16]
    if q: print(f"controls on the same questions: fresh small network {st.mean(r['fresh_acc'] for r in q):.3f} (compute {st.mean(r['fresh_compute'] for r in q)/1e3:.0f}k) | nearest-table lookup {st.mean(r['lookup_acc'] for r in q):.3f} | majority {st.mean(r['maj_acc'] for r in q):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("table", "register", "report"): ap.add_argument(f"--{k}", action="store_true")
    A = ap.parse_args()
    if A.register:
        register(id=EID, question="Can the network learn the structure of the task space without being handed an instruction: does a task vector fitted from 8 of a held-back task's 16 questions predict its other 8 better than a fresh network, or than copying the nearest trained task?",
                 hypothesis="Rounds two and four failed with a free label per task. Pressure to share (small vector, mixtures of a few learned parts, 114 tasks at once) should make tasks that behave alike land near each other. I expect free vectors to fail again (near the majority/lookup level) and the mixture of parts to do better than free vectors but not beat copying the nearest table.",
                 prediction=prediction(), arms={f"{a[0]}{a[1]}_{a[2]}": f"{a[0]} vector size {a[1]} parts {a[2]}" for a in ARMS}, tasks=[t.name for t in inst.logic_family(inst.BASES4, 4, True, 11)],
                 representation="four logic bits +-1; no instruction; one shared output; cross-entropy; hard gates",
                 seeds=SEEDS, budget=dict(max_steps=2000, min_steps=1000, H=H, n_train=NTR, n_hold=NHO, fit_steps=300), command="taskset -c 11 .venv/bin/python growing_networks/work/instructions/e4_structure.py", script="growing_networks/work/instructions/e4_structure.py", source="s005, s010, i136")
    elif A.table: table()
    elif A.report: report(EID, prediction(), results(), "rows: growing_networks/work/instructions/e4_runs.jsonl")
    else:
        done = {(r["arm"], r["k"], r["parts"], r["seed"]) for r in rows(OUT)}
        for a in ARMS:
            for s in SEEDS:
                p = a[2] if a[0] != "direct" else 0
                if (a[0], a[1], p, s) in done: continue
                append(OUT, run(a[0], a[1], p, s))
