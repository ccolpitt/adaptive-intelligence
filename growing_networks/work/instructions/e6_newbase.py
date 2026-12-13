"""i006-new-base: a base function the network has never seen. All tasks of the held-out base are held back from the base training; n of them are taught
(n = 0, 1, 2, 4, 8) and the rest are answered from the instruction alone. Four-input logic (144 tasks, 16 questions each), H = 48, at least 1000 steps in base training.
Held-out base: 'xoror' ((a differs from b) or (c and d), 16 tasks) and 'mux4' (b if a else (c and d), 32 tasks).
Arms (direct gate; the new base has its own instruction node):
  column0 the network is trained on the other four bases with the new instruction node reading 0 for them (the node 'does not exist yet'); then ONLY that node's
          column of the gate map is fitted (300 steps) on the n taught tasks (all 16 questions each). Nothing else changes, so old tasks cannot change.
  retrain a fresh network trained on the other bases plus the n taught tasks together (n = 2 and 8 only).
Measure: accuracy on the new base's remaining tasks, and the share of earlier tasks still fully right.
Run: taskset -c 11 .venv/bin/python growing_networks/work/instructions/e6_newbase.py [--register|--table|--report]"""
import sys, argparse, statistics as st, numpy as np, torch
from expkit import *
import inst
EID = "i006-new-base"; OUT = HERE / "e6_runs.jsonl"; SEEDS = list(range(600, 610)); H = 48; NS = [0, 1, 2, 4, 8]; NRE = [2, 8]; NEWS = ["xoror", "mux4"]


def split_new(n, seed, nw):
    rng = np.random.default_rng(seed); perm = rng.permutation(len(nw)); return [nw[i] for i in perm[:n]], [nw[i] for i in perm[n:]]


def finish(net, new, n, arm, seed, old, teach, test, comp, fit, learned_old):
    order = old + teach + test
    per = inst.evaluate(net, list(range(len(old) + len(teach), len(order))), test)
    per_old = inst.evaluate(net, list(range(len(old))), old)     # earlier tasks still fully right?
    return dict(new=new, n=n, arm=arm, seed=seed, acc=float(per.mean()), exact_share=float((per == 1).mean()), old_kept=float((per_old == 1).mean()),
                old_learned=learned_old, compute=comp, fit_compute=fit, n_test=len(test), memory=net.n_params())


def run_column0(new, seed):
    tasks = inst.logic_family(inst.BASES4, 4, True, 11); col = list(inst.BASES4).index(new)
    old = [t for t in tasks if t.meta["base"] != new]; nw = [t for t in tasks if t.meta["base"] == new]
    out = []
    allcodes = [t.code.copy() for t in old + nw]
    for c in allcodes[:len(old)]: c[col] = 0.0
    net0 = inst.Net("direct", allcodes, seed, H=H, hard_gate=True)
    X, Y, tid, w = inst.pack(old); r = inst.train(net0, X, Y, tid, w, len(allcodes), steps=2000, min_steps=1000)
    learned_old = int((r["acc"][:len(old)] == 1).sum())
    for n in NS:
        teach, test = split_new(n, seed, nw)
        order = old + teach + test; codes = [t.code.copy() for t in order]
        for c in codes[:len(old)]: c[col] = 0.0
        net = inst.Net("direct", codes, seed, H=H, hard_gate=True); net.p = {k: v.detach().clone().requires_grad_(True) for k, v in net0.p.items()}
        fit = 0.0
        if n:
            X, Y, tid, w = inst.pack(teach); tid = tid + len(old)
            mask = torch.zeros_like(net.p["E"]); mask[:, col] = 1; opt = torch.optim.Adam([net.p["E"]], lr=0.1)
            for _ in range(300):
                out_, gm = net.forward(X, tid); loss = inst.bce(out_, Y, w) / len(teach)
                opt.zero_grad(); loss.backward(); net.p["E"].grad *= mask; opt.step(); fit += 3 * net.fwd_count(X, tid, gm.detach())
        out.append(finish(net, new, n, "column0", seed, old, teach, test, r["compute"], fit, learned_old))
    return out


def run_retrain(new, n, seed):
    tasks = inst.logic_family(inst.BASES4, 4, True, 11)
    old = [t for t in tasks if t.meta["base"] != new]; nw = [t for t in tasks if t.meta["base"] == new]
    teach, test = split_new(n, seed, nw); order = old + teach + test
    net = inst.Net("direct", [t.code for t in order], seed, H=H, hard_gate=True)
    X, Y, tid, w = inst.pack(old + teach); r = inst.train(net, X, Y, tid, w, len(order), steps=2000, min_steps=1000)
    return finish(net, new, n, "retrain", seed, old, teach, test, r["compute"], 0.0, int((r["acc"][:len(old)] == 1).sum()))


def prediction():
    return {"all": [{"measure": "acc", "arm": "xoror_column0_n8", "is": ">", "value": 0.8}, {"measure": "acc", "arm": "xoror_column0_n0", "is": "<", "value": 0.7},
                    {"measure": "acc", "arm": "xoror_column0_n2", "is": ">", "than_arm": "xoror_column0_n0", "times": 1.1}]}


def results():
    out = {"arms": {}}
    for r in rows(OUT): out["arms"].setdefault(f"{r['new']}_{r['arm']}_n{r['n']}", {}).setdefault("acc", []).append(r["acc"])
    return out


def table():
    rs = rows(OUT)
    print("new base | arm | taught tasks n | runs | accuracy on the new base's remaining tasks (min..max) | whole tasks right | earlier tasks still fully right | compute to teach (k connection uses)")
    for new in NEWS:
        for arm in ("column0", "retrain"):
            for n in NS:
                q = [r for r in rs if r["new"] == new and r["arm"] == arm and r["n"] == n]
                if not q: continue
                a = [r["acc"] for r in q]
                print(f"{new} | {arm} | {n} | {len(q)} | {st.mean(a):.3f} ({min(a):.2f}..{max(a):.2f}) | {st.mean(r['exact_share'] for r in q):.2f} | {st.mean(r['old_kept'] for r in q):.2f} | {st.median(r['fit_compute'] if arm != 'retrain' else r['compute'] for r in q)/1e3:.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("table", "register", "report"): ap.add_argument(f"--{k}", action="store_true")
    A = ap.parse_args()
    if A.register:
        pass
    elif A.table: table()
    elif A.report: report(EID, prediction(), results(), "rows: growing_networks/work/instructions/e6_runs.jsonl")
    else:
        done = {(r["new"], r["arm"], r["n"], r["seed"]) for r in rows(OUT)}
        for s in SEEDS:
            for new in NEWS:
                if (new, "column0", 0, s) not in done:
                    for r in run_column0(new, s): append(OUT, r)
                for n in NRE:
                    if (new, "retrain", n, s) not in done: append(OUT, run_retrain(new, n, s))
