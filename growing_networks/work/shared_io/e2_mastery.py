"""s002: mastery of the logic skill on tasks the network was never trained on.

Train one network (one shared yes/no output) on the training tasks. Then, for each held-back
task, find ONLY that task's own parameters (its gate row / vector / new output column / new
input row) from a few of its questions, everything else fixed, and measure accuracy on the
task's remaining questions. Baseline: a fresh network trained from nothing on the same few
questions. Work = compute counted as in sio.py.

Run: taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e2_mastery.py [--setting pool|named] [--table]
"""
import argparse, json, sys, statistics as st
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import sio

ARMS = ["sep", "inputs", "gate", "gates", "vector", "vectors"]
SETTINGS = {"named": dict(H=12), "pool": dict(H=24), "struct": dict(H=16)}
SEEDS = list(range(10))
FIT_STEPS = 400


def split(setting, seed):
    rng = np.random.default_rng(1000 + seed)
    if setting == "struct":
        t3 = sio.struct_tasks(); ho = [t3[i] for i in rng.permutation(len(t3))[:6]]
        names = {t.name for t in ho}
        return [t for t in t3 if t.name not in names], ho
    if setting == "named":
        t2 = [t for t in sio.TASKS16 if t.n == 2]; t3 = [t for t in sio.TASKS16 if t.n == 3]
        h2, h3 = 2, 2
    else:
        pool = sio.pool_tasks(); t2 = [t for t in pool if t.n == 2]; t3 = [t for t in pool if t.n == 3]
        h2, h3 = 4, 4
    ho = [t2[i] for i in rng.permutation(len(t2))[:h2]] + [t3[i] for i in rng.permutation(len(t3))[:h3]]
    names = {t.name for t in ho}
    tr = [t for t in t2 + t3 if t.name not in names]
    return tr, ho


def fit_slot(net, slot, X, Y, idx_fit, max_steps=FIT_STEPS, lr=0.1):
    """Change only the held-back task's own parameters; stop when the fit questions are all right."""
    arm = net.arm
    Xf, Yf = X[idx_fit], Y[idx_fit]
    tid = torch.full((len(idx_fit),), slot, dtype=torch.long)
    w = torch.full((len(idx_fit),), 1.0 / len(idx_fit))
    own = {"sep": "W2", "inputs": "W1", "gate": "G", "gates": "G", "vector": "Z", "vectors": "Z"}[arm]
    opt = torch.optim.Adam([net.p[own]], lr=lr)
    compute = 0.0
    for step in range(1, max_steps + 1):
        out, gm = net.forward(Xf, tid)
        if gm is not None:
            with torch.no_grad():
                oh, gh = net.forward(Xf, tid, hard=True)
            compute += net.fwd_count(Xf, tid, gh)
            ok = ((oh > 0).float() == Yf).all()
        else:
            ok = ((out.detach() > 0).float() == Yf).all()
        if bool(ok):
            break
        loss = sio.bce(out, Yf, w)
        compute += 3 * net.fwd_count(Xf, tid, gm.detach() if gm is not None else None) + net.gate_cost(tid)
        opt.zero_grad(); loss.backward()
        g = net.p[own].grad
        mask = torch.zeros_like(g)
        if arm == "sep": mask[:, slot] = 1
        elif arm == "inputs": mask[net.d_in + slot, :] = 1
        else: mask[slot] = 1
        g.mul_(mask)
        opt.step()
    return step, compute


def splits(n, rng):
    out = []
    for rep in range(3):
        idx = rng.permutation(n); out.append(("half", rep, idx[:n // 2], idx[n // 2:]))
    out.append(("all", 0, np.arange(n), np.arange(n)))
    for q in range(n):
        out.append(("loo", q, np.array([i for i in range(n) if i != q]), np.array([q])))
    return out


def run_seed(setting, seed):
    cfg = SETTINGS[setting]; H = cfg["H"]
    tr, ho = split(setting, seed)
    Ntr, Nho = len(tr), len(ho)
    X, Y, tid, w = sio.pack(tr)
    Xh = [sio.questions(t) for t in ho]
    rows = []
    for arm in ARMS:
        net = sio.Net(arm, Ntr + Nho, seed, hid=H)
        r = sio.train(net, X, Y, tid, w, lr=0.1, max_steps=3000)
        learned = int((r["acc"][:Ntr] == 1).sum())
        # held slots start from the mean of the trained task parameters (gate, vector) or zero (sep, inputs)
        with torch.no_grad():
            if arm in ("gate", "gates"): net.p["G"][Ntr:] = net.p["G"][:Ntr].mean(0)
            elif arm in ("vector", "vectors"): net.p["Z"][Ntr:] = net.p["Z"][:Ntr].mean(0)
            elif arm == "sep": net.p["W2"][:, Ntr:] = 0
            elif arm == "inputs": net.p["W1"][net.d_in + Ntr:, :] = 0
        fire_tr = float(sio.firing_share(net, None)[:Ntr].mean())
        base = {k: v.detach().clone() for k, v in net.p.items()}
        rng = np.random.default_rng(seed)
        for j, t in enumerate(ho):
            xh, yh = torch.tensor(Xh[j][0]), torch.tensor(Xh[j][1])
            n = len(yh)
            for mode, rep, fit, rest in splits(n, rng):
                nfit = len(fit)
                for k in net.p: net.p[k].data.copy_(base[k])
                steps, comp = fit_slot(net, Ntr + j, xh, yh, torch.tensor(fit))
                with torch.no_grad():
                    tt = torch.full((len(rest),), Ntr + j, dtype=torch.long)
                    out, gm = net.forward(xh[rest], tt, hard=True)
                    acc_rest = float(((out > 0).float() == yh[rest]).float().mean())
                    out_a, _ = net.forward(xh, torch.full((n,), Ntr + j, dtype=torch.long), hard=True)
                    acc_all = float(((out_a > 0).float() == yh).float().mean())
                    fire = float((gm.abs() > 0.5).float().mean()) if gm is not None else 1.0
                rows.append(dict(mode=mode, setting=setting, seed=seed, arm=arm, task=t.name, n_in=t.n, rep=rep, nfit=nfit,
                                 acc_rest=acc_rest, acc_all=acc_all, fit_steps=steps, fit_compute=comp, fire=fire,
                                 train_learned=learned, n_train=Ntr, fire_train=fire_tr))
    # baseline: fresh network from nothing, same hidden size, on the same few questions
    rng = np.random.default_rng(seed)
    for j, t in enumerate(ho):
        xh, yh = torch.tensor(Xh[j][0]), torch.tensor(Xh[j][1]); n = len(yh)
        for mode, rep, fit, rest in splits(n, rng):
            nfit = len(fit)
            net = sio.Net("sep", 1, seed * 100 + rep, hid=H)
            Xf, Yf = xh[fit], yh[fit]
            tidf = torch.zeros(len(fit), dtype=torch.long); wf = torch.full((len(fit),), 1.0 / len(fit))
            r = sio.train(net, Xf, Yf, tidf, wf, lr=0.1, max_steps=FIT_STEPS)
            with torch.no_grad():
                out, _ = net.forward(xh[rest], torch.zeros(len(rest), dtype=torch.long))
                acc_rest = float(((out > 0).float() == yh[rest]).float().mean())
            maj = float(yh[fit].mean() > 0.5) if len(fit) else 0.0
            base_acc = float(((yh[rest] == (1.0 if yh[fit].mean() > 0.5 else 0.0)).float().mean()))
            rows.append(dict(mode=mode, setting=setting, seed=seed, arm="base_rate", task=t.name, n_in=t.n, rep=rep, nfit=nfit,
                             acc_rest=base_acc, acc_all=float("nan"), fit_steps=0, fit_compute=0.0,
                             fire=1.0, train_learned=0, n_train=0, fire_train=1.0))
            rows.append(dict(mode=mode, setting=setting, seed=seed, arm="scratch", task=t.name, n_in=t.n, rep=rep, nfit=nfit,
                             acc_rest=acc_rest, acc_all=float("nan"), fit_steps=r["steps"], fit_compute=r["compute"],
                             fire=1.0, train_learned=0, n_train=0, fire_train=1.0))
    return rows


def table(setting):
    rows = [json.loads(l) for l in (HERE / f"e2_{setting}.jsonl").read_text().splitlines()]
    print(f"setting {setting}: seeds {sorted({r['seed'] for r in rows})}")
    print("arm      n_in  acc on unseen questions  fit-all acc  fit compute (median,1e3)  fit steps(med)  fire  trained tasks learned (mean)")
    for mode in ("all", "half", "loo"):
      print("--- fit on", {"all": "ALL the task's questions (can the fixed network express the task with only its own parameters?)", "half": "half of the task's questions, test on the other half", "loo": "all but one question, test on the one left out"}[mode])
      for arm in ARMS + ["scratch", "base_rate"]:
        for n_in in (2, 3):
            rs = [r for r in rows if r["arm"] == arm and r["n_in"] == n_in and r["mode"] == mode]
            if not rs: continue
            aa = [r["acc_all"] for r in rs if r["acc_all"] == r["acc_all"]]
            print(f"{arm:<9}{n_in:<5}{st.mean(r['acc_rest'] for r in rs):>8.3f}{(st.mean(aa) if aa else float('nan')):>22.3f}"
                  f"{st.median(r['fit_compute'] for r in rs)/1e3:>18.1f}{st.median(r['fit_steps'] for r in rs):>14.0f}"
                  f"{st.mean(r['fire'] for r in rs):>9.2f}{st.mean(r['train_learned'] for r in rs):>9.1f}/{rs[0]['n_train']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--setting", default="named"); ap.add_argument("--table", action="store_true")
    ap.add_argument("--seeds", default=None)
    a = ap.parse_args()
    if a.table: table(a.setting); sys.exit()
    seeds = SEEDS if a.seeds is None else [int(s) for s in a.seeds.split(",")]
    out = HERE / f"e2_{a.setting}.jsonl"
    for s in seeds:
        rows = run_seed(a.setting, s)
        with out.open("a") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        print("seed", s, "done", flush=True)
