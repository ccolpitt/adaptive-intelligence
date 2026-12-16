"""rc.py (20261216, agent recheck, round thirteen): rebuild six older findings (K1, L4, K3, E1, C2, M2) in the one program (rcop.py, a copy of
oneprogram/op.py with two knobs added). One resumable runner per experiment.
Usage: rc.py <exp: k1|l4|k3|e1|c2|m2> <seeds comma> <out.json>
Every run is one seed. Rows are written after each seed to out.json (a seed already in the file is skipped).
Arms are described in swarm/agents/recheck/handoff.md and in the registered records rc01..rc06."""
import sys, os, json, time
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, torch
import rcop as op
F = torch.nn.functional

BR = ["B1", "B2", "B3", "B4"]
LAD = ["copy", "not", "and", "or", "same", "different", "and_then_or", "n_equal", "n_less", "n_plus_one_check", "n_add", "c_all_ops", "B1", "B2", "B3", "B4"]
POOL3 = ["and_then_or", "or_then_and", "same_ab", "same_bc", "same_ac", "parity3", "majority3", "exactly_two3", "and3", "or3", "none3", "all_same3"]
FAITHFUL = dict(order="given", share="always")                 # K1/L4 design: every neuron open to every task, weights all open, slipped tasks practised; used with use_gate False


def sep_view(t, all_inputs=False, V=None):
    if all_inputs: return dict(name=t["name"], x=t["x"], y=t["y"], d=torch.zeros(0), cols=list(range(t["x"].shape[1])))
    cols = t["cols"]; used = sorted(set(t["y"].tolist())); m = {v: i for i, v in enumerate(used)}
    return dict(name=t["name"], x=t["x"][:, cols], y=torch.tensor([m[int(v)] for v in t["y"]]), d=torch.zeros(0), cols=list(range(len(cols)))), len(cols), len(used)


def run_one(tasks, D, K, V, seed, hp, gate):
    L = op.Learner(tasks, D, K, V, seed, hp, use_gate=gate); r = L.run(); net = L.net
    log = r.pop("log")
    r["skipped"] = sum(1 for e in log if e.get("skipped")); r["shared_n"] = sum(1 for e in log if e.get("shared")); r["slips"] = sum(e.get("slips", 0) for e in log)
    r["params"] = net.W.numel() + net.b.numel() + net.Wo.numel() + ((net.G.numel() + net.gb.numel()) if (gate and net.use_gate) else 0)
    r["steps"] = {e["task"]: e["steps"] for e in log}
    r.pop("final"); r.pop("expo")
    return r


def sep_total(tasks, seed, all_inputs):
    out = dict(all_ok=True, seconds=0.0, ledger_total=0.0, params=0, expo_all=0, H=0, n_right=0)
    for t in tasks:
        if all_inputs:
            tv = sep_view(t, True); Ds, Vs = t["x"].shape[1], int(max(t["y"])) + 1
            Vs = SEP_V
        else: tv, Ds, Vs = sep_view(t)
        L = op.Learner([tv], Ds, 0, Vs, seed, {}, use_gate=False); r = L.run()
        out["all_ok"] &= r["all_ok"]; out["n_right"] += int(r["all_ok"]); out["seconds"] += r["seconds"]; out["ledger_total"] += r["ledger_total"]
        out["expo_all"] += r["expo_all"]; out["H"] += L.net.H
        out["params"] += L.net.W.numel() + L.net.b.numel() + L.net.Wo.numel()
    return out


SEP_V = 0


def menu_run(names, seed, arms, with_sep=True, sep_all=True):
    global SEP_V
    tasks, D, K, vocab = op.build_menu(names); V = len(vocab); SEP_V = V
    out = dict(seed=seed, D=D, K=K, V=V, arms={})
    rng = np.random.default_rng(seed)
    perm = [tasks[i] for i in rng.permutation(len(tasks))]
    out["random_order"] = [t["name"] for t in perm]
    for arm, (hp, gate, order) in arms.items():
        ts = tasks if order == "menu" else perm if order == "random" else list(reversed(tasks))
        out["arms"][arm] = run_one(ts, D, K, V, seed, hp, gate)
    if with_sep: out["sep"] = sep_total(tasks, seed, False)
    if sep_all: out["sep_all"] = sep_total(tasks, seed, True)
    return out


OPEN = dict(FAITHFUL, lr_shared=1.0)                            # old weights move at the full step, as in K1 ("weights left open")
ARMS_K1 = {"full": (dict(), True, "menu"), "faithful": (dict(FAITHFUL), False, "menu"), "faithful_open": (dict(OPEN), False, "menu"),
           "faithful_reversed": (dict(FAITHFUL), False, "reverse")}
ARMS_L4 = {"full": (dict(), True, "menu"), "faithful": (dict(FAITHFUL), False, "menu"), "faithful_open": (dict(OPEN), False, "menu"),
           "faithful_random": (dict(FAITHFUL), False, "random")}
ARMS_K3 = {"chosen": (dict(), True, "menu"), "menu_order": (dict(order="given"), True, "menu"), "random_order": (dict(order="given"), True, "random"),
           "hard_to_easy": (dict(order="given"), True, "reverse")}


# ------------------------------------------------------------------------------------------------------------------ E1
def e1_seed(seed):
    rng = np.random.default_rng(seed); names = [POOL3[i] for i in rng.permutation(len(POOL3))[:6]]
    tasks, D, K, vocab = op.build_menu(names); V = len(vocab)
    arms = {"slipped_only": dict(n_old=6), "slipped_only_look_every_test": dict(n_old=6, old_every=1), "practise_everything": dict(practise_all=True),
            "never_go_back": dict(n_old=0, old_check=False)}
    out = dict(seed=seed, names=names, arms={})
    for arm, extra in arms.items():
        hp = dict(FAITHFUL, n0=2, grow=1, **extra)
        out["arms"][arm] = run_one(tasks, D, K, V, seed, hp, False)
        # a task counts at the end if its own questions are all right in the final network
    return out


# ------------------------------------------------------------------------------------------------------------------ C2
C2_TASKS = ["and", "or", "same", "different", "same_ab", "and_then_or", "parity3"]


def prune(L, t, max_retrain=300):
    """Delete the hidden neuron whose loss hurts least, retrain at most max_retrain steps, keep the deletion only if every question is right; repeat until none can go."""
    net = L.net; steps_used = 0; cost = 0.0
    def right(): return (net.forward_answer(t["x"], t["d"]).argmax(1) == t["y"]).all().item()
    while net.H > 1:
        base = [p.data.clone() for p in (net.W, net.b, net.Wo)]
        with torch.no_grad():
            hurt = []
            for h in range(net.H):
                keep = [i for i in range(net.H) if i != h]; a = torch.tanh(t["x"] @ net.W.data[keep].T + net.b.data[keep]) @ net.Wo.data[:, keep].T
                hurt.append(float(F.cross_entropy(a, t["y"])))
        order = np.argsort(hurt); done = False
        for h in order:
            keep = torch.tensor([i for i in range(net.H) if i != h]); bW, bb, bWo = net.W.data.clone(), net.b.data.clone(), net.Wo.data.clone()
            net.keep_neurons(keep); L.fresh_opt(); ok = right()
            for s in range(max_retrain):
                if ok: break
                L.o.zero_grad(); F.cross_entropy(net(t["x"], t["d"].expand(len(t["x"]), -1)), t["y"]).backward(); L.o.step(); steps_used += 1
                cost += 3 * L.Cfull() * len(t["x"])
                if (s + 1) % 10 == 0: ok = right()
            if ok: done = True; break
            P = torch.nn.Parameter; net.W = P(bW); net.b = P(bb); net.Wo = P(bWo)
            net.G = P(torch.zeros(net.K, net.H), requires_grad=False); net.gb = P(-torch.ones(net.H), requires_grad=False); L.fresh_opt()
        if not done: break
    return steps_used, cost


def c2_seed(seed):
    out = dict(seed=seed, tasks={})
    for name in C2_TASKS:
        tasks, D, K, vocab = op.build_menu([name]); t = tasks[0]; tv, Ds, Vs = sep_view(t)
        r = {}
        for arm, hp in {"grow": dict(n0=1, grow=1), "fixed1": dict(n0=1, hmax=1)}.items():
            L = op.Learner([tv], Ds, 0, Vs, seed, hp, use_gate=False); res = L.run()
            r[arm] = dict(learned=bool(res["all_ok"]), H=L.net.H, ledger=res["ledger_total"], seconds=res["seconds"])
            if arm == "grow" and res["all_ok"]:
                t0 = time.process_time(); st, c = prune(L, tv); r[arm].update(H_pruned=L.net.H, prune_steps=st, prune_ledger=c, prune_seconds=time.process_time() - t0)
        for k in (2, 3, 4):                                   # the smallest fixed size that learns the task (found by trying)
            L = op.Learner([tv], Ds, 0, Vs, seed, dict(n0=k, hmax=k), use_gate=False); res = L.run(); r[f"fixed{k}"] = dict(learned=bool(res["all_ok"]), H=L.net.H)
        out["tasks"][name] = r
    return out


# ------------------------------------------------------------------------------------------------------------------ M2
M2_TASKS = ["add3", "addsub", "n_compare", "c_all_ops"]
M2_ARMS = {"large20": dict(n0=20, hmax=20), "large20_wd1e-3": dict(n0=20, hmax=20, wd=1e-3), "grown": dict(n0=1, grow=1), "grown_wd1e-3": dict(n0=1, grow=1, wd=1e-3),
           "grown_wd1e-2": dict(n0=1, grow=1, wd=1e-2)}


def m2_seed(seed):
    out = dict(seed=seed, tasks={})
    for name in M2_TASKS:
        tasks, D, K, vocab = op.build_menu([name]); t = tasks[0]; tv, Ds, Vs = sep_view(t)
        rng = np.random.default_rng(seed + 31); q = len(tv["x"]); perm = rng.permutation(q); nh = q // 3; held = torch.tensor(perm[:nh]); tr = torch.tensor(perm[nh:])
        ttr = dict(tv, x=tv["x"][tr], y=tv["y"][tr]); yh = tv["y"][held]
        common = torch.bincount(ttr["y"], minlength=Vs).argmax()
        r = dict(n_train=len(tr), n_held=nh, commonest=float((yh == common).float().mean()))
        for arm, hp in M2_ARMS.items():
            L = op.Learner([ttr], Ds, 0, Vs, seed, hp, use_gate=False); res = L.run()
            acc = float((L.net.forward_answer(tv["x"][held], tv["d"]).argmax(1) == yh).float().mean())
            r[arm] = dict(fitted=bool(res["all_ok"]), H=L.net.H, held=acc, ledger=res["ledger_total"], seconds=res["seconds"])
        out["tasks"][name] = r
    return out


# ------------------------------------------------------------------------------------------------------------------ tuned separate side (check on the label for K1 and L4)
GRID = [4, 8, 12, 16, 24, 32, 48, 64]


def tuned_seed(seed):
    out = dict(seed=seed, menus={})
    for label, names in (("brackets", BR), ("ladder", LAD)):
        global SEP_V
        tasks, D, K, vocab = op.build_menu(names); V = len(vocab); SEP_V = V
        one = run_one(tasks, D, K, V, seed, dict(FAITHFUL), False)
        tot = dict(ledger_total=0.0, seconds=0.0, all_ok=True, sizes={})
        for t in tasks:
            tv, Ds, Vs = sep_view(t); best = None
            for k in GRID:                                       # every fixed size tried; the cheapest that learns every question is kept (tuning cost NOT charged: favours separate networks)
                L = op.Learner([tv], Ds, 0, Vs, seed, dict(n0=k, hmax=k), use_gate=False); r = L.run()
                if r["all_ok"] and (best is None or r["ledger_total"] < best[0]): best = (r["ledger_total"], r["seconds"], k)
            if best is None: tot["all_ok"] = False; continue
            tot["ledger_total"] += best[0]; tot["seconds"] += best[1]; tot["sizes"][t["name"]] = best[2]
        out["menus"][label] = dict(one=dict(ledger_total=one["ledger_total"], seconds=one["seconds"], all_ok=one["all_ok"], H=one["H"]), sep_tuned=tot)
    return out


GRID1 = [16, 24, 32, 48, 64, 96, 128]


def tuned1_seed(seed):
    """the one network of K1's design at a FIXED size picked from GRID1 as the cheapest that learns every task (tuning cost not charged), two settings of the old-weight step"""
    out = dict(seed=seed, menus={})
    for label, names in (("brackets", BR), ("ladder", LAD)):
        tasks, D, K, vocab = op.build_menu(names); V = len(vocab); out["menus"][label] = {}
        for sname, base in (("faithful", FAITHFUL), ("open", OPEN)):
            best = None
            for k in GRID1:
                r = run_one(tasks, D, K, V, seed, dict(base, n0=k, hmax=k), False)
                if r["all_ok"] and (best is None or r["ledger_total"] < best["ledger_total"]): best = dict(ledger_total=r["ledger_total"], seconds=r["seconds"], H=k, all_ok=True)
            out["menus"][label][sname] = best or dict(ledger_total=float("inf"), seconds=float("inf"), H=None, all_ok=False)
    return out


def c2b_seed(seed):
    out = dict(seed=seed, tasks={})
    for name in ["same", "different", "same_ab", "parity3"]:
        tasks, D, K, vocab = op.build_menu([name]); tv, Ds, Vs = sep_view(tasks[0])
        L = op.Learner([tv], Ds, 0, Vs, seed, dict(n0=1, grow=1), use_gate=False); res = L.run(); r = dict(learned=bool(res["all_ok"]), H=L.net.H, ledger=res["ledger_total"])
        if res["all_ok"]:
            st_, c = prune(L, tv, max_retrain=1000); r.update(H_pruned=L.net.H, prune_steps=st_, prune_ledger=c)
        out["tasks"][name] = r
    return out


if __name__ == "__main__":
    which, seeds, path = sys.argv[1], [int(s) for s in sys.argv[2].split(",")], sys.argv[3]
    rows = json.load(open(path)) if os.path.exists(path) else {}
    for s in seeds:
        if str(s) in rows: continue
        t0 = time.time()
        if which == "k1": r = menu_run(BR, s, ARMS_K1)
        elif which == "l4": r = menu_run(LAD, s, ARMS_L4)
        elif which == "k3": r = menu_run(LAD, s, ARMS_K3, with_sep=False, sep_all=False)
        elif which == "e1": r = e1_seed(s)
        elif which == "c2": r = c2_seed(s)
        elif which == "m2": r = m2_seed(s)
        elif which == "tuned": r = tuned_seed(s)
        elif which == "c2b": r = c2b_seed(s)
        elif which == "tuned1": r = tuned1_seed(s)
        rows[str(s)] = r; json.dump(rows, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
        print(which, s, "wall %.1f" % (time.time() - t0), flush=True)
