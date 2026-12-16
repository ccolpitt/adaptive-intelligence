"""exp.py (20261216, oneprogram): run one menu of tasks on the one program, its pieces taken out one at a time, and separate networks.
Usage: exp.py <set: brackets|ladder|chain> <seeds comma> <out.json>   (resumable: seeds already in out.json are skipped)"""
import sys, os, json, time
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, torch
import op

SETS = dict(brackets=["B1", "B2", "B3", "B4"],
            ladder=["copy", "not", "and", "or", "same", "different", "and_then_or", "n_equal", "n_less", "n_plus_one_check", "n_add", "c_all_ops",
                    "B1", "B2", "B3", "B4"],
            chain=["count2", "count3", "count4", "count5", "count6", "half6"])
ARMS = dict(full={}, no_quick_test={"share": "always"}, never_share={"share": "never"}, given_order={"order": "given"}, no_practice={"n_old": 0},
            no_switches={"_nogate": True})
SCR = os.environ.get("KIROCREW_SCRATCH", "/tmp")


def params(net, with_gate=True):
    n = net.W.numel() + net.b.numel() + net.Wo.numel()
    return n + ((net.G.numel() + net.gb.numel()) if (with_gate and net.use_gate) else 0)


def ans_seconds(net, x, d, reps=300):
    """seconds per question, answering one question at a time (the instruction is computed with each question)."""
    f = net.forward_answer; xs = [x[i:i + 1] for i in range(min(len(x), 16))]
    with torch.no_grad():
        for xi in xs: f(xi, d)
        t0 = time.perf_counter()
        for _ in range(reps // len(xs) + 1):
            for xi in xs: f(xi, d)
        n = (reps // len(xs) + 1) * len(xs)
    return (time.perf_counter() - t0) / n


def sep_view(t):
    cols = t["cols"]; used = sorted(set(t["y"].tolist())); m = {v: i for i, v in enumerate(used)}
    return dict(name=t["name"], x=t["x"][:, cols], y=torch.tensor([m[int(v)] for v in t["y"]]), d=torch.zeros(0), cols=list(range(len(cols)))), len(cols), len(used)


def run_arm(tasks, D, K, V, seed, hp, nogate=False):
    L = op.Learner(tasks, D, K, V, seed, hp, use_gate=not nogate); r = L.run(); net = L.net
    r.pop("log", None)
    r["params"] = params(net); r["params_no_gate"] = params(net, False)
    r["ans_cost"] = {t["name"]: L.Copen(t) + L.gate_cost() for t in tasks}            # per question, switches computed with each question
    r["open"] = {t["name"]: net.n_open(t["d"]) for t in tasks}
    return r, L


def one_seed(names, seed, order_shuffle=False):
    tasks, D, K, vocab = op.build_menu(names); V = len(vocab); out = dict(seed=seed, D=D, K=K, V=V, arms={})
    if order_shuffle:
        rng = np.random.default_rng(seed); tasks = [tasks[i] for i in rng.permutation(len(tasks))]; out["order"] = [t["name"] for t in tasks]
    for arm, hp in (ARMS.items() if not order_shuffle else [("given_order", {"order": "given"})]):
        hp = dict(hp); nogate = hp.pop("_nogate", False)
        r, L = run_arm(tasks, D, K, V, seed, hp, nogate)
        if arm == "full":
            net = L.net; p = os.path.join(SCR, f"oneprogram_{seed}_{len(names)}.pt"); op.save_artifact(net, p)
            net2 = op.load_artifact(p); same = all(torch.equal(net.forward_answer(t["x"], t["d"]), net2.forward_answer(t["x"], t["d"])) for t in tasks)
            right2 = {t["name"]: (net2.forward_answer(t["x"], t["d"]).argmax(1) == t["y"]).float().mean().item() for t in tasks}
            r["reload_identical"] = bool(same); r["reload_all_right"] = all(v == 1.0 for v in right2.values()); r["artifact_bytes"] = os.path.getsize(p); os.remove(p)
            r["ans_sec"] = {t["name"]: ans_seconds(net, t["x"], t["d"]) for t in tasks}
        out["arms"][arm] = r
    if order_shuffle: return out
    sep = dict(all_ok=True, seconds=0.0, ledger_total=0.0, params=0, expo={}, expo_all=0, ans_cost={}, ans_sec={}, H={}, n_right=0)
    for t in tasks:
        tv, Ds, Vs = sep_view(t); L = op.Learner([tv], Ds, 0, Vs, seed, {}, use_gate=False); r = L.run()
        sep["all_ok"] &= r["all_ok"]; sep["n_right"] += int(r["all_ok"]); sep["seconds"] += r["seconds"]; sep["ledger_total"] += r["ledger_total"]
        sep["params"] += params(L.net); sep["expo"][t["name"]] = r["expo"][t["name"]]; sep["expo_all"] += r["expo_all"]; sep["H"][t["name"]] = L.net.H
        sep["ans_cost"][t["name"]] = L.Copen(tv); sep["ans_sec"][t["name"]] = ans_seconds(L.net, tv["x"], tv["d"])
    out["sep"] = sep
    return out


if __name__ == "__main__":
    which, seeds, path = sys.argv[1], [int(s) for s in sys.argv[2].split(",")], sys.argv[3]
    rows = json.load(open(path)) if os.path.exists(path) else {}
    for s in seeds:
        key = str(s)
        if key in rows: continue
        t0 = time.time()
        if which == "chain_shuffled": r = one_seed(SETS["chain"], s, order_shuffle=True)
        else: r = one_seed(SETS[which], s)
        rows[key] = r; json.dump(rows, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
        f = r["arms"].get("full", r["arms"].get("given_order"))
        print(which, s, "ok", f["all_ok"], "H", f["H"], "sec %.1f" % f["seconds"], "sep_ok", r.get("sep", {}).get("all_ok"), "wall %.0f" % (time.time() - t0), flush=True)
