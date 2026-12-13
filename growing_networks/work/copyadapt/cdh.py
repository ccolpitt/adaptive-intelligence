"""decide: families, separate-network baseline (tuned, as in round seven), runners."""
import sys, json, os, time, itertools
from cdl import *
CACHE = HERE / "cache"; CACHE.mkdir(exist_ok=True); UC = Path("/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/decide/ucache")
TUNE_SEEDS = [100, 101, 102, 103]
SEP_N = [12, 16, 24, 32, 48, 64]; LRS = [0.03, 0.1]
R_OPS = ["add", "less_eq", "max", "absdiff", "sub", "min", "mul", "addmod", "submod", "mulmod", "equal", "rsub"]


def jload(p, d=None): return json.load(open(p)) if os.path.exists(p) else (d if d is not None else {})
def jsave(p, o): json.dump(o, open(p, "w"))


_SK = {}


def skills_ext():
    """Number relations R (12), logic L (4), brackets B1..B4 in the layout of ul.skills_all, plus a selector column per task."""
    if "s" in _SK: return _SK["s"]
    a = np.array([(p, q) for p in range(V) for q in range(V)]); xs_n = onehot(a)
    bits = np.array(list(itertools.product([0, 1], repeat=8)), dtype=np.int64); xs_l = bits.astype(np.float32)
    import data as bdata
    bt = {n: bdata.task_full(n) for n in ["B1", "B2", "B3", "B4"]}; Db = bt["B1"]["x"].shape[1]; D = 24 + Db

    def place(xb, off):
        x = np.zeros((len(xb), D), dtype=np.float32); x[:, off:off + xb.shape[1]] = xb; return x, list(range(off, off + xb.shape[1]))
    raw = {}
    for nm in R_OPS:
        if nm == "less_eq": ans = np.array([int(p < q) + 2 * int(p == q) for p, q in a[:, :2]])
        else: ans = np.array([OPS[nm](int(p), int(q)) for p, q in a[:, :2]])
        x, c = place(xs_n, 0); raw["R_" + nm] = dict(name="R_" + nm, x=x, cols=c, ans=ans, skill="R")
    L = {"L_parity6": bits[:, :6].sum(1) % 2,
         "L_xor_and_or": ((bits[:, 0] ^ bits[:, 1]) & (bits[:, 2] ^ bits[:, 3])) | ((bits[:, 4] ^ bits[:, 5]) & bits[:, 6]),
         "L_dnf": (bits[:, 0] & bits[:, 1]) | (bits[:, 2] & bits[:, 3]) | (bits[:, 4] & bits[:, 5]) | (bits[:, 6] & bits[:, 7]),
         "L_majority": (bits.sum(1) >= 4).astype(int)}
    for nm, ans in L.items():
        x, c = place(xs_l, 16); raw[nm] = dict(name=nm, x=x, cols=c, ans=ans, skill="L")
    for nm in bt:
        x, c = place(bt[nm]["x"].numpy(), 24); raw[nm] = dict(name=nm, x=x, cols=c, ans=bt[nm]["ans"], skill="B")
    ids = list(raw)
    for nm, t in raw.items():
        sel = np.zeros((len(t["x"]), len(ids)), dtype=np.float32); sel[:, ids.index(nm)] = 1; t["x"] = np.concatenate([t["x"], sel], 1)
    _SK["s"] = {t["name"]: t for t in finalize(list(raw.values()))}
    return _SK["s"]


MIX = {4: ["R_add", "L_xor_and_or", "B2", "R_max"],
       8: ["R_add", "L_parity6", "B1", "R_max", "L_xor_and_or", "B2", "R_absdiff", "L_dnf"],
       16: ["R_add", "L_parity6", "B1", "R_max", "L_xor_and_or", "R_sub", "B2", "R_absdiff", "L_dnf", "R_min", "R_addmod", "B3",
            "R_less_eq", "L_majority", "B4", "R_mul"]}
SKL = {4: ["R_add", "L_parity6", "R_max", "L_xor_and_or"],
       8: ["R_add", "L_parity6", "R_max", "L_xor_and_or", "R_absdiff", "L_dnf", "R_sub", "L_majority"],
       16: ["R_add", "L_parity6", "R_max", "L_xor_and_or", "R_absdiff", "L_dnf", "R_sub", "L_majority", "R_min", "R_addmod",
            "R_less_eq", "R_mul", "R_submod", "R_mulmod", "R_equal", "R_rsub"]}


def fam(name, n):
    """name in nested (B1..B4 for n<=4, chain tasks for 8), ops, skills (R and L only), mixed (B1..B4 among R and L)."""
    if name == "nested": return family("a_brackets", n) if n <= 4 else family("a_chain", n)
    if name == "chain": return family("a_chain", n)
    if name == "ops": return family("c_ops", n)
    if name == "skills": return [skills_ext()[k] for k in SKL[n]]
    if name == "mixed": return [skills_ext()[k] for k in MIX[n]]
    raise KeyError(name)


def sep_cfg_for(famname, t, need=3, cap=2500):
    """Tuned (size, step size) of a separate network for one task: the same procedure as round seven, cached by task name."""
    key = f"{famname}:{t['name']}"
    f = CACHE / "sep_cfg.json"; c = jload(f)
    if key in c: return c[key]
    # reuse round seven's tuning (same tasks, same seeds 100-103, same grid) where it exists
    for fn in UC.glob("sep_*.json"):
        u = jload(fn)
        if t["name"] in u and u[t["name"]].get("med") and (famname in ("ops", "chain", "nested") or True):
            ufam = fn.stem[4:]
            ok = {"ops": ["c_ops"], "nested": ["a_brackets", "a_chain"], "chain": ["a_chain"], "mixed": ["d_mixed", "d_skills", "d_grouped"], "skills": ["d_mixed", "d_skills", "d_grouped"]}[famname]
            if ufam in ok:
                c[key] = dict(N=u[t["name"]]["N"], lr=u[t["name"]]["lr"], med=u[t["name"]]["med"], src=fn.stem); jsave(f, c); return c[key]
    best = None
    for N in SEP_N:
        for lr in LRS:
            rs = [alone(t, N, s, lr=lr, max_steps=cap) for s in TUNE_SEEDS]
            nok = sum(r["ok"] for r in rs); med = float(np.median([r["compute"] for r in rs]))
            if nok >= need and (best is None or med < best[2]): best = (N, lr, med)
    c = jload(f); c[key] = dict(N=best[0], lr=best[1], med=best[2], src="own") if best else dict(N=64, lr=0.03, med=None, src="own-failed")
    jsave(f, c); return c[key]


def order_easy(famname, tasks):
    """Round seven's order: easy to hard by the tuned separate cost (nested and mixed keep their natural order)."""
    if famname in ("nested", "chain", "mixed"): return list(tasks)
    med = {t["name"]: (sep_cfg_for(famname, t)["med"] or 1e18) for t in tasks}
    return sorted(tasks, key=lambda t: med[t["name"]])


def separate(famname, tasks, seed):
    """One tuned network per task (its own columns). Returns summed compute, all-right, and per-question cost and memory."""
    tot = 0; ok = True; per = {}
    for t in tasks:
        c = sep_cfg_for(famname, t); r = alone(t, c["N"], seed, lr=c["lr"]); tot += r["compute"]; ok &= r["ok"]; per[t["name"]] = r["C"]
    return dict(compute=tot, ok=ok, per_question=per, memory=sum(per.values()))


# ---------------------------------------------------------------- same-architecture separate baseline ("S1")
S1_N = [4, 8, 12, 16, 24, 32, 48, 64]


def alone1(t, N, seed, lr, max_steps=4000, hp=None):
    """One separate network of ONE hidden layer of N neurons for one task, fixed size, same code and ledger as the learner."""
    h = dict(HP, lr=lr, maxn=0, **(hp or {})); a = Frozen(State(), t, False, N, seed, h); ok = a.run(max_steps)
    return dict(compute=a.work, ok=ok, C=a.conn(), steps=a.steps)


def s1_cfg(t, need=3, cap=2500):
    f = CACHE / "s1_cfg.json"; c = jload(f)
    if t["name"] in c: return c[t["name"]]
    best = None
    for N in S1_N:
        for lr in LRS:
            rs = [alone1(t, N, s, lr, max_steps=cap) for s in TUNE_SEEDS]
            nok = sum(r["ok"] for r in rs); med = float(np.median([r["compute"] for r in rs]))
            if nok >= need and (best is None or med < best[2]): best = (N, lr, med)
    c = jload(f); c[t["name"]] = dict(N=best[0], lr=best[1], med=best[2]) if best else dict(N=64, lr=0.1, med=None)
    jsave(f, c); return c[t["name"]]


def separate1(tasks, seed):
    tot = 0; ok = True; per = {}
    for t in tasks:
        c = s1_cfg(t); r = alone1(t, c["N"], seed, c["lr"]); tot += r["compute"]; ok &= r["ok"]; per[t["name"]] = r["C"]
    return dict(compute=tot, ok=ok, per_question=per, memory=sum(per.values()))
