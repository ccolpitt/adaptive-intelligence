"""crun.py FAM N SEEDS ARMS TAG [hp json]   (copyadapt, round nine)
One family at one number of tasks; per seed, for each arm one row (resumable, one json per family/size/tag in cache/).
Arms: s1 (separate, tuned per task, decide's S1), fresh_w (separate with warm-up and growth: every trick),
a (decide's frozen reading of old neurons, as registered in round eight), shared (open weights with lessons: round
seven/eight's learner), frozen (reading frozen old neurons, new head starts as the related old head: no copies),
copy_all / copy_allhidden / copy_lastnet / copy_related / copy_lastlayer / copy_allmerge (changeable copies; see ccopy.py).
Families: nested (B1..B4), shuf (B1 and B2 with answers shuffled over questions, then B3, B4), shufv (answer values permuted),
ops (different operations on the same two numbers, n tasks), ladder (16 rungs of the task ladder)."""
import sys, json
from ccopy import *


def order_easy_s1(famname, tasks):
    return sorted(tasks, key=lambda t: s1_cfg(t)["med"] or 1e18)

sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepladder")
HPJ = {}


def ladder_tasks():
    import dl as D
    d = D.data(); out = []
    for r in D.ORDER:
        X, Y, act = d[r]["X"], d[r]["Y"], d[r]["act"]
        out.append(dict(name=r, x=X, y=Y, cols=torch.where(act > 0)[0], ycols=torch.arange(Y.shape[1]), nout=Y.shape[1], skill=""))
    return out


def fam2(name, n):
    if name == "shuf" or name == "shufv":
        base = fam("nested", 4); out = []
        for i, t in enumerate(base):
            if i < 2:
                if name == "shuf":
                    perm = torch.tensor(np.random.default_rng(1000 + i).permutation(len(t["x"])))
                    t = dict(t, name=t["name"] + "s", y=t["y"][perm])
                else:
                    pv = torch.tensor(np.random.default_rng(2000 + i).permutation(t["y"].shape[1]))
                    t = dict(t, name=t["name"] + "v", y=t["y"][:, pv])
            out.append(t)
        return out
    if name == "ladder": return ladder_tasks()
    if name == "ops": return order_easy_s1("ops", fam("ops", n))
    return fam(name, n)


def compact(r):
    return dict(all_ok=r["all_ok"], compute=r["compute"], memory=r["memory"], neurons=r.get("neurons"),
                per_question=r.get("per_question"),
                stages=[{k: v for k, v in s.items() if k not in ("trial",)} for s in r["stages"]])


def run_arm(arm, famname, n, tasks, seed, hp, state):
    if arm == "s1":
        r = separate1(tasks, seed); return dict(all_ok=r["ok"], compute=r["compute"], memory=r["memory"], per_question=r["per_question"], stages=[])
    if arm == "shared":
        cfg = state["shared_cfg"]; r = teach_sequence(tasks, cfg["N"], seed, lr=cfg["lr"], keep_net=True); C = r["net"].connections(); del r["net"]
        return dict(all_ok=r["all_ok"], compute=r["compute"], memory=C, per_question={t["name"]: C for t in tasks}, N=cfg["N"],
                    stages=[dict(task=s["task"], steps=s["steps"], compute=s["compute"], ok=s["ok"]) for s in r["stages"]])
    if arm in ("fresh_w", "a"):
        r = learn(tasks, arm, seed, dict(HPC, **hp.get(arm, {}), **hp.get("all", {}))); return compact(r)
    if arm.startswith("copy_") or arm == "frozen":
        v = arm[5:] if arm.startswith("copy_") else "frozen"
        h = dict(hp.get("all", {}), **hp.get(arm, {}))
        if v.endswith("_pc"): v = v[:-3]; h["prune_charge"] = True                          # ledger counts only blocks whose outputs are used
        if v.endswith("_cc"): v = v[:-3]; h["probe_k"] = 4; h["abl_q"] = 16                  # cheaper choosing: probe only the 4 latest tasks, switch neurons off on 16 questions
        if v.endswith("_hf"): v = v[:-3]; h["lr_fresh_copy"] = 0.1; h["lr_copy"] = h.get("lr_copy", 0.01)      # fresh neurons and head at the step size separate networks use
        if v.endswith("_fc"): v = v[:-3]; h["fresh_old"] = False          # fresh neurons read only the task's own inputs, not old neurons
        kw = {k: h.pop(k) for k in ("eps", "frac") if k in h}
        return compact(learn_copy(tasks, v, seed, h, **kw))
    raise KeyError(arm)


if __name__ == "__main__":
    famname, n = sys.argv[1], int(sys.argv[2]); seeds = [int(s) for s in sys.argv[3].split(",")]; arms = sys.argv[4].split(","); tag = sys.argv[5]
    hp = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
    f = CACHE / f"rows_{tag}_{famname}_{n}.json"; rows = jload(f)
    state = {}
    if famname in ("nested", "shuf", "shufv"):
        state["shared_cfg"] = json.load(open(UC / "sh_a_brackets_4_easy_hard.json"))
    for sd in seeds:
        tasks = fam2(famname, n); cur = rows.get(str(sd), {})
        for arm in arms:
            if arm in cur: continue
            if arm == "shared" and "shared_cfg" not in state: continue
            t0 = time.time(); cur[arm] = run_arm(arm, famname, n, tasks, sd, hp, state); cur[arm]["seconds"] = time.time() - t0
            rows[str(sd)] = cur; jsave(f, rows)
            base = cur.get("fresh_w", {}).get("compute")
            print(famname, n, sd, arm, f"{cur[arm]['compute']:.3e}", "ok" if cur[arm]["all_ok"] else "NOT-ALL-RIGHT", f"x{cur[arm]['compute']/base:.2f} of fresh_w" if base else "", f"mem {cur[arm]['memory']}", f"{cur[arm]['seconds']:.0f}s", flush=True)
