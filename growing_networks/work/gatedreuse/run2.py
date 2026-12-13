"""run.py FAM N SEEDS VARIANTS TAG [baselines=auto]
VARIANTS: comma list of names from VAR (below). For each seed: S1 and decide's rules (fresh_w, a2, b0) are read from decide's
cache when the seed is there (200-209), else computed here (same code, same hp_chosen). Gated variants are always computed here.
Rows -> cache/rows_<TAG>_<fam>_<n>.json (resumable)."""
import sys, json, time
from gr2 import *
import dl as DL

HPC = json.load(open(Path(HERE0).parent / "decide" / "hp_chosen.json"))
VAR = {
    "go": dict(reads="all", gstart=1.0),                       # gates start open, hidden and answer neurons readable
    "gc": dict(reads="all", gstart=-1.0),                      # start closed
    "ao": dict(reads="ans", gstart=1.0),                       # answer neurons only
    "ac": dict(reads="ans", gstart=-1.0),
    "gf": dict(reads="all", gstart=0.5, glr=0.3),               # fast gates
    "af": dict(reads="ans", gstart=0.5, glr=0.3),
    "as": dict(reads="ans", gstart=2.0, glr=0.15),              # slow gates: open gates need ~13 steps of one-sided push to close
    "gs": dict(reads="all", gstart=2.0, glr=0.15),
    "ap": dict(reads="ans", gstart=3.0, glr=0.05),              # very slow gates: ~60 steps of one-sided push to close
    "gp": dict(reads="all", gstart=3.0, glr=0.05),
}


def order(famname, tasks):
    return sorted(tasks, key=lambda t: s1_cfg(t)["med"] or 1e18) if famname == "ops" else list(tasks)


def baselines(famname, n, seed, tasks):
    D = base_rows(famname, n).get(str(seed), {})
    row = {}
    if "s1" in D: row["s1"] = D["s1"]
    else:
        s = separate1(tasks, seed); row["s1"] = dict(compute=s["compute"], ok=s["ok"], memory=s["memory"], per_question=s["per_question"])
    for r in ("fresh_w", "a2", "b0"):
        if r in D: row[r] = D[r]
        else:
            hp = dict(HPC.get("all", {}), **HPC.get(r, {})); row[r] = DL.learn(tasks, r, seed, hp)
    return row


if __name__ == "__main__":
    famname, n = sys.argv[1], int(sys.argv[2]); seeds = [int(x) for x in sys.argv[3].split(",")]
    variants = sys.argv[4].split(";"); tag = sys.argv[5]
    f = MYC / f"rows_{tag}_{famname}_{n}.json"; rows = jload(f)
    for sd in seeds:
        tasks = order(famname, dh.fam(famname, n)); cur = rows.get(str(sd), {})
        if "s1" not in cur: cur.update(baselines(famname, n, sd, tasks))
        for v in variants:
            if v in cur: continue
            spec = v.split("@"); name = spec[0]; hp = dict(VAR[name.split("+")[0]])
            if len(spec) > 1: hp["lam"] = float(spec[1])
            if len(spec) > 2: hp.update(json.loads(spec[2]))
            t0 = time.time(); r = learn_gated(tasks, sd, hp); r["seconds"] = time.time() - t0; cur[v] = r
        rows[str(sd)] = cur; jsave(f, rows)
        s1 = cur["s1"]["compute"]
        print(famname, n, sd, " ".join(f"{k}:{cur[k]['compute']/s1:.2f}{'' if cur[k].get('all_ok', cur[k].get('ok', True)) else '!'}" for k in ["fresh_w", "a2", "b0"] + variants if k in cur), flush=True)
