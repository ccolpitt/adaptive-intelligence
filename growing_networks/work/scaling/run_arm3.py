"""run_arm.py FAM N ARM SEEDSTART SEEDEND [tag]: runs one arm of teach2 on seeds [start, end); resumable; rows in res/."""
import sys, time
from sc3 import *
from arms3 import ARMS
fam, n, arm, s0, s1 = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
tag = sys.argv[6] if len(sys.argv) > 6 else ""
byn, cfg, order, sh = fam_setup(fam, n)
kw = dict(ARMS[arm]); N = int(round(sh["N"] * kw.pop("N_mult", 1.0))); N = kw.pop("N", N)
(MYDIR / "res").mkdir(exist_ok=True)
f = MYDIR / "res" / f"{fam}_{n}_{arm}{tag}.jsonl"; done = set()
if f.exists(): done = {json.loads(l)["seed"] for l in open(f)}
for seed in range(s0, s1):
    if seed in done: continue
    t0 = time.time(); r = teach3([byn[k] for k in order], N, seed, lr=sh["lr"], **kw); sp = sep_bill_cached(fam, n, seed, byn, cfg, order)
    row = dict(seed=seed, arm=arm, n=n, N=N, lr=sh["lr"], C=r["C"], ok=r["all_ok"], compute=r["compute"], sep=sp["compute"], sep_ok=sp["ok"], sepC=sp["C"], sepsteps=sp["steps"],
               ratio=r["compute"] / sp["compute"], slips=r["slips"], stages=r["stages"], secs=time.time() - t0)
    open(f, "a").write(json.dumps(row) + "\n")
print("done", f.name)
