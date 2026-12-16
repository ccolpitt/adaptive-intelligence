"""Usage: run_self.py <out.json> <ladder|bank> <H> <seeds a-b>. Arms: base, selfwin, selfgrow, selfboth (arm a practice rule). Resumable."""
import sys, json, time, os
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dp, sp
out, tk, H, seeds = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
a, b = seeds.split("-"); seeds = range(int(a), int(b) + 1)
tasks = sp.ladder_tasks() if tk == "ladder" else dp.bank_tasks(dp.C24)
ARMS = {"base": dict(grow=4, win=30), "selfwin": dict(grow=4, selfwin=True), "selfgrow": dict(grow=4, win=30, selfgrow=True), "selfboth": dict(grow=4, selfwin=True, selfgrow=True)}
rows = json.load(open(out)) if os.path.exists(out) else {}
for s in seeds:
    for arm, cfg in ARMS.items():
        k = f"{arm}|{s}"
        if k in rows: continue
        t0 = time.time(); r = dp.full_run(tasks, s, H, "a", cfg); r["config"] = arm; r["secs"] = round(time.time() - t0, 1); rows[k] = r
        json.dump(rows, open(out, "w")); print(k, "%.3g" % r["work"], r["n_right"], r["expo"], r["secs"], flush=True)
