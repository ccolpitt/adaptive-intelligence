"""Usage: run.py <out.json> <mode full|two> <tasks ladder|bank> <H> <seeds a-b> <arms comma> [cfg json] [lr] [n1]
Resumable; one row per arm|seed. Writes only <out.json>."""
import sys, json, time, os
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dp, sp
out, mode, tk, H, seeds, arms = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6].split(",")
cfg = json.loads(sys.argv[7]) if len(sys.argv) > 7 else {}
lr = float(sys.argv[8]) if len(sys.argv) > 8 else 0.02
n1 = int(sys.argv[9]) if len(sys.argv) > 9 else None
arm2 = sys.argv[10] if len(sys.argv) > 10 else 'e'
a, b = seeds.split("-"); seeds = list(range(int(a), int(b) + 1))
tasks = sp.ladder_tasks() if tk == "ladder" else dp.bank_tasks(dp.C24)
if n1 is None: n1 = len(tasks) // 2
rows = json.load(open(out)) if os.path.exists(out) else {}
for s in seeds:
    for arm in arms:
        k = f"{arm}|{s}"
        if k in rows: continue
        t0 = time.time()
        r = dp.full_run(tasks, s, H, arm, cfg, lr) if mode == "full" else dp.two_phase(tasks, s, H, arm, n1, cfg, lr, arm2=arm2)
        r["secs"] = round(time.time() - t0, 1); rows[k] = r
        json.dump(rows, open(out, "w"))
        print(k, r.get("work", r.get("work1")), r.get("true_slips", r.get("D_share")), r["secs"], flush=True)
