"""deepladder tuning of the separate side for the tasks that matter (calc, B1..B4); each alone.
Configs: layers x product share per layer x lr; sizes descending until a size fails on a tuning seed (7100-7102).
Rows -> sweep_sep.jsonl (resumable). Other 11 tasks cost <1e7 in total and use ladder16's chosen settings."""
import json, os, sys, time
import dl
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "sweep_sep.jsonl")
SIZES = [64, 48, 32, 24, 20, 16, 12, 10, 8, 6]
SEEDS = [7100, 7101, 7102]
CFGS = [(1, (0, 0)), (2, (0, 0)), (2, (0, 0.5)), (2, (0, 1)), (2, (0.5, 0.5)), (2, (1, 1)), (1, (1, 1))]
LRS = (0.03, 0.1, 0.3)
done = {}
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l); done[(r["task"], r["layers"], tuple(r["pf"]), r["lr"], r["N"], r["seed"])] = r
tasks = sys.argv[1].split(",") if len(sys.argv) > 1 else ["B2", "B4", "B3"]
for t in tasks:
    for L, pf in CFGS:
        for lr in LRS:
            for N in SIZES:
                bad = False
                for s in SEEDS:
                    k = (t, L, tuple(pf), lr, N, s)
                    if k not in done:
                        r = dl.fit_alone(t, N, s, layers=L, lr=lr, pf=pf); r["pf"] = list(pf); done[k] = r
                        open(OUT, "a").write(json.dumps(r) + "\n")
                    if not done[k]["ok"]:
                        bad = True; break
                if bad: break
    print(t, time.strftime("%H:%M:%S"), flush=True)
