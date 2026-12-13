"""Tuning of the separate side: each task alone. layers {1,2} x lr {0.01,0.03,0.1} x sizes (descending, stop at first size
where any tuning run fails). Tuning seeds 7100-7102. Rows appended to sweep_sep.jsonl (resumable)."""
import json, os, sys, time
import l16
SIZES = [128, 96, 64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2]
SEEDS = [7100, 7101, 7102]
PF = float(os.environ.get("PF", "0"))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sweep_sep.jsonl" if PF == 0 else f"sweep_sep_pf{PF}.jsonl")
done = {}
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l); done[(r["task"], r["layers"], r["lr"], r["N"], r["seed"])] = r
tasks = sys.argv[1].split(",") if len(sys.argv) > 1 else l16.ORDER
for t in tasks[::-1] if len(sys.argv) > 2 else tasks:
    for L in ((1, 2) if PF == 0 else (1,)):
        for lr in ((0.01, 0.03, 0.1, 0.3) if PF == 0 else (0.03, 0.1, 0.3)):
            for N in SIZES:
                bad = False
                for s in SEEDS:
                    k = (t, L, lr, N, s)
                    if k not in done:
                        r = l16.fit_alone(t, N, s, layers=L, lr=lr, pf=PF); done[k] = r
                        open(OUT, "a").write(json.dumps(r) + "\n")
                    if not done[k]["ok"]:
                        bad = True; break
                if bad:
                    break
    print(t, time.strftime("%H:%M:%S"), flush=True)
