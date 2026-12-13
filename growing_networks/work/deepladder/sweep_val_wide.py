"""Second look at the widened adding-only search: the 8 best configs of sweep_shared_wide.jsonl (by median over the 3 tuning seeds), rerun on
10 tuning seeds (7100-7109; none of the evaluation seeds) and the best median is the 'shared_wide10' setting. Rows -> sweep_shared_wide10.jsonl."""
import json, os, statistics as st, time
import dl, pick
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "sweep_shared_wide10.jsonl")
top = pick.shared_table()["wide"][:8]
res = []
for w, c, _ in top:
    ws = []; ok = True
    for s in range(7100, 7110):
        r = dl.fit_sequence(dl.ORDER, c["N"], s, layers=1, pf=(0, 0), lr=c["lr"], test_every=c["test_every"], n_old=c["n_old"])
        ws.append(r["work"]); ok &= r["ok"]
        open(OUT, "a").write(json.dumps(dict(variant="wide10", layers=1, pf=[0, 0], lr=c["lr"], N=c["N"], test_every=c["test_every"], n_old=c["n_old"], seed=s, ok=r["ok"], work=r["work"])) + "\n")
    print(c, "median %.3g all ok %s" % (st.median(ws), ok), time.strftime("%H:%M:%S"), flush=True)
