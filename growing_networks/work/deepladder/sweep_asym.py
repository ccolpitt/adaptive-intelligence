"""Shared network with a big adding layer 1 and a small product layer 2 (layer sizes n1, n2 chosen separately). Tuning seeds 7100-7102.
Rows -> sweep_shared_asym.jsonl. 'layers' column holds [n1,n2]; N = n1+n2."""
import json, os, time, statistics as st
import dl
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "sweep_shared_asym.jsonl")
done = {}
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l); done[(tuple(r["layers"]), r["pf"][1], r["lr"], r["seed"])] = r
for pf2 in (1.0, 0.5):
  for n2 in (8, 16, 32):
    for n1 in (48, 64, 96):
        for lr in (0.03, 0.1):
            for s in (7100, 7101, 7102):
                k = ((n1, n2), pf2, lr, s)
                if k not in done:
                    r = dl.fit_sequence(dl.ORDER, n1 + n2, s, layers=(n1, n2), pf=(0, pf2), lr=lr)
                    r["variant"] = "asym"; r["layers"] = [n1, n2]; r["pf"] = [0, pf2]; r["test_every"] = 10; r["n_old"] = 2
                    r["stages"] = [dict(task=x["task"], steps=x["steps"], work=x["work"]) for x in r["stages"]]
                    done[k] = r; open(OUT, "a").write(json.dumps(r) + "\n")
                    print(n1, n2, pf2, lr, s, r["ok"], "%.3g" % r["work"], time.strftime("%H:%M:%S"), flush=True)
                if not done[k]["ok"]: break
