"""Held-out evaluation. Usage: final.py <setname> <outfile> [arm,...]   setname 'A' = seeds 9200-9209, 'B' = 9300-9309 (any list of ints also works: 'seeds:1,2,3').
Arms: sep_add, sep_any (16 tasks alone, each at its tuned setting), shared_<variant> (one network, setting from chosen.json).
chosen.json is written by choose.py after tuning (seeds 7100-7102 tuning, 7200-7219 validation). Rows appended to <outfile> (resumable)."""
import json, os, sys, time
import dl
H = os.path.dirname(os.path.abspath(__file__))
chosen = json.load(open(os.path.join(H, "chosen.json")))
setname = sys.argv[1]
SEEDS = list(range(9200, 9210)) if setname == "A" else list(range(9300, 9310)) if setname == "B" else [int(x) for x in setname.split(":")[1].split(",")]
OUT = sys.argv[2] if os.path.isabs(sys.argv[2]) else os.path.join(H, sys.argv[2])
arms = sys.argv[3].split(",") if len(sys.argv) > 3 else list(chosen["arms"])
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l); done.add((r["arm"], r.get("task"), r["seed"]))
def save(r):
    open(OUT, "a").write(json.dumps(r) + "\n")
for a in arms:
    c = chosen["arms"][a]
    for s in SEEDS:
        if c["kind"] == "sep":
            for t in dl.ORDER:
                if (a, t, s) in done: continue
                k = c["cfg"][t]
                r = dl.fit_alone(t, k["N"], s, layers=k["layers"], lr=k["lr"], pf=tuple(k.get("pf", [0, 0]))); r["arm"] = a; save(r)
        else:
            if (a, None, s) in done: continue
            k = c["cfg"]
            r = dl.fit_sequence(dl.ORDER, k["N"], s, layers=k["layers"], pf=tuple(k["pf"]), lr=k["lr"], test_every=k.get("test_every", 10), n_old=k.get("n_old", 2),
                                lessons=k.get("lessons", "lazy"))
            r["arm"] = a; r["cfg"] = k; r["stages"] = [dict(task=x["task"], steps=x["steps"], new=x["new"], old=x["old"], test=x["test"], work=x["work"]) for x in r["stages"]]
            save(r); print(a, s, r["ok"], "%.3g" % r["work"], time.strftime("%H:%M:%S"), flush=True)
    print("arm done", a, time.strftime("%H:%M:%S"), flush=True)
