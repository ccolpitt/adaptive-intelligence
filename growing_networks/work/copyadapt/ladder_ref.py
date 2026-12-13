"""ladder_ref.py SEEDS OUT: the round-seven/eight ladder reference in ITS OWN ledger (deepladder/dl.py, read only): one open-weights
network (chosen 'shared_l1': 64 neurons, one layer, lessons when slipped) against 16 separate networks at their tuned sizes ('sep_add').
Rows go to OUT (json lines, resumable)."""
import sys, json, os
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepladder")
import dl
chosen = json.load(open("/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepladder/chosen.json"))["arms"]
seeds = [int(s) for s in sys.argv[1].split(",")]; OUT = sys.argv[2]
done = set()
if os.path.exists(OUT):
    for l in open(OUT): r = json.loads(l); done.add((r["arm"], r.get("task"), r["seed"]))
for s in seeds:
    for a in ("sep_add", "shared_l1"):
        c = chosen[a]
        if c["kind"] == "sep":
            for t in dl.ORDER:
                if (a, t, s) in done: continue
                k = c["cfg"][t]; r = dl.fit_alone(t, k["N"], s, layers=k["layers"], lr=k["lr"], pf=tuple(k.get("pf", [0, 0]))); r["arm"] = a
                open(OUT, "a").write(json.dumps(r) + "\n")
        else:
            if (a, None, s) in done: continue
            k = c["cfg"]; r = dl.fit_sequence(dl.ORDER, k["N"], s, layers=k["layers"], pf=tuple(k["pf"]), lr=k["lr"], test_every=k.get("test_every", 10), n_old=k.get("n_old", 2), lessons=k.get("lessons", "lazy"))
            r["arm"] = a; r["stages"] = [dict(task=x["task"], steps=x["steps"], work=x["work"]) for x in r["stages"]]; open(OUT, "a").write(json.dumps(r) + "\n")
    print("seed", s, "done", flush=True)
