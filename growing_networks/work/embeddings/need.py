"""need.py <seed range> <out.json> (emb008): does the order of the number vectors appear only when the tasks taught need order? Small curricula on numbers 0..7, base network."""
import sys, os, json, time; sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, emb
SETS = dict(equal_only=["n_equal"], less_only=["n_less"], equal_then_less=["n_equal", "n_less"], order_three=["n_less", "n_max", "n_compare"], none=[])
a, b = map(int, sys.argv[1].split("-")); path = sys.argv[2]; R = json.load(open(path)) if os.path.exists(path) else {}
for seed in range(a, b + 1):
    # one symbol table for all arms: built from the longest curriculum so the numbers 0..7 are the same symbols
    for name, names in SETS.items():
        key = f"{name}:{seed}"
        if key in R: continue
        tasks, info = emb.build_menu(names or ["n_less"], seed)
        L = emb.Learner(tasks if names else [], info, seed, dict(d0=8, dmax=8)); r = L.run() if names else dict(all_ok=True, expo={})
        net = L.net; s = emb.structure(net, info, tasks); R[key] = dict(all_ok=bool(r["all_ok"]), order_in=s["order_in"], expo=r.get("expo", {}))
    json.dump(R, open(path + ".tmp", "w")); os.replace(path + ".tmp", path); print(seed, flush=True)
