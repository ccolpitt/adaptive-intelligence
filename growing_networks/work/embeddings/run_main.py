"""run_main.py <arms comma|all> <seed range a-b> <out.json> : curriculum runs (resumable per arm and seed). Pinned by the caller (taskset -c 3, OMP_NUM_THREADS=1)."""
import sys, os, json, time; sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, emb
arms = list(C.ARMS) + ["sep"] if sys.argv[1] == "all" else sys.argv[1].split(","); a, b = map(int, sys.argv[2].split("-")); path = sys.argv[3]
rows = json.load(open(path)) if os.path.exists(path) else {}
for seed in range(a, b + 1):
    tasks, info = emb.build_menu(C.CUR, seed)
    for arm in arms:
        key = f"{arm}:{seed}"
        if key in rows: continue
        t0 = time.time()
        if arm == "sep": rows[key] = C.run_sep(tasks, info, seed, dict(emb.HP))
        else:
            L = emb.Learner(tasks, info, seed, C.ARMS[arm]); r = L.run(record_every=4); rows[key] = C.summarize(L, r, tasks, info)
            rows[key]["trace"] = [(k, s) for k, s in L.trace]
            rows[key]["E"] = L.net.E.detach().numpy().tolist(); rows[key]["Ew"] = L.net.Ew.detach().numpy().tolist()
            rows[key]["Z"] = {n: v.tolist() for n, v in emb.instr_vectors(L.net, tasks).items()}
            rows[key]["struct"] = emb.structure(L.net, info, tasks)
        json.dump(rows, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
        print(key, round(time.time() - t0, 1), flush=True)
