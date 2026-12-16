"""runz.py OUT.jsonl SEEDS VARIANT(R or S) ROWS_FILE_OF_VARIANT : arm Z = a block of untrained random neurons of the size of the parent's block in arm B (same start), then the child. 20261216"""
import sys, os, json, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "stepping"))
import call, st, links
out, s, var, src = sys.argv[1:5]; filt = sys.argv[5].split(",") if len(sys.argv) > 5 else None
seeds = list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1))
B = {}
for l in open(src):
    r = json.loads(l)
    if r["arm"] == "B": B[(r["parent"], r["child"], r["seed"])] = r
done = set()
if os.path.exists(out):
    for l in open(out): r = json.loads(l); done.add((r["parent"], r["child"], r["seed"]))
L = links.build(os.path.join(HERE, "..", "stepping", "cal_all.json")); f = open(out, "a"); t00 = time.time()
for lk in L:
    if filt and lk["child"] not in filt: continue
    chain = lk["chain"] or [lk["parent"]]; order = chain + [lk["c"], lk["child"]] + call.L_TASKS
    k_par = len(st.tdata(lk["parent"])["keys"])
    for sd in seeds:
        if (lk["parent"], lk["child"], sd) in done or (lk["parent"], lk["child"], sd) not in B: continue
        n_par = B[(lk["parent"], lk["child"], sd)]["hidden_prior"][-1]
        t0 = time.time()
        rec = call.life(lk["child"], [], sd, order, read=True, freeze=True, ans_only=(var == "S"), random_prior=[(n_par, k_par)], later=None)
        rec.update(parent=lk["parent"], child=lk["child"], c=lk["c"], seed=sd, arm="Z", variant=var, sec=time.time() - t0)
        f.write(json.dumps(rec) + "\n"); f.flush()
    print(lk["parent"], "->", lk["child"], "%.0fs" % (time.time() - t00), flush=True)
