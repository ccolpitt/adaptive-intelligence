"""run.py OUT.jsonl SEEDS(comma list or a-b) [LINK_FILTER]   -- two-arm test, resumable (one json line per link, seed, arm).  20261216
Arms: A (child from nothing), B (parent, then child), C (unrelated task of about the parent's exposures, then child), chain (whole chain, then child)."""
import sys, os, json, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import st, links

out = sys.argv[1]
s = sys.argv[2]
seeds = list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1)) if "-" in s else [int(x) for x in s.split(",")]
filt = sys.argv[3] if len(sys.argv) > 3 else None
done = set()
if os.path.exists(out):
    for line in open(out):
        r = json.loads(line); done.add((r["parent"], r["child"], r["seed"], r["arm"]))
L = links.build()
f = open(out, "a")
t00 = time.time()
for lk in L:
    if filt and lk["child"] not in filt.split(","): continue
    prior_chain = lk["chain"] or [lk["parent"]]
    order = prior_chain + [lk["c"], lk["child"]] + st.L_TASKS
    # the same order (so the same input width and output slots) is used by every arm of the link
    for sd in seeds:
        for arm, prior in (("A", []), ("B", [lk["parent"]]), ("C", [lk["c"]])) + ((("chain", prior_chain),) if lk["chain"] else ()):
            key = (lk["parent"], lk["child"], sd, arm)
            if key in done: continue
            t0 = time.time()
            rec = st.life(lk["child"], prior, sd, order)
            rec.update(parent=lk["parent"], child=lk["child"], c=lk["c"], seed=sd, arm=arm, sec=time.time() - t0)
            f.write(json.dumps(rec) + "\n"); f.flush()
    print(lk["parent"], "->", lk["child"], "%.0fs" % (time.time() - t00), flush=True)
