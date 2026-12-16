"""run.py OUT.jsonl SEEDS VARIANT [CHILD_FILTER]  -- two-arm test with the reading learner, resumable.   20261216
VARIANT: R = read + frozen (main), F = no reading + frozen (control: fresh and protected), O = read + open (nothing frozen).
Arms: A child from nothing, B parent then child, C unrelated task (stepping's choice) then child, chain = whole chain then child."""
import sys, os, json, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "stepping"))
import call, st, links

out, s, var = sys.argv[1], sys.argv[2], sys.argv[3]
seeds = list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1)) if "-" in s else [int(x) for x in s.split(",")]
filt = sys.argv[4] if len(sys.argv) > 4 else None
read = var in ("R", "O", "S"); freeze = var in ("R", "F", "S"); ans_only = var == "S"
done = set()
if os.path.exists(out):
    for line in open(out):
        r = json.loads(line); done.add((r["parent"], r["child"], r["seed"], r["arm"]))
L = links.build(os.path.join(HERE, "..", "stepping", "cal_all.json"))
f = open(out, "a"); t00 = time.time()
for lk in L:
    if filt and lk["child"] not in filt.split(","): continue
    chain = lk["chain"] or [lk["parent"]]
    order = chain + [lk["c"], lk["child"]] + call.L_TASKS
    for sd in seeds:
        arms = [("A", [])] if var not in ("F",) else []
        arms += [("B", [lk["parent"]]), ("C", [lk["c"]])] + ([("chain", chain)] if lk["chain"] else [])
        for arm, prior in arms:
            key = (lk["parent"], lk["child"], sd, arm)
            if key in done: continue
            t0 = time.time()
            rec = call.life(lk["child"], prior, sd, order, read=read, freeze=freeze, ans_only=ans_only)
            rec.update(parent=lk["parent"], child=lk["child"], c=lk["c"], seed=sd, arm=arm, variant=var, sec=time.time() - t0)
            f.write(json.dumps(rec) + "\n"); f.flush()
    print(lk["parent"], "->", lk["child"], "%.0fs" % (time.time() - t00), flush=True)
