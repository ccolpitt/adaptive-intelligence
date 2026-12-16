"""Usage: analyze.py <rows.json> <id or ''>  -- prints a table by arm; if an experiment id is given, writes its result record (once)."""
import sys, json, statistics as st
sys.dont_write_bytecode = True
ROOT = "/local/home/cmcol/projects/adaptive-intelligence"
sys.path.insert(0, ROOT)
rows = json.load(open(sys.argv[1])); exp = sys.argv[2] if len(sys.argv) > 2 else ""
arms = {}
for k, r in rows.items():
    arms.setdefault(r.get("config", r.get("arm", k.split("|")[0])), []).append(r)
def col(rs, f): return [f(r) for r in rs]
def feats(r):
    d = {}
    if "true_slips" in r:
        d.update(true_slips=r["true_slips"], slips_found=r["slips"], work=r["work"], expo=r["expo"], rehearsal_steps=r["reh"], n_right=r["n_right"], solved=int(r["solved"]), steps=r["steps"], H_end=r["H_end"], share_right=r["share_right"])
    else:
        fe = [v for v in r["first_expo"].values() if v]
        d.update(D_share=r["D_share"], D_tasks=r["D_tasks"], R_mean=r["R_mean"], R_forgot=r["R_forgot"], n_forgot=r["n_forgot"], work1=r["work1"], expo1=r["expo1"], reh1=r["reh1"],
                 true_slips1=r["true_slips1"], slips1=r["slips1"], phase1_ok=int(r["phase1_ok"]), phase2_ok=int(r["phase2_ok"]), again_work=sum(r["again_work"].values()))
    return d
res = {"arms": {}}
for a, rs in arms.items():
    fs = [feats(r) for r in rs]
    res["arms"][a] = {m: [f[m] for f in fs] for m in fs[0]}
def med(v):
    v = [x for x in v if x is not None]
    return st.median(v) if v else None
order = list(res["arms"])
meas = list(res["arms"][order[0]])
print("measure".ljust(14), *[a.rjust(11) for a in order])
for m in meas:
    print(m.ljust(14), *[("%.4g" % med(res["arms"][a][m]) if med(res["arms"][a][m]) is not None else "None").rjust(11) for a in order])
print("n seeds", {a: len(arms[a]) for a in order})
if exp:
    from swarm import protocol
    e = protocol.report(exp, res, agent="durable", notes="medians over seeds; see handoff.md")
    print(exp, e["verdict"]); print(json.dumps(e["judge"], indent=0)[:1500])
