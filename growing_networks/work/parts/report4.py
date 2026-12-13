import sys, os, json, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm")))
import report as rp
main = [json.loads(l) for l in open(os.path.join(HERE, "results", "rows_main.jsonl"))]
ctl = [json.loads(l) for l in open(os.path.join(HERE, "results", "rows_ctl_main.jsonl"))]
arms = rp.build(main + ctl)
print(rp.table(arms, ["shapecolour", "sumdiff", "compare", "calc"], ["full_work", "slice_ctl", "full_work_q", "full_slice"]))
R = {(r["task"], r["seed"], r["arm"]): r for r in main + ctl}
hf = lambda r: r["held"] if r["fit"] else 0.0
for t in ["shapecolour", "sumdiff", "compare", "calc"]:
    d = [hf(R[(t, s, "slice_ctl")]) - hf(R[(t, s, "full_work")]) for s in range(9100, 9110)]
    print(t, "slice_ctl minus full_work: mean %+.2f better %d tied %d worse %d" % (st.fmean(d), sum(x > .02 for x in d), sum(abs(x) <= .02 for x in d), sum(x < -.02 for x in d)))
if "--write" in sys.argv:
    import protocol
    keep = ("held_f", "fit", "hidden", "conns", "work")
    res = {"arms": {k: {m: v for m, v in a.items() if m in keep} for k, a in arms.items() if k.split(":")[1] in ("slice_ctl", "full_work")}}
    out = protocol.report("parts006-slice-control", res, notes="full_work read from parts001 rows (seeds 9100-9109).")
    print(out["verdict"]); print(json.dumps(out["judge"]))
