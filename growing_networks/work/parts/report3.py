import sys, os, json, statistics as st, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm")))
import report as rp
main = [json.loads(l) for l in open(os.path.join(HERE, "results", "rows_main.jsonl"))]
trial = [json.loads(l) for l in open(os.path.join(HERE, "results", "rows_trial_main.jsonl"))]
arms = rp.build(main + trial)
print(rp.table(arms, rp.TASKS, ["full_work_q", "work_t600", "full_slice", "slice_t600", "person_q"]))
if "--write" in sys.argv:
    import protocol
    keep = ("held_f", "fit", "hidden", "conns", "work")
    res = {"arms": {k: {m: v for m, v in a.items() if m in keep} for k, a in arms.items() if k.split(":")[1] in ("work_t600", "slice_t600", "full_slice")}}
    out = protocol.report("parts005-longer-trial", res, notes="full_slice arm read from parts001 rows (seeds 9100-9109, 150-step trial).")
    print(out["verdict"]); print(json.dumps(out["judge"]))
