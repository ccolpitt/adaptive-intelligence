import sys, json, os
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm"); import protocol
HERE = os.path.dirname(os.path.abspath(__file__))
which = sys.argv[1]
if which == "q01":
    lines = [l for l in open(os.path.join(HERE, "results/q01_output.txt")) if l.startswith(("PASS", "FAIL"))]
    per = [sum(l.startswith("PASS") for l in lines[i:i + 17]) for i in range(0, len(lines), 17)]
    r = protocol.report("q01-kit-known-answers", {"arms": {"kit": {"checks_passed": per}}},
        notes="Checks passed per random start (of 17): %s. The one failure: on seed 12301 a reader given a hand-made hidden layer that holds the quantity exactly (one neuron per value of a+b+c) read it right on 0.984 of the questions, below the 0.99 I set, because the two rarest values occur in 4 of 256 questions each and a held-out question of a value with few training examples can be missed. All other 169 checks passed. The prediction as registered (all 17 on every start) is therefore refuted by one start of ten and by a margin of 0.006." % per, agent="qualities")
elif which in ("q02", "q04"):
    s = json.load(open(os.path.join(HERE, "results", which + "_summary.json")))
    r = protocol.report({"q02": "q02-qualities-by-way-of-teaching", "q04": "q04-replication-of-q02"}[which], {"arms": s["arms_q02"]}, agent="qualities",
        notes=open(os.path.join(HERE, "notes_" + which + ".txt")).read() if os.path.exists(os.path.join(HERE, "notes_" + which + ".txt")) else "")
elif which == "q03":
    s = json.load(open(os.path.join(HERE, "results/q02_summary.json")))
    r = protocol.report("q03-early-signal", {"arms": s["arms_q03"]}, agent="qualities")
print(json.dumps({k: r[k] for k in ("verdict",)}), json.dumps(r["judge"], default=str)[:1500])
