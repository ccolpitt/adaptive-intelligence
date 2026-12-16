import sys, json, statistics as st
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
H = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/oneprogram"
arms = {}
for w in ("ladder", "brackets"):
    R = json.load(open(f"{H}/rows6_{w}.json"))
    for a in ("full", "train_skip"):
        d = arms.setdefault(a, {})
        d[w + "_ledger"] = [R[k][a]["ledger"] for k in sorted(R)]; d[w + "_seconds"] = [R[k][a]["seconds"] for k in sorted(R)]
        d[w + "_all_right"] = [float(R[k][a]["all_ok"]) for k in sorted(R)]
for a, d in arms.items(): print(a, {k: round(st.median(v), 3) for k, v in d.items()})
print("ratio skip/full ledger ladder", st.median([a / b for a, b in zip(arms["train_skip"]["ladder_ledger"], arms["full"]["ladder_ledger"])]),
      "seconds", st.median([a / b for a, b in zip(arms["train_skip"]["ladder_seconds"], arms["full"]["ladder_seconds"])]))
if "--post" in sys.argv:
    e = protocol.report("op006-train-only-open-neurons", {"arms": arms}, notes="rows6_*.json", agent="oneprogram"); print(e["verdict"], e["judge"])
