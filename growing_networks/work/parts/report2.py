import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm")))
import protocol
which = sys.argv[1]
if which == "layers":
    rows = [json.loads(l) for l in open(os.path.join(HERE, "results", "rows_layers_main.jsonl"))]
    arms = {}
    for r in rows:
        a = arms.setdefault(r["arm"], {"fit": [], "n_layer2": [], "has_prod": [], "hidden": [], "conns": [], "work": []})
        for k in a: a[k].append(r[k])
    out = protocol.report("parts003-two-layers", {"arms": arms}, notes="Rows: growing_networks/work/parts/results/rows_layers_main.jsonl; seeds 9100-9109.")
else:
    rows = [json.loads(l) for l in open(os.path.join(HERE, "results", "rows_pair_main.jsonl"))]
    arms = {}
    for r in rows:
        a = arms.setdefault(f"{r['task']}:{r['arm']}", {"fit": [], "has_group": [], "held_f": [], "hidden": [], "conns": [], "work": []})
        r["held_f"] = r["held"] if r["fit"] else 0.0
        for k in a: a[k].append(r[k])
    out = protocol.report("parts004-slice-of-another-kind", {"arms": arms}, notes="Rows: growing_networks/work/parts/results/rows_pair_main.jsonl; seeds 9100-9109.")
print(out["verdict"]); print(json.dumps(out["judge"]))
