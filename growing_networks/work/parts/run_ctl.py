"""parts006: control for the slice. The 'slice' is a quarter of the training questions that are ALSO trained on, so it carries no held-back information. Resumable."""
import sys, os, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import parts
ALL = ["add", "prod", "gate", "group"]
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(9100, 9110))); ap.add_argument("--tag", default="main")
    ap.add_argument("--tasks", nargs="+", default=["shapecolour", "sumdiff", "compare", "calc"])
    a = ap.parse_args()
    path = os.path.join(HERE, "results", f"rows_ctl_{a.tag}.jsonl"); done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); done.add((r["task"], r["seed"], r["arm"]))
    for name in a.tasks:
        for s in a.seeds:
            if (name, s, "slice_ctl") in done: continue
            t = parts.make(name, s)
            r = parts.run(t, s, ALL, "slice", frac=0.25, slice_in_fit=True)
            r.update(task=name, seed=s, arm="slice_ctl", base_common=t.baselines["commonest"])
            with open(path, "a") as f: f.write(json.dumps(r) + "\n")
        print(name, "done", flush=True)
