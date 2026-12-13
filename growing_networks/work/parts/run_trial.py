"""parts005: a longer trial (600 steps instead of 150) for the work score and the slice score, quarter slice. Resumable."""
import sys, os, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import parts
ALL = ["add", "prod", "gate", "group"]
ARMS = {"work_t600": "work", "slice_t600": "slice"}
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(9100, 9110))); ap.add_argument("--tag", default="main")
    ap.add_argument("--tasks", nargs="+", default=["shapecolour", "sumdiff", "calc", "compare", "pointer"])
    a = ap.parse_args()
    path = os.path.join(HERE, "results", f"rows_trial_{a.tag}.jsonl"); done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); done.add((r["task"], r["seed"], r["arm"]))
    for name in a.tasks:
        for s in a.seeds:
            t = parts.make(name, s)
            for arm, sc in ARMS.items():
                if (name, s, arm) in done: continue
                r = parts.run(t, s, ALL, sc, frac=0.25, trial=600)
                r.update(task=name, seed=s, arm=arm, base_common=t.baselines["commonest"])
                with open(path, "a") as f: f.write(json.dumps(r) + "\n")
        print(name, "done", flush=True)
