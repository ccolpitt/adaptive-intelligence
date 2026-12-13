"""parts003: two layers on B3 (three terms, 486 questions). Resumable; rows in results/rows_layers_<tag>.jsonl."""
import sys, os, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import parts
ARMS = {"one_layer": (["add", "prod"], 1), "two_layers": (["add", "prod"], 2), "two_layers_prodonly": (["prod"], 2), "one_layer_prodonly": (["prod"], 1)}
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(9100, 9110))); ap.add_argument("--tag", default="main")
    ap.add_argument("--arms", nargs="+", default=list(ARMS)); ap.add_argument("--task", default="B3")
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", f"rows_layers_{a.tag}.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); done.add((r["seed"], r["arm"]))
    t = parts.make(a.task, 0)
    for s in a.seeds:
        for arm in a.arms:
            if (s, arm) in done: continue
            menu, layers = ARMS[arm]
            r = parts.run(t, s, menu, "work", layers=layers, frac=0.0, maxsteps=14000)
            r.update(task=a.task, seed=s, arm=arm)
            with open(path, "a") as f: f.write(json.dumps(r) + "\n")
        print(s, "done", flush=True)
