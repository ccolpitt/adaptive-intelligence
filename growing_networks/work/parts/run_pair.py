"""parts004: a checking slice of a different kind (a second held-back pairing) on the calculator and the pointer task. Resumable."""
import sys, os, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import parts
ALL = ["add", "prod", "gate", "group"]
ARMS = {"full_work_pair": "work", "full_slice_pair": "slice"}
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(9100, 9110))); ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    path = os.path.join(HERE, "results", f"rows_pair_{a.tag}.jsonl"); done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); done.add((r["task"], r["seed"], r["arm"]))
    for name in ("calc", "pointer"):
        for s in a.seeds:
            t = parts.make(name, s); sl = parts.pairing_slice(t)
            for arm, sc in ARMS.items():
                if (name, s, arm) in done: continue
                r = parts.run(t, s, ALL, sc, slice_idx=sl)
                r.update(task=name, seed=s, arm=arm, base_common=t.baselines["commonest"], base_near=t.baselines["nearest"])
                with open(path, "a") as f: f.write(json.dumps(r) + "\n")
        print(name, "done", flush=True)
