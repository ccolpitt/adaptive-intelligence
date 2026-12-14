"""kinds001: each kind alone (with ordinary adding neurons always allowed), on nine tasks.
For every task, kind and seed: the smallest hidden-neuron count n in (1,2,3,4,5,6,8) at which a FIXED network (ceil(n/2) neurons of the
kind and floor(n/2) adding neurons; for the kind 'add' all adding) learns every training question in 2000 steps of Adam (lr 0.03, weight decay 0.01).
Rows (one per task, kind, seed) are appended to results/rows_k001.jsonl; resumable. Other seeds: --seeds ... --tag other.
Usage: taskset -c 2 .venv/bin/python growing_networks/work/kinds/k001_each_kind.py [--seeds 9100 ...] [--tag k001]"""
import sys, os, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import kinds as K
TASKS = ["sumdiff", "compare", "calc", "B1", "B2", "pointer", "largest4", "shapecolour", "count8"]
SIZES = [1, 2, 3, 4, 5, 6, 8]
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(9100, 9110)))
    ap.add_argument("--tag", default="k001"); ap.add_argument("--tasks", nargs="+", default=TASKS); ap.add_argument("--kinds", nargs="+", default=K.ALL)
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", f"rows_{a.tag}.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); done.add((r["task"], r["kind"], r["seed"]))
    t00 = time.time()
    for s in a.seeds:
        for name in a.tasks:
            for kind in a.kinds:
                if (name, kind, s) in done: continue
                t = K.make(name, s)
                if not K.available(t, [kind]): continue
                best = None
                for n in SIZES:
                    comp = ["add"] * n if kind == "add" else [kind] * ((n + 1) // 2) + ["add"] * (n // 2)
                    r = K.fixed(t, s, comp, maxsteps=2000)
                    if r["fit"]: best = dict(r, n=n); break
                row = dict(task=name, kind=kind, seed=s, min_hidden=(best["n"] if best else None), held=(best["held"] if best else 0.0),
                           conns=(best["conns"] if best else None), work=(best["work"] if best else None),
                           base_common=t.baselines["commonest"], base_near=t.baselines["nearest"], ntrain=len(t.tr), nheld=len(t.he))
                with open(path, "a") as f: f.write(json.dumps(row) + "\n")
        print("seed", s, name, "done", round(time.time() - t00), "s", flush=True)
