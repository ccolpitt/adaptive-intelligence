"""parts001/parts002: the growth rule on five tasks, many arms. Resumable: rows are appended to results/rows_<tag>.jsonl.
Usage: taskset -c 2 .venv/bin/python growing_networks/work/parts/run_main.py [--seeds 9100 9101 ...] [--tag main] [--arms a b c]
Other seeds with another --tag never overwrite the registered rows."""
import sys, os, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import parts
ALL = ["add", "prod", "gate", "group"]
TASKS = ["sumdiff", "compare", "calc", "pointer", "shapecolour"]
PICK = {"sumdiff": ["add"], "compare": ["add"], "calc": ["prod"], "pointer": ["group"], "shapecolour": ["gate"]}
# arm -> (menu or 'pick', score, slice fraction)
ARMS = {
 "full_work": (ALL, "work", 0.0), "full_work_q": (ALL, "work", 0.25), "full_slice": (ALL, "slice", 0.25),
 "full_work_10": (ALL, "work", 0.10), "full_slice_10": (ALL, "slice", 0.10),
 "full_work_05": (ALL, "work", 0.05), "full_slice_05": (ALL, "slice", 0.05),
 "person": ("pick", "work", 0.0), "person_q": ("pick", "work", 0.25), "addonly": (["add"], "work", 0.0),
}
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(9100, 9110)))
    ap.add_argument("--tag", default="main"); ap.add_argument("--arms", nargs="+", default=list(ARMS)); ap.add_argument("--tasks", nargs="+", default=TASKS)
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", f"rows_{a.tag}.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); done.add((r["task"], r["seed"], r["arm"]))
    t00 = time.time()
    for name in a.tasks:
        for s in a.seeds:
            t = parts.make(name, s)
            for arm in a.arms:
                if (name, s, arm) in done: continue
                menu, sc, fr = ARMS[arm]
                menu = PICK[name] if menu == "pick" else menu
                r = parts.run(t, s, menu, sc, frac=fr)
                r.update(task=name, seed=s, arm=arm, base_common=t.baselines["commonest"], base_near=t.baselines["nearest"], base_swap=t.baselines.get("swap_rule"))
                with open(path, "a") as f: f.write(json.dumps(r) + "\n")
        print(name, "done", round(time.time() - t00), "s", flush=True)
