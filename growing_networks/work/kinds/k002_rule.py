"""kinds002 to kinds004: the growth rule with a menu of kinds and a charge (kappa) for every distinct kind a network contains.
Arms (name -> menu, kappa, layers):
  k05      all nine kinds, kappa 0.5          k0     all nine kinds, no charge          addonly  adding neurons only
  minus_X  all kinds except X, kappa 0.5      set_a_b_c  exactly these kinds (adding always in), kappa 0.5
  l2_<set> the set, a new part may also go in layer 2 (reads inputs and layer-1 outputs)
  bun_<set>__<bundle>[__<bundle>]  the set plus bundles written a-b (kind a in layer 1 then kind b in layer 2, added in one step)
Rows go to results/rows_<tag>.jsonl (resumable). Usage:
  taskset -c 2 .venv/bin/python growing_networks/work/kinds/k002_rule.py --arms k05 k0 addonly [--seeds ...] [--tag k002] [--tasks ...]"""
import sys, os, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import kinds as K
TASKS = ["sumdiff", "compare", "calc", "B1", "B2", "pointer", "largest4", "shapecolour", "count8"]


def parse(arm):
    if arm == "k05": return K.ALL, 0.5, 1
    if arm == "k0": return K.ALL, 0.0, 1
    if arm.startswith("kap"): return K.ALL, float(arm[3:]), 1
    if arm == "addonly": return ["add"], 0.5, 1
    if arm.startswith("minus_"): return [k for k in K.ALL if k != arm[6:]], 0.5, 1
    if arm.startswith("set_"): return ["add"] + [k for k in arm[4:].split("_") if k != "add"], 0.5, 1
    if arm.startswith("l2_"): return ["add"] + [k for k in arm[3:].split("_") if k != "add"], 0.5, 2
    if arm.startswith("bun_"):
        kinds_, *buns = arm[4:].split("__")
        return ["add"] + [k for k in kinds_.split("_") if k != "add"] + [b.replace("-", ">") for b in buns], 0.5, 1
    raise ValueError(arm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(9100, 9110)))
    ap.add_argument("--tag", default="k002"); ap.add_argument("--arms", nargs="+", required=True); ap.add_argument("--tasks", nargs="+", default=TASKS)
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
            t = K.make(name, s)
            for arm in a.arms:
                if (name, s, arm) in done: continue
                menu, kappa, layers = parse(arm)
                r = K.grow(t, s, menu, kappa=kappa, layers=layers)
                r.update(task=name, seed=s, arm=arm, base_common=t.baselines["commonest"], base_near=t.baselines["nearest"])
                with open(path, "a") as f: f.write(json.dumps(r) + "\n")
        print(name, "done", round(time.time() - t00), "s", flush=True)
