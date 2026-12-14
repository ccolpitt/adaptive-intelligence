"""Which small groups of neurons recur? Usage: mine.py <tag> [arm ...]
(1) pairs of kinds that sit together in one final network (layer-1 networks: both feed the answers), by number of different tasks and runs;
(2) in networks that may use layer 2: pairs 'a>b' = a layer-2 neuron of kind b with a layer-1 neuron of kind a in the same network, by tasks and runs."""
import sys, os, json, collections, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
tag = sys.argv[1]; arms = sys.argv[2:]
rows = [json.loads(l) for l in open(os.path.join(HERE, "results", f"rows_{tag}.jsonl"))]
if arms: rows = [r for r in rows if r["arm"] in arms]
L = {"a": "add", "p": "prod", "g": "gate", "m": "mask", "G": "group", "x": "max", "e": "eq", "d": "div", "r": "run"}

def parse(desc):
    out, i = [], 0
    while i < len(desc):
        k = L[desc[i]]; i += 1; l2 = 0
        if i < len(desc) and desc[i] == "2": l2 = 1; i += 1
        out.append((k, l2))
    return out

co = collections.defaultdict(lambda: [set(), 0]); chain = collections.defaultdict(lambda: [set(), 0]); single = collections.defaultdict(lambda: [set(), 0])
for r in rows:
    ps = parse(r["parts"])
    for k in {k for k, _ in ps}:
        single[k][0].add(r["task"]); single[k][1] += 1
    ks = sorted({k for k, _ in ps})
    for a, b in itertools.combinations(ks, 2):
        co[f"{a}+{b}"][0].add(r["task"]); co[f"{a}+{b}"][1] += 1
    l1 = {k for k, l in ps if not l}; l2 = {k for k, l in ps if l}
    for a in l1:
        for b in l2:
            chain[f"{a}>{b}"][0].add(r["task"]); chain[f"{a}>{b}"][1] += 1
    # a bundle chosen as one step shows up in `chosen`
bun = collections.defaultdict(lambda: [set(), 0])
for r in rows:
    for c in r.get("chosen", []):
        if ">" in c: bun[c][0].add(r["task"]); bun[c][1] += 1
def show(name, d):
    print(name)
    for k, (tasks, n) in sorted(d.items(), key=lambda kv: (-len(kv[1][0]), -kv[1][1]))[:12]:
        print(f"  {k:14s} tasks {len(tasks)}  runs {n}  ({', '.join(sorted(tasks))})")
print("runs:", len(rows))
show("single kinds in final networks", single); show("pairs together in one network", co); show("layer-1 kind with layer-2 kind in one network", chain); show("bundles chosen as one step", bun)
