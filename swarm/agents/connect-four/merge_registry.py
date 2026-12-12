"""Resolve a merge conflict in store/registry/experiments.jsonl the way the
registry's rules require: keep every line from both sides, in time order.
usage: merge_registry.py PATH      (rewrites PATH in place; prints counts)
Lines outside the conflict markers keep their place; the lines inside the
markers (both sides) are merged and sorted by registered_at / at. Every line is
checked to be valid JSON first and nothing is ever dropped."""
import json, sys
path = sys.argv[1]
pre, ours, theirs, post, mode = [], [], [], [], 0
for line in open(path).read().split("\n"):
    if line.startswith("<<<<<<<"): mode = 1; continue
    if line.startswith("=======") and mode == 1: mode = 2; continue
    if line.startswith(">>>>>>>"): mode = 3; continue
    [pre, ours, theirs, post][mode].append(line)
def stamp(line):
    d = json.loads(line)
    return d.get("registered_at") or d.get("at") or ""
inner = [l for l in ours + theirs if l.strip()]
merged = sorted(inner, key=stamp)          # stable: ties keep ours-then-theirs order
body = [l for l in pre if l.strip()] + merged + [l for l in post if l.strip()]
seen = [json.loads(l) for l in body]       # every line must parse
open(path, "w").write("\n".join(body) + "\n")
print(f"{len(ours)} ours + {len(theirs)} theirs merged, {len(body)} lines in all")
