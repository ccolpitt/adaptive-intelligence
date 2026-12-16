"""Test of the best three found rules and the hand rules on seeds the search never saw. Usage: test.py <out.json> <seeds a-b> <arms: found1,found2,found3,hand,round11 or genome file>
Resumable; one row per arm|task set|seed. Writes only <out.json>. Genomes: found1..3 from found.json (written by pick.py)."""
import sys, json, os, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sr
out = sys.argv[1]; a, b = sys.argv[2].split("-"); seeds = range(int(a), int(b) + 1); arms = sys.argv[3].split(",")
found = json.load(open(os.path.join(HERE, "found.json"))) if os.path.exists(os.path.join(HERE, "found.json")) else {}
G = dict(hand=sr.HAND, round11=sr.ROUND11, **found)
if 'found1' in found: G['found1cap90'] = dict(found['found1'], hmax=90)
ref = json.load(open(os.path.join(HERE, "ref.json")))
rows = json.load(open(out)) if os.path.exists(out) else {}
for s in seeds:
    for arm in arms:
        for which in ("ladder", "bank"):
            k = f"{arm}|{which}|{s}"
            if k in rows: continue
            r = sr.run(which, s, G[arm], cap=8000)
            r["score"] = sr.score(r, ref[which]); rows[k] = r
    json.dump(rows, open(out, "w"))
print("done", len(rows))
