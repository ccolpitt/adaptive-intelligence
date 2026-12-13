import sys, json
rows = json.load(open(sys.argv[1])); arms = sys.argv[2].split(","); seeds = sys.argv[3].split(",") if len(sys.argv) > 3 else list(rows)
for sd in seeds:
    for a in arms:
        r = rows[sd][a]
        print(sd, a, "%.2e" % r["compute"], r["all_ok"], r["groups"], [(s["task"], s["steps"], s.get("part"), s.get("n"), s.get("grown"), "%.1e" % s["compute"]) for s in r["stages"] if s["task"][0] == "B" or True][:20])
        print("    bill", {k: "%.1e" % v for k, v in r["bill"].items()})
