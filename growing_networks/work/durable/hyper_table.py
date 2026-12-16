import json, statistics as st, sys
rows = json.load(open(sys.argv[1])); by = {}
for k, r in rows.items(): by.setdefault(r["config"], {})[int(k.split("|")[1])] = r
base = by["base"]
print("%-16s %9s %9s %9s %7s %7s %6s" % ("setting", "work/base", "expo/base", "slips/base", "n_right", "solved", "H_end"))
for c, d in by.items():
    ss = [s for s in d if s in base]
    f = lambda m: st.median([d[s][m] / base[s][m] for s in ss if base[s][m]])
    print("%-16s %9.2f %9.2f %9.2f %7s %7s %6s" % (c, f("work"), f("expo"), f("true_slips"), st.median([d[s]["n_right"] for s in d]), sum(d[s]["solved"] for s in d), st.median([d[s]["H_end"] for s in d])))
