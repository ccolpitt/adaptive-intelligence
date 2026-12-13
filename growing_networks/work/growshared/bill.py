import sys, json
sys.dont_write_bytecode = True
import run, numpy as np
hp = json.loads(sys.argv[1]); seeds=[int(s) for s in sys.argv[2].split(",")]
rows = run.main("bill_tmp", seeds, hp)
for sd in seeds:
    r = rows[str(sd)]; g = r["g"]; f = r["fresh_w"]
    print(sd, "fresh_w %.2e"%f["compute"], "g %.2e"%g["compute"], {k: "%.1e"%v for k, v in g["bill"].items()})
    for s in g["stages"]: print("   g", s["task"], "steps", s["steps"], "N", s["n"], "C", s.get("C"), {k: "%.1e"%v for k, v in s.get("bill", {}).items()})
    print("   fresh stages", [(s["task"], s["steps"], s["n_new"], "%.1e"%s["compute"]) for s in f["stages"]])
import os; os.remove("rows_bill_tmp.json")
