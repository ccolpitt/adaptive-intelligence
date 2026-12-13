import sys, json
sys.dont_write_bytecode = True
import run
hp = json.loads(sys.argv[1]); seeds=[int(s) for s in sys.argv[2].split(",")]
rows = run.main("bill_tmp", seeds, hp)
arm = "gg"
for sd in seeds:
    r = rows[str(sd)]; g = r[arm]; f = r["fresh_w"]
    print(sd, "fresh_w %.2e mem %d"%(f["compute"], f["memory"]), "gg %.2e mem %d"%(g["compute"], g["memory"]), "ratio %.2f"%(g["compute"]/f["compute"]), g["groups"], {k: "%.1e"%v for k, v in g["bill"].items()})
    for s in g["stages"]: print("   g", s["task"], "grp", s["group"], "new" if s["new_group"] else "join", "steps", s["steps"], "N", s["n"], "check", s.get("check"), "%.1e"%s["compute"])
    print("   fresh stages", [(s["task"], s["steps"], s["n_new"], "%.1e"%s["compute"]) for s in f["stages"]])
import os; os.remove("rows_bill_tmp.json")
