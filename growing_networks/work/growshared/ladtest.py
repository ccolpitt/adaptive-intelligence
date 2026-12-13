import sys, json
sys.dont_write_bytecode = True
import run
hp = json.loads(sys.argv[1]); seeds=[int(s) for s in sys.argv[2].split(",")]
rows = run.main("lad_tmp", seeds, hp, "ladder", 16)
for sd in seeds:
    r = rows[str(sd)]; g = r["gg"]; f = r["fresh_w"]
    print(sd, "fresh_w %.2e"%f["compute"], f["all_ok"], "gg %.2e"%g["compute"], g["all_ok"], "ratio %.2f"%(g["compute"]/f["compute"]), g["groups"], {k: "%.1e"%v for k, v in g["bill"].items()})
    print("   fresh", [(s["task"], s["steps"], "%.0e"%s["compute"]) for s in f["stages"]])
    print("   gg   ", [(s["task"], s["steps"], "%.0e"%s["compute"]) for s in g["stages"]])
import os; os.remove("rows_lad_tmp.json")
