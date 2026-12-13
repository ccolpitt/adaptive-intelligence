import sys, time, json
from gr import *
famname, n = sys.argv[1], int(sys.argv[2]); seeds = [int(x) for x in sys.argv[3].split(",")]; hp = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
B = base_rows(famname, n)
for sd in seeds:
    tasks = dh.fam(famname, n)
    if famname == "ops": tasks = sorted(tasks, key=lambda t: s1_cfg(t)["med"] or 1e18)
    t0 = time.time(); r = learn_gated(tasks, sd, hp)
    b = B.get(str(sd), {}); s1 = b.get("s1", {}).get("compute")
    print(famname, n, sd, "ok", r["all_ok"], "ratio_s1", round(r["compute"] / s1, 2) if s1 else None,
          {k: round(b[k]["compute"] / s1, 2) for k in ("fresh_w", "a2", "b0") if k in b} if s1 else "",
          "open_h/a/avail", [(x["open_h"], x["open_a"], x["avail_h"] + x["avail_a"]) for x in r["stages"]], f"{time.time()-t0:.0f}s", flush=True)
