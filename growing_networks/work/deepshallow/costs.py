import json,numpy as np,collections
rows=[json.loads(l) for n in ("ds03","ds04") for l in open(f"results/{n}.jsonl")]
by=collections.defaultdict(list)
for r in rows: by[r["rule"]].append(r)
for k,R in sorted(by.items()):
    print(k,len(R),"compute(target+later) %.2e"%np.mean([r["compute"] for r in R]),"live",np.mean([r["n_live"] for r in R]).round(1),"+added",np.mean([r["later_live_added"] for r in R]).round(1),"secs",np.mean([r["secs"] for r in R]).round(1))
for rule in ("r32_grown_wd003_range_lock","r33_fixed_range","r04_grown_wd003"):
    c=collections.defaultdict(list)
    for r in by[rule]: c[r["target"]].append(r["kind"])
    print(rule,{t:(sum(x=="deep" for x in v),len(v)) for t,v in c.items()})
