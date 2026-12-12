import json,glob,os,sys
for d in sorted(glob.glob("runs/*/log.jsonl")):
    n=d.split("/")[1]; rows=[json.loads(l) for l in open(d)]
    s=[(r["total_games"]["small"],round(r["small"]["exact"],3)) for r in rows if r["game"]=="small"]
    c=[(r["total_games"]["c4"],round(r["c4"]["ladder"],3)) for r in rows if r["game"]=="c4" and "c4" in r]
    print(n,"small:",s[-1] if s else None,"| c4:",c[-1] if c else None, "| ladder:", [x[1] for x in c])
