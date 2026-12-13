import json, statistics as st
H = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/deepladder/"
rows = [json.loads(l) for f in ("final_A.jsonl", "final_B.jsonl") for l in open(H + f)]
order = ["copy","not","and","or","same","different","expr3","equal","less","one_more","add","calc","B1","B2","B3","B4"]
for t in order:
    al = st.median(r["work"] for r in rows if r["arm"] == "sep_add" and r["task"] == t)
    ap = st.median(r["work"] for r in rows if r["arm"] == "sep_any" and r["task"] == t)
    sq = st.median(next(s["work"] for s in r["stages"] if s["task"] == t) for r in rows if r["arm"] == "shared_wide")
    print("%-10s alone adding %.2e | alone products %.2e | in sequence (shared_wide) %.2e | sequence/alone-adding %.2f" % (t, al, ap, sq, sq / al if al else float('nan')))
