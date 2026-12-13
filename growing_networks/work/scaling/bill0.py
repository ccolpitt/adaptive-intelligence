import json,numpy as np,sys
C="/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/unrelated/cache/"
for n in [2,4,8,16]:
    rows=json.load(open(C+f"ev_c_ops_{n}_easy_hard.json"))["rows"]
    sh=json.load(open(C+f"sh_c_ops_{n}_easy_hard.json"))
    tn=[];to=[];te=[];st=[];sep=[]
    for s,r in rows.items():
        S=r["sh"]["stages"]; tn.append(sum(x["train_new"] for x in S)); to.append(sum(x["train_old"] for x in S)); te.append(sum(x["test"] for x in S)); st.append(sum(x["steps"] for x in S)); sep.append(r["sep"]["compute"])
    print(n,"N",sh["N"],"lr",sh["lr"],"new %.2e old %.2e test %.2e sep %.2e steps %.0f"%tuple(np.median(v) for v in (tn,to,te,sep,st)))
    # per stage steps
    S=[r["sh"]["stages"] for r in rows.values()]
    print("  steps per stage median",[int(np.median([s[i]["steps"] for s in S])) for i in range(n)])
    print("  sep per task med",[(p[0]) for p in list(rows.values())[0]["sep"]["per"]][:3])
