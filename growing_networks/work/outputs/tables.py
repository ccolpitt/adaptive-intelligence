import json,sys,numpy as np,math
sys.path.insert(0,"growing_networks/work/outputs")
d=json.load(open(sys.argv[1] if len(sys.argv)>1 else "growing_networks/work/outputs/results/main.json"))
S=d["summary"]["arms"]; R=d["raw"]
for a in S:
    print(a)
    for k,v in S[a].items(): print("  ",k,[None if x is None else round(x,3) for x in v])
tasks=list(next(iter(R.values()))["learned_round"])
CH=["number","fingers","yesno","action"]
print("\nrounds to learn (per seed) by task")
for a in S:
    for t in tasks:
        print(a,t,[R[f"{a}:{s}"]["learned_round"][t] for s in [k.split(":")[1] for k in R if k.startswith(a+":")]])
print("\nheld-back acc and channel counts (train) chosen")
for a in S:
  for t in tasks:
    ks=[k for k in R if k.startswith(a+":")]
    hold=[R[k]["final"][t]["hold"]["acc"] for k in ks if R[k]["final"][t]["hold"]]
    ch=np.sum([R[k]["final"][t]["train"]["channels"] for k in ks],0)
    print(a,t,"hold",np.round(hold,2).tolist(),"channels",ch.tolist())
print("\nheldout tasks")
for a in S:
  for t in R[f"{a}:{list(R)[0].split(':')[1]}"]["heldout_tasks"]:
    ks=[k for k in R if k.startswith(a+":")]
    ch=np.sum([R[k]["heldout_tasks"][t]["train"]["channels"] for k in ks],0)
    print(a,t,"channels",ch.tolist(),"acc",[round(R[k]["heldout_tasks"][t]["train"]["acc"],2) for k in ks])
