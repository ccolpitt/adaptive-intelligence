import time,sys
from sc import *
for n,seed in [(4,200),(8,200),(16,200)]:
    byn,cfg,order,sh=fam_setup("c_ops",n)
    t0=time.time(); r=teach2([byn[k] for k in order],sh["N"],seed,lr=sh["lr"],alone_probe=False)
    ev=json.load(open(UC/f"ev_c_ops_{n}_easy_hard.json"))["rows"][str(seed)]["sh"]["compute"]
    print(n,r["compute"],ev,r["all_ok"],"slips",r["slips"],"%.1fs"%(time.time()-t0),flush=True)
