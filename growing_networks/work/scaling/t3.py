import time
from sc3 import *
for n in (4,16):
    byn,cfg,order,sh=fam_setup("c_ops",n); T=[byn[k] for k in order]
    t0=time.time(); r=teach3(T,sh["N"],630,lr=sh["lr"],heads=False); print(n,"noheads",r["compute"],"vs teach2",teach2(T,sh["N"],630,lr=sh["lr"],alone_probe=False)["compute"],r["all_ok"],time.time()-t0)
    r=teach3(T,sh["N"],630,lr=sh["lr"],heads=True); print(n,"heads",r["compute"],r["all_ok"])
