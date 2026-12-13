import time
from sc3 import *
byn,cfg,order,sh=fam_setup("c_ops",16); T=[byn[k] for k in order]
for kw in (dict(pool_q=256,test_k=4,test_frac=0.25), dict(pool_q=256,test_k=4,test_frac=0.25,grow_from=8)):
    t0=time.time(); r=teach3(T,sh["N"],640,lr=sh["lr"],**kw); print(kw,r["compute"],r["all_ok"],r["steps"],"%.1fs"%(time.time()-t0))
