import time
from pr004_found_softmax import *
t,tr,val,test=split(); print(len(t["x"]),int(tr.sum()),int(val.sum()),int(test.sum()), baselines(t,tr,test))
for arm in ["grp_ss","grp_ff"]:
    t0=time.time(); print(arm, run_fixed(arm,600,t,tr,val,test), round(time.time()-t0,1))
