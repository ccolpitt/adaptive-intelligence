import time, sys, numpy as np
from rlib import *
t0=time.time()
T=make_tasks()
r=separate_search(T["Y"],0,sizes=(1,2,3,4,6,8,10,12,16,20,24),restarts=2,max_steps=2000)
print(time.time()-t0)
for n,h,k,f in zip(T["names"],r["hidden"],r["kept"],r["final"]): print(n,h,k,"%.2e"%f if f==f else "")
print(r["act"][:5], r["lr"][:5])
