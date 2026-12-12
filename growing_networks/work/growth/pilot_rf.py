import time, numpy as np
from share import *
t0=time.time()
rr=[run_rethink_first(s)[0] for s in range(2)]
for r in rr: print(r)
print(time.time()-t0)
