"""tuning only (seeds 100-102, not for any claim): sparsity push lam, old-gate start value."""
import sys, statistics as st
import cmb
rows=[]
for n in (16,):
  for fam in ("random","related"):
    for lam,oi in [(0.03,0.0),(0.1,0.0),(0,0.8),(0.1,0.8)]:
      for arm in ("shared_mixed",):
        ks,hs,sh,cs,mm,fa=[],[],[],[],[],[]
        for s in (100,101,102):
            tog=cmb.run("together",fam,n,s,P={"lam":lam,"old_init":oi})
            r=cmb.run(arm,fam,n,s,P={"lam":lam,"old_init":oi},cap=tog["hidden"])
            ks.append(r["kept"]);hs.append(tog["hidden"]);sh.append(r["share_on"]);cs.append(r["compute"]);mm.append(r["memory"]);fa.append(r["fails"])
        print(fam,n,arm,"lam",lam,"old_init",oi,"kept",ks,"cap",hs,"share",round(st.mean(sh),2),"compute",f"{st.median(cs):.1e}","mem",st.median(mm),"fails",fa,flush=True)
