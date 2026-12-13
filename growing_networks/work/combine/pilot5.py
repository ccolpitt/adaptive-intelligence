import sys,time,statistics as st
import cmb_direct as cd
fam,n=sys.argv[1],int(sys.argv[2])
for P in ({},{"thr":0.2},{"thr":0.1},{"direct":True,"thr":0.1},{"direct":True,"thr":0.2}):
    ks,hs,cs,ms,fs=[],[],[],[],[]
    for seed in (100,101,102):
        tog=cd.run("together",fam,n,seed,P=P); cap=tog["hidden"]
        r=cd.run("shared_mixed",fam,n,seed,P=P,cap=cap)
        ks.append(r["kept"]);hs.append(cap);cs.append(r["compute"]);ms.append(r["memory"]);fs.append(r["fails"])
    print(fam,n,P,"kept",ks,"cap",hs,f"compute {st.median(cs):.2e} mem {st.median(ms)} fails {fs}",flush=True)
