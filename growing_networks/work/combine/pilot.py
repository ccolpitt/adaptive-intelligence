import sys,time
import cmb
fam,n,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
t=time.time()
tog=cmb.run("together",fam,n,seed)
print("together",tog["kept"],tog["hidden"],f"{tog['compute']:.2e}",tog["memory"],round(time.time()-t,1),"share",round(tog["share_on"],2),flush=True)
cap=tog["hidden"]
for arm in sys.argv[4:]:
    t=time.time()
    r=cmb.run(arm,fam,n,seed,cap=cap)
    print(arm,r["kept"],r["hidden"],f"{r['compute']:.2e}",r["memory"],"share",round(r["share_on"],2),"fails",r["fails"],round(time.time()-t,1),flush=True)
