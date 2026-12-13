import sys,time
import cmb
fam,n,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
for P in ({"grow":"fail","fail_steps":600},{"grow":"fail","fail_steps":300},{"grow":"stall"}):
    t=time.time()
    r=cmb.run("shared_mixed",fam,n,seed,P=P)
    print(P,"kept",r["kept"],"hidden",r["hidden"],"added",r["grown"],"tasks that grew",r["grew_tasks"],f"{r['compute']:.2e}",r["memory"],"fails",r["fails"],round(time.time()-t,1),flush=True)
