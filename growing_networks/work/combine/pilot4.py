import sys,time
import cmb, cmb_direct as cd
fam,n,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
a=cmb.run("together",fam,n,seed); b=cd.run("together",fam,n,seed)
print("D=0 check: together cmb",a["kept"],a["hidden"],a["compute"],"| direct-module no-direct",b["kept"],b["hidden"],b["compute"])
for P in ({},{"direct":True}):
    t=time.time()
    tog=cd.run("together",fam,n,seed,P=P); cap=tog["hidden"]
    r=cd.run("shared_mixed",fam,n,seed,P=P,cap=cap)
    print(P,"together hidden",cap,"kept",tog["kept"],"| mixed kept",r["kept"],"hidden",r["hidden"],f"compute {r['compute']:.2e} mem {r['memory']} per_answer {r['per_answer']:.0f} fails {r['fails']}",round(time.time()-t,1),flush=True)
