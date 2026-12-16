import ql, time, sys
design=sys.argv[1]; lr=float(sys.argv[2]); wd=float(sys.argv[3]); wait=int(sys.argv[4])
for s in ['arith','count','grid','bracket']:
    w=ql.World(s,'ordered',1)
    row=[]
    for t in w.tasks:
        n=ql.new_net(w,design,1); t0=time.time()
        r=ql.train(n,w,[t],design,3000,lr=lr,wd=wd,wait=wait)
        row.append((t,r['steps'],int(r['learned']),n.nalive(),round(ql.held_back_accuracy(n,w,t),2),round(ql.commonest_share(w,t),2)))
    print(s,row,flush=True)
