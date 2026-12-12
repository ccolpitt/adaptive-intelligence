import sys, time, json
sys.path.insert(0,'/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/ladder')
sys.path.insert(0,'/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/tasks')
import lcore, r3_climb
rep, seed, deep, until = sys.argv[1], int(sys.argv[2]), sys.argv[3]=='deep', sys.argv[4]
rungs=r3_climb.RUNGS[:r3_climb.RUNGS.index(until)+1]
t=time.time()
net,rows=lcore.climb(rep,seed,rungs=rungs,deep=deep)
print('time',time.time()-t)
if not deep:
    n2,r2=r3_climb.climb(rep,seed,rungs=rungs,until=until)
    for a,b in zip(rows,r2): print(a['rung'],a['steps'],b['steps'],a['new_nodes'],b['new_nodes'],a['work_old'],b['work'])
for a in rows: print(a['rung'],a['mastered'],a['steps'],a['new_nodes'],a['all_kept'],a['reuse']['earlier_depended'],a['reuse']['earlier_read'],round(a['work']['B']/max(1,a['work']['old']),2))
