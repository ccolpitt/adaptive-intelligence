import json, numpy as np
rows=[json.loads(l) for l in open('results/q02q04.jsonl')]
ways=[]
for r in rows:
    if r['way'] not in ways: ways.append(r['way'])
print('learned share / median compute by way and set')
for w in ways:
    out=[]
    for s in ['arith','count','grid','bracket']:
        rr=[r for r in rows if r['way']==w and r['set']==s]
        if rr: out.append("%s: %.2f / %.1e"%(s,np.mean([r['learned_T'] for r in rr]),np.median([r['compute'] for r in rr])))
    print(w,' | '.join(out))
def med(w,s,k='compute'): return np.median([r[k] for r in rows if r['way']==w and r['set']==s])
for s in ['arith','count','grid','bracket']:
    print(s,'grown_alone/fixed_alone compute %.2f  grown_related/related_first %.2f ; answering (live neurons) grown_alone/fixed %.2f'%(med('grown_alone',s)/med('fixed_alone',s),med('grown_related',s)/med('related_first',s),med('grown_alone',s,'n_live')/32))
for s in ['arith','count','grid','bracket']:
    for a,b in [('fixed_alone','related_first'),('fixed_alone','control_shuffled_related'),('grown_alone','grown_related')]:
        A={r['seed']:r for r in rows if r['way']==a and r['set']==s};B={r['seed']:r for r in rows if r['way']==b and r['set']==s}
        sd=sorted(set(A)&set(B)); d=[B[i]['E_T']/A[i]['E_T']-1 for i in sd]
        print(s,a,'->',b,'fewer in %d of %d, median change in E_T %.0f%%, E_total median %d vs alone %d'%(sum(B[i]['E_T']<A[i]['E_T'] for i in sd),len(sd),100*np.median(d),np.median([B[i]['E_total'] for i in sd]),np.median([A[i]['E_T'] for i in sd])))
