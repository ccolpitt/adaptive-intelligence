import json,collections,numpy as np
rows=[json.loads(l) for l in open('rows_rep.jsonl')]
by=collections.defaultdict(lambda: collections.defaultdict(dict))
for r in rows: by[(r['parent'],r['child'])][r['arm']][r['seed']]=r
rng=np.random.RandomState(0)
def ci(x):
    x=np.array(x); b=[np.mean(x[rng.randint(0,len(x),len(x))]) for _ in range(2000)]; return np.percentile(b,[2.5,97.5])
o=["| parent -> child | exposures to learn the child, medians: A nothing first / B parent first / C unrelated first / whole chain first | ratio B/A, geometric mean over 40 starts (95% interval) | ratio B/C | durability of the child A / B / C (medians) | durability gain B minus A, mean (95% interval) | exposures of the parent alone (median) |","|---|---|---|---|---|---|---|"]
for k,a in sorted(by.items(), key=lambda kv: -1):
    S=sorted(a['A']); m=lambda X,f='E':np.median([a[X][s][f] for s in a[X] if a[X][s][f] is not None])
    lr=[np.log(a['B'][s]['E']/a['A'][s]['E']) for s in S if a['A'][s]['E']>0 and a['B'][s]['E']>0]
    bc=[np.log(a['B'][s]['E']/a['C'][s]['E']) for s in S if a['C'][s]['E']>0 and a['B'][s]['E']>0]
    d=[a['B'][s]['durability']-a['A'][s]['durability'] for s in S]
    ch=("%d"%m('chain')) if 'chain' in a else "-"
    o.append("| %s -> %s | %d / %d / %d / %s | %.2f (%.2f to %.2f) | %.2f | %.2f / %.2f / %.2f | %+.2f (%+.2f to %+.2f) | %d |"%(k[0],k[1],m('A'),m('B'),m('C'),ch,np.exp(np.mean(lr)),*np.exp(ci(lr)),np.exp(np.mean(bc)),m('A','durability'),m('B','durability'),m('C','durability'),np.mean(d),*ci(d),np.median([sum(a['B'][s]['prior_E']) for s in S])))
open('rep_ci.md','w').write("\n".join(o)+"\n"); print("\n".join(o))
