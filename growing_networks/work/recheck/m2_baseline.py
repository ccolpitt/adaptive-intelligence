"""recheck 20261216: the share of held-back questions a person's symmetry rule gets right on the same splits as rc06 (seeds 13760-13779): answer a held-back question with the training answer of any question that has the same inputs in another order (a+b+c: any order; a+b-c: a and b swapped), else the commonest training answer."""
import sys, statistics as st
sys.dont_write_bytecode=True
sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/taskbank")
import bank, numpy as np, collections
for name,key in (("add3",lambda q:tuple(sorted(q))),("addsub",lambda q:(tuple(sorted(q[:2])),q[2]))):
    s=bank.get(name); Q=s.questions; accs=[]; hit=[]
    for seed in range(13760,13780):
        rng=np.random.default_rng(seed+31); perm=rng.permutation(len(Q)); nh=len(Q)//3; held=perm[:nh]; tr=perm[nh:]
        tab={}
        for i in tr: tab[key(tuple(Q[i][0]))]=Q[i][1]
        com=collections.Counter(Q[i][1] for i in tr).most_common(1)[0][0]
        ok=[ (tab.get(key(tuple(Q[i][0])),com)==Q[i][1]) for i in held]; accs.append(sum(ok)/nh)
        hit.append(sum(key(tuple(Q[i][0])) in tab for i in held)/nh)
    print(name,"symmetry rule: median share right %.2f (%.2f to %.2f); share of held-back questions whose reordered twin was in training %.2f"%(st.median(accs),min(accs),max(accs),st.median(hit)))
