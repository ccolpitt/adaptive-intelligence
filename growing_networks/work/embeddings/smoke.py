import sys, time; sys.dont_write_bytecode=True
import emb, numpy as np
CUR="copy not and or same different and3 or3 and4 or4 count2 count3 majority3 count4 n_plus_one plus_two plus_three n_max n_less n_equal n_add n_sub abs_diff n_mul".split()
hp=eval(sys.argv[2]) if len(sys.argv)>2 else {}
tasks,info=emb.build_menu(CUR,int(sys.argv[1]))
docs=[t['doc'] for t in tasks]; assert len(set(docs))==len(docs)
L=emb.Learner(tasks,info,int(sys.argv[1]),hp); t0=time.time(); r=L.run(record_every=5)
print("sec",time.time()-t0,"allok",r['all_ok'],r['n_right'],"H",r['H'],"d",r['d'],"parked",r['parked'])
for l in r['log']: print(l['task'],l['steps'],l['ok'],l['H'],l['d'],l['slips'],round(l['held'],2))
print(L.trace[-1])
