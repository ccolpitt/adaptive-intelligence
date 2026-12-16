import sys, time, json
sys.path.insert(0,'growing_networks/work/channels')
import ch
seed=int(sys.argv[1]); R=int(sys.argv[2])
for arm in sys.argv[3:]:
    f = arm.endswith('+f'); a = arm.replace('+f','')
    r=ch.run(seed, a, ch.TRAIN_BANK+ch.TRAIN_ACTION, ch.UNTAUGHT_BANK+ch.UNTAUGHT_ACTION, rounds=R, fingers=f)
    lr=r['learned_round']; n=sum(v is not None for v in lr.values())
    print(arm, 'rounds',r['rounds_run'],'secs',round(r['secs']),'learned',n,'/',len(lr),
          'game train',round(r['train_final']['ttt']['acc'],2),'hold',round(r['hold']['ttt']['acc'],2),
          'meanhold',round(sum(v['acc'] for v in r['hold'].values())/len(r['hold']),2),
          'unlearned',[k for k,v in lr.items() if v is None][:8], flush=True)
    if f: print({k:v['chan'] for k,v in r['train_final'].items() if k in('n_add','count4','n_sub','add3')})
