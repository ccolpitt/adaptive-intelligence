import sys, time
sys.path.insert(0,'growing_networks/work/channels')
import ch
t=time.time()
for arm in sys.argv[2:]:
    r=ch.run(int(sys.argv[1]), arm, ch.TRAIN_BANK+ch.TRAIN_ACTION, ch.UNTAUGHT_BANK+ch.UNTAUGHT_ACTION, rounds=60, log=print)
    print(arm, r['n_train'], r['n_params'], r['secs'], r['tasks_all_right_history'][-1], r['rounds_run'])
