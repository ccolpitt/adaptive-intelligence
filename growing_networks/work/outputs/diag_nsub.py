import sys; sys.path.insert(0,"growing_networks/work/outputs")
import torch; torch.set_num_threads(1)
import chan
for s in (12701,12702):
    r=chan.train_run(s,"chosen",rounds=1500)
    print(s,"n_sub learned round",r["learned_round"]["n_sub"],"channels",r["final"]["n_sub"]["train"]["channels"],"all",sum(v is not None for v in r["learned_round"].values()),flush=True)
