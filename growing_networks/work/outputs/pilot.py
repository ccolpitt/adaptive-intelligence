import sys, time, json
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/outputs")
import torch; torch.set_num_threads(1)
import chan
arm = sys.argv[1]; fd = sys.argv[2]; rounds = int(sys.argv[3])
t = time.time()
r = chan.train_run(12799, arm, rounds=rounds, fixed_dual=fd, log=print)
print("secs", time.time() - t)
print("learned_round", r["learned_round"])
for n, v in r["final"].items():
    print(n, "train", round(v["train"]["acc"], 3), "hold", None if v["hold"] is None else round(v["hold"]["acc"], 3), v["train"]["channels"])
for n, v in r["heldout_tasks"].items():
    print("HELDOUT", n, round(v["train"]["acc"], 3), v["train"]["channels"])
