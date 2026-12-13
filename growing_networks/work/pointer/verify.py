"""Quick check on seeds not used before (default 900-904; pass others as arguments).
For the pointer task with k=8 items of 2 values: does a product-neuron network of 4 hidden neurons learn every question,
and does an adding network of 4 (below its p001 smallest size of 8) fail? Also: does a softmax attention circuit of
size 3 learn k=8, 3 values (6561*8 questions)? Prints how many seeds learned each.
Command: taskset -c 4 .venv/bin/python growing_networks/work/pointer/verify.py [seed ...]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pnet import *
from attn import Attn
seeds = [int(a) for a in sys.argv[1:]] or [900, 901, 902, 903, 904]
t = pointer_task(8, 2)
for arm, H in (("prod", 4), ("add", 4), ("add", 8)):
    ok = 0
    for s in seeds:
        net = Net(t["D"], t["nout"], **({"np_": H} if arm == "prod" else {"na": H}), seed=s)
        ok += fit(net, t["x"], t["y"], lr=0.03, max_steps=4000)[1]
    print(f"k=8 V=2 {arm} {H} hidden: {ok}/{len(seeds)} seeds learned every question", flush=True)
tc = pointer_task(8, 3, code=True)
ok = 0
for s in seeds:
    net = Attn(8, 3, 3, 3, "softmax", seed=s)
    ok += fit(net, tc["x"], tc["y"], lr=0.03, max_steps=4000)[1]
print(f"k=8 V=3 softmax attention d=3: {ok}/{len(seeds)} seeds learned every question", flush=True)
