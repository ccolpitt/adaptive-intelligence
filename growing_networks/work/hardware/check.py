"""20261216 hardware: the one command that would most quickly show the handoff wrong. Under two minutes, other random starts, writes no file,
trains one fresh network in memory (seed given), leaves nothing behind.
    taskset -c 8 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/hardware/check.py 13890
Claims it tests (each prints OK or WRONG):
  A. at width 128 with 10% of neurons open, copying the open rows then multiplying is not faster than the full dense multiply (ratio >= 0.9)
  B. at width 4096 with 5% open it is much faster (ratio < 0.3)
  C. in a freshly trained one-program network, per-task compacted dense answers faster than masked dense (ratio < 0.7), and the code's own
     gather form (forward_answer) is slower than masked dense (ratio > 1.2)
"""
import sys, statistics
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/oneprogram")
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/hardware")
import torch, op
from bench1 import timeit
torch.set_num_threads(1)
seed = int(sys.argv[1]); g = torch.Generator().manual_seed(seed)
def layer(n, pct):
    x = torch.randn(32, n, generator=g); W = torch.randn(n, n, generator=g)
    on = torch.randperm(n, generator=g)[:max(1, n * pct // 100)].sort().values
    return timeit(lambda: x @ W[on].T) / timeit(lambda: x @ W.T)
a, b = layer(128, 10), layer(4096, 5)
print("A gather/dense at width 128, 10% open:", round(a, 2), "OK" if a >= 0.9 else "WRONG")
print("B gather/dense at width 4096, 5% open:", round(b, 2), "OK" if b < 0.3 else "WRONG")
names = ["copy", "not", "and", "or", "same", "different", "and_then_or", "n_equal", "n_less", "n_plus_one_check", "n_add", "c_all_ops", "B1", "B2", "B3", "B4"]
tasks, D, K, vocab = op.build_menu(names)
L = op.Learner(tasks, D, K, len(vocab), seed); r = L.run(); net = L.net
with torch.no_grad():
    gates = [((t["d"] @ net.G + net.gb) > 0) for t in tasks]
    comp = []
    for g_ in gates:
        on = g_.nonzero().squeeze(1); comp.append((net.W[on].clone(), net.b[on].clone(), net.Wo[:, on].clone()))
    def masked():
        for t, g_ in zip(tasks, gates): (g_.float() * torch.tanh(t["x"] @ net.W.T + net.b)) @ net.Wo.T
    def gather():
        for t in tasks: net.forward_answer(t["x"], t["d"])
    def compact():
        for t, (Wk, bk, Wok) in zip(tasks, comp): torch.tanh(t["x"] @ Wk.T + bk) @ Wok.T
    tm, tg, tc = timeit(masked), timeit(gather), timeit(compact)
print("learned all tasks:", bool(r["all_ok"]), "hidden neurons:", net.H)
print("C compacted/masked:", round(tc / tm, 2), "OK" if tc / tm < 0.7 else "WRONG", "| gather/masked:", round(tg / tm, 2), "OK" if tg / tm > 1.2 else "WRONG")
