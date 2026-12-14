"""A rough guide to how hard each task is (20261213). Not an experiment: no hypothesis, one setting, five random starts.

For each task: networks with one layer of tanh hidden neurons (plus direct connections from every input to every
answer node), sizes tried in turn from 0 to 64 hidden neurons. The smallest size at which at least 4 of 5 random
starts learn EVERY question within the step limit is reported, with the median number of training steps among the
runs that learned it. A run that has not learned every question after 3,000 steps counts as not learned. If no size up
to 64 reaches 4 of 5, the task is reported as 'not learned by 64 hidden neurons in 3,000 steps' (this says the setting
failed, not that no network exists).
Training: full batch, Adam, learning rate 0.03, binary cross-entropy on the +1/-1 answer nodes, inputs in the ordered
code (bank.py). Every question is used for training: this measures learning the questions, not carrying beyond them.

Run (core 8 only):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 8 .venv/bin/python growing_networks/work/taskbank/measure.py [name ...]
Writes measure_results.json in this folder (resumable: finished tasks are skipped).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import bank  # noqa: E402

torch.set_num_threads(1)
SIZES = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
SEEDS = [11000, 11001, 11002, 11003, 11004]
MAX_STEPS, LR, CHECK = 3000, 0.03, 10
OUT = HERE / "measure_results.json"


class Net(torch.nn.Module):
    def __init__(self, d, n_out, hidden, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.hidden = hidden
        self.skip = torch.nn.Parameter(torch.randn(n_out, d, generator=g) * 0.3)
        self.bo = torch.nn.Parameter(torch.zeros(n_out))
        if hidden:
            self.w1 = torch.nn.Parameter(torch.randn(hidden, d, generator=g) * 0.5)
            self.b1 = torch.nn.Parameter(torch.zeros(hidden))
            self.wo = torch.nn.Parameter(torch.randn(n_out, hidden, generator=g) * 0.3)

    def forward(self, x):
        out = x @ self.skip.T + self.bo
        if self.hidden:
            out = out + torch.tanh(x @ self.w1.T + self.b1) @ self.wo.T
        return out


def learn(x, y, hidden, seed):
    net = Net(x.shape[1], y.shape[1], hidden, seed)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    tgt = (y > 0).float()
    for step in range(1, MAX_STEPS + 1):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x), tgt)
        loss.backward()
        opt.step()
        if step % CHECK == 0:
            with torch.no_grad():
                if bool(((net(x) > 0) == (y > 0)).all()):
                    return step
    return None


def measure(name):
    xa, ya = bank.arrays(name)
    x, y = torch.tensor(xa, dtype=torch.float32), torch.tensor(ya, dtype=torch.float32)
    tried = []
    for h in SIZES:
        runs = [learn(x, y, h, s) for s in SEEDS]
        ok = [r for r in runs if r is not None]
        tried.append({"hidden": h, "learned_of_5": len(ok), "steps": runs})
        if len(ok) >= 4:
            return {"smallest_hidden": h, "median_steps": float(np.median(ok)), "learned_of_5": len(ok),
                    "questions": len(x), "inputs": int(x.shape[1]), "answer_nodes": int(y.shape[1]), "tried": tried}
    return {"smallest_hidden": None, "median_steps": None, "questions": len(x), "inputs": int(x.shape[1]),
            "answer_nodes": int(y.shape[1]), "tried": tried, "note": "not learned by 64 hidden neurons in 3,000 steps"}


if __name__ == "__main__":
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = sys.argv[1:] or [n for n in bank.names("new")] + [n for n in bank.names("stock") if len(bank.get(n).questions) <= 520]
    for n in todo:
        if n in res:
            continue
        t0 = time.time()
        res[n] = measure(n)
        res[n]["seconds"] = round(time.time() - t0, 1)
        OUT.write_text(json.dumps(res))
        print(n, res[n]["smallest_hidden"], res[n]["median_steps"], res[n]["seconds"], flush=True)
