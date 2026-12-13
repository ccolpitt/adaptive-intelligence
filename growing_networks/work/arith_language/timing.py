import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from lang import *
for h, lr in [(8, 0.03), (16, 0.03), (32, 0.03)]:
    t = time.time()
    rows = all_rows(KINDS)
    net = Net(h, 4, np.random.default_rng(1), classes_of(rows))
    print(len(rows), h, net.train(rows, 8000, lr), net.acc(rows), round(time.time() - t, 1))
