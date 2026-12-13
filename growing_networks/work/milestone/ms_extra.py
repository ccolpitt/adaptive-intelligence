"""ms003 (cheaper lessons) and ms004 (warm start versus reuse, last task B4). Seeds 200-209, shared size 44. Resumable rows jsonl."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ms import *
ROWS = os.path.join(HERE, "ms_extra_rows.jsonl")
NS = 44
done = set()
if os.path.exists(ROWS):
    done = {(r["arm"], r["seed"]) for r in map(json.loads, open(ROWS))}


def add(r):
    open(ROWS, "a").write(json.dumps(r) + "\n")


def pretrain_then_b4(seed, shuffle):
    """Pretrain on B1+B2+B3 together (answers shuffled or real), then B4 alone from that start. Stage compute only for B4."""
    T = tasks_common(); net = make_net(NS, T["B1"]["nout"], seed); C = net.connections()
    xs, ys = [], []
    for i, n in enumerate(["B1", "B2", "B3"]):
        y = T[n]["y"]
        if shuffle:
            g = torch.Generator().manual_seed(1000 * seed + i); y = y[torch.randperm(len(y), generator=g)]
        xs.append(T[n]["x"]); ys.append(y)
    x = torch.cat(xs); y = torch.cat(ys)
    pre = fit_alone(net, x, y, max_steps=3000, check=25)
    r = fit_alone(net, T["B4"]["x"], T["B4"]["y"])
    r.update(pre_steps=pre["steps"], pre_ok=pre["ok"], pre_compute=pre["compute"], last_steps=r["steps"], C=C)
    return r


for s in range(200, 210):
    def go(arm, fn):
        if (arm, s) in done: return
        r = fn(); r.update(arm=arm, seed=s); add(r); print(arm, s, r.get("compute"), r.get("all_ok", r.get("ok")), flush=True)
    go("lazy", lambda: teach_sequence(NAMES, NS, s, lazy=True))
    go("lazy_old1", lambda: teach_sequence(NAMES, NS, s, lazy=True, n_old=1))
    go("lazy_test25", lambda: teach_sequence(NAMES, NS, s, lazy=True, test_every=25))
    go("old1", lambda: teach_sequence(NAMES, NS, s, n_old=1))
    go("test25", lambda: teach_sequence(NAMES, NS, s, test_every=25))
    go("lazy_lrx2", lambda: teach_sequence(NAMES, NS, s, lazy=True, lr_new_boost=2.0))
    go("warm_shuffled", lambda: pretrain_then_b4(s, True))
    go("warm_real", lambda: pretrain_then_b4(s, False))
