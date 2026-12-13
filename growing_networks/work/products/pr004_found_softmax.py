"""pr004: can the softmax circuit be found by a growth rule, and how much of its generalisation comes from reuse?

Task: pointer, k=4 items each with V=4 values, one-hot items and one-hot pointer (1024 questions). Three groups of questions by the
value of the NAMED item: test-held (value == pointer index, never trained, never seen by the rule, scored at the end), validation-held
(value == (pointer index+1) mod 4: never trained, but the growth rule's score reads them) and train (the rest; every trained
question must come out right = 'learned').
Parts: adding neuron, product neuron, softmax group (d=2 score numbers per position; output V hidden units).
  Group: score_j = q(pointer) . key_j ; share = softmax over the k positions ; content = sum_j share_j * item_j ; out = M content.
  Reuse switches: share_keys (keys and query from a fixed 3-bit position code through one small matrix, the same circuit at every
  position) or free keys (a separate learned number for every pointer-position pair); share_vals (one V x V pass-along map M used
  at every position) or one map per position.
Fixed arms (a single group, no growth): grp_ss (both reused), grp_sf (keys reused only), grp_fs (values reused only), grp_ff (neither).
Growth arms (start with nothing; on a stall try one copy per available kind for 600 steps, keep the best by
  fall in loss over (train + validation-held) questions per connection added; <= 12 parts, <= 12000 counted steps):
  grow_ss, grow_ff (the softmax kind with both / neither reuse), grow_none (no group available), grow_ss_noval (rule reads train loss only).
Controls: add_big (16 adding neurons) and prod_big (8 product neurons), fixed.
Seeds 600-609. Command: taskset -c 3 .venv/bin/python growing_networks/work/products/pr004_found_softmax.py [--report]"""
import json, sys, copy
import numpy as np
from common import *
OUT = os.path.join(HERE, "pr004_results.json")
SEEDS = list(range(600, 610))
K, V, T, DG = 4, 4, 3, 2
TRIAL, WINDOW, DROP, MAXH, MAXSTEPS = 600, 200, 0.01, 12, 12000


class Add(torch.nn.Module):
    def __init__(self, D, gen):
        super().__init__(); self.W = torch.nn.Parameter(torch.randn(D, generator=gen) * 0.5); self.b = torch.nn.Parameter(torch.zeros(()))
        self.D = D; self.n_out = 1
    def forward(self, x): return torch.tanh(x @ self.W + self.b).unsqueeze(1)
    def conns(self): return self.D + 1


class Prod(torch.nn.Module):
    def __init__(self, D, gen):
        super().__init__(); r = lambda: torch.randn(D, generator=gen) * 0.5
        self.U = torch.nn.Parameter(r()); self.Vv = torch.nn.Parameter(r()); self.c = torch.nn.Parameter(torch.zeros(())); self.e = torch.nn.Parameter(torch.zeros(()))
        self.D = D; self.n_out = 1
    def forward(self, x): return ((x @ self.U + self.c) * (x @ self.Vv + self.e)).unsqueeze(1)
    def conns(self): return 2 * (self.D + 1) + 1


class Group(torch.nn.Module):
    def __init__(self, gen, share_keys, share_vals):
        super().__init__()
        self.sk, self.sv, self.n_out = share_keys, share_vals, V
        r = lambda *s: torch.randn(*s, generator=gen) * 0.5
        if share_keys:
            self.Wq = torch.nn.Parameter(r(DG, T)); self.Wk = torch.nn.Parameter(r(DG, T))
        else:
            self.Qf = torch.nn.Parameter(r(DG, K)); self.Kf = torch.nn.Parameter(r(K, DG))
        self.M = torch.nn.Parameter(r(V, V) if share_vals else r(K, V, V))
        self.register_buffer("C", torch.tensor(pos_codes(K, T)))
    def forward(self, x):
        items = x[:, :K * V].reshape(len(x), K, V); p = x[:, K * V:K * V + K]
        if self.sk:
            q = (p @ self.C) @ self.Wq.T; s = q @ (self.C @ self.Wk.T).T
        else:
            s = (p @ self.Qf.T) @ self.Kf.T
        sh = torch.softmax(s, 1)
        if self.sv:
            return ((sh.unsqueeze(2) * items).sum(1)) @ self.M.T
        return torch.einsum("bk,bkv,kmv->bm", sh, items, self.M)
    def conns(self):
        kc = DG * T + K * DG * T + K * DG if self.sk else DG * K + K * DG + K * DG
        vc = K * V + V * V if self.sv else K * V * V + K * V
        return kc + K + vc


class GNet(torch.nn.Module):
    def __init__(self, D, nout, seed=0, sk=True, sv=True):
        super().__init__()
        self.D, self.nout, self.sk, self.sv = D, nout, sk, sv
        self.parts = torch.nn.ModuleList()
        self.gen = torch.Generator().manual_seed(seed)
        self.Wo = torch.nn.Parameter(torch.zeros(nout, 0)); self.bo = torch.nn.Parameter(torch.zeros(nout))
        self.kinds = ""
    def n_hidden(self): return sum(p.n_out for p in self.parts)
    def grow(self, kind, seed=0):
        new = copy.deepcopy(self)
        g = torch.Generator().manual_seed(seed)
        part = {"a": lambda: Add(self.D, g), "p": lambda: Prod(self.D, g), "g": lambda: Group(g, self.sk, self.sv)}[kind]()
        new.parts.append(part); new.kinds += kind
        extra = torch.randn(self.nout, part.n_out, generator=g) * 0.09
        new.Wo = torch.nn.Parameter(torch.cat([self.Wo.detach().clone(), extra], 1))
        return new
    def forward(self, x):
        if not len(self.parts): return self.bo.expand(len(x), -1)
        h = torch.cat([p(x) for p in self.parts], 1)
        return h @ self.Wo.T + self.bo
    def connections(self):
        return sum(p.conns() for p in self.parts) + self.nout * (self.n_hidden() + 1)


def make_fixed(arm, D, nout, seed):
    if arm.startswith("grp_"):
        net = GNet(D, nout, seed, sk=arm[4] == "s", sv=arm[5] == "s"); return net.grow("g", seed)
    n = {"add_big": 16, "prod_big": 8}[arm]; kind = "a" if arm == "add_big" else "p"
    net = GNet(D, nout, seed)
    for i in range(n): net = net.grow(kind, seed * 100 + i)
    return net


def bce(net, x, tgt): return torch.nn.functional.binary_cross_entropy_with_logits(net(x), tgt)


def acc(net, x, y):
    if len(x) == 0: return float("nan")
    with torch.no_grad(): return float(((net(x) > 0) == (y > 0)).all(1).float().mean())


def train(net, opt, xt, yt, n, work):
    tgt = (yt > 0).float()
    for s in range(1, n + 1):
        opt.zero_grad(); l = bce(net, xt, tgt); l.backward(); opt.step()
        work[0] += len(xt) * net.connections()
        if s % 25 == 0 and acc(net, xt, yt) == 1.0: return True, s
    return False, n


def split():
    t = pointer_task(K, V)
    ptr, ans = torch.tensor(t["ptr"]), torch.tensor(t["ans"])
    test = ans == (ptr % V); val = ans == ((ptr + 1) % V); tr = ~(test | val)
    return t, tr, val, test


def baselines(t, tr, test):
    x = t["x"]; ans = torch.tensor(t["ans"])
    common = torch.bincount(ans[tr]).argmax()
    floor = float((ans[test] == common).float().mean())
    dist = torch.cdist(x[test], x[tr]); mn = dist.min(1, keepdim=True).values
    tied = dist <= mn + 1e-6; right = ans[tr].unsqueeze(0) == ans[test].unsqueeze(1)
    return floor, float(((tied & right).sum(1).float() / tied.sum(1).float()).mean())


def run_fixed(arm, seed, t, tr, val, test):
    x, y = t["x"], t["y"]
    net = make_fixed(arm, t["D"], t["nout"], seed); opt = torch.optim.Adam(net.parameters(), lr=0.03); work = [0]
    ok, st = train(net, opt, x[tr], y[tr], 4000, work)
    return dict(learned=int(ok), steps=st, test_acc=acc(net, x[test], y[test]), val_acc=acc(net, x[val], y[val]),
                parts=net.kinds, hidden=net.n_hidden(), conns=net.connections(), work=work[0])


def run_grow(arm, seed, t, tr, val, test):
    _, sk, sv = arm.split("_")[0], arm.split("_")[1][0] == "s", arm.split("_")[1][-1] == "s"
    key = arm.split("_")[1]
    kinds = "ap" if key == "none" else "apg"
    if key == "none": sk = sv = True
    else: sk, sv = key[0] == "s", key[1] == "s"
    use_val = not arm.endswith("noval")
    x, y = t["x"], t["y"]; xt, yt = x[tr], y[tr]
    sx = torch.cat([x[tr], x[val]]) if use_val else xt; sy = torch.cat([y[tr], y[val]]) if use_val else yt
    stgt = (sy > 0).float()
    net = GNet(t["D"], t["nout"], seed, sk, sv); opt = torch.optim.Adam(net.parameters(), lr=0.03)
    work = [0]; steps = 0; losses = []; last = 0; mastered = False; n_added = 0
    while steps < MAXSTEPS:
        done, used = train(net, opt, xt, yt, 25, work); steps += used
        if done: mastered = True; break
        with torch.no_grad(): losses.append(float(bce(net, sx, stgt)))
        if steps - last >= WINDOW and len(losses) > 8 and losses[-1] > (1 - DROP) * losses[-9]:
            if len(net.parts) >= MAXH: break
            l0 = losses[-1]; c0 = net.connections(); cands = []
            for kd in kinds:
                cand = net.grow(kd, seed * 1000 + n_added); o2 = torch.optim.Adam(cand.parameters(), lr=0.03)
                ok, u = train(cand, o2, xt, yt, TRIAL, work); steps += u
                with torch.no_grad(): l1 = float(bce(cand, sx, stgt))
                cands.append(((l0 - l1) / max(1, cand.connections() - c0), kd, cand, ok))
            best = max(cands, key=lambda c: c[0]); net = best[2]; n_added += 1
            if best[3]: mastered = True; break
            opt = torch.optim.Adam(net.parameters(), lr=0.03); last = steps; losses = []
    if not mastered: mastered = acc(net, xt, yt) == 1.0
    return dict(learned=int(mastered), steps=steps, test_acc=acc(net, x[test], y[test]), val_acc=acc(net, x[val], y[val]),
                parts=net.kinds, hidden=net.n_hidden(), conns=net.connections(), work=work[0],
                n_group=net.kinds.count("g"), n_prod=net.kinds.count("p"), n_add=net.kinds.count("a"))


FIXED = ["grp_ss", "grp_sf", "grp_fs", "grp_ff", "add_big", "prod_big"]
GROW = ["grow_ss", "grow_ff", "grow_none", "grow_ss_noval"]


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    t, tr, val, test = split()
    fl, nn = baselines(t, tr, test)
    res["baselines"] = dict(floor=fl, nearest=nn, n_train=int(tr.sum()), n_val=int(val.sum()), n_test=int(test.sum())); print(res["baselines"], flush=True)
    for arm in FIXED + GROW:
        for s in SEEDS:
            key = f"{arm}|{s}"
            if key in res: continue
            res[key] = (run_fixed if arm in FIXED else run_grow)(arm, s, t, tr, val, test)
            json.dump(res, open(OUT, "w"), indent=1); print(key, res[key], flush=True)


def report():
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm"))); import protocol
    res = json.load(open(OUT)); arms = {}
    arms["floor"] = {"testacc": [res["baselines"]["floor"]] * 10}; arms["nearest"] = {"testacc": [res["baselines"]["nearest"]] * 10}
    for arm in FIXED + GROW:
        rows = [res[f"{arm}|{s}"] for s in SEEDS]
        arms[arm] = {"testacc": [r["test_acc"] if r["learned"] else None for r in rows], "learned": [r["learned"] for r in rows],
                     "has_group": [1 if "g" in r["parts"] else 0 for r in rows]}
    out = protocol.report("pr004-found-softmax", {"arms": arms}, notes="testacc = share of test-held questions (named item has value = pointer index) with every answer node right, among runs that learned every trained question.")
    print(out["verdict"]); print(json.dumps(out["judge"], indent=0)[:3500])


if __name__ == "__main__":
    report() if "--report" in sys.argv else main()
