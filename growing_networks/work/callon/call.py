"""callon (round thirteen): a learner whose later tasks can call on what earlier tasks learned.   20261216

THE LEARNER, EXACTLY (written down before any run; see register.py for the predictions)
A network is a list of BLOCKS, one block per task taught, in the order taught. Block b holds
  * n_b tanh neurons ("hidden neurons of task b"); each reads  [x, every feature of the earlier blocks]   (if read=True)
                                                       or just  x                                           (if read=False)
  * one answer head for task b: k_b output neurons (k_b = number of answer values of task b, or 1 for a yes-or-no task),
    a linear layer over  [h_b, every feature of the earlier blocks without x]  (read=True) or over h_b  (read=False);
    its output logits are squashed with tanh to give the "answer features" a_b.
The FEATURES of block b are its hidden outputs h_b and its answer features a_b. So a later neuron may read an old neuron, and may
read an old task's ANSWER as if it were an input. Nothing outside the network says which earlier block is read: every earlier feature is
connected, and the weights found by learning decide (a connection of weight near zero is a closed gate).
Teaching one task: only the new block is trained (freeze=True: all earlier blocks are locked, so no earlier task can fade), or every
block is trained (freeze=False, "open": earlier tasks can fade). Same rules as stepping/st.py: full-batch Adam rate 0.1, loss = mean
binary cross-entropy with logits, a task is learned when every training question is right (tested every step), stall rule: when the loss
is above 0.9 times its value 20 steps ago, add 8 neurons to the new block (weights N(0, 0.5^2) on x, scaled down on old features, zero
head weights), restart Adam, wait 20 steps; stop after max_steps.
Input weights on old features start at N(0, (0.5*sqrt(D/(D+P)))^2) so that the sum over many old features does not saturate tanh.
Outside hands, declared: (1) the head table: the program says which head answers a question (the task is named to the network, as in
stepping; removal: an instruction input, findings Q4 and the instruction work). (2) the order of tasks is the experimenter's curriculum.
(3) the layout of each link (inputs padded to the widest task of the link). Not outside hands: the freeze-after-learned rule is
triggered by the network's own test (every training question right) and is the same for every task.
Ledger: multiply-adds, step on q questions = 3*cost*q, test = cost*q, cost of block = n*(D+P+1)+k*(n+P+1) (P = number of features read);
frozen old blocks are run once per task over all its questions (cost counted); open mode counts them every step.
"""
import sys, os, json, math, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "growing_networks", "work", "stepping"))
import numpy as np
import torch
torch.set_num_threads(1)
import st

HP = dict(n0=16, lr=0.1, grow=8, window=20, stall=0.9, init_in=0.5, max_steps=4000, init_old=0.3)
L_TASKS = st.L_TASKS


def bce(o, y): return torch.nn.functional.binary_cross_entropy_with_logits(o, (y > 0).float())


class Block:
    pass


class CNet:
    def __init__(s, D, seed, read=True, freeze=True, hp=HP, ans_only=False):
        s.D = D; s.read = read; s.ans_only = ans_only; s.freeze = freeze; s.hp = hp; s.g = torch.Generator().manual_seed(int(seed))
        s.blocks = []; s.compute = 0.0; s.names = []

    # number of features of the earlier blocks (not counting x)
    def feat(s, b): return b.k if s.ans_only else b.n + b.k

    def P(s): return sum(s.feat(b) for b in s.blocks)

    def prev(s, X, nb=None):
        """feature matrix of blocks[:nb] on inputs X, built in order; returns (q x P)."""
        nb = len(s.blocks) if nb is None else nb
        F = torch.zeros(len(X), 0)
        for b in s.blocks[:nb]:
            inp = torch.cat([X, F], 1) if s.read else X
            h = torch.tanh(inp @ b.W.T + b.b)
            lo = (torch.cat([h, F], 1) if s.read else h) @ b.V.T + b.c
            F = torch.cat([F, torch.tanh(lo)], 1) if s.ans_only else torch.cat([F, h, torch.tanh(lo)], 1)
        return F

    def block_cost(s, n, k, P): return n * (s.D + P + 1) + k * (n + P + 1) if s.read else n * (s.D + 1) + k * (n + 1)

    def old_cost(s):
        c = 0; P = 0
        for b in s.blocks:
            c += s.block_cost(b.n, b.k, P); P += s.feat(b)
        return c

    def new_block(s, k):
        P = s.P() if s.read else 0; D = s.D; n = s.hp["n0"]; g = s.g
        b = Block(); b.k = k; b.n = n; b.P = P
        sc = torch.cat([torch.full((D,), s.hp["init_in"]), torch.full((P,), s.hp["init_in"] * s.hp["init_old"] * math.sqrt(D / (D + P)))]) if P else torch.full((D,), s.hp["init_in"])
        b.W = (torch.randn(n, D + P, generator=g) * sc).requires_grad_(True)
        b.b = torch.zeros(n, requires_grad=True)
        V = torch.zeros(k, n + P); V[:, :n] = torch.randn(k, n, generator=g) * 0.3
        b.V = V.requires_grad_(True); b.c = torch.zeros(k, requires_grad=True)
        return b

    def grow(s, b, m):
        with torch.no_grad():
            P = b.P; D = s.D
            sc = torch.cat([torch.full((D,), s.hp["init_in"]), torch.full((P,), s.hp["init_in"] * s.hp["init_old"] * math.sqrt(D / (D + P)))]) if P else torch.full((D,), s.hp["init_in"])
            b.W = torch.cat([b.W, torch.randn(m, D + P, generator=s.g) * sc]).requires_grad_(True)
            b.b = torch.cat([b.b, torch.zeros(m)]).requires_grad_(True)
            b.V = torch.cat([b.V[:, :b.n], torch.zeros(b.k, m), b.V[:, b.n:]], 1).requires_grad_(True)
            b.n += m

    def run_block(s, b, X, F):
        inp = torch.cat([X, F], 1) if (s.read and F.shape[1]) else X
        h = torch.tanh(inp @ b.W.T + b.b)
        lo = (torch.cat([h, F], 1) if (s.read and F.shape[1]) else h) @ b.V.T + b.c
        return lo

    def logits(s, X, bi):
        """answer logits of block bi on X (earlier blocks as they are now)."""
        F = s.prev(X, bi)
        return s.run_block(s.blocks[bi], X, F)

    def n_params(s, upto=None):
        t = 0
        for b in s.blocks[:upto]:
            t += b.W.numel() + b.b.numel() + b.V.numel() + b.c.numel()
        return t


def right_share(net, bi, X, Y):
    with torch.no_grad(): o = net.logits(X, bi)
    return ((o > 0) == (Y > 0)).all(1).float().mean().item()


def learn(net, name, Xall, Yall, tr, max_steps=None, record_reads=False):
    """add a block for this task and teach it on questions tr. Returns dict(ok, steps, E, grown, ...)."""
    hp = net.hp; max_steps = max_steps or hp["max_steps"]; k = Yall.shape[1]; q = len(tr)
    b = net.new_block(k); net.blocks.append(b); net.names.append(name); bi = len(net.blocks) - 1
    X = Xall[tr]; Y = Yall[tr]
    old = net.blocks[:bi]
    if net.freeze:
        with torch.no_grad(): Fc = net.prev(X, bi)
    def params():
        p = [b.W, b.b, b.V, b.c]
        if not net.freeze:
            for o in old: p += [o.W, o.b, o.V, o.c]
        return p
    oc = 0 if net.freeze else net.old_cost()
    if net.freeze:
        c = 0; P = 0
        for o in old: c += net.block_cost(o.n, o.k, P); P += net.feat(o)
        net.compute += c * q
    def fwd():
        F = Fc if net.freeze else net.prev(X, bi)
        return net.run_block(b, X, F)
    opt = torch.optim.Adam(params(), lr=hp["lr"]); hist = []; g0 = b.n; ok = False; s = 0; w = hp["window"]
    for s in range(1, max_steps + 1):
        opt.zero_grad(); L = bce(fwd(), Y); L.backward(); opt.step()
        cost = net.block_cost(b.n, k, b.P if net.read else 0) + oc
        net.compute += 4 * cost * q                      # 3*cost for the step, cost for the test
        with torch.no_grad(): o = fwd(); Lv = bce(o, Y).item(); r = ((o > 0) == (Y > 0)).all().item()
        if r: ok = True; break
        hist.append(Lv)
        if len(hist) > w and Lv > hp["stall"] * hist[-1 - w]:
            net.grow(b, hp["grow"]); opt = torch.optim.Adam(params(), lr=hp["lr"]); hist = []
    out = dict(ok=ok, steps=s, E=s * q, grown=b.n - g0, n_hidden=b.n, bi=bi)
    if record_reads and bi > 0 and net.read:
        with torch.no_grad():
            P = b.P; Wo = b.W[:, net.D:].abs().sum().item(); Wx = b.W[:, :net.D].abs().sum().item()
            Vn = b.V[:, :b.n].abs().sum().item(); Vo = b.V[:, b.n:].abs().sum().item()
            out["w_old_share_in"] = Wo / (Wo + Wx + 1e-9); out["v_old_share"] = Vo / (Vo + Vn + 1e-9)
            # weight of the head on each earlier block's answer features and hidden features (share of the head's total)
            tot = b.V.abs().sum().item() + 1e-9; per = []; off = b.n
            for ob in old:
                hh = 0.0
                if not net.ans_only: hh = b.V[:, off:off + ob.n].abs().sum().item(); off += ob.n
                aa = b.V[:, off:off + ob.k].abs().sum().item(); off += ob.k
                per.append([hh / tot, aa / tot])
            out["v_per_block"] = per
    return out


def split(name, seed): return st.split(name, seed)


def life(child, prior, seed, order, read=True, freeze=True, later=L_TASKS, relearn=True, hp=HP, ans_only=False, random_prior=None):
    """prior: task names taught first (on all their questions). Returns the record of one network's life."""
    D = max(st.tdata(n)["width"] for n in order)
    net = CNet(D, seed, read=read, freeze=freeze, hp=hp, ans_only=ans_only)
    rec = dict(prior=prior, prior_E=[], prior_ok=[], prior_compute=[])
    def X_(n): return torch.tensor(st.padded(n, D))
    for (rn, rk) in (random_prior or []):
        # control for spare room: a block of untrained random neurons (and a random head) of the size a parent's block had; never taught anything
        old_n0 = net.hp["n0"]; net.hp = dict(net.hp, n0=rn); rb = net.new_block(rk); net.hp = dict(net.hp, n0=old_n0)
        net.blocks.append(rb); net.names.append("random")
    for p in prior:
        t = st.tdata(p); c0 = net.compute
        r = learn(net, p, X_(p), torch.tensor(t["Y"]), np.arange(t["q"]))
        rec["prior_E"].append(r["E"]); rec["prior_ok"].append(r["ok"]); rec["prior_compute"].append(net.compute - c0)
    t = st.tdata(child); tr, ho = split(child, seed)
    Xall = X_(child); Yall = torch.tensor(t["Y"])
    c0 = net.compute; params_before = net.n_params()
    r = learn(net, child, Xall, Yall, tr, record_reads=True)
    bi = r["bi"]
    rec.update(ok=r["ok"], steps=r["steps"], E=r["E"], grown=r["grown"], child_compute=net.compute - c0, hidden_child=r["n_hidden"],
               n_train=int(len(tr)), n_hold=int(len(ho)), params_child=net.n_params() - params_before, params_prior=params_before,
               hidden_prior=[b.n for b in net.blocks[:bi]])
    for kk in ("w_old_share_in", "v_old_share", "v_per_block"):
        if kk in r: rec[kk] = r[kk]
    rec["train_acc"] = right_share(net, bi, Xall[tr], Yall[tr])
    rec["heldback_acc"] = right_share(net, bi, Xall[ho], Yall[ho]) if len(ho) else None
    ans = t["ans"]; vals, cnt = np.unique(ans[tr], return_counts=True); common = vals[cnt.argmax()]
    rec["commonest_share"] = float((ans[ho] == common).mean()) if len(ho) else None
    if later:
        rec["later_ok"] = []
        for l in later:
            tl = st.tdata(l); rl = learn(net, l, X_(l), torch.tensor(tl["Y"]), np.arange(tl["q"]), max_steps=1500); rec["later_ok"].append(rl["ok"])
        rec["durability"] = right_share(net, bi, Xall[tr], Yall[tr])
        rec["durability_hold"] = right_share(net, bi, Xall[ho], Yall[ho]) if len(ho) else None
        if relearn and not net.freeze:
            # teach the child again on the same network (a new block would be wrong: continue training its own block)
            rec["relearn_saving"] = relearn_open(net, bi, Xall, Yall, tr, r)
    rec["compute_total"] = net.compute
    return rec


def relearn_open(net, bi, Xall, Yall, tr, first):
    """open networks only: teach the child's questions again by training all blocks on the child's head; exposures needed again."""
    if right_share(net, bi, Xall[tr], Yall[tr]) == 1.0: return 1.0
    b = net.blocks[bi]; X = Xall[tr]; Y = Yall[tr]
    params = []
    for o in net.blocks[:bi + 1]: params += [o.W, o.b, o.V, o.c]
    opt = torch.optim.Adam(params, lr=net.hp["lr"]); s = 0
    for s in range(1, 1500 + 1):
        opt.zero_grad(); L = bce(net.logits(X, bi), Y); L.backward(); opt.step()
        with torch.no_grad():
            if ((net.logits(X, bi) > 0) == (Y > 0)).all().item(): break
    ok = right_share(net, bi, X, Y) == 1.0
    return (1 - s * len(tr) / first["E"]) if (ok and first["E"] > 0) else None
