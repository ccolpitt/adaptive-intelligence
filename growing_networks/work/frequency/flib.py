"""Round twelve, `frequency`: expected cost to answer. A network whose parts switch themselves off from a written instruction (the round-eleven
`experts` design, copied and generalised here; nothing in `experts/` is changed), a pool of 64 true tasks in 4 skills, a training rule with a
cost on open neurons that can depend on how often a task is asked, and honest counting of the arithmetic done when answering.

Questions are the 256 pairs of 4-bit numbers (a, b) given as 8 bits (+1/-1). Every task is a definition on (a, b), so every answer is true:
  skill 0  product residue:   (a*b) mod m >= k
  skill 1  sum residue:       (a+b) mod m >= k
  skill 2  parity:            the chosen bits (6 or 7 of the 8) have an odd number of ones
  skill 3  bit count:         the chosen bits (4 to 6 of the 8) contain at least k ones, k in 2..4
Instruction = 4 numbers (which skill) + 11 numbers (the parameters), 15 numbers on ordinary input neurons.

Cost ledger (multiplications only, as in rounds seven to eleven; a dense sum has as many additions as multiplications):
  per question, per open neuron: 8 (its sum) + 1 (its outgoing weight) = 9; +0 for the answer bias.
  setting up one instruction: KI*CN + CN*H (all gate logits) + open*2*CN (bias and outgoing weight maps) + CN.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "router"))
sys.path.insert(0, str(HERE.parents[2]))
import rlib                                     # noqa: E402  (read-only import; writes no files)
from rlib import X, Q, N_IN, A, B, BITS, pm     # noqa: E402

torch.set_num_threads(1)
KI = 15
M_SLOTS = [5, 6, 7, 9, 11]
SKILL_NAMES = ["product residue", "sum residue", "parity", "bit count"]


def _block(m=None, k=None, mask=None, cnt=None):
    c = np.zeros(11, dtype=np.float32) - 1.0
    if mask is not None:
        for i in range(8):
            c[i] = 1.0 if i in mask else -1.0
        if cnt is not None:
            c[8:] = pm(np.arange(1, 4) <= cnt - 1)
        return c
    c[:5] = pm(np.array([m == s for s in M_SLOTS]))
    c[5:] = pm(np.arange(1, 7) <= k)
    return c


def make_pool(n_per_skill=16, seed=12500):
    """64 tasks, 16 per skill, drawn with a fixed generator (not the training seeds), non-constant (share of +1 answers between 0.15 and 0.85),
    all answer lists different. Ordered round-robin over the skills, so any prefix is balanced."""
    rng = np.random.default_rng(seed)
    seen = set()
    per = [[], [], [], []]

    def add(sk, name, y, code):
        key = tuple(y.tolist())
        if key in seen or not (0.15 <= (y > 0).mean() <= 0.85):
            return False
        seen.add(key)
        onehot = -np.ones(4, dtype=np.float32); onehot[sk] = 1.0
        per[sk].append((name, y, np.concatenate([onehot, code])))
        return True

    for sk, (fn, label) in enumerate([(lambda m, k: ((A * B) % m) >= k, "prod"), (lambda m, k: ((A + B) % m) >= k, "sum")]):
        cands = [(m, k) for m in M_SLOTS for k in range(1, 7) if k < m]
        for i in rng.permutation(len(cands)):
            m, k = cands[i]
            if len(per[sk]) < n_per_skill:
                add(sk, f"{label}_mod{m}_ge{k}", pm(fn(m, k)), _block(m, k))
    while len(per[2]) < n_per_skill:
        sz = int(rng.choice([6, 7]))
        mk = tuple(sorted(rng.choice(8, sz, replace=False).tolist()))
        add(2, "par_" + "".join(map(str, mk)), pm(BITS[:, list(mk)].sum(1) % 2 == 1), _block(mask=mk))
    while len(per[3]) < n_per_skill:
        sz = int(rng.choice([4, 5, 6])); k = int(rng.choice([2, 3, 4]))
        mk = tuple(sorted(rng.choice(8, sz, replace=False).tolist()))
        add(3, f"cnt_{''.join(map(str, mk))}_ge{k}", pm(BITS[:, list(mk)].sum(1) >= k), _block(mask=mk, cnt=k))
    names, Y, C, skill = [], [], [], []
    for r in range(n_per_skill):
        for sk in range(4):
            n, y, c = per[sk][r]
            names.append(n); Y.append(y); C.append(c); skill.append(sk)
    return dict(names=names, Y=torch.tensor(np.stack(Y)), C=torch.tensor(np.stack(C).astype(np.float32)), skill=np.array(skill))


def subset(T, idx):
    idx = np.asarray(idx)
    return dict(names=[T["names"][i] for i in idx], Y=T["Y"][idx], C=T["C"][idx], skill=T["skill"][idx])


def draw(T, K, seed):
    """K tasks out of the 64, balanced over the skills as far as K allows (round-robin positions), the members chosen by the seed."""
    rng = np.random.default_rng(seed)
    if K >= len(T["names"]):
        return np.arange(len(T["names"]))
    # K tasks: pick skills round-robin, within a skill a random member
    per = {s: list(rng.permutation(np.where(T["skill"] == s)[0])) for s in range(4)}
    order = [s for s in rng.permutation(4)]
    out = []
    i = 0
    while len(out) < K:
        s = order[i % 4]
        if per[s]:
            out.append(per[s].pop())
        i += 1
    return np.array(sorted(out))


# ----------------------------------------------------------------------------------------------------------- the network
class ENet:
    def __init__(self, H, CN=16, seed=0):
        g = torch.Generator().manual_seed(int(seed))
        r = lambda *s, sc=1.0: (torch.randn(*s, generator=g) * sc).requires_grad_(True)
        z = lambda *s, v=0.0: torch.full(s, v).requires_grad_(True)
        self.H, self.CN = H, CN
        self.Wc1 = r(KI, CN, sc=1 / math.sqrt(KI)); self.bc1 = z(CN)
        self.Wm = r(CN, H, sc=0.3); self.bm = z(H, v=1.0)
        self.W1 = r(N_IN, H, sc=1 / math.sqrt(N_IN)); self.b1 = z(H)
        self.Wg = r(CN, H, sc=0.2)
        self.Wu = r(CN, H, sc=0.5 / math.sqrt(CN)); self.bu = r(H, sc=0.3)
        self.wc = z(CN); self.cb = z(1)
        self.params = [self.Wc1, self.bc1, self.Wm, self.bm, self.W1, self.b1, self.Wg, self.Wu, self.bu, self.wc, self.cb]

    def controller(self, C):
        s = torch.tanh(C @ self.Wc1 + self.bc1)
        return s, s @ self.Wm + self.bm

    def forward(self, C):
        s, L = self.controller(C)
        hard = (L > 0).float()
        sig = torch.sigmoid(L)
        M = hard + sig - sig.detach()               # forward: exactly 0 or 1; backward: slope of the sigmoid (straight-through)
        G = s @ self.Wg; U = s @ self.Wu + self.bu; c = s @ self.wc + self.cb
        a = torch.tanh((X @ self.W1 + self.b1)[None] + G[:, None, :])
        z = torch.einsum("tqh,th->tq", a, M * U) + c[:, None]
        return z, L, sig, a

    def setup_cost(self, nopen):
        return KI * self.CN + self.CN * self.H + nopen * 2 * self.CN + self.CN

    def memory(self, used):
        per = N_IN + 1 + self.CN + 1 + self.CN + self.CN + 1
        return per * used + KI * self.CN + self.CN + self.CN + 1

    def state(self):
        return [p.detach().clone() for p in self.params]

    def load(self, st):
        with torch.no_grad():
            for p, b in zip(self.params, st):
                p.copy_(b)


def lam_vector(p, lam0, alpha, floor=0.05):
    """cost per open gate for each task. alpha = 0: the same for every task (lam0). alpha > 0: lam0 * (K p_t)^alpha, never under floor*lam0, so a task asked
    twice as often as average pays 2^alpha times as much per open neuron."""
    K = len(p)
    if alpha == 0:
        return np.full(K, lam0, dtype=np.float32)
    return (lam0 * np.maximum((K * np.asarray(p)) ** alpha, floor)).astype(np.float32)


def train(net, Y, C, lam_t, p=None, lr=0.03, warm=800, ramp=400, max_steps=6000, check=10, min_steps=2500, plateau=400, opt=None,
          start_step=0, early_stop=True, restore_best=True):
    """Every step shows every question of every task once (so one step = one exposure of each question; the per-task `first_right` is therefore
    the exposures to learn that task, counted as showings of each question).
    lam_t : cost per soft open gate, per task, felt only by tasks already right on all questions (as in `experts`).
    p     : task frequencies, used only to score which all-right state to keep (expected number of open neurons + 0.1 per neuron ever used).
    Returns dict(steps, compute, done, first_right (per task, step at which it was first right on all 256 questions)), and the optimiser."""
    K = Y.shape[0]
    lam = torch.as_tensor(lam_t).float()
    pw = np.full(K, 1.0 / K) if p is None else np.asarray(p, dtype=float)
    opt = opt or torch.optim.Adam(net.params, lr=lr)
    comp = 0.0
    step = start_step
    best_open, last_improve = 1e9, start_step
    best_score, best_state = 1e18, None
    first_right = np.full(K, -1)
    for _ in range(max_steps - start_step):
        step += 1
        z, L, sig, _a = net.forward(C)
        nopen = (L.detach() > 0).sum(1).float()
        rows = float((nopen * (N_IN + 1) + 1).sum()) * Q + float(sum(net.setup_cost(int(o)) for o in nopen))
        comp += 3 * rows
        right = ((z.detach() > 0) == (Y > 0)).all(1)
        first_right[(first_right < 0) & right.numpy()] = step
        if step % check == 0:
            comp += rows
            if bool(right.all()):
                M_ = L.detach() > 0
                score = float((nopen.numpy() * pw).sum()) + 0.1 * int(M_.any(0).sum())
                if score < best_score - 1e-9:
                    best_score = score; best_state = net.state()
                if early_stop and step - start_step > min_steps:
                    mo = float((nopen.numpy() * pw).sum())
                    if mo < best_open - 0.05:
                        best_open, last_improve = mo, step
                    elif step - last_improve > plateau:
                        break
        loss = torch.nn.functional.softplus(-Y * z).mean()
        ramp_f = min(1.0, max(0.0, (step - start_step - warm) / ramp))
        if ramp_f > 0:
            loss = loss + ramp_f * (lam[:, None].squeeze(1) * sig.sum(1) * right.float()).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    restored = False
    if restore_best and best_state is not None:
        net.load(best_state); restored = True
    return dict(steps=step, compute=comp, restored=restored, first_right=first_right, opt=opt)


def measure(net, Y, C):
    with torch.no_grad():
        z, L, sig, a = net.forward(C)
        right = ((z > 0) == (Y > 0)).all(1)
        M = (L > 0)
        nopen = M.sum(1).float()
        used = int(M.any(0).sum())
    return dict(right=right.numpy(), kept=int(right.sum()), nopen=nopen.numpy(), used=used, M=M.numpy())


def costs(net, nopen):
    """per task: neuron-loop multiplications per question, and the setup multiplications of its instruction."""
    nopen = np.asarray(nopen)
    loop = nopen * (N_IN + 1) + 1
    setup = np.array([net.setup_cost(int(o)) for o in nopen], dtype=float)
    return loop, setup


def expected(c, p):
    return float((np.asarray(c) * np.asarray(p)).sum())


# ----------------------------------------------------------------------------------------------------------- real answering and timing
def answer_selected(net, c, Xq):
    """Answer the questions Xq for ONE instruction c. Only the open neurons' columns are selected and multiplied."""
    with torch.no_grad():
        s = torch.tanh(c @ net.Wc1 + net.bc1)
        L = s @ net.Wm + net.bm
        idx = (L > 0).nonzero().squeeze(1)
        G = s @ net.Wg[:, idx]; U = s @ net.Wu[:, idx] + net.bu[idx]; cc = s @ net.wc + net.cb
        a = torch.tanh(Xq @ net.W1[:, idx] + net.b1[idx] + G)
        z = a @ U + cc
    return z


def clock(f, n=5):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def time_shared(net, C, reps=100):
    """seconds per question, per task, on batches of 25,600 questions for one instruction (the same 256 questions 100 times)."""
    Xq = X.repeat(reps, 1)
    return np.array([clock(lambda c=C[t]: answer_selected(net, c, Xq)) / Xq.shape[0] for t in range(C.shape[0])])


def time_separate(hidden, reps=100):
    """dense separate networks of the given hidden sizes, same batches; seconds per question, per task."""
    Xq = X.repeat(reps, 1)
    out = []
    for H in hidden:
        W = torch.randn(N_IN, int(H)); b = torch.zeros(int(H)); v = torch.randn(int(H))
        def f():
            with torch.no_grad():
                return torch.tanh(Xq @ W + b) @ v
        out.append(clock(f) / Xq.shape[0])
    return np.array(out)


def fit_growth(Ks, cost):
    """least-squares fits cost = a + b*K and cost = a + b*log2(K). Returns sums of squared errors (relative to the mean), and parameters."""
    Ks = np.asarray(Ks, float); y = np.asarray(cost, float)
    out = {}
    for name, x in (("linear", Ks), ("log", np.log2(Ks))):
        M = np.stack([np.ones_like(x), x], 1)
        coef, *_ = np.linalg.lstsq(M, y, rcond=None)
        sse = float(((M @ coef - y) ** 2).sum())
        out[name] = dict(a=float(coef[0]), b=float(coef[1]), sse=sse)
    out["sse_ratio_log_over_linear"] = out["log"]["sse"] / max(out["linear"]["sse"], 1e-12)
    return out
