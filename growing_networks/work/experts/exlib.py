"""Round eleven, `experts`: a network whose parts switch themselves off from a written instruction.

Everything is ordinary PyTorch. The question (8 bits) and the instruction (14 numbers) are the only inputs.
A small controller (instruction -> CN tanh neurons -> H gate logits) decides, per hidden neuron, a gate that is exactly 1 (logit > 0) or
exactly 0. The gate multiplies the hidden neuron's output. Training: the forward pass uses the exact 0/1 value, the backward pass uses the
slope of sigmoid(logit) (a straight-through estimator). The same controller also gives each task its own hidden-neuron bias G, outgoing weight U
and answer bias, as linear maps of the controller's neurons.

Cost ledger (multiplications; additions are not counted, as in the earlier rounds):
  question-by-question, per open neuron: 8 (its sum) + 1 (outgoing) = 9; answer: +0 (bias is an addition).
  switches of one instruction ("setting up the task"): 14*CN + CN*H (gate logits) + open*(2*CN) (G and U) + CN (answer bias).
  A closed neuron: 0, and in `answer_selected` its sum is not computed at all (rows of the weight matrix are selected first).
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "router"))
sys.path.insert(0, str(HERE.parents[2]))
import rlib                                    # noqa: E402  (read-only import; writes no files)
from rlib import X, Q, N_IN, A, B, BITS, pm    # noqa: E402
from tasks2 import _block, PROD_MK, SUM_MK, MASKS   # noqa: E402

torch.set_num_threads(1)
KI = 14

# ----------------------------------------------------------------------------------------------------------- tasks: 30, six held back
PROD_EXTRA = [(5, 4), (7, 5)]
SUM_EXTRA = [(7, 5), (11, 7)]
MASK_EXTRA = [(0, 1, 2, 3, 4, 6, 7), (0, 1, 2, 4, 5, 6, 7)]


def make_tasks30():
    names, Y, skill, code, meta = [], [], [], [], []
    for (m, k) in PROD_MK + PROD_EXTRA:
        names.append(f"prod_mod{m}_ge{k}"); Y.append(pm(((A * B) % m) >= k)); skill.append(0)
        code.append(np.concatenate([[1, -1, -1], _block(m, k)]))
    for (m, k) in SUM_MK + SUM_EXTRA:
        names.append(f"sum_mod{m}_ge{k}"); Y.append(pm(((A + B) % m) >= k)); skill.append(1)
        code.append(np.concatenate([[-1, 1, -1], _block(m, k)]))
    for mk in MASKS + MASK_EXTRA:
        names.append("par_" + "".join(map(str, mk))); Y.append(pm(BITS[:, list(mk)].sum(1) % 2 == 1)); skill.append(2)
        code.append(np.concatenate([[-1, -1, 1], _block(mask=mk)]))
    skill = np.array(skill)
    held = np.array([8, 9, 18, 19, 28, 29])        # the last two of each skill's ten
    train = np.array([i for i in range(30) if i not in set(held.tolist())])
    return dict(names=names, Y=torch.tensor(np.stack(Y)), skill=skill,
                C=torch.tensor(np.stack(code).astype(np.float32)), train=train, held=held)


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
        L = s @ self.Wm + self.bm
        return s, L

    def forward(self, C):
        s, L = self.controller(C)
        hard = (L > 0).float()
        sig = torch.sigmoid(L)
        M = hard + sig - sig.detach()               # forward: exactly 0 or 1; backward: slope of the sigmoid
        G = s @ self.Wg; U = s @ self.Wu + self.bu; c = s @ self.wc + self.cb
        a = torch.tanh((X @ self.W1 + self.b1)[None] + G[:, None, :])
        z = torch.einsum("tqh,th->tq", a, M * U) + c[:, None]
        return z, L, sig, a

    def open_sets(self, C):
        with torch.no_grad():
            return (self.controller(C)[1] > 0)

    def setup_cost(self, nopen):
        """multiplications to work out one instruction's switches, bias, outgoing weights and answer bias."""
        return KI * self.CN + self.CN * self.H + nopen * 2 * self.CN + self.CN

    def memory(self, used):
        """stored numbers, counting only neurons some task opens (the rest can be deleted): per used neuron
        W1 (8) + b1 + Wm column (CN) + bm + Wg column (CN) + Wu column (CN) + bu; plus the controller and answer bias."""
        per = N_IN + 1 + self.CN + 1 + self.CN + self.CN + 1
        return per * used + KI * self.CN + self.CN + self.CN + 1


def train(net, Y, C, schedule, lr=0.03, lam=0.01, mu=0.0, warm=800, ramp=400, max_steps=5000, check=10, min_steps=2500, plateau=400):
    """schedule: list of (task index array, number of steps) stages; the last stage may run until max_steps (None).
    lam: cost on the soft number of open gates of a task, felt only by tasks already right on all questions.
    mu : cost on the soft number of neurons ever used by any (right) task: used_h = 1 - prod_t (1 - sig[t,h]).
    Returns steps, compute (multiplications of the training ledger, 3 x forward per step + a forward per check), and done flag."""
    opt = torch.optim.Adam(net.params, lr=lr)
    comp = 0.0
    step = 0
    best_open, last_improve = 1e9, 0
    best_score, best_state = 1e18, None          # the all-right state with the fewest open gates (+0.1 per neuron ever used), kept in memory
    for si, (tasks, nsteps) in enumerate(schedule):
        tasks = torch.as_tensor(tasks)
        Cs, Ys = C[tasks], Y[tasks]
        last = si == len(schedule) - 1
        n = max_steps - step if last else nsteps
        for _ in range(n):
            step += 1
            z, L, sig, _a = net.forward(Cs)
            nopen = (L.detach() > 0).sum(1).float()
            rows = float((nopen * (N_IN + 1) + 1).sum()) * Q + float(sum(net.setup_cost(int(o)) for o in nopen))
            comp += 3 * rows
            right = ((z.detach() > 0) == (Ys > 0)).all(1)
            if step % check == 0:
                comp += rows
                if bool(right.all()) and len(tasks) == len(Y):
                    M_ = L.detach() > 0
                    score = float(nopen.mean()) + 0.1 * int(M_.any(0).sum())
                    if score < best_score - 1e-9:
                        best_score = score; best_state = [p.detach().clone() for p in net.params]
                if last and bool(right.all()) and step > min_steps:
                    mo = float(nopen.mean())
                    if mo < best_open - 0.05:
                        best_open, last_improve = mo, step
                    elif step - last_improve > plateau:
                        return _finish(net, best_state, step, comp, True)
            loss = torch.nn.functional.softplus(-Ys * z).mean()
            ramp_f = min(1.0, max(0.0, (step - warm) / ramp))
            if ramp_f > 0:
                rf = right.float()
                if lam > 0:
                    loss = loss + ramp_f * lam * (sig.sum(1) * rf).mean()
                if mu > 0:
                    sr = sig * rf[:, None]
                    used = 1 - torch.prod(1 - sr.clamp(0, 0.999), dim=0)
                    loss = loss + ramp_f * mu * used.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return _finish(net, best_state, step, comp, False)


def _finish(net, best_state, step, comp, done):
    restored = False
    if best_state is not None:
        with torch.no_grad():
            for p, b in zip(net.params, best_state):
                p.copy_(b)
        restored = True
    return dict(steps=step, compute=comp, done=done, restored=restored)


# ----------------------------------------------------------------------------------------------------------- real answering (rows selected first)
def answer_selected(net, c, Xq):
    """Answer the questions Xq (n,8) for ONE instruction c (14,). A closed neuron's sum is never computed: the columns of W1 of the open
    neurons are selected first, and only those are multiplied. Returns the scores and the multiplication count actually performed."""
    with torch.no_grad():
        s = torch.tanh(c @ net.Wc1 + net.bc1)
        L = s @ net.Wm + net.bm
        idx = (L > 0).nonzero().squeeze(1)
        G = s @ net.Wg[:, idx]; U = s @ net.Wu[:, idx] + net.bu[idx]; cc = s @ net.wc + net.cb
        a = torch.tanh(Xq @ net.W1[:, idx] + net.b1[idx] + G)
        z = a @ U + cc
    n, k = Xq.shape[0], int(idx.numel())
    mults = KI * net.CN + net.CN * net.H + k * 2 * net.CN + net.CN + n * k * (N_IN + 1)
    return z, mults, k


def answer_dense_masked(net, c, Xq):
    """The same answers computed the lazy way: every neuron's sum is computed and then multiplied by the gate. Same scores, no saving."""
    with torch.no_grad():
        s = torch.tanh(c @ net.Wc1 + net.bc1)
        L = s @ net.Wm + net.bm
        M = (L > 0).float()
        G = s @ net.Wg; U = s @ net.Wu + net.bu; cc = s @ net.wc + net.cb
        a = torch.tanh(Xq @ net.W1 + net.b1 + G)
        return a @ (M * U) + cc


def measure(net, T, tasks_idx):
    """After training: correctness, open counts, overlaps, firing, tasks per used neuron, for the trained tasks."""
    C, Y, sk = T["C"], T["Y"], T["skill"]
    z, L, sig, a = net.forward(C[tasks_idx])
    with torch.no_grad():
        right = ((z > 0) == (Y[tasks_idx] > 0)).all(1)
        M = (L > 0)
        nopen = M.sum(1).float()
        used = M.any(0).sum().item()
        Mn = M.numpy(); ks = sk[tasks_idx]
        same, diff = [], []
        for i in range(len(tasks_idx)):
            for j in range(i + 1, len(tasks_idx)):
                u = (Mn[i] | Mn[j]).sum()
                jac = (Mn[i] & Mn[j]).sum() / u if u else np.nan
                (same if ks[i] == ks[j] else diff).append(jac)
        fire = ((a.abs() > 0.05) & M[:, None, :]).float().mean(dim=(1, 2)) * net.H     # mean number of firing neurons per question
    return dict(kept=int(right.sum()), open_mean=float(nopen.mean()), used=int(used), tasks_per_used=float(nopen.sum() / max(used, 1)),
                ov_same=float(np.nanmean(same)), ov_diff=float(np.nanmean(diff)), fire_share=float((fire / net.H).mean()),
                nopen=nopen.tolist(), M=Mn)


def held_out(net, T, tr_M):
    """No training on the held-back tasks. Their instruction goes in; the network gives them a gate and answers."""
    C, Y, sk = T["C"], T["Y"], T["skill"]
    ho, tr = T["held"], T["train"]
    with torch.no_grad():
        z, L, _s, _a = net.forward(C[ho])
    acc = ((z > 0) == (Y[ho] > 0)).float().mean(1).numpy()
    exact = ((z > 0) == (Y[ho] > 0)).all(1).numpy()
    M = (L > 0).numpy()
    inunion = []
    for i, t in enumerate(ho):
        u = tr_M[sk[tr] == sk[t]].any(0)
        inunion.append(float((M[i] & u).sum() / max(M[i].sum(), 1)))
    Yn, Cn = Y.numpy(), C.numpy()
    maj, nn = [], []
    for t in ho:
        same = [s for s in tr if sk[s] == sk[t]]
        m = np.sign(Yn[same].sum(0) + 1e-9)
        maj.append(float((m == Yn[t]).mean()))
        j = same[int(np.argmin([np.abs(Cn[s] - Cn[t]).sum() for s in same]))]
        nn.append(float((Yn[j] == Yn[t]).mean()))
        # note: ground truth of a held-back task is used only here, to score the two baselines
    # the commonest answer of the task itself (no information): share of the more frequent sign
    common = [float(max((Yn[t] > 0).mean(), (Yn[t] < 0).mean())) for t in ho]
    return dict(acc=float(acc.mean()), exact=int(exact.sum()), open_mean=float(M.sum(1).mean()), in_skill_union=float(np.mean(inunion)),
                base_skill_majority=float(np.mean(maj)), base_nearest=float(np.mean(nn)), base_commonest=float(np.mean(common)))


def time_answering(net, T, nopens_rep=20, reps=100):
    """Wall-clock time (seconds per question) answering all 256 questions of each trained task `reps` times over (25,600 questions per instruction),
    for the selected-rows code, the dense-masked code, and one single question. Median over repeats."""
    C = T["C"]; tr = T["train"]
    Xq = X.repeat(reps, 1)
    out = {}
    def clock(f, n=5):
        ts = []
        for _ in range(n):
            t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
        return float(np.median(ts))
    sel, den, one = [], [], []
    for t in tr[:nopens_rep]:
        c = C[t]
        sel.append(clock(lambda: answer_selected(net, c, Xq)) / Xq.shape[0])
        den.append(clock(lambda: answer_dense_masked(net, c, Xq)) / Xq.shape[0])
        x1 = X[:1]
        one.append(clock(lambda: answer_selected(net, c, x1), n=50))
    return dict(selected_per_q=float(np.mean(sel)), dense_masked_per_q=float(np.mean(den)), single_question=float(np.mean(one)))


def time_separate(hidden, reps=100, nopens_rep=20):
    """Dense separate networks of the given hidden sizes: tanh(X W + b) v + c, same batch."""
    Xq = X.repeat(reps, 1)
    ts, one = [], []
    for H in hidden[:nopens_rep]:
        W = torch.randn(N_IN, int(H)); b = torch.zeros(int(H)); v = torch.randn(int(H))
        def f():
            with torch.no_grad():
                return torch.tanh(Xq @ W + b) @ v
        def g():
            with torch.no_grad():
                return torch.tanh(X[:1] @ W + b) @ v
        r = []
        for _ in range(5):
            t0 = time.perf_counter(); f(); r.append(time.perf_counter() - t0)
        ts.append(float(np.median(r)) / Xq.shape[0])
        r = []
        for _ in range(50):
            t0 = time.perf_counter(); g(); r.append(time.perf_counter() - t0)
        one.append(float(np.median(r)))
    return dict(per_q=float(np.mean(ts)), single_question=float(np.mean(one)))
