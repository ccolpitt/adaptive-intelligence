"""onenet.py (20261214, agent nohands): ONE ordinary PyTorch module and ONE training loop that meet the rule of no outside hands
(wiki/Formal definitions.md section 0).

THE ARTIFACT (OneNet, a torch.nn.Module; saved and reloaded with torch.save / load_state_dict)
  inputs  : D question neurons and K instruction neurons (the task arrives ONLY as a one-hot vector on the K instruction neurons;
            K is the number of instruction slots the network was built with).
  hidden  : H tanh neurons.  pre_h = W_h . x + b_h  (question) ; a_h = gate_h * tanh(pre_h).
  gates   : gate_h = 1 if s_h > 0 else 0, where s_h = sum_k instr_k * G[k,h] + gb_h. A gate is a connection from an instruction neuron
            to a hidden neuron that MULTIPLIES that neuron's output (exactly 0 or 1 in the forward pass; the gradient passes straight
            through a sigmoid so that learning can open or close it). Nothing outside the module ever sets a gate.
  answer  : nout shared answer neurons, logit_j = sum_h Wo[j,h] a_h + bo_j. Every task uses the same answer neurons.
  answering: forward(x, instr). Under torch.no_grad() the module really skips the hidden neurons whose gate is 0 for every row of
            the batch (it indexes the weight matrices to the open ones), so the saving is a saving in the running code.

THE LEARNER (Learner, one loop, all rules inside it; the environment only supplies a menu of tasks, each (instruction slot,
  questions, answers); the learner itself decides every item below)
  R1 choose the next task: among tasks not yet learned, the one the network already answers best (a test, charged); ties go to the
     task that uses fewer question inputs.
  R2 open a new instruction: when an instruction is met for the first time its gate row is set to open to every existing neuron.
  R3 practise: train on the chosen task plus up to n_old lessons (old tasks that the last test found wrong, worst first).
  R4 test: every test_every steps test the chosen task; old tasks are tested every old_every-th test (charged). A task is learned when
     every question of it is right; the learner moves on only when the chosen task AND every old task are all right.
  R5 grow: if the chosen task is not right and its loss has not fallen by the factor stall over the last check steps, add `grow`
     neurons (new neurons are open for the current instruction only and closed for all others; answer weights start at 0).
  R6 silence cost: for tasks found right, a small penalty on how many neurons their gate row leaves open.
  R7 remove: after a task is learned, any neuron that is closed for every instruction met so far is deleted (free), and the learner
     then re-tests; if some task slipped it is simply the next lesson.
  The ledger adds up multiply-adds by formula (for comparison with earlier findings); time.process_time() measures the real cost.
"""
import time, math, json, sys, os
sys.dont_write_bytecode = True
import numpy as np
import torch
torch.set_num_threads(1)


class OneNet(torch.nn.Module):
    def __init__(self, D, K, nout, H=0, use_gate=True):
        super().__init__()
        self.D, self.K, self.nout, self.use_gate = D, K, nout, use_gate and K > 0
        P = torch.nn.Parameter
        self.W = P(torch.zeros(H, D)); self.b = P(torch.zeros(H))
        self.G = P(torch.zeros(max(K, 1), H)); self.gb = P(-torch.ones(H) if self.use_gate else torch.zeros(H))
        self.Wo = P(torch.zeros(nout, H)); self.bo = P(torch.zeros(nout))

    @property
    def H(self): return self.W.shape[0]

    def gate_pre(self, instr): return instr @ self.G + self.gb

    def forward(self, x, instr=None):
        if not self.use_gate:
            return torch.tanh(x @ self.W.T + self.b) @ self.Wo.T + self.bo
        s = self.gate_pre(instr)
        if torch.is_grad_enabled():
            sg = torch.sigmoid(s); g = (s > 0).float() + sg - sg.detach()          # exactly 0/1 forward, sigmoid slope backward
            return (g * torch.tanh(x @ self.W.T + self.b)) @ self.Wo.T + self.bo
        g = (s > 0)
        on = g.any(0).nonzero().squeeze(1)                                           # neurons open for at least one row: the rest are skipped
        if len(on) == 0: return self.bo.expand(len(x), -1)
        a = torch.tanh(x @ self.W[on].T + self.b[on]) * g[:, on].float()
        return a @ self.Wo[:, on].T + self.bo

    @torch.no_grad()
    def forward_full(self, x, instr):                                                # same answer, nothing skipped (for the timing comparison)
        if not self.use_gate: return self.forward(x, instr)
        g = (self.gate_pre(instr) > 0).float()
        return (g * torch.tanh(x @ self.W.T + self.b)) @ self.Wo.T + self.bo

    # ---- structure changes (called only by the Learner's rules) ----
    @torch.no_grad()
    def add_neurons(self, k, gen, open_slot=None, scale=0.5):
        P = torch.nn.Parameter
        Wn = torch.randn(k, self.D, generator=gen) * scale
        Gn = torch.full((max(self.K, 1), k), -2.0) if self.use_gate else torch.zeros(max(self.K, 1), k)
        gbn = torch.zeros(k) if self.use_gate else torch.zeros(k)
        if self.use_gate:
            Gn[:] = 0.0; gbn[:] = -1.0
            if open_slot is not None: Gn[open_slot] = 2.0                             # open for the current instruction only
        self.W = P(torch.cat([self.W.data, Wn])); self.b = P(torch.cat([self.b.data, torch.zeros(k)]))
        self.G = P(torch.cat([self.G.data, Gn], 1)); self.gb = P(torch.cat([self.gb.data, gbn]))
        self.Wo = P(torch.cat([self.Wo.data, torch.zeros(self.nout, k)], 1))

    @torch.no_grad()
    def keep_neurons(self, keep):
        P = torch.nn.Parameter
        self.W = P(self.W.data[keep]); self.b = P(self.b.data[keep]); self.G = P(self.G.data[:, keep]); self.gb = P(self.gb.data[keep])
        self.Wo = P(self.Wo.data[:, keep])

    @torch.no_grad()
    def open_row(self, slot):
        if self.use_gate: self.G.data[slot] = 2.0                                     # gate row of a new instruction: open to every neuron (gb = -1 -> s = +1)

    def spec(self): return dict(D=self.D, K=self.K, nout=self.nout, H=self.H, use_gate=self.use_gate)

    @staticmethod
    def from_spec(sp):
        net = OneNet(sp["D"], sp["K"], sp["nout"], sp["H"], sp["use_gate"]); return net


def save_artifact(net, path):
    torch.save(dict(spec=net.spec(), state=net.state_dict()), path)


def load_artifact(path):
    d = torch.load(path); net = OneNet.from_spec(d["spec"]); net.load_state_dict(d["state"]); return net


def onehot(slot, K, n):
    z = torch.zeros(n, max(K, 1))
    if K > 0: z[:, slot] = 1
    return z


def bce(o, y): return torch.nn.functional.binary_cross_entropy_with_logits(o, (y > 0).float())


HP = dict(n0=2, lr=0.05, grow=2, check=20, stall=0.9, test_every=10, old_every=3, n_old=2, max_steps=3000, lam=0.0, wd=0.0,
          silent_new=True, remove_idle=True, prune=False, prune_every=1, reuse_open=True, scale=0.5)


class Learner:
    """tasks: list of dict(name, slot, x (q,D), y (q,nout) in +-1, cols (question inputs the task uses))."""

    def __init__(self, tasks, D, K, nout, seed, hp=None, use_gate=True):
        self.hp = dict(HP, **(hp or {})); self.tasks = tasks; self.g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        self.net = OneNet(D, K, nout, 0, use_gate); self.net.add_neurons(self.hp["n0"], self.g, None, self.hp["scale"])
        if self.net.use_gate: self.net.gb.data[:] = 1.0 if self.hp["reuse_open"] else -1.0                                   # the first neurons are open for every instruction
        self.met = set(); self.ledger = dict(train=0.0, test=0.0); self.sec = 0.0; self.log = []
        self.D = D

    # ---- ledger (multiply-adds by formula: training step = 3 x forward, test = forward; nothing skipped, gates cost H) ----
    def C(self): n = self.net; return n.H * (n.D + 1) + n.nout * (n.H + 1) + (n.H if n.use_gate else 0)

    def inst(self, t, n=None): return onehot(t["slot"], self.net.K, len(t["x"]) if n is None else n)

    @torch.no_grad()
    def acc(self, t):
        self.ledger["test"] += self.C() * len(t["x"])
        o = self.net(t["x"], self.inst(t)); return ((o > 0) == (t["y"] > 0)).all(1).float().mean().item()

    def opt(self): self.o = torch.optim.Adam(self.net.parameters(), lr=self.hp["lr"], weight_decay=self.hp["wd"])

    def run(self):
        hp, net = self.hp, self.net; t0 = time.process_time()
        self.opt(); learned = []; acc = {}; steps_total = 0; ok_all = True
        pending = list(self.tasks)
        while pending:
            # R1: choose the next task by itself
            scores = [(-self.acc(t), len(t["cols"])) for t in pending]
            if hp.get("choose") == "small": scores = [(len(t["cols"]), 0) for t in pending]
            t = pending[min(range(len(pending)), key=lambda i: scores[i])]
            if t["slot"] not in self.met and net.use_gate and (hp["reuse_open"] or len(self.met) == 0): net.open_row(t["slot"])      # R2 (reuse_open False: a new instruction starts closed to old neurons)
            self.met.add(t["slot"]); self.opt()
            hist = []; ok = False; s = 0; ntest = 0; lessons = []
            acc = {m["name"]: self.acc(m) for m in learned}
            a_new = self.acc(t)
            if a_new == 1.0 and all(v == 1.0 for v in acc.values()):
                learned.append(t); pending.remove(t); self.log.append(dict(task=t["name"], steps=0, H=net.H, skipped=True)); continue
            for s in range(1, hp["max_steps"] + 1):
                les = lessons[:hp["n_old"]]
                xs = [t["x"]] + [m["x"] for m in les]; ys = [t["y"]] + [m["y"] for m in les]
                ins = [self.inst(t)] + [self.inst(m) for m in les]
                x = torch.cat(xs); y = torch.cat(ys); ii = torch.cat(ins)
                self.o.zero_grad(); out = net(x, ii); loss = bce(out, y)
                if hp["lam"] > 0 and net.use_gate:                                           # R6
                    rows = [t["slot"]] + [m["slot"] for m in learned if acc.get(m["name"]) == 1.0]
                    loss = loss + hp["lam"] * torch.sigmoid(net.G[rows] + net.gb).mean()
                loss.backward(); self.o.step(); steps_total += 1
                self.ledger["train"] += 3 * self.C() * len(x)
                if s % hp["test_every"] == 0:                                                # R4
                    ntest += 1; a_new = self.acc(t)
                    if ntest % hp["old_every"] == 0 or a_new == 1.0:
                        for m in learned: acc[m["name"]] = self.acc(m)
                        if a_new == 1.0 and all(v == 1.0 for v in acc.values()): ok = True; break
                        lessons = sorted([m for m in learned if acc[m["name"]] < 1.0], key=lambda m: acc[m["name"]])
                    with torch.no_grad(): L = bce(net(t["x"], self.inst(t)), t["y"]).item()
                    hist.append(L); w = max(1, hp["check"] // hp["test_every"])
                    if a_new < 1.0 and len(hist) > w and L > hp["stall"] * hist[-1 - w]:      # R5
                        net.add_neurons(hp["grow"], self.g, t["slot"] if hp["silent_new"] else None, hp["scale"])
                        if not hp["silent_new"] and net.use_gate: net.G.data[:, -hp["grow"]:] = 0; net.gb.data[-hp["grow"]:] = 1.0
                        self.opt(); hist = []
            self.log.append(dict(task=t["name"], steps=s, H=net.H, ok=ok))
            if not ok: ok_all = False; break
            learned.append(t); pending.remove(t)
            if hp["remove_idle"] and net.use_gate:                                           # R7
                with torch.no_grad():
                    rows = [m["slot"] for m in learned]; open_any = (net.G[rows] + net.gb > 0).any(0)
                    if not open_any.all() and open_any.any(): net.keep_neurons(open_any.nonzero().squeeze(1)); self.opt()
            if hp["prune"] and (len(learned) % hp["prune_every"] == 0 or not pending): self.prune(learned)
        self.sec = time.process_time() - t0
        with torch.no_grad(): fin = {m["name"]: self.acc_quiet(m) for m in self.tasks}
        return dict(all_ok=ok_all and all(v == 1.0 for v in fin.values()), H=net.H, steps=steps_total, ledger=self.ledger["train"] + self.ledger["test"],
                    ledger_train=self.ledger["train"], ledger_test=self.ledger["test"], seconds=self.sec, final=fin, log=self.log)

    @torch.no_grad()
    def prune(self, learned):
        """R7b: try to delete neurons, weakest first (by size of answer weights); keep a deletion only if every learned task is still
        completely right. Each trial is one subtraction of that neuron's contribution (charged: questions x answer neurons)."""
        net = self.net
        if net.H <= 1: return
        A = []; Y = []
        for m in learned:
            ii = self.inst(m)
            g = (net.gate_pre(ii) > 0).float() if net.use_gate else torch.ones(len(m["x"]), net.H)
            A.append(g * torch.tanh(m["x"] @ net.W.T + net.b)); Y.append(m["y"])
        A = torch.cat(A); Y = torch.cat(Y) > 0
        out = A @ net.Wo.T + net.bo; keep = torch.ones(net.H, dtype=torch.bool)
        for h in torch.argsort(net.Wo.abs().sum(0)).tolist():
            o2 = out - A[:, h:h + 1] * net.Wo[:, h]
            self.ledger["test"] += len(A) * net.nout
            if ((o2 > 0) == Y).all(): out = o2; keep[h] = False
        if not keep.all(): net.keep_neurons(keep.nonzero().squeeze(1)); self.opt()

    @torch.no_grad()
    def acc_quiet(self, t):
        o = self.net(t["x"], self.inst(t)); return ((o > 0) == (t["y"] > 0)).all(1).float().mean().item()


# ---------------------------------------------------------------- answering cost
@torch.no_grad()
def answer_cost(net, t):
    """multiply-adds to answer ONE question of task t with the module's real skipping: gate for each neuron (1), then only open neurons."""
    on = int((net.gate_pre(onehot(t["slot"], net.K, 1)) > 0).sum()) if net.use_gate else net.H
    return (net.H if net.use_gate else 0) + on * (net.D + 1) + net.nout * (on + 1), on


def time_answer(net, t, reps=200, full=False):
    x = t["x"]; ii = onehot(t["slot"], net.K, len(x)); f = net.forward_full if full else net.forward
    with torch.no_grad():
        f(x, ii); t0 = time.perf_counter()
        for _ in range(reps): f(x, ii)
    return (time.perf_counter() - t0) / (reps * len(x))
