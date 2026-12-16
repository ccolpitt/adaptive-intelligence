"""rcop.py = copy of oneprogram/op.py made by agent recheck (20261216) with TWO added knobs in HP: wd (weight decay, Adam L2) and practise_all (every learned task is in every batch). Nothing else changed. Original header follows.
op.py (20261216, agent oneprogram, round twelve): ONE torch.nn.Module and ONE loop that put together the three pieces of round eleven
(quick test of when to share, finding P1; a learner that chooses and practises by its own rules, finding P2; switches set by neurons
from a written instruction, finding P3) under the rule of no outside hands (wiki/Formal definitions.md section 0).

THE NETWORK (class OneProgram)
  inputs   : D question neurons (field i of the question sits in block i; a number is a thermometer code) and K instruction neurons.
             Positions a task does not use are 0. The instruction is the task's written sentence from the task bank (`Spec.doc`), turned into word counts over a word list
             that was fixed from the menu before learning. No task number, no task name reaches the network.
  hidden   : H tanh neurons  a_h = gate_h * tanh(W_h . x + b_h).
  switches : gate_h = 1 if s_h > 0 else 0, with s_h = instruction . G[:, h] + gb_h  (ordinary connections from the instruction neurons).
             G and gb are never changed by gradient. They are changed only by rule SET (below), which is part of the learner's loop.
  outputs  : V shared answer neurons (one per answer word: no, yes, and each whole number any task in the menu can answer).
             logit_j = sum_h Wo[j,h] a_h. The answer is the neuron with the largest logit. No output bias: a neuron with W=0 is a bias.
  answering: forward_answer(x, instruction) really computes only the open neurons (it indexes the weight matrices), so a switched-off
             neuron costs nothing in the running code. It reads the question and the instruction and nothing else.
  buffer   : `seen` = the instructions the network has met (rows). Used only by rule SET, saved with the network.

THE LEARNER (class Learner; one loop; the environment supplies the menu of tasks (instruction, questions, right answers), says when it
  starts a task (the owner's ruling of 15 December) and nothing else)
  R1 CHOOSE : the next task is the unlearned task whose quick test (R2) loss is lowest (ties: fewer questions). (arm `given`: menu order.)
  R2 QUICK TEST : 15 Adam steps of a new answer head on the frozen outputs of every existing neuron (32 questions), judged on 32 others;
              charged. The loss is compared with the loss of the best constant answer (entropy of the answers seen).
  R3 JOIN OR START : if probe loss < thr * constant loss: SHARE: the new instruction opens the existing neurons whose probe head is
              largest (|weight| >= part_frac * the largest) and no others; the old weights then move at lr * lr_shared (do not disturb).
              Otherwise START A GROUP: n0 new neurons open for this instruction only; every existing neuron closed for it.
  SET       : to open or close neuron h for instruction d, add c_h * r to G[:,h], where r is d minus its projection on the span of the
              other instructions met. Then s_h(d) = +1 (open) or -1 (closed) and the switches of every other instruction met are unchanged.
  R4 PRACTISE & TEST : every test_every steps the task is tested; old learned tasks are tested every old_every-th test and when the
              new task is right; the n_old worst slipped old tasks are added to the batch. A task is learned when all its questions are right.
  R5 GROW   : if the task is not right and its loss has not fallen by the factor `stall` over `check` steps, add `grow` neurons open for
              this instruction only (answer weights 0).
  R6 GIVE UP: after max_steps the task is parked (not learned) and the loop moves on.
  R7 REMOVE : neurons closed for every instruction met are deleted (free).
  R8 SQUEEZE (option): after a task is learned, close each of its open neurons (smallest answer weights first) if the task and all old tasks stay right.
The ledger counts multiply-adds by formula (a training step costs 3 x forward over ALL H neurons, since the code computes them; answering
counts only open neurons, since the code skips them) and time.process_time() measures real seconds.
"""
import sys, time, math, re
sys.dont_write_bytecode = True
import numpy as np
import torch
torch.set_num_threads(1)
F = torch.nn.functional
BANKDIR = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/taskbank"
sys.path.insert(0, BANKDIR)
import bank


# ------------------------------------------------------------------------------------------------------------------ the menu
def tokens(doc): return re.findall(r"[a-z]+|\d+|[()+\-*/=]", doc.lower())


def build_menu(names):
    """tasks from the task bank. x: positional thermometer code (field i in block i); y: index of the answer word; d: instruction word counts."""
    specs = [bank.get(n) for n in names]
    nf = max(len(s.fields) for s in specs); bw = max(max(hi - lo for _, lo, hi in s.fields) for s in specs)
    words = sorted({w for s in specs for w in tokens(s.doc)}); widx = {w: i for i, w in enumerate(words)}
    ans = set()
    for s in specs:
        for _, a in s.questions: ans.add("yes" if a is True else "no" if a is False else int(a))
    vocab = sorted([a for a in ans if isinstance(a, int)]); vocab = ["no", "yes"] + vocab
    tasks = []
    for s in specs:
        X = torch.zeros(len(s.questions), nf * bw); y = []                 # positions a task does not use stay 0
        for qi, (ins, a) in enumerate(s.questions):
            for fi, (v, (_, lo, hi)) in enumerate(zip(ins, s.fields)):
                for k in range(hi - lo):
                    X[qi, fi * bw + k] = 1.0 if int(v) > lo + k else -1.0
            y.append(vocab.index("yes" if a is True else "no" if a is False else int(a)))
        d = torch.zeros(len(words))
        for w in tokens(s.doc): d[widx[w]] += 1
        tasks.append(dict(name=s.name, x=X, y=torch.tensor(y), d=d, doc=s.doc, cols=(X.std(0) > 0).nonzero().squeeze(1).tolist()))
    return tasks, nf * bw, len(words), vocab


# ------------------------------------------------------------------------------------------------------------------ the network
class OneProgram(torch.nn.Module):
    def __init__(self, D, K, V, H=0, use_gate=True):
        super().__init__()
        self.D, self.K, self.V, self.use_gate = D, K, V, use_gate
        P = torch.nn.Parameter
        Din = D if use_gate else D + K
        self.W = P(torch.zeros(H, Din)); self.b = P(torch.zeros(H)); self.Wo = P(torch.zeros(V, H))
        self.G = P(torch.zeros(K, H), requires_grad=False); self.gb = P(-torch.ones(H), requires_grad=False)
        self.register_buffer("seen", torch.zeros(0, K))

    @property
    def H(self): return self.W.shape[0]

    def gate(self, d): return ((d @ self.G + self.gb) > 0).float() if self.use_gate else torch.ones(len(d), self.H)

    def inp(self, x, d): return x if self.use_gate else torch.cat([x, d], 1)

    def forward(self, x, d, skip=False):
        """training/batch forward: d is (n,K), one instruction per row. skip=True computes only the neurons open for at least one row."""
        g = self.gate(d)
        if not skip or not self.use_gate: return (g * torch.tanh(self.inp(x, d) @ self.W.T + self.b)) @ self.Wo.T
        on = g.any(0).nonzero().squeeze(1)
        return (g[:, on] * torch.tanh(x @ self.W[on].T + self.b[on])) @ self.Wo[:, on].T

    def n_open_batch(self, d): return int(self.gate(d).any(0).sum())

    @torch.no_grad()
    def forward_answer(self, x, d1):
        """answering one task: d1 is the (K,) instruction. Only open neurons are computed."""
        if not self.use_gate: return self.forward(x, d1.expand(len(x), -1))
        on = ((d1 @ self.G + self.gb) > 0).nonzero().squeeze(1)
        if len(on) == 0: return torch.zeros(len(x), self.V)
        return torch.tanh(x @ self.W[on].T + self.b[on]) @ self.Wo[:, on].T

    def n_open(self, d1): return int(((d1 @ self.G + self.gb) > 0).sum()) if self.use_gate else self.H

    # ---- structure changes: called only by the learner's rules ----
    @torch.no_grad()
    def add_neurons(self, k, gen, scale=0.5):
        P = torch.nn.Parameter; Din = self.W.shape[1]
        self.W = P(torch.cat([self.W.data, torch.randn(k, Din, generator=gen) * scale])); self.b = P(torch.cat([self.b.data, torch.zeros(k)]))
        self.Wo = P(torch.cat([self.Wo.data, torch.zeros(self.V, k)], 1))
        self.G = P(torch.cat([self.G.data, torch.zeros(self.K, k)], 1), requires_grad=False)
        self.gb = P(torch.cat([self.gb.data, -torch.ones(k)]), requires_grad=False)

    @torch.no_grad()
    def keep_neurons(self, keep):
        P = torch.nn.Parameter
        self.W = P(self.W.data[keep]); self.b = P(self.b.data[keep]); self.Wo = P(self.Wo.data[:, keep])
        self.G = P(self.G.data[:, keep], requires_grad=False); self.gb = P(self.gb.data[keep], requires_grad=False)

    @torch.no_grad()
    def meet(self, d):
        for r in self.seen:
            if torch.equal(r, d): return
        self.seen = torch.cat([self.seen, d[None]])

    @torch.no_grad()
    def SET(self, d, open_mask):
        """rule SET: neuron h opens (open_mask[h] True) or closes for instruction d, no other instruction met changes. Returns False if d lies in
        the span of the others (then nothing can be set without changing another instruction)."""
        if not self.use_gate or self.H == 0: return True
        lst = [r for r in self.seen if not torch.equal(r, d)]
        others = torch.stack(lst) if lst else torch.zeros(0, self.K)
        r = d.clone()
        if len(others):
            Q, _ = torch.linalg.qr(others.T)                                    # orthonormal basis of the span of the others
            r = d - Q @ (Q.T @ d)
        n2 = float(r @ r)
        if n2 < 1e-8: return False
        s = d @ self.G + self.gb; target = torch.where(open_mask, torch.ones_like(s), -torch.ones_like(s))
        change = ((s > 0) != open_mask)
        c = torch.where(change, (target - s) / n2, torch.zeros_like(s))
        self.G += torch.outer(r, c); return True

    def spec(self): return dict(D=self.D, K=self.K, V=self.V, H=self.H, use_gate=self.use_gate, nseen=len(self.seen))

    @staticmethod
    def from_spec(sp):
        n = OneProgram(sp["D"], sp["K"], sp["V"], sp["H"], sp["use_gate"]); n.seen = torch.zeros(sp["nseen"], sp["K"]); return n


def save_artifact(net, path): torch.save(dict(spec=net.spec(), state=net.state_dict()), path)


def load_artifact(path):
    d = torch.load(path); n = OneProgram.from_spec(d["spec"]); n.load_state_dict(d["state"]); return n


# ------------------------------------------------------------------------------------------------------------------ the learner
HP = dict(n0=4, lr=0.05, grow=2, check=20, stall=0.9, test_every=10, old_every=3, n_old=2, max_steps=3000, lr_shared=0.3, thr=0.5,
          probe_steps=15, probe_q=32, part_frac=0.25, scale=0.5, order="self", share="test", squeeze=False, hmax=400, train_skip=False, old_check=True, wd=0.0, practise_all=False)


class Learner:
    """tasks: menu. arm knobs in hp: order self|given; share test|always|never; n_old 0 = no practice; use_gate False = no switches."""

    def __init__(self, tasks, D, K, V, seed, hp=None, use_gate=True):
        self.hp = dict(HP, **(hp or {})); self.tasks = tasks; self.g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed + 7)
        self.net = OneProgram(D, K, V, 0, use_gate); self.D, self.K, self.V = D, K, V
        self.led = dict(train=0.0, test=0.0, probe=0.0, squeeze=0.0, gate=0.0); self.expo = {}; self.expo_all = 0; self.log = []; self.gate_fail = 0

    # --- compute by formula: per question forward over all H neurons (what the code does for a batch) / over open neurons (answering)
    def Cfull(self): n = self.net; return n.H * (n.W.shape[1] + 1) + n.V * (n.H + 1)

    def Copen(self, t):
        n = self.net; o = n.n_open(t["d"]); return o * (n.D + 1) + n.V * (o + 1)

    def Cbatch(self, ds):
        n = self.net; o = n.n_open_batch(ds); return o * (n.D + 1) + n.V * (o + 1)

    def gate_cost(self): return (self.K * self.net.H) if self.net.use_gate else 0

    @torch.no_grad()
    def right(self, t, charge=True):
        if charge: self.led["test"] += self.Copen(t) * len(t["x"]) + self.gate_cost()
        return (self.net.forward_answer(t["x"], t["d"]).argmax(1) == t["y"]).float().mean().item()

    def fresh_opt(self): self.o = torch.optim.Adam([p for p in self.net.parameters() if p.requires_grad], lr=self.hp["lr"], weight_decay=self.hp["wd"])

    def step(self, nold):
        """Adam step; neurons that existed before the task move at lr_shared of the step (do not disturb)."""
        f = self.hp["lr_shared"]
        if nold > 0 and f < 1.0:
            n = self.net; old = [(p, p.data.clone()) for p in (n.W, n.b, n.Wo)]
            self.o.step()
            with torch.no_grad():
                n.W.data[:nold] = old[0][1][:nold] + f * (n.W.data[:nold] - old[0][1][:nold]); n.b.data[:nold] = old[1][1][:nold] + f * (n.b.data[:nold] - old[1][1][:nold])
                n.Wo.data[:, :nold] = old[2][1][:, :nold] + f * (n.Wo.data[:, :nold] - old[2][1][:, :nold])
        else: self.o.step()

    # --- R2: quick test
    def quick_test(self, t):
        n = self.net; hp = self.hp
        if n.H == 0: return math.inf, None, None
        q = len(t["x"]); perm = torch.tensor(self.rng.permutation(q)); k = min(hp["probe_q"], q)
        fit, judge = perm[:k], (perm[k:2 * k] if q >= 2 * k else perm[:k])
        with torch.no_grad():
            Af = torch.tanh(n.inp(t["x"][fit], t["d"].expand(len(fit), -1)) @ n.W.T + n.b); Aj = Af if q < 2 * k else torch.tanh(n.inp(t["x"][judge], t["d"].expand(len(judge), -1)) @ n.W.T + n.b)
        self.led["probe"] += n.H * (n.W.shape[1] + 1) * (len(fit) + (len(judge) if q >= 2 * k else 0))
        Wp = torch.zeros(n.V, n.H, requires_grad=True); o = torch.optim.Adam([Wp], lr=0.1)
        for _ in range(hp["probe_steps"]):
            o.zero_grad(); F.cross_entropy(Af @ Wp.T, t["y"][fit]).backward(); o.step(); self.led["probe"] += 3 * n.V * n.H * len(fit)
        with torch.no_grad():
            L = F.cross_entropy(Aj @ Wp.T, t["y"][judge]).item(); self.led["probe"] += n.V * n.H * len(judge)
            p = torch.bincount(t["y"][fit], minlength=n.V).float() / len(fit); L0 = float(-(p[p > 0] * p[p > 0].log()).sum())
        return L, L0, Wp.detach()

    def run(self):
        hp, net = self.hp, self.net; t0 = time.process_time(); pending = list(self.tasks); learned = []; parked = []
        while pending:
            # R1 + R2
            probes = {}
            if hp["order"] == "self" and net.H > 0 and hp["share"] == "test":
                for t in pending: probes[t["name"]] = self.quick_test(t)
                t = min(pending, key=lambda u: (probes[u["name"]][0], len(u["x"])))
            else: t = pending[0]
            if t["name"] not in probes and hp["share"] == "test": probes[t["name"]] = self.quick_test(t)
            nold = net.H; net.meet(t["d"])
            # R3
            share = False
            if net.H > 0 and hp["share"] == "always": share = True
            elif net.H > 0 and hp["share"] == "test":
                L, L0, Wp = probes[t["name"]]
                share = L < hp["thr"] * L0
            if share:
                if hp["share"] == "test":
                    nrm = Wp.abs().sum(0); mask = nrm >= hp["part_frac"] * nrm.max()
                else: mask = torch.ones(net.H, dtype=torch.bool)
                ok_set = net.SET(t["d"], mask)
            else:
                ok_set = net.SET(t["d"], torch.zeros(net.H, dtype=torch.bool)) if net.H else True
                k0 = net.H; net.add_neurons(hp["n0"], self.g, hp["scale"]); m = torch.zeros(net.H, dtype=torch.bool); m[k0:] = True
                ok_set = net.SET(t["d"], m) and ok_set; nold = k0
            if not ok_set: self.gate_fail += 1
            self.led["gate"] += self.gate_cost()
            self.fresh_opt()
            a_new = self.right(t); acc = {m["name"]: self.right(m) for m in learned}
            rec = dict(task=t["name"], shared=bool(share), steps=0, ok=False, H0=net.H)
            if t["name"] in probes and probes[t["name"]][1] is not None: rec.update(probe_loss=probes[t["name"]][0], const_loss=probes[t["name"]][1])
            if a_new == 1.0 and all(v == 1.0 for v in acc.values()):
                rec.update(ok=True, skipped=True); self.log.append(rec); learned.append(t); pending.remove(t); self.expo[t["name"]] = 0; continue
            hist = []; lessons = []; ok = False; s = 0; ntest = 0; self.expo[t["name"]] = 0; slips = 0
            for s in range(1, hp["max_steps"] + 1):
                les = list(learned) if hp["practise_all"] else lessons[:hp["n_old"]]
                xs = [t["x"]] + [m["x"] for m in les]; ys = [t["y"]] + [m["y"] for m in les]
                ds = torch.cat([t["d"].expand(len(t["x"]), -1)] + [m["d"].expand(len(m["x"]), -1) for m in les])
                x = torch.cat(xs); y = torch.cat(ys)
                sk = hp["train_skip"]
                self.o.zero_grad(); loss = F.cross_entropy(net(x, ds, sk), y); loss.backward(); self.step(nold)
                self.led["train"] += 3 * (self.Cbatch(ds) if sk else self.Cfull()) * len(x) + self.gate_cost() * (1 + len(les)); self.expo[t["name"]] += 1; self.expo_all += len(x)
                if s % hp["test_every"] == 0:
                    ntest += 1; a_new = self.right(t)
                    if ntest % hp["old_every"] == 0 or a_new == 1.0:
                        for m in learned: acc[m["name"]] = self.right(m)
                        slips += sum(v < 1.0 for v in acc.values())
                        if a_new == 1.0 and (not hp["old_check"] or all(v == 1.0 for v in acc.values())): ok = True; break
                        lessons = sorted([m for m in learned if acc[m["name"]] < 1.0], key=lambda m: acc[m["name"]]) if hp["n_old"] > 0 else []
                    with torch.no_grad(): L = F.cross_entropy(net(x, ds, sk), y).item()                  # loss on the batch: the task and the slipped tasks being practised
                    self.led["test"] += (self.Cbatch(ds) if sk else self.Cfull()) * len(x)
                    hist.append(L); w = max(1, hp["check"] // hp["test_every"])
                    if len(hist) > w and L > hp["stall"] * hist[-1 - w] and net.H < hp["hmax"]:       # R5
                        k0 = net.H; net.add_neurons(hp["grow"], self.g, hp["scale"]); m_ = (t["d"] @ net.G + net.gb) > 0; m_[k0:] = True
                        if not net.SET(t["d"], m_): self.gate_fail += 1
                        self.fresh_opt(); hist = []
            rec.update(steps=s, ok=ok, H=net.H, slips=slips, open=net.n_open(t["d"])); self.log.append(rec)
            if not ok: parked.append(t); pending.remove(t); continue                                               # R6
            learned.append(t); pending.remove(t)
            if hp["squeeze"] and net.use_gate: self.squeeze(t, learned)
            if net.use_gate and len(net.seen):                                                                    # R7
                with torch.no_grad():
                    anyopen = ((net.seen @ net.G + net.gb) > 0).any(0)
                    if not anyopen.all(): net.keep_neurons(anyopen.nonzero().squeeze(1)); self.fresh_opt()
        self.sec = time.process_time() - t0
        fin = {m["name"]: self.right(m, charge=False) for m in self.tasks}
        return dict(all_ok=bool(len(parked) == 0 and all(v == 1.0 for v in fin.values())), n_right=sum(v == 1.0 for v in fin.values()), H=net.H, final=fin,
                    parked=[p["name"] for p in parked], seconds=self.sec, ledger=dict(self.led), ledger_total=sum(self.led.values()),
                    expo=dict(self.expo), expo_all=self.expo_all, log=self.log, gate_fail=self.gate_fail)

    @torch.no_grad()
    def squeeze(self, t, learned):
        """R8: close open neurons of t, smallest answer weights first, keep a closure only if every learned task is still fully right."""
        net = self.net; d = t["d"]
        for h in torch.argsort(net.Wo.abs().sum(0)).tolist():
            if not bool((d @ net.G[:, h] + net.gb[h]) > 0): continue
            save = net.G[:, h].clone()
            m = ((d @ net.G + net.gb) > 0).clone(); m[h] = False
            if not net.SET(d, m): continue
            self.led["squeeze"] += sum(self.Copen(u) * len(u["x"]) for u in learned)
            if not all(self.right(u, charge=False) == 1.0 for u in learned): net.G[:, h] = save


def answer_cost(learner, t): return learner.Copen(t) + learner.gate_cost() / max(1, len(t["x"]))   # per question; the switches are set once per task
