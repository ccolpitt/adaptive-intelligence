"""emb.py (20261216, agent embeddings, round thirteen): ONE network with learned vectors (embeddings) for every input symbol, every word of the
written instruction and, optionally, every answer; taught a curriculum of task-bank tasks, simple first.

THE NETWORK (class EmbNet)
  symbol table  S symbols, each a vector of d numbers: 'true','false' (bit inputs of logic tasks), 'on','off' (switch inputs of counting
                tasks), 'n<v>' (a whole number v, input or answer).  One table for all tasks and all slots.
  word table    one vector of d numbers per word (or sign) of the instruction sentence (bank Spec.doc). The instruction vector z is the mean of
                its word vectors. No task number or name reaches the network.
  input         question = NF slots; slot i holds the vector of the symbol in field i of the question (zero if the task has no field i).
                hidden neuron h: a_h = tanh( sum_slots Wx[h,slot] . vec(slot) + Wz[h] . z + b_h ).
  answer        untied : logit_j = Wo[j] . a                  (one free answer neuron per answer value)
                tied   : logit_j = (Wp a) . vec(answer symbol j)  (the answer value's vector is the SAME vector as the input symbol of that value)
  growth        R5 (stall): add GROW hidden neurons. Arm 'grow_d' also adds one entry to every vector (so d -> d+1; new entries small, the
                weights that read them start at 0, so the function does not change at that moment), on every second stall, until d = DMAX.
THE LEARNER (one loop): the next task is taken in the given simple-first order; the network is trained on the task's shown questions together
  with up to N_OLD earlier tasks that were found to have slipped (R4), tests every TEST_EVERY steps, a task is learned when every shown question of
  it is right and every earlier task is still right. A task not learned after MAX_STEPS is parked.
Exposures to learn a task = number of training steps spent on it (each step shows each shown question of the task once).
"""
import sys, time, math, re, copy
sys.dont_write_bytecode = True
import numpy as np
import torch
torch.set_num_threads(1)
F = torch.nn.functional
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/taskbank")
import bank

BIT_SKILLS = {"Logic on true-or-false inputs": ("true", "false"), "Logic on more inputs": ("true", "false"), "Counting switches": ("on", "off")}


def tokens(doc): return re.findall(r"[a-z]+|\d+|[()+\-*/=]", doc.lower())


def build_menu(names, seed, hold_frac=0.3, hold_min_q=24):
    """tasks with symbol indices. Tasks with at least hold_min_q questions show only (1-hold_frac) of them; the rest are held back (fixed per seed+task)."""
    specs = [bank.get(n) for n in names]
    nf = max(len(s.fields) for s in specs)
    syms = ["true", "false", "on", "off"]
    nums = set()
    for s in specs:
        for _, lo, hi in s.fields:
            if s.skill not in BIT_SKILLS: nums |= set(range(lo, hi + 1))
        for _, a in s.questions:
            if not isinstance(a, bool): nums.add(int(a))
    syms += ["n%d" % v for v in sorted(nums)]
    sidx = {s: i for i, s in enumerate(syms)}
    words = sorted({w for s in specs for w in tokens(s.doc)}); widx = {w: i for i, w in enumerate(words)}
    tasks = []
    for s in specs:
        bits = BIT_SKILLS.get(s.skill)
        X = torch.full((len(s.questions), nf), -1, dtype=torch.long); asym = []
        for qi, (ins, a) in enumerate(s.questions):
            for fi, v in enumerate(ins):
                X[qi, fi] = sidx[(bits[0] if v == 1 else bits[1]) if bits else "n%d" % v]
            asym.append(sidx[("true" if a else "false") if isinstance(a, bool) else "n%d" % int(a)])
        asym = torch.tensor(asym); classes = sorted(set(asym.tolist())); y = torch.tensor([classes.index(a) for a in asym.tolist()])
        wid = torch.tensor([widx[w] for w in tokens(s.doc)])
        q = len(s.questions); rng = np.random.default_rng(seed * 1000 + sum(map(ord, s.name)))
        perm = rng.permutation(q)
        if q >= hold_min_q: ntr = int(round(q * (1 - hold_frac))); tr, ho = perm[:ntr], perm[ntr:]
        else: tr, ho = perm, perm[:0]
        tasks.append(dict(name=s.name, skill=s.skill, x=X[tr], y=y[tr], xh=X[ho], yh=y[ho], wid=wid, doc=s.doc, classes=classes, ansym=torch.tensor(classes),
                          nq=q, ntr=len(tr), words=set(tokens(s.doc)), insyms=set(X[X >= 0].tolist())))
    return tasks, dict(NF=nf, S=len(syms), W=len(words), syms=syms, words=words, sidx=sidx, widx=widx, Vmax=max(len(t["classes"]) for t in tasks))


# --------------------------------------------------------------------------------------------------------------------------- network
class EmbNet(torch.nn.Module):
    def __init__(self, info, d, H, tied=False, use_instr=True, train_emb=True, gen=None):
        super().__init__()
        P = torch.nn.Parameter; self.info = info; self.tied = tied; self.use_instr = use_instr
        S, W, NF = info["S"], info["W"], info["NF"]; self.NF = NF; self.d = d
        self.E = P(torch.randn(S, d, generator=gen) * 0.5, requires_grad=train_emb); self.Ew = P(torch.randn(W, d, generator=gen) * 0.5, requires_grad=train_emb)
        self.Wx = P(torch.randn(H, NF, d, generator=gen) * 0.5 / math.sqrt(max(1, NF * d) / 4)); self.Wz = P(torch.randn(H, d, generator=gen) * 0.5 / math.sqrt(d))
        self.b = P(torch.zeros(H))
        if tied: self.Wp = P(torch.zeros(d, H))
        else: self.Wo = P(torch.zeros(len(info["syms"]), H))                    # one answer neuron per symbol that can be an answer (unused ones get no gradient)
    @property
    def H(self): return self.b.shape[0]

    def zvec(self, wid):
        return self.Ew[wid].mean(0) if self.use_instr else torch.zeros(self.d)

    def forward(self, x, z, asym):
        """x (n,NF) symbol indices (-1 = none); z (n,d) instruction vectors; asym (V,) answer symbol of each class (rows of the output)."""
        mask = (x >= 0).float().unsqueeze(2); v = self.E[x.clamp(min=0)] * mask
        pre = torch.einsum("nsd,hsd->nh", v, self.Wx) + z @ self.Wz.T + self.b; a = torch.tanh(pre)
        if self.tied: return (a @ self.Wp.T) @ self.E[asym].T
        return a @ self.Wo[asym].T

    def grow_neurons(self, k, gen, scale=0.5):
        P = torch.nn.Parameter; NF, d = self.NF, self.d
        self.Wx = P(torch.cat([self.Wx.data, torch.randn(k, NF, d, generator=gen) * 0.5 / math.sqrt(max(1, NF * d) / 4)])); self.Wz = P(torch.cat([self.Wz.data, torch.randn(k, d, generator=gen) * 0.5 / math.sqrt(d)]))
        self.b = P(torch.cat([self.b.data, torch.zeros(k)]))
        if self.tied: self.Wp = P(torch.cat([self.Wp.data, torch.zeros(d, k)], 1))
        else: self.Wo = P(torch.cat([self.Wo.data, torch.zeros(self.Wo.shape[0], k)], 1))

    def grow_dim(self, gen):
        P = torch.nn.Parameter; H = self.H; rg = self.E.requires_grad
        self.E = P(torch.cat([self.E.data, torch.randn(self.E.shape[0], 1, generator=gen) * 0.1], 1), requires_grad=rg)
        self.Ew = P(torch.cat([self.Ew.data, torch.randn(self.Ew.shape[0], 1, generator=gen) * 0.1], 1), requires_grad=rg)
        self.Wx = P(torch.cat([self.Wx.data, torch.zeros(H, self.NF, 1)], 2)); self.Wz = P(torch.cat([self.Wz.data, torch.zeros(H, 1)], 1))
        if self.tied: self.Wp = P(torch.cat([self.Wp.data, torch.zeros(1, H)], 0))
        self.d += 1

    def n_params(self): return sum(p.numel() for p in self.parameters())

    def flops(self, nrows):          # multiply-adds for the forward pass of nrows questions (embedding lookups cost nothing)
        H, NF, d = self.H, self.NF, self.d
        return nrows * (H * (NF * d + d) + (H * d + 0 if self.tied else 0) + (H * self.info["Vmax"]))


HP = dict(d0=8, H0=8, grow_h=4, lr=0.03, check=20, stall=0.9, test_every=5, n_old=4, max_steps=1500, hmax=256, dmax=8, grow_d=False, tied=False,
          train_emb=True, use_instr=True, wd_emb=0.0, pull=0.0, rehearse=True)


def right(net, t, held=False):
    with torch.no_grad():
        x, y = (t["xh"], t["yh"]) if held else (t["x"], t["y"])
        if len(x) == 0: return float("nan")
        z = net.zvec(t["wid"]).expand(len(x), -1)
        return (net(x, z, t["ansym"]).argmax(1) == y).float().mean().item()


class Learner:
    def __init__(self, tasks, info, seed, hp=None):
        self.hp = dict(HP, **(hp or {})); hp = self.hp; self.tasks = tasks; self.info = info
        self.g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
        self.net = EmbNet(info, hp["d0"], hp["H0"], hp["tied"], hp["use_instr"], hp["train_emb"], self.g)
        self.led = dict(train=0.0, test=0.0); self.expo = {}; self.expo_all = 0; self.log = []; self.learned = []; self.stalls = 0; self.trace = []

    def opt(self):
        ps = [p for p in self.net.parameters() if p.requires_grad]
        self.o = torch.optim.Adam(ps, lr=self.hp["lr"])

    def batch(self, ts):
        net = self.net; xs, ys, zs, rows = [], [], [], []
        # one forward per task (answer rows differ per task), concatenated loss
        return ts

    def loss(self, ts):
        net = self.net; tot = 0.0; n = 0
        for t in ts:
            z = net.zvec(t["wid"]).expand(len(t["x"]), -1)
            tot = tot + F.cross_entropy(net(t["x"], z, t["ansym"]), t["y"], reduction="sum"); n += len(t["x"])
        l = tot / n
        hp = self.hp
        if hp["wd_emb"] > 0: l = l + hp["wd_emb"] * (net.E.pow(2).mean() + net.Ew.pow(2).mean())
        if hp["pull"] > 0:     # OUTSIDE HAND (declared): neighbouring whole numbers are pulled together, n(v) and n(v+1)
            idx = [self.info["sidx"]["n%d" % v] for v in range(0, 12) if "n%d" % v in self.info["sidx"] and "n%d" % (v + 1) in self.info["sidx"]]
            a = net.E[idx]; b = net.E[[i + 1 for i in idx]]; l = l + hp["pull"] * (a - b).pow(2).sum(1).mean()
        return l, n

    def learn(self, t):
        hp, net = self.hp, self.net
        self.opt(); lessons = []; ok = False; hist = []; s = 0; ntest = 0; slips = 0; self.expo[t["name"]] = 0; stalled_since_reset = 0
        for s in range(1, hp["max_steps"] + 1):
            ts = [t] + lessons[:hp["n_old"]]
            self.o.zero_grad(); l, n = self.loss(ts); l.backward(); self.o.step()
            self.led["train"] += 3 * net.flops(n); self.expo[t["name"]] += 1; self.expo_all += n
            if s % hp["test_every"] == 0:
                a_new = right(net, t)
                if a_new == 1.0:
                    acc = {m["name"]: right(net, m) for m in self.learned}; slips += sum(v < 1.0 for v in acc.values())
                    self.led["test"] += net.flops(sum(len(m["x"]) for m in self.learned) + len(t["x"]))
                    if all(v == 1.0 for v in acc.values()): ok = True; break
                    lessons = sorted([m for m in self.learned if acc[m["name"]] < 1.0], key=lambda m: acc[m["name"]]) if hp["rehearse"] else []
                    # (with rehearse False the loop continues on the new task only)
                with torch.no_grad(): L = float(self.loss(ts)[0])
                hist.append(L); w = max(1, hp["check"] // hp["test_every"])
                if len(hist) > w and L > hp["stall"] * hist[-1 - w] and net.H < hp["hmax"]:
                    self.stalls += 1
                    if hp["grow_d"] and self.stalls % 2 == 0 and net.d < hp["dmax"]: net.grow_dim(self.g)
                    else: net.grow_neurons(hp["grow_h"], self.g)
                    self.opt(); hist = []
        rec = dict(task=t["name"], steps=s, ok=ok, H=net.H, d=net.d, slips=slips, held=right(net, t, True)); self.log.append(rec)
        if ok: self.learned.append(t)
        return ok

    def run(self, record_every=None):
        t0 = time.process_time(); parked = []
        for k, t in enumerate(self.tasks):
            if not self.learn(t): parked.append(t["name"])
            if record_every and (k + 1) % record_every == 0: self.trace.append((k + 1, structure(self.net, self.info, self.tasks)))
        self.sec = time.process_time() - t0
        fin = {m["name"]: right(self.net, m) for m in self.tasks}; held = {m["name"]: right(self.net, m, True) for m in self.tasks}
        return dict(all_ok=len(parked) == 0 and all(v == 1.0 for v in fin.values()), n_right=sum(v == 1.0 for v in fin.values()), parked=parked, H=self.net.H, d=self.net.d,
                    params=self.net.n_params(), expo=dict(self.expo), expo_all=self.expo_all, ledger=dict(self.led), ledger_total=sum(self.led.values()), seconds=self.sec,
                    final=fin, held=held, log=self.log)


# --------------------------------------------------------------------------------------------------------------------------- measures of the space
def rank(a):
    a = np.asarray(a, float); o = a.argsort(kind="stable"); r = np.empty(len(a)); r[o] = np.arange(len(a))
    for v in np.unique(a):
        m = a == v; r[m] = r[m].mean()
    return r


def spearman(a, b):
    if len(a) < 3: return float("nan")
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0: return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def number_order(E, syms, numeric=None):
    """ORDER SCORE: rank correlation (-1..1) between |i-j| and the distance between the vectors of the whole-number symbols n_i, n_j, over all pairs.
    1 = vectors lie in order of value (far values far apart); 0 = unrelated. Known cases: thermometer vectors score ~1, random vectors ~0."""
    ids = [(int(s[1:]), i) for i, s in enumerate(syms) if s.startswith("n") and (numeric is None or int(s[1:]) in numeric)]
    E = np.asarray(E); dv, dr = [], []
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            dv.append(np.linalg.norm(E[ids[a][1]] - E[ids[b][1]])); dr.append(abs(ids[a][0] - ids[b][0]))
    return spearman(dr, dv)


def cos(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def pair_percentile(E, i, j, pool=None):
    """PAIR PERCENTILE: of all pairs of vectors in the pool (default: all rows of E), the share whose cosine is LOWER than the cosine of the pair (i, j).
    0.5 = no more alike than a typical pair; near 1 = one of the most alike pairs. Known cases: a pair made to be copies scores ~1, random pairs ~0.5."""
    E = np.asarray(E); pool = list(range(len(E))) if pool is None else pool
    n = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12); c = n @ n.T; vals = [c[a, b] for ai, a in enumerate(pool) for b in pool[ai + 1:]]
    return float((np.array(vals) < c[i, j]).mean())


KNOWN_SYMBOL_PAIRS = [("true", "on"), ("false", "off")]            # a yes and an on mean the same thing as input; a no and an off too
KNOWN_WORD_PAIRS = [("and", "or"), ("bigger", "smaller"), ("before", "after"), ("true", "false"), ("odd", "even")]


def structure(net, info, tasks):
    """input side: vectors of the symbols (E). output side: for the untied network the answer neuron's weights (rows of Wo), for the tied one E itself."""
    E = net.E.detach().numpy(); Ew = net.Ew.detach().numpy(); out = {}
    insy = sorted({s for t in tasks for s in t["insyms"]}); innum = {int(info["syms"][s][1:]) for s in insy if info["syms"][s].startswith("n")}
    ansy = sorted({int(a) for t in tasks for a in t["classes"]}); annum = {int(info["syms"][s][1:]) for s in ansy if info["syms"][s].startswith("n")}
    out["order_in"] = number_order(E, info["syms"], innum)               # whole numbers that occur as inputs (0..7)
    O = E if net.tied else net.Wo.detach().numpy()
    out["order_out"] = number_order(O, info["syms"], annum)              # whole numbers that occur as answers (-6..12)
    sy, wi = info["sidx"], info["widx"]
    out["sym_pairs"] = {a + "~" + b: pair_percentile(E, sy[a], sy[b], insy) for a, b in KNOWN_SYMBOL_PAIRS}
    out["sym_controls"] = {a + "~" + b: pair_percentile(E, sy[a], sy[b], insy) for a, b in [("true", "off"), ("false", "on")]}
    out["word_pairs"] = {a + "~" + b: pair_percentile(Ew, wi[a], wi[b]) for a, b in KNOWN_WORD_PAIRS if a in wi and b in wi}
    out["d"] = net.d
    return out


def instr_vectors(net, tasks): return {t["name"]: net.zvec(t["wid"]).detach().numpy() for t in tasks}
