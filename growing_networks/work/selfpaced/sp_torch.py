"""sp_torch.py: the self-paced learner (sp_grow settings: rules a, b, c, d, give-up) written again from the rule text as an ordinary PyTorch
program (nn.Parameter, autograd, torch.optim.Adam), as the owner's rule of no outside hands asks. Not a copy of sp.py's code: same rules,
same ledger, different random numbers. Usage: sp_torch.py <out.json> <seeds comma>"""
import sys, json, time
sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
import sp as SP            # only for the task data (the 16 ladder tasks)

LPW, EPS, TAU, WIN, DROP, GROW, HMAX, PARK_N, PARK_DROP, LR = 4, 0.1, 25, 30, 0.05, 4, 160, 3, 0.2, 0.02


class Shared(torch.nn.Module):
    def __init__(self, tasks, H, g):
        super().__init__()
        self.names = list(tasks); self.X = {}; self.Y = {}; self.m = {}
        for t, (X, Y, m) in tasks.items():
            self.X[t] = torch.tensor(X); self.Y[t] = torch.tensor(Y); self.m[t] = torch.tensor(m, dtype=torch.float64)[:, None]
        nin = self.X[self.names[0]].shape[1]
        self.W = torch.nn.Parameter(torch.randn(nin, H, generator=g) * 0.5); self.b = torch.nn.Parameter(torch.zeros(H))
        self.V = dict({t: torch.nn.Parameter(torch.randn(H, self.Y[t].shape[1], generator=g) * 0.1) for t in self.names})
        self.U = dict({t: torch.nn.Parameter(torch.randn(nin, self.Y[t].shape[1], generator=g) * 0.1 * self.m[t]) for t in self.names})
        self.c = dict({t: torch.nn.Parameter(torch.zeros(self.Y[t].shape[1])) for t in self.names})
        self.nin = nin; self.H = H; self.g = g

    def plist(self):
        return [self.W, self.b] + [p for d in (self.V, self.U, self.c) for p in d.values()]

    def out(self, t):
        X = self.X[t]
        h = torch.tanh(X @ self.W + self.b)
        return h @ self.V[t] + X @ (self.U[t] * self.m[t]) + self.c[t]

    def cost(self, t):                       # multiply-adds of one forward pass of task t (same formula as sp.py)
        q, O, a = len(self.X[t]), self.Y[t].shape[1], int(self.m[t].sum())
        return q * (a * self.H + self.H * O + a * O)

    def wrong(self, t, o=None):
        o = self.out(t) if o is None else o
        return int((((o > 0) != (self.Y[t] > 0)).any(1)).sum())

    def grow(self, k):
        with torch.no_grad():
            self.W = torch.nn.Parameter(torch.cat([self.W.detach(), torch.randn(self.nin, k, generator=self.g) * 0.5], 1))
            self.b = torch.nn.Parameter(torch.cat([self.b.detach(), torch.zeros(k)]))
            for t in self.names:
                self.V[t] = torch.nn.Parameter(torch.cat([self.V[t].detach(), torch.zeros(k, self.Y[t].shape[1])]))
        self.H += k


def run(tasks, seed, H0=8, cap=30000):
    g = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed + 55)
    net = Shared(tasks, H0, g); names = net.names
    opt = torch.optim.Adam(net.plist(), lr=LR); work = 0.0
    believed = {t: False for t in names}; hist = {t: [] for t in names}; last = {t: np.inf for t in names}; parked = set(); ever = []
    focus_n = {}; focus_l0 = {}; recent = []; Sbuf = []; last_growth = 0; step = 0; next_test = TAU; slips = 0; ngrow = 0
    while step < cap:
        open_ = [t for t in names if not believed[t] and t not in parked]
        if not open_:
            bad = []
            for t in names:
                if t in parked: continue
                work += net.cost(t)
                with torch.no_grad():
                    if net.wrong(t) > 0: bad.append(t)
            for t in bad: slips += 1; believed[t] = False; hist[t] = []; last[t] = np.inf
            if not bad: break
            continue
        if rng.random() < EPS: t = open_[rng.integers(len(open_))]
        else:
            sc = {u: (np.inf if len(hist[u]) < 2 * LPW else float(np.mean(hist[u][-2 * LPW:-LPW]) - np.mean(hist[u][-LPW:]))) for u in open_}
            mx = max(sc.values())
            if mx <= 0: t = open_[rng.integers(len(open_))]
            else:
                cand = [u for u in open_ if sc[u] == mx]; t = cand[rng.integers(len(cand))]
        o = net.out(t); w = net.wrong(t, o.detach()); loss = torch.nn.functional.softplus(-net.Y[t] * o).sum() / len(o)
        step += 1
        if w == 0: work += net.cost(t)
        else:
            work += 3 * net.cost(t); opt.zero_grad(); loss.backward(); opt.step()
        l = float(loss.detach()); hist[t].append(l); hist[t] = hist[t][-2 * LPW:]; last[t] = l; recent = (recent + [t])[-WIN:]
        if w == 0:
            believed[t] = True
            if t not in ever: ever.append(t)
        S = sum(last[u] for u in names if not believed[u] and u not in parked and np.isfinite(last[u]))
        allseen = all(np.isfinite(last[u]) for u in names if not believed[u] and u not in parked)
        Sbuf = (Sbuf + [S if allseen else np.nan])[-WIN - 1:]
        if allseen and len(Sbuf) > WIN and step - last_growth >= WIN and not np.isnan(Sbuf[0]) and Sbuf[0] > 0 and S > (1 - DROP) * Sbuf[0] and net.H < HMAX:
            foc = max(set(recent), key=recent.count); net.grow(GROW); last_growth = step; Sbuf = []; ngrow += 1
            opt = torch.optim.Adam(net.plist(), lr=LR)      # simplification: all optimiser state restarts at growth
            focus_n[foc] = focus_n.get(foc, 0) + 1; focus_l0.setdefault(foc, last[foc])
            if focus_n[foc] >= PARK_N and last[foc] > (1 - PARK_DROP) * focus_l0[foc]: parked.add(foc)
        if step >= next_test:
            for u in names:
                if believed[u] and u not in parked:
                    work += net.cost(u)
                    with torch.no_grad():
                        if net.wrong(u) > 0: slips += 1; believed[u] = False; hist[u] = []; last[u] = np.inf
            next_test = step + TAU
    with torch.no_grad(): truth = {t: net.wrong(t) == 0 for t in names}
    return dict(seed=seed, solved=bool(all(truth[t] for t in names if t not in parked) and step < cap), steps=step, work=work, slips=slips, H_end=net.H, n_growths=ngrow, parked=sorted(parked), order=ever)


if __name__ == "__main__":
    out = Path(sys.argv[1]); seeds = [int(s) for s in sys.argv[2].split(",")]
    rows = json.loads(out.read_text()) if out.exists() else {}
    T = SP.ladder_tasks()
    for s in seeds:
        if str(s) in rows: continue
        t0 = time.time(); r = run(T, s); r["secs"] = round(time.time() - t0, 1); rows[str(s)] = r; out.write_text(json.dumps(rows))
        print(s, r["solved"], r["steps"], "%.3g" % r["work"], "H", r["H_end"], "slips", r["slips"], r["secs"], "s", flush=True)
