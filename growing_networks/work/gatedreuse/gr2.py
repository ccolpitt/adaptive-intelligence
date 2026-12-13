"""gatedreuse (round nine): a new task reads old frozen neurons through HARD gates (exactly 0 or 1) that cost something to keep open.
Imports decide's learner and families read-only (no bytecode written there); all caches go to gatedreuse/cache."""
import sys, os
sys.dont_write_bytecode = True
HERE0 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE0, "..", "decide"))
import dh
from dh import *                     # np, torch, fam, s1_cfg, Frozen, State, Blk, closure, run_blocks, all_right, bce, active, initw, HP, jload, jsave, ...
from pathlib import Path
import shutil
MYC = Path(HERE0) / "cache"; MYC.mkdir(exist_ok=True)
dh.CACHE = MYC
for fn in ("s1_cfg.json", "sep_cfg.json"):                       # copy of decide's tuned separate-network settings (read only there)
    src = Path(HERE0).parent / "decide" / "cache" / fn
    if not (MYC / fn).exists() and src.exists(): shutil.copy(src, MYC / fn)
DROWS = Path(HERE0).parent / "decide" / "cache"
torch.set_num_threads(1)

GHP = dict(HP, lr=0.1, n0=16, window=1, stall=0.9, lam=0.002, glr=0.1, gstart=1.0, reads="all", polish=0, warm=True, lock=None, ramp=1.0)


class Gated(Frozen):
    """New block reads its own columns and old neurons gated one by one. Gate j: g_j = 1[s_j > 0] in the forward pass; the gradient
    goes to s_j through a sigmoid (straight-through). Loss = log loss + lam * (number of open gates). Old neurons are frozen."""
    def __init__(s, st, t, reuse, n0, seed, hp, init=None, sel=None):
        """sel: optional bool mask over ALL readable old neurons (in block order); only those are read and computed."""
        s.init = init
        if sel is None: return super().__init__(st, t, reuse, n0, seed, hp)
        s.st, s.t, s.hp, s.reuse = st, t, hp, reuse
        s.g = torch.Generator().manual_seed(seed)
        s.x = t["x"]; s.y = t["y"][:, t["ycols"]]; s.q = len(s.x); s.nout = s.y.shape[1]
        s.cols = active(t)
        allr = [j for j, B in enumerate(st.blocks) if B.kind == "a"] if reuse == "ans" else list(range(len(st.blocks)))
        s.reads = []; off = 0; keep = []
        for j in allr:
            n = st.blocks[j].n
            if bool(sel[off:off + n].any()): s.reads.append(j); keep += [True] * 0
            off += n
        s.colsel = torch.cat([sel[sum(st.blocks[k].n for k in allr[:allr.index(j)]):][:st.blocks[j].n] for j in s.reads]) if s.reads else torch.zeros(0, dtype=torch.bool)
        s.nfull = int(s.colsel.numel()); s.nr = int(s.colsel.sum())
        s.work = 0; s.work_nc = 0; s.steps = 0; s.tests = 0
        if s.reads:
            cl = closure(st, s.reads)
            with torch.no_grad(): outs = run_blocks(st, s.x, cl)
            s.F = torch.cat([outs[j] for j in s.reads], 1)[:, s.colsel]
            s.c_old = sum(bconn(st, j) for j in cl)
            s.work += s.c_old * s.q; s.work_nc += s.c_old * s.q
        else: s.F = torch.zeros(s.q, 0); s.c_old = 0
        s.inp = torch.cat([s.x[:, s.cols], s.F], 1); s.nin = s.inp.shape[1]
        r = lambda *sh, sc: torch.randn(*sh, generator=s.g) * sc
        s.n = 0; s.Wn = torch.zeros(0, s.nin); s.bn = torch.zeros(0)
        s.Wh = r(s.nout, s.nr, sc=0.3); s.bh = torch.zeros(s.nout)
        s._add(n0); s.hist = []; s._opt()

    def _add(s, k):
        if k <= 0: return
        Frozen._add(s, k)
        g0 = float(s.hp.get("ngstart", s.hp["gstart"]))
        s.gn = torch.cat([getattr(s, "gn", torch.zeros(0)).detach(), torch.full((k,), g0)])
        s.nlocked = torch.cat([getattr(s, "nlocked", torch.zeros(0, dtype=torch.bool)), torch.zeros(k, dtype=torch.bool)])

    def _opt(s):
        if not hasattr(s, "gs"):
            s.gs = torch.full((s.nr,), float(s.hp["gstart"])) if s.init is None else s.init.detach().clone()
        if not hasattr(s, "gn"): s.gn = torch.zeros(0); s.nlocked = torch.zeros(0, dtype=torch.bool)
        for p in ("Wn", "bn", "Wh", "bh", "gs", "gn"): setattr(s, p, getattr(s, p).detach().clone().requires_grad_(True))
        s.opt = torch.optim.Adam([dict(params=[s.Wn, s.bn, s.Wh, s.bh], lr=s.hp["lr"]), dict(params=[s.gs], lr=s.hp["glr"]), dict(params=[s.gn], lr=s.hp.get("nlr", s.hp["glr"]))])

    def ngate(s):
        p = torch.sigmoid(s.gn); h = (s.gn > 0).float(); g = h + (p - p.detach())
        return g * (~s.nlocked).float()

    def n_live(s):
        return int((~s.nlocked).sum()) if hasattr(s, "nlocked") else s.n

    def n_open_new(s):
        return int(((s.gn > 0) & ~s.nlocked).sum()) if s.hp.get("lamn") is not None else s.n

    def gate(s):
        p = torch.sigmoid(s.gs); h = (s.gs > 0).float()
        g = h + (p - p.detach())
        lk = getattr(s, "locked", None)
        return g * (~lk).float() if lk is not None else g

    def eff_conn(s):
        """Connections actually computed: closed gates that are locked are skipped."""
        lk = getattr(s, "locked", None)
        nr = s.nr - (int(lk.sum()) if lk is not None else 0); n = s.n_live()
        return n * (len(s.cols) + nr + 1) + s.nout * (nr + n + 1)

    def out(s):
        Fg = s.F * s.gate()
        H = torch.cat([Fg, torch.tanh(torch.cat([s.x[:, s.cols], Fg], 1) @ s.Wn.T + s.bn) * (s.ngate() if s.hp.get("lamn") is not None else 1.0)], 1) if s.n else Fg
        return H @ s.Wh.T + s.bh

    def train(s, k):
        lam = s.hp["lam"]; lk = s.hp["lock"]
        for _ in range(k):
            if lk is not None and s.steps >= lk:
                if getattr(s, "locked", None) is None: s.locked = torch.zeros(s.nr, dtype=torch.bool)
                s.locked |= (s.gs.detach() <= 0)
            C = s.eff_conn()
            rp = min(1.0, (s.steps + 1) / s.hp["ramp"]); pen = lam * rp * s.gate().sum()
            if s.hp.get("lamn") is not None and s.n: pen = pen + s.hp["lamn"] * rp * s.ngate().sum()
            s.opt.zero_grad(); (bce(s.out(), s.y) + pen).backward(); s.opt.step(); s.steps += 1
            s.work += 3 * C * s.q; s.work_nc += 3 * C * s.q + s.c_old * s.q

    def prune(s, plam):
        """Leave-one-out gate closing: close every open gate whose closing raises the log loss by less than plam. Each trial is one forward pass
        (charged). Closed gates are locked (not computed afterwards)."""
        if getattr(s, "locked", None) is None: s.locked = torch.zeros(s.nr, dtype=torch.bool)
        with torch.no_grad():
            base = bce(s.out(), s.y).item(); op = torch.nonzero((s.gs > 0) & ~s.locked).flatten(); close = []
            for j in op.tolist():
                s.locked[j] = True; d = bce(s.out(), s.y).item() - base; s.locked[j] = False
                s.work += s.eff_conn() * s.q; s.work_nc += s.eff_conn() * s.q
                if d < plam: close.append(j)
            for j in close: s.locked[j] = True; s.gs[j] = -1.0
        return len(close)

    def is_right(s):
        C0 = s.conn
        s.conn = s.eff_conn
        try: return Frozen.is_right(s)
        finally: s.conn = C0

    def loss(s):
        with torch.no_grad(): return bce(s.out(), s.y).item()

    def run(s, max_steps):
        hp = s.hp; ok = Frozen.run(s, max_steps)
        if ok and hp["polish"] > 0:                       # keep squeezing the gates a fixed number of steps; keep the result only if still right
            snap = [p.detach().clone() for p in (s.Wn, s.bn, s.Wh, s.bh, s.gs)]
            s.train(hp["polish"])
            if not s.is_right():
                for p, v in zip((s.Wn, s.bn, s.Wh, s.bh, s.gs), snap): p.data.copy_(v)
        return ok

    def open_sel(s):
        return (s.gs > 0).detach() & ~(s.locked if getattr(s, "locked", None) is not None else torch.zeros(s.nr, dtype=torch.bool))

    def open_full(s):
        o = s.open_sel()
        if getattr(s, "colsel", None) is None: return o
        full = torch.zeros(int(s.colsel.numel()), dtype=torch.bool); full[torch.nonzero(s.colsel).flatten()] = o; return full

    def commit(s):
        st = s.st; open_ = s.open_sel(); nr = s.nr
        nc = len(s.cols); Wn = s.Wn.detach().clone(); Wh = s.Wh.detach().clone()
        if getattr(s, "colsel", None) is not None:                 # expand to the full width of the blocks read (unselected neurons: closed, weight 0)
            cs = s.colsel; nr = int(cs.numel()); idx = torch.nonzero(cs).flatten()
            full = torch.zeros(nr, dtype=torch.bool); full[idx] = open_; open_ = full
            Wn2 = torch.zeros(Wn.shape[0], nc + nr); Wn2[:, :nc] = Wn[:, :nc]; Wn2[:, nc + idx] = Wn[:, nc:]; Wn = Wn2
            Wh2 = torch.zeros(Wh.shape[0], nr + s.n); Wh2[:, idx] = Wh[:, :s.nr]; Wh2[:, nr:] = Wh[:, s.nr:]; Wh = Wh2
        keep_cols = []; off = 0; keep_blocks = []
        for j in s.reads:
            n = st.blocks[j].n
            if bool(open_[off:off + n].any()): keep_blocks.append(j); keep_cols += list(range(off, off + n))
            off += n
        m = open_.float()
        if nr: Wn[:, nc:] *= m[None, :]; Wh[:, :nr] *= m[None, :]
        own_idx = list(range(nc)) + [nc + c for c in keep_cols]
        keepn = ((s.gn > 0) & ~s.nlocked).detach() if s.hp.get("lamn") is not None else torch.ones(s.n, dtype=torch.bool)
        Wn = Wn[:, own_idx][keepn]; Wh = torch.cat([Wh[:, keep_cols], Wh[:, nr:][:, keepn]], 1); bn = s.bn.detach()[keepn]
        own = None
        if int(keepn.sum()):
            st.blocks.append(Blk(Wn, bn, s.cols, list(keep_blocks), s.t["name"])); own = len(st.blocks) - 1
        head = list(keep_blocks) + ([own] if own is not None else [])
        st.blocks.append(Blk(Wh, s.bh.detach(), torch.zeros(0, dtype=torch.long), head, s.t["name"], "a"))
        st.tasks[s.t["name"]] = dict(ans=len(st.blocks) - 1, ycols=s.t["ycols"])


def learn_gated(tasks, seed, hp=None):
    hp = dict(GHP, **(hp or {})); st = State(); stages = []; total = total_nc = 0; all_ok = True
    hpA = hp
    for i, t in enumerate(tasks):
        hp = hpA if i else dict(hpA, lamn=None)               # the first task has nothing to read: no price on its fresh neurons
        sd = seed * 1000 + i; w0 = w1 = 0
        reuse = False if i == 0 else hp["reads"]
        if hp["warm"]:
            qs = hp["qtrial"]; tsub = dict(t, x=t["x"][:qs], y=t["y"][:qs], acols=active(t)) if len(t["x"]) > qs else t
            a = Gated(st, tsub, reuse, hp["n0"], sd, hp); a.train(hp["trial"])
            if hp.get("plam") is not None and reuse:
                for _ in range(hp.get("prounds", 2)):
                    a.prune(hp["plam"]); a.train(hp.get("pstep", 10))
            w0 += a.work; w1 += a.work_nc
            if hp.get("screen") and reuse:
                # screen: decide the gates on the 32-question warm-up, then compute only the neurons whose gate is open
                sel = a.open_sel()
                att = Gated(st, t, reuse, hp["n0"], sd, hp, sel=sel)
                nrn = a.nr; ncl = len(a.cols)
                keepn = (a.gn.detach() > 0) if hp.get("lamn") is not None else torch.ones(a.n, dtype=torch.bool)
                cols_sel = torch.cat([torch.arange(ncl), ncl + torch.nonzero(sel).flatten()]); head_sel = torch.cat([torch.nonzero(sel).flatten(), nrn + torch.nonzero(keepn).flatten()])
                att.Wn, att.bn, att.Wh, att.bh = a.Wn.detach()[keepn][:, cols_sel].clone(), a.bn.detach()[keepn].clone(), a.Wh.detach()[:, head_sel].clone(), a.bh.detach().clone()
                att.n = int(keepn.sum()); att.gs = a.gs.detach()[sel].clone(); att.init = att.gs
                att.gn = a.gn.detach()[keepn].clone(); att.nlocked = torch.zeros(att.n, dtype=torch.bool); att._opt()
            else:
                att = Gated(st, t, reuse, hp["n0"], sd, hp)
                att.Wn, att.bn, att.Wh, att.bh, att.gs, att.gn = [p.detach().clone() for p in (a.Wn, a.bn, a.Wh, a.bh, a.gs, a.gn)]; att.nlocked = a.nlocked.clone(); att._opt()
        else: att = Gated(st, t, reuse, hp["n0"], sd, hp)
        fb = hp.get("fallback")
        if fb and hp.get("screen") and reuse and hp["warm"]:
            ok = att.run(fb)
            if not ok:                                   # the screen closed something that was needed: charge the attempt, then reopen all gates
                w0 += att.work; w1 += att.work_nc; stage_fb = 1
                hpF = dict(hp, lamn=None)                  # give up the price on fresh neurons for the second attempt
                att = Gated(st, t, reuse, hp["n0"], sd + 500, hpF)
                att.Wn, att.bn, att.Wh, att.bh, att.gs = [p.detach().clone() for p in (a.Wn, a.bn, a.Wh, a.bh, a.gs)]; att.gs.fill_(hp["gstart"])
                att.gn = a.gn.detach().clone(); att.nlocked = torch.zeros(a.n, dtype=torch.bool); att.n = a.n; att._opt()
                ok = att.run(hp["max_steps"])
        else: ok = att.run(hp["max_steps"])
        w0 += att.work; w1 += att.work_nc; total += w0; total_nc += w1
        opn = att.open_full(); offs = 0; nopen_h = nopen_a = nh = na = 0
        for j in att.reads:
            B = st.blocks[j]; o = int(opn[offs:offs + B.n].sum()); offs += B.n
            if B.kind == "a": nopen_a += o; na += B.n
            else: nopen_h += o; nh += B.n
        rec = dict(task=t["name"], ok=ok, n_new=att.n_open_new(), avail_h=nh, avail_a=na, open_h=nopen_h, open_a=nopen_a, steps=att.steps, compute=w0, compute_nc=w1)
        att.commit(); stages.append(rec)
        if not ok: all_ok = False; break
    fin = all_right(st, tasks[:len(st.tasks)]); allr = all_ok and all(v == 1.0 for v in fin.values()) and len(st.tasks) == len(tasks)
    return dict(rule="gated", stages=stages, all_ok=allr, compute=total, compute_nc=total_nc, memory=memory_of(st),
                per_question={k: task_cost(st, k) for k in st.tasks}, neurons=sum(B.n for B in st.blocks))


def base_rows(famname, n):
    f = DROWS / f"rows_main_{famname}_{n}.json"
    return jload(f) if f.exists() else {}
