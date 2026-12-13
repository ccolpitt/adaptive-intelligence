"""copyadapt (round nine): a new task gets its OWN, changeable copy of old neurons; the originals stay frozen.

Built on decide's learner (cdl.py is a copy of decide/dl.py with two small additions: a block may carry an `act` mask over
its input columns, and the ledger counts only active columns). Everything not stated here is decide's: blocks of tanh
neurons, a private answer block per task, ledger = 3 x connections x questions per step, connections x questions per test,
failed attempts, warm-up trial and growth all counted; frozen old neurons are run once per stage (cached) and charged.

Cpy = one attempt at a new task:
  - `sel` says which old neurons are copied: {block id: rows}. A copied neuron starts with the old neuron's weights and
    reads the EFFECTIVE outputs of the blocks it read (the copy of a neuron where that neuron was copied, else the original).
  - Uncopied neurons are the frozen originals, fed by the originals; they never change.
  - The new task's head reads the effective outputs of ALL old blocks, plus a few fresh neurons (grown when the loss stalls).
Committing stores the copies as new blocks. The originals are untouched, so old tasks need no lessons and cannot slip.
"""
import sys
from cdh import *

HPC = dict(HP, **json.load(open(HERE / "hp_chosen.json"))["all"])


def eff_of(st, x, outs, Wc, bc, actj, rows, order):
    """Effective outputs of every block for inputs x: originals (`outs`) with the copied rows replaced."""
    eff = dict(outs)
    for j in order:
        B = st.blocks[j]
        inp = torch.cat([x[:, B.cols]] + [eff[r] for r in B.reads], 1)
        z = torch.tanh(inp @ (Wc[j] * actj[j]).T + bc[j])
        o = outs[j].clone(); o[:, rows[j]] = z; eff[j] = o
    return eff


class Cpy:
    def __init__(s, st, t, sel, n0, seed, hp, extra_work=0, reads=None, view=False):
        s.st, s.t, s.hp = st, t, hp
        s.g = torch.Generator().manual_seed(seed)
        s.x = t["x"]; s.y = t["y"][:, t["ycols"]]; s.q = len(s.x); s.nout = s.y.shape[1]
        s.cols = active(t); s.view = view
        s.reads = list(range(len(st.blocks))) if reads is None else sorted(reads); s.nr = sum(st.blocks[j].n for j in s.reads)
        s.sel = {j: torch.as_tensor(r, dtype=torch.long) for j, r in sel.items() if len(r) and j in s.reads}
        s.order = sorted(s.sel)
        s.work = extra_work; s.steps = 0; s.tests = 0
        with torch.no_grad(): s.outs = run_blocks(st, s.x, closure(st, s.reads)) if s.reads else {}
        if hp.get("prune_charge"):                       # charge only blocks whose outputs are really used (columns masked off count nothing)
            need = set().union(*[active_closure(st, j) for j in (s.order if view else s.reads)]) if (s.order if view else s.reads) else set()
            s.c_old = sum(bconn(st, j) for j in need)
        else: s.c_old = sum(bconn(st, j) for j in closure(st, s.reads))
        s.work += s.c_old * s.q          # the one forward pass over the old neurons
        s.rows = s.sel; s.Wc, s.bc, s.actj, s.W0, s.b0 = {}, {}, {}, {}, {}
        for j in s.order:
            B = st.blocks[j]; nin = B.W.shape[1]
            a = B.act.float() if B.act is not None else torch.ones(nin)
            s.actj[j] = a; s.W0[j] = (B.W[s.rows[j]] * a).detach().clone(); s.b0[j] = B.b[s.rows[j]].detach().clone()
            s.Wc[j] = s.W0[j].clone(); s.bc[j] = s.b0[j].clone()
        s.cconn = sum(len(s.rows[j]) * (int(s.actj[j].sum()) + 1) for j in s.order)
        r = lambda *sh, sc: torch.randn(*sh, generator=s.g) * sc
        if s.view: s.nr = sum(len(s.rows[j]) for j in s.order)           # the head and fresh neurons read only the copied neurons
        s.fro = hp.get("fresh_old", True); s.nrf = s.nr if s.fro else 0
        s.nin = len(s.cols) + s.nrf
        s.n = 0; s.Wn = torch.zeros(0, s.nin); s.bn = torch.zeros(0)
        s.Wh = r(s.nout, s.nr, sc=0.3); s.bh = torch.zeros(s.nout)
        s._add(n0); s.hist = []; s._opt()

    def _add(s, k):
        if k <= 0: return
        r = lambda *sh, sc: torch.randn(*sh, generator=s.g) * sc
        s.Wn = torch.cat([s.Wn.detach(), initw(r, k, len(s.cols), s.nrf)]); s.bn = torch.cat([s.bn.detach(), torch.zeros(k)])
        s.Wh = torch.cat([s.Wh.detach(), r(s.nout, k, sc=0.3)], 1); s.n += k

    def _opt(s):
        for p in ("Wn", "bn", "Wh", "bh"): setattr(s, p, getattr(s, p).detach().clone().requires_grad_(True))
        for j in s.order: s.Wc[j] = s.Wc[j].detach().clone().requires_grad_(True); s.bc[j] = s.bc[j].detach().clone().requires_grad_(True)
        cp = [s.Wc[j] for j in s.order] + [s.bc[j] for j in s.order]
        groups = [dict(params=[s.Wn, s.bn, s.Wh, s.bh], lr=s.hp.get("lr_fresh", s.hp["lr"]))] + ([dict(params=cp, lr=s.hp["lr"])] if cp else [])
        s.opt = torch.optim.Adam(groups, lr=s.hp["lr"])

    def out(s, x=None, outs=None):
        x = s.x if x is None else x; outs = s.outs if outs is None else outs
        eff = eff_of(s.st, x, outs, s.Wc, s.bc, s.actj, s.rows, s.order)
        if s.view: F = torch.cat([eff[j][:, s.rows[j]] for j in s.order], 1) if s.order else torch.zeros(len(x), 0)
        else: F = torch.cat([eff[j] for j in s.reads], 1) if s.reads else torch.zeros(len(x), 0)
        H = torch.cat([F, torch.tanh((torch.cat([x[:, s.cols], F], 1) if s.fro else x[:, s.cols]) @ s.Wn.T + s.bn)], 1) if s.n else F
        return H @ s.Wh.T + s.bh

    def warm_head(s, name):
        """Start the new head as the old task `name`'s head: same weights over the same (effective) neurons, so at the start the
        new task answers what the old task answered (the copies start equal to the originals). Everything else starts near 0."""
        st = s.st; info = st.tasks[name]; H = st.blocks[info["ans"]]; off = {}; o = 0
        if s.view:
            for j in s.order: off[j] = o; o += len(s.rows[j])
        else:
            for j in s.reads: off[j] = o; o += st.blocks[j].n
        Wh = torch.zeros(s.nout, s.nr + s.n); Wh[:, s.nr:] = torch.randn(s.nout, s.n, generator=s.g) * 0.01; bh = torch.zeros(s.nout)
        Wo = H.W * (H.act if H.act is not None else 1); oldy = [int(v) for v in info["ycols"]]
        for i, g in enumerate([int(v) for v in s.t["ycols"]]):
            if g not in oldy: continue
            p = oldy.index(g); bh[i] = H.b[p]; c = 0
            for r in H.reads:
                n = st.blocks[r].n
                if r in off:
                    if s.view: Wh[i, off[r]:off[r] + len(s.rows[r])] = Wo[p, c:c + n][s.rows[r]]
                    else: Wh[i, off[r]:off[r] + n] = Wo[p, c:c + n]
                c += n
        s.Wh, s.bh = Wh, bh; s._opt()

    def conn(s): return s.cconn + s.n * (s.nin + 1) + s.nout * (s.nr + s.n + 1)

    def train(s, k, sub=None):
        """sub = number of leading questions to train on (the warm-up trial); None = all."""
        C = s.conn()
        q = s.q if sub is None else sub
        x = s.x[:q]; y = s.y[:q]; outs = {j: o[:q] for j, o in s.outs.items()}
        for _ in range(k):
            s.opt.zero_grad(); bce(s.out(x, outs), y).backward(); s.opt.step(); s.steps += 1
            s.work += 3 * C * q

    def loss(s):
        with torch.no_grad(): return bce(s.out(), s.y).item()

    def is_right(s):
        with torch.no_grad(): ok = bool(((s.out() > 0) == (s.y > 0)).all())
        s.work += s.conn() * s.q; s.tests += 1
        return ok

    def run(s, max_steps):
        hp = s.hp
        while s.steps < max_steps:
            s.train(hp["check"]); L = s.loss(); s.hist.append(L)
            if s.is_right(): return True
            if len(s.hist) > hp["window"] and L > hp["stall"] * s.hist[-1 - hp["window"]] and s.n < hp["maxn"]:
                s._add(max(4, s.n // 2)); s._opt(); s.hist = []
        return False

    # --- copy less: share the original again when a copy stayed close
    def distances(s):
        d = {}
        for j in s.order:
            num = ((s.Wc[j] - s.W0[j]) ** 2).sum() + ((s.bc[j] - s.b0[j]) ** 2).sum(); den = (s.W0[j] ** 2).sum() + (s.b0[j] ** 2).sum()
            d[j] = float((num / den.clamp_min(1e-12)).sqrt())
        return d

    def merge_back(s, eps, repair=100):
        """Drop every copy whose weights moved less than eps (relative), provided all copies it reads are dropped too; then
        test, and repair the rest for up to `repair` steps; if the task is still not right, undo. Returns number dropped."""
        d = s.distances(); M = set()
        for j in s.order:
            if d[j] < eps and all((r not in s.sel) or (r in M) for r in s.st.blocks[j].reads): M.add(j)
        if not M: return 0
        saved = (dict(s.sel), list(s.order), {j: s.Wc[j].detach().clone() for j in s.order}, {j: s.bc[j].detach().clone() for j in s.order},
                 s.Wn.detach().clone(), s.bn.detach().clone(), s.Wh.detach().clone(), s.bh.detach().clone(), s.cconn)
        for j in M:
            del s.sel[j]; del s.Wc[j]; del s.bc[j]
        s.order = [j for j in s.order if j not in M]; s.rows = s.sel
        s.cconn = sum(len(s.rows[j]) * (int(s.actj[j].sum()) + 1) for j in s.order); s._opt()
        if s.is_right(): return len(M)
        t0 = s.steps
        while s.steps - t0 < repair:
            s.train(s.hp["check"])
            if s.is_right(): return len(M)
        # undo
        s.sel, s.order, Wc, bc, s.Wn, s.bn, s.Wh, s.bh, s.cconn = saved; s.rows = s.sel
        s.Wc, s.bc = Wc, bc; s._opt(); return 0

    def commit(s):
        st = s.st; m = len(st.blocks); cid = {}
        def expand(Wm, act, front, rs):
            """Wm columns: [front] + effective outputs of blocks rs in order. Returns W, act, reads over the stored blocks."""
            pcs, acs, reads, off = [Wm[:, :front]], [act[:front]], [], front
            for r in rs:
                n = st.blocks[r].n; seg = Wm[:, off:off + n]; aseg = act[off:off + n]; off += n
                if r in cid:
                    rr = s.rows[r]; o = seg.clone(); o[:, rr] = 0; ao = aseg.clone(); ao[rr] = 0
                    pcs += [o, seg[:, rr]]; acs += [ao, aseg[rr]]; reads += [r, cid[r]]
                else: pcs.append(seg); acs.append(aseg); reads.append(r)
            return torch.cat(pcs, 1), torch.cat(acs), reads
        for j in s.order:
            B = st.blocks[j]
            W, a, reads = expand(s.Wc[j].detach(), s.actj[j], len(B.cols), B.reads)
            st.blocks.append(Blk(W, s.bc[j].detach().clone(), B.cols, reads, s.t["name"], B.kind, a.bool(), B.gen + 1)); cid[j] = len(st.blocks) - 1
        own = None
        if s.view:
            cids = [cid[j] for j in s.order]
            if s.n:
                st.blocks.append(Blk(s.Wn.detach(), s.bn.detach().clone(), s.cols, cids if s.fro else [], s.t["name"], 'h', None, 1)); own = len(st.blocks) - 1
            W = s.Wh.detach() if own is not None else s.Wh.detach()[:, :s.nr]
            st.blocks.append(Blk(W, s.bh.detach().clone(), torch.zeros(0, dtype=torch.long), cids + ([own] if own is not None else []), s.t["name"], "a", None, 1))
            st.tasks[s.t["name"]] = dict(ans=len(st.blocks) - 1, ycols=s.t["ycols"])
            return len(s.sel)
        if s.n:
            W, a, reads = expand(s.Wn.detach(), torch.ones(s.Wn.shape[1]), len(s.cols), s.reads if s.fro else [])
            st.blocks.append(Blk(W, s.bn.detach().clone(), s.cols, reads, s.t["name"], 'h', a.bool(), 1)); own = len(st.blocks) - 1
        W, a, reads = expand(s.Wh.detach()[:, :s.nr], torch.ones(s.nr), 0, s.reads)
        if own is not None: W = torch.cat([W, s.Wh.detach()[:, s.nr:]], 1); a = torch.cat([a, torch.ones(s.n)]); reads = reads + [own]
        st.blocks.append(Blk(W, s.bh.detach().clone(), torch.zeros(0, dtype=torch.long), reads, s.t["name"], "a", a.bool(), 1))
        st.tasks[s.t["name"]] = dict(ans=len(st.blocks) - 1, ycols=s.t["ycols"])
        return len(s.sel)


# ------------------------------------------------------------------ which old neurons to copy
def sel_all(st): return {j: torch.arange(B.n) for j, B in enumerate(st.blocks)}


def sel_last(st):
    """Everything the most recently learned task's answer relies on (its whole network, which already holds earlier copies)."""
    last = list(st.tasks)[-1]
    return {j: torch.arange(st.blocks[j].n) for j in closure(st, [st.tasks[last]["ans"]])}


def active_closure(st, bid):
    """Blocks the answer block `bid` really uses: follow a read only if some column of that read has a non-zero weight mask."""
    seen, stack = set(), [bid]
    while stack:
        j = stack.pop()
        if j in seen: continue
        seen.add(j); B = st.blocks[j]; off = len(B.cols)
        for r in B.reads:
            n = st.blocks[r].n
            if B.act is None or bool(B.act[off:off + n].any()): stack.append(r)
            off += n
    return sorted(seen)


def sel_allhidden(st): return {j: torch.arange(B.n) for j, B in enumerate(st.blocks) if B.kind == "h"}


def sel_lastnet(st):
    """The hidden neurons the most recently learned task really uses (its whole network, which already holds earlier copies)."""
    last = list(st.tasks)[-1]
    return {j: torch.arange(st.blocks[j].n) for j in active_closure(st, st.tasks[last]["ans"]) if st.blocks[j].kind == "h"}


def sel_lastlayer(st): return {j: torch.arange(B.n) for j, B in enumerate(st.blocks) if B.kind == "a"}


def pick_related(st, t, outs, q, names=None):
    """Most related old task: ridge regression of the new task's +-1 answers on the old task's neuron outputs (original
    outputs, already computed); lowest squared error wins. Returns (name, work)."""
    y = t["y"][:, t["ycols"]]; best = None; work = 0
    for nm, info in st.tasks.items():
        if names is not None and nm not in names: continue
        cl = active_closure(st, info["ans"]); F = torch.cat([outs[j] for j in cl] + [torch.ones(q, 1)], 1); f = F.shape[1]
        A = F.T @ F + 1e-1 * torch.eye(f); w = torch.linalg.solve(A, F.T @ y); err = float(((F @ w - y) ** 2).mean())
        work += q * f * f + f ** 3 + q * f * y.shape[1]
        if best is None or err < best[1]: best = (nm, err)
    return best[0], work


def sel_related(st, t, outs, q, frac=0.05, nq=64, names=None, prune=False):
    """The neurons the most related old task relies on: switch each off (output to 0) and see how far the task's answer moves.
    Keep a neuron if the mean change of the task's logits is at least `frac` of their typical size."""
    nm, work = pick_related(st, t, outs, q, names); info = st.tasks[nm]; j_ans = info["ans"]; cl = active_closure(st, j_ans); clf = closure(st, [j_ans])
    x = t["x"][:nq]; o0 = {j: outs[j][:nq] for j in clf}; pres = {}
    with torch.no_grad():
        run_blocks(st, x, clf, outs=None, pres=pres); base = pres[j_ans]; scale = float(base.abs().mean()) + 1e-9
        sel = {}
        for j in cl:
            keep = []
            for i in range(st.blocks[j].n):
                o = {k: o0[k] for k in clf if k <= j}; o[j] = o0[j].clone(); o[j][:, i] = 0; p = {}
                run_blocks(st, x, clf, outs=o, pres=p)
                if j == j_ans: delta = float(base[:, i].abs().mean())          # an answer neuron: how large its logit is
                else: delta = float((p[j_ans] - base).abs().mean())
                if delta >= frac * scale: keep.append(i)
            if keep: sel[j] = torch.tensor(keep)
    # charge: one downstream forward pass per switched-off neuron over nq questions (upper bound: the whole closure)
    if prune: work += sum(st.blocks[j].n * sum(bconn(st, k) for k in cl if k >= j) for j in cl) * nq
    else: work += sum(st.blocks[j].n for j in cl) * sum(bconn(st, j) for j in clf) * nq
    return sel, work, nm


def fresh_stage(st, t, sd, hp):
    """Task done with fresh protected neurons: decide's `fresh_w` stage (10-step warm-up on 32 questions, then grow)."""
    qs = hp["qtrial"]; tsub = dict(t, x=t["x"][:qs], y=t["y"][:qs], acols=active(t)) if len(t["x"]) > qs else t
    a = Frozen(st, tsub, False, hp["n0"], sd, hp); a.train(hp["trial"]); w0 = a.work
    att = Frozen(st, t, False, hp["n0"], sd, hp)
    att.Wn, att.bn, att.Wh, att.bh = a.Wn.detach().clone(), a.bn.detach().clone(), a.Wh.detach().clone(), a.bh.detach().clone(); att._opt()
    ok = att.run(hp["max_steps"]); att.work += w0
    return att, ok


def learn_copy(tasks, variant, seed, hp=None, eps=0.05, frac=0.05, warm=True):
    """variant: all | last | related | lastlayer | allmerge (copy all, then merge back copies that moved less than eps)."""
    hp = dict(HPC, **(hp or {})); st = State(); stages = []; total = 0; all_ok = True
    for i, t in enumerate(tasks):
        sd = seed * 1000 + i; rec = dict(task=t["name"], old_neurons=sum(B.n for B in st.blocks))
        if i == 0:
            att, ok = fresh_stage(st, t, sd, hp); att.commit(); w = att.work; rec.update(mode="fresh", n_copied=0, steps=att.steps, n_new=att.n)
        else:
            extra = 0; qs = hp["qtrial"]; rd = None
            if variant in ("all", "allmerge"): sel = sel_all(st)
            elif variant == "last": sel = sel_last(st)
            elif variant == "allhidden": sel = sel_allhidden(st)
            elif variant == "lastnet": sel = sel_lastnet(st)
            elif variant == "lastlayer": sel = sel_lastlayer(st)
            elif variant == "frozen": sel = {}
            elif variant in ("related", "relatedwide", "frozenrel", "lastnetr", "relsub"):
                if variant == "lastnetr":
                    last = list(st.tasks)[-1]; rd = active_closure(st, st.tasks[last]["ans"]); sel = sel_lastnet(st); rec["related"] = last
                else:
                    cand = list(st.tasks)[-hp["probe_k"]:] if hp.get("probe_k") else None
                    pb = sorted(set().union(*[closure(st, [st.tasks[nm]["ans"]]) for nm in cand])) if cand else list(range(len(st.blocks)))
                    with torch.no_grad(): outs = run_blocks(st, t["x"], pb)
                    pbc = sorted(set().union(*[active_closure(st, st.tasks[nm]["ans"]) for nm in (cand or list(st.tasks))])) if hp.get("prune_charge") else pb
                    extra = sum(bconn(st, j) for j in pbc) * len(t["x"])            # the probe runs the candidate old networks once
                    if variant == "frozenrel":
                        rel, w = pick_related(st, t, outs, len(t["x"])); extra += w; sel = {}; rd = active_closure(st, st.tasks[rel]["ans"]); rec["related"] = rel
                    else:
                        sel, w, rel = sel_related(st, t, outs, len(t["x"]), frac=frac, nq=hp.get("abl_q", 64), prune=bool(hp.get("prune_charge")), names=(list(st.tasks)[-hp["probe_k"]:] if hp.get("probe_k") else None)); extra += w; rec["related"] = rel
                        if variant == "related": rd = active_closure(st, st.tasks[rel]["ans"])
                        if variant == "relsub": rd = closure(st, list(sel)) if sel else []
            else: raise KeyError(variant)
            hc = dict(hp, fresh_old=hp.get("fresh_old", True), lr=hp.get("lr_copy", 0.03), lr_fresh=hp.get("lr_fresh_copy", hp.get("lr_copy", 0.03)), n0=hp.get("n0_copy", hp["n0"]), window=hp.get("window_copy", hp["window"]))
            att = Cpy(st, t, sel, hc["n0"], sd, hc, extra_work=extra, reads=rd, view=(variant == "relsub"))
            if warm:
                if "related" in rec and rd is not None: src = rec["related"]            # the probe already chose it
                else:
                    src, wk = pick_related(st, t, att.outs, att.q); att.work += wk
                rec["head_from"] = src; Wh0, bh0 = att.Wh.detach().clone(), att.bh.detach().clone(); att.warm_head(src)
                rec["warm_loss"] = att.loss()
                if rec["warm_loss"] > 0.6931:                      # the old head is worse than a blank one on this task: do not start from it
                    att.Wh, att.bh = Wh0, bh0; att._opt(); rec["head_from"] = None
            att.train(hp["trial"], sub=min(qs, att.q))                                                   # same 10-step warm-up on 32 questions as the separate networks get
            ok = att.run(hp["max_steps"]); rec["n_copy_rows"] = sum(len(r) for r in att.sel.values()); rec["steps"] = att.steps
            if ok and variant == "allmerge":
                dd = att.distances(); rec["dist"] = [round(v, 3) for v in dd.values()]; rec["n_copy_blocks"] = len(dd)
                rec["merged"] = att.merge_back(eps); rec["n_copy_rows_after"] = sum(len(r) for r in att.sel.values())
            rec["choose_work"] = extra; rec["n_new"] = att.n; rec["n_copied"] = att.commit(); rec["mode"] = "copy_" + variant; w = att.work
            if ok:                                                                                       # check: stored task reproduces the attempt exactly
                with torch.no_grad(): ok2 = float(((answer_task(st, t) > 0) == (t["y"][:, t["ycols"]] > 0)).all(1).float().mean()) == 1.0
                rec["stored_ok"] = ok2
        total += w; rec.update(ok=ok, compute=w); stages.append(rec)
        if not ok: all_ok = False; break
    fin = all_right(st, tasks[:len(st.tasks)]); allr = all_ok and all(v == 1.0 for v in fin.values()) and len(st.tasks) == len(tasks)
    return dict(rule="copy_" + variant, stages=stages, all_ok=allr, compute=total, memory=memory_of(st),
                per_question={k: task_cost(st, k) for k in st.tasks}, neurons=sum(B.n for B in st.blocks))
