"""decide (round eight): a learner that, task by task, chooses between reusing old neurons and taking fresh protected ones.

Network = a list of BLOCKS of tanh neurons. A block is added for one task; it reads some of that task's input columns
and (optionally) the outputs of whole earlier blocks. Every task has its OWN answer weights (a private head) over the
neurons it reads. A block whose incoming weights are frozen is protected: no later task can change what an old task
computes. Ledger = milestone's (a training step on q questions costs 3 x connections x q, a test costs connections x q,
failed attempts, trials and stalled growth all count), with ONE extra line: frozen old neurons are computed once per
stage and their outputs kept ("cached"); that forward pass is charged. A second ledger, `compute_nc`, charges the
frozen old neurons' forward pass at every step and test instead (no cache), as a strictness check.
"""
import sys, copy, json, os, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "unrelated"))
from ul import *                                    ## (read-only import of unrelated)
HERE = Path(__file__).resolve().parent                # (ul has its own HERE)

HP = dict(n0=4, stall=0.9, window=5, max_steps=4000, check=25, lr=0.03, trial=10, qtrial=32, options=('ans', 'all'), margin=1.5, reuse_cap=400, maxn=96, K=2, open_check=10, n_old=2)


def initw(r, k, n_own, n_old):
    """Incoming weights of k new neurons: 0.5 on the task's own columns (as in round seven), scaled down on old neurons'
    outputs so that many old inputs do not saturate the new neuron."""
    w = r(k, n_own + n_old, sc=0.5)
    if n_old: w[:, n_own:] *= (n_own / n_old) ** 0.5
    return w


def active(t):
    if "acols" in t: return t["acols"]
    c = t["cols"]; return c[t["x"][:, c].std(0) > 0]


class Blk:
    def __init__(s, W, b, cols, reads, owner, kind='h', act=None, gen=0): s.W, s.b, s.cols, s.reads, s.owner, s.kind, s.act, s.gen = W, b, cols, reads, owner, kind, act, gen
    @property
    def n(s): return s.W.shape[0]


class State:
    def __init__(s): s.blocks = []; s.tasks = {}      # tasks: name -> dict(head=[block ids], Wh, bh, ycols, ...)


def closure(st, bids):
    need, stack = set(), list(bids)
    while stack:
        j = stack.pop()
        if j in need: continue
        need.add(j); stack += st.blocks[j].reads
    return sorted(need)


def bconn(st, j):
    B = st.blocks[j]
    nin = len(B.cols) + sum(st.blocks[r].n for r in B.reads)
    if B.act is not None: nin = int(B.act.sum())
    return B.n * (nin + 1)


def task_cost(st, name):
    """Multiplications to answer ONE question of a task in the final network."""
    return sum(bconn(st, j) for j in closure(st, [st.tasks[name]["ans"]]))


def memory_of(st):
    return sum(bconn(st, j) for j in range(len(st.blocks)))


def run_blocks(st, x, bids, outs=None, pres=None):
    outs = dict(outs or {}); pres = {} if pres is None else pres
    for j in bids:
        if j in outs: continue
        B = st.blocks[j]
        inp = torch.cat([x[:, B.cols]] + [outs[r] for r in B.reads], 1)
        W = B.W if B.act is None else B.W * B.act
        pres[j] = inp @ W.T + B.b; outs[j] = torch.tanh(pres[j])
    return outs


def answer_task(st, t):
    """Logits of the task's answer neurons (the task's own answer block, which later tasks may also read)."""
    j = st.tasks[t["name"]]["ans"]; pres = {}; run_blocks(st, t["x"], closure(st, [j]), pres=pres); return pres[j]


def all_right(st, tasks):
    with torch.no_grad():
        return {t["name"]: float(((answer_task(st, t) > 0) == (t["y"][:, t["ycols"]] > 0)).all(1).float().mean()) for t in tasks}


def bce(out, y): return torch.nn.functional.binary_cross_entropy_with_logits(out, (y > 0).float())


# ------------------------------------------------------------------ one attempt at a new task, old neurons FROZEN
class Frozen:
    """New block (n neurons, may be 0) reading the task's columns and, if `reuse`, the outputs of ALL old blocks (frozen).
    The head reads the old blocks it reads and the new block."""
    def __init__(s, st, t, reuse, n0, seed, hp):
        s.st, s.t, s.hp, s.reuse = st, t, hp, reuse
        s.g = torch.Generator().manual_seed(seed)
        s.x = t["x"]; s.y = t["y"][:, t["ycols"]]; s.q = len(s.x); s.nout = s.y.shape[1]
        s.cols = active(t)                       # the task's own columns that are not constant on its questions
        s.reads = ([j for j, B in enumerate(st.blocks) if B.kind == "a"] if reuse == "ans" else list(range(len(st.blocks)))) if reuse else []
        s.nr = sum(st.blocks[j].n for j in s.reads)
        s.work = 0; s.work_nc = 0; s.steps = 0; s.tests = 0
        if s.reads:
            cl = closure(st, s.reads)
            with torch.no_grad(): outs = run_blocks(st, s.x, cl)
            s.F = torch.cat([outs[j] for j in s.reads], 1)
            s.c_old = sum(bconn(st, j) for j in cl)
            s.work += s.c_old * s.q; s.work_nc += s.c_old * s.q          # the one forward pass over the old neurons
        else:
            s.F = torch.zeros(s.q, 0); s.c_old = 0
        s.inp = torch.cat([s.x[:, s.cols], s.F], 1); s.nin = s.inp.shape[1]
        r = lambda *sh, sc: torch.randn(*sh, generator=s.g) * sc
        s.n = 0; s.Wn = torch.zeros(0, s.nin); s.bn = torch.zeros(0)
        s.Wh = r(s.nout, s.nr, sc=0.3); s.bh = torch.zeros(s.nout)
        s._add(n0); s.hist = []; s._opt()

    def _add(s, k):
        if k <= 0: return
        r = lambda *sh, sc: torch.randn(*sh, generator=s.g) * sc
        s.Wn = torch.cat([s.Wn.detach(), initw(r, k, len(s.cols), s.nr)]); s.bn = torch.cat([s.bn.detach(), torch.zeros(k)])
        s.Wh = torch.cat([s.Wh.detach(), r(s.nout, k, sc=0.3)], 1); s.n += k

    def _opt(s):
        for p in ("Wn", "bn", "Wh", "bh"): setattr(s, p, getattr(s, p).detach().clone().requires_grad_(True))
        s.opt = torch.optim.Adam([s.Wn, s.bn, s.Wh, s.bh], lr=s.hp["lr"])

    def out(s):
        H = torch.cat([s.F, torch.tanh(s.inp @ s.Wn.T + s.bn)], 1) if s.n else s.F
        return H @ s.Wh.T + s.bh

    def conn(s): return s.n * (s.nin + 1) + s.nout * (s.nr + s.n + 1)

    def train(s, k):
        C = s.conn()
        for _ in range(k):
            s.opt.zero_grad(); bce(s.out(), s.y).backward(); s.opt.step(); s.steps += 1
            s.work += 3 * C * s.q; s.work_nc += 3 * C * s.q + s.c_old * s.q

    def loss(s):
        with torch.no_grad(): return bce(s.out(), s.y).item()

    def is_right(s):
        with torch.no_grad(): ok = bool(((s.out() > 0) == (s.y > 0)).all())
        s.work += s.conn() * s.q; s.work_nc += (s.conn() + s.c_old) * s.q; s.tests += 1
        return ok

    def run(s, max_steps):
        """Train in chunks of `check`; grow when the loss has stopped falling. Returns True when every question is right."""
        hp = s.hp
        while s.steps < max_steps:
            s.train(hp["check"]); L = s.loss(); s.hist.append(L)
            if s.is_right(): return True
            if len(s.hist) > hp["window"] and L > hp["stall"] * s.hist[-1 - hp["window"]] and s.n < hp["maxn"]:
                s._add(max(4, s.n // 2)); s._opt(); s.hist = []
        return False

    def commit(s):
        st = s.st; own = None
        if s.n:
            st.blocks.append(Blk(s.Wn.detach(), s.bn.detach(), s.cols, list(s.reads), s.t["name"])); own = len(st.blocks) - 1
        head = list(s.reads) + ([own] if own is not None else [])
        st.blocks.append(Blk(s.Wh.detach(), s.bh.detach(), torch.zeros(0, dtype=torch.long), head, s.t["name"], "a"))
        st.tasks[s.t["name"]] = dict(ans=len(st.blocks) - 1, ycols=s.t["ycols"])


# ------------------------------------------------------------------ one attempt, old neurons OPEN (lessons keep old tasks)
class Open:
    def __init__(s, st, tasks_by_name, t, n0, seed, hp):
        s.st, s.t, s.hp, s.byn = st, t, hp, tasks_by_name
        s.g = torch.Generator().manual_seed(seed)
        s.x = t["x"]; s.y = t["y"][:, t["ycols"]]; s.q = len(s.x); s.nout = s.y.shape[1]
        s.reads = list(range(len(st.blocks))); s.nr = sum(st.blocks[j].n for j in s.reads)
        s.old = list(st.tasks); s.work = 0; s.work_nc = 0; s.steps = 0; s.lesson_work = 0
        s.cols = active(t); s.nin = len(s.cols) + s.nr
        r = lambda *sh, sc: torch.randn(*sh, generator=s.g) * sc
        s.n = 0; s.Wn = torch.zeros(0, s.nin); s.bn = torch.zeros(0); s.Wh = r(s.nout, s.nr, sc=0.3); s.bh = torch.zeros(s.nout)
        s.r = r; s._add(n0); s.hist = []
        for B in st.blocks: B.W = B.W.detach().clone().requires_grad_(True); B.b = B.b.detach().clone().requires_grad_(True)
        s._opt()

    def _add(s, k):
        if k <= 0: return
        s.Wn = torch.cat([s.Wn.detach(), initw(s.r, k, len(s.cols), s.nr)]); s.bn = torch.cat([s.bn.detach(), torch.zeros(k)])
        s.Wh = torch.cat([s.Wh.detach(), s.r(s.nout, k, sc=0.3)], 1); s.n += k

    def _opt(s):
        for p in ("Wn", "bn", "Wh", "bh"): setattr(s, p, getattr(s, p).detach().clone().requires_grad_(True))
        ps = [s.Wn, s.bn, s.Wh, s.bh]
        for B in s.st.blocks: ps += [B.W, B.b]
        s.opt = torch.optim.Adam(ps, lr=s.hp["lr"])

    def out_new(s):
        outs = run_blocks(s.st, s.x, closure(s.st, s.reads))
        F = torch.cat([outs[j] for j in s.reads], 1) if s.reads else torch.zeros(s.q, 0)
        H = torch.cat([F, torch.tanh(torch.cat([s.x[:, s.cols], F], 1) @ s.Wn.T + s.bn)], 1) if s.n else F
        return H @ s.Wh.T + s.bh

    def conn_new(s):
        c = sum(bconn(s.st, j) for j in closure(s.st, s.reads))
        return c + s.n * (s.nin + 1) + s.nout * (s.nr + s.n + 1)

    def conn_old(s, name): return task_cost(s.st, name)

    def step(s, lessons):
        s.opt.zero_grad(); loss = bce(s.out_new(), s.y) * s.q; tot = s.q
        for nm in lessons:
            m = s.byn[nm]; loss = loss + bce(answer_task(s.st, m), m["y"][:, m["ycols"]]) * len(m["x"]); tot += len(m["x"])
        (loss / tot).backward(); s.opt.step(); s.steps += 1
        w = 3 * s.conn_new() * s.q; wl = sum(3 * s.conn_old(nm) * len(s.byn[nm]["x"]) for nm in lessons)
        s.work += w + wl; s.work_nc += w + wl; s.lesson_work += wl

    def test(s):
        """Returns (new right, {old name: right}); charges one forward pass per task."""
        with torch.no_grad():
            ok = bool(((s.out_new() > 0) == (s.y > 0)).all()); s.work += s.conn_new() * s.q; s.work_nc += s.conn_new() * s.q
            acc = {}
            for nm in s.old:
                m = s.byn[nm]
                acc[nm] = float(((answer_task(s.st, m) > 0) == (m["y"][:, m["ycols"]] > 0)).all(1).float().mean())
                c = s.conn_old(nm) * len(m["x"]); s.work += c; s.work_nc += c
        return ok, acc

    def run(s, max_steps, K=None):
        """Returns 'ok', 'fail' (step cap) or 'slip' (old tasks found wrong at K tests: switch to fresh neurons)."""
        hp = s.hp; lessons = s.old[-hp["n_old"]:]; slips = 0; stall_hist = []
        while s.steps < max_steps:
            for _ in range(hp["open_check"]): s.step(lessons)
            ok, acc = s.test()
            if ok and all(v == 1.0 for v in acc.values()): return "ok"
            wrong = sorted([nm for nm in s.old if acc[nm] < 1.0], key=lambda nm: acc[nm])
            if wrong and s.steps > hp["open_check"]: slips += 1
            if K is not None and slips >= K: return "slip"
            lessons = wrong[:hp["n_old"]]
            with torch.no_grad(): L = bce(s.out_new(), s.y).item()
            stall_hist.append(L); w = hp["window"] * hp["check"] // hp["open_check"]
            if len(stall_hist) > w and L > hp["stall"] * stall_hist[-1 - w] and not ok and s.n < hp["maxn"]:
                s._add(max(4, s.n // 2)); s._opt(); stall_hist = []
        return "fail"

    def commit(s):
        st = s.st
        for B in st.blocks: B.W = B.W.detach(); B.b = B.b.detach()
        own = None
        if s.n:
            st.blocks.append(Blk(s.Wn.detach(), s.bn.detach(), s.cols, list(s.reads), s.t["name"])); own = len(st.blocks) - 1
        head = list(s.reads) + ([own] if own is not None else [])
        st.blocks.append(Blk(s.Wh.detach(), s.bh.detach(), torch.zeros(0, dtype=torch.long), head, s.t["name"], "a"))
        st.tasks[s.t["name"]] = dict(ans=len(st.blocks) - 1, ycols=s.t["ycols"])


def snapshot(st): return [(B.W.detach().clone(), B.b.detach().clone()) for B in st.blocks]


def restore(st, snap):
    for B, (W, b) in zip(st.blocks, snap): B.W, B.b = W.clone(), b.clone()


# ------------------------------------------------------------------ the learner: a rule for choosing, task by task
def learn(tasks, rule, seed, hp=None):
    """rule: 'fresh' (always fresh, frozen) | 'a' (always read everything old, frozen) | 'b' (short trial of fresh vs reuse,
    judged by loss fall per work) | 'c' (start reusing with old weights open + lessons; switch to fresh when old tasks slip)
    | 'open' (always reuse, open, lessons, never switch)."""
    hp = dict(HP, **(hp or {}))
    if rule == "b0": rule = "bcap"; hp["options"] = ("ans0",)      # b0: trial between fresh neurons and a cheap read of old answer neurons
    st = State(); byn = {t["name"]: t for t in tasks}; stages = []; total = total_nc = 0; all_ok = True
    for i, t in enumerate(tasks):
        sd = seed * 1000 + i; rec = dict(task=t["name"], old_neurons=sum(B.n for B in st.blocks)); w0 = w1 = 0; ok = False
        if rule in ("b", "bcap", "fresh_w"): mode = "trial"                       # fresh_w: the same short warm-up trial, but no option to reuse
        elif i == 0 or rule == "fresh": mode = "fresh"
        elif rule == "a": mode = "all"
        elif rule == "a2": mode = "ans"
        else: mode = "open"
        if mode == "trial":
            qs = hp["qtrial"]; tsub = dict(t, x=t["x"][:qs], y=t["y"][:qs], acols=active(t)) if len(t["x"]) > qs else t   # a short trial on a handful of questions
            ats = {"fresh": Frozen(st, tsub, False, hp["n0"], sd, hp)}
            if rule in ("b", "bcap") and i > 0:
                for k in hp["options"]: ats[k] = Frozen(st, tsub, k.rstrip("0"), 0 if k.endswith("0") else hp["n0"], sd, hp)
            fall = {}
            for k, a in ats.items():
                L0 = a.loss(); a.train(hp["trial"]); L1 = a.loss(); fall[k] = np.log(L0 / max(L1, 1e-9)) / max(a.work, 1)
            mode = max(fall, key=fall.get)
            if rule == "bcap" and mode != "fresh" and fall[mode] < hp["margin"] * fall["fresh"]: mode = "fresh"      # reuse only when clearly better
            rec["trial"] = {k: float(v) for k, v in fall.items()}
            w0 += sum(a.work for a in ats.values()); w1 += sum(a.work_nc for a in ats.values())
            att = Frozen(st, t, mode.rstrip("0") if mode != "fresh" else False, 0 if mode.endswith("0") else hp["n0"], sd, hp); w = ats[mode]               # carry the winner's trained numbers over
            att.Wn, att.bn, att.Wh, att.bh = w.Wn.detach().clone(), w.bn.detach().clone(), w.Wh.detach().clone(), w.bh.detach().clone()
            att._opt()
            if rule == "bcap" and mode != "fresh":                                  # a reuse attempt gets a short budget, then fresh neurons
                ok = att.run(hp["reuse_cap"])
                if not ok:
                    w0 += att.work; w1 += att.work_nc; rec["reuse_abandoned_after"] = att.steps; mode = "fresh(after reuse)"
                    att = Frozen(st, t, False, hp["n0"], sd + 500, hp); ok = att.run(hp["max_steps"])
            else: ok = att.run(hp["max_steps"])
        elif mode in ("fresh", "all", "ans"):
            att = Frozen(st, t, mode if mode != "fresh" else False, hp["n0"] if mode == "fresh" else 0, sd, hp); ok = att.run(hp["max_steps"])
        else:                                                             # open
            snap = snapshot(st); att = Open(st, byn, t, hp["n0"], sd, hp)
            res = att.run(hp["max_steps"], K=hp["K"] if rule == "c" else None)
            w0 += att.work; w1 += att.work_nc; rec["lesson_share"] = att.lesson_work / max(att.work, 1)
            if res == "slip":                                             # roll back, take fresh protected neurons
                restore(st, snap); mode = "fresh(after slip)"; rec["slipped_after_steps"] = att.steps
                att = Frozen(st, t, False, hp["n0"], sd + 500, hp); ok = att.run(hp["max_steps"])
            else:
                ok = res == "ok"; mode = "open"; w0 -= att.work; w1 -= att.work_nc
        w0 += att.work; w1 += att.work_nc; total += w0; total_nc += w1
        rec.update(mode=mode, ok=ok, n_new=att.n, n_read=getattr(att, "nr", 0), n_read_ans=sum(st.blocks[j].n for j in getattr(att, "reads", []) if st.blocks[j].kind == "a"), steps=att.steps, compute=w0, compute_nc=w1)
        att.commit(); stages.append(rec)
        if not ok: all_ok = False; break
    fin = all_right(st, tasks[:len(st.tasks)]); allr = all_ok and all(v == 1.0 for v in fin.values()) and len(st.tasks) == len(tasks)
    return dict(rule=rule, stages=stages, all_ok=allr, compute=total, compute_nc=total_nc, memory=memory_of(st),
                per_question={k: task_cost(st, k) for k in st.tasks}, neurons=sum(B.n for B in st.blocks))
