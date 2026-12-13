"""scaling: teach3 = the sc2 learner with an option `heads`: each task reads out and is scored on only the answer nodes it uses
(the same thing unrelated's separate networks already get: their cost counts only the task's own answer nodes), so a question of
task t costs hidden-part + len(ycols_t)*(N+1) multiply-adds instead of nout*(N+1). Only the options used by the recipes in
sc005 are kept (pooled or per-task lessons, rotating/sampled tests)."""
from sc2 import *


@torch.no_grad()
def grow_net(net, newN, gseed):
    """Add hidden neurons to both layers without changing what the network computes: new layer-1 neurons get random incoming weights and are
    ignored by layer 2 and the answer layer (zero outgoing weights); new layer-2 neurons likewise."""
    n1n, n2n = split(newN); a1, a2 = n1n - net.n1, n2n - net.n2
    if a1 <= 0 and a2 <= 0: return
    a1, a2 = max(a1, 0), max(a2, 0); g = torch.Generator().manual_seed(gseed); D = net.D
    r = lambda *sh, sc: torch.randn(*sh, generator=g) * sc
    W1 = torch.cat([net.W1.data, r(a1, D, sc=0.5)]); b1 = torch.cat([net.b1.data, torch.zeros(a1)])
    W2 = torch.cat([net.W2.data, torch.zeros(net.n2, a1)], 1); W2 = torch.cat([W2, r(a2, D + net.n1 + a1, sc=0.5)]); b2 = torch.cat([net.b2.data, torch.zeros(a2)])
    Wo = torch.cat([net.Wo.data[:, :net.n1], torch.zeros(net.nout, a1), net.Wo.data[:, net.n1:], torch.zeros(net.nout, a2)], 1)
    net.W1, net.b1, net.W2, net.b2, net.Wo = [torch.nn.Parameter(v) for v in (W1, b1, W2, b2, Wo)]
    net.n1 += a1; net.n2 += a2; net.N = net.n1 + net.n2; net.mask = torch.ones(net.N)


def teach3(tasks, N, seed, lr=0.03, max_steps=4000, test_every=10, n_old=2, lazy=True, init_lessons=True, test_frac=1.0, test_k=None,
           pool_q=0, heads=True, alone_probe=False, rng_seed=0, all_lessons=False, grow_from=None):
    D = tasks[0]["x"].shape[1]; nout = tasks[0]["nout"]; net = make_net(D, nout, N, seed); n1, n2 = net.n1, net.n2
    Nfinal = N; grow_log = []
    if grow_from:
        net = make_net(D, nout, grow_from, seed); N = grow_from
    def costs():
        hid = net.n1 * (D + 1) + net.n2 * (D + net.n1 + 1)
        return {t["name"]: (hid + len(t["ycols"]) * (net.N + 1) if heads else net.connections()) for t in tasks}
    Ct = costs(); Cfull = net.connections()
    Mk = {}
    for t in tasks:
        m = torch.zeros(nout, dtype=torch.bool); m[t["ycols"]] = True if heads else False
        if not heads: m[:] = True
        Mk[t["name"]] = m
    rng = np.random.default_rng(rng_seed + seed); stages = []; all_ok = True

    def wrong(t, xs=None, ys=None):
        xs = t["x"] if xs is None else xs; ys = t["y"] if ys is None else ys
        with torch.no_grad(): return (((net(xs) > 0) != (ys > 0)) & Mk[t["name"]]).any(1)

    for i, t in enumerate(tasks):
        old = tasks[:i]; xn, yn = t["x"], t["y"]; qn = len(xn); rec = dict(task=t["name"])
        if grow_from:
            target = int(round((grow_from + (Nfinal - grow_from) * i / max(1, len(tasks) - 1)) / 2.0) * 2)
            grow_net(net, target, seed * 100 + i); Ct = costs(); grow_log.append(net.N)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        acc = {m["name"]: 1.0 - wrong(m).float().mean().item() for m in old}
        test = qn * Ct[t["name"]] + sum(len(m["x"]) * Ct[m["name"]] for m in old)
        train_new = train_old = 0; slips = 0; ok = False; s = 0; last_tested = {m["name"]: 0 for m in old}
        a0 = 1.0 - wrong(t).float().mean().item()
        if a0 == 1.0 and all(v == 1.0 for v in acc.values()): ok = True
        else:
            lessons = list(old[-n_old:]) if init_lessons else []
            if pool_q and old:
                allx = torch.cat([m["x"] for m in old]); ally = torch.cat([m["y"] for m in old])
                allc = torch.cat([torch.full((len(m["x"]),), float(Ct[m["name"]])) for m in old]); allm = torch.cat([Mk[m["name"]].expand(len(m["x"]), -1) for m in old])
            mn = Mk[t["name"]].expand(qn, -1)
            for s in range(1, max_steps + 1):
                px, py, pm = [xn], [yn], [mn]; cold = 0.0
                if pool_q and old:
                    idx = torch.tensor(rng.choice(len(allx), min(pool_q, len(allx)), replace=False)); px.append(allx[idx]); py.append(ally[idx]); pm.append(allm[idx]); cold = float(allc[idx].sum())
                else:
                    for m in (old if all_lessons else lessons):
                        px.append(m["x"]); py.append(m["y"]); pm.append(Mk[m["name"]].expand(len(m["x"]), -1)); cold += Ct[m["name"]] * len(m["x"])
                x = torch.cat(px); y = torch.cat(py); mk = torch.cat(pm).float()
                opt.zero_grad(); el = torch.nn.functional.binary_cross_entropy_with_logits(net(x), (y > 0).float(), reduction="none")
                ((el * mk).sum() / mk.sum()).backward(); opt.step()
                train_new += 3 * Ct[t["name"]] * qn; train_old += 3 * cold
                if s % test_every == 0:
                    wn = wrong(t); a_new = 1.0 - wn.float().mean().item(); test += Ct[t["name"]] * qn
                    if test_k is None or test_k >= len(old): chosen = list(old)
                    else:
                        slipped = [m for m in old if acc[m["name"]] < 1.0]
                        rest = sorted([m for m in old if acc[m["name"]] >= 1.0], key=lambda m: last_tested[m["name"]])
                        chosen = (slipped + rest)[:max(test_k, len(slipped))]
                    for m in chosen:
                        qm = len(m["x"]); last_tested[m["name"]] = s
                        if test_frac < 1.0:
                            idx = torch.tensor(rng.choice(qm, max(1, int(round(test_frac * qm))), replace=False)); wr = wrong(m, m["x"][idx], m["y"][idx])
                        else: wr = wrong(m)
                        a = 1.0 - wr.float().mean().item(); test += Ct[m["name"]] * len(wr)
                        if acc[m["name"]] == 1.0 and a < 1.0: slips += 1
                        acc[m["name"]] = a
                    if a_new == 1.0 and all(v == 1.0 for v in acc.values()):
                        if test_frac < 1.0 or (test_k is not None and test_k < len(old)):
                            bad = False
                            for m in old:
                                wr = wrong(m); test += Ct[m["name"]] * len(wr); a = 1.0 - wr.float().mean().item()
                                if a < 1.0: bad = True; acc[m["name"]] = a; slips += 1
                            if not bad: ok = True; break
                        else: ok = True; break
                    lessons = [m for m in sorted(old, key=lambda m: acc[m["name"]])[:n_old] if (acc[m["name"]] < 1.0 or not lazy)]
        rec.update(steps=s, ok=ok, train_new=train_new, train_old=train_old, test=test, extra=0, slips=slips, first_new=None, compute=train_new + train_old + test)
        if alone_probe: rec["alone_steps"] = alone_steps(t, N, seed, lr)
        stages.append(rec)
        if not ok: all_ok = False; break
    final = {t["name"]: 1.0 - wrong(t).float().mean().item() for t in tasks}
    return dict(N=N, C=Cfull, stages=stages, all_ok=all_ok and all(v == 1.0 for v in final.values()), final=final,
                compute=sum(s["compute"] for s in stages), steps=sum(s["steps"] for s in stages), slips=sum(s["slips"] for s in stages))
