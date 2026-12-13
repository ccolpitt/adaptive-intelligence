"""sc006 part B: does the pooled-replay recipe carry over to the whole 16-task ladder? Usage: ladder_carry.py SEED... ; prints one line per seed
and writes rows to res/ladder_<seeds>.jsonl (use an out tag as the first argument: ladder_carry.py TAG SEED...).
Ratio = shared network's compute / the summed compute of the 16 separate tuned networks, same ledger (ladder16's l16.py), same seed.
Shared network: ladder16's headline (one layer, 64 neurons, step size 0.1, shared B answer group). Arms: base (lessons on the worst two slipped
old tasks), all (lessons on all old tasks every step), pool256 (each step: new task plus a fresh random sample of 256 old questions from all
old tasks together), pool256_k (pool256 and tests of only 4 old tasks per test, longest untested first, a full test confirms the stage end)."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/ladder16")
import numpy as np, torch
import l16, pick
MY = Path(__file__).resolve().parent
BCE = torch.nn.functional.binary_cross_entropy_with_logits


def seq_pool(order, N, seed, lr, pool_q=256, test_k=None, test_every=10, cap=8000):
    net = l16.Net(order, N, 1, 0.0, seed, True, True); D = l16.data(); work = 0; stages = []; allok = True; rng = np.random.default_rng(seed)
    qc = {t: net.cost(t) / D[t]["q"] for t in order}                      # multiply-adds of one question of task t
    for i, t in enumerate(order):
        old = order[:i]; opt = torch.optim.Adam(net.parameters(), lr=lr)
        wr = {}
        for m in order[:i + 1]: work += net.cost(m); wr[m] = net.wrong(m)
        acc = {m: 1 - wr[m] / D[m]["q"] for m in order[:i + 1]}; done = all(v == 0 for v in wr.values()); s = 0; wn = wo = wt = 0; last = {m: 0 for m in old}
        while not done and s < cap:
            s += 1; opt.zero_grad(); loss = BCE(net(t), D[t]["tgt"]); wn += 3 * net.cost(t)
            if old:
                # sample pool_q questions from all old tasks together
                sizes = np.array([D[m]["q"] for m in old]); tot = sizes.sum(); pick_ = np.sort(rng.choice(tot, min(pool_q, tot), replace=False)); off = np.concatenate([[0], np.cumsum(sizes)])
                parts = []; cnt = 0
                for j, m in enumerate(old):
                    ids = pick_[(pick_ >= off[j]) & (pick_ < off[j + 1])] - off[j]
                    if len(ids): parts.append(BCE(net(m)[ids], D[m]["tgt"][ids], reduction="sum") / (len(ids) * D[m]["O"])); cnt += len(ids); wo += 3 * qc[m] * len(ids)
                # mean over the pooled questions (each task's mean weighted by its share of the pool)
                if parts: loss = loss + sum(p * 1.0 for p in parts) / len(parts)
            loss.backward(); opt.step()
            if s % test_every == 0:
                chosen = list(order[:i + 1]) if (test_k is None or test_k >= len(old)) else [t] + sorted(old, key=lambda m: (acc[m] >= 1.0, last[m]))[:max(test_k, sum(acc[m] < 1.0 for m in old))]
                for m in chosen:
                    wt += net.cost(m); wr[m] = net.wrong(m); acc[m] = 1 - wr[m] / D[m]["q"]
                    if m in last: last[m] = s
                if all(acc[m] == 1.0 for m in order[:i + 1]):
                    if len(chosen) < i + 1:
                        for m in order[:i + 1]:
                            if m not in chosen: wt += net.cost(m); wr[m] = net.wrong(m); acc[m] = 1 - wr[m] / D[m]["q"]
                    if all(acc[m] == 1.0 for m in order[:i + 1]): done = True; break
        work += wn + wo + wt; stages.append(dict(task=t, steps=s, ok=bool(done), work=wn + wo + wt))
        if not done: allok = False; break
    allok = allok and all(net.wrong(m) == 0 for m in order)
    return dict(ok=bool(allok), work=work, stages=stages, steps=sum(x["steps"] for x in stages))


if __name__ == "__main__":
    tag = sys.argv[1]; seeds = [int(a) for a in sys.argv[2:]]
    sep = {t: v[1] for t, v in pick.best_sep().items()}; sh = pick.best_shared("layer1")[1]; out = MY / "res" / f"ladder_{tag}.jsonl"
    done = {json.loads(l)["seed"] for l in open(out)} if out.exists() else set()
    for s in seeds:
        if s in done: continue
        t0 = time.time(); sw = 0; sok = True
        for t in l16.ORDER:
            c = sep[t]; r = l16.fit_alone(t, c["N"], s, layers=c["layers"], lr=c["lr"]); sw += r["work"]; sok &= r["ok"]
        row = dict(seed=s, sep=sw, sep_ok=sok)
        a = l16.fit_sequence(l16.ORDER, sh["N"], s, layers=sh["layers"], lr=sh["lr"]); row["base"] = dict(work=a["work"], ok=a["ok"], steps=a["steps"])
        a = l16.fit_sequence(l16.ORDER, sh["N"], s, layers=sh["layers"], lr=sh["lr"], lessons="all"); row["all"] = dict(work=a["work"], ok=a["ok"], steps=a["steps"])
        a = seq_pool(l16.ORDER, sh["N"], s, sh["lr"], 256); row["pool256"] = dict(work=a["work"], ok=a["ok"], steps=a["steps"])
        a = seq_pool(l16.ORDER, sh["N"], s, sh["lr"], 256, test_k=4); row["pool256_k"] = dict(work=a["work"], ok=a["ok"], steps=a["steps"])
        open(out, "a").write(json.dumps(row) + "\n")
        print(s, "sep %.3g" % sw, " ".join("%s %.2f%s" % (k, row[k]["work"] / sw, "" if row[k]["ok"] else "(WRONG)") for k in ("base", "all", "pool256", "pool256_k")), "%.0fs" % (time.time() - t0), flush=True)
