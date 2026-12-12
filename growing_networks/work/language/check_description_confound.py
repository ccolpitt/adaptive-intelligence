"""Follow-up to l010 (not registered; an analysis of the same networks retrained with the same seeds).
Is the closeness of descriptions only about how many True answers a task has? Compare the description distance with
(a) |number of True answers differs| and (b) the answers-differ distance after removing what (a) explains (rank residual)."""
import sys, numpy as np
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence")
from growing_networks.work.language import descr as D, sched_tasks as T
from growing_networks.work.language.l010_descriptions import NUMS, NT, BASE, SEEDS, TRAIN_STEPS, RATE, spearman, _rank, pair_dists

out = []
for seed in SEEDS:
    rng = np.random.default_rng(BASE + seed)
    perm = rng.permutation(NT)
    tr = [int(i) for i in perm[:32]]
    net = D.Net(NT, d=4, hidden=16, seed=seed)
    D.train(net, tr, NUMS, TRAIN_STEPS, rate=RATE)
    de, raw, fold = pair_dists(net.E, tr)
    ii, jj = np.triu_indices(len(tr), 1)
    pc = np.array([T.bits(NUMS[tr[i]]).sum() for i in range(len(tr))])
    dpop = np.abs(pc[ii] - pc[jj]).astype(float)
    rho_pop = spearman(de, dpop)
    # partial: residual of raw-distance ranks on dpop ranks
    rr, rp = _rank(raw), _rank(dpop)
    b = np.polyfit(rp, rr, 1)
    res = rr - np.polyval(b, rp)
    rho_partial = spearman(de, res)
    # same description-distance vs distance restricted to pairs with equal True-count
    m = dpop == 0
    rho_eq = spearman(de[m], raw[m]) if m.sum() > 10 else float("nan")
    out.append((spearman(de, raw), rho_pop, rho_partial, rho_eq, int(m.sum())))
    print(seed, " ".join(f"{v:+.3f}" if isinstance(v, float) else str(v) for v in out[-1]), flush=True)
a = np.array(out)
print("mean rho_raw %.3f  rho_vs_|True-count difference| %.3f  rho_raw_after_removing_that %.3f  rho_raw_within_equal-True-count pairs %.3f (pairs per seed ~%d)" % (
    a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean(), np.nanmean(a[:, 3]), a[:, 4].mean()))
