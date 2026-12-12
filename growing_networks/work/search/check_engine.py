"""Does engine.py agree with the real core Network? Usage: check_engine.py N_STRATEGIES"""
import sys, time
import numpy as np
sys.path.insert(0, '/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/search')
import engine, space, seqs, reference

n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
cap = 400
rng = np.random.default_rng(123)
tot = bad = 0
detail = []
for n_in, K in ((2, 2), (2, 3), (3, 2)):
    G = space.sample(rng, n)
    pool = seqs.POOL_A + seqs.POOL_B if n_in == 2 else None
    sl = seqs.make_sequences(rng, n_in, K, n, pool)
    seeds = rng.integers(0, 10**6, n)
    Ys = np.stack([seqs.Y_for(n_in, s) for s in sl])
    r = engine.run_batch(G, seqs.X_for(n_in), Ys, seeds, cap=cap, keep_state=True)
    for i in range(n):
        g = space.row(G, i)
        ref = reference.run(g, n_in, sl[i], int(seeds[i]), cap)
        same = (np.array_equal(ref['mastered'], r.mastered[i]) and ref['hidden'] == r.hidden[i]
                and ref['conns'] == r.conns[i] and ref['examples'] == r.examples[i]
                and ref['iters'] == r.iters[i])
        core_ok = np.array_equal(ref['core_mastered'], r.mastered[i])
        tot += 1
        if not same or not core_ok:
            bad += 1
            detail.append((n_in, K, i, g['grow_kind'], g['prune'], g['freeze_f'], g['old_mode'],
                           'eng', r.mastered[i].tolist(), r.hidden[i], r.conns[i], r.examples[i], r.iters[i],
                           'ref', ref['mastered'].tolist(), ref['hidden'], ref['conns'], ref['examples'], ref['iters'],
                           'core', ref['core_mastered'].tolist()))
print(f"checked {tot} trials; mismatches {bad}")
for d in detail[:15]:
    print(d)
