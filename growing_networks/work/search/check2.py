"""Does engine2 agree with the real core Network (reference2)? Usage: check2.py N"""
import sys
import numpy as np
sys.path.insert(0, '/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/search')
import engine2, space2, seqs2, seqs_r2, reference2

n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
cap = 300
rng = np.random.default_rng(321)
tot = bad = 0
for n_in, K in ((4, 2), (3, 2), (3, 3)):
    G = space2.sample(rng, n)
    S = seqs_r2.make_set(int(rng.integers(1000)), n_in, n // 2, 0, n - n // 2, 0) if K == 2 else \
        seqs_r2.make_set(int(rng.integers(1000)), n_in, 0, n // 2, 0, n - n // 2)
    seeds = rng.integers(0, 10**6, n)
    Ys = np.stack([seqs2.Y_for(n_in, s[2]) for s in S])
    r = engine2.run_batch(G, seqs2.X_for(n_in), Ys, seeds, cap=cap)
    for i in range(n):
        g = space2.row(G, i)
        ref = reference2.run(g, n_in, S[i][2], int(seeds[i]), cap)
        same = (np.array_equal(ref['mastered'], r.mastered[i]) and ref['hidden'] == r.hidden[i]
                and ref['conns'] == r.conns[i] and ref['examples'] == r.examples[i]
                and ref['iters'] == r.iters[i] and np.array_equal(ref['tex'], r.tex[i]))
        core_ok = np.array_equal(ref['core_mastered'], r.mastered[i])
        tot += 1
        if not (same and core_ok):
            bad += 1
            print('MISMATCH', n_in, K, i, g, 'eng', r.mastered[i], r.hidden[i], r.conns[i], r.examples[i], r.iters[i], r.tex[i],
                  'ref', ref['mastered'], ref['hidden'], ref['conns'], ref['examples'], ref['iters'], ref['tex'], 'core', ref['core_mastered'])
    print('block', n_in, K, 'done; running mismatches', bad, 'of', tot, flush=True)
print(f"checked {tot} trials; mismatches {bad}")
