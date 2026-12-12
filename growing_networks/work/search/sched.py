"""Schedule-only search (brief item 7): the network rule is fixed, only what to
practise and how fast to move on is searched. Exhaustive (the space is small).

Usage: sched.py     -> sched_results.json, sched_summary.txt
Sequences: random functions of 2 inputs (all 14 non-constant ones), 2 tasks and 3 tasks,
30 sequences each x 3 seeds. 'cap' = iterations a task may take before the next one is
brought in (if it is not yet mastered). Old unmastered tasks stay in the practice mix
according to the schedule.
"""
import sys, os, json, itertools, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import space, seqs, search

NETRULES = {
    'grow_big_init': dict(rate=0.5, init_scale=0.3, grow_kind=1, deep=0, tgt_all=1, grow_scale=1.0, hmax=6,
                          win=100, drop=0.01, thaw=0, freeze_f=1.0, prune=0),
    'g000': dict(rate=0.5, init_scale=0.1, grow_kind=1, deep=0, tgt_all=1, grow_scale=0.1, hmax=6,
                 win=200, drop=0.01, thaw=0, freeze_f=1.0, prune=0),
}
CAPS = [50, 100, 200, 400, 800]
ALL14 = [n for n in range(1, 15)]


def schedules():
    out = []
    for reuse in (0, 1):
        out.append(dict(reuse=reuse, old_mode=0, r=0.1, P=2))
        out.append(dict(reuse=reuse, old_mode=4, r=0.1, P=2))
        for r in (0.1, 0.25, 0.5, 1.0):
            out.append(dict(reuse=reuse, old_mode=1, r=r, P=2))
            out.append(dict(reuse=reuse, old_mode=2, r=r, P=2))
            for P in (2, 4, 8, 16, 32):
                out.append(dict(reuse=reuse, old_mode=3, r=r, P=P))
    return out


def main():
    rng = np.random.default_rng(2024)
    S = []
    for K in (2, 3):
        for q, s in enumerate(seqs.make_sequences(rng, 2, K, 30, ALL14)):
            for rep in range(3):
                S.append((2, K, s, 50_000 + K * 1000 + q * 10 + rep))
    sc = schedules()
    results = []
    t0 = time.time()
    for name, rule in NETRULES.items():
        G = space.from_rows([dict(rule, **s) for s in sc])
        for cap in CAPS:
            m = search.evaluate(G, S, cap=cap)
            for i, s in enumerate(sc):
                results.append(dict(netrule=name, cap=cap, **s, mastered=float(m['mastered'][i]),
                                    all_mastered=float(m['full'][i]), 
                                    examples_norm=float(m['ex'][i]), hidden=float(m['hidden'][i]),
                                    conns=float(m['conns'][i])))
            print(name, cap, f'{time.time()-t0:.0f}s', flush=True)
    json.dump(results, open(os.path.join(HERE, 'sched_results.json'), 'w'))
    lines = []
    for name in NETRULES:
        R = [r for r in results if r['netrule'] == name]
        lines.append(f'== network rule {name}: {len(R)} (schedule, cap, reuse) configurations x {len(S)} trials')
        for cap in CAPS:
            Rc = [r for r in R if r['cap'] == cap]
            best = max(Rc, key=lambda r: (r['all_mastered'], -r['examples_norm']))
            lines.append(f'cap {cap}: best all-tasks-mastered {best["all_mastered"]:.3f} '
                         f'(mastered share {best["mastered"]:.3f}, examples_norm {best["examples_norm"]:.3f}, '
                         f'hidden {best["hidden"]:.2f}) with old_mode={best["old_mode"]} r={best["r"]} P={best["P"]} reuse={best["reuse"]}; '
                         f'mean over all schedules {np.mean([r["all_mastered"] for r in Rc]):.3f}')
        for mode in range(5):
            Rm = [r for r in R if r['old_mode'] == mode]
            lines.append(f'  old_mode {mode}: mean all-mastered {np.mean([r["all_mastered"] for r in Rm]):.3f}, '
                         f'mean examples_norm {np.mean([r["examples_norm"] for r in Rm]):.3f}')
        for P in (2, 4, 8, 16, 32):
            Rp = [r for r in R if r['old_mode'] == 3 and r['P'] == P]
            lines.append(f'  revisit one step in {P}: mean all-mastered {np.mean([r["all_mastered"] for r in Rp]):.3f}, '
                         f'examples_norm {np.mean([r["examples_norm"] for r in Rp]):.3f}')
        for reuse in (0, 1):
            Rr = [r for r in R if r['reuse'] == reuse]
            lines.append(f'  reuse hidden nodes for new task={reuse}: mean all-mastered {np.mean([r["all_mastered"] for r in Rr]):.3f}')
    open(os.path.join(HERE, 'sched_summary.txt'), 'w').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
