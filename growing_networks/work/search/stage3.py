"""Stage two of s200: the best N distinct strategies under score A and under score B (union), plus the best N/4 of
each strength rule and of the local rule (so every kind is represented), re-scored on the SAME found-on sequences with
fresh network seeds. Usage: stage3.py PROC "REPS" [N]. Writes out3/stage3_p{PROC}.npz."""
import sys, os, glob, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import space3, search3


def load_all():
    Gs, Rs = [], []
    for f in sorted(glob.glob(os.path.join(search3.OUT, 'p*_c*.npz'))):
        G, r = search3.load(f)
        Gs.append(G)
        Rs.append(r)
    G = {k: np.concatenate([g[k] for g in Gs]) for k in Gs[0]}
    r = {k: np.concatenate([x[k] for x in Rs]) for k in Rs[0]}
    return G, r


def pick(G, r, N):
    order = []
    seen = set()

    def add(idx, lim):
        c = 0
        for i in idx:
            if c >= lim:
                break
            if i not in seen:
                seen.add(i)
                order.append(i)
            c += 1
    add(search3.rank_key(r, 'A'), N)
    add(search3.rank_key(r, 'B'), N)
    for u in range(7):
        m = np.nonzero(G['upd'] == u)[0]
        sub = {k: v[m] for k, v in r.items()}
        add(m[search3.rank_key(sub, 'A')], N // 4)
    m = np.nonzero(G['local'] == 1)[0]
    sub = {k: v[m] for k, v in r.items()}
    add(m[search3.rank_key(sub, 'A')], N // 4)
    return np.array(order)


if __name__ == '__main__':
    proc = int(sys.argv[1])
    reps = [int(x) for x in sys.argv[2].split(',')]
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    G, r = load_all()
    order = pick(G, r, N)
    GG = space3.take(G, order)
    out = {k: [] for k in search3.KEYS}
    t0 = time.time()
    for rep in reps:
        s = search3.summarize(search3.evaluate(GG, search3.FOUND, rep=rep))
        for k in search3.KEYS:
            out[k].append(s[k])
        print('rep', rep, len(order), f'{time.time()-t0:.0f}s', flush=True)
    np.savez(os.path.join(search3.OUT, f'stage3_p{proc}.npz'), order=order, reps=np.array(reps),
             **{k: np.array(v) for k, v in out.items()})
    print('done', flush=True)
