"""Tables for s200: stage agreement, held-back arms, and the registered results."""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import search3, stage3, final3, space3


class _R:
    pass


def spearmanr(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    o = _R(); o.correlation = float(np.corrcoef(rx, ry)[0, 1]); return o

G, r1, order, r2, zs = final3.stage2_table()
r1s = {k: v[order] for k, v in r1.items()}


def pos(r, which):
    k = search3.rank_key(r, which)
    p = np.empty(len(k))
    p[k] = np.arange(len(k))
    return p


out = {}
for w in 'AB':
    rho = spearmanr(pos(r1s, w), pos(r2, w)).correlation
    # agreement between the two fresh-seed halves (reps 1,2 vs 3,4)
    h = [{k: z[k].mean(0) if k != 'work' else np.exp(np.log(np.maximum(z[k], 1)).mean(0)) for k in search3.KEYS} for z in zs]
    rho_h = spearmanr(pos(h[0], w), pos(h[1], w)).correlation
    top1 = set(search3.rank_key(r1s, w)[:50])
    top2 = set(search3.rank_key(r2, w)[:50])
    out[w] = dict(stage1_vs_stage2=rho, half_vs_half=rho_h, top50_overlap=len(top1 & top2))
    print(w, out[w])
print('n stage two', len(order), 'n stage one', len(r1['work']))
print('mastered stage1 vs stage2 (pearson)', np.corrcoef(r1s['mastered'], r2['mastered'])[0, 1])

a = json.load(open(os.path.join(HERE, 'final3_a.json')))
b = json.load(open(os.path.join(HERE, 'final3_b.json')))
arms = a['arms']
for k, v in b['arms'].items():
    arms[k].update(v)
S = a['strategies']
print()
hdr = ['arm', 'upd', 'local', 'mast HB3', 'all HB3', 'work HB3', 'conn', 'hidden', 'excess', 'shared', 'mast HB4', 'shared HB4',
       'mast WALL', 'hid WALL', 'mast SCALE', 'work SCALE', 'hid SCALE', 'shared SCALE']
print(' | '.join(hdr))
m = lambda x: float(np.mean(x))
for an, d in arms.items():
    idx = a['arm_index'][an]
    ups = ','.join(sorted({str(S[i]['upd']) for i in idx}))
    loc = ','.join(sorted({str(S[i]['local']) for i in idx}))
    print(' | '.join([an, ups, loc] + ['%.3f' % m(d['mastered_hb3']), '%.2f' % m(d['all_share_hb3']), '%.0f' % m(d['work_hb3']),
                                       '%.1f' % m(d['conn_hb3']), '%.2f' % m(d['hidden_hb3']), '%.2f' % m(d['excess_hb3']),
                                       '%.2f' % m(d['shared_hb3']), '%.3f' % m(d['mastered_hb4']), '%.2f' % m(d['shared_hb4']),
                                       '%.3f' % m(d['mastered_wall']), '%.2f' % m(d['hidden_wall']),
                                       '%.3f' % m(d['mastered_scale']), '%.0f' % m(d['work_scale']), '%.2f' % m(d['hidden_scale']),
                                       '%.2f' % m(d['shared_scale'])]))
json.dump(dict(agreement=out, arms=arms), open(os.path.join(HERE, 's200_results.json'), 'w'), indent=1)
