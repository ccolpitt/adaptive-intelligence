"""s202: aim the search at wall one (the one-question-wrong plateau). Found-on: six of gr019's twelve functions, learned
alone (three the growth rule never masters, three it always masters). Held back: the other six, same split.
Strategies: the 757 s200 stage-two strategies plus 2,243 random draws from space3 (default_rng(2020)).
Ranking: mastery tier (0.02), then least work (connection uses, tests included) - no mastery-only score.
Usage: s202.py register | s202.py search PROC | s202.py stage PROC | s202.py final PROC | s202.py report"""
import sys, os, json, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import engine3, space3, search3, stage3, final3, reference2

ID = 's202-search-at-wall-one'
OUT = HERE / 'out3w'
OUT.mkdir(exist_ok=True)
FOUND_F = [75, 22, 100, 90, 27, 111]
HELD_F = [137, 97, 214, 105, 202, 172]
CAP = 1000
FOUND = [(3, 1, (f,), 81_000 + q, False, f'f{f}') for q, f in enumerate(FOUND_F)]
HELD = [(3, 1, (f,), 82_000 + q, False, f'f{f}') for q, f in enumerate(HELD_F)]


def pool():
    G, r1 = stage3.load_all()
    order = np.load(search3.OUT / 'stage3_p0.npz')['order'] if isinstance(search3.OUT, Path) else \
        np.load(os.path.join(search3.OUT, 'stage3_p0.npz'))['order']
    A = space3.take(G, order)
    B = space3.sample(np.random.default_rng(2020), 2243)
    return {k: np.concatenate([np.asarray(A[k]), np.asarray(B[k])]) for k in space3.NAMES}


def half(n, proc):
    return np.arange(n)[proc::2]


def register():
    from swarm import protocol
    pred = {"all": [
        {"measure": "mastered_held", "arm": "best_found", "is": ">=", "value": 0.8},
        {"measure": "mastered_held_failing", "arm": "best_found", "is": ">=", "value": 0.67},
        {"measure": "mastered_held", "arm": "best_found", "is": ">", "than_arm": "growth_freeze_read", "times": 1.0},
    ]}
    protocol.register(dict(
        id=ID, agent='search',
        question="Can search over strategies (including the new strength rules) find one that breaks the one-question-wrong "
                 "plateau on held-back three-input functions, ranked on mastery and then work?",
        hypothesis="Noise in the strength changes (perturbation rules) or sign-only steps escape the flat output; a strategy "
                   "found on three plateau functions masters most of three others.",
        prediction=pred,
        arms={"best_found": "best by stage two (3 fresh seeds) on the six found-on functions, mastery tier then work",
              "top5_found": "five best by stage two", "growth_freeze_read": "round two rendering, gradient steps",
              "s200 arms": "best_local, best_global, best_no_backprop from s200, unchanged"},
        tasks=[f"found-on: gr019 functions {FOUND_F} alone, cap {CAP}", f"held back: {HELD_F} alone, cap {CAP}",
               "HB3 sequences from s200 to check the winners still learn sequences"],
        representation="signed, one output",
        seeds=[0, 1, 2, 3, 4],
        budget={"strategies": 3000, "found-on": "1 seed, then best 120 on 3 fresh seeds", "cap": CAP},
        command="s202.py search 0|1; s202.py stage 0|1; s202.py final 0|1; s202.py report",
        script="growing_networks/work/search/s202.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator",
                                                "experiment protocol", "verdict calculator"]),
        follows=["s200-search-work-reuse-strength-rules-local"],
    ))
    print('registered')


def search(proc):
    G = pool()
    idx = half(len(G['rate']), proc)
    GG = space3.take(G, idx)
    t0 = time.time()
    r = search3.summarize(search3.evaluate(GG, FOUND, cap=CAP))
    np.savez(OUT / f'search_p{proc}.npz', idx=idx, **{k: r[k] for k in search3.KEYS})
    print('done', time.time() - t0, flush=True)


def stage1():
    G = pool()
    zs = [np.load(OUT / f'search_p{p}.npz') for p in (0, 1)]
    idx = np.concatenate([z['idx'] for z in zs])
    r = {k: np.concatenate([z[k] for z in zs]) for k in search3.KEYS}
    return G, idx, r


def stage(proc):
    G, idx, r = stage1()
    top = idx[search3.rank_key(r, 'A')[:120]]
    GG = space3.take(G, top)
    reps = [1, 2] if proc == 0 else [3]
    out = {k: [] for k in search3.KEYS}
    for rep in reps:
        s = search3.summarize(search3.evaluate(GG, FOUND, cap=CAP, rep=rep))
        for k in search3.KEYS:
            out[k].append(s[k])
    np.savez(OUT / f'stage_p{proc}.npz', top=top, **{k: np.array(v) for k, v in out.items()})
    print('done', flush=True)


def chosen():
    G = pool()
    zs = [np.load(OUT / f'stage_p{p}.npz') for p in (0, 1)]
    top = zs[0]['top']
    r2 = {}
    for k in search3.KEYS:
        v = np.concatenate([z[k] for z in zs])
        r2[k] = np.exp(np.log(np.maximum(v, 1)).mean(0)) if k == 'work' else v.mean(0)
    k = search3.rank_key(r2, 'A')
    rows = {f'top{q}': space3.row(G, int(top[k[q]])) for q in range(5)}
    a = json.load(open(HERE / 'final3_a.json'))
    S = a['strategies']
    for nm in ('best_local', 'best_global', 'best_no_backprop', 'growth_freeze_read'):
        rows[nm] = dict(S[a['arm_index'][nm][0]])
    return rows, {kk: [float(x) for x in v[k[:5]]] for kk, v in r2.items()}


def final(proc):
    rows, st2 = chosen()
    names = list(rows)
    GG = space3.from_rows([rows[n] for n in names])
    if proc == 0:
        sets = [('held', HELD, CAP)]
    else:
        sets = [('hb3', final3.sets()['HB3'][0], 300)]
    res = {'names': names, 'stage2_top5': st2, 'rows': rows, 'per': {}, 'agree': [0, 0]}
    for nm, S, cap in sets:
        for rep in range(5):
            o = search3.evaluate(GG, S, cap=cap, rep=rep, keep_state=(rep == 0))
            if rep == 0:
                for i in range(len(names)):
                    for si, (n_in, K, s, sd, rel, lab) in enumerate(S):
                        net = final3.net_from_state(o['states'][(i, si)], n_in, K, engine3.HCAP)
                        core = reference2.rescore(net, n_in, s)
                        res['agree'][0] += int(abs(core.mean() - o['frac'][i, si]) < 1e-9)
                        res['agree'][1] += 1
            r = search3.summarize(o)
            fail = o['frac'][:, :3].mean(1)
            for i, n in enumerate(names):
                d = res['per'].setdefault(n, {})
                for k in search3.KEYS:
                    d.setdefault(f'{k}_{nm}', []).append(float(r[k][i]))
                if nm == 'held':
                    d.setdefault('mastered_held_failing', []).append(float(fail[i]))
            print(nm, rep, flush=True)
    json.dump(res, open(HERE / f's202_final_p{proc}.json', 'w'), indent=1)
    print('done', res['agree'], flush=True)


def report():
    from swarm import protocol
    a = json.load(open(HERE / 's202_final_p0.json'))
    b = json.load(open(HERE / 's202_final_p1.json'))
    arms = {}
    for n in a['names']:
        arms[n] = dict(a['per'][n], **b['per'][n])
    arms['best_found'] = arms['top0']
    arms['top5_found'] = {k: [float(np.mean([arms[f'top{q}'][k][r] for q in range(5)])) for r in range(5)]
                          for k in arms['top0']}
    print(protocol.report(ID, {'arms': arms}, agent='search',
                          notes=f"core agreement held {a['agree']}, HB3 {b['agree']}. Signed representation."))


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'register':
        register()
    elif c == 'search':
        search(int(sys.argv[2]))
    elif c == 'stage':
        stage(int(sys.argv[2]))
    elif c == 'final':
        final(int(sys.argv[2]))
    else:
        report()
