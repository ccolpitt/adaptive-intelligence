"""s203: which choice of s202's top gradient strategy breaks the plateau? One at a time, each choice of s202 'top1' is set
to the value in s200's best_global (which never masters the plateau functions). Held-back plateau functions of s202
(137, 97, 214) plus the gr019 failing functions used found-on (75, 22, 100), cap 1000, 5 seeds.
Usage: s203.py register | s203.py run | s203.py report"""
import sys, os, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import space3, search3

ID = 's203-what-breaks-the-plateau'
F = [137, 97, 214, 75, 22, 100]
S = [(3, 1, (f,), 83_000 + q, False, f'f{f}') for q, f in enumerate(F)]
GENES = ['rate', 'init_scale', 'reuse', 'old_mode', 'grow_kind', 'deep', 'tgt_all', 'grow_scale', 'hmax', 'win', 'drop',
         'thaw', 'freeze_f', 'prune']


def arms():
    a = json.load(open(HERE / 's202_final_p0.json'))
    top, glob = a['rows']['top1'], a['rows']['best_global']
    out = {'top1': dict(top), 'best_global': dict(glob)}
    for g in GENES:
        if top[g] != glob[g]:
            out[f'top1_but_{g}'] = dict(top, **{g: glob[g]})
    out['global_with_rate_win_drop_of_top1'] = dict(glob, rate=top['rate'], win=top['win'], drop=top['drop'])
    out['global_with_rate_of_top1'] = dict(glob, rate=top['rate'])
    return out


def register():
    from swarm import protocol
    protocol.register(dict(
        id=ID, agent='search',
        question="Which single choice of s202's best gradient strategy is what breaks the one-question-wrong plateau?",
        hypothesis="The small step size (0.16 against 0.56) is what matters: big steps keep the output saturated and flat.",
        prediction={"all": [
            {"measure": "mastered", "arm": "top1_but_rate", "is": "<", "than_arm": "top1", "times": 0.8},
            {"measure": "mastered", "arm": "global_with_rate_of_top1", "is": ">", "than_arm": "best_global", "times": 1.5}]},
        arms={k: json.dumps({g: v[g] for g in GENES}) for k, v in arms().items()},
        tasks=[f"gr019 plateau functions {F} alone, cap 1000"], representation="signed, one output",
        seeds=[0, 1, 2, 3, 4], budget={"cap": 1000},
        command="python growing_networks/work/search/s203.py run", script="growing_networks/work/search/s203.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator",
                                                "experiment protocol", "verdict calculator"]),
        follows=[ "s202-search-at-wall-one"]))
    print('registered')


def run():
    A = arms()
    names = list(A)
    GG = space3.from_rows([A[n] for n in names])
    res = {n: {'mastered': [], 'work': [], 'hidden': []} for n in names}
    for rep in range(5):
        r = search3.summarize(search3.evaluate(GG, S, cap=1000, rep=rep))
        for i, n in enumerate(names):
            for k in ('mastered', 'work', 'hidden'):
                res[n][k].append(float(r[k][i]))
    json.dump(res, open(HERE / 's203.json', 'w'), indent=1)
    for n in names:
        print(n.ljust(36), 'mastered %.3f work %.0f hidden %.2f' % (np.mean(res[n]['mastered']), np.mean(res[n]['work']),
                                                                  np.mean(res[n]['hidden'])))


def report():
    from swarm import protocol
    res = json.load(open(HERE / 's203.json'))
    print(protocol.report(ID, {'arms': res}, agent='search', notes='plateau functions alone; engine3 (matches core); signed.')['verdict'])


if __name__ == '__main__':
    {'register': register, 'run': run, 'report': report}[sys.argv[1]]()
