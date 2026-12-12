"""s201: push the scaling test further and ablate the two s200 headline strategies.
Usage: s201.py register | s201.py run PART OUT (PART a: BIG4, b: FIVE) | s201.py report
Strategies come from s200's held-back file (final3_a.json); nothing is re-searched.
Ablations: best_local with the local rule switched off (same genome, global stall test); best_no_backprop with gradient steps."""
import sys, os, json, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import engine3, space3, search3, seqs3, final3, reference2

ID = 's201-local-rule-scales-ablations'
REPS = 5
SETS = {
    'BIG4': (seqs3.make_set(31, 4, [12, 12]), 600, 16),     # 12 four-input skills, up to 16 hidden nodes
    'FIVE': (seqs3.make_set(32, 5, [6, 6]), 800, 16),       # 6 five-input skills (never seen kind of size)
}


def strategies():
    a = json.load(open(HERE / 'final3_a.json'))
    S = a['strategies']
    g = lambda k: dict(S[a['arm_index'][k][0]])
    out = {'best_local': g('best_local'), 'best_global': g('best_global'), 'best_upd2_global': g('best_upd2'),
           'best_no_backprop': g('best_no_backprop'), 'growth_freeze_read': g('growth_freeze_read')}
    out['best_local_switched_off'] = dict(out['best_local'], local=0, grow_kind=1)
    out['best_no_backprop_with_gradient'] = dict(out['best_no_backprop'], upd=0)
    return out


def register():
    from swarm import protocol
    pred = {"all": [
        {"measure": "mastered_big4", "arm": "best_local", "is": ">=", "than_arm": "best_global", "times": 0.9},
        {"measure": "mastered_five", "arm": "best_local", "is": ">=", "than_arm": "best_global", "times": 0.9},
        {"measure": "mastered_big4", "arm": "best_local", "is": ">", "than_arm": "best_local_switched_off", "times": 1.0},
        {"measure": "mastered_big4", "arm": "best_no_backprop", "is": ">=", "value": 0.9},
    ]}
    protocol.register(dict(
        id=ID, agent='search',
        question="Does the local per-node rule found in s200 still hold on 12 four-input skills and on five-input skills, "
                 "and is the local rule (not its other choices) what holds it up? Does the no-backprop learner hold too?",
        hypothesis="The local rule keeps most of the global rule's mastery on larger tasks, and switching it off (same other "
                   "choices) loses mastery. The output-only learner keeps 90% of skills on 12 four-input skills.",
        prediction=pred,
        arms={k: json.dumps(v) for k, v in strategies().items()},
        tasks=["BIG4: seqs3.make_set(31, 4, [12, 12]) cap 600", "FIVE: seqs3.make_set(32, 5, [6, 6]) cap 800"],
        representation="signed, one output per skill",
        seeds=list(range(REPS)),
        budget={"hidden nodes": "hmax x2 (x3 on BIG4), at most 16", "cap": "600 / 800 steps per skill"},
        command="python growing_networks/work/search/s201.py run a s201_a.json (core 7); ... run b s201_b.json (core 15)",
        script="growing_networks/work/search/s201.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator",
                                                "experiment protocol", "verdict calculator"]),
        follows=["s200-search-work-reuse-strength-rules-local"],
    ))
    print('registered')


def run(part, outfile):
    nm = {'a': 'BIG4', 'b': 'FIVE'}[part]
    S, cap, H = SETS[nm]
    st = strategies()
    names = list(st)
    GG = space3.from_rows([st[k] for k in names])
    mult = 3 if nm == 'BIG4' else 2
    GG['hmax'] = np.minimum(GG['hmax'] * mult, H)
    engine3.HCAP = H
    res = {'arms': {k: {} for k in names}, 'agree_core': [0, 0]}
    t0 = time.time()
    for rep in range(REPS):
        o = search3.evaluate(GG, S, cap=cap, rep=rep, keep_state=(rep == 0))
        r = search3.summarize(o)
        if rep == 0:
            for i in range(len(names)):
                for si, (n_in, K, s, sd, rel, lab) in enumerate(S):
                    net = final3.net_from_state(o['states'][(i, si)], n_in, K, H)
                    core = reference2.rescore(net, n_in, s)
                    res['agree_core'][0] += int(abs(core.mean() - o['frac'][i, si]) < 1e-9)
                    res['agree_core'][1] += 1
        for i, k in enumerate(names):
            for m in search3.KEYS:
                res['arms'][k].setdefault(f'{m}_{nm.lower()}', []).append(float(r[m][i]))
        print(nm, 'rep', rep, f'{time.time()-t0:.0f}s', flush=True)
        json.dump(res, open(HERE / outfile, 'w'), indent=1)
    print('done', res['agree_core'], flush=True)


def report():
    from swarm import protocol
    a = json.load(open(HERE / 's201_a.json'))
    b = json.load(open(HERE / 's201_b.json'))
    arms = a['arms']
    for k, v in b['arms'].items():
        arms[k].update(v)
    print(protocol.report(ID, {'arms': arms}, agent='search',
                          notes=f"core agreement BIG4 {a['agree_core']}, FIVE {b['agree_core']}. Signed representation."))


if __name__ == '__main__':
    if sys.argv[1] == 'register':
        register()
    elif sys.argv[1] == 'run':
        run(sys.argv[2], sys.argv[3])
    else:
        report()
