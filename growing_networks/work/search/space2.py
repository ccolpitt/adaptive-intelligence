"""The strategy family: a genome is a dict of choices. See STRATEGY.md."""
import numpy as np

CHOICES = {
    'init_scale': [0.05, 0.1, 0.3, 1.0],
    'reuse': [0, 1],                       # connect existing hidden nodes to a new task's output
    'old_mode': [0, 1, 2, 3, 4],           # 0 new only,1 mixed,2 only when slipped,3 every P steps,4 lowest score
    'r': [0.1, 0.25, 0.5, 1.0],
    'P': [2, 4, 8, 16, 32],
    'grow_kind': [0, 1, 2],                # 0 none, 1 add node, 2 add node, then pulled connections
    'deep': [0, 1],                        # new node also fed by earlier hidden nodes
    'tgt_all': [0, 1],                     # new node feeds all introduced outputs / only current
    'grow_scale': [0.1, 0.3, 1.0],
    'hmax': [1, 2, 3, 4, 6],
    'win': [10, 20, 50, 100, 200, 400],
    'drop': [0.001, 0.01, 0.05],
    'thaw': [0, 1],
    'freeze_f': [1.0, 0.5, 0.2, 0.05, 0.0],
    'prune': [0, 1, 2],
    'grow_init': [0, 1],                   # 0 random start, 1 aligned with remaining error
    'gate': [0, 1],                        # grow only if the size of the correction is not rising
}
RATE_RANGE = (0.05, 3.0)                   # log-uniform
NAMES = ['rate'] + list(CHOICES)
SIZE_DISCRETE = int(np.prod([len(v) for v in CHOICES.values()]))


def sample(rng, n):
    G = {'rate': np.exp(rng.uniform(np.log(RATE_RANGE[0]), np.log(RATE_RANGE[1]), n))}
    for k, v in CHOICES.items():
        G[k] = np.asarray(v)[rng.integers(0, len(v), n)]
    return G


def take(G, idx):
    return {k: np.asarray(v)[idx] for k, v in G.items()}


def row(G, i):
    return {k: (v[i].item() if hasattr(v[i], 'item') else v[i]) for k, v in G.items()}


def from_rows(rows):
    return {k: np.array([r[k] for r in rows]) for k in NAMES}


def mutate(rng, rows, p=0.15):
    out = []
    for r in rows:
        r = dict(r)
        for k, v in CHOICES.items():
            if rng.random() < p:
                r[k] = v[rng.integers(len(v))]
        if rng.random() < p:
            r['rate'] = float(np.clip(r['rate'] * np.exp(rng.normal(0, 0.4)), *RATE_RANGE))
        out.append(r)
    return out


def crossover(rng, a, b):
    return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}


def describe(r):
    s = []
    s.append(f"gradient step {r['rate']:.2f}; new outputs start at scale {r['init_scale']}"
             + ("; new tasks reuse existing hidden nodes" if r['reuse'] else ""))
    om = {0: "practise only the new task", 1: f"mix old tasks at weight {r['r']} always",
          2: f"practise an old task (weight {r['r']}) only while it has slipped",
          3: f"revisit old tasks (weight {r['r']}) one step in {r['P']}",
          4: "practise whichever task currently scores lowest"}[r['old_mode']]
    s.append(om)
    if r['grow_kind'] == 0:
        s.append("never grows")
    else:
        s.append(f"after {r['win']} steps with error not down {r['drop']:.1%}: add a node "
                 f"(max {r['hmax']}, scale {r['grow_scale']}, "
                 f"{'fed by earlier hidden too' if r['deep'] else 'fed by inputs'}, "
                 f"{'feeds all tasks' if r['tgt_all'] else 'feeds only current task'})"
                 + ("; later stalls add the missing connection with the strongest pull" if r['grow_kind'] == 2 else ""))
    s.append("freeze plasticity x%g of what a mastered task depends on" % r['freeze_f'] if r['freeze_f'] < 1 else "no freezing")
    if r['thaw']:
        s.append("unfreeze when stalled")
    s.append({0: "no pruning", 1: "after mastery remove hidden nodes nobody needs",
              2: "after mastery remove unneeded nodes and up to 6 weakest connections"}[r['prune']])
    return "; ".join(s)
