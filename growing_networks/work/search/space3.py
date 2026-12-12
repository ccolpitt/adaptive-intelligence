"""Round three strategy family: space2 plus how strengths change (upd), noise size, and a one-rule-everywhere switch (local)."""
import numpy as np
import space2

CHOICES = dict(space2.CHOICES)
CHOICES.update({
    # upd: 0 gradient, 1 per-connection step with memory, 2 sign of pull only, 3 delta rule at outputs only (hidden fixed),
    # 4 = 3 + node perturbation on hidden, 5 = delta at outputs + half gradient/half perturbation on hidden,
    # 6 perturbation everywhere (no error signal at all)
    'upd': [0, 1, 2, 3, 4, 5, 6],
    'noise_sd': [0.05, 0.2],
    'local': [0, 1],                  # 1: no stall test; one rule at every unit every 5 steps
    'l_theta': [0.7, 0.85, 1.0],
    'l_age': [10, 20, 50, 100, 200],
    'l_idle': [0.02, 0.1, 0.3],
    'l_dep': [0.1, 0.3, 1.0],
    'l_remove': [0, 1],
    'recycle': [0, 1],
})
RATE_RANGE = space2.RATE_RANGE
NAMES = ['rate'] + list(CHOICES)
UPD_NAMES = {0: 'gradient', 1: 'step-memory', 2: 'sign-only', 3: 'delta(out)+fixed hidden', 4: 'delta(out)+perturb(hidden)',
             5: 'delta(out)+half-grad/half-perturb hidden', 6: 'perturbation only'}


def sample(rng, n, upd_choices=None):
    G = {'rate': np.exp(rng.uniform(np.log(RATE_RANGE[0]), np.log(RATE_RANGE[1]), n))}
    for k, v in CHOICES.items():
        G[k] = np.asarray(v)[rng.integers(0, len(v), n)]
    if upd_choices is not None:
        G['upd'] = np.asarray(upd_choices)[rng.integers(0, len(upd_choices), n)]
    return fix(G)


def fix(G):
    """Rules 3, 4, 6 must not read a gradient anywhere: no gate, no pulled connections, no local pull test."""
    G = {k: np.array(v) for k, v in G.items()}
    nograd = np.isin(G['upd'], (3, 4, 6))
    G['gate'] = np.where(nograd, 0, G['gate'])
    G['grow_kind'] = np.where(nograd & (G['grow_kind'] == 2), 1, G['grow_kind'])
    G['local'] = np.where(nograd, 0, G['local'])
    return G


def take(G, idx):
    return {k: np.asarray(v)[idx] for k, v in G.items()}


def row(G, i):
    return {k: (v[i].item() if hasattr(v[i], 'item') else v[i]) for k, v in G.items()}


def from_rows(rows):
    return fix({k: np.array([r[k] for r in rows]) for k in NAMES})
