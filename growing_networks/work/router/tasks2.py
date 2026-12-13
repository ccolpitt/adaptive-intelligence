"""The round-seven task set: three skills, 8 tasks each, on 8 input bits (a = first four, b = last four). Each task needs several hidden
neurons alone (pilot: 4 to 10)."""
import numpy as np
import torch
from rlib import A, B, BITS, pm

M_SLOTS = [5, 6, 7, 9, 11]


def _block(m=None, k=None, mask=None):
    c = np.zeros(11, dtype=np.float32)
    if mask is not None:
        for i in range(8):
            c[i] = 1.0 if i in mask else -1.0
        return c
    c[:5] = pm(np.array([m == s for s in M_SLOTS]))
    c[5:] = pm(np.arange(1, 7) <= k)
    return c


PROD_MK = [(5, 2), (5, 3), (6, 2), (6, 3), (6, 4), (7, 2), (7, 3), (7, 4)]
SUM_MK = [(5, 2), (5, 3), (7, 3), (7, 4), (9, 4), (9, 5), (11, 5), (11, 6)]
MASKS = [(0, 1, 2, 3, 4, 5), (2, 3, 4, 5, 6, 7), (0, 1, 2, 5, 6, 7), (0, 2, 3, 4, 6, 7), (0, 1, 3, 4, 5, 6, 7), (0, 1, 2, 3, 4, 5, 6),
         (1, 2, 3, 4, 5, 6, 7), (0, 1, 2, 3, 5, 6, 7)]


def make_tasks2(skills=(0, 1, 2)):
    names, Y, skill, code, meta = [], [], [], [], []
    if 0 in skills:
        for (m, k) in PROD_MK:
            names.append(f"prod_mod{m}_ge{k}"); Y.append(pm(((A * B) % m) >= k)); skill.append(0)
            code.append(np.concatenate([[1, -1, -1], _block(m, k)])); meta.append((m, k))
    if 1 in skills:
        for (m, k) in SUM_MK:
            names.append(f"sum_mod{m}_ge{k}"); Y.append(pm(((A + B) % m) >= k)); skill.append(1)
            code.append(np.concatenate([[-1, 1, -1], _block(m, k)])); meta.append((m, k))
    if 2 in skills:
        for mk in MASKS:
            names.append("par_" + "".join(map(str, mk))); Y.append(pm(BITS[:, list(mk)].sum(1) % 2 == 1)); skill.append(2)
            code.append(np.concatenate([[-1, -1, 1], _block(mask=mk)])); meta.append(mk)
    return dict(names=names, Y=torch.tensor(np.stack(Y)), skill=np.array(skill), code=torch.tensor(np.stack(code).astype(np.float32)), meta=meta)
