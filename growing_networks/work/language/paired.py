"""Paired comparison helper: mean difference over the same sequences, with a standard error and a bootstrap 95% interval."""
import numpy as np


def paired(rows, K, a, b, key, share=False, boot=2000, seed=0):
    ra = {x["q"]: x for x in rows if x["K"] == K and x["sched"] == a}
    rb = {x["q"]: x for x in rows if x["K"] == K and x["sched"] == b}
    qs = sorted(set(ra) & set(rb))
    f = (lambda x: x[key] / x["K"]) if share else (lambda x: x[key])
    d = np.array([f(ra[q]) - f(rb[q]) for q in qs], float)
    rng = np.random.default_rng(seed)
    bs = [rng.choice(d, len(d)).mean() for _ in range(boot)]
    return dict(n=len(d), mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                wins=int((d > 0).sum()), losses=int((d < 0).sum()))
