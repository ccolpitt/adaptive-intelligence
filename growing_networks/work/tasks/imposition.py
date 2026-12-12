"""How much does a way of showing numbers already do for the network?

For each representation and each task, ask the exact question: can ONE linear
split of the input nodes (no hidden node) answer all 64 questions? (Exact
rational LP, lp.py.) The number of tasks a representation turns into
'zero hidden nodes' is a measurable form of how much structure the
representation hands over. A representation that makes only 'is it the
same' style questions linear hands over almost nothing about order.
"""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from numtasks import *
from lp import feasible_ge
TASKS = {
 "equal": lambda a,b: a==b, "not_equal": lambda a,b: a!=b,
 "less": lambda a,b: a<b, "less_or_equal": lambda a,b: a<=b,
 "plus_one": lambda a,b: b==a+1, "same_parity": lambda a,b: a%2==b%2,
 "sum_over_7": lambda a,b: a+b>7, "bigger_is_even": lambda a,b: max(a,b)%2==0,
 "a_is_even": lambda a,b: a%2==0, "a_over_3": lambda a,b: a>3,
}
out = {}
for rn, rep in REPS.items():
    out[rn] = {}
    for tn, rule in TASKS.items():
        t = number_task(tn, rule)
        X = rep.inputs(t); y = [1 if c[1][0] else -1 for c in t.cases]
        # scale-free exactness: use scaled integer features (multiples of 1/7 for magnitude -> *7/... ) via Fraction of the decimals
        from fractions import Fraction
        A = [[yi*Fraction(v).limit_denominator(100) for v in row] + [yi] for yi, row in zip(y, X)]
        r = feasible_ge(A, [1]*len(y))
        out[rn][tn] = r is not None
    print(rn, sum(out[rn].values()), [k for k,v in out[rn].items() if v], flush=True)
json.dump(out, open(HERE/'imposition.json','w'), indent=1)
