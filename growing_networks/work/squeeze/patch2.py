import os
H = os.path.dirname(os.path.abspath(__file__))
e = open(H + "/exp.py").read()
e = e.replace('ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)\n    a = ap.parse_args()', 'ap.add_argument("--seeds", type=int, nargs="*", default=None)\n    a = ap.parse_args()\n    if a.seeds is None: a.seeds = list(range(8300, 8310)) if a.exp == "sq005" else SEEDS')
open(H + "/exp.py", "w").write(e)
