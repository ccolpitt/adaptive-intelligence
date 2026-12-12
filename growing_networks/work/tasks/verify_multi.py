import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from multi_yardstick import *
from common import *
from growing_networks.core.tasks import Task
d = json.load(open(HERE / "multi_k3.json"))["same_ab+same_bc+same_ac+parity3"]["patterns"]
cat = catalogue(pts)
net = Network(3, 4, hidden_squash="tanh", output_squash="tanh")
hid = [net.add_node() for _ in d]
ins = net.input_ids
for h, pat in zip(hid, d):
    cols, sol = cat[tuple(pat)]
    for k, c in enumerate(cols):
        net.add_connection(ins[c], h, 30.0 * float(sol[k]))
    net.bias[net.index(h)] = 30.0 * float(sol[-1])
F = [tuple(p) + tuple(t[i] for t in d) for i, p in enumerate(pts)]
names = ["same_ab", "same_bc", "same_ac", "parity3"]
for o, nm in zip(net.output_ids, names):
    cols, sol = Y.min_support(F, SKILLS[nm])
    for k, c in enumerate(cols):
        src = ins[c] if c < 3 else hid[c - 3]
        net.add_connection(src, o, float(sol[k]))
    net.bias[net.index(o)] = float(sol[-1])
cases = tuple((tuple(bool((p + 1) // 2) for p in pt), tuple(SKILLS[nm][i] > 0 for nm in names)) for i, pt in enumerate(pts))
task = Task("four_skills", 3, 4, cases)
class R:
    key = "signed4"
    def inputs(self, t): return np.array([[1.0 if v else -1.0 for v in i] for i, _ in t.cases])
    def read(self, out): return [tuple(bool(v > 0) for v in r) for r in np.asarray(out)]
print(evaluator.score(net, task, R()), net.size())
