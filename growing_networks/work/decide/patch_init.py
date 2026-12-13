p = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/decide/dl.py"
s = open(p).read()
s = s.replace("initw(r, k, len(s.cols), s.nr)", "initw(r, k, len(s.cols), s.nr)")  # idempotent marker
if "def initw" not in s:
    s = s.replace("r(k, s.nin, sc=0.5)", "initw(r, k, len(s.cols), s.nr)")
    s = s.replace("s.r(k, s.nin, sc=0.5)", "initw(s.r, k, len(s.cols), s.nr)")
    s = s.replace("def active(t):", '''def initw(r, k, n_own, n_old):
    """Incoming weights of k new neurons: 0.5 on the task's own columns (as in round seven), scaled down on old neurons'
    outputs so that many old inputs do not saturate the new neuron."""
    w = r(k, n_own + n_old, sc=0.5)
    if n_old: w[:, n_own:] *= (n_own / n_old) ** 0.5
    return w


def active(t):''', 1)
open(p, "w").write(s)
print("initw" in s, s.count("initw("))
