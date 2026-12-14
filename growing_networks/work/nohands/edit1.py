p='nh_exp.py'; s=open(p).read()
old=s[s.index("def sums_task"):s.index("EXPS = dict")]
new='''def sums_task(seed, held=1 / 3, V=8, enc="num"):
    """a+b for digits 0..7 (64 questions, a random third held back). enc 'num': a and b are two scalar inputs (value/7) and the answer is
    a thermometer (is the sum at least k, k=1..14): a rule 'add' is within reach of one neuron. enc 'onehot': one-hot digits, one-hot sum."""
    pairs = [(a, b) for a in range(V) for b in range(V)]; rng = np.random.default_rng(seed); perm = rng.permutation(len(pairs))
    nh = int(round(len(pairs) * held)); idx_h, idx_t = perm[:nh], perm[nh:]
    def make(ix):
        if enc == "num":
            x = torch.tensor([[pairs[i][0] / 7, pairs[i][1] / 7] for i in ix], dtype=torch.float32)
            y = torch.tensor([[1.0 if sum(pairs[i]) >= k else -1.0 for k in range(1, 15)] for i in ix])
            return x, y
        x = torch.zeros(len(ix), 2 * V); y = -torch.ones(len(ix), 2 * V - 1)
        for r, i in enumerate(ix):
            a, b = pairs[i]; x[r, a] = 1; x[r, V + b] = 1; y[r, a + b] = 1
        return x, y
    xt, yt = make(idx_t); xh, yh = make(idx_h)
    return dict(name="sums", slot=0, x=xt, y=yt, cols=list(range(xt.shape[1]))), (xh, yh)


def e3(seed, hp):
    out = {}
    for enc in ("num", "onehot"):
        t, (xh, yh) = sums_task(seed, enc=enc); D, no = t["x"].shape[1], t["y"].shape[1]
        for arm, h in (("grown", dict(n0=1, grow=1, wd=0.0)), ("big", dict(n0=64, grow=0, wd=0.0))):
            L = Learner([t], D, 0, no, seed, dict(hp, prune=False, remove_idle=False, max_steps=4000, **h), use_gate=False); r = L.run(); net = L.net
            with torch.no_grad(): o = net(xh); ah = ((o > 0) == (yh > 0)).all(1).float().mean().item()
            out[f"{arm}_{enc}"] = dict(train_right=r["final"]["sums"], heldback_right=ah, H=net.H, ledger=r["ledger"], seconds=r["seconds"])
    return out


'''
s=s.replace(old,new)
# sep_full arm
s=s.replace('''def sep_run(tasks, D, nout, seed, hp):''','''def sep_run(tasks, D, nout, seed, hp, full=False):''')
s=s.replace('''        v, d, no = separate_view(t, D, nout)
''','''        v, d, no = (dict(t, slot=0, cols=list(range(D))), D, nout) if full else separate_view(t, D, nout)
''')
s=s.replace('''    sep, nets, views = sep_run(tasks, D, nout, seed, hp)
    costs''','''    sep, nets, views = sep_run(tasks, D, nout, seed, hp); sepf, _, _ = sep_run(tasks, D, nout, seed, hp, full=True)
    costs''')
s=s.replace('''sep_params=sep["params"],
''','''sep_params=sep["params"], sepf_ok=sepf["ok"], sepf_H=sepf["H"], sepf_ledger=sepf["ledger"], sepf_seconds=sepf["seconds"], sepf_params=sepf["params"],
''')
open(p,'w').write(s)
