s = open('r3grow.py').read()
s = s.replace("def boolfun(n, num):", '''REPX = REP          # representation in use (set by run_many / run_joint)
THR = 0.0


def use_rep(name):
    global REPX, THR
    from growing_networks.core import representations
    REPX = {"signed": representations.SIGNED, "zero_one": representations.ZERO_ONE}[name]
    THR = 0.5 if name == "zero_one" else 0.0


def fresh_x(n_in, n_out, rng):
    net = Network(n_in, n_out, output_squash=REPX.output_squash)
    connect_inputs_to_outputs(net, rng)
    return net


def boolfun(n, num):''', 1)
s = s.replace("    sgn = (Y > 0)\n", "    sgn = (Y > THR)\n")
s = s.replace("    out = net.run(x); led.use(net, q)\n    if all(((out[:, c] > 0) == sgn", "    out = net.run(x); led.use(net, q)\n    if all(((out[:, c] > THR) == sgn")
s = s.replace("if all(((out[:, c] > 0) == sgn[:, c]).all() for c in active_cols):", "if all(((out[:, c] > THR) == sgn[:, c]).all() for c in active_cols):")
s = s.replace("wrong = int(sum(((out[:, c] > 0) != sgn[:, c]).sum() for c in active_cols))", "wrong = int(sum(((out[:, c] > THR) != sgn[:, c]).sum() for c in active_cols))")
s = s.replace("return [float(((out[:, c] > 0) == (Y[:, c] > 0)).mean()) for c in range(n_done)]", "return [float(((out[:, c] > THR) == (Y[:, c] > THR)).mean()) for c in range(n_done)]")
s = s.replace("    x = REP.inputs(tk[0])\n    Y = np.stack([REP.targets(t)[:, 0] for t in tk], axis=1)       # questions x skills\n    net = fresh(n_in, n_skills, rng)",
              "    use_rep(rep)\n    x = REPX.inputs(tk[0])\n    Y = np.stack([REPX.targets(t)[:, 0] for t in tk], axis=1)       # questions x skills\n    net = fresh_x(n_in, n_skills, rng)")
s = s.replace("    x = REP.inputs(tk[0])\n    Y = np.stack([REP.targets(t)[:, 0] for t in tk], axis=1)\n    net = fresh(n_in, n_skills, rng)",
              "    use_rep(rep)\n    x = REPX.inputs(tk[0])\n    Y = np.stack([REPX.targets(t)[:, 0] for t in tk], axis=1)\n    net = fresh_x(n_in, n_skills, rng)")
s = s.replace("rethink_steps=600, rethink_rule=\"adam\", rethink_rate=0.02):", "rethink_steps=600, rethink_rule=\"adam\", rethink_rate=0.02, rep=\"signed\"):")
s = s.replace("max_steps=20000, nums=None, window=100):", "max_steps=20000, nums=None, window=100, rep=\"signed\"):")
open('r3grow.py', 'w').write(s)
