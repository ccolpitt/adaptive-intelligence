s = open('r3grow.py').read()
s = s.replace('''max_steps=4000, nums=None, verbose=False, dep_frac=0.05):''', '''max_steps=4000, nums=None, verbose=False, dep_frac=0.0, rethink_steps=600, rethink_rule="adam", rethink_rate=0.02):''')
s = s.replace('''if i > 0 and arm in ("freeze_read", "apart", "freeze_low"):''', '''if i > 0 and arm in ("freeze_read", "apart", "freeze_rethink"):''')
old = '''        st = learn(net, tk, [i], rng, led, mode=mode, rule=rule, rate=rate, max_steps=max_steps, max_hidden=max_hidden,
                   x=x, Y=Y, **kw)
'''
new = '''        if arm == "freeze_rethink" and i > 0:
            st = learn(net, tk, [i], rng, led, mode=mode, rule=rule, rate=rate, max_steps=max_steps, max_hidden=max_hidden,
                       x=x, Y=Y, stall_return=True, **kw)
            if isinstance(st, tuple):
                tries += 1
                saved = net.copy()
                for n in net.hidden_ids:
                    set_plasticity_into(net, n, 1.0)
                st2 = learn(net, tk, list(range(i + 1)), rng, led, mode=mode, rule=rethink_rule, rate=rethink_rate,
                            max_steps=rethink_steps, grow=False, x=x, Y=Y)
                if st2 is not None:
                    wins += 1; st = st2
                else:
                    net = saved
                    st = learn(net, tk, [i], rng, led, mode=mode, rule=rule, rate=rate, max_steps=max_steps,
                               max_hidden=max_hidden, x=x, Y=Y, **kw)
        else:
            st = learn(net, tk, [i], rng, led, mode=mode, rule=rule, rate=rate, max_steps=max_steps, max_hidden=max_hidden,
                       x=x, Y=Y, **kw)
'''
assert old in s
s = s.replace(old, new)
s = s.replace("    lazy = {}   # skill index -> steps\n", "    tries = wins = 0\n")
s = s.replace("work=led.work, test_work=n_skills * q * net.n_connections, connections=net.n_connections), net",
              "work=led.work, test_work=n_skills * q * net.n_connections, connections=net.n_connections, rethinks=tries, rethink_wins=wins), net")
s += '''

def run_joint(seed, n_in=4, n_skills=8, mode="ce", rule="adam", rate=0.02, max_hidden=60, max_steps=20000, nums=None, window=100):
    """All skills at once from the start, grown by the stall rule. Same skill sequence (prefix) as run_many for the seed."""
    rng = np.random.default_rng(seed)
    nums = nums if nums is not None else random_skills(n_in, 32, np.random.default_rng(10_000 + seed))[:n_skills]
    tk = [boolfun(n_in, k) for k in nums]
    x = REP.inputs(tk[0])
    Y = np.stack([REP.targets(t)[:, 0] for t in tk], axis=1)
    net = fresh(n_in, n_skills, rng)
    led = Ledger()
    st = learn(net, tk, list(range(n_skills)), rng, led, mode=mode, rule=rule, rate=rate, max_steps=max_steps,
               max_hidden=max_hidden, x=x, Y=Y, window=window)
    k = kept_all(net, x, Y, n_skills)
    return dict(steps=st, hidden=net.n_hidden, kept_mean=float(np.mean(k)), all_kept=int(min(k) == 1.0),
                mastered=int(st is not None), work=led.work, connections=net.n_connections,
                test_work=n_skills * x.shape[0] * net.n_connections), net
'''
open('r3grow.py', 'w').write(s)
