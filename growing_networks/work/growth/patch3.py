s = open('r3grow.py').read()
s = s.replace('rethink_rate=0.02, rep="signed"):', 'rethink_rate=0.02, rep="signed", rethink_mode="warm", rethink_tries=1):')
old = '''                for n in net.hidden_ids:
                    set_plasticity_into(net, n, 1.0)
                st2 = learn(net, tk, list(range(i + 1)), rng, led, mode=mode, rule=rethink_rule, rate=rethink_rate,
                            max_steps=rethink_steps, grow=False, x=x, Y=Y)
'''
new = '''                st2 = None
                for _try in range(rethink_tries):
                    if _try > 0:
                        net = saved.copy()
                    for n in net.hidden_ids:
                        set_plasticity_into(net, n, 1.0)
                    if rethink_mode == "restart":     # fresh small strengths into and out of every hidden node, then all skills together
                        for _ in net.hidden_ids:
                            pass
                        for n in net.hidden_ids:
                            j = net.index(n)
                            for s_ in range(net.n_nodes):
                                if net.exists[s_, j]:
                                    net.weight[s_, j] = rng.normal(0, 0.3)
                                if net.exists[j, s_]:
                                    net.weight[j, s_] = rng.normal(0, 0.3)
                            net.bias[j] = 0.0
                    st2 = learn(net, tk, list(range(i + 1)), rng, led, mode=mode, rule=rethink_rule, rate=rethink_rate,
                                max_steps=rethink_steps, grow=False, x=x, Y=Y)
                    if st2 is not None:
                        break
'''
assert old in s
s = s.replace(old, new)
open('r3grow.py', 'w').write(s)
