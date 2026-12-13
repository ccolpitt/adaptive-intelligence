s=open('sp.py').read()
a=s.index("        if step >= next_test or (cf[\"adaptive\"]")
b=s.index("    ok = all(believed")
new='''        if cf["adaptive"] and newly:
            tau = cf["tau_min"]; next_test = min(next_test, step + cf["tau_min"])
        if step >= next_test:
            cand = [u for u in names if believed[u] and u not in parked]
            if cf["topk"] is not None and len(cand) > cf["topk"]:
                cand = sorted(cand, key=lambda u: -drift[u])[:cf["topk"]]
            bad = []
            for u in cand:
                w2, _ = net.test(u, cf["frac"]); n_tests += 1; drift[u] = 0.0
                if w2 > 0:
                    bad.append(u)
            for u in bad:
                slips += 1; slip_log.append((step, u)); reopen(u)
            if cf["adaptive"]:
                tau = cf["tau_min"] if bad else min(2 * tau, cf["tau_max"])
            else:
                tau = cf["tau0"]
            next_test = step + tau
'''
s=s[:a]+new+s[b:]
s=s.replace('''

def tau_min_eff(cf):
    return cf["tau_min"]
''','')
open('sp.py','w').write(s)
