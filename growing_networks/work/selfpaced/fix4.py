s=open('sp.py').read()
s=s.replace("    final_checks = 0\n","    final_checks = 0\n    task_work = {t: 0.0 for t in names}; test_work = 0.0\n",1)
s=s.replace("        st = net.train_set([t], track=track); step += 1\n","        w_before = net.work\n        st = net.train_set([t], track=track); step += 1\n        task_work[t] += net.work - w_before\n",1)
s=s.replace("""                w, _ = net.test(t); n_tests += 1
                if w > 0:
                    bad.append(t)""","""                w_before = net.work
                w, _ = net.test(t); n_tests += 1
                test_work += net.work - w_before; task_work[t] += net.work - w_before
                if w > 0:
                    bad.append(t)""",1)
s=s.replace("""                w2, _ = net.test(u, cf["frac"]); n_tests += 1; drift[u] = 0.0""","""                w_before = net.work
                w2, _ = net.test(u, cf["frac"]); n_tests += 1; drift[u] = 0.0
                test_work += net.work - w_before; task_work[u] += net.work - w_before""",1)
s=s.replace("n_tests=n_tests,","n_tests=n_tests, test_work=test_work, task_work=task_work,",1)
open('sp.py','w').write(s)
