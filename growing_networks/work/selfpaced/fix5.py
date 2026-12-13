s=open('sp.py').read()
s=s.replace("params=net.n_params([t for t in names if t not in parked]))","params=net.n_params([t for t in names if t not in parked]),\n                answer_conn={t: net.a[t] * net.H + net.H + net.H * net.D[t][1].shape[1] + net.D[t][1].shape[1] + net.a[t] * net.D[t][1].shape[1] for t in names})")
s=s.replace("def ladder_tasks():","""def ladder_tasks(extras=()):
    \"\"\"the 16 ladder tasks, plus optional extras: 'copy_one_more' (a second task with the same questions and answers as one_more),
    'random_add' (the questions of add with its answers shuffled between questions: nothing to learn but the table)\"\"\"
    d = ladder_tasks0()
    D = CC.data()
    if "copy_one_more" in extras:
        d["copy_one_more"] = D["one_more"]
    if "random_add" in extras:
        X, Y, m = D["add"]; p = np.random.default_rng(777).permutation(len(X))
        d["random_add"] = (X, Y[p], m)
    return d


def ladder_tasks0():""")
open('sp.py','w').write(s)
