s=open('sp.py').read()
s=s.replace("    park=True, park_n=3, park_drop=0.2,    # rule e: give up a task that stays stuck after growth\n)","    park=True, park_n=3, park_drop=0.2,    # rule e: give up a task that stays stuck after growth\n    costnorm=False,            # rule a variant: progress per unit of the task's step cost\n)")
s=s.replace("                sc[u] = np.inf if len(h) < 2 * lpw else float(np.mean(h[-2 * lpw:-lpw]) - np.mean(h[-lpw:]))",
"                sc[u] = np.inf if len(h) < 2 * lpw else float(np.mean(h[-2 * lpw:-lpw]) - np.mean(h[-lpw:]))\n                if cf[\"costnorm\"] and np.isfinite(sc[u]):\n                    sc[u] = sc[u] / net.cost_fwd(u)")
open('sp.py','w').write(s)
s=open('sp_run.py').read()
s=s.replace('''    for part in arm.split("+")[1:]:
        k, v = part.split("=") ; cfg[k] = float(v) if "." in v else int(v)''','''    for part in arm.split("+")[1:]:
        k, v = part.split("=")
        cfg[k] = (v == "True") if v in ("True", "False") else (float(v) if "." in v else int(v))''')
open('sp_run.py','w').write(s)
