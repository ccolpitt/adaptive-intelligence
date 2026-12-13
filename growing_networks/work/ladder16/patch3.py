s = open('sweep_shared.py').read()
for v in ("every", "allold", "random", "privhead"):
    i = s.index(' "%s":' % v)
    j = s.index("\n", i)
    s = s[:i] + s[i:j].replace("layers=(2,)", "layers=(1,)") + s[j:]
open('sweep_shared.py', 'w').write(s)
f = open('final.py').read()
f = f.replace('elif a == "shared": run_shared(a, "main")', 'elif a == "shared_2layer": run_shared(a, "main")\n        elif a == "shared": run_shared(a, "layer1")')
f = f.replace('elif a == "one_layer": run_shared(a, "layer1")', 'elif a == "one_layer": run_shared(a, "layer1")')
f = f.replace('run_shared(a, "main", N=pick.best_shared("main")[1]["N"] // 2)', 'run_shared(a, "layer1", N=pick.best_shared("layer1")[1]["N"] // 2)')
f = f.replace('"shared", "one_layer", "every"', '"shared", "shared_2layer", "one_layer", "every"')
open('final.py', 'w').write(f)
