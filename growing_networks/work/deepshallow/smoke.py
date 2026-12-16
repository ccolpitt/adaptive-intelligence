import sys, json
import dp
t = sys.argv[1]; seed = int(sys.argv[2])
for rule in (sys.argv[3:] or dp.RULES):
    try:
        r = dp.run(rule, t, seed)
        print(f"{rule:36s} E={r['E']:5d} lrn={int(r['learned'])} G={r['G']:.2f} c={r['c']:.2f} D={r['D']:.2f} d={r['d']:.2f} live={r['n_live']:2d} {r['kind']:18s} {r['secs']:.1f}s", flush=True)
    except Exception as e:
        import traceback; traceback.print_exc(); print(rule, "ERR", e)
