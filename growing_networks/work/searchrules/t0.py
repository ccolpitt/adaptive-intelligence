import sys, time
sys.path.insert(0, '.')
import sr
for which in ('ladder', 'bank'):
    for name, g in (('r11', sr.ROUND11), ('hand', sr.HAND)):
        for s in (13000, 13001):
            t = time.time(); r = sr.run(which, s, g)
            print(which, name, s, round(time.time() - t, 1), {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
