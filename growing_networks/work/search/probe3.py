"""Quick look: each strength rule and the local switch, on the found-on set, 200 random strategies each. Timing too."""
import sys, os, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import space3, search3

for upd in range(7):
    for loc in (0, 1):
        if loc and upd in (3, 4, 6):
            continue
        rng = np.random.default_rng(100 + upd * 2 + loc)
        G = space3.sample(rng, 200, upd_choices=[upd])
        G['local'] = np.full(200, loc)
        G = space3.fix(G)
        t0 = time.time()
        r = search3.summarize(search3.evaluate(G, search3.FOUND))
        print(f'upd {upd} local {loc}: {time.time()-t0:.0f}s mean mastered {r["mastered"].mean():.3f} best {r["mastered"].max():.3f} '
              f'share>=0.99 {(r["mastered"]>=0.99).mean():.3f} median work {np.median(r["work"]):.0f} shared {r["shared"].mean():.2f}', flush=True)
