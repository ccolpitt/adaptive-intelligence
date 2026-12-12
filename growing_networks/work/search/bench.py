import sys, time
import numpy as np
sys.path.insert(0, '/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/search')
import engine, space, seqs

B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rng = np.random.default_rng(0)
G = space.sample(rng, B)
sl = seqs.make_sequences(rng, 2, 3, B, seqs.POOL_A)
Ys = np.stack([seqs.Y_for(2, s) for s in sl])
t0 = time.time()
r = engine.run_batch(G, seqs.X_for(2), Ys, np.arange(B), cap=1000)
dt = time.time() - t0
print(f"B={B} {dt:.1f}s  {B/dt:.0f} trials/s; finished {r.finished.mean():.2f}; mastered all {r.mastered.all(1).mean():.2f}; "
      f"mean hidden {r.hidden.mean():.2f}; mean iters {r.iters.mean():.0f}")
