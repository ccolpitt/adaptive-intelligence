import glob, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search, space

for ph in ('rand', 'gen'):
    ms = [search.load(f)[1] for f in sorted(glob.glob(os.path.join(search.OUT, f'p*_{ph}_*.npz')))]
    f = np.concatenate([m['fitness'] for m in ms])
    M = np.concatenate([m['mastered'] for m in ms])
    full = np.concatenate([m['full'] for m in ms])
    print(ph, len(f), 'best %.4f q99 %.4f mean %.3f | mastered mean %.3f, share with all tasks mastered on all 8 seqs %.4f'
          % (f.max(), np.quantile(f, .99), f.mean(), M.mean(), (full == 1).mean()))
