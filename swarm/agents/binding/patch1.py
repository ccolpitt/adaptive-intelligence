import re
p='/local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception/perception/binding.py'
s=open(p).read()
s=s.replace('SIZES = {-1: (6, 9), 0: (5, 6), 1: (9, 10)}','SIZES = {-1: (6, 9), 0: (5, 6), 1: (9, 10), 2: (4, 5)}')
s=s.replace('def picture(rng, objs, noise_max=0.05):','def picture(rng, objs, noise_max=0.05, labels=False):')
s=s.replace('    occ = np.zeros((S, S), bool)\n    for (k, c, z) in objs:','    occ = np.zeros((S, S), bool)\n    lab = np.zeros((S, S), np.int64)\n    for (k, c, z) in objs:',1)
s=s.replace('            sl[:] = np.where(m > 0, v * COL6[c][ch], sl)\n    pic = pic','            sl[:] = np.where(m > 0, v * COL6[c][ch], sl)\n        lab[y:y + size, x:x + size] = np.where(m > 0, c + 1, lab[y:y + size, x:x + size])\n    pic = pic',1)
s=s.replace('    return np.clip(pic, 0, 1).astype(np.float32)\n\n\ndef make_one','    pic = np.clip(pic, 0, 1).astype(np.float32)\n    return (pic, lab) if labels else pic\n\n\ndef make_one',1)
open(p,'w').write(s)
