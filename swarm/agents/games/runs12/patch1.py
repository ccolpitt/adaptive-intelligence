p = "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix/mixlib.py"
s = open(p).read()
a = s.index("def random_positions")
b = s.index("def part_set")
new = '''def random_positions(g, n, rng):
    """n reachable positions of game g from random play (many games in parallel), and the player who just moved."""
    out_b, out_m = [], []
    have = 0
    while have < n:
        G = 500
        boards = np.zeros((G, g.n), np.int8)
        alive = np.ones(G, bool)
        p = 1
        for ply in range(g.n):
            idx = np.nonzero(alive)[0]
            if len(idx) == 0:
                break
            A, cells = g.after_all(boards[idx], p)
            legal = cells >= 0
            r = (rng.rand(*legal.shape) + 0.01) * legal
            pick = r.argmax(1)
            ch = A[np.arange(len(idx)), pick]
            boards[idx] = ch
            out_b.append(ch.copy())
            out_m.append(np.full(len(idx), p, np.int8))
            have += len(idx)
            ended = g.wins(ch, p) | (ply + 1 == g.n)
            alive[idx[ended]] = False
            p = 3 - p
    allb, allm = np.concatenate(out_b), np.concatenate(out_m)
    sel = rng.permutation(len(allb))[:n]
    return allb[sel], allm[sel]


def part_labels(g, boards, mover):
    mover = np.asarray(mover)
    four = g.wins(boards, mover[:, None, None])
    can = np.zeros(len(boards), bool)
    for p in (1, 2):
        idx = np.nonzero((mover != p) & ~four)[0]          # player p is to move next
        if len(idx) == 0:
            continue
        A, cells = g.after_all(boards[idx], p)
        w = g.wins(A, p) & (cells >= 0)
        can[idx] = w.any(1)
    return four.astype(np.float32), can.astype(np.float32)


'''
open(p, "w").write(s[:a] + new + s[b:])
