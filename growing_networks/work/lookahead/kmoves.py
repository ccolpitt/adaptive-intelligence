"""The k-moves-ahead test (exp-151). Positions with exact solved move scores (gen_positions.py).

win-in-k: the best move forces a win, and the win comes with the mover's k-th own move (d = 2k-1
plies from now). The net passes if its move keeps a forced win (any winning move; 'fastest' = the
quickest win). chance = share of legal moves that keep a forced win (a random player's pass rate).

avoid-trap-in-j: positions where some move is NOT lost with perfect play (score >= 0) and some move
loses by force with the opponent's j-th move (d = 2j plies from now). For each j the table gives the
share of positions (with at least one such trap move and at least one safe move) where the net picks
a move that loses in exactly j opponent moves, against the share a random legal move would."""
import sys, json, collections
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead")
import numpy as np


def load_rows(paths):
    rows = []
    for p in paths:
        rows += json.load(open(p))["rows"]
    return rows


def analyse(rows, pick_fn):
    """pick_fn(list of (pos, mask)) -> list of chosen columns."""
    picks = pick_fn([(r["pos"], r["mask"]) for r in rows])
    win = collections.defaultdict(lambda: [0, 0, 0.0, 0])  # n, keeps win, chance sum, fastest
    trap = collections.defaultdict(lambda: [0, 0, 0.0])    # n, falls, random fall rate sum
    for r, pick in zip(rows, picks):
        sc = {int(c): v for c, v in r["scores"].items()}
        pl = r["plies"]
        best = max(sc.values())
        if best > 0:
            d = 100 - best - pl; k = (d + 1) // 2
            w = win[k]; w[0] += 1
            w[1] += sc[pick] > 0
            w[2] += sum(1 for v in sc.values() if v > 0) / len(sc)
            w[3] += sc[pick] == best
        if best >= 0 and any(v < 0 for v in sc.values()):
            depths = {c: (100 - abs(v) - pl) // 2 for c, v in sc.items() if v < 0}
            for j in set(depths.values()):
                t = trap[j]; t[0] += 1
                t[1] += (pick in depths and depths[pick] == j)
                t[2] += sum(1 for dd in depths.values() if dd == j) / len(sc)
    return win, trap


def add_hardness(rows, cap=45, kmax=7):
    """Mark which positions truly need depth. For a win in k (k >= 2) the position is 'hard' when the
    search program that looks 2k-2 plies ahead (one ply short of seeing the win) picks a move that does
    NOT keep the forced win. For a trap that loses with the opponent's j-th move (j >= 1) the position
    is 'hard' when the program that looks 2j-1 plies ahead (one ply short) picks a move that loses by
    force. Fills r['hard_win'] (bool or None) and r['hard_trap'] = {j: bool}. Idempotent."""
    import c4lib
    cnt = collections.Counter()
    for r in rows:
        if "hard_win" in r: continue
        sc = {int(c): v for c, v in r["scores"].items()}
        pl = r["plies"]; best = max(sc.values())
        r["hard_win"] = None; r["hard_trap"] = {}
        if best > 0:
            d = 100 - best - pl; k = (d + 1) // 2
            if 2 <= k <= kmax and cnt[("w", k)] < cap:
                cnt[("w", k)] += 1
                ms = c4lib.move_scores_depth(r["pos"], r["mask"], pl, 2 * k - 2)
                top = max(ms.values())
                pick = next(c for c in (3, 2, 4, 1, 5, 0, 6) if c in ms and ms[c] == top)
                r["hard_win"] = bool(sc[pick] <= 0)
        if best >= 0 and any(v < 0 for v in sc.values()):
            for j in set((100 - abs(v) - pl) // 2 for v in sc.values() if v < 0):
                if j > kmax or cnt[("t", j)] >= cap: continue
                cnt[("t", j)] += 1
                ms = c4lib.move_scores_depth(r["pos"], r["mask"], pl, 2 * j - 1)
                top = max(ms.values())
                pick = next(c for c in (3, 2, 4, 1, 5, 0, 6) if c in ms and ms[c] == top)
                r["hard_trap"][str(j)] = bool(sc[pick] < 0)
    return rows


def analyse_hard(rows, pick_fn):
    """Same as analyse() but only on positions that are hard for the one-ply-shorter program."""
    picks = pick_fn([(r["pos"], r["mask"]) for r in rows])
    win = collections.defaultdict(lambda: [0, 0, 0.0, 0]); shallow = collections.defaultdict(lambda: [0, 0])
    trap = collections.defaultdict(lambda: [0, 0, 0.0])
    for r, pick in zip(rows, picks):
        sc = {int(c): v for c, v in r["scores"].items()}; pl = r["plies"]; best = max(sc.values())
        if best > 0 and r.get("hard_win"):
            k = (100 - best - pl + 1) // 2
            w = win[k]; w[0] += 1; w[1] += sc[pick] > 0
            w[2] += sum(1 for v in sc.values() if v > 0) / len(sc)
        if best >= 0:
            depths = {c: (100 - abs(v) - pl) // 2 for c, v in sc.items() if v < 0}
            for j, h in r.get("hard_trap", {}).items():
                if h:
                    t = trap[int(j)]; t[0] += 1
                    t[1] += (pick in depths and depths[pick] == int(j))
                    t[2] += sum(1 for dd in depths.values() if dd == int(j)) / len(sc)
    return win, trap


def table(win, trap, maxk=9):
    out = {"win": {}, "trap": {}}
    for k in range(1, maxk + 1):
        n, kept, ch, fast = win[k] if k in win else [0, 0, 0.0, 0]
        out["win"][k] = {"n": n, "keeps_win": kept / n if n else None, "chance": ch / n if n else None,
                         "fastest": fast / n if n else None}
    for j in range(1, maxk + 1):
        n, f, rf = trap[j] if j in trap else [0, 0, 0.0]
        out["trap"][j] = {"n": n, "falls_in": f / n if n else None, "random_falls_in": rf / n if n else None}
    return out


def half_depth(tab, key="keeps_win", min_n=15):
    """Smallest k at which excess over chance is below half of the excess at k = 1 (None if never)."""
    t = tab["win"]
    e1 = t[1][key] - t[1]["chance"] if t[1]["n"] else None
    if e1 is None: return None
    for k in range(2, 10):
        if t[k]["n"] >= min_n and (t[k][key] - t[k]["chance"]) < 0.5 * e1:
            return k
    return None
