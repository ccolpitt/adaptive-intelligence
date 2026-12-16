"""Tests for the round-twelve games code: part-task labels are exact, positions are reachable."""
import sys
import numpy as np

sys.path.insert(0, "growing_networks/work/gamesmix")
import mixlib  # noqa: E402
from mixlib import game, part_labels, random_positions  # noqa: E402


def brute(g, b, mover):
    four = g.wins(b[None], int(mover))[0]
    can = False
    if not four:
        opp = 3 - mover
        cells = g.move_cells(b[None])[0]
        for s in range(g.M):
            if cells[s] >= 0:
                b2 = b.copy(); b2[cells[s]] = opp
                if g.wins(b2[None], int(opp))[0]:
                    can = True
    return float(four), float(can)


def test_part_labels_match_brute_force():
    g = game("d44k4")
    rng = np.random.RandomState(0)
    B, M = random_positions(g, 600, rng)
    f, c = part_labels(g, B, M)
    for i in range(len(B)):
        assert (f[i], c[i]) == brute(g, B[i], M[i])
    assert f.sum() > 0 and c.sum() > 0


def test_positions_have_consistent_piece_counts():
    g = game("d43k3")
    B, M = random_positions(g, 300, np.random.RandomState(1))
    ones, twos = (B == 1).sum(1), (B == 2).sum(1)
    assert np.all(np.where(M == 1, ones == twos + 1, ones == twos))
