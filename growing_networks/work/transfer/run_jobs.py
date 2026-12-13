"""Run one worker's share of one phase of the round-ten transfer jobs (resumable).
    python run_jobs.py PHASE WORKER NWORKERS
Phases are run one after another (a later phase uses what an earlier one saved)."""
import sys
from tlib import pretrain, second

SEEDS = range(6)
SINGLES = ["ttt", "d43k3", "d44k3", "d44k4"]
SCRATCH_GAMES = ["ttt", "d43k3", "d44k3", "d45k3", "d44k4"]
# exp-121: (arm name, chain, second game)
PAIRS = [
    ("size_d43k3_to_d44k3", ("d43k3",), "d44k3"),
    ("size_d44k3_to_d45k3", ("d44k3",), "d45k3"),
    ("rule_ttt_to_d44k3", ("ttt",), "d44k3"),
    ("rule_ttt_to_d43k3", ("ttt",), "d43k3"),
    ("k_d44k3_to_d44k4", ("d44k3",), "d44k4"),
    ("same_d44k3_twice", ("d44k3",), "d44k3"),
    ("same_d44k4_twice", ("d44k4",), "d44k4"),
]
# exp-122: random-winner first game
CONTROLS = [
    ("rand_ttt_to_d44k3", "ttt", "d44k3"),
    ("rand_d43k3_to_d44k3", "d43k3", "d44k3"),
    ("rand_d44k3_to_d44k4", "d44k3", "d44k4"),
]
# exp-123: which part carries (pairs ttt->d44k3 and d44k3->d44k4)
PARTS = [
    ("carry_c1", ("c1",), ()),
    ("carry_c1c2", ("c1", "c2"), ()),
    ("carry_body_c1c2c3", ("c1", "c2", "c3"), ()),
    ("carry_head_only", ("head",), ()),
    ("frozen_c1c2", ("c1", "c2", "c3", "head"), ("c1", "c2")),
    ("frozen_body", ("c1", "c2", "c3", "head"), ("c1", "c2", "c3")),
    ("frozen_head", ("c1", "c2", "c3", "head"), ("head",)),
]
PART_PAIRS = [("ttt", "d44k3"), ("d44k3", "d44k4")]
# exp-125: three games in a row
THREE = [
    ("three_ttt_d43k3_to_d44k3", ("ttt", "d43k3"), "d44k3"),
    ("three_d43k3_d44k3_to_d44k4", ("d43k3", "d44k3"), "d44k4"),
    ("four_ttt_d43k3_d44k3_to_d44k4", ("ttt", "d43k3", "d44k3"), "d44k4"),
]


def jobs(phase):
    J = []
    if phase == 1:
        for g in SINGLES:
            for s in SEEDS:
                J.append(lambda g=g, s=s: pretrain((g,), s))
    elif phase == 2:
        for name, chain, sec in PAIRS:
            for s in SEEDS:
                J.append(lambda n=name, c=chain, sec=sec, s=s: second("exp121", n, sec, s, chain=c))
        for g in SCRATCH_GAMES:
            for s in SEEDS:
                J.append(lambda g=g, s=s: second("exp120", f"scratch_{g}", g, s))
        for name, g, sec in CONTROLS:
            for s in SEEDS:
                J.append(lambda g=g, s=s: pretrain((g,), s, random_winner=True))
        for ch in [("ttt", "d43k3"), ("d43k3", "d44k3")]:
            for s in SEEDS:
                J.append(lambda ch=ch, s=s: pretrain(ch, s))
    elif phase == 3:
        for s in SEEDS:
            J.append(lambda s=s: pretrain(("ttt", "d43k3", "d44k3"), s))
        for name, g, sec in CONTROLS:
            for s in SEEDS:
                J.append(lambda n=name, g=g, sec=sec, s=s: second("exp122", n, sec, s, chain=(g,), random_winner=True))
        for name, chain, sec in [("practice_ttt_to_d44k3", ("ttt",), "d44k3"), ("practice_d44k3_to_d44k4", ("d44k3",), "d44k4")]:
            for s in SEEDS:
                J.append(lambda n=name, c=chain, sec=sec, s=s: second("exp124", n, sec, s, chain=c, practice=1))
        for a, b in PART_PAIRS:
            for pname, carry, frozen in PARTS:
                for s in SEEDS:
                    J.append(lambda a=a, b=b, p=pname, c=carry, f=frozen, s=s:
                             second("exp123", f"{p}__{a}_to_{b}", b, s, chain=(a,), carry=c, frozen=f))
    elif phase == 4:
        for name, chain, sec in THREE:
            for s in SEEDS:
                J.append(lambda n=name, c=chain, sec=sec, s=s: second("exp125", n, sec, s, chain=c))
    return J


if __name__ == "__main__":
    ph, w, n = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    J = jobs(ph)
    for i, j in enumerate(J):
        if i % n == w:
            j()
            print("done", ph, i, flush=True)
