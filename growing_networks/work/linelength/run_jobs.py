"""python run_jobs.py PHASE WORKER NWORKERS  (resumable). Phase 1: real teaching; 2: coin-flip-winner teaching; 3: target games."""
import sys
from llib import pretrain, second
from arms import ARMS

SEEDS = range(10, 16)


def jobs(phase, exps=None):
    J, seen = [], set()
    for exp, name, kind, target, stages, rw in ARMS:
        if exps and exp not in exps:
            continue
        for s in SEEDS:
            if phase in (1, 2) and stages and rw == (phase == 2):
                key = (kind, stages, s, rw)
                if key not in seen:
                    seen.add(key)
                    J.append(lambda k=kind, st=stages, s=s, rw=rw: pretrain(k, st, s, rw))
            if phase == 3:
                J.append(lambda e=exp, n=name, k=kind, t=target, st=stages, s=s, rw=rw: second(e, n, k, t, s, st, rw))
    return J


if __name__ == "__main__":
    ph, w, n = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    for i, j in enumerate(jobs(ph, sys.argv[4:])):
        if i % n == w:
            j()
            print("done", ph, i, flush=True)
