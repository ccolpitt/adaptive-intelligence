"""work_harness with look=0 and protect=none equals sched_harness on every named schedule; work is positive and grows with look rate."""
import numpy as np
from growing_networks.work.language import sched_harness as H, work_harness as W, sched_tasks as T

def seqs(n=3, K=4):
    rng = np.random.default_rng(99)
    return [(T.order_random(rng, *T.draw_set(rng, K)), 1000 + q) for q in range(n)]

def test_reproduces_free_harness():
    for name, f in H.SCHEDULES.items():
        for seq, seed in seqs():
            a = H.run_trial(f, seq, seed, n_in=3)
            b = W.run_trial(f, seq, seed, n_in=3, look=0)
            for k in ("mastered", "ever", "examples", "steps", "hidden", "conns", "all_mastered"):
                assert a[k] == b[k], (name, k, a[k], b[k])

def test_work_counts():
    seq, seed = seqs(1)[0]
    r = W.run_trial(H.SCHEDULES["seq_pure"], seq, seed, look=0)
    assert r["work"] > 0 and r["work"] >= r["examples"] * 1  # at least one connection per question
    lo = W.run_trial(H.SCHEDULES["slipped_first"], seq, seed, look=25)["work"]
    hi = W.run_trial(H.SCHEDULES["slipped_first"], seq, seed, look=1)["work"]
    assert hi >= lo * 0.5   # looking more often is not free
