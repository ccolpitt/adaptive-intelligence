"""exp-031: a faster training cycle, measured as speed only.

Not a learning experiment. It changes how fast a cycle runs and is required
to change nothing that is trained, searched or scored. The settings live in
CycleLoopConfig (fast_inference, flush_denormals, scoring_workers,
selfplay_workers), are all off by default, and tests/test_parallel.py proves
the exact ones exact.

Run (registers, then measures; the measurement is the profile script):
  python experiments/exp_031_faster_loop.py
  swarm/agents/faster-loop/tools/profile_cycle.py <store copy> 30 [--fast --flush --score3 --play3]
"""

from _common import Store, register_once

from harness.tasks.connect4_ladder import Connect4LadderTask

EXPERIMENT_ID = "exp-031-faster-loop"

HYPOTHESIS = """\
CONTEXT: One training cycle of the connect4-L5 recipe (200 self-play games with
a 200-position search per move, 4 training steps per game, then the plain
ladder, the ladder with a 200-position search, 200 head-to-head games and the
probes) takes about 570 s in the cycle records, so a 60-cycle run takes about
ten hours. Profiling one cycle on one core with the champion's weights
(connect4-L5-pol-00190) puts 79% of the time in self-play and 20% in the
ladder with search. Inside self-play the network's one-position look is the
largest cost, and 64% of looks repeat a position already looked at earlier in
the same game with the same weights. About 7% of the champion's weights are
smaller than 1.2e-38 (denormal numbers, left there by weight decay), and
arithmetic on them is slow on this processor: one training step takes 896 ms
with them and 82 ms with them flushed to zero. More threads in one process
give 1.3x on 3 cores.

HYPOTHESIS: four settings, each off by default, make the cycle faster without
changing what is trained, searched or scored: (1) fast_inference answers a
repeated look from memory and skips a redundant mode switch, which is exact;
(2) scoring_workers plays the ladder rungs in separate processes, which is
exact; (3) flush_denormals treats numbers below 1.2e-38 as zero, which leaves
every network output identical on 3,000 test positions but can change
training at the level of those numbers; (4) selfplay_workers plays self-play
games several at a time, each group from the same weights, so a game can be
played with weights up to two games (8 training steps) older than in the
one-process loop.

PREDICTION, written before the end-to-end measurement, on cores 2-4 of this
shared machine, one thread per process, a 30-game cycle with full scoring,
started from connect4-L5-pol-00190, the estimated 200-game cycle time is:
  (a) exact settings only (fast_inference + scoring_workers=3): at least 1.5x
      faster than the default code on the same cores;
  (b) all four settings: at least 3x faster than the default code.
And the exact settings produce bit-identical buffers, weights and scores for a
given seed (tests/test_parallel.py and tools/identity_real.py). Refuted if
either speed-up is below its bound."""


def main() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    register_once(
        store,
        experiment_id=EXPERIMENT_ID,
        hypothesis=HYPOTHESIS,
        changes=("loop speed settings, each off by default: fast_inference, "
                 "flush_denormals, scoring_workers, selfplay_workers; "
                 "no change to what is trained, searched or scored"),
        conditions={
            "task_ref": task.ref,
            "benchmark_ref": task.benchmark.ref,
            "config": {"cores": "2-4", "threads_per_process": 1,
                       "games_in_measured_cycle": 30, "lineage": "connect4-L5",
                       "rubric_id": "r005-two-heads-200",
                       "start_weights": "connect4-L5-pol-00190",
                       "machine_shared": "other runs on cores 0-1 and 5-15"},
            "seed": 27,
        },
        prior_art=["exp-029-two-heads-extended"],
        input_policies=["connect4-L5-pol-00190"],
        tags=["loop-improvement", "speed-only"],
    )
    print(f"registered {EXPERIMENT_ID}")


if __name__ == "__main__":
    main()
