# faster-loop handoff

Ran 00:45 to 02:30 UTC, 2026-12-12. Branch `swarm/faster-loop` in
`/local/home/cmcol/projects/adaptive-intelligence/.worktrees/faster-loop`. Nothing is pushed, and no runs are going.

## What it means

Two settings that change nothing make a Connect Four cycle **2.6x faster**, and the
cycle's result is the same to the last digit. Turning on two more settings that change
numbers slightly makes it **6.6x faster**. On this loaded machine (cores 2-4), a 60-cycle
run goes from about **48 h to 18.6 h** with the exact settings and **to 7.2 h** with all four.
The 570 s per cycle in the old records came from a quieter machine. The ratios carry over
to it; the seconds do not. Using the same ratios, a 60-cycle run there would take about
3.6 h with the exact settings and about 1.4 h with all four. That is an extrapolation
I did not measure.

## Where the time went (default code, one thread, champion weights connect4-L5-pol-00190)

These numbers come from a 20-game slice of a real cycle, scaled to 200 games:

- Self-play: 79%.
- The ladder scored with a 200-position search: 20%.
- Everything else (plain ladder, head-to-head, probes): under 2%.

Inside self-play, the network's one-position look took about two thirds of the time and
training steps about a fifth. Running the default code with more threads does little:
1, 2 and 3 threads gave 10.3, 8.6 and 7.9 s per game.

The biggest single cause is **denormal numbers**. Weight decay leaves 7% of the
champion's weights (54,212 of 765,256) below 1.2e-38, and x86 processors do arithmetic
on such numbers very slowly. One training step takes 896 ms with them and 82 ms with
them flushed to zero. One look takes 1,631 us with them and 864 us without.

## The change (all settings off by default; files in the worktree)

- `harness/agents/policy_value.py`, `fast_inference`. **Exact.** A position the network
  has already looked at since the last weight change is answered from memory. 64-68% of
  looks within a game are repeats. It also skips a redundant `eval()` call. The memory is
  emptied before every training step and every weight load.
- `harness/parallel.py` + `harness/cycle_loop.py`, `scoring_workers`. **Exact.** Each
  rung of both ladders (plain and with search) runs as one job in a pool of spawned
  processes. The results are recombined exactly as `SolverLadderBenchmark.score` does it.
  The benchmark itself is untouched.
- `flush_denormals`. **Not bit-identical in training.** Network outputs were identical on
  3,000 real positions (maximum difference 0.0), but after 8 training games the weights
  differ by up to 0.028. I posted this as a proposal; the coordinator should approve it
  before any run uses it.
- `selfplay_workers`. **Not identical.** Games are played in groups of N from the same
  weights, so a game can be played with weights up to N-1 games (4(N-1) training steps)
  out of date. Training then runs in game order, 4 steps per game, exactly as before.
  It only applies to the self-play-only recipe (`diverse_opponents=False`).
- `tests/test_parallel.py` checks five things: every setting is off by default;
  fast_inference gives identical outputs, games, buffer and weights; parallel scoring
  equals one-process scoring, both plain and with search; a game played in a worker is
  the same game the one-process code plays; and games from workers are added to the
  buffer and trained on correctly.
- `experiments/exp_031_faster_loop.py` registered **exp-031-faster-loop** before the
  end-to-end measurement. Its verdict is recorded as **supported** in the worktree's
  `store/registry/experiments.jsonl`.

## Evidence (logs in `swarm/agents/faster-loop/logs/` in the worktree)

The measured cycle: 30 games plus full scoring, starting from pol-00190, seed 27, cores
2-4, one thread per process. The arms ran one after another. The 200-game figure is an
estimate: 200 × (seconds per self-play game) + the rest of the cycle.

| arm | self-play s/game | both ladders s | est. 200-game cycle | speed-up |
|---|---|---|---|---|
| default | 11.98 | 464 | 2,878 s | 1.0x |
| fast_inference + scoring_workers=3 | 4.78 | 142 | 1,115 s | 2.6x |
| + flush_denormals | 3.40 | 144 | 849 s | 3.4x |
| + selfplay_workers=3 | 1.41 | 127 | 433 s | 6.6x |

- **The exact pair is identical.** Its ladder score (0.5595238095238095), score with
  search (0.5803571428571429) and moves per game (32.9) match the default run exactly.
  Separately, `tools/identity_real.py` played 8 real games and found identical moves,
  buffer, search counts, losses and weights.
- **The all-four arm is reproducible.** Two runs gave the same scores (0.5565, 0.6250).
- **Self-play in processes, same fixed policy, 60 games per arm.** Mean length was 26.3
  vs 28.9 (permutation p=0.22). First-player wins were 54 vs 57 of 60 (p=0.48). The
  distance between the move distributions was 0.039 (p=0.19). I found no difference,
  but 60 games can only rule out large ones.

## What I verified and what I assumed

- **Verified:** the tests above; end-to-end identity of the exact pair; the timings in
  the table.
- **Assumed:**
  - Each arm was measured once on a machine with load average 12-16. Arms ran one after
    another, not interleaved, so expect about ±15% noise on each figure.
  - A 30-game cycle scales linearly to 200 games.
  - The effect of flush_denormals and of stale weights on *learning* is untested.
- **Full test suite:** 319 passed, 0 failed, in 3.5 minutes on cores 2-4, with the
  final code.

## What should happen next

1. **Merge the exact pair now** and turn it on in new runs. It cannot change a result.
   Any script that turns on workers needs an `if __name__ == "__main__":` guard, because
   workers use spawn. Merge note: exp-030 (openings) and exp-031 both append to
   `store/registry/experiments.jsonl`, so keep both lines. My self-play loop edit in
   `cycle_loop.py` touches the same loop as openings' change; it is small but needs a
   manual merge.
2. **Decide on flush_denormals.** It is the cheapest large gain (training 11x). A check
   of 3 seeds × 10 cycles with and without it, compared on the learning curve, would
   settle it.
3. **Make self-play in processes faster.** It reached only 2.4x on 3 workers, because
   each group waits for its longest game. A sliding window of N games in flight keeps
   the same staleness bound and should get closer to 3x. Expected gain: about 1.2x on
   the cycle.
4. **Scoring is now the long pole** (127 s of 433 s). The deepest rung of the searched
   ladder sets its length. Splitting a rung by seat would balance the load better, but
   first check that the solver's table, which is kept across games, does not change its
   moves. Expected gain: about 1.3x. Batching looks across parallel games would help
   both self-play and scoring, but it is a bigger change.
