# faster-loop notes
Start: Sat Dec 12 00:44:56 UTC 2026 (deadline 03:14 UTC)

Worktree: /local/home/cmcol/projects/adaptive-intelligence/.worktrees/faster-loop (branch swarm/faster-loop)
Scratch (store copies, logs): /home/cmcol/.kiro/crew/scratch/ff10f478 (goes away with my session)
Tools: swarm/agents/faster-loop/tools/ in the worktree.

## Profile, one 20-game slice of a real cycle, 1 thread, core 2, champion weights (pol-00190)
total 549 s: self-play 147 s (7.4 s/game; of which training steps 51.5 s), ladder with
search-200 372 s, plain ladder 16.5 s, head-to-head 5.2 s, probes 6.4 s, rest ~0.
Scaled to 200 games: self-play ~79%, ladder-with-search ~20%.
Same at 2 threads (cores 3,4): 636 s total (load differed), no gain.
Self-play threads: 1/2/3 threads = 10.3/8.6/7.9 s per game (1.3x on 3 cores).
cProfile of self-play: conv2d 27%, backward 15% (8 calls!), linear 11%, module.train()/eval()
walking 9%, PUCT selection 9%.

## Key discovery: denormals
54,212 / 765,256 champion weights are subnormal. Training step 896 ms -> 82 ms flushed.
Look (one position) 1,631 us default, 1,440 us with inference_mode+no repeated eval(),
864 us with flush. Outputs on 3,000 real positions identical with and without flush.

## Look cache
64-68% of looks in a self-play game repeat a position already looked at in the same game
(the search tree of move k+1 overlaps move k). Weights only change between games, so a
cache cleared on every training step / weight load is exact.

## Measurements (all on cores 2-4 unless stated, shared machine, load average 12-16)
- fast_inference identity on real net, 8 games: moves, buffer, search states, losses,
  weights all identical. 97.3 s -> 58.6 s (1.66x). [tools/identity_real.py]
- A/B alternating in one process, 10 games: 1.51x total (games not identical there because
  the two trainers share Python's global random stream; expected).
- fast + flush vs default, 8 games: 97.7 s -> 28.5 s (3.4x), games diverge (training differs).
- Parallel scoring, 2 workers: both ladders 235 s (serial was ~388 s in the profile, at a
  different moment). Identity proven by test on a small net, both plain and with search.

## Gotchas
- Worker processes use spawn: any script that turns on scoring_workers/selfplay_workers
  must have an `if __name__ == "__main__":` guard (exp_029 has one).
- exp-031 registered in my worktree's store/registry/experiments.jsonl; openings registered
  exp-030 on its branch. Merging both appends to the same file: keep both lines.
