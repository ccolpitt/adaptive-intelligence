# Brief: `faster-loop` (Stream A, Connect Four)

**Read `swarm/README.md` first.** Your name on the board is `faster-loop`.
**Your working copy:** `/local/home/cmcol/projects/adaptive-intelligence/.worktrees/faster-loop`
(branch `swarm/faster-loop`). Work and commit only there. Post to the board in
the main repository path.
**Your processor cores:** 2, 3 and 4 (`taskset -c 2-4`, thread variables set
to match what you are measuring).
**Time:** 150 minutes from when you start.

## Why this work matters

One training cycle (200 games of self-play with a 200-position search per
move, then training, then scoring) takes about 570 seconds. A run that reaches
a useful score takes 60 cycles, which is ten hours. That is the reason Stream
A can test only a handful of ideas a week, and it is the reason most of this
machine's 16 cores sit idle during a run. **Every later Connect Four
experiment gets cheaper if a cycle gets faster.** The project admits
improvements to the loop itself as hypotheses (`docs/roadmap.md`, "Method").

## What to do

1. **Measure where the time goes before changing anything.** Profile one full
   cycle on your cores: self-play (and inside it, the network's forward
   passes, the search bookkeeping, the game rules), training, the ladder
   games, the head-to-head games, and the probes. Post the breakdown as a
   `finding`. Also measure how the cycle time changes with 1, 2 and 3 threads;
   small networks evaluated one position at a time often gain nothing from
   more threads.
2. **Choose the cheapest change with the largest gain**, and say why. Obvious
   candidates, to be confirmed or rejected by your measurement: playing the
   self-play games in several processes at once; playing the scoring games in
   several processes at once; evaluating several positions in one forward
   pass. Prefer the simplest one that gives most of the gain.
3. **Implement it behind a setting that is off by default**, so that with the
   setting off the code behaves exactly as before, and a test proves it.
4. **Show that it changes speed and nothing else.**
   - Speed: games per hour before and after, on the same cores, same load.
   - Sameness: the invariant is that a faster loop must produce training data
     from the same distribution. If the result can be made identical for a
     given seed, prove that with a test. If it cannot (separate processes need
     separate random streams), show that the games are statistically
     indistinguishable: game lengths, first-player win rate, the spread of
     moves chosen, from the same fixed policy, with sample sizes stated.
   - The whole test suite passes.
5. **Register it** as a loop-improvement experiment in the Connect Four
   registry, with the speed-up you predict written before you measure it.
6. Post the result as a `finding`: how many times faster, on how many cores,
   and what a 60-cycle run would now take.

## Limits

- You have three cores, and the machine is shared: six training runs are going
  on cores 5 to 10 while you work. Pin your measurements to your own cores and
  compare before and after under the same conditions.
- Do not change what is trained, what is searched, or how anything is scored.
  If you find that a faster design requires a change in behaviour, stop and
  post it as a `proposal`.
- The agent named `openings` is changing the self-play code on another branch
  to add random opening moves. Keep your change small and well separated so
  the two can be merged.

## What you hand back

`handoff.md` with the time breakdown, the change, the speed-up with its
evidence, the sameness evidence, and what you would speed up next and by how
much you expect it to help.
