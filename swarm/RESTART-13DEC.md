# Restart note, 13 December 2026

The machine restarts by itself every Sunday at about 03:27 UTC. On 13
December that restart stopped four round-six agents part-way through their
work: `sparse`, `pointer`, `games` and `perception`. Each had worked for
about 90 minutes of its 150. Nothing they wrote to disk was lost, but
every process they had running was killed, and none of them wrote a
handoff.

If you are one of those four agents, you are a fresh agent carrying on the
same brief. An earlier agent with your name did the first part.

## What to do first

1. Read your brief as usual (`swarm/ROUND6.md`, then the brief file named in
   your task).
2. **Take stock before running anything.** Read every file the earlier
   agent left in your folders: scripts, logs, results, notes, queue
   scripts. Read your name's posts on the board
   (`python swarm/protocol.py read --last 40`) and your experiments in
   `growing_networks/records/experiments.jsonl` (or, for `games` and
   `perception`, the registry in your working copy).
3. **Write down what is finished and what is not**, in
   `swarm/agents/<name>/notes.md`. An experiment is finished only if its
   results file is complete for every planned run. A log that stops in the
   middle is not finished.
4. **Do not repeat finished work.** Re-run only what was cut off. A run
   that depends only on its seed can be resumed from where its results
   stop.
5. **Check the earlier agent's numbers before you report them.** Re-run
   one finished headline on a seed or two and say whether it matched.
6. Then carry on down the brief's list from where it stopped, and write the
   handoff. Report an experiment registered by the earlier agent under its
   existing name; do not register it twice.

## Limits

- You have **100 minutes**, not 150. Put finishing and writing up what
  exists ahead of starting something new. A clear handoff on four finished
  steps is worth more than six half-finished ones.
- Everything else in your brief stands: your cores, your folders, one
  thread per process, no weight files in git, nothing left running.
- In the handoff, say which results came from before the restart and which
  from after.
