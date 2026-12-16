# 20261216 Brief, round thirteen: `lookahead`

**Read first:** `swarm/ROUND13.md` and everything it tells you to read.
Then `wiki/Connect Four.md`, findings G1 to G5, J3, K7, L7, N5, O3, P7 and Q8 in `wiki/Findings.md`, and `swarm/agents/games/handoff-round12.md`.
**Your name on the board:** `lookahead`. **Your folders:** code in a new folder `.worktrees/games/growing_networks/work/lookahead/` (branch `swarm/games`), run files in `swarm/agents/lookahead/runs/`, notes and handoff in `swarm/agents/lookahead/` of the main repository.
You may import the code of `.worktrees/games` (`harness`, `growing_networks/work/gamesmix/`, `transfer/`); do not change it. Do not commit; the coordinator does. Number your experiments from `exp-150`.
**Your processor core:** logical cores 5 and 6 only. **Seeds:** 13500 to 13599. **Time:** 150 minutes.

## Background

The project owner's definition of mastering Connect Four: the network,
choosing its move with no thinking ahead, beats a perfect player looking
6 or 8 moves ahead. "I think deep MCTS is kind of cheating. The NN can
look ahead magically N moves... see how far that is, and report back.
See whether there is a limit on how far ahead we can look natively
without the MCTS. Create hypotheses based on this on how important a
world model is. In my mind, a world model unlocks dreamer capabilities"
(the Dreamer work of Hafner and others, which learns a model of the
world and practises inside it).

What is known (finding Q8): the champion `connect4-L5-pol-00190`, with no
thinking ahead, took 0.524 of the points against the perfect player
looking 6 moves ahead and 0.448 against the one looking 8 (268 games
each). With 200 positions of thinking it beat both. A small world model
once learned a tiny world in far fewer real attempts (finding N5).

## The question

> **How far ahead does the Connect Four network see on its own, what
> limits it, and can training without search at play time, for example
> with a learned world model, bring it to beat the perfect player looking
> 8 moves ahead?**

## What to do, in order

1. **Measure the network's own depth.** Play the champion, no thinking,
   against perfect players looking 2, 4, 6, 8 and 10 moves ahead on the
   standard and fresh openings. Also test it on positions where the
   right move needs exactly k moves of look-ahead (win in k, avoid a
   loss in k), for k from 1 to 9. Report the depth at which it falls to
   half.
2. **What limits it.** Size of the network, the training data, or
   positions it never saw? Test at least two of these cheaply.
3. **Train toward depth 8 without search at play time.** Search may be
   used while training (to make targets), but the final player must move
   with one look. Try at least: distilling the thinking player into the
   network; and a learned world model that the network practises in
   (imagined games). Report the share of points against the perfect
   player looking 8 moves ahead.
4. **Hypotheses on the world model.** Write two refutable hypotheses on
   how much a world model matters, and test one.

## What to hand back

- `swarm/agents/lookahead/handoff.md`, dated in its title, written for a
  reader who was not there. Sections: the plain answer; what was designed
  and what was found; the tables; the rule of no outside hands (the ten
  questions, and every declared outside hand with what would remove it);
  the rule that tasks must be true; how sure you are; the command that
  would show you wrong.
- Each experiment registered before it runs and reported with a verdict.
- Ideas in the idea log. A post on the board when you finish.

Your final message must open with the plain answer to the question in the
box, in two or three sentences, before any detail.
