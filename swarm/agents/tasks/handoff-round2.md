# Handoff, round two: `tasks` (started 03:05:16 UTC, written about 05:12 UTC, about 127 of 150 minutes)

Nothing is running. Core 13 is free. Everything is in `growing_networks/work/tasks/`; the ladder with the new rungs is `growing_networks/work/tasks/ladder.md` (section "Round two additions").

## Why brackets fail, and what the bridge to them looks like

**The brackets rung (486 questions) failed in round one because of how the network was trained, not for lack of room.** Round one used plain descent with one step size for every strength and stopped at 5,000 steps, where 0.71 of the questions were right and the score was still rising (0.86 at 60,000 steps). A single layer of 128 hidden nodes trained with Adam (a step rule that scales each strength's step by the recent size of its slope) masters every question on 5 of 5 seeds, in 5,850 to 13,550 steps. Networks of 64 hidden nodes also answer every question (two layers of 32: 1 of 5 seeds in the registered run, 2 of 2 on pilot seeds, 34,400 to 57,300 steps), which is a size round one gave plain training. The smallest network that answers all 486 is unknown: 48 hidden (three layers of 16) reached 0.99 but not 1.0. Three things I expected to help did not: teaching the inner expression first, a node-adding growth rule, and carrying a network up the ladder.

**The bridge** (`bridge.py`, every question and answer in `bridge_questions.json`): B1 two terms (27 questions), B2 three terms with the bracket on the left (243), B3 three terms with either bracketing (486, the old brackets rung), B4 four terms left-nested (432, numbers 0 and 1), B5 four terms with all five bracketings (2,160, defined, not measured). One input layout and one set of 13 answer nodes serve every rung. Held back for testing rules: every expression whose operators are all "times", plus a fixed random 10%. Cost from scratch (two layers of 32, Adam 0.003): B2 3,000 to 4,100 steps, B3 11,600 to 51,300, B4 5,100 to 5,400.

## Numbers and how each was obtained

All trained networks that reached mastery were rebuilt as core `Network` objects and scored 100% by the unchanged core evaluator (checks are in each log). Every experiment below was registered before its final run, with a prediction; pilots used seeds 100 and 101, which are not in any registered list.

| Id | What | Seeds, size | Result |
|---|---|---|---|
| t007 refuted (3 of 7 parts) | Brackets, room or training | seeds 10-14, 6 arms | plain descent 5,000 steps 0/5 (0.71 right); 60,000 steps 0/5 (0.86); Adam 128 hidden 5/5 (5,850 to 13,550 steps); Adam 64 hidden one layer 0/5 (0.98); 2x32 1/5 (57,300 steps); 3x16 0/5 (0.99). My predictions for 2x32 (>=0.8) and 3x16 (>=0.4) were wrong |
| t008 refuted | Node-adding growth rule on brackets (my simplified version of `growth`'s aligned node: add a node when error fell under 3% in 1,000 steps, best of 24 candidates by correlation with the error) | seeds 10-14, aligned and random-start arms | 0/10 mastered in 80,000 steps; 65 to 72 hidden nodes, 0.977 to 0.992 right. Same place as a fixed 64-node network. Not `growth`'s code; Adam restarts every 500 steps |
| t009 refuted | Does mastering a rung make the next cheaper? | seeds 20-22, 2x32 | No. B3 after B1+B2 mastered 1/3 (scratch 3/3); B4 after B3 18,700 to 20,700 (scratch about 5,200); after the last rung earlier rungs only 0.01 to 0.12 right. B1 then B3 (skipping B2) 3/3. Held-back "times twice" 0.04 to 0.09 right. Predictions were set after a one-seed pilot, as stated in the file |
| t010 refuted | Does "equal" / "one more" carry past the taught numbers after very long training, with and without a pull toward zero? | seeds 30-34, 24 cells, 32 hidden, Adam, 60,000 steps | Magnitude code, no pull: yes. Taught 0..5, "equal" on 6, 7: 4/5 seeds fully right at the end, "one more" 5/5. Taught 0,1,2,5,6,7, ask 3,4: 5/5 fully right for both from first mastery. Binary and thermometer: no (held-back 0.54 to 0.79, true ones mostly wrong). Pull 3.0: magnitude never mastered (0/5 all cells); binary got a late rise to 0.98 to 1.0 on 3/5 seeds for "equal", ended at 0.85 mean |
| t011 supported | Smallest network for "equal" and "one more" on 0..7 | 20 seeds per cell for the training part | 1 hidden node, 5 connections (magnitude code), built by hand, 64/64 in the core. Hidden count PROVEN (zero hidden impossible by a sum-of-terms argument, in the file header and `ladder.md`). Fewer connections than 5 with one hidden node: argued impossible, not searched; for two or more hidden nodes not searched. Training with one hidden node found it 0/20 in every cell |
| t012 supported | Inner expression taught first (27-question task, 125 to 300 steps), then brackets | seeds 10-14, 48 hidden | none mastered; share right: frozen 0.944, tuned 0.965, same wiring from a random start 0.963, plain 48 hidden 0.963. Teaching the inner part first gives nothing (frozen is slightly worse) |
| t013 refuted | Is the "equal" carry-over due to Adam or to long training? | seeds 50-54 | Long training: plain descent with 8 or 32 hidden also reaches 28/28 held-back right on 5/5 seeds at 20,000 steps, for both tasks. At first mastery held-back was only 0.79 to 0.93 for "equal" (always-no scores 0.929) |

Verdicts as recorded in `growing_networks/records/experiments.jsonl`: t007 refuted, t008 refuted, t009 refuted, t010 refuted, t011 supported, t012 supported, t013 refuted. Most "refuted" verdicts mean my prediction was wrong, and the measured result is the one in the table.

**The honest headline for question 2 of the brief** (does "equal" carry beyond taught numbers): round one's 0 of 10 was an artifact of stopping at first mastery. The single-size-node code carries "equal" and "one more" to 6 and 7 after training 5 to 10 times past mastery, with plain descent and with Adam, and does not need a pull (the pull hurt). That is the late rise the grokking papers describe. Binary and thermometer codes do not show it without a pull. I did not test numbers more than one step beyond the taught range, did not record the step at which the rise happens (only first mastery and the end), and 5 seeds per cell.

## What I verified and what I assumed

Verified by running: `fastnet.py` gradient equals the core's to 9e-16 and its networks convert to core networks that give the same outputs (`check_fastnet.py`); every claimed mastered bracket network scored 486/486 in the core; the hand-built one-hidden-node networks scored 64/64 in the core with 1 hidden node and 5 connections.
Assumed or not checked: the lower-bound arguments for "zero hidden is impossible" and "5 connections with one hidden node" are written proofs, not machine-checked (the zero-hidden one is short and I trust it; the 5-connection one uses that a tanh hidden node is monotone along its input line, and I did not test two-hidden-node networks with fewer connections). The carried-network results (t009) come from one network shape (2x32) and 3 seeds; the explanation I gave on the board that rungs are "not nested in meaning" is a guess, not tested. The Adam restarts inside t010 (every 1,000 steps) and t008 (every 500) are a small departure from standard Adam. The reading list is from memory.

## What I would do next

1. Find the smallest bracket network: prune from the mastered 64-hidden (two layers of 32) and 128-hidden networks one node at a time with retraining, and try wider-and-shallower with a longer budget. Ask whether a size under 48 exists.
2. Ask a growth rule to climb the bridge with `growth`'s protection rule (freeze what old rungs use) so rungs share nodes without the earlier rungs being overwritten; t009 showed the forgetting is total for a plain network. Use `growth`'s real code (gr005, gr008) instead of my stand-in.
3. Record the held-back score every few hundred steps in the "equal" runs to see when the rise happens; try 8 and 9 (outside by more than one step) and the logarithmic code.
4. Run B5 (2,160 questions) with 128 hidden nodes and Adam.
5. Proposal for the coordinator (not made as a board post yet): a delayed connection and a sequence evaluator for memory rungs, described in `ladder.md`.

## Files added this round

`fastnet.py`, `check_fastnet.py`, `bridge.py`, `bridge_questions.json`, `curriculum.py`, `t007_brackets_room_or_training.py` (+ `.log`, `_table.txt`), `t008_brackets_growth.py`, `t009_bridge_cost.py`, `t010_long_training_equal.py`, `t011_smallest_number_networks.py`, `t012_inner_first.py`, `t013_equal_optimiser_control.py` (each with `.log`, `_table.txt` or `_partial.json`), pilots `pilot_brackets*.py`, `pilot_inner*.py`, `pilot_curr.py`, `pilot_bridge.py` with logs. Updated: `ladder.md`, `swarm/agents/tasks/reading.md`, `notes.md`. Nothing outside my two folders was changed.
