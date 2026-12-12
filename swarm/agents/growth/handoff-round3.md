# Handoff, round three: growth

Started 10:28 UTC, written about 11:55 UTC. Nothing is running. Code in `growing_networks/work/growth/`: `r3lib.py` (own error, step rules, restart, work ledger), `r3grow.py` (many skills, joint teaching, rethink), `gr020_wall_one.py`, `gr022_cheap_sharing.py`, `gr023_curve.py`; results in `gr020_results.json`, `gr022_results.json`, `gr023_results.json`, logs `gr0NN.log`. Core 6 only. Nothing outside my two folders was touched. Round-one and round-two files are unchanged.

## 1. The curve: hidden nodes against number of skills (gr023)

Medians over 10 seeds (3000-3009). Skills are random truth tables, one output column per skill, complete question lists, signed representation (True=+1), non-fading error. Every arm keeps every skill (kept 1.000, 10/10 seeds).

| Inputs (questions) | Way of teaching | Hidden at 8 skills | 16 | 32 | Work to teach 32 (connection uses) |
|---|---|---|---|---|---|
| 5 (32) | one skill per node | 16 | 32 | 66 | 1.23e8 |
| 5 | freeze-and-read | 11 | 16 | 19 | 1.25e8 |
| 5 | freeze-and-read, rethink before growing | 9 | 12 | 15 | 3.8e8 |
| 5 | all skills together from the start | 6 | 8 | 9 | 3.6e7 |
| 5, zero_one representation | freeze-and-read / together | 16 / 6 | 23 / 8 | 30 / 10 | 3.0e8 / 4.3e7 |
| 4 (16) | one skill per node | 9 | 19 | 37 | 2.1e7 |
| 4 | freeze-and-read | 6 | 8 | 8 | 1.6e7 |
| 4 | rethink before growing | 4 | 6 | 7 | 4.8e7 |
| 4 | together | 3 | 5 | 5 | 5.1e6 |
| 4, zero_one | freeze-and-read / together | 9 / 4 | 12 / 4 | 14 / 6 | 4.0e7 / 6.4e6 |
| 4, core squared error (control, capped 1500 steps and 40 nodes) | freeze-and-read | 40 | 40 | 40 | 7.6e8 |

Reading: kept apart, nodes grow in proportion to skills (about 2 per skill at 5 inputs, 1.2 at 4). With sharing they grow much more slowly. Caveat: the curve flattens partly because a network with k hidden nodes and n inputs can express at most about 2^(n)-question patterns; at 4 inputs there are only 16 questions, so the ceiling is near. The 5-input curve (19 against 66) is the fairer one. Also, a skill set of random truth tables is not a skill set with structure; I did not test structured ones at scale.

The sharing rule that works: for skills known up front, teach them together with growth on the stall. For skills one at a time, freeze what old skills depend on and let the newest read every node; optionally try a rethink before adding a node.

## 2. Wall one (gr020): fell

Fixed smallest known size (1 hidden for each of the 12 random three-input functions of gr019, 2 hidden for four-input parity), 10 fresh seeds 2000-2009, no growth, no added nodes.

| Arm | Representation | 12 functions mastered (120 runs) | Parity4 at 2 hidden (10 seeds) |
|---|---|---|---|
| Core squared error (control) | signed | 55.8% (6 functions never) | 0/10 |
| Error without the output's own slope | signed | 100% (120/120), median 60 steps, work 3,444 | 7/10 |
| Same + restart one random hidden node every 400 steps | signed | 100% | 10/10 |
| Per-connection step size (rms), core error | signed | 98.3% | 0/10 |
| Core error | zero_one | 72.5% | 0/10 |
| Non-fading error | zero_one | 100% (median 404 steps) | 6/10 |
| Non-fading error + restart every 400 | zero_one | 100% | 0/10 |

Verdict: refuted, on one of seven predictions only (zero_one parity4 with restart at 90%). Cause: zero_one learns about seven times slower, so a 400-step restart cuts runs short. Not tested: a longer restart period for zero_one.

Rule: WHEN an output is saturated with a question wrong and the error is flat, DO train on the error that leaves out the output's own slope. WHEN a node-limited task still plateaus at 1 or 2 wrong questions, DO redraw the strengths of one random hidden node every few hundred steps (signed).
The error is a choice about how the task is posed; I name it as a representation-level choice. The scorer was untouched (mastery is read by the sign exactly as before).

## 3. Cheap sharing (gr022): done at the stated target

Four skills (same_ab, same_bc, same_ac, parity3), seeds 4000-4019, fixed order on even seeds, random on odd; proven smallest 3 hidden, 31 connections.

| Rule | Hidden | All four kept | Connections | Work against one skill per node |
|---|---|---|---|---|
| One skill per node | 4 on 20/20 | 20/20 | 28 | 1.0 (7.3e4) |
| Freeze-and-read | 4 | 20/20 | 46 | 1.2 |
| Rethink before growing: redraw hidden strengths, teach all skills so far together, 300 steps, twice, then add a node if it failed | 3 on 19/20 | 20/20 | 36 | 5.8 |
| Same but keeping the old strengths | 4 (0 wins) | 20/20 | 46 | 7.5 |
| All four together from the start, growth on stall | 3 on 20/20 | 20/20 | 36 | 0.73 |
| Fixed 3 nodes, together | 3 | 18/20 | 33 | 0.71 |

Round two's rule cost 32 to 121 times the examples; the work units differ (work counts one pass per question for all skills at once), so the two numbers are not directly comparable, but 5.8 against one skill per node is under the ten-times target. Why it works: joint teaching costs the same per step as one skill, because one forward pass serves every output.
The rethink attempts at skills 2 and 3 are futile (about 2 of every 3 attempts); a cheap "can this many nodes hold them" test would cut the work further (idea i088).

## 4. Carry-over at scale (gr023, freeze-and-read)

Yes in steps and nodes. Mean steps by skill: 5 inputs 302 (skills 1-2), 219 (3-5), 175 (6-10), 131 (11-20), 75 (21-27), 85 (28-32). Skills 28-32 need a new node on 14% of skills (5 inputs) and 2% (4 inputs), against 100% at the start. Medians: skills 28-32 take 29 steps at 4 inputs against 112 for skills 2-4; 83 against 249 at 5 inputs. No in charged work: late skills cost 1.7 times the early work, because the dependence check is one pass per old skill and the network is larger. Verdict refuted on that prediction only. Fix idea i087.

## Verdicts and honesty

gr020 refuted (one of seven parts), gr022 refuted (one part: all-kept higher than the core-error control; both 20/20, my prediction was wrong), gr023 refuted (two parts: work late over early, 1.66 and 1.72 against 0.8). gr021 was registered and abandoned without a result because its core-error control ran far too long; gr023 replaces it with a capped control (n=4 only, 1500 steps, 40 nodes), so that control is not at full budget.
Pilots on seeds 0-19 informed the designs; registered runs use fresh seeds. The stall test changed in this round (no fall in the number of wrong questions for 100 steps, no gradient escape clause): the round-two test missed skills that crept down slowly (3 of 32 skills per run never mastered). I did not re-run round two's numbers with the new test.
Assumed: one output column per skill; complete question lists; tanh hidden nodes; rate 0.5 for sgd, 0.02 for adam in joint teaching; 100-step window; nodes never removed. Not verified: that the 31-connection yardstick is reachable by gradient (36 reached); the dependence threshold (any nonzero pull) was chosen after a pilot at 5%, 1%, 0%.
Not done: representation comparison beyond signed and zero_one; structured skill sets; 3 inputs; the "one small rule at every node" theme; wall two (brackets).

## What next

1. Replace the per-skill dependence pass (idea i087) and test whether the cost curve then falls with skills.
2. Cheap futility test for rethinks (i088).
3. Structured skill sets at scale (parity of subsets, comparisons) where the question-count ceiling does not flatten the curve; and 6 inputs.
4. Try the non-fading error and the wrong-count stall rule on the bracket tasks (idea logged earlier this round) and tell `tasks`.
5. For `bridge` and the Connect Four streams: the error that leaves out the output slope is the same as using cross-entropy; where a game network's output is saturated and wrong the same rule applies. Not tried by me.
