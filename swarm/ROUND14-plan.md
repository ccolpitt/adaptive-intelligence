# 20261216 Plan for round fourteen (a proposal; the project owner may change it)

*Written by the coordinator on 16 December 2026 at about 04:25 UTC,
after round thirteen closed. Round fourteen is scheduled to start at
22:00 Pacific time on 16 December 2026 (06:00 UTC on 17 December). The
coordinator will turn this plan into `swarm/ROUND14.md` and one brief
for each agent at that time. Anything here can be changed before then.*

## What rounds twelve and thirteen say to do next

Findings are in `wiki/Findings.md`. In one line each:

1. **Forgetting happens at the outputs.** A later task erases the
   answers an earlier task wrote. When later tasks leave those answers
   alone and the earlier task's neurons are protected, learning that
   learns the rule also lasts, in 60% of runs (finding R6). Both
   protections are outside hands today.
2. **"Simple first" works when the simple answer is a step of the
   complex one and the complex task can read it** (findings R2, Q8).
3. **Under the rule of no outside hands, one network is not yet cheaper
   to teach than separate networks, and stores more** (findings R4, Q3).
   The two designs that came out ahead (sharing by a quick test, finding
   P1; reading earlier answers, finding R2) have not been rebuilt under
   the rule.
4. **A search finds better learning rules than we write**, if its score
   charges for the right things (finding R8).
5. **Number vectors line up by value when tasks need order**, but the
   space did not yet help later learning (finding R3).
6. **Three output channels serve every task so far** (finding R5).
7. **Switching neurons off pays only from about 256 neurons wide**, and
   needs a different layout (finding R1).
8. **Connect Four with no search is level with a perfect player looking
   6 to 7 single moves ahead; teaching only proven results brought it
   level with 8** (finding R9).

## Proposed agents (ten, about 290 credits)

The order follows the owner's priorities: learning efficiency first,
memory second, the cost to answer later.

| Agent | Question | Rests on |
|---|---|---|
| `protect` | Can the network protect by itself what an earlier task relies on (its answers and its neurons), with no teacher supplying answer ranges or saying what to lock, and keep both the rule and the task? | R6, R5, Q2 |
| `onebuild` | Put sharing by a quick test and reading earlier answers into the one program that meets the rule, with the layout of finding R1. Is one network then cheaper to teach, in seconds, on chains of the task bank? | Q3, P1, R2, R1, R4 |
| `deepsearch` | A search over the learner's rules whose score includes held-back accuracy, durability and neurons, with the curvature method in the space. Does it find rules that give deep learning? | R8, R6, Q5 |
| `snowball` | Along chains of three to seven tasks, with answers readable and protected, does each task make the next cheaper, more than spare room does? Sorted stages against mixed stages | R2, Q1, the literature note |
| `predictor` | Learn a small model of true hidden quantities first, with no task answers; then give each new task a tiny part. Does this cut exposures, against an unrelated-task control? A test of the world model that can fail | R3, Q7, the literature note |
| `embed2` | The embedding space with room to grow and one vector for a value whether read or answered. Does it then help later tasks, and do "true" and "on" come together? | R3 |
| `kindsense` | Can the network tell what kind of answer a question calls for from its meaning, and not from matching words, for kinds of question never taught? | R5, Q4 |
| `breadth` | Connect Four with no search: train on a wide range of positions (random openings, positions it rarely meets) and on proven results from a deeper search. How far past 8 single moves? | R9, R7 |
| `imagine` | A learned model of a small game that the network practises in (imagined games). Does it cut the real games needed, and does it help with no search at play time? | R9, N5, the owner's Dreamer hypothesis |
| `recheck2` | Rebuild findings P1, P2 and R2 in the one program that meets the rule, and re-test one result of round thirteen on new random starts | R4, the owner's request to stay paranoid |

## Decisions the owner may want to make first

1. Whether "looking 8 moves ahead" in the definition of Connect Four
   mastery means 8 single moves (both players counted) or 8 of the
   network's own moves.
2. Whether the channels proposal
   (`swarm/agents/channels/proposed_2b.md`) replaces section 2b of
   `wiki/Formal definitions.md`.
3. Whether protecting earlier tasks by locking is acceptable as a step on
   the way, given the owner's dislike of freezing, as long as the aim is
   a rule the network applies to itself.
