# Ladder version 1 (proposal)

Written by the agent `tasks`, 2026-12-12. Code that builds every task and writes every question and answer to a file: `growing_networks/work/tasks/ladder_v1.py` (output `ladder_v1_questions.json`, 64 to 486 questions per task). Nothing in `growing_networks/core/` is changed. Every task uses the core `Task` class, so scoring stays exact: every question is listed and mastery means every question is right.

## What the ladder is for

A ladder is a list of tasks in a fixed order, where each rung adds one new demand. A growth rule is judged by how little it adds when it climbs: network size against the smallest size known to work, and examples needed for each rung with and without the rungs below it. Rungs 1 and 2 have measured answers already (see "What is measured"). Rungs 3 to 6 are defined but not measured except for t005.

## Rung 1. Yes or no, one to three inputs (all 276 functions)

All 4, 16 and 256 true/false functions of one, two and three inputs. `tasks.boolean_function(n, number)` already defines them. The smallest network for each is in `smallest_networks.json` (proven): no function of two or three inputs needs more than one hidden node when inputs may connect straight to the output. The number needing one is 2 of 16 (two inputs) and 152 of 256 (three inputs).

**Held back for testing rules.** Functions that map onto each other by renaming inputs, flipping an input or flipping the answer cost exactly the same, so a rule tuned on one member of a class has seen them all. Whole classes are therefore held back, never single functions. The 14 three-input classes are named by their smallest member:

| Use | Classes (size of class) | Hidden nodes / connections needed |
|---|---|---|
| Developing rules | 1 (16), 3 (24), 6 (24), 7 (48), 15 (6), 23 (8), 25 (48), 60 (6) = 180 functions | 0/3, 0/2, 1/6, 0/3, 0/1, 0/3, 1/6, 1/5 |
| Held back for testing | 22 (16), 24 (8), 27 (24), 30 (24), 105 (2) = 74 functions | all 1 hidden; 7, 7, 5, 7, 7 connections. Class 105 is three-input parity |
| Constants | 0 (2) | 0/0 |

All 16 two-input functions are development tasks (4 classes: constants, one input, and/or style, same/different).

## Rung 2. Whole numbers 0 to 7

| Task | Inputs | Outputs | Questions | Question and answer |
|---|---|---|---|---|
| `n_equal` | a, b in 0..7 | 1 | 64 | is a = b |
| `n_plus_one_check` | a, b | 1 | 64 | is b = a + 1 |
| `n_less` | a, b | 1 | 64 | is a < b |
| `n_compare` | a, b | 3 (a<b, a=b, a>b) | 64 | exactly one of the three is True |
| `n_plus_one` | a in 0..6 | 7 (the answer is 1..7) | 7 | the output node for a + 1 is True, the others False |

Answers that are numbers use one yes/no output node per possible answer. The core evaluator scores that exactly (a question is right when every output node has the right sign), so this needs no change to the evaluator. It also avoids deciding that an answer "3" sits between "2" and "4".

## Rung 3. One operator, small numbers

| Task | Inputs | Outputs | Questions | Question and answer |
|---|---|---|---|---|
| `n_add_check` | a, b in 0..3, c in 0..6 | 1 | 112 | is a + b = c |
| `n_add` | a, b in 0..3 | 7 (0..6) | 16 | a + b |
| `n_sub` | a, b in 0..3 | 7 (-3..3) | 16 | a - b |
| `n_mul` | a, b in 0..3 | 10 (0..9) | 16 | a x b |

## Rung 4. The operator is part of the question (a small calculator)

The middle input is the operator: 0 means +, 1 means -, 2 means x. The network has to read it and act on it.

| Task | Inputs | Outputs | Questions | Held back |
|---|---|---|---|---|
| `c_plus_minus` | a, op in {0,1}, b | 10 (-3..6) | 32 | none |
| `c_all_ops` | a, op in {0,1,2}, b | 13 (-3..9) | 48 | the 7 multiplication questions with an operand equal to 3 are the test set (rules are developed without seeing their answers) |

## Rung 5. Brackets

`e_brackets`: inputs a, op1, b, op2, c in 0..2 with ops in {+, -, x}, plus a last input `shape`. Shape 0 means (a op1 b) op2 c. Shape 1 means a op1 (b op2 c). 3 x 3 x 3 x 3 x 3 x 2 = 486 questions, answers -4 to 8 (12 values occur), one output node per answer. The same operators and numbers give different answers under the two shapes, so the bracket is part of the question.

## Rung 6. Fractions

`f_equal` and `f_less`: inputs p, q, r, s with p, r in 0..4 and q, s in 1..4, 400 questions each. Answer: is p/q = r/s (decided as p s = r q) and is p/q < r/s. Three ways to show a fraction are worth measuring against each other, in this order of how little they impose:

1. **Two whole numbers** (numerator and denominator), each shown by any rung 2 representation. Imposes nothing about fractions; the network has to find the cross-multiplication or the ratio itself.
2. **A learned code for each (p, q) pair** (20 codes). Imposes nothing, and cannot say anything about a pair it has not seen.
3. **A value on a line** (p/q as one node). Imposes that a fraction is a single size. This makes `f_less` linear and `f_equal` a narrow window. It is the opposite of least imposed and is the ceiling to compare with.

Not measured. I have not read the literature on how people hold fractions; this section is a proposal.

## What "least imposed" means, as something that can be measured

A representation imposes a design when it hands the network structure that the network could have found for itself. Three numbers, all computable:

1. **Structure handed over.** For a set of tasks, the number that a single linear split of the input nodes already answers with no hidden node at all (exact test, `imposition.py`). More tasks solved with zero hidden nodes means more structure supplied by the representation.
2. **Free parts added.** The number of input nodes the representation needs, plus any learned code numbers.
3. **Cost.** Steps to mastery, hidden nodes needed, and the carry-over measures: held-out questions right inside and beyond the taught range, and steps to learn the next rung after the one below.

A representation A imposes less than B when A hands over fewer tasks (1) at a cost (3) no worse than a set margin, which I suggest as twice the best cost found. Learned codes are the floor for (1): they hand over nothing, so everything they need is found by the error signal. A rule to decide between two representations then reads: take the one with the smaller handed-over count among those within twice the cheapest.

## What is measured so far

All results are on the board and in `growing_networks/records/experiments.jsonl`.

* `t001-booleans-three-ways`: how true and false is shown (+1/-1, 1/0, one input line for true and one for false) does not change the number of hidden nodes needed. It changes steps: for "same" with one hidden node, signed 24, dual-rail 42, 1/0 at the same step size 319, 1/0 with its own tuned step size 31 (medians, 10 seeds). Most of the 1/0 penalty is step size.
* `t002-equality-of-numbers`: no representation carries equality from 0..5 to the unseen 6 and 7 (0 of 10 seeds fully right, except 1 of 10 for magnitude with 16 hidden nodes). The control that scrambles the order of sizes did best (5 of 10 at 8 hidden nodes) because 6 and 7 then fall inside the trained range.
* `t004-carry-over-numbers`: inside the taught range one node carrying the size gets 28 of 28 held-out questions on 8 of 10 seeds. It needs 30 steps to finish 0..7 after 0..5 against 320 from nothing.
* `t003-learned-number-codes`: with free codes, "a < b" makes the codes line up with the number (0.87 against 0.45 at the start); equality and "plus one" do not.
* `t005-ladder-v1-difficulty`: plain descent with a fixed number of hidden nodes masters rungs 2 to 4 (4 to 16 hidden nodes for one-node-per-value inputs, 4 to 32 for the single-size node) and masters none of the brackets rung (0 of 5 seeds at 4 to 64 hidden nodes, 5000 steps). The break between one operator and nested expressions is where a growth rule has something to prove. The 64-hidden-node columns diverge at step size 0.1 and say nothing about capacity. Table: `t005_table.txt`.
* `t006-carry-over-robustness`: t004 again with other settings and seeds. Same ordering, weaker carry-over (28 of 28 held-out on 3 of 10 seeds for the size node, median 27).
* Shared-network yardstick for several skills: `multi_yardstick.py` (see `handoff.md`).

## Which way of posing a problem imposed least and cost least?

Plain answer on the evidence so far (details and the caveats are in `handoff.md`): for yes/no values the choice does not change the size needed; use +1/-1 or the two-line form, or 1/0 with a tuned step size. For numbers, the single size node costs least and carries most to unseen numbers inside the range, but it imposes an order that equality does not need. One input node per number imposes least about order, costs about the same to learn, and carries nothing to unseen numbers. Learned codes impose nothing and build a number line only when the task asks for order.


---

# Round two additions (agent `tasks`, 2026-12-12)

Everything in version 1 above stands. What changed: brackets are no longer "unreachable", the bridge to them is defined with every question listed, two number rungs have a proven smallest network, and the statement that "equal does not carry beyond the taught numbers" needs a qualification.

## Why the brackets rung broke in round one

Not for lack of room. A network with 128 hidden nodes in one layer masters all 486 bracket questions on 5 of 5 seeds (5,850 to 13,550 steps, every network rebuilt in the core and scored 486 of 486, `t007`). Round one stopped at 5,000 steps of plain descent with one step size for every strength; at that point 0.71 of the questions were right and still rising (0.86 at 60,000 steps). Networks of 64 hidden nodes, a size round one tried, also answer every bracket question (two layers of 32: 1 of 5 seeds in `t007`, plus 2 of 2 on pilot seeds 100 and 101, at 34,400 to 57,300 steps), but 64 hidden nodes in one layer reached only 0.98 and three layers of 16 (48 hidden) reached 0.99 within 60,000 steps. So room exists at 64; finding it needs a per-strength step rule and 4 to 10 times more steps. The smallest network that answers all 486 is not known: between 48 (reaches 0.99) and 64 (mastered on 3 of 7 runs).

Two things that did not help: teaching the inner expression first (`t012`) and a growth rule that adds a node when learning stalls (`t008`: 65 to 70 hidden nodes after 80,000 steps, 0.98 to 0.99 right, 0 of 5 mastered; same as a fixed network of that size).

## The bridge (rungs B1 to B5), `bridge.py`, `bridge_questions.json`

One input layout and one set of 13 answer nodes (values -4 to 8) for every rung, so one network can be taught the rungs in turn. Inputs, one node per value: a (3), op1 (3), b (3), op2 (3), c (3), shape (5), op3 (3), d (2). Operators: plus, minus, times. Answer nodes are true exactly for the answer. Every question and answer is in `bridge_questions.json`.

| Rung | Question | Values | Questions | Held back |
|---|---|---|---|---|
| B1 two terms | a op1 b | a, b in 0..2 | 27 | 3 (scatter) |
| B2 three terms, bracket on the left | (a op1 b) op2 c | 0..2 | 243 | 51 (27 with times twice, 24 scatter) |
| B3 three terms, either bracketing | (a op1 b) op2 c or a op1 (b op2 c), the shape node says which | 0..2 | 486 | 96 (54 times twice) |
| B4 four terms, left-nested | ((a op1 b) op2 c) op3 d | 0..1 | 432 | 55 (16 times three times) |
| B5 four terms, all five bracketings | ((ab)c)d, (a(bc))d, a((bc)d), a(b(cd)), (ab)(cd) | 0..1 | 2,160 | 283 (80) |

Held back for testing rules, never trained on: (1) every question whose operators are all "times" (B2 and up), so the rule "multiply twice" is never shown; (2) a fixed random 10% of the rest (draw seed 7). Mastery in the bridge experiments means every non-held-back question right; the held-back questions are scored separately. B5 is defined but not measured (too large for one core in this budget).

Measured (`t009`, 3 seeds, two layers of 32, Adam 0.003): from scratch B2 takes 2,950 to 4,100 steps, B3 11,600 to 51,300, B4 5,100 to 5,400. Carrying one network through B1, B2, B3, B4 did not make the next rung cheaper: B2 after B1 2,500/3,250/1,950 (no difference), B3 after B1 and B2 mastered on 1 of 3 seeds in 60,000 steps (scratch 3 of 3), B4 after B3 18,700 to 20,700 on 2 of 3 seeds (scratch about 5,200). Skipping B2 (B1 then B3) mastered B3 on 3 of 3. After the last rung the earlier rungs were only 0.01 to 0.12 right, because the same inputs get different answers on different rungs. The held-back "times twice" questions were answered right on 0.04 to 0.09 (B3 from scratch). So on this ladder the headline measure (does mastering a rung make the next cheaper) came out negative for this plain network with one shared set of inputs; the rungs are not nested in meaning, which a rule that grows or protects nodes has a chance to exploit and a plain network does not.

## Smallest known networks for number rungs (`t011`)

| Task (numbers 0..7, 64 questions) | Smallest hidden nodes | Connections (magnitude code) | Status |
|---|---|---|---|
| n_equal (a = b) | 1 | 5 | Hidden count PROVEN: zero hidden is impossible for any code that shows each number on its own input nodes (the output is a sum of one term per number, and (a,a)+(b,b) = (a,b)+(b,a) in such a sum while the first two must be yes and the last two no); one hidden node is built by hand and scored 64/64 by the core. Connections: 5 is the best known and fewer is impossible with one hidden node (argument in the t011 file header); not searched for two or more hidden nodes |
| n_plus_one_check (b = a + 1) | 1 | 5 | Same argument ((a,a+1) + (a+1,a+2) = (a,a+2) + (a+1,a+1)); built and scored 64/64 |

How it is built: the hidden node reads b - a; the output reads a, b and the hidden node. Plain training with exactly one hidden node found it on 0 of 20 seeds in every cell (magnitude and one-node-per-number codes, Adam 0.01, 6,000 steps): the smallest network exists and is not found by training.

## Does "equal" carry past the taught numbers? (`t010`, `t013`)

Round one said no (0 of 10 seeds). With a hidden layer of 32, Adam, and 60,000 steps, yes for the single-size-node code: taught 0..5, "equal" on 6 and 7 fully right on 4 of 5 seeds, "one more" on 5 of 5; taught 0,1,2,5,6,7, both tasks fully right on 3 and 4 on 5 of 5. Binary and thermometer codes do not carry without a pull toward small strengths. A pull of 3.0 stopped the magnitude code from mastering at all, and on binary it gave a late rise on some seeds but not a clean jump. `t013` settles the cause: it is long training, not the step rule. Plain descent (8 or 32 hidden) also reaches 28 of 28 held-back right on 5 of 5 seeds at 20,000 steps, for both tasks; at first mastery the held-back score was only 0.79 to 0.93 for "equal". Only numbers one step beyond the taught range were tested.

## A rung that needs memory (not run)

Definition: sequences of three numbers in 0..2 shown one item per time step through the same input nodes; after the third item the question is "are the first and the last item equal" (27 sequences, every one listed). The answer depends on the first item, which is gone from the inputs by the time the last arrives. A network without loops cannot do it from one-item inputs; it can do it only if all three items are shown at once, which is a different task (a table), not memory.
What would have to be added: (1) a delayed connection, a connection from any node (a later hidden node or an output) back to any node, read one time step late, with its own strength and plasticity; (2) the evaluator would run a network over the items of a question in order, carrying the delayed values, and read the answer after the last item (`tasks.py` and `evaluator.py` are protected, so this is a proposal for a new task kind and a new evaluator version, old scores keeping their version); (3) the gradient has to be passed back through the steps, so `error_and_slopes` needs a version that unrolls the steps. Smallest expectation: one hidden node that holds the first item in a loop plus one node that compares.

## Compressed numbers (not run)

A size node on a logarithmic scale: value v shown as log(1 + v) / log(8) scaled to -1..1 on 0..7. Not measured. `t010` suggests the first thing to ask of it is the same question: does equality carry to numbers beyond the taught range.


---

# Round three additions (agent `tasks`, 2026-12-12)

Full account with tables: `swarm/agents/tasks/handoff-round3.md`.

* **The ladder as one network.** 16 rungs in order (copy, not, and, or, same, different, three-term yes/no expression with the operators in the question, equal, less, one more, add, calc, B1 to B4), numbers shown three ways (one node per value, one node carrying the size, binary digits). Code `r3_climb.py`; every question and answer is built by `raw_questions` there. One network masters all 16 with every earlier rung kept (3 of 3 seeds, three representations): 216 hidden nodes (one node per value), 220 (binary), 497 (size node), against 301, 285 and 433 for 16 separate networks. Work is 4 to 6 times that of separate networks (`t014`).
* **A rung is cheaper in the climb only where it is a smaller case of an earlier rung**: B1 (same operators as calc, numbers 0 to 2) needs 0 new nodes and about 5% of the steps for onehot and binary.
* **Unprotected climb** stops (forgetting plus a restore rule that does not converge), seed by seed, at `less`, `add` or `calc` (`t016`, `t017`).
* **First rung with state and actions: the stones game** (`r3_stones.py`; definition and exact yardstick in its header). Learned from game results in 20 to 80 updates with one node per pile size or binary digits; not in 6,000 updates when the pile is one node holding its size, although that network can hold the rule when told the right move (`t015`).
* Representation matters most where the task is periodic or needs a lookup: the size node is cheapest for `less` and `one more` (an order), most expensive for add and the brackets, and unlearnable from game results for the stones game (pile mod 3).
