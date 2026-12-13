# 20261213 Tasks and skills

*What the networks in this project are asked to learn, task by task, with
the exact questions. Read it to know what a name such as "same", "calc" or
"bracket task 3" refers to in any other page. Brought up to date on 14
December 2026, after round ten. A larger bank of skills and tasks is being
built in round eleven and will be described on its own page.*

Three words are used strictly. A **skill** is a family of related tasks. A
**task** is one member of the family, defined by a complete list of
questions and right answers. A **question** is one set of inputs with its
right answer. Because every question of a task is listed, we can check a
network exactly: a task is **learned** only when the network answers every
one of its questions correctly. "Mastery" belongs to a skill, not to a
task: it is the share of questions answered correctly on tasks of the skill
that were held back from training. Other terms are in [[Glossary]].

A **network** is made of artificial neurons. A **hidden neuron** sits between
the inputs and the answer, and the size of a network is counted in hidden
neurons. Older files call neurons "nodes".

## The skills so far, and the tasks in each

| Skill | Tasks in it | How many tasks of this kind exist |
|---|---|---|
| Logic on true-or-false inputs | copy, not, and, or, same, different, three-term expressions, random truth tables | 4 with one input, 16 with two, 256 with three, 65,536 with four |
| Comparing small numbers | equal, less than, one more | a handful |
| Arithmetic on small numbers | add, and the calculator task "a (operator) b" | a handful |
| Expressions with brackets | bracket tasks 1 to 5 | 5 |
| The stones game | one game, with 12 starting piles | 1 |
| Board games | tic-tac-toe, drop-three, Connect Four | 3 |

**What follows from these words.** Most of the results on sharing neurons
are about many *tasks inside one skill*: the "32" in the scale experiment is
32 tasks of the logic skill. Sharing and carry-over (a new task is cheaper
because of tasks already learned) *between skills* has been tested only on
the task ladder, between games and between channels such as pictures and
symbols. On the task ladder it was weak for tasks that do not contain one
another ([[Findings]]: finding L6). Between games it works when the two
games share the rule for winning, and not when that rule changes (finding
O3). Between channels it worked in the cases tried (findings J9 and K6).

## 1. True-or-false tasks (the first tasks of the task ladder)

Each input is true or false, and the answer is true or false.

| Task | Inputs | Questions | What it asks |
|---|---|---|---|
| copy | 1 | 2 | The answer is the input. |
| not | 1 | 2 | The answer is the opposite of the input. |
| and | 2 | 4 | True only if both inputs are true. |
| or | 2 | 4 | True if either input is true. |
| same | 2 | 4 | True if the two inputs are equal. |
| different | 2 | 4 | True if the two inputs differ. |
| three-term expression | 3 | 8 | For example (A and B) or C. |

"Same" and "different" matter because they are the first tasks that a
network with no hidden neuron cannot learn. They are the first real test of
any rule that adds neurons.

## 2. Named three-input tasks used in the sharing experiments

These four are used again and again, because the smallest network that
learns all four is known: it has three hidden neurons
([[Findings]]: finding A2).

| Task | What it asks (inputs a, b, c) |
|---|---|
| same_ab | Are a and b equal? |
| same_bc | Are b and c equal? |
| same_ac | Are a and c equal? |
| parity3 | Is an odd number of a, b, c true? |

## 3. Random tasks (for experiments with many tasks)

When we need 8, 16 or 32 tasks, each one is a **random truth table**: for
every combination of inputs, the right answer was chosen by coin flip. There
are 256 possible true-or-false tasks of three inputs, 65,536 of four inputs,
and about four billion of five inputs. Some are held back, meaning kept away
from a search and used afterwards to test what it found.

- A three-input task has 8 questions.
- A four-input task has 16 questions.
- A five-input task has 32 questions.

A caution: random tasks have no built-in relationship to each other. Real
tasks do (skipping is close to dancing). So experiments on random tasks
measure how well neurons can be shared, but they understate carry-over.

## 4. Number tasks

Numbers are small whole numbers, usually 0 to 7.

| Task | What it asks |
|---|---|
| equal | Are the two numbers the same? (64 questions for 0 to 7) |
| less | Is the first number smaller than the second? |
| one more | Is the second number exactly one more than the first? |
| add | What is a + b? |
| calc | "a (operator) b", where the operator (plus, minus or times) is itself one of the inputs. The network has to read the operator and act on it, like a small calculator. |

## 5. Expressions with brackets: the five bracket tasks

A small sum with three or four numbers, where brackets say which part to do
first. The numbers are 0, 1 or 2 and the operators are plus, minus and
times. The same numbers give different answers depending on the brackets:
(2 - 1) x 2 = 2, but 2 - (1 x 2) = 0. So the network must work out the inner
part first. Older reports call these B1 to B5. Finding numbers also start
with letters, so this wiki writes "bracket task 3".

| Task | What it asks | Questions |
|---|---|---|
| Bracket task 1 | a (op) b | 27 |
| Bracket task 2 | (a op b) op c | 243 |
| Bracket task 3 | either (a op b) op c or a op (b op c); one input says which | 486 |
| Bracket task 4 | four numbers, brackets nested to the left; numbers 0 and 1 | 432 |
| Bracket task 5 | four numbers, all five ways of bracketing | 2,160 (no network has learned it yet) |

Bracket tasks 1 to 4 are **nested tasks**: each contains the one before it,
because working out `(a op b) op c` includes working out `a op b`. That is
why a network that has learned bracket task 2 starts with much of what
bracket task 3 needs. The first result of sharing neurons that was cheaper
than separate networks came on these four tasks ([[Findings]]: finding K1).

## 6. The task ladder, in order

One network was taught these 16 tasks in order and kept all of them
([[The ladder climb]]): copy, not, and, or, same, different, three-term
expression, equal, less, one more, add, calc, and bracket tasks 1, 2, 3 and
4. In this wiki this list is called **the task ladder**. The Connect Four
yardstick, which is a different thing, is called the solver ladder.

## 7. The first task with state and actions: the stones game

Everything above is one question and one answer. In the stones game the
network must act several times, and an early mistake cannot be repaired.

A pile holds 1 to 12 stones. Two players take turns. Each turn a player takes
one or two stones. Whoever takes the last stone wins. The network plays first
against a perfect opponent, and is told only whether it won or lost at the
end. The right move is to leave the opponent a multiple of three. The game is
small enough to check exactly: the game is learned when the network wins
from every pile that can be won.

## 8. Small board games (the bridge toward Connect Four)

| Game | Board | Solved exactly? |
|---|---|---|
| Tic-tac-toe | 3 by 3, three in a row | Yes: 4,520 positions scored |
| Drop-three | 4 by 4, three in a row, pieces fall to the lowest free cell | Yes: 23,930 positions |
| Connect Four | 6 by 7, four in a row, pieces fall | Solved in principle; we score against solvers that look 1 to 10 moves ahead |

For the two small games, a policy (a network that chooses moves) is scored
on **every position it could face**: the share of positions where its move
keeps the best result that perfect play allows. A higher share is better.
For Connect Four the score is the share of points won against solvers; see
[[Connect Four]].
