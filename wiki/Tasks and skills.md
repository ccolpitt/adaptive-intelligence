# Tasks and skills

Three words are used strictly. A **skill** is a family of related tasks. A
**task** is one member of the family, defined by a complete list of questions
and right answers. A **question** is one set of inputs with its right answer.
Because every question of a task is listed, we can check a network exactly: a
task is **learned** only when every question is answered correctly. Terms:
[[Glossary]].

## The skills so far, and the tasks in each

| Skill | Tasks in it | How many tasks exist |
|---|---|---|
| Logic on true-or-false inputs | copy, not, and, or, same, different, three-term expressions, random truth tables | 4 with one input, 16 with two, 256 with three, 65,536 with four |
| Comparing small numbers | equal, less than, one more | a handful |
| Arithmetic on small numbers | add, and the calculator task "a (operator) b" | a handful |
| Expressions with brackets | the rungs B1 to B5 | 5 |
| The stones game | one game, 12 starting piles | 1 |
| Board games | tic-tac-toe, drop-three, Connect Four | 3 |

**An honest consequence of these words.** Most of the sharing results are
about many *tasks inside one skill*: the "32" in the scale experiment is 32
tasks of the logic skill. Sharing and carry-over *between skills* has been
tested only on the ladder and between games, and that is where it was weak.

## 1. True-or-false tasks (the first rungs)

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

"Same" and "different" matter because they are the first tasks a network
with no hidden node cannot do. They are the first real test of any rule that
adds nodes.

## 2. Named three-input tasks used in the sharing experiments

These four are used again and again, because the smallest network that does
all four is known (three hidden nodes).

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
and about four billion of five inputs. Some are kept away from a search and
used later to test what it found.

- A three-input task has 8 questions.
- A four-input task has 16 questions.
- A five-input task has 32 questions.

A caution: random tasks have no built-in relationship to each other. Real
tasks do (skipping is close to dancing). So experiments on random tasks
measure sharing, but they understate carry-over.

## 4. Number tasks

Numbers are small whole numbers, usually 0 to 7.

| Task | What it asks |
|---|---|
| equal | Are the two numbers the same? (64 questions for 0 to 7) |
| less | Is the first number smaller than the second? |
| one more | Is the second number exactly one more than the first? |
| add | What is a + b? |
| calc | "a (operator) b", where the operator (plus, minus or times) is itself one of the inputs. The network has to read the operator and act on it, like a small calculator. |

## 5. Expressions with brackets (the bracket bridge)

A small sum with three or four numbers, where brackets say which part to do
first. The numbers are 0, 1 or 2 and the operators are plus, minus and times.
The same numbers give different answers depending on the brackets:
(2 - 1) x 2 = 2, but 2 - (1 x 2) = 0. So the network must work out the inner
part first.

| Rung | What it asks | Questions |
|---|---|---|
| B1 | a (op) b | 27 |
| B2 | (a op b) op c | 243 |
| B3 | either (a op b) op c or a op (b op c); one input says which | 486 |
| B4 | four numbers, brackets nested to the left; numbers 0 and 1 | 432 |
| B5 | four numbers, all five ways of bracketing | 2,160 (not yet mastered) |

## 6. The ladder, in order

One network was taught these 16 rungs in order and kept all of them
([[The ladder climb]]):

copy, not, and, or, same, different, three-term expression, equal, less, one
more, add, calc, B1, B2, B3, B4.

## 7. The first task with state and actions: the stones game

Everything above is one question and one answer. In the stones game the
network must act several times, and an early mistake cannot be repaired.

A pile holds 1 to 12 stones. Two players take turns. Each turn a player takes
one or two stones. Whoever takes the last stone wins. The network plays first
against a perfect opponent, and is told only whether it won or lost at the
end. The right move is to leave the opponent a multiple of three. The game is
small enough to check exactly: mastery means winning from every pile that can
be won.

## 8. Small board games (the bridge toward Connect Four)

| Game | Board | Solved exactly? |
|---|---|---|
| Tic-tac-toe | 3 by 3, three in a row | Yes: 4,520 positions scored |
| Drop-three | 4 by 4, three in a row, pieces fall to the lowest free cell | Yes: 23,930 positions |
| Connect Four | 6 by 7, four in a row, pieces fall | Solved in principle; we score against solvers that look 1 to 10 moves ahead |

For the two small games, a policy is scored on **every position it could
face**: the share where its move keeps the best result that perfect play
allows.
