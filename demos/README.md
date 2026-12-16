# 20261214 Demonstrations: eleven commands that each show one result

*Written 14 December 2026 by the coordinator, after round eleven. This page
is for showing the project to someone else. Each demonstration is one
command, runs in under two minutes on one processor core, uses random
starts that no experiment used, and cleans up after itself. The
coordinator ran every one of them on 14 December 2026 at about 01:40 UTC;
the "what you should see" column is what they printed then.*

## How to run one

Log in to the machine, then:

```
cd /local/home/cmcol/projects/adaptive-intelligence
demos/run.sh <name>
```

To use a different processor core (the default is core 0), put `CORE=3`
in front: `CORE=3 demos/run.sh share`.

## Words used on this page

- A **network** is made of **neurons**. A **hidden neuron** sits between
  the inputs and the answer.
- A **task** is one small exact job with a complete list of **questions**,
  for example "add two numbers from 0 to 3". A task is **learned** when
  the network gets every question right.
- A **random start** is one training run from one set of random starting
  numbers. Results differ a little from one random start to the next, so
  your numbers will be close to the ones below, not identical.
- **Separate networks** means one small network for each task. That is
  the simple alternative that one shared network has to beat.
- The **learning compute ratio** is the multiplications and additions
  spent teaching the shared network, divided by the same count for
  separate networks. **Below 1 is good**: sharing was cheaper.
- **Held-back questions** are kept out of training and used only to test
  whether the network can answer something it was never shown.
- The **bracket tasks** are small sums with brackets, such as
  (2 - 1) x 2. Each bracket task contains the one before it.

## The demonstrations

| Name | What it shows, in one sentence | Time | Finding |
|---|---|---|---|
| `play` | You play Connect Four against the project's best network. | as long as you like | G1, G2 |
| `bank` | The task bank writes out all its questions and checks every "this task builds on that task" link. | 2 seconds | the task bank page |
| `share` | Sharing neurons only where a quick test says to makes teaching cheaper than separate networks, narrowly. | 20 seconds | P1 |
| `selfpaced` | One learner that chooses its own practice beats practice laid out by hand. | 20 seconds | P2 |
| `experts` | A network switches off most of itself for each task, with nothing reaching in from outside. | 30 seconds | P3 |
| `kinds` | Two kinds of neuron each do a job that ordinary neurons cannot do, or do poorly. | 25 seconds | P5 |
| `grow` | Growing from one neuron and then removing ends at the smallest network known. | 80 seconds | P6, O2 |
| `unseen` | A network of two neurons answers most held-back sums (sums kept out of its training). | 50 seconds | P6, M2 |
| `transfer` | What a network learned on a small board carries over to a larger board it has never played. | 15 seconds | O3 |
| `linelength` | What a network learned about three in a row does not carry over to four in a row. | 90 seconds | P7 |
| `onenet` | The bracket tasks taught to one plain PyTorch program that meets the rule of no outside hands: every task is kept, but it is not cheaper. | 30 seconds | P4 |

Findings are in `wiki/Findings.md`. The seven from `share` to `transfer`
are results that went our way. The last two (`linelength` and `onenet`)
are honest negatives: they show what does not work yet.

## What you should see, and how to read it

### `play`

A board is printed and you type a column number. `--lookahead 200` lets
the network examine 200 positions before each move. Stop with Ctrl-C.

### `bank`

```
checked 101 tasks, 13920 questions in all
77 edges checked
longest chain: 6 steps (a task with no parent is at 0)
RESULT: ALL CHECKS PASSED
```

An **edge** is one link "task B builds on task A": every question of B
can be answered by first answering a question of A and then applying one
small rule. The map of all the links is `wiki/images/task_bank_map.png`.

### `share`

```
jfinal     xsepfinal med 0.86 (0.80-0.97) below1 6/6 right 6  B3 steps [70, 80, 100, 70, 130, 80]
jpart_fit  xsepfinal med 1.23 (1.07-1.36) below1 0/6 right 6  B3 steps [200, 330, 200, 250, 310, 260]
```

Each line is one learner on the four bracket tasks, six random starts.
`med 0.86` is the learning compute ratio (median): the sharing learner
cost 0.86 times what separate networks cost. `below1 6/6` means it was
cheaper on six of six random starts. `right 6` means every task was
learned on all six. `B3 steps` is the number of training steps bracket
task 3 needed; separate networks need about 180. The first line is the
learner of finding P1. The second line is the idea that did not work
(a task that joins reads only part of the shared neurons): its ratio is
above 1, which is bad.

### `selfpaced`

```
HELD  1 ladder sp_base / fixed order with practice on slipped tasks, median of paired ratios 0.72
HELD  2 ladder grown self-paced / fresh_w 1.03
HELD  3 c_ops 16 tasks self-paced / separate 0.67
HELD  4 c_ops 16 tasks laid-out practice on the same network / separate 1.62
HELD  every learner leaves every task right
```

`HELD` means the claim held on these random starts. Line 1: on the
16-task ladder (16 tasks from easy to hard) the self-paced learner used
0.72 times the work of a learner whose practice is laid out by hand.
Line 3: on 16 unrelated tasks it cost 0.67 times separate networks, which
is good. Line 4: the same network with practice laid out by hand cost
1.62 times, which is bad. Line 2 is the weak spot: against separate
networks that are grown from small, the task ladder is only level (1.03).

### `experts`

```
{... 'kept': 24, 'open_mean': 8.08, 'used': 93, 'tasks_per_used': 2.09, 'ov_same': 0.138, 'ov_diff': 0.011, 'fire_share': 0.063}
{'acc': 0.676, 'exact': 0, ... 'base_nearest': 0.753 ...}
```

`kept: 24` means all 24 trained tasks have every question right.
`open_mean: 8.08` means a task leaves about 8 of the network's 128 hidden
neurons switched on (6%). The gates are set by neurons that read a
written instruction, not by the program. `ov_same` against `ov_diff`:
two tasks of the same skill share 14% of their neurons, two tasks of
different skills share 1%. The second line is the weak spot: on six
tasks never trained, 68% of questions are right, and simply copying the
nearest known task would get 75%.

### `kinds`

```
| pointer  | addonly            | 3/3 | add:3        | 3 | 63 | 0.00 | ...
| pointer  | set_prod_group_max | 3/3 | group:3      | 3 | 44 | 1.00 | ...
| largest4 | addonly            | 3/3 | add:3        | 4 | 45 | 0.90 | ...
| largest4 | set_prod_group_max | 3/3 | max:3, add:1 | 1 | 18 | 0.96 | ...
```

`addonly` is a network of ordinary neurons. `set_prod_group_max` may also
use product neurons, a softmax group (neurons whose outputs add up to
one, so they weigh items) and a maximum neuron. The seventh column is the
share of held-back questions answered right. On the pointer task ("give
the item the pointer names") ordinary neurons get 0.00 and the softmax
group gets 1.00. On "largest of four numbers" the maximum neuron needs 18
connections for each answer where ordinary neurons need 45.

### `grow`

```
B1|p|5400 ... {'grow': (3, 184.0, nan), 'R1': (3, 75.0, nan), ... 'R0': (3, 54.0, nan)}
fixed_known|B1|p|5400 ... {'fixed': (3, 184.0, nan)}
fixed_below|B1|p|5400 ... {'fixed': (2, 125.0, nan)}
```

The task is bracket task 1 with product neurons (a product neuron
multiplies two sums of its inputs). In each bracket the first number is
hidden neurons and the second is connections. The network was grown from
one neuron and stopped at 3 hidden neurons, which is the smallest size
known to learn this task. `R1` and `R0` are two ways of removing
connections afterwards: 184 connections fall to 75, or to 54 with the
slower, more thorough way. `fixed_below` is a fixed network of 2 neurons,
which does not learn the task.

### `unseen`

```
decay0.03_w1000|sumdiff|a|5500 ... {'floor': 0.0,  'grown': (2, 71.0, 0.67), 'R1': (2, 60.0, 0.64)}
decay0.03_w1000|sumdiff|a|5503 ... {'floor': 0.03, 'grown': (2, 71.0, 0.88), 'R1': (2, 60.0, 0.91)}
```

The task is sums and differences of two digits; a third of the questions
were held back. In `grown`, the first number is hidden neurons (2) and
the last is the share of held-back questions answered right (0.55 to
0.88 on the four random starts). `floor` is what always giving the
commonest answer would score (about 0.03). A fixed network of 20 neurons
scores about 0.03 on the same test: it memorises.

### `transfer`

```
taught on the 3 by 4 board, never played 4 by 4 -> exact score on 4 by 4: 0.95
taught nothing                                  -> exact score on 4 by 4: 0.679
```

The game is three in a row with falling pieces. The **exact score** is
the share of positions in which the network's move keeps the best result
that perfect play allows; 1.0 is perfect. The taught network scores 0.93
to 0.96 on a board it has never seen.

### `linelength`

```
taught k=2,3 (...) -> exact score on 4 in a row, untouched: 0.809
never taught -> exact score on 4 in a row: 0.784
```

The network was taught two in a row and three in a row, then scored on
four in a row. Choosing moves at random scores 0.769 on this game. So
0.81 is barely above random play: almost nothing carried over.

### `onenet`

```
e2 5800 11s {'all_ok': True, 'H': 50, 'ledger': 7261849017.0, 'sep_H': 56, 'sep_ledger': 661252788.0}
```

`all_ok: True` means all four bracket tasks are right at the end.
`ledger` divided by `sep_ledger` is the learning compute ratio by
formula: here about 11, and 5 to 7 on the other two random starts. That
is bad: this plain program keeps every task but is far from cheaper than
separate networks. It has no rule yet for deciding when to share.

## If something fails

- "No such file": check that you are on the machine that holds the
  repository, and that the path at the top of `demos/run.sh` is right.
- A demonstration was interrupted: run it again. Each run uses a new
  name for its result file.
