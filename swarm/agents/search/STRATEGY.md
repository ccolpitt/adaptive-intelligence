# The strategy family that was searched

A strategy is 16 choices. The code is `growing_networks/work/search/space.py` (the choices) and
`engine.py` (what each choice does). `reference.py` does the same thing one trial at a time on
the real core network, so anyone can rebuild it from this page and check it.

## The trial

- A network starts with the inputs of the tasks and one output node per task in the sequence.
  Only the first task's output is connected (every input to it, strengths = init_scale x a
  standard normal drawn from the trial's seed).
- Tasks are taught in order. Each task is an exact boolean function (every question is asked).
  A step shows all questions of every task being practised, so one step of one task costs
  2**inputs examples. "Examples used" counts those.
- A task is mastered when every answer has the right sign. Moving to the next task happens when the
  current one is mastered, or when `cap` steps have passed on it (then the unmastered task stays
  in the practice mix per the schedule). The trial ends when the last task is mastered or capped.
- Score parts (kept separate): tasks mastered at the end (all tasks, checked on the final
  network, so forgetting counts), examples used, hidden nodes, connections.

## The 16 choices

| choice | values | meaning |
|---|---|---|
| rate | 0.05 to 3 (log) | how far each gradient step moves |
| init_scale | .05 .1 .3 1 | strength scale of a new task's output connections |
| reuse | 0 1 | a new task's output is also connected from every existing hidden node |
| old_mode | 0..4 | what to practise besides the new task: 0 nothing; 1 old tasks always at weight r; 2 an old task at weight r only while it is not mastered; 3 old tasks at weight r one step in P; 4 only the lowest-scoring task |
| r | .1 .25 .5 1 | weight of old tasks |
| P | 2 4 8 16 32 | revisit period for mode 3 |
| grow_kind | 0 1 2 | never grow; add a node; add a node first, then connections with the strongest pull (up to 4) |
| deep | 0 1 | new node also fed by earlier hidden nodes |
| tgt_all | 0 1 | new node feeds every task introduced so far, or only the current one |
| grow_scale | .1 .3 1 | strength scale of a new node's connections |
| hmax | 1 2 3 4 6 | most hidden nodes alive at once (8 can be created in one trial) |
| win, drop | win 10..400, drop .001 .01 .05 | grow when the practice error has not fallen by `drop` (share) over `win` steps |
| thaw | 0 1 | when stalled and nothing can grow, restore plasticity to 1 |
| freeze_f | 1 .5 .2 .05 0 | when a task is mastered, multiply the plasticity of every connection and bias of the hidden nodes that task needs (silence test), and of its output, by this |
| prune | 0 1 2 | when a task is mastered (and at the end): 1 remove hidden nodes whose removal leaves every mastered task mastered; 2 also remove up to 6 weakest connections under the same condition |

Discrete combinations: 4*2*5*4*5*3*2*2*3*5*6*3*2*5*3 = 77,760,000 times a continuous rate.
Grow events, thaw, freeze, prune and intro all use only the ten basic operations (add/remove node,
add/remove connection, change plasticity; weights moved through change_all).
