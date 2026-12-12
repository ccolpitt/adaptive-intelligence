# Reading (bridge)

Nothing was fetched this round. Ideas below come from memory of published work, not checked against the sources.

- TD-Gammon / afterstate value learning (Tesauro 1995; Sutton and Barto, "Reinforcement Learning", the tic-tac-toe example and "afterstates"). From memory. Claim: learn the value of the position after your own move and play greedily; self-play bootstraps. Used here: the learner is an afterstate value net with a one-move negamax bootstrap and exact results on finished games.
- AlphaZero-style fully convolutional boards (Silver et al. 2017/2018). From memory. Claim: the same convolutional body can be used for different board sizes; heads are task-specific. Used here: the conv body is carried between board sizes, one fresh head per game.
- Progressive/compositional reuse, "Progressive Neural Networks" (Rusu et al. 2016) and freezing earlier columns. From memory. Suggests the frozen-body arm.
- Catastrophic forgetting remedies: rehearsal on slipped tasks (as found in our own round two, `l007`), freezing (`gr008`).
