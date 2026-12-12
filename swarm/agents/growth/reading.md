# Reading (growth)

None of these was opened during this round. Everything below is from memory and should be checked before anyone cites it.

| Source | What it claims (from memory) | Checked? | What it suggests |
|---|---|---|---|
| Fahlman and Lebiere 1990, cascade-correlation | Add hidden nodes one at a time. Train a pool of candidate nodes to correlate with the remaining error, install the best, freeze its inputs, retrain the outputs. | Memory only | Used in gr005 (aligned new node) and gr003/gr008 (freeze old nodes). The covariance score and candidate pool are my own simplified version. |
| Kirkpatrick et al. 2017, elastic weight consolidation | Slow the change of weights that mattered for an old task, in proportion to their importance. | Memory only | gr003 `protect_*`. My importance is node silencing, not the Fisher information the paper uses. Soft protection (plasticity 0.1) failed in gr003; hard freezing worked. |
| Rusu et al. 2016, progressive networks | New column per task, old columns frozen, lateral connections from old to new. | Memory only | gr003 `grow_frozen`: new node fed by frozen old nodes. |
| Rehearsal or replay methods (Robins 1995 and later) | Mixing old examples into new training keeps old skills. | Memory only | gr003 and gr008 `revisit`. Beats nothing here on cost. |
| Han et al. 2015, magnitude pruning | Remove small weights, retrain, repeat. | Memory only | gr007 removes connections smallest first and nodes least dependent first. |
| Saddle points in deep linear networks (Saxe et al. 2014) | Learning stalls on a plateau near zero weights, then escapes at a rate set by the initial scale. | Memory only | Explains gr001/gr002: a node with small starting strengths sits on a plateau that error alone cannot tell from a full network. The remedy that worked was a growing-gradient test, then an aligned start. |
