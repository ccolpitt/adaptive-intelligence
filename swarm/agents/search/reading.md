# Reading (search)

None of these sources was opened this session. Everything below is from memory, so treat the claims as
leads to check, not as facts.

| Source | What I remember it claims | Checked? | What it suggests for us |
|---|---|---|---|
| Fahlman and Lebiere 1990, Cascade-Correlation | Add a hidden node when error stalls; train the new node to correlate with the remaining error, then freeze its input weights | from memory | Our family has "add a node on stall" and "freeze what a mastered task needs". We do not have the correlation step; `pull` could supply it. |
| Stanley and Miikkulainen 2002, NEAT | Evolve network shape by adding nodes and connections from a minimal start; protect new structure while it is young | from memory | Start minimal (we do). "Protect young nodes" could be a choice: lower the plasticity of old parts only while a new node learns. |
| Real et al 2020, AutoML-Zero | Evolving programs from basic operations finds learning algorithms; plain random search is a real baseline | from memory | Matches this plan: random search first, breeding only if it beats random. |
| Bengio, Bengio and Cloutier 1990-91, Learning a synaptic learning rule; Metz et al 2019, learned optimizers | Search or learn the update rule itself, with a meta-objective over many tasks | from memory | Our strategies pick among a few rules; the next step is letting a rule use the local quantities (pull, activity) as in their rules. |
| Kirkpatrick et al 2017, Elastic Weight Consolidation; Rusu et al 2016, Progressive networks | Protect weights that matter for old tasks (penalty or freezing); or add new columns for new tasks | from memory | `freeze_f` is a crude version of the first; `reuse`+growth that feeds only the current task is a crude version of the second. |
| Robins 1995, pseudo-rehearsal / rehearsal | Mixing old examples back in reduces forgetting | from memory | `old_mode` 1 to 4. |
