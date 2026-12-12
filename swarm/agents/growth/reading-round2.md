# Reading, round two (growth)

Nothing below was fetched this round; every entry is from memory and unchecked against the source.

| Source | What it claims (from memory) | Checked? | What it suggests for us |
|---|---|---|---|
| Kirkpatrick et al. 2017, elastic weight consolidation | Slow down learning on weights that matter for an old task, in proportion to how much they matter (a curvature estimate) | Memory only | Graded freezing (`graded` arm) and the one-pass pull (`pull_freeze`). In our small networks both gave the same result as all-or-nothing freezing. |
| Rusu et al. 2016, progressive networks | Freeze old columns, add a new one that reads them | Memory only | Same as our freeze-and-read; matches gr008/gr012. |
| Fahlman and Lebiere 1990, cascade correlation | Add a hidden node trained to correlate with the remaining error, freeze it | Memory only | Our aligned node. Joint cascade growth on four outputs failed here (outputs saturate with one question wrong). |
| Frankle and Carbin 2019, lottery ticket; magnitude pruning generally | A trained dense net contains a small subnet that trains well; found by removing small weights and retraining | Memory only | Grow-then-remove in gr012 (`plain_prune`) reached the 3-node network on 1 of 20 seeds. Removal from a one-node-per-skill network is a poor way to find shared nodes. |
| Weight decay as an escape from saturation | Small decay keeps weights from growing into flat regions of squashing functions | Memory only | Weakening every connection by 0.3% per step rescued four-input parity (0/20 to 20/20) in gr015. |
| Rehearsal, interleaved training (McClelland et al. 1995) | Mixing old and new examples avoids overwriting | Memory only | Our `revisit` arm and the rethink rule; joint training at a low rate is what found the shared nodes. |
