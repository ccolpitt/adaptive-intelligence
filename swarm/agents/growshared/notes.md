# growshared notes (started 21:21 UTC, stop by 23:50)
- Base: copyadapt cdl/cdh/crun (separate = learn(rule fresh_w), fixed shared = ul.teach_sequence N=64 lr .03). Import read-only, PYTHONDONTWRITEBYTECODE=1.
- Seeds: tune 600-603, test 700-709.
## 21:45 progress
- code: growing_networks/work/growshared/{gs.py (one grown shared net), gg.py (groups with a reuse check), run.py, sweep.py, bill*.py, diag1.py}
- tuning seeds 600-607 only (sweeps sweep_*.log). Test seeds 700-709 (registered runs).
- Finding while tuning: one grown shared net (flat layer, grow 8, n_old 1, lr_old 0.5) = ~1.4x fresh_w; B4 gains nothing from B1..B3 and pays lessons+size.
- Check before B3: loss of new task on 32 questions in the shared net is ~0.01 (nearly learned); B4 0.8-0.9 (worse than fresh 0.7). So a one-forward-pass check can route: join group or start own group.
- Groups (thr .5): 0.64-0.72 of fresh_w, BUT my learner as separate nets (thr 0) is 0.8 of fresh_w. So the fair control is sep_g (my learner, one group per task). Both sides get the same growth/warm-up code.
