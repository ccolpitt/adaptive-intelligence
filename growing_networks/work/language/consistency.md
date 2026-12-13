### 17.1 Operations

| # | Operation | Written as | Strategy files that use it | Test |
|---|---|---|---|---|
| 1 | add a node | `add_node` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 29 more | `test_language.py` runs and replays every file |
| 2 | remove a node | `remove_node` | `grow-then-prune`, `sequence-reuse-protect-prune` | `test_language.py` runs and replays every file |
| 3 | add a connection | `add_connection` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 29 more | `test_language.py` runs and replays every file |
| 4 | remove a connection | `remove_connection` | `grow-then-prune` | `test_language.py` runs and replays every file |
| 5, 6 | change a weight | `change_weight` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 29 more | `test_language.py` runs and replays every file |
| 7, 8 | change a bias | `change_bias` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 28 more | `test_language.py` runs and replays every file |
| 9, 10 | change a plasticity | `change_plasticity`, `change_bias_plasticity` | `region-freeze-the-input-cone-of-the-learned-output`, `sequence-reuse-protect-prune` | `test_language.py` runs and replays every file |
| 11 | set an activation function | `set_activation` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` | `test_ext_interpreter.py`, `test_ext.py`, `test_core06.py` |
| 12 | change a node vector | not implemented | **none** | **none** (belongs to the agent `vectors`) |
| 3 (gate) | add a gate connection (0.6) | `add_connection` on the set `{"gates": ...}` | `core06-gate-adam-cross-entropy` | `test_core06.py` |
| 3 (delay) | add a connection with a delay (0.6) | `add_node` with `delay` | `core06-memory-with-a-delay` | `test_core06.py`, `c003` |

### 17.2 Observations (what a rule may read)

| Name | Strategy files that use it | Test |
|---|---|---|
| `ablation` | `grow-then-prune` | `test_regions.py` (alias of `dependence`) |
| `abs_slope` | **none** | **none** |
| `abs_weight` | `grow-then-prune` | `test_language.py` runs and replays every file |
| `activity` | **none** | **none** |
| `age` | `sequence-reuse-protect-prune` | `test_language.py` runs and replays every file |
| `attribution` | `region-add-a-node-reading-the-five-nodes-with-the-largest-attribution` | `test_regions.py` |
| `bias` | `grow-gate-big-start`, `grow-then-prune` and 3 more | `test_language.py` runs and replays every file |
| `breaks` | `sequence-reuse-protect-prune` | `test_language.py` |
| `coactivity` | `local-oja-no-error-signal` | `test_local.py` |
| `dependence` | `grow-then-prune` | `test_language.py` |
| `depth` | **none** | `test_regions.py` |
| `mean_act` | **none** | **none** |
| `mean_sq` | `local-oja-no-error-signal` | `test_local.py` |
| `plasticity` | `sequence-reuse-protect-prune` | `test_language.py` runs and replays every file |
| `slope` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 28 more | `test_language.py` runs and replays every file |
| `step` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 5 more | `test_language.py` runs and replays every file |
| `weight` | `local-oja-no-error-signal`, `opt-adamw` | `test_language.py` runs and replays every file |
| `error` | **none** | **none** |
| `score` | **none** | **none** |
| `size` | `activation-grow-and-choose-relu`, `grow-aligned-node` and 15 more | `test_language.py` runs and replays every file |
| `tasks_left` | `core06-mixed-lessons-open-weights`, `region-freeze-the-input-cone-of-the-learned-output` and 9 more | `test_language.py` runs and replays every file |
| `tasks_seen` | **none** | **none** |
| `steps_since_change` | **none** | **none** |
| `slope_norm` | **none** | **none** |
| `slope_norm_allowed` | `grow-aligned-node`, `grow-gate-big-start` | `test_language.py` runs and replays every file |
| `ago` | `grow-aligned-node`, `grow-gate-big-start` | `test_language.py` runs and replays every file |
| `steps_on_task` | `core06-mixed-lessons-open-weights`, `sched-fastest` and 7 more | `test_language.py` runs and replays every file |
| `gain` | **none** | **none** |
| `n_tasks` | `sched-slipped_first` | `test_language.py` runs and replays every file |
| `count` | **none** | **none** |
| `max` | **none** | **none** |
| `min` | **none** | **none** |

### 17.3 Conditions

| Name | Strategy files that use it | Test |
|---|---|---|
| `all` | `activation-grow-and-choose-relu`, `core06-mixed-lessons-open-weights` and 16 more | `test_language.py` runs and replays every file |
| `any` | `core06-mixed-lessons-open-weights`, `sched-fastest` and 7 more | `test_language.py` runs and replays every file |
| `every` | `core06-mixed-lessons-open-weights`, `local-oja-no-error-signal` and 1 more | `test_language.py` runs and replays every file |
| `mastered` | `activation-grow-and-choose-relu`, `core06-mixed-lessons-open-weights` and 20 more | `test_language.py` runs and replays every file |
| `mastered_for` | `sched-stable_intro` | `test_language.py` runs and replays every file |
| `not` | `activation-grow-and-choose-relu`, `grow-aligned-node` and 15 more | `test_language.py` runs and replays every file |
| `shape_changed` | `activation-grow-and-choose-relu`, `region-freeze-the-input-cone-of-the-learned-output` and 2 more | `test_language.py` runs and replays every file |
| `stalled` | `activation-grow-and-choose-relu`, `grow-aligned-node` and 15 more | `test_language.py` |
| `!=` | **none** | **none** |
| `<` | `activation-grow-and-choose-relu`, `grow-aligned-node` and 15 more | `test_language.py` runs and replays every file |
| `<=` | **none** | **none** |
| `==` | `core06-mixed-lessons-open-weights`, `region-add-a-node-reading-the-five-nodes-with-the-largest-attribution` and 10 more | `test_language.py` runs and replays every file |
| `>` | `core06-mixed-lessons-open-weights`, `grow-aligned-node` and 10 more | `test_language.py` runs and replays every file |
| `>=` | `core06-mixed-lessons-open-weights`, `sched-fastest` and 7 more | `test_language.py` runs and replays every file |

### 17.4 Number expressions

| Name | Strategy files that use it | Test |
|---|---|---|
| `abs` | **none** | **none** |
| `at` | `local-oja-no-error-signal` | `test_local.py` |
| `div` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 5 more | `l020` |
| `floor` | **none** | **none** |
| `max_in` | **none** | **none** |
| `max_out` | **none** | **none** |
| `maximum` | **none** | **none** |
| `memory` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 7 more | `test_local.py`, `test_names.py` |
| `minimum` | **none** | **none** |
| `neg` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 11 more | `test_language.py` runs and replays every file |
| `normal` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 30 more | `test_language.py` runs and replays every file |
| `param` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 11 more | `test_language.py` runs and replays every file |
| `plus` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 8 more | `test_language.py` runs and replays every file |
| `pow` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 5 more | `l020` |
| `round` | **none** | **none** |
| `sign` | `opt-sign-descent` | `test_work2.py`, `l020` |
| `sqrt` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 5 more | `l020` |
| `sum_in` | **none** | **none** |
| `sum_out` | **none** | **none** |
| `times` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 29 more | `test_language.py` runs and replays every file |

### 17.5 Actions

| Name | Strategy files that use it | Test |
|---|---|---|
| `add_connection` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 29 more | `test_language.py` runs and replays every file |
| `add_node` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 29 more | `test_language.py` runs and replays every file |
| `again` | `core06-mixed-lessons-open-weights`, `sched-fastest` and 7 more | `test_language.py` runs and replays every file |
| `apply` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 19 more | `test_local.py` |
| `attempt` | `grow-then-prune` | `test_language.py` runs and replays every file |
| `change_bias` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 28 more | `test_language.py` runs and replays every file |
| `change_bias_plasticity` | `region-freeze-the-input-cone-of-the-learned-output`, `sequence-reuse-protect-prune` | `test_language.py` runs and replays every file |
| `change_plasticity` | `region-freeze-the-input-cone-of-the-learned-output`, `sequence-reuse-protect-prune` | `test_language.py` runs and replays every file |
| `change_weight` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 29 more | `test_language.py` runs and replays every file |
| `end_step` | `sched-fastest`, `sched-fixed_mix_P2` and 6 more | `test_language.py` runs and replays every file |
| `introduce_next_task` | `core06-mixed-lessons-open-weights`, `region-freeze-the-input-cone-of-the-learned-output` and 10 more | `test_language.py` runs and replays every file |
| `remember` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 7 more | `test_local.py` |
| `remove_connection` | `grow-then-prune` | `test_language.py` runs and replays every file |
| `remove_node` | `grow-then-prune`, `sequence-reuse-protect-prune` | `test_language.py` runs and replays every file |
| `set_activation` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` | `test_ext_interpreter.py`, `test_ext.py`, `test_core06.py` |
| `set_current` | **none** | **none** |
| `stop` | `activation-grow-and-choose-relu`, `core06-mixed-lessons-open-weights` and 20 more | `test_language.py` runs and replays every file |

### 17.6 Node sets, task references and region forms

| Name | Strategy files that use it | Test |
|---|---|---|
| `all` | `activation-grow-and-choose-relu`, `core06-mixed-lessons-open-weights` and 16 more | `test_language.py` runs and replays every file |
| `computing` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 28 more | `test_language.py` runs and replays every file |
| `hidden` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 19 more | `test_language.py` runs and replays every file |
| `inputs` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 30 more | `test_language.py` runs and replays every file |
| `item` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 20 more | `test_language.py` runs and replays every file |
| `newest_hidden` | `activation-grow-and-choose-relu`, `sched-fastest` and 7 more | `test_language.py` runs and replays every file |
| `outputs` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 19 more | `test_language.py` runs and replays every file |
| `all` | `activation-grow-and-choose-relu`, `core06-mixed-lessons-open-weights` and 16 more | `test_language.py` runs and replays every file |
| `current` | `activation-grow-and-choose-relu`, `gradient-only` and 12 more | `test_language.py` runs and replays every file |
| `fastest` | `sched-fastest` | `test_language.py` runs and replays every file |
| `highest_error` | `sched-fastest`, `sched-fixed_mix_P2` and 6 more | `test_language.py` runs and replays every file |
| `lowest_seen` | **none** | **none** |
| `lowest_slipped` | `sched-slipped_first` | `test_language.py` runs and replays every file |
| `newest` | `core06-mixed-lessons-open-weights`, `region-freeze-the-input-cone-of-the-learned-output` and 9 more | `test_language.py` runs and replays every file |
| `old` | `sched-seq_mix_0.25`, `two-tasks-revisit` | `test_language.py` runs and replays every file |
| `seen` | `core06-mixed-lessons-open-weights`, `region-freeze-the-input-cone-of-the-learned-output` and 10 more | `test_language.py` runs and replays every file |
| `slipped` | `sequence-reuse-protect-prune` | `test_language.py` runs and replays every file |
| `slipped_ever` | `sched-slipped_first`, `sched-stable_intro` | `test_language.py` runs and replays every file |
| `unmastered` | `sched-unfinished_first` | `test_language.py` runs and replays every file |
| `ball` | `region-grow-a-node-that-reads-the-neighbourhood-of-the-output` | `test_regions.py` |
| `channel` | **none** | `test_regions.py` |
| `depth` | **none** | `test_regions.py` |
| `difference` | `region-grow-a-node-that-reads-the-neighbourhood-of-the-output` | `test_regions.py` |
| `input_cone` | `region-freeze-the-input-cone-of-the-learned-output` | `test_regions.py` |
| `intersection` | `region-freeze-the-input-cone-of-the-learned-output` | `test_regions.py` |
| `output_cone` | **none** | `test_regions.py` |
| `outputs_of` | `core06-mixed-lessons-open-weights`, `region-freeze-the-input-cone-of-the-learned-output` and 10 more | `test_language.py` runs and replays every file |
| `union` | `core06-mixed-lessons-open-weights`, `grow-then-prune` and 9 more | `test_language.py` runs and replays every file |
| `pairs` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 29 more | `test_language.py` runs and replays every file |
| `gates` | `core06-gate-adam-cross-entropy` | `test_core06.py` |
| `lowest_old` | `core06-mixed-lessons-open-weights` | `test_core06.py` |
| `mix` | `core06-mixed-lessons-open-weights`, `sched-fastest` and 9 more | `test_core06.py` |
| `of` | `grow-aligned-node`, `grow-gate-big-start` and 4 more | `test_language.py` runs and replays every file |
| `top` | `region-add-a-node-reading-the-five-nodes-with-the-largest-attribution` | `test_language.py` runs and replays every file |
| `bottom` | `sequence-reuse-protect-prune` | `test_language.py` runs and replays every file |
| `sorted` | `grow-then-prune` | `test_language.py` runs and replays every file |
| `random` | **none** | **none** |
| `where` | `sequence-reuse-protect-prune` | `test_language.py` runs and replays every file |

### 17.7 Strategy parts

| Name | Strategy files that use it | Test |
|---|---|---|
| `language` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 30 more | `test_language.py` runs and replays every file |
| `name` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 30 more | `test_language.py` runs and replays every file |
| `network` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 30 more | `test_language.py` runs and replays every file |
| `params` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 11 more | `test_language.py` runs and replays every file |
| `setup` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 30 more | `test_language.py` runs and replays every file |
| `rules` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 30 more | `test_language.py` runs and replays every file |
| `kernels` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 19 more | `test_language.py` runs and replays every file |
| `memory` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 7 more | `test_local.py`, `test_names.py` |
| `watch` | `sched-fastest`, `sched-fixed_mix_P2` and 6 more | `test_language.py` runs and replays every file |
| `extended` | `activation-grow-and-choose-relu` | `test_language.py` runs and replays every file |
| `layout` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 30 more | `test_language.py` runs and replays every file |
| `hidden_squash` | `activation-grow-and-choose-relu`, `core06-gate-adam-cross-entropy` and 29 more | `test_language.py` runs and replays every file |
| `loss_function` | `core06-gate-adam-cross-entropy`, `core06-memory-with-a-delay` and 1 more | `test_core06.py` |
| `output_activation` | `core06-memory-with-a-delay`, `core06-mixed-lessons-open-weights` | `test_core06.py` |
| `delay` | `core06-memory-with-a-delay` | `test_core06.py`, `c003` |
| `gates` | `core06-gate-adam-cross-entropy` | `test_core06.py` |
| `gate` | `core06-gate-adam-cross-entropy` | `test_core06.py` |

**Not exercised by any strategy file in `strategies/`:** `abs_slope`, `activity`, `mean_act`, `error`, `score`, `tasks_seen`, `steps_since_change`, `slope_norm`, `gain`, `count`, `max`, `min`, `!=`, `<=`, `abs`, `floor`, `max_in`, `max_out`, `maximum`, `minimum`, `round`, `sum_in`, `sum_out`, `set_current`, `lowest_seen`, `random`.

`test_language.py` runs and replays every file in `strategies/`; `test_local.py`, `test_work2.py`, `test_regions.py`, `test_ext.py`, `test_ext_interpreter.py` and `test_names.py` test the 0.4 and 0.5 additions as named. The generated strategies of section 8 (`gnlang`'s generator, tested by `test_generated_strategies_are_valid_run_and_replay`) exercise more of the conditions and set forms than the files do.
