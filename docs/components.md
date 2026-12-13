# Component library

*Generated from `components.json` by `python swarm/components.py`. Edit the JSON, not this page.*

Every working part of the system has a plain name, a version, and a statement of what it does and what it works with. Every experiment record stores the versions it ran with, so any result can be traced to the exact parts that produced it.

**How versions change.** first number: results are no longer comparable with the old version. second number: behaviour changed but old results still compare. Protected parts (marked) change only through a proposal on the message board.

## Shared

| Part | Version | What it does | Works with | Where |
|---|---|---|---|---|
| **message board** | 0.1 | One append-only file that every agent writes to and reads: findings, questions, claims on work, blockers, handoffs, decisions. | status page, experiment protocol | `swarm/protocol.py, swarm/board.jsonl` |
| **experiment protocol** | 0.2 | The standard way to describe an experiment so another agent can pick it up or rerun it exactly. An experiment is written down before it runs and its outcome is written once after. It names its question, its prediction in a checkable form, its arms, tasks, representation, seeds, budget, the exact command, and the component versions used. | verdict calculator, component library, message board | `swarm/protocol.py, growing_networks/records/experiments.jsonl` |
| **verdict calculator** | 0.2 | Reads a prediction and the numbers that came back, and answers supported, refuted or inconclusive. No opinion is involved. | experiment protocol | `swarm/protocol.py (judge)` |
| **status page** | 0.1 | The one place to see what the whole swarm is doing. status.py prints a live digest from the board and the records at no model cost. STATUS.md is the coordinator's written summary: big ideas, situation, progress, next steps, open questions. | message board, experiment protocol | `swarm/status.py, swarm/STATUS.md` |
| **idea log** | 0.1 | Every idea worth testing that has not been tested yet, in one append-only list: a plain statement, where it came from, a cost guess, and a status (open, claimed, tested with its experiment, dropped). Themes group ideas into directions. It stops ideas being lost in handoff notes or tested twice. | message board, experiment protocol, status page | `swarm/ideas.py, swarm/ideas.jsonl` |
| **component library** | 0.1 | This list. It names every part, says what it does and what it works with, and holds its version. | experiment protocol | `components.json, swarm/components.py, docs/components.md` |
| **wiki** | 0.5 | The explanation of the project for a human reader, in full sentences: a glossary of every term, the tasks, the representations, how a network is taught, the findings (positive and negative, with evidence and how sure we are), the ladder climb, the formal language, theory notes, Connect Four, and a generated list of every experiment. The coordinator updates it at the end of every round. | status page, experiment protocol, idea log, component library | `wiki/ (open as an Obsidian vault), swarm/wiki_experiments.py` |

## Growing networks

| Part | Version | What it does | Works with | Where |
|---|---|---|---|---|
| **network** | 0.3 | A small network of neurons and connections that can be changed only through a short list of basic operations: add or remove a neuron, add or remove a connection, strengthen or weaken a connection, raise or lower a bias, raise or lower plasticity, set a neuron's activation function. A connection is ordinary (it adds to the target's weighted sum) or a gate (it multiplies the target's output), and may carry a delay. Gradient descent is written as a recipe over those operations. | representation, evaluator, teaching strategy | `growing_networks/core/network.py` |
| **task ladder** (protected) | 0.1 | Tasks with exact right answers, simplest first: copy, not, and, or, same, different, three-term expressions, and every numbered true/false function of up to four inputs. A task lists every possible question, so scoring is exact. | representation, evaluator, task schedule | `growing_networks/core/tasks.py` |
| **representation** | 0.1 | The translation between a task's plain values and the numbers on a network's input and output nodes. There is no neutral choice, so the representation is recorded with every experiment and is itself experimented on. | task ladder, network, evaluator | `growing_networks/core/representations.py` |
| **evaluator** (protected) | 0.1 | The scorer. Asks a network every question in a task and reports the share answered correctly; mastery is every question right. Also measures where a skill lives by silencing one node at a time. Nothing being measured may edit it. | task ladder, representation, network | `growing_networks/core/evaluator.py` |
| **teaching strategy** | 0.6 | A set of rules that says which basic operations to apply to a network, and when, in order to master a task without losing earlier ones. The output of the growing-networks stream is a good teaching strategy. A strategy is plain data (JSON) run by one interpreter that uses only the ten basic operations and a fixed list of observations. Every run keeps a list of the operations applied, and replaying that list rebuilds the identical network. A generator draws random valid strategies for search. | network, evaluator, task schedule, experiment protocol | `growing_networks/work/language/gnlang.py, growing_networks/work/language/grammar.py, docs/formal-language.md` |
| **task schedule** | 0.4 | The rule that decides which task the network practises next, how often old tasks are revisited, and when a new task is introduced. Written as ordinary rules of a teaching strategy: introduce the next task, set the current task, mix old tasks in at chosen weights. | teaching strategy, task ladder, evaluator | `growing_networks/work/language/sched_space.py, sched_harness.py, docs/formal-language.md section 13` |
| **smallest-network yardstick** | 0.1 | For every true-or-false function of two and three inputs, the fewest hidden nodes and connections that can answer every question, each network scored by the evaluator. Proven for none-versus-one hidden node; best found beyond that. The measure of how much a growth rule wastes. | evaluator, task ladder, teaching strategy | `growing_networks/work/tasks/smallest_networks.json, smallest_networks_summary.json, multi_yardstick.py` |
| **fast trial engine** | 0.3 | Runs thousands of small networks at once so that brute-force search over strategies is affordable: about 440 complete multi-task trials a second on one core. Checked against the network component on 450 of 450 random trials; anything it reports is re-scored by the evaluator. | network, evaluator, teaching strategy | `growing_networks/work/search/engine3.py` |
| **work measure** | 0.2 | The cost we minimise. Compute: the multiplications and additions actually performed, in training and testing; a part of the network that does not fire costs nothing. Memory: the stored numbers needed to keep the network, rule state included. Combined as 0.6 compute plus 0.4 memory, each measured against a reference arm; both always reported separately. | teaching strategy, task schedule, fast trial engine, evaluator | `wiki/Formal definitions.md (section 4)` |

## Learn faster each time

| Part | Version | What it does | Works with | Where |
|---|---|---|---|---|
| **connect four task** (protected) | 1.0 | The game itself: the board, the legal moves, who has won. | solver ladder benchmark, trainer, lookahead search | `harness/tasks/connect4.py, store/tasks/connect4/task.json` |
| **solver ladder benchmark** (protected) | 1.0 | The fixed yardstick for Connect Four. 168 games against perfect-play opponents that search 1 to 6 moves deep, from fixed openings, playing both seats. The policy is scored reading the position once, with no search. Mastery is 0.90 at every depth. | reference players, promotion gate, connect four task | `harness/tasks/connect4_ladder.py, harness/tasks/connect4_solver.py, harness/policy_evaluator.py, store/tasks/connect4/evaluations/eval-v1.json` |
| **reference players** (protected) | 1.0 | Players of known strength (random, centre column, solvers of 1 to 10 moves) scored on the same benchmark, so a score can be read against a scale. Command: python -m harness reference | solver ladder benchmark | `harness/benchmark_reference.py, store/reference/` |
| **trainer** | 1.0 | Trains a policy by self-play under a written recipe (the recipe records every setting). The current policy has two outputs: one proposes moves, one judges positions. | lookahead search, improvement loop, policy archive | `harness/agents/policy_value.py, harness/agents/dqn.py, harness/lineage.py, harness/trainer_checkpoint.py` |
| **lookahead search** | 1.0 | Lets a policy think ahead during training, within a declared budget of positions examined. What the search concludes becomes the training target. | trainer | `harness/budgeted_search.py, harness/lookahead.py` |
| **improvement loop** | 1.0 | Train, evaluate, select, archive, repeat. One pass is a cycle. | trainer, promotion gate, policy archive, cycle records and checks | `harness/improvement_loop.py, harness/cycle_loop.py` |
| **promotion gate** (protected) | 1.0 | Decides whether a new policy replaces the champion. It must beat the champion head to head and also score higher on the benchmark. | solver ladder benchmark, policy archive | `harness/promotion_gate.py, harness/stats.py` |
| **policy archive** | 1.0 | Every policy ever trained, with its scores. Nothing is deleted; a retired policy just stops receiving compute. | improvement loop, promotion gate | `harness/policy_archive.py, store/archive/` |
| **connect four experiment registry** | 1.0 | The record of every Connect Four experiment: hypothesis and prediction written before the run, verdict written once after. To be merged into the shared experiment protocol. | improvement loop | `harness/experiment_registry.py, store/registry/experiments.jsonl` |
| **cycle records and checks** | 1.0 | What happened in each cycle, plus checks that flag any number that cannot be true given how the system is built. | improvement loop, diagnosis | `harness/cycle_record.py, harness/sanity.py, store/cycles/` |
| **tactics probe** | 1.0 | Measures how often a policy takes a win that is available and blocks a loss that is forced, split by line direction and by where the positions came from. | diagnosis | `harness/tactical_probe.py` |
| **diagnosis** | 1.0 | Reads the measurements of a run and suggests what to try next. | cycle records and checks, tactics probe | `harness/diagnosis.py, harness/performance_card.py, harness/learning_arc.py` |
| **small-game yardsticks** | 0.2 | Tic-tac-toe and a three-in-a-row game with falling pieces on a 4 by 4 board, each solved completely. A policy is scored on every position it could face: the share where its move keeps the best result perfect play allows. Mastery is every position right. | connect four task, trainer | `harness (merged on branch research)` |
| **fresh-openings benchmark** (protected) | 2.0 (proposed) | The second Connect Four yardstick: the 14 standard openings plus 120 fresh ones that no selection step ever sees, 1,440 games. A new version; the first is untouched. Not yet adopted as the reported number. | solver ladder benchmark, reference players | `branch swarm/connect-four (not merged); swarm/agents/connect-four/eval-v2/proposal.md` |
| **picture reader** | 0.1 | Draws a Connect Four position as a small picture, and a small network (7,891 weights) that turns the picture back into the symbolic board, so that a policy trained on symbols can play from a picture. The first sensory channel. | connect four task, trainer | `branch swarm/games (merged from swarm/perception)` |

## Version history

- **message board** 0.1 (2026-12-12): first version
- **experiment protocol** 0.1 (2026-12-12): first version; used by the growing-networks stream. The Connect Four stream still uses its own older registry.
- **experiment protocol** 0.2 (2026-12-12): carries verdict calculator 0.2; a record may name its script, whose fingerprint is stored
- **verdict calculator** 0.1 (2026-12-12): compares one arm to a number or to another arm, over at least three seeds
- **verdict calculator** 0.2 (2026-12-12): refuses to judge 'times' against a negative measure, which had let a tie count as supported in t003 (found by the tasks agent)
- **status page** 0.1 (2026-12-12): first version
- **idea log** 0.1 (2026-12-12): first version, written after the person asked how ideas were being logged
- **idea log** 0.1, first grooming (2026-12-12): 101 ideas logged; 73 open, 14 tested, 9 merged, 5 dropped
- **idea log** second grooming (2026-12-12, after round four): 153 ideas logged; 99 open (34 high), 34 tested, 15 merged, 5 dropped
- **component library** 0.1 (2026-12-12): first version
- **network** 0.1 (2026-12-12): signals flow one way only; no memory; plasticity per connection and per bias
- **network** 0.2 (2026-12-12): 'activation function' is the name in all reports; the network accepts hidden_activation and output_activation as well as the older hidden_squash and output_squash. Behaviour unchanged, so results compare with 0.1
- **network** 0.3 (2026-12-13): an activation function per neuron; connections with a delay (loops only through a delay), trained through time; the gate, a second kind of connection that multiplies its target neuron's output; cross-entropy loss; counts of compute and memory; a faster whole-batch path. Built by the core agent. Old names and saved networks still work. Round-four results reproduce on it (c001, c002b, c003); the coordinator reran the gate result on other seeds and all 162 tests
- **task ladder** 0.1 (2026-12-12): true/false tasks only; arithmetic not yet defined
- **representation** 0.1 (2026-12-12): two ways to show true and false: +1/-1 and 1/0
- **evaluator** 0.1 (2026-12-12): exact scoring; single-node silencing
- **teaching strategy** 0.0 (2026-12-12): no formal language yet; first design in docs/formal-language.md
- **teaching strategy** 0.2 (2026-12-12): strategies are data run by an interpreter; trace and replay; random-strategy generator (grammar 0.3); built by the language agent, proposal accepted by the coordinator
- **teaching strategy** 0.3 (2026-12-12): design document version 0.3; generator grammar 0.4 adds the careful-protection family; the interpreter can take its random numbers from a supplied table so a fast engine can be checked against it
- **teaching strategy** 0.4 (2026-12-12): a strategy can keep a number per connection or node between steps (so a per-connection step size is writable); local rules, one small rule applied at every node or connection, with a checker that refuses a rule that reads anything global; work (connection uses, tests included) reported with every result
- **teaching strategy** 0.5 (2026-12-12): standard names (loss, accuracy, gradient, ablation effect, attribution, rule state); six optimisers written as strategies and matched to PyTorch to about fifteen digits; compute and memory counted; addresses and regions; per-node activation function and delays in an extension
- **teaching strategy** 0.6 (2026-12-13): the interpreter runs on network 0.3: tasks that are streams over time, cross-entropy as a named loss, a set form for gates, a delay on a new neuron's connections; docs/formal-language.md sections 5.9 to 5.11. Built by the core agent
- **task schedule** 0.0 (2026-12-12): not built
- **task schedule** 0.2 (2026-12-12): schedules are writable as strategy rules; no schedule has yet been shown to beat a simple one
- **task schedule** 0.3 (2026-12-12): a written space of 84 schedules with 8 named ones; measured: going back only to a slipped task is the cheapest good schedule (l007, l013, l015). The schedule tests run in their own code, not yet checked against the interpreter
- **task schedule** 0.4 (2026-12-12): all eight named schedules run inside the interpreter and agree with the separate schedule code on 97.5% to 100% of sequences; looks are paid for (l016, l019)
- **connect four task** 1.0 (as of commit 2127daf, 2026-11-11): versions were not tracked before this library existed
- **solver ladder benchmark** 1.0 (as of commit 2127daf): evaluation definition eval-v1
- **reference players** 1.0 (as of commit 2127daf)
- **trainer** 1.0 (as of commit 2127daf): two-output policy; full learner state carried across restarts
- **lookahead search** 1.0 (as of commit 2127daf): a position is charged to the budget once, not once per visit
- **improvement loop** 1.0 (as of commit 2127daf)
- **promotion gate** 1.0 (as of commit 2127daf): both conditions required
- **policy archive** 1.0 (as of commit 2127daf)
- **connect four experiment registry** 1.0 (as of commit 2127daf)
- **cycle records and checks** 1.0 (as of commit 2127daf): findings are recomputed with current checks, never read back
- **tactics probe** 1.0 (as of commit 2127daf)
- **diagnosis** 1.0 (as of commit 2127daf)
- **smallest-network yardstick** 0.1 (2026-12-12): 16 two-input and 256 three-input functions; a shared network for four skills in three nodes; built by the tasks agent
- **fast trial engine** 0.1 (2026-12-12): built by the search agent
- **fast trial engine** 0.2 (2026-12-12): scores carry-over and size against the smallest known network; hand-written rules added to the family; 120 of 120 trials match the network component
- **fast trial engine** 0.3 (2026-12-12): rules for changing strengths other than gradient descent, and a local per-node rule; matches version 0.2 exactly on gradient strategies; the new rules exist only here and have not been reproduced by other code
- **work measure** 0.1 (2026-12-12): adopted for round three after the person's minimum-energy idea. Agents do not all count it identically yet (some leave out backward passes or charge shared inputs twice)
- **work measure** 0.2 (2026-12-12): redefined by the person as compute actually performed plus memory used. Version 0.1 (questions times connections) charged for connections that did nothing and ignored memory; results from rounds one to three use 0.1 and are not comparable
- **small-game yardsticks** 0.1 (2026-12-12): built by the bridge agent; its solvers have not been checked by anyone else
- **small-game yardsticks** 0.2 (2026-12-12): one network with every weight shared between the small falling-piece game and Connect Four (head_kind fcn, connect_n)
- **fresh-openings benchmark** 2.0 proposed (2026-12-12): built by the connect-four agent; the old champion scores 0.600 on the fresh openings against 0.705 on the standard ones
- **wiki** 0.1 (2026-12-12): first version, written after the person said the status page was not readable
- **wiki** 0.2 (2026-12-12): the person's vocabulary adopted: a skill is a family of tasks, a task is one member, a question is one set of inputs; 'activation function' replaces 'squashing function'
- **wiki** 0.3 (2026-12-12): formal definitions, node vectors and steering, channels and shared outputs; the Connect Four page rewritten with the network, the training method, what worked and what did not
- **wiki** 0.4 (2026-12-12): round four findings (shared outputs, mastery on unseen tasks, open weights against freezing, the ladder taken apart, seeing); corrections to the definitions
- **wiki** 0.5 (2026-12-13): new page From skills to language; Connect Four page rewritten for firing, games needed, what made the difference and how far to trust each negative result; the gate explained with a worked example; task ladder and solver ladder separated in the Glossary
- **picture reader** 0.1 (2026-12-12): built by the perception agent; the champion scores 0.705 behind it, the same as from symbols; fails when the board is shifted by half a cell

