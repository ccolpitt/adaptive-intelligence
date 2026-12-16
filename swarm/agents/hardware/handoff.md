# 20261216 Handoff, round thirteen, agent `hardware`: how our methods run on real hardware

Question (the project owner's, 16 December 2026): how much efficiency do our methods give up against plain matrix multiplies, what do they gain, and how would one build them to run fast?

## 1. The plain answer

On today's chips our methods give up very little arithmetic and a lot of time per call. In the trained network (88 hidden neurons, 15 of them open for a task), the code as written (`forward_answer`, which picks the open neurons out first) takes 1.9 times as long as simply computing all 88 neurons and multiplying the closed ones by zero, and 4.2 times as long as a small dense network holding only that task's open neurons. About three quarters of the time of a compacted answer (33 microseconds per task) is spent on calling the code (about 8 microseconds per call, three or so calls), not on arithmetic. At width 4,096 with 5% of neurons open, the same pick-the-open-rows step takes 0.11 times a full dense multiply (a 9 times saving), so the gating idea pays on large networks and not on ours. All of this is on one processor core of this machine; no graphics processor is here, so the graphics-processor numbers in section 4 are estimates with their reasoning, not measurements.

## 2. What was designed and what was found

**Found (measured, one core, one thread, core 8 shared with another agent so some timings are noisy; every ratio is median over the starts named).**
- A dense multiply cannot take less than about 8 microseconds here, whatever its size: width 16 takes 8.3 microseconds, an empty addition takes 8.1. Width 128 (our size) takes 22 microseconds, width 4,096 takes 18,809 microseconds.
- Skipping closed neurons pays only at larger widths, and only if the open neurons are laid out well (table 3.1).
- Our trained networks (5 networks, 82 to 98 hidden neurons, 13.5 to 17.4 open per task on average, all 16 tasks learned) answer all 16 tasks in 2.18 milliseconds as coded, 1.13 ms as masked dense, 0.52 ms as per-task compacted dense (table 3.2). All three give the same answers (checked in the code to 1e-5).
- The gate matrix, 48 instruction inputs by 88 neurons = 4,224 numbers (plus 88 biases), is nearly as large as the weights themselves (5,720 numbers). Of the 10,032 numbers stored, 43% exist only to say which neurons are open. A gate is only 0 or 1.
- A training step (forward, backward, Adam update) on one task: 0.78 ms computing all 88 neurons, 0.87 ms indexing the open ones (slower), 0.69 ms on a compacted copy (12% faster). Training saves little because the update and backward calls cost as much as arithmetic.
- A curvature step (finding Q5), at the trained network's 5,720 weights and 32 questions: 2.1 seconds in the parameter form, which is 2,746 times an Adam step (0.78 ms). The sample-space form (a 480 by 480 system) takes 0.075 s, 96 times an Adam step. The Jacobian alone takes 0.030 s, 39 times. So the "tens of exposures" of Q5 cost more in seconds than the hundreds of Adam exposures they replace, unless exposures are what is being charged.
- Growing: copying every array on each added neuron (what `add_neurons` does) costs 1.10 times writing into spare room when growing to 400 neurons (the cost is hidden by the time to generate random weights), and 2.79 times when growing to 4,000 neurons (0.24 s against 0.086 s). Growth is cheap at our size and quadratic later.
- Sixteen separate small networks (24 hidden each) called one by one take 6.6 times as long as one batched multiply (0.62 ms against 0.095 ms).

**Designed (not run as a whole; section 5).** A layout for a wide, growing, gated network, with compaction.

## 3. Tables

### 3.1 One layer, time against a full dense multiply (batch of 32 questions; median of 10 random starts; below 1.0 is faster than dense, 1.00 equals dense)

Open share = share of neurons open. "contiguous" = open neurons stored side by side (a view, no copy). "gather" = copy the open rows, then multiply. "csr" = compressed sparse row, torch's sparse format. "block16" = open neurons come in groups of 16 and whole groups are gathered. "ideal" = a dense multiply of exactly the useful work, no gather, no mask (the best any scheme could do).

| Width | Open | ideal | contiguous | masked dense | gather | block16 | csr, unstructured |
|---|---|---|---|---|---|---|---|
| 16 | 10% | 1.00 | 1.47 | 1.54 | 1.97 | not run | not run |
| 64 | 10% | 0.78 | 1.08 | 1.40 | 1.52 | 1.84 | 2.55 |
| 128 | 5% | 0.52 | 0.70 | 1.25 | 0.93 | 1.18 | 1.87 |
| 128 | 10% | 0.52 | 0.69 | 1.25 | 0.99 | 1.18 | 1.97 |
| 128 | 25% | 0.61 | 0.78 | 1.24 | 1.27 | 1.39 | 2.35 |
| 512 | 10% | 0.23 | 0.24 | 1.04 | 0.41 | 0.35 | 0.68 |
| 1024 | 10% | 0.20 | 0.21 | 1.02 | 0.35 | 0.31 | 0.50 |
| 4096 | 5% | 0.06 | 0.06 | 1.03 | 0.11 | 0.10 | 0.22 |
| 4096 | 10% | 0.10 | 0.10 | 1.03 | 0.21 | 0.20 | 0.40 |
| 4096 | 25% | 0.24 | 0.23 | 1.03 | 0.53 | 0.52 | 1.01 |
| 4096 | 50% | 0.48 | 0.49 | 1.03 | 1.10 | 1.08 | 1.98 |

Reading: at width 128 only a contiguous layout beats dense (0.69); gathering ties (0.99). Gathering costs about 2 times the ideal at every width (1.8 to 2.2 times; the copy of the rows costs as much as the multiply). Unstructured sparsity in torch's format starts to win only when under 10% of weights are kept at width 512 and above, and never at width 128. The coordinate sparse format (`coo`) never won (10 to 59 times dense at 128 to 1024 wide and 5 to 50% open). Full table: `growing_networks/work/hardware/summary1.txt`, raw numbers `bench1_raw.json`.

### 3.2 The trained network (5 networks, seeds 13800 to 13804; 16 tasks; median)

| Form | Time to answer all 16 tasks (ms) | Per task (microseconds) | Against masked dense |
|---|---|---|---|
| Masked dense, all 88 neurons | 1.13 | 71 | 1.00 |
| Gather open neurons (`forward_answer`, as coded) | 2.18 | 136 | 1.92 |
| Per-task compacted dense | 0.52 | 33 | 0.46 |
| Masked dense including finding the gate from the instruction | 1.60 | 100 | 1.41 |
| One masked multiply of all 16 tasks' questions together | 1.23 | 77 | 1.09 |
| One padded batched multiply (all 16 tasks) | 0.98 (0.76 to 2.94) | 61 | 0.86; padding to 32 neurons for an average of 15 |

The padded batched time varies 4-fold between networks (core shared with another agent), so treat it as "about the same as masked dense, not clearly better". The padded form is 0.44 times the as-coded loop in the median, 0.37 to 1.44 over the five networks.

### 3.3 Other costs

| Item | Measure | Value |
|---|---|---|
| Time to call code | empty addition | 8.1 microseconds |
| Growing to 400 neurons | copy each time against spare room | 9.8 ms against 9.0 ms (1.10 times) |
| Growing to 4,000 neurons | same | 240 ms against 86 ms (2.79 times) |
| 16 small networks, loop against one batched multiply | time ratio | 6.6 times |
| Curvature step, parameter form, against Adam step | time ratio | 2,746 times |
| Curvature step, sample form, against Adam step | time ratio | 96 times |
| Share of stored numbers that only gate | 4,312 of 10,032 | 43% |

### 3.4 Our operations and how each maps to hardware

| Our operation | Hardware form | Verdict |
|---|---|---|
| Hidden layer of a task | dense multiply on a compacted matrix | cheap; fastest form measured |
| Gates (0/1 per neuron per task) | masked dense, or gather rows | masking costs 1.25 times dense at 128 wide; gathering costs 2 times the ideal |
| Neurons added one at a time | growing array | copy every time is quadratic; use spare room |
| Many small networks / tasks at once | batched multiply, padded or grouped | 6.6 times faster than looping; padding wastes about 2.1 times (32 against 15 neurons) |
| Product neurons, softmax groups | elementwise and reduction kernels | not measured; each is an extra call (8 microseconds here) |
| Sparse firing (J3: 12.6% fire) | block-structured sparse | pays beyond width 512; not at ours |
| Second-order step (Q5) | Jacobian and a linear solve | 96 to 2,746 times an Adam step in seconds |
| Setting gates by the rule SET (a projection with a QR factorisation) | linear algebra on the instructions seen | not timed; once per task, grows with the number of tasks seen |

## 4. What the literature and the makers say (abstracts opened in this session; arXiv pages)

- Gale, Zaharia, Young and Elsen, "Sparse GPU Kernels for Deep Learning", arXiv 2006.10901: moderate sparsity does not let existing sparse kernels beat dense ones on graphics processors; their new kernels reach 27% of single-precision peak on a V100 and give 1.2 to 2.1 times speed-ups with up to 12.8 times less memory on sparse Transformer and MobileNet.
- Pool and others, "Accelerating Sparse Deep Neural Networks", arXiv 2104.08378: NVIDIA's Ampere matrix units run a fixed 2:4 pattern (50% sparse) at twice dense throughput. The pattern is fixed in hardware; ours is not 2:4.
- Gale and others, "MegaBlocks", arXiv 2211.15841: routed experts are better written as block-sparse operations than as padding or dropped tokens; up to 40% faster than Tutel and 2.4 times faster than Megatron-LM dense. This is the closest published relative of our gated sets of neurons.
- Fedus, Zoph and Shazeer, "Switch Transformers", arXiv 2101.03961: each input picks one expert, so compute per input stays constant while parameters grow; up to 7 times faster pre-training at equal compute. Their cost is routing communication and load balance.
- Chen and others, "Punica: Multi-Tenant LoRA Serving", arXiv 2310.18547: one shared model and many small per-task adapters, batched in one kernel: 12 times the throughput. This is the closest relative of our "one shared network, many tasks, one batch".
- Orchard and others, "Efficient Neuromorphic Signal Processing with Loihi 2", arXiv 2111.03746: a chip with stateful, programmable, event-driven neurons; an optical-flow example needs over 90 times fewer operations than a deep network. I read the abstract only; it concerns spiking neurons with state and does not show a gated feed-forward network of ours. Not opened, from memory and so unverified: Loihi cores hold weights next to their neuron and do work only when a spike arrives, which would suit sparse firing and a task's neurons that are off.

**My estimate for a graphics processor (an estimate; I had none to measure, and the peak figures I use are from memory, not opened).** Our current network does about 0.2 million multiply-adds to answer one task's 92 questions, about a millionth of what one second of a modern graphics processor can do. A kernel launch costs a few microseconds, and answering takes about three launches, so one task costs roughly what it costs on this core (tens of microseconds) and the chip is idle. Nothing is gained until many tasks and many questions are in one launch. Then: (a) padded batched multiply, as in table 3.2, loses about 2 times to padding; a grouped multiply (as in MegaBlocks) removes that. (b) For a wide shared network (about 4,096 neurons) with whole neurons open in groups, the measured CPU gain from gathering open groups was 5 to 10 times at 5 to 10% open and 2 times at 25%; I expect a graphics processor to keep 50 to 80% of that, since blocks run near dense speed and Gale and others show unstructured sparsity is the part that loses. So: lose about 2 times on a small gated network, gain about 3 to 8 times on a large block-gated one against computing every neuron. Unstructured sparsity (individual weights) I expect to gain 1 to 2 times at best at our firing shares (5 to 35% open), and to lose at 50%.

## 5. A design for running a growing, gated network fast (half a page)

1. **Group neurons by task, in blocks.** Allocate neurons in blocks of 16 (or 32). When a task starts a group (rule R3 of `op.py`), give it whole blocks; a task that shares opens whole blocks. Then "open for this task" is a list of block numbers, not a scatter of single neurons, and the gather becomes a block gather (table 3.1: block16 is within 10% of the plain gather and the graphics processor runs blocks at near dense speed). A contiguous run of blocks is a view and costs nothing to select (0.69 against dense at width 128).
2. **Keep spare room.** Store each array with capacity that doubles when full. Adding a neuron then writes into spare rows; copying happens about once per doubling. At 4,000 neurons this is 2.8 times cheaper than copying each time. Keep the array in the order neurons were added, so a task's own blocks are close together.
3. **Cache the gate.** The gate is a pure function of the instruction. Compute it once when the instruction first arrives, and keep it as one bit per neuron (88 bits instead of a 4,224-number matrix read on every question set). Finding the gate from the instruction each time adds 41% to masked dense (1.60 ms against 1.13 ms). The instruction-to-gate matrix is still the network's own connection, kept for new instructions; the cache is a speed-up and must be one the network or a written rule makes (see declared hands below).
4. **Batch tasks.** Put tasks that are asked together into one grouped multiply: one launch for all tasks, with each task's block list. Padding to the largest group wastes about 2 times (32 against 15 neurons); use groups sized by task, or sort tasks by size.
5. **Compact when a task is learned and quiet.** Copy a learned task's open neurons into a dense small matrix (0.46 times masked dense for answering). Keep one shared pool only for the neurons actually shared. This costs memory (neurons shared by several tasks are stored once per copy), so compact only tasks that are asked often. This matches the project's own priorities: the memory ratio is second, the cost to answer is third.
6. **Train on the grown, shared network, answer on the compacted one.** Training is 12% faster on a compacted copy and updates must reach the shared neurons, so do not train on copies.
7. **Use a curvature step only where its saving in showings matters more than its seconds, and use the sample form.** 96 times an Adam step is the better price than 2,746.

## 6. Advice for the project (cost on hardware against gain)

Costing the most for the least gain:
- **The curvature step (Q5), as coded in its parameter form.** 2,746 times an Adam step per step for fewer showings but no better held-back accuracy. Only worth it if showings, and not seconds, are the scarce thing.
- **Gathering open neurons by index in the code as written.** It is 1.9 times slower than not skipping at all. At our width, either compute everything and mask (cheaper) or compact first (cheapest). Skipping work that does not pay is a loss, not a neutral choice.
- **Storing the gate as a K by H matrix of floats.** 43% of stored numbers in our trained networks, and it is read on every answer. Cache a bit per neuron.
- **Copy-per-neuron growth** once networks reach thousands of neurons.

Cheap to keep:
- Gating itself (a multiply by 0 or 1: 1.25 times a plain multiply at 128 wide, 1.03 at 4,096).
- One shared network for many tasks (batching all tasks is the same idea as Punica's shared model with per-task adapters, measured at 6.6 times faster than looping separate networks).
- Block-wise open sets, if neurons are grouped by task.
- Growth, if given spare room.

On the compute figures the project reports: "a switched-off neuron costs nothing" is true on paper but is not true of the running code at our size (finding P4 said so; this handoff gives the size at which it becomes true: from about width 256 for a contiguous or block-grouped layout, and from about width 512 for unstructured sparse, in table 3.1). The learning compute ratio and answering ratios by formula should say which form of layout they assume.

## 7. The rule of no outside hands: the ten questions (section 0 of `wiki/Formal definitions.md`)

This agent did not teach any new task. The network that was timed is the one program of finding Q3 (`growing_networks/work/oneprogram/op.py`, unchanged), so its answers to the ten questions are those of Q3 (nine yes). What this handoff adds or changes:
1. Task named by input values only: yes (op.py's written sentence as word counts).
2. Answer neurons chosen by the network's connections: yes (op.py).
3. Neurons off because another neuron switched them off: yes for the network as run; no for my timing code, which rebuilt the compact copies from the gate by code. That is a timing device and is declared below.
4. Every change while learning is a rule with compute counted: yes (op.py unchanged).
5. Same settings for all tasks: yes.
6. Learner decides when a task is learned: yes (op.py).
7. Ordinary framework code: yes. Networks were saved and loaded with `torch.save`/`torch.load`.
8. After loading, answers with only question and instruction: yes (the compacted form gave answers equal to `forward_answer` to 1e-5, asserted in `bench2.py`).
9. Every saving shown in seconds by running code: yes; that is this agent's whole work.
10. Separate networks as comparison: the "separate network per task" is represented by the compacted per-task form, which holds exactly a task's open neurons. A person chose it (it takes the learned network's open set), so it is a lower bound on separate-network cost, not a trained separate network. Declared.

**Declared outside hands (all in the proposed design, not in anything that learns), and what would remove them.**
- Compaction of a learned task into its own dense copy (design points 5 and 6; code in `bench2.py`) is done by my script. To remove it: make it a written rule in the learner's loop (compact a task once it is learned and answered often), with its copy cost counted.
- The gate cache (design point 3) is not built in code. To remove the hand: the rule SET or the first answer to an instruction writes the bit-per-neuron gate itself.
- Block grouping (design point 1) would change `op.py`'s rules R3 and R5; not built.
- The program says when each task starts and ends; this is allowed (ruling of 15 December).

## 8. The rule that tasks must be true

No new task was made or taught. The 16 tasks of the existing ladder (copy, not, and, or, same, different, and-then-or, n-equal, n-less, n-plus-one-check, n-add, c-all-ops, four bracket tasks) were learned by `op.py` from the task bank; every network reached all questions right. The random numbers used for layer timings are arithmetic on random weights, no task is claimed.

## 9. How sure am I

- Layer timings (table 3.1): good. Ten random starts, medians; the shared core adds noise of up to about 10% on large widths and more at tiny ones. At width 128 and 10% open, gather against dense is 0.997 (a tie, not a win); I would not read anything into 0.9 against 1.1.
- Real network (table 3.2): good for the gather, masked and compacted forms (the five networks agree within 5%); poor for the padded batched form (4-fold spread, shared core).
- Growth: the 400-neuron figure is noisy and the effect is small; the 4,000-neuron result is clear (2.79 times).
- Curvature cost: the size of the gap is clear (96 to 2,746 times); it is for a Jacobian by `torch.autograd.functional.jacobian` with `vectorize=True`, one possible implementation. Q5's own code was not rerun here, so its exact cost may differ.
- Graphics-processor numbers (section 4): poor. They are reasoning from CPU measurements and the five papers' abstracts, with peak figures from memory.
- One processor core on one type of chip (Intel Xeon with AVX-512). A chip with a different cache or vector width moves the break-even widths.

## 10. The experiments, with verdicts (registered before they ran)

| Id | Prediction written first | Verdict | What was found |
|---|---|---|---|
| hw01-layer-operations-vs-dense | gather slower than dense at width 128, 10% open; gather under 0.5 of dense at 4,096, 5% open; contiguous slice faster than dense at 128; csr unstructured slower than 0.5 of dense at 4,096, 5% | **refuted** (two parts of four) | gather 0.997, a tie (predicted slower); at 4,096, 5%: gather 0.109 (supported), contiguous 0.697 at width 128 (supported), unstructured csr 0.211 (predicted over 0.5, refuted: CSR was 5 times faster than dense, but twice as slow as gathering rows) |
| hw02-real-network-answering-and-training | gather slower than masked; compacted faster than masked; batched all-tasks under half the as-coded loop | **supported** | 1.92, 0.46, 0.44 (the third has a wide spread, 0.37 to 1.44 over five networks) |
| hw03-growth-many-small-nets-curvature | growth: copy over 2 times spare room; loop of 16 over 3 times the batch; curvature step over 100 times Adam | **refuted** (one part of three) | growth 1.10 at 400 neurons (refuted), 2.79 at 4,000; loop 6.6 times (supported); curvature 2,746 times (supported) |

No tuning before the registered runs. Before registration, one network on seed 13800 was trained only to read off sizes (49, 48, 15, 88, 4 to 32 open); no timing was seen. The curvature step in hw03 was registered as "n by n system" and is reported in both its parameter form (the headline) and its sample form (96 times); I did not say in advance which, and the sample form would not have supported the over-100 claim.

## 11. The command that would show me wrong

```
taskset -c 8 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/hardware/check.py 13890
```
Under two minutes, another random start (13890, outside the registered seeds; any 13800 to 13899 works), writes no file, trains one network in memory. It prints OK or WRONG for three claims: gather no faster than dense at width 128 with 10% open; gather at least 3 times faster at width 4,096 with 5% open; compacted per-task answering under 0.7 of masked, and the code's own gather over 1.2 of masked. Run once on seed 13890: A 1.01 OK, B 0.11 OK, C 0.46 and 1.94 OK (output in `check_13890.txt`).

## 12. Files

Code and results in `growing_networks/work/hardware/`: `bench1.py` (layers), `bench2.py` (trained network), `bench3.py` (growth, many small networks, curvature), `real_net.py` (trains the networks), `register.py`, `report_all.py` (writes the verdicts), `check.py`, raw results `bench1_raw.json`, `bench2_results.json`, `bench3_results.json`, `summary1.txt`, `report_all.txt`. Network weight files were deleted after timing (never in git); `bash run_real.sh` and `real_net.py <seed>` recreate them in 4 seconds each.
