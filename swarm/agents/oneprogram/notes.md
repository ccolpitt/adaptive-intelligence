# 20261216 Notes, `oneprogram` (round twelve)

- Code: `growing_networks/work/oneprogram/op.py` (the module `OneProgram` and the loop `Learner`), `exp.py` (arms and separate networks),
  `report.py` (measures), `register.py` (op001 to op005), `run.sh`, `all.sh`.
- Pilot seed 12490 only (not reported). Two bugs found there: (1) unused input positions were -1, so each neuron got a large constant
  input and saturated (tanh = +-1 for every question) and old tasks could not be relearned; fixed by leaving unused positions at 0.
  (2) a neuron grown for a task that shares was set open "for this task only" by closing every other neuron for the task; fixed so growth
  keeps the task's existing open neurons. Also the stall test now reads the loss of the whole practice batch, not the new task alone.
- Registered seeds: brackets 12400-12409, ladder 12410-12419, chain 12420-12429 (shuffled order uses the same seeds).
- Batch started 16 Dec ~00:55 UTC, process number in `growing_networks/work/oneprogram/all.pid`, log `all.log`, `all.done` at the end.
- All batches finished (all.done, run6.done, run7.done, run8.done); nothing running. op001-op008 reported. Handoff written.
