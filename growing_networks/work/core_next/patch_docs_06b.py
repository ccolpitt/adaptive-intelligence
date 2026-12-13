"""Second patch of docs/formal-language.md 0.6: section 5.11 (open weights with mixed lessons as a strategy); regenerated consistency page."""
import subprocess
from pathlib import Path

path = Path("docs/formal-language.md")
s = path.read_text()


def sub(a, b):
    global s
    assert s.count(a) >= 1, a[:80]
    s = s.replace(a, b, 1)


sec = '''### 5.11 Open weights with mixed lessons (`ow007`) as a strategy (0.6)

**The rule** (round four, `ow001` to `ow007`, agent `open-weights`): at a fixed network size, nothing is frozen; each step trains on the newest task together with the two older tasks that had the lowest accuracy at the last test; the older tasks are tested every 10 steps. **As a strategy:** `strategies/core06-mixed-lessons-open-weights.json`, built by `make_core06_strategies.mixed_lessons_strategy(hidden, every, k, cap)`. Its parts:

- `network`: layout `per_task_outputs`, `hidden_squash` tanh, `output_activation` identity, `loss_function` cross_entropy; `setup` adds `hidden` hidden nodes (6) that read the inputs, then connects every input and hidden node to the outputs of the first task.
- The update is the Adam kernel of `opt-adam.json` with one change: every `slope` reads the **weighted mix** $\\{\\text{newest}, \\text{the } k \\text{ lowest older tasks}\\}$, `{"slope": {"mix": [["newest", 1], [{"lowest_old": {"k": 2, "every": 10}}, 1]]}}`. The new task reference `{"lowest_old": {"k": k, "every": n}}` is the $k$ older tasks (all introduced tasks except the newest) with the lowest accuracy at the most recent **test**. A test is a look at every older task, taken when the step number first reaches a new multiple of $n$, or when a task is introduced; between tests the ranking is kept and costs nothing. This is the test interval of `ow007`, and the looks it takes are charged to work like any look.
- A rule introduces the next task when the newest is learned or has had `cap` steps, and connects every input and hidden node to that task's outputs. A rule stops the run when every task is introduced and all are learned.
- Nothing is frozen, no node is added after the setup: the size is fixed.

**What it does** (`test_core06.py::test_mixed_lessons_with_open_weights_keep_six_tasks_at_a_fixed_size`): the first six tasks of the ladder (copy, not, and, or, same, different), 6 hidden nodes, identity outputs, Adam rate 0.05: all six are learned and still right at the end on seeds 0 and 1, in 128 and 164 steps, with no node added. With tanh outputs and cross-entropy the same strategy did not learn the last three tasks in 3,000 steps on seeds 0 to 2 (the score of a tanh output is bounded by 1, so cross-entropy cannot reach 0 and the gradient stays small; section 16, item 16): the choice of output activation function is part of the rule. This is a demonstration that the rule can be written, not a reproduction of `ow007`'s numbers: it was not run against freezing, on `ow007`'s task families, or at 16 and 32 tasks.

**What the language still cannot say about it.** (1) *Mastery of a skill* as an observation: the stopping rule reads "all introduced tasks learned", not accuracy on held-back tasks. (2) The two-lowest choice uses accuracy; `ow007`'s ranking at the last test is the same, but a ranking by loss, or by a rolling average, would need a new task reference. (3) *A cap in hidden nodes derived from another run* (`ow007` sets the size from the hidden count that teaching all tasks together needed): the size is a number in the strategy, found by hand. (4) *Freezing as the control inside the same file*: the control is a different strategy (`sequence-reuse-protect-prune.json`), and the comparison is made by the experiment script, not by the language. (5) *Which questions of a task to show* (a batch) and a shared output with a gate per task (the default of round five): the strategy uses an output block per task; a shared output with gates needs the gate set form of 5.9 applied from a task-name input, which the layout `task_signal` makes available but the strategy has not been written.

'''
sub("## 6. The two arms of the first experiment, whole", sec + "## 6. The two arms of the first experiment, whole")
sub("(d) **mastery of a skill** as an observation, and **mixed lessons** (ow007: each step trains the new task and the two worst old tasks, tests every 5 to 10 steps) as one strategy: the schedule rules can pick the two worst tasks, but a step that trains on a weighted mix of three tasks with a test interval is written with `mix` and the schedule rules of section 13.7 only approximately (see 5.11);",
    "(d) **mastery of a skill** as an observation (mixed lessons themselves are now a strategy, 5.11, with four things it cannot yet say);")
sub("**Now sayable (0.6):** the signed gate", "**Now sayable (0.6):** open weights with mixed lessons and a test interval (5.11); the signed gate")

# regenerate the consistency page and splice it
scan = Path("growing_networks/work/language/consistency_scan.py")
t = scan.read_text()
if '"lowest_old"' not in t:
    t = t.replace('"outputs_of", "union", "pairs", "gates",', '"outputs_of", "union", "pairs", "gates", "lowest_old", "mix",', 1)
    t = t.replace('"gates": "`test_core06.py`",', '"gates": "`test_core06.py`", "lowest_old": "`test_core06.py`", "mix": "`test_core06.py`",', 1)
    scan.write_text(t)
out = subprocess.run([".venv/bin/python", str(scan)], capture_output=True, text=True, env={"PYTHONPATH": ".", "PATH": "/usr/bin:/bin"})
assert out.returncode == 0, out.stderr[-500:]
Path("growing_networks/work/language/consistency.md").write_text(out.stdout)
head, _ = s.split("### 17.1 Operations", 1)
s = head + out.stdout
path.write_text(s)
print("patched", len(s))
