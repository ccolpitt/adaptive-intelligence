"""Writes wiki/The task bank.md and the map picture from bank.py and measure_results.json (20261213).

    .venv/bin/python growing_networks/work/taskbank/build_page.py

Writes exactly two files: wiki/The task bank.md and swarm/agents/taskbank/task_map.png (plus task_map.mmd).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import bank  # noqa: E402

PAGE = ROOT / "wiki" / "The task bank.md"
PIC = ROOT / "swarm/agents/taskbank/task_map.png"
MMD = ROOT / "swarm/agents/taskbank/task_map.mmd"
RES = json.loads((HERE / "measure_results.json").read_text()) if (HERE / "measure_results.json").exists() else {}
SUMMARY = json.loads((ROOT / "growing_networks/work/tasks/smallest_networks_summary.json").read_text())

STOCK, NEW = bank.names("stock"), bank.names("new")
EXT = {e[0]: e for e in bank.EXTERNAL}
SKILL_ORDER = ["Logic on true-or-false inputs", "Comparing small numbers", "Arithmetic on small numbers", "The calculator",
               "Expressions with brackets", "Fractions", "Selection", "The stones game", "Board games", "The ball world",
               "Seeing", "Hearing",
               "Counting switches", "Logic on more inputs", "Longer arithmetic", "Yes-or-no tests on arithmetic",
               "Ordering several numbers", "Counting on", "Other bracket shapes", "Rules of motion", "Grid pictures",
               "Clips of beeps", "Remainders", "Take-away games"]
assert set(bank.skills("new")) | set(bank.skills("stock")) | bank.EXTERNAL_SKILLS == set(SKILL_ORDER), \
    set(SKILL_ORDER) ^ (set(bank.skills("new")) | set(bank.skills("stock")) | bank.EXTERNAL_SKILLS)


def tick(n):
    return f"`{n}`"


# ------------------------------------------------------------------ the graph (counted edges), with declared external edges
def parents_all(n):
    if n in bank.REG:
        return bank.builds_on(n)
    return EXT[n][5]


ALL = list(bank.names()) + [e[0] for e in bank.EXTERNAL]
SKILL_OF = {n: bank.REG[n].skill for n in bank.REG}
SKILL_OF.update({e[0]: e[1] for e in bank.EXTERNAL})
depth = {}


def dep(n):
    if n not in depth:
        ps = [p for p in parents_all(n) if p in SKILL_OF]
        depth[n] = 1 + max(dep(p) for p in ps) if ps else 0
    return depth[n]


for n in ALL:
    dep(n)

n_total_stock, n_total_new = len(STOCK) + len(EXT), len(NEW)
n_skills_stock = len({SKILL_OF[n] for n in STOCK} | {e[1] for e in bank.EXTERNAL})
n_skills_new = len(bank.skills("new"))
build_new = [n for n in NEW if bank.builds_on(n)]
build_stock_checked = [n for n in STOCK if bank.builds_on(n)]
build_ext_declared = [e[0] for e in bank.EXTERNAL if e[5]]
special_only = [n for n in bank.names() if not bank.builds_on(n) and bank.builds_on(n, False)]
n_total = n_total_stock + n_total_new
n_build_checked = len(build_new) + len(build_stock_checked)
n_build_all = n_build_checked + len(build_ext_declared)
n_edges = sum(len(bank.get(n).edges) for n in bank.names())

SENSE_JOIN = [n for n in NEW if bank.get(n).sense != "symbols" and any(
    bank.get(p).sense == "symbols" and bank.get(p).skill in ("Comparing small numbers", "Arithmetic on small numbers")
    for p in bank.builds_on(n))]
SENSE_JOIN_EXT = ["more_lines", "equal_lines", "sum_lines", "faster_clip_real"]
MULTI = [n for n in bank.names() if len(bank.builds_on(n)) >= 2]


# ------------------------------------------------------------------ helpers for the tables
def inputs_text(sp):
    parts, i = [], 0
    f = sp.fields
    while i < len(f):
        nm, lo, hi = f[i]
        if (lo, hi) == (0, 1):
            j = i
            while j < len(f) and (f[j][1], f[j][2]) == (0, 1):
                j += 1
            k = j - i
            parts.append(f"{k} yes-or-no input{'s' if k > 1 else ''} ({', '.join(x[0] for x in f[i:j])}; 1 neuron each)" if k <= 4
                         else f"{k} yes-or-no inputs (1 neuron each)")
            i = j
        else:
            j = i
            while j < len(f) and (f[j][1], f[j][2]) == (lo, hi):
                j += 1
            names = ", ".join(x[0] for x in f[i:j])
            parts.append(f"{names}: whole number{'s' if j - i > 1 else ''} {lo} to {hi} ({hi - lo} neuron{'s' if hi - lo > 1 else ''} each)")
            i = j
    return "; ".join(parts)


def answer_text(sp):
    if sp.boolean:
        return "yes or no (1 neuron)"
    v = sp.answer_values
    return f"whole number {v[0]} to {v[-1]} ({len(v)} neurons, one per answer that occurs)"


def how_text(sp, counted_only=False):
    out = []
    for e in sp.edges:
        if e.kind == "special":
            out.append(f"special case of {tick(e.parents[0])}: {e.g_text} (not counted as building on)")
        elif e.finisher:
            feed = ", ".join(sorted(set(tick(p) for p in e.parents)))
            out.append(f"{feed}, then {tick(e.finisher)}: {e.g_text}")
        else:
            out.append(f"{', '.join(sorted(set(tick(p) for p in e.parents)))}: {e.g_text}")
    return "<br>".join(out) if out else "nothing (a starting task)"


def mtext(n):
    r = RES.get(n)
    if not r:
        return "not measured"
    if r["smallest_hidden"] is None:
        return "not learned by 64 hidden neurons in 3,000 steps"
    return f"{r['smallest_hidden']} hidden neurons, {int(r['median_steps']):,} steps"


def known_proven(n):
    sp = bank.get(n)
    k = len(sp.fields)
    if not sp.boolean or any((lo, hi) != (0, 1) for _, lo, hi in sp.fields) or k > 3:
        return None
    num = sum(1 << i for i, (_, a) in enumerate(sp.questions) if a)
    d = SUMMARY["n"].get(str(k), {}).get(str(num))
    return d["hidden"] if d else None


# ------------------------------------------------------------------ orders
def measured_cost(n):
    r = RES.get(n)
    if not r:
        return (999, 0)
    if r["smallest_hidden"] is None:
        return (100, 0)
    return (r["smallest_hidden"], r["median_steps"])


REGEN = bank.names()
topo = sorted(REGEN, key=lambda n: (depth[n], SKILL_ORDER.index(SKILL_OF[n]), n))
easy = sorted(REGEN, key=lambda n: (measured_cost(n)[0], measured_cost(n)[1], len(bank.get(n).questions), n))
# make "easiest first" respect nothing else (it is a difficulty order); follow arrows = topological
mixed, placed = [], set()
by_skill = {s: [n for n in topo if SKILL_OF[n] == s] for s in SKILL_ORDER}
while len(mixed) < len(REGEN):
    progress = False
    for s in SKILL_ORDER:
        for n in by_skill[s]:
            if n in placed:
                continue
            if all((p in placed) or (p not in bank.REG) for p in bank.builds_on(n, False)):
                mixed.append(n)
                placed.add(n)
                progress = True
                break
    assert progress


# ------------------------------------------------------------------ Mermaid
def mermaid():
    L = ["flowchart LR"]
    sid = {s: f"sk{i}" for i, s in enumerate(SKILL_ORDER)}
    for s in SKILL_ORDER:
        L.append(f'  subgraph {sid[s]}["{s}"]')
        for n in ALL:
            if SKILL_OF[n] == s:
                L.append(f'    t_{n}["{n}"]')
        L.append("  end")
    for n in ALL:
        if n in bank.REG:
            for e in bank.get(n).edges:
                for p in e.parents + ([e.finisher] if e.finisher else []):
                    if p == n:
                        continue
                    arrow = "-.->" if e.kind == "special" else "-->"
                    L.append(f"  t_{p} {arrow} t_{n}")
        else:
            for p in EXT[n][5]:
                L.append(f"  t_{p} -.-> t_{n}")
    seen = set()
    out = []
    for l in L:
        if ("-->" in l or "-.->" in l):
            if l in seen:
                continue
            seen.add(l)
        out.append(l)
    L = out
    L.append("  classDef join stroke:#c0392b,stroke-width:3px;")
    L.append("  classDef ext fill:#eee,stroke:#999,color:#555;")
    L.append("  classDef multi stroke:#2471a3,stroke-width:3px;")
    L.append("  class " + ",".join(f"t_{n}" for n in SENSE_JOIN + SENSE_JOIN_EXT) + " join;")
    L.append("  class " + ",".join(f"t_{e[0]}" for e in bank.EXTERNAL) + " ext;")
    return "\n".join(L)


def picture():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = []
    for s in SKILL_ORDER:
        order += sorted([n for n in ALL if SKILL_OF[n] == s], key=lambda n: (depth[n], n))
    ypos = {n: -i for i, n in enumerate(order)}
    maxd = max(depth.values())
    colors = {}
    cmap = plt.get_cmap("tab20")
    for i, s in enumerate(SKILL_ORDER):
        colors[s] = cmap(i % 20)
    fig, ax = plt.subplots(figsize=(15, 0.26 * len(order) + 2))
    xs = {n: depth[n] * 3.0 for n in order}
    for n in ALL:
        ps = parents_all(n) if n in bank.REG else EXT[n][5]
        special = {p for e in bank.REG[n].edges if e.kind == "special" for p in e.parents} if n in bank.REG else set()
        for p in ps:
            if p in xs and p != n:
                ax.annotate("", xy=(xs[n] - 0.1, ypos[n]), xytext=(xs[p] + 0.1, ypos[p]),
                            arrowprops=dict(arrowstyle="->", color="#555555" if n in bank.REG else "#aaaaaa",
                                            lw=0.6, alpha=0.7, connectionstyle="arc3,rad=0.15",
                                            linestyle="--" if n not in bank.REG else "-"))
        for p in special:
            if p in xs:
                ax.annotate("", xy=(xs[n] - 0.1, ypos[n]), xytext=(xs[p] + 0.1, ypos[p]),
                            arrowprops=dict(arrowstyle="->", color="#c0a060", lw=0.6, linestyle=":", connectionstyle="arc3,rad=-0.15"))
    for n in order:
        edge = "#c0392b" if (n in SENSE_JOIN or n in SENSE_JOIN_EXT) else ("#2471a3" if n in MULTI else "none")
        ax.text(xs[n], ypos[n], n, fontsize=7, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc=colors[SKILL_OF[n]], ec=edge, lw=1.8 if edge != "none" else 0,
                          alpha=0.55 if n not in bank.REG else 0.95))
    ax.set_xlim(-2, maxd * 3.0 + 2)
    ax.set_ylim(-len(order), 1)
    ax.set_xticks([d * 3.0 for d in range(maxd + 1)])
    ax.set_xticklabels([f"{d}" for d in range(maxd + 1)])
    ax.set_xlabel("Steps from a starting task (how many tasks must be built on, one after another, to reach this one)")
    ax.set_yticks([])
    # skill labels at left
    y0 = 0
    for s in SKILL_ORDER:
        k = len([n for n in ALL if SKILL_OF[n] == s])
        ax.text(-1.9, -(y0 + (k - 1) / 2), s, fontsize=7, ha="left", va="center", color=colors[s], fontweight="bold")
        y0 += k
    ax.set_title("20261213 The task bank: arrows go from a task to the tasks that build on it. Red border: a seeing or hearing task "
                 "that feeds a number task. Blue border: builds on two or more tasks.\nFaded boxes and dashed arrows: tasks "
                 "from other code whose relation is declared, not rechecked. Dotted gold: special case (same answers).", fontsize=8)
    for sp_ in ("top", "right", "left"):
        ax.spines[sp_].set_visible(False)
    fig.tight_layout()
    fig.savefig(PIC, dpi=110)


# ------------------------------------------------------------------ write
def stock_rows():
    rows = ["| Task | Skill | Inputs | Answer | Questions | Smallest network known (hidden neurons) | Builds on (checked on every question) |",
            "|---|---|---|---|---|---|---|"]
    for s in SKILL_ORDER:
        for n in STOCK:
            if SKILL_OF[n] != s:
                continue
            sp = bank.get(n)
            kp = known_proven(n)
            known = (f"{kp} (proven by exhaustive search)" if kp is not None else "") 
            ms = mtext(n) if n in RES else "not measured here"
            small = (known + "; " if known else "") + f"this round's rough check: {ms}"
            rows.append(f"| {tick(n)} | {s} | {inputs_text(sp)} | {answer_text(sp)} | {len(sp.questions):,} | {small} | {how_text(sp)} |")
        for n, e in EXT.items():
            if e[1] == s:
                known = {"P2": "7 (finding N5, predictor stage 2)", "P3": "10.5 on average (finding N5, predictor stage 3)",
                         "stones_game": "see finding D3", "pointer": "see finding K5"}.get(n, "not recorded")
                if n == "P1":
                    known = "3 (finding N5)"
                rows.append(f"| {tick(n)} | {s} | (other code: {e[3]}) | {e[4]} | {e[2]} | {known}; not remeasured here | "
                            f"{'declared, not rechecked: ' + ', '.join(tick(p) for p in e[5]) if e[5] else 'nothing (a starting task)'} |")
    return "\n".join(rows)


def new_rows():
    out = []
    for s in SKILL_ORDER:
        ns = [n for n in NEW if SKILL_OF[n] == s]
        if not ns:
            continue
        out.append(f"\n#### {s}\n")
        out.append("| Task | What it asks, with one worked question | Inputs (and how they are shown) | Answer | Questions | Builds on, and how | Smallest network found here |")
        out.append("|---|---|---|---|---|---|---|")
        for n in ns:
            sp = bank.get(n)
            tag = " (join)" if n in SENSE_JOIN else ""
            out.append(f"| {tick(n)}{tag} | {sp.doc} Example: {sp.example}. | {inputs_text(sp)} | {answer_text(sp)} | {len(sp.questions):,} | "
                       f"{how_text(sp)} | {mtext(n)} |")
    return "\n".join(out)


def order_text(lst):
    return " → ".join(tick(n) for n in lst)


def skills_table():
    rows = ["| Skill | Before round eleven | Added in round eleven |", "|---|---|---|"]
    for s in SKILL_ORDER:
        a = len([n for n in STOCK if SKILL_OF[n] == s]) + len([e for e in bank.EXTERNAL if e[1] == s])
        b = len([n for n in NEW if SKILL_OF[n] == s])
        rows.append(f"| {s} | {a} | {b} |")
    rows.append(f"| **All {len(SKILL_ORDER)} skills** | **{n_total_stock}** | **{n_total_new}** |")
    return "\n".join(rows)


done = len(RES)
unlearned = [n for n, r in RES.items() if r["smallest_hidden"] is None]
hardest = sorted([n for n in RES if n in NEW and RES[n]["smallest_hidden"] is not None], key=lambda n: -RES[n]["smallest_hidden"])[:6]

TEXT = f"""# 20261213 The task bank

Written 13 December 2026 (round eleven) by the agent `taskbank`. The bank is the set of every task this project teaches
to small networks. This page lists it, says which tasks build on which, and says how to run it. Words used in
this project are explained in [[Glossary]]; the ones this page needs are explained again below.

## The short answer

- **Before round eleven** the bank held **{n_total_stock} tasks in {n_skills_stock} skills**, counting every task the project had named
  (the table in section 2).
- **Now** it holds **{n_total} tasks in {len(SKILL_ORDER)} skills**: {n_total_new} new tasks in {n_skills_new} new skills were added, which is
  {n_total / n_total_stock:.2f} times the size before.
- **{n_build_checked} of the {len(bank.names())} tasks whose questions are written out in code build on at least one other task**, and the code checked each of those
  relations on every question ({len(build_new)} of the {n_total_new} new tasks, and {len(build_stock_checked)} of the {len(STOCK)} older tasks that the code
  regenerates). Before this round the project had checked this for only the bracket tasks (three of the four that
  build on another). A further {len(build_ext_declared)} older tasks that come from other code (games, the ball world, pictures, sounds) are recorded as
  building on another task, but that is stated from their design and was not rechecked here.
  {len(special_only)} more tasks are a special case of another task (same answers on a part of its questions) and are not counted as building on it.
- The code that writes every question is `growing_networks/work/taskbank/bank.py`; its check is `check_bank.py` in the same folder. The map is in section 4.

## 1. Words, and what "builds on" means exactly

- A **question** is one set of inputs together with its right answer. A **task** is a complete list of questions. A **skill** is a family
  of related tasks. A task is **learned** when a network answers every one of its questions correctly. (Same words as [[Tasks and skills]].)
- **Task B builds on task A** (the definition of [[Formal definitions]], section 2) when, for every question q of B, you can pick a
  question s(q) of A, and a simple rule g, so that B's answer to q equals g applied to A's answer to s(q) and to the part of q that A did not use.
  Plain example: `add3` asks "what is a + b + c?". Take A = `n_add` ("what is a + b?"). The question (1, 2, 3) of `add3` gives the
  question (1, 2) of `n_add`, whose answer is 3; then g adds c = 3, giving 6. A network that already adds two numbers needs only to learn
  "add one more number".
- The code records each such relation as an **edge** and checks it on every question of the child task. Three kinds are recorded:
  - **builds** : the finishing rule g is a plain rule, written in words in the "how" column.
  - **compose** : the finishing rule g is itself a task of the bank (for example `and3`, then `count3`), so the check looks up the finishing task's question and compares answers.
  - **special** : g changes nothing, so the task is a part of the other task (every one of its questions is a question of the other task with the same answer). This is recorded but **not counted** as building on, because nothing is left to learn.
- Some tasks build on **two or more tasks at once**, for example `lit_less`: count the lit cells in each strip (twice `count3`), then compare the two counts (`n_less`). These are marked **(join)** when a seeing or hearing task feeds a number task, which is the joining of senses to symbols the project owner asked for.
- A **starting task** builds on nothing; it is where a chain of tasks begins.
- **Not tested:** the definition also asks that g be simpler than B ("could be learned by a smaller network than B needs from nothing"). The code checks that the relation holds; it does not test that g is simpler. By construction each g is one small step, but this is judged, not measured.
- **How questions are shown to a network.** A yes-or-no value is one neuron, +1 for yes and -1 for no. A whole number from lo to hi is shown in the
  **ordered code** of findings L3 and N5: hi - lo neurons, neuron i is +1 when the number is above lo + i, otherwise -1 (so 3 out of 0 to 7 is
  +1, +1, +1, -1, -1, -1, -1). The other option, `input_code="onehot"`, has one neuron per value. A whole-number answer has one
  answer neuron per answer that occurs, +1 on the right one; a question is right when every answer neuron has the right sign (the project's scorer).

## 2. The bank before round eleven: {n_total_stock} tasks

Every task the project had named, from [[Tasks and skills]], [[Findings]] and the code in `growing_networks/work/`. {len(STOCK)} of them
are regenerated by `bank.py` from their definitions and compared with the project's own files (`core/tasks.py`, `ladder_v1_questions.json`,
`bridge_questions.json`: every question and answer agrees). The other {len(EXT)} (games, the ball world rungs after the first, pictures, sounds,
the selection task) are kept as records in `bank.EXTERNAL`, with the place their questions come from. Random truth tables are not listed
as tasks: they are a family (4 with one input, 16 with two, 256 with three, 65,536 with four) used for experiments on many tasks.

"Smallest network known" counts hidden neurons (the neurons between inputs and answers). Where the number comes from exhaustive search
(`growing_networks/work/tasks/smallest_networks_summary.json`) it says so. The "rough check" is this round's measure described in section 6:
the smallest one-layer network that learned every question on at least 4 of 5 random starts, tried at 0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48 and 64 hidden neurons.
Tasks of more than 520 questions were not measured.

{stock_rows()}

## 3. What was added: {n_total_new} tasks in {n_skills_new} new skills

How the new tasks were chosen: each builds on tasks that came earlier, in several directions, so that the map is not one line. The directions are
counting (switches, then majority and parity), logic on more inputs, longer arithmetic, tests on arithmetic, ordering several numbers,
counting on, other bracket shapes, one step of motion, pictures made of a few cells, clips made of a few time slots, and remainders feeding
take-away games. Nothing was added that needs a new kind of neuron or a new representation.

Tasks in the number skills use numbers 0 to 3 (so that a question list stays complete and small). Pictures are a 3 by 3 grid of lit or dark cells; clips are
8 time slots of beep or silence. These are exact toy versions of seeing and hearing, so that every question can be listed and the answers are exact.
The older picture and sound tasks (noisy pictures, pure tones) stay in the bank as external records.

{skills_table()}

The new tasks, by skill. "Questions" counts every question of the task (every combination of its inputs). Smallest network found here is this
round's rough measure (section 6), obtained on 13 December 2026.
{new_rows()}

## 4. The map

An arrow goes **from a task to a task that builds on it**. Tasks are grouped by skill. A red border marks a task of seeing or hearing that feeds a number task (a join between a sense and symbols); a blue border marks a task that builds on two or more others. Grey boxes and dashed arrows are older tasks from other code whose relations are declared, not rechecked. Dotted arrows are special cases. A picture of the same map: `swarm/agents/taskbank/task_map.png`; the diagram source is `swarm/agents/taskbank/task_map.mmd`.

![The task bank map](images/task_bank_map.png)

```mermaid
{mermaid()}
```

**Longest chain:** {max(depth.values())} steps, for example `{[n for n in ALL if depth[n] == max(depth.values())][0]}`, which builds on a task that builds on a task, and so on down to a starting task.
**Starting tasks (build on nothing):** {len([n for n in ALL if not parents_all(n)])} of {len(ALL)}.

## 5. Three orders for teaching the bank

Each order lists the {len(REGEN)} tasks whose questions the code writes out. The {len(EXT)} external tasks are not listed; place each after the tasks it builds on (the record in `bank.EXTERNAL` gives them).

**Order A, easiest first** (by the smallest network found here, then by training steps, then by number of questions; tasks not measured are last). Suits experiments on whether starting with easier tasks helps (findings I3, J9, K6 and M3 found it did not, except for hearing) and on a self-paced learner (finding K3) that must pick up the easy ones first.

{order_text(easy)}

**Order B, following the arrows** (a task always comes after every task it builds on, shortest chains first). Suits the experiments on one network for many tasks (findings L6, O1, K1): sharing was cheaper only when each task builds on those before it, and this order is the one where that is true for every task.

{order_text(topo)}

**Order C, mixed across skills** (take one task from each skill in turn, never before the tasks it builds on). Suits experiments on forgetting and on going back to old tasks only when a test shows they have slipped (finding E1, M7), and on sharing between tasks that do not build on each other (finding M6): neighbours in this order mostly belong to different skills.

{order_text(mixed)}

## 6. How to run it

All commands are run from `/local/home/cmcol/projects/adaptive-intelligence`, with `.venv/bin/python`.

```python
import sys; sys.path.insert(0, "growing_networks/work/taskbank")
import bank
bank.names()                 # all task names ({len(bank.names())}); bank.names("new") gives the {n_total_new} new ones
sp = bank.get("add3")        # a Spec: sp.questions is a list of (inputs, answer); sp.edges says what it builds on
bank.builds_on("add3")       # ['n_add']
x, y = bank.arrays("add3")   # numpy arrays: coded inputs, and answers as +1/-1 on one neuron per answer value
task, rep = bank.to_core_task("add3")   # a core Task and a representation for growing_networks/core/evaluator.score(net, task, rep)
```

- Check: `.venv/bin/python growing_networks/work/taskbank/check_bank.py` writes `check_report.txt` and exits with 0 when every check passes.
  It checks completeness and repeats, that two independent ways of working out each answer agree, that the older tasks equal the project's files,
  that no two tasks have identical questions, every "builds on" edge on every question, that the map has no loop, and that the core scorer accepts every task.
- Rough difficulty: `taskset -c 8 .venv/bin/python growing_networks/work/taskbank/measure.py [task ...]` writes `measure_results.json` (resumable). This is a guide, not an experiment: one setting (a layer of tanh neurons plus direct connections, Adam, learning rate 0.03, 3,000 steps at most), five random starts, every question used for training.
- This page: `.venv/bin/python growing_networks/work/taskbank/build_page.py`.

## 7. What the checks found, and the limits

- **A duplicate was caught.** A planned task "how many cells are lit in two strips of three" had exactly the questions of `count6` (six switches, how many on). It was replaced by `lit_diff`. The check for identical questions exists for this reason.
- **Two take-away tasks are only special cases.** In the take-1-or-2 stones game the best move equals the remainder after dividing the pile by 3 (and by 4 for take-1-to-3). `stones_move2` and `stones_move3` are therefore recorded as special cases of `rem3` and `rem4`; `stones_misere2` (last stone loses) was added because its answer is a different function of the remainder, so it does build on `rem3`.
- **Opposite pairs.** `copy`/`not`, `same`/`different` and `or3`/`none3` have answers that are exact opposites. They are different tasks (a network must flip the sign), kept on purpose.
- **Tests that failed to pass as "builds on":** `n_plus_one_check` (is b one more than a?) does not build on `n_plus_one`, because for a = 7 the successor 8 is not a question of `n_plus_one` (which stops at 6). The code would have flagged it, so no edge was recorded. A fraction task and `n_mul` share a part (cross-multiplying) but neither builds on the other.
- **Toy senses.** The grid pictures and beep clips have no noise and no blur. They test whether the idea of joining a sense to numbers carries over when the question list is complete, not whether a reader copes with a messy world.
- **The rough measure is rough.** It stops at 64 hidden neurons and 3,000 steps in one layer of neurons. {done} tasks were measured when this page was written; {len(unlearned)} were not learned within those limits{(': ' + ', '.join(tick(n) for n in unlearned)) if unlearned else ''}. That says the setting failed, not that no small network exists (two layers or product neurons shrank other tasks a lot, findings L2 and K5).
- **Not added:** tasks that need memory over a stream (reading a sentence one symbol at a time), tasks with several numbers as the answer (sorting three numbers, the next ball state), and noisy seeing and hearing. They need a change to how answers are scored or shown, which is not this page's to propose without the owner's say.

## 8. What the bank is for

Findings L6 and O1 say one network pays off where a new task builds on old ones and does not where tasks only share inputs. The old bank had at most three tasks
that built on another with a checked relation, so almost every sharing result rested on them. The new bank has {n_build_checked} checked cases, in {len({SKILL_OF[n] for n in bank.names() if bank.builds_on(n)})} skills, with chains up to {max(depth.values())} steps, so
that claim can be tested on tasks that are not brackets. The natural test: take a chain from Order B and its tasks reshuffled into Order C, teach each to one growing
network, and compare the learning compute ratio, the answering compute ratio and the memory ratio (defined in `swarm/ROUND11.md`).
"""

PAGE.write_text(TEXT)
MMD.write_text(mermaid() + "\n")
picture()
print("wrote", PAGE, "and", PIC, "tasks measured:", done)
