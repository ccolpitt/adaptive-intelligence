"""Builds swarm/agents/nohands/audit.md: one row per finding of wiki/Findings.md, three-part audit against section 0 of
wiki/Formal definitions.md. Judgements are written here by hand (one entry per finding) from reading each finding's
code header and searching its code for task look-ups, per-task tables and 'silent' neurons; the scan itself is scan.sh/scan.txt.
Verdict letters: Y = met, N = broken, G = met in letter but needs the owner's ruling (see grey areas), ? = cannot tell."""
import re, json, sys
ROOT = "/local/home/cmcol/projects/adaptive-intelligence"
txt = open(ROOT + "/wiki/Findings.md").read()
titles = {m.group(1): m.group(2) for m in re.finditer(r"^### Finding (\w+)\. (.*)$", txt, re.M)}

# families of shared text -------------------------------------------------------------------------------------------------
HEADS = ("one answer group (or output node) per task, picked by the program from the task's name or number: a table outside the network "
         "that selects which output weights answer")
LEDGER = "the compute is a formula (3 x connections x questions) added up by the program; no run was timed"
NPY = "written in numpy with hand-written gradients (not an autograd framework)"

R = {}  # id -> (P1, P2, P3, severity 1..4, why, change, depth)
def row(ids, p1, p2, p3, sev, why, change, depth="read the opening description and searched the code"):
    for i in ids.split():
        R[i] = (p1, p2, p3, sev, why, change, depth)

# ---- Part 1 ------------------------------------------------------------------------------------------------------------
row("A2 A1 A3 A4 A6 A5", "N", "G", "G", 2,
    "Each task has its own output node chosen by the program from the task number (work/open_weights/ow.py: 'one output node per task'); the program says when a new task starts and runs the re-teach-all rule; "
    "compute is counted by formula in numpy code.",
    "Give every task an instruction on input neurons and one shared answer layer; run the loop inside one module; time it.")
row("B4 B7 B6 B5", "N", "G", "G", 1,
    "'The new task gets its own answer nodes' (work/ladder/lcore.py) and the program picks them by task; B7's cheaper figure counts only connections 'on the path to the task's own answer nodes', which the code still computes (a paper saving); numpy.",
    "One shared answer layer read through an instruction; measure the time of the real forward pass.")
row("J4", "G", "G", "N", 2,
    "The task number reaches the network as an input read by a learned gate row (allowed in letter); but 'a node with |g| <= 0.5 is truly switched off and costs nothing' is a paper saving, the numpy code still multiplies it.",
    "Show the saving by timing a pruned or skipped computation; give the task as a description rather than a bare number.")
row("J7 L4 M4", "N", "G", "G", 1,
    "'One answer group per task, which reads every hidden neuron and the task's own active inputs' (work/ladder16/l16.py): the program picks the answer group and the inputs the task uses (a_t), and the cost ledger charges only those; "
    "constant inputs are 'folded into biases' on paper. The same ledger is used on the separate-network side, so the ratio is fair but not measured.",
    "Single shared answer layer read through an instruction; charge what the code really does.")
row("K1", "G", "G", "G", 2,
    "Work/milestone/ms.py: common answer nodes for B1 to B4, so the answer layer is shared; which task is asked shows only through the input columns (G, a layout, not an instruction). The program starts each task and tests old ones by name. Dense formula ledger, torch.",
    "Add a task instruction input; let a rule inside the loop decide when a task is done; time the run.")
row("L6", "G", "G", "G", 2,
    "Work/unrelated/ul.py gives each task a one-hot selector column on the inputs (allowed in letter) and common answer nodes; cost is charged only for the columns not constant on tasks seen so far, a paper saving. Program sets the order and starts each task.",
    "Charge all columns the code multiplies, or really skip them and time it.")
row("M6 N2", "N", "G", "G", 1,
    "Work/decide/dl.py: State.tasks[name] holds a per-task head and a list of neuron blocks, looked up by task name to answer; gatedreuse's gates are chosen 'by family' by the program (N2); torch with ledger.",
    "Replace the per-task table with gates computed by neurons from an instruction; one module.")
row("M7", "G", "G", "G", 2,
    "Work/scaling is an instrumented copy of unrelated's learner (selector column + common answers); the extra rules (cheaper tests, lessons) are rules in the loop. Same ledger-only costing.",
    "As L6.")
row("N4", "N", "G", "G", 1,
    "Work/copyadapt/ccopy.py: a new task copies neurons from 'the most related old task', found by a ridge regression written outside the network that reads st.tasks by name; answering uses a per-task list of blocks.",
    "Make the choice of what to read a gate computed by neurons; or state it as a learning rule with its compute counted (it was counted) and answer through one shared layer.")
row("O1", "G", "G", "G", 3,
    "Work/growshared/gs.py: one common answer layer, task shown only through input columns; growth, lessons and the quick test are rules inside one loop with all compute charged; but the loop tests old tasks by name and is told when a task starts, and 'fresh_cols' charges only columns not constant on tasks seen.",
    "Add an instruction input; run on all columns or time the saving.")
# ---- Part 2 ------------------------------------------------------------------------------------------------------------
row("B1 B2", "N", "G", "G", 2,
    "Early ladder code (work/tasks, work/growth): per-task output nodes picked by the program; B1's 'twenty times faster' is steps, which are real; numpy.",
    "Re-run with one shared answer layer.")
row("B3 B8 J8 O3", "Y", "G", "G", 3,
    "Games: the network sees only the board, so answering is by itself; the program decides when to switch game and when to stop (O3 and J8 interleave by a fixed schedule). Code in .worktrees (games) and work/transfer; time measured in games not seconds.",
    "Decide the switch with a rule inside the loop.", "read the finding text and the code header only")
# ---- Part 3 ------------------------------------------------------------------------------------------------------------
row("C2", "Y", "G", "G", 3,
    "One task, one network: answering needs nothing outside. Growth (add when stalled) and removal are rules in the code (work/growth, gr005 and gr007); the removal runs after the program notices learning is done. numpy core network.",
    "Port to one torch module; no change to the rule needed.")
row("C6 C1 C4 C5", "Y", "G", "G", 4,
    "One task per network; answering is the network alone. The training rules are written by the program; the 'search agent's own fast code' (C4) is private numpy. A step size or setting was chosen per experiment by tuning (C6: per-connection step size).",
    "None for the rule; C4 should be re-run in the shared framework.")
row("C3", "Y", "G", "G", 4,
    "One game network, answering itself. The cause of the loss was not found, so nothing here depends on a hidden hand either way.", "None.")
row("C7", "Y", "Y", "Y", 4,
    "The point of this finding is that rules written in the formal language reproduce PyTorch's optimisers; it is a check of part 3 rather than a break of it.", "None.")
row("C8", "Y", "Y", "G", 4, "One memory task, network answers alone; a delay connection is part of the network. numpy core.", "None.")
row("C9 J2", "G", "G", "G", 3,
    "The per-neuron vector and the 'record of which neurons support a task' are kept by the program; J2 shows watching which neurons fire does not recover it. The record is used to decide, from outside, what to lock or grow.",
    "If a record is used to lock weights, the lock must be a rule with its compute counted.")
row("J1 K5 L2 J5", "Y", "G", "G", 4,
    "Single-task networks (selection, calculator, brackets) with product neurons or gate connections; answering is the network alone. The 'gate set by the operators' (J5) is an input-fed gate (allowed). Torch for K5/L2; ledger compute.",
    "None for the rule.")
row("M2", "Y", "G", "Y", 3,
    "One task, torch. Growing from one neuron with weight decay and stopping 'at the first size that fits' is a rule in the loop. The size sweep and the held-back test questions used to report are outside, but not used to pick the network, except the weight-decay setting which was tuned once for all tasks (a tuning loop, but not per task).",
    "Fix the weight decay once before looking at held-back questions.")
row("N3", "Y", "G", "Y", 3,
    "One growth rule offered four kinds of part, told nothing about the task: this is the clean case. Torch.", "None.")
row("O2", "Y", "G", "Y", 4,
    "Growth-then-removal policy 'keep a removal only if the network is right again after a little training' is a rule inside the loop; compute counted; torch. The policy's settings were tuned on the tasks used (declared by the agent).",
    "Report the settings fixed in advance.")
# ---- Part 4 ------------------------------------------------------------------------------------------------------------
row("D2 D1 D3", "Y", "G", "G", 4,
    "Single or per-task networks given inputs in different encodings; the encoding is a choice made by a person per experiment, which is the thing being measured.", "None.")
row("D4 D7", "G", "G", "G", 3,
    "Per-task descriptions learned from experience: a label is an input, allowed in letter; the finding is that such a label cannot be worked out for a new task.", "None.")
row("D5", "Y", "G", "G", 2,
    "Shared answer neuron; the task name is an input that flips the sign of each hidden neuron through a learned gate (the allowed form). Numpy; compute counts exactly-off neurons as free, on paper (D5 repeats this in torch as c002b with the same ledger).",
    "Time a skipped computation.")
row("D6 J6", "Y", "G", "G", 3,
    "The instruction is written by the program from shared parts and arrives on input neurons, which is allowed; J6 says the network could not learn the instruction itself, so a person writes it for each new task (a hand at the task boundary, but on the input side).",
    "A network or rule that produces the instruction from examples.")
# ---- Part 5 ------------------------------------------------------------------------------------------------------------
row("E1 E2 E3", "G", "G", "G", 2,
    "Which task to practise is chosen by a rule in the code (go back only to a slipped task), with the tests charged; the rule runs in the program, not inside the network, and tests every old task by name. numpy.",
    "Put the rule in the loop of the one program; a test of the old tasks is itself a rule decision with compute (it was charged).")
row("K3", "N", "G", "G", 2,
    "Work/chooser/ch_core.py: one answer-neuron group per task, the program chooses the next task by progress and skips learned ones. The skipping saving is real in steps; the answer group per task is looked up by index.",
    "Shared answer layer; the learner chooses what to practise from its own measurements.")
# ---- Part 6 ------------------------------------------------------------------------------------------------------------
row("F1 F2 F3", "?", "N", "G", 3,
    "A search program (outside) tries teaching strategies and scores them: the search is a tuning loop. The found strategies are rules; the search itself is not part of the system and was not counted.",
    "Treat the search as design work done once, say so, and count its compute apart; the rule it finds must then meet the rule.", "read the finding text and code headers")
# ---- Part 7 ------------------------------------------------------------------------------------------------------------
row("I1 I2 I3 J9 K6 L3", "Y", "G", "G", 3,
    "Perception: the network reads a picture and answers; the 'find the board' step is a learned part. The joining of seeing to a symbol skill is a trained connection. Code in .worktrees/perception (torch). Curricula (easy tasks first) are ordered by the program.",
    "Make the curriculum a rule.", "read the finding text and code headers only")
row("M3", "Y", "G", "G", 3, "Hearing tasks on sound made by code; one network each; the order of the ladder is set by the program. torch + numpy.", "As above.", "read the finding text and code headers only")
row("M5", "Y", "Y", "Y", 4,
    "The hard gate is learned and computed from inputs inside the network (the coordinator's check on 13 December agrees). Binding two pairs uses locator and colour reader as separate trained parts.",
    "None.")
# ---- Part 8 / 9 --------------------------------------------------------------------------------------------------------
row("K2 L1 M1 N1", "G", "G", "G", 3,
    "Language and streams: one network reads a sentence one symbol at a time (answers itself). For L1 a task of the 'one network' kind uses an operator-chosen layout. The windows and attention are network parts. numpy (K2, L1, M1, N1 in work/streams, arith_language, stream, attend).",
    "Port to the one program; no break in answering.", "read the finding text and code headers only")
row("N5", "Y", "G", "G", 3,
    "A world model and a planner inside it: the planner is a program that uses the network's predictions; this is a rule (planning) outside the network but part of the learner and its attempts are counted. Torch.",
    "State the planner as part of the artifact.", "read the finding text and code headers only")
# ---- Part 10 -----------------------------------------------------------------------------------------------------------
row("G1 G2 G3 G4 G5 J3 K7 L7", "G", "G", "G", 3,
    "Connect Four: the policy network answers from the board alone (met), but G2's 'thinking before each move' is a tree search written outside the network, and the training loop (self-play, promotion gate) is a program outside. J3 counts the silent neurons on paper. Torch.",
    "Treat the search as part of the artifact and measure its compute; J3's 'fires 12.6%' needs a timed run.", "read the finding text and code headers only")
# ---- Part 11 -----------------------------------------------------------------------------------------------------------
row("H1 H2 H3", "Y", "Y", "Y", 4, "Findings about method, not about a network; nothing to audit beyond their own sources.", "None.", "read the finding text only")
row("L5", "N", "N", "N", 1,
    "The headline ('switch off 96% of a shared network') uses a table of hard on-or-off gates M[t,h] and per-task output weights U[t,h], indexed by task number t (work/router/rnet.py), closed by a program outside the network; the saving is counted, not run. "
    "The part that computes the gates from an instruction (r004) is allowed.",
    "Gates produced by neurons from an instruction; skip the closed neurons in code and time it.")
row("K4", "G", "G", "N", 1,
    "Work/sparse/splib.py: the task is a one-hot instruction read through a learned gate row (allowed), but 'a neuron that does not fire costs nothing' is a paper ledger ('honest' column counts a ReLU that is not gated off); numpy; the code still does all the arithmetic.",
    "Measure the saving in seconds; here that was not done.")

# sanity: every finding has a row
missing = [k for k in titles if k not in R]
if missing:
    print("MISSING", missing); sys.exit(1)

order_key = lambda k: (R[k][3], k)
rows = sorted(titles, key=order_key)
SEV = {1: "1 (headline result rests on a break)", 2: "2 (serious break or paper saving)", 3: "3 (needs the owner's ruling, or minor)", 4: "4 (meets the rule, or nothing to meet)"}
LET = {"Y": "met", "N": "BROKEN", "G": "grey", "?": "cannot tell"}
out = ["# 20261214 Audit of every finding against the rule of no outside hands", "",
       "Written by agent `nohands` on 14 December 2026 (UTC). The rule is section 0 of `wiki/Formal definitions.md`. "
       "Part 1 = when the network answers it does everything itself. Part 2 = every change while learning is made by a rule that is part of the system, with its compute counted. "
       "Part 3 = it runs as ordinary PyTorch-style code and any saving is measured in running code, not only counted on paper.", "",
       "Verdict words: **met**; **BROKEN**; **grey** (met in letter, depends on a ruling by the owner; see `handoff.md`, section 'grey areas'); **cannot tell**.", "",
       "How I checked: for each finding I read its entry in `wiki/Findings.md` and the opening description of its code, and searched that code (`scan.sh`, output `scan.txt`) for task look-ups, per-task tables, `silence=` arguments, 'silent costs nothing' ledgers and loops that present tasks. "
       "I did not step through every line of every experiment; the last column says how deep each row went. A fault I did not find is possible.", "",
       "Two facts hold for almost every shared-network row, so they are not repeated in each: (a) in every experiment that teaches tasks one after another, the program is told when a task starts and loops over tasks (grey area 1 in the handoff); "
       "(b) compute is a **ledger**: multiply-adds added up by a formula (training step = 3 x connections x questions, a test = connections x questions). No result before this audit timed a running program.", "",
       "| Finding | What it found (short) | Part 1: network answers by itself | Part 2: learning changes are rules | Part 3: ordinary framework, saving measured | Seriousness | Why | What would have to change | How deep I checked |",
       "|---|---|---|---|---|---|---|---|---|"]
for k in rows:
    p1, p2, p3, sev, why, ch, dep = R[k]
    t = titles[k]; t = (t[:110] + "...") if len(t) > 112 else t
    out.append(f"| {k} | {t} | {LET[p1]} | {LET[p2]} | {LET[p3]} | {SEV[sev]} | {why} | {ch} | {dep} |")
open(ROOT + "/swarm/agents/nohands/audit.md", "w").write("\n".join(out) + "\n")
cnt = {}
for k in R:
    for i, l in enumerate(R[k][:3]):
        cnt[(i + 1, l)] = cnt.get((i + 1, l), 0) + 1
print(len(titles), "findings;", sorted(cnt.items()))
json.dump({k: R[k][:4] for k in R}, open(ROOT + "/growing_networks/work/nohands/audit_rows.json", "w"))
