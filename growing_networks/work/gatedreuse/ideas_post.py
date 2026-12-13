import subprocess, sys
PY = "/local/home/cmcol/projects/adaptive-intelligence/.venv/bin/python"
ROOT = "/local/home/cmcol/projects/adaptive-intelligence"
I = [("small", "Price the compute, not the loss: a gate penalty in log-loss units cannot see that reading old answers saves fresh neurons. Put hard gates on the fresh neurons too and price them above old gates (experiment gr007). On the chain this reached about 0.4 of separate networks with nobody saying which tasks are nested."),
     ("medium", "Screening costs as much as solving on cheap tasks: a 60-step warm-up on 32 questions costs about as much as the whole fresh learning of a different-operations task. Make the screen adaptive (stop when the gates stop changing) or screen once per group of tasks instead of once per task."),
     ("medium", "Gate choice needs a held-back signal: on 32 questions 16 fresh neurons memorise them, so closing any single old gate costs only 0.003 to 0.03 log loss. Score the gates on questions the fresh neurons did not train on."),
     ("small", "A closed and locked gate never reopens; when every gate closed on a task that needed them the task stalled for 4000 steps. A cheap reopen test (correlation of the old neurons with the current residual) would replace the 150-step fallback.")]
for cost, text in I:
    r = subprocess.run([PY, "swarm/ideas.py", "add", "--agent", "gatedreuse", "--stream", "growing networks", "--source", "gatedreuse round nine", "--cost", cost, "--text", text], cwd=ROOT, capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip()[:200])
