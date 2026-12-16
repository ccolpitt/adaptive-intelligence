p="/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix/run_multi.py"
s=open(p).read()
s=s.replace("slipped = [n for n in NAMES if reached[n] and sc[n] < T - 0.02]","slipped = [n for n in NAMES if reached[n] and sc[n] < T - 0.02 and Ls[n].games < 20000]")
s=s.replace("open_ = [n for n in NAMES if sc[n] < T]","open_ = [n for n in NAMES if sc[n] < T and Ls[n].games < 20000]")
s=s.replace("            else:\n                break\n            L = Ls[n]","            else:\n                break  # all four reached T, or the rest have used their 20,000 games\n            L = Ls[n]")
open(p,"w").write(s)
