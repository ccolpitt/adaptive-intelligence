p="/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix/run_multi.py"
s=open(p).read()
s=s.replace("gain[n] = 0.5 * gain[n] + 0.5 * (sc[n] - before) if gain[n] != 1.0 else sc[n] - before","gain[n] = (sc[n] - before) if n not in played else 0.5 * gain[n] + 0.5 * (sc[n] - before)\n            played.add(n)")
s=s.replace("        picks = []\n","        picks = []\n        played = set()\n")
open(p,"w").write(s)
