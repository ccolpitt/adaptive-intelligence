p="/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix/run_two_arm.py"
s=open(p).read()
s=s.replace('if arm in ("B", "C"):','cap_k = int(arm[1:]) * 1000 if arm.startswith("B") and len(arm) > 1 else 300000\nif arm[0] in ("B", "C"):')
s=s.replace('if arm == "B":','if arm[0] == "B":')
s=s.replace("target=0.98, max_questions=300000)","target=0.98, max_questions=cap_k)")
s=s.replace('(out / f"B-s{seed}.json")','(out / f"B-s{seed}.json")')
open(p,"w").write(s)
