p="/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/gamesmix/run_multi.py"
s=open(p).read()
s=s.replace('    kind, T = mode[:-3], int(mode[-3:]) / 100.0\n    torch.manual_seed(seed)\n    net = MixNet()',
 '    wide = mode.endswith("w")\n    base = mode[:-1] if wide else mode\n    kind, T = base[:-3], int(base[-3:]) / 100.0\n    torch.manual_seed(seed)\n    net = MixNet(C=32, H=64) if wide else MixNet()')
open(p,"w").write(s)
