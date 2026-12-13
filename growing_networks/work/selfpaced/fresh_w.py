"""Runs growshared's fresh_w (separate networks grown from small with a warm-up, finding N4's yardstick) on the ladder for given seeds; rows go to my own folder."""
import sys, os
sys.dont_write_bytecode = True
G = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growshared"
sys.path.insert(0, G); os.chdir(G)
import final
seeds = [int(s) for s in sys.argv[1].split(",")]; out = sys.argv[2]
final.main("ladder", seeds, out, ["fresh_w"], 2)
