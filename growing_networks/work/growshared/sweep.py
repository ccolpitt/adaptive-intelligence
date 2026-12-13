"""sweep.py NAME  -- tuning only, seeds 600-603; appends one line per config to sweep_NAME.log"""
import sys, json, itertools, os
sys.dont_write_bytecode = True
import run
import os
SEEDS = [int(s) for s in os.environ.get("TUNE","600,601,602,603").split(",")]


def go(name, cfgs):
    for hp in cfgs:
        tag = "sw_" + name
        fam = os.environ.get('FAM','nested'); rows = run.main(tag, SEEDS, hp, fam, 4 if fam=='nested' else 16)             # rows file shared by name; keyed by seed only, so use a unique tag per config
        s = run.summarize(rows)
        print(json.dumps(hp), "right", s["right"], "ratio", round(s["ratio_med"], 2), (round(s["ratio_min"], 2), round(s["ratio_max"], 2)), "steps", s["steps"], "N", s["N"], flush=True)
        os.remove(run.os.path.dirname(os.path.abspath(run.__file__)) + f"/rows_{tag}.json")


if __name__ == "__main__":
    name = sys.argv[1]; cfgs = [json.loads(l) for l in open(sys.argv[2])]
    go(name, cfgs)
