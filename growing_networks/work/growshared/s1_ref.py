"""s1_ref.py: separate networks of FIXED size tuned per task (round eight's yardstick, copyadapt's cached settings, read only) on the bracket tasks, on seeds 700-709 and 800-809,
to put this round's numbers on the same scale as rounds six to nine. Writes rows_s1_nested.json."""
import sys, json, os
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import run
from crun import run_arm, UC
tasks = run.get_tasks("nested", 4); out = {}
for sd in list(range(700, 710)) + list(range(800, 810)):
    r = run_arm("s1", "nested", 4, tasks, sd, {}, {}); out[str(sd)] = dict(compute=r["compute"], all_ok=r["all_ok"])
json.dump(out, open(H + "/rows_s1_nested.json", "w")); print("done", len(out))
