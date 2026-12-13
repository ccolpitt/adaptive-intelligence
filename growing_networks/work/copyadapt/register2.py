import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
HP = '{"all": {"lr_copy": 0.01, "lr_fresh_copy": 0.01, "n0_copy": 16, "window_copy": 1}, "frozen": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}, "copy_allmerge": {"eps": 0.5}, "copy_related": {"frac": 0.5}, "copy_related_fc": {"frac": 0.5}, "copy_frozenrel": {"lr_copy": 0.03, "lr_fresh_copy": 0.03}}'
C = dict(agent="copyadapt", representation="as cp001", components={}, budget={"max_steps_per_stage": 4000, "core": "1"}, source="swarm/ROUND9.md; cp001", tasks=["B1", "B2", "B3", "B4"], seeds=list(range(300, 310)),
         script="growing_networks/work/copyadapt/crun.py", follows=["cp001-brackets-four-arms"],
         notes="Same ledger and seeds as cp001. related = copy only the neurons the most related old task relies on (most related = ridge probe of the new answers on the old task's neurons; relied on = switching the neuron off moves the old task's logits by at least half their typical size; the new head and fresh neurons read only that task's neurons); allmerge = copy all, train, give back to the original every copy whose weights moved less than 0.5 of their size (relative), if the task is still right after a repair of at most 100 steps; lastlayer = copy only the answer blocks of old tasks; lastnetr = copy the whole network the previous task used; _fc = fresh neurons read only the task's own inputs. Settings (frac 0.5, eps 0.5) chosen on tuning seeds 100-102.")
protocol.register(dict(C, id="cp004-copy-less",
    question="Can the memory and compute of the copy arm be cut by copying only the neurons the most related old task relies on, by giving back copies that barely changed, or by copying only the last layer, without losing the speed on B3?",
    hypothesis="Copying only the relied-on neurons (about a tenth of the old neurons) cuts compute to under half of copy-all and memory to under half, while B3 needs at most 1.5 times copy-all's steps; but compute stays above separate networks. Merging back halves memory but not compute.",
    prediction={"all": [{"measure": "ratio_sep", "arm": "copy_related", "is": "<", "than_arm": "copy_all", "times": 0.5},
                        {"measure": "memory_ratio", "arm": "copy_related", "is": "<", "than_arm": "copy_all", "times": 0.5},
                        {"measure": "b3_steps", "arm": "copy_related", "is": "<", "than_arm": "copy_all", "times": 1.5},
                        {"measure": "ratio_sep", "arm": "copy_related", "is": ">", "value": 1.0},
                        {"measure": "memory_ratio", "arm": "copy_allmerge", "is": "<", "than_arm": "copy_all", "times": 0.7},
                        {"measure": "all_right", "arm": "copy_related", "is": ">=", "value": 1.0, "stat": "min"}]},
    command="cd growing_networks/work/copyadapt && taskset -c 1 ../../../.venv/bin/python crun.py nested 4 300,...,309 s1,fresh_w,copy_related,copy_related_fc,copy_frozenrel,copy_lastlayer,copy_lastnetr less '" + HP + "'  (then report2.py)",
    arms={"copy_all": "cp001's copy_all", "copy_allmerge": "cp001's copy then merge back", "copy_related": "copy only relied-on neurons of the most related old task; new neurons and head read only that task's neurons",
          "copy_lastlayer": "copy only the old answer blocks", "copy_lastnetr": "copy the last task's whole network", "copy_frozenrel": "no copies: read only the related task's neurons (frozen)"}))
print("ok")
