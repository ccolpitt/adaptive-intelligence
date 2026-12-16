# 20261216 notes, agent exposures (round twelve)
- 00:13 start. Code: growing_networks/work/exposures/{lib,tasks30,ex01_reproduce,ex02_levers,agg02,ex04_fewer_questions}.py
- Exposure = one showing of one question with its right answer to the learner's update rule (lib.py docstring).
- ex01 registered+run (reproduce): median ratio 1.0 but 12/30 tasks outside factor 1.5 (hard tasks noisy). The protocol judge gave "inconclusive" for the third part because that part had one value; real count 12 > 6 means that part failed.
- ex02 (levers, seeds 12010-14) running in background on core 0 (pid 1446877), resumable jsonl results/ex02.jsonl.
- Pilot used only for debugging: seed 12999 on same, n_less, count5, n_add (outside my seed range).
