#!/bin/bash
# Mechanical scan of every agent folder for signs of outside hands. Output: scan.txt
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work
for d in */; do
  d=${d%/}
  [ "$d" = nohands ] && continue
  f=$(ls $d/*.py 2>/dev/null)
  [ -z "$f" ] && continue
  c() { grep -lE "$1" $f 2>/dev/null | wc -l; }
  echo "$d files=$(echo $f | wc -w) torch=$(c 'import torch|from torch') numpy=$(c 'import numpy') silence=$(c 'silence\s*=|silence\(') gate_table=$(c 'gate_table|task_gates|gates_for|open_gates|closed_gates|task_mask|mask_for|active_set|allowed') for_task_loop=$(c 'for .* in (tasks|ladder|TASKS|order|names)') schedule=$(c 'schedule|slipped|stale|replay|lesson') tune_per_task=$(c 'per.task|best_lr|lr_for|tuned') time_measured=$(c 'perf_counter|time\.time|process_time')"
done
