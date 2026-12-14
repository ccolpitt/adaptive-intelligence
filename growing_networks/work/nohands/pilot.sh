#!/bin/bash
# pilot on tuning seeds (100, never reported): writes rows_*.json for seed 100 into a pilot folder copy
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/nohands
./t.sh nh_exp.py e3 100,101 > pilot_e3.log 2>&1
./t.sh nh_exp.py e2 100 > pilot_e2.log 2>&1
