#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/nohands
S=200,201,202,203,204,205,206,207,208,209
for e in e2 e3 e1 e4; do ./t.sh nh_exp.py $e $S > run_$e.log 2>&1; done
echo done > run_all.done
