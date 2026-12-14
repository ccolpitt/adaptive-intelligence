#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/nohands
./t.sh nh_exp.py e4 200,201,202,203,204,205,206,207,208,209 > run_e4.log 2>&1
echo done > nh_e4.done
