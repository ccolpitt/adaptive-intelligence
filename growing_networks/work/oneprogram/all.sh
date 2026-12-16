#!/bin/bash
H=/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/oneprogram
S() { seq -s, $1 $2; }
bash $H/run.sh brackets $(S 12400 12409)
bash $H/run.sh chain $(S 12420 12429)
bash $H/run.sh chain_shuffled $(S 12420 12429)
bash $H/run.sh ladder $(S 12410 12419)
touch $H/all.done
