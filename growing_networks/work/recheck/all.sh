#!/bin/bash
H=/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/recheck
R() { bash $H/run.sh $1 $(seq -s, $2 $3) >> $H/all.log 2>&1; }
R k1 13700 13709; R l4 13700 13709; R m2 13760 13779; R c2 13740 13759; R e1 13710 13739; R k3 13700 13709
touch $H/all.done
