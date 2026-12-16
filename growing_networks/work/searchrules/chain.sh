#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/searchrules
MEM=1 bash pin.sh search.py 1200 > search_mem.out 2>&1
bash pin.sh ablate.py > ablate.out 2>&1
touch chain.done
