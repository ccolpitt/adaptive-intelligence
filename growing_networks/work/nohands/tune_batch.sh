#!/bin/bash
cd /local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/nohands
for sd in 100 101; do for hp in '{"prune":true,"prune_every":4,"reuse_open":false}' '{"prune":true,"prune_every":4,"reuse_open":false,"lr":0.1}'; do timeout 900 ./t.sh tune.py random 32 $sd "$hp"; timeout 300 ./t.sh tune.py brackets 4 $sd "$hp"; done; done > tune5.log 2>&1
