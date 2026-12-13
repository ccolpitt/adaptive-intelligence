#!/bin/zsh
cd /local/home/cmcol/projects/adaptive-intelligence
add() { python3 swarm/ideas.py add --agent pointer --cost "$1" --text "$2"; }
add medium "Second layer of product neurons on B2: one layer of product neurons (degree two) did not learn the three-term bracket task up to 48 neurons; test whether two layers do, and whether the size beats adding's 20."
add medium "Let a growth rule find the shared score circuit: start from flat product neurons on the pointer task and add a rule that copies a neuron's weights to the other positions when it fits; the softmax group result had that sharing built in."
add small "Fix the growth trial in p003: 150-step loss fall per connection favours adding neurons; try loss fall per unit of compute after a longer trial, or always trying product first, and rerun on 10 seeds."
add small "A binary-coded pointer defeats product neurons (none up to 32 neurons at k=4 and 8) but the softmax group handles it; find the smallest block that turns a code into one-hot (a group of threshold neurons) and test whether product neurons then work."
