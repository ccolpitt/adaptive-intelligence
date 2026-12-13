# binding, round eight handoff

**Answer to the question.** Partly yes. A network can find for itself which input the shape output should stop reading, and then name never-shown shape-colour pairs: with hard gates over the input (closed means exactly zero) the shape output closed the colour inputs by itself and named 83% of never-shown pairs fully right (control 3%); random recolouring of the shape path found it too (74%). Binding two never-shown pairs in one picture works only when both sides are separated, a locator that cannot see colour and a colour reader that cannot see shape (99.5% right, round seven 2%). In every case a person still chose what could be separated (a split of the input into brightness and two colour-difference planes, a recolouring, a one-pixel colour reader); what arose is which part the shape output stops using.

**What every number counts.** Unless stated, "both right" is the share of 1,000 fresh test pictures of one object whose shape-colour pair was never shown in training, with shape and colour both named right, mean of the stated number of runs (a run is one network trained from one seed; seeds are listed in each experiment), with the lowest and highest run in brackets. Chance for one property is 25% (4 shapes, 4 colours). Pictures are 20 by 20, three colour planes, noise; code `perception/binding.py` in the working copy `.worktrees/perception` (branch `swarm/perception`), experiments `exp_110` to `exp_118`, verdicts `experiments/record_round8_binding_verdicts.py`, raw rows `swarm/agents/binding/out/*/exp*.jsonl`, all tables `swarm/agents/binding/tables.md` (made by `summarise.py`). Cores 6 and 7 only.

## Step 1: pressures that might find the separation (exp-110, supported; exp-112 refuted; exp-117 supported)
4 shapes by 4 colours, the 4 diagonal pairs never shown, 2,000 training pictures, 1,200 steps. Same body for all arms. Four runs each.

| arm | what a person designed | what was found | both right, never shown | shape right | colour right | both right, trained pairs |
|---|---|---|---|---|---|---|
| A control, both outputs read the picture | nothing | uses colour as a hint | 0.2% | 0.2% | 100% | 99.9% |
| E shape output reads the colour-removed picture (round seven) | the whole separation | nothing | 88.5% (86 to 91) | 88.5% | 100% | 90.4% |
| S squeezed shape path (3 neurons, weight decay) | the squeeze | nothing | 2.5% | 2.5% | 99.7% | 100% |
| P adversary: shape hidden activity may not predict colour given the shape | the adversary | nothing | 9.2% (0 to 21) | 9.2% | 99.5% | 99.9% |
| R random recolouring of the picture the shape output sees (colour planes permuted, rescaled; shape label kept) | the augmentation (not tied to the four colours) | the shape output stops using colour as the deciding cue | 74.1% (57 to 83) | 87.8% | 86.3% | 100% |
| G soft gates over brightness and two colour-difference planes, cost on open gates | the three planes, the cost | nothing: all gates fell to 0.01 | 1.0% | 1.1% | 99.8% | 100% |
| H relative gates (exp-112), cost 0.05 / 0.20 | same | colour-difference gates fall to 0.02 to 0.04 | 1.7% / 3.5% | 1.7% / 3.6% | 99.9% | 99.7% / 99.6% |
| K hard gates (exp-117), cost 0.05 / 0.20 | same | the shape output closes colour-difference planes | **62.1% (40 to 84) / 82.8% (76 to 87)** | 62.4% / 83.0% | 99.5% / 99.8% | 89.0% / 88.0% |

Reading. Squeezing and the adversary did not work: the squeezed path still reads colour, and an adversary acting only on the shape output's first layer cannot remove colour that the shared body already mixed in. Soft gates cannot work as built: after a gate comes a convolution and batch normalisation, which scale a gate of 0.03 back to full size, so a small gate is not a closed one (exp-112 shows the gates closing to 0.03 with no gain). With gates that are exactly open or closed, the shape output closed the colour-difference planes and kept brightness in 5 of 8 runs (both planes closed in 3 of 4 runs at cost 0.20, 2 of 4 at cost 0.05); with one plane left open it scored 40 to 76%. The colour output kept all three planes open in every run but one. Recolouring found the separation too but cost the colour output (86% on never-shown pairs against 100%), because the colour output shares the body that learned to ignore colour for shape.

## Step 2: does the found separation look like the designed one? (exp-111, inconclusive)
Best of S, P, R, G in exp-110 was R. "Shape answer changes" is the share of shape answers that change when the picture's colours are changed at random.

| arm | shape answer changes when colour changed | shape right on coloured picture | shape right on grey picture |
|---|---|---|---|
| A control | 68.8% | 0.2% | 57.6% |
| E designed | 11.5% | 88.5% | 87.3% |
| R found | 9.0% | 87.8% | 73.2% |
For the hard gates K20 (exp-117) the shape output reads brightness only in 3 of 4 runs (grey accuracy 87 to 91%, equal to E). So R's shape output is as insensitive to colour as E's but still uses colour when colour is there (14.6-point gap against a predicted 10), while the gate arm reads the same input as the designed one. Input saliency per plane was equal across arms and told nothing.

## Step 3: how many pairs must be shown? (exp-114, supported)
Both right on never-shown pairs, 3 runs each. A control, E designed, R recolouring.

| table | pairs shown | A | E | R | E, trained pairs |
|---|---|---|---|---|---|
| 4 by 4 | 12 of 16 (exp-110) | 0.2% | 88.5% | 74.1% | 90.4% |
| 4 by 4 | 8 of 16 | 0.0% | 88.0% | 56.1% | 90.7% |
| 4 by 4 | 4 of 16 | 0.0% | 84.5% | 39.3% | 92.1% |
| 6 by 6 | 24 of 36 | 15.3% | 85.5% | 84.4% | 91.9% |
| 6 by 6 | 12 of 36 | 3.5% | 83.1% | 25.9% | 92.7% |
| 6 by 6 | 6 of 36 | 0.5% | 80.4% | 17.3% | 93.8% |
With the designed separation the number of pairs shown barely matters: 80% with 6 pairs of 36 (each shape and colour seen with one partner). The found separation by recolouring needs many pairs (84% at 24 of 36, 17% at 6 of 36). Hard gates were not run on the sweep (not enough time). The 6 by 6 world adds a diamond, a hollow square, magenta and cyan.

## Step 4: two objects, never-shown pairs (exp-113 inconclusive; exp-118 supported)
Question: the shape; answer: that object's colour; both objects never-shown pairs; chance 25%; 4 runs.

| arm | trained pairs | both objects never-shown pairs |
|---|---|---|
| exp-113 C control (round seven design) | 99.3% | 4.6% |
| E keys from colour-removed picture, values from the body | 94.7% | 62.3% (runs 8, 75, 91, 75) |
| R keys trained on recoloured pictures, values from the body | 93.6% | 3.1% |
| Q keys and values on recoloured pictures | 59.4% | 0.0% |
| exp-118 U values read per pixel, keys on the coloured picture | 99.3% | 44.2% (29 to 59) |
| V values per pixel, keys colour-removed (both separated by design) | 97.4% | **96.2%** (96 to 97) |
| W values per pixel, keys trained on recoloured pictures | 100% | **99.5%** (99 to 100) |
Separating the locator is not enough: the values read through the body still carry the shape around a position. When the colour is read from the pixels alone (a per-pixel network, so it cannot see shape) and the locator cannot use colour, binding of never-shown pairs works (round seven: 2%). The pixel-only colour reader is designed; the colour-blind locator was designed (V) or found by recolouring (W).

## Step 5: a third property, size (exp-116, supported)
32 triples (shape, colour, size small or large); the 8 with shape + colour + size divisible by 4 never shown; 3 runs. All three right on never-shown triples.

| arm | all three right | shape | colour | size | trained triples | body passes per picture | answer neurons |
|---|---|---|---|---|---|---|---|
| A control | 19.6% | 24.1% | 100% | 94.8% | 99.8% | 1 | 10 |
| E shape and size read the colour-removed picture | 85.1% | 86.0% | 100% | 95.6% | 85.7% | 2 | 10 |
| R recolouring | 92.3% | 94.9% | 97.4% | 100% | 100% | 2 | 10 |
| T one output per combination | 0.0% | 12.1% | 99.9% | 79.0% | 99.8% | 1 | 32 |
The method extends. The cost of the separation here was one extra body pass whatever the number of properties (shape and size share the colour-removed pass), and the answer layer grows with the sum of property sizes (10) not with the number of combinations (32); the one-output-per-combination arm answers nothing about never-shown triples. Caveat: size cannot be removed from the shape output by a view change like colour, so the size cue was not separated; only three properties were tried, so "grows with properties, not combinations" is shown for 2 to 3 properties, not further.

## Step 6: join to number (exp-115, inconclusive)
"How many objects of the asked colour?", 1 to 6 objects of 4 to 5 pixels, answer one number, 4 runs, 1,500 pictures. Exact right: colour reader in front of the counting reader J 100% on trained pairs and 100% on pictures with never-shown pairs; control X (counting reader on the picture, question joined by a hidden layer) 98.5% and 97.4%; commonest answer alone 39%. The join works, but the control does not fail here: counting objects of a colour does not need shape, so this task does not test binding. A question with both ("how many red triangles?") would.

## How sure I am
Sure that hard gates and designed separation name never-shown pairs on this picture family (runs 76 to 87% for K20, 86 to 91% for E), and that squeezing, the adversary and soft gates do not (4 runs each, all below 25% except one adversary run at 21%). Sure of the two-object result with both sides separated (96 to 100% in every one of 8 runs). Moderately sure of the hard-gate rate: K05 ranged 40 to 84%, one plane stayed open in 3 of 8 runs and then the shape output scored poorly. One check on an unseen seed (11705, outside the registered files): K20 80.7%, K05 39.2%, control 0.0%. Not sure the gates would find colour in a world where colour is not on its own input planes. Recolouring needs many pairs. All of this is one synthetic world, four to six shapes and colours, no clutter.

## One command that would most quickly show me wrong (about 4 minutes, one core, unused seed, writes to a new folder)
```
cd /local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 6 ../../.venv/bin/python experiments/exp_117_hard_gates.py run --out $KIROCREW_SCRATCH/chk117b --seeds 11706
```
It shows the gate claim wrong if K20 (hard gates, cost 0.20) is under 50% both right on never-shown pairs, or the control A is over 20%. (Run on seed 11705 already: A 0.0%, K05 39.2%, K20 80.7%.)

## Next
Gates over body channels instead of input planes (so the split is learned, not luma/chroma); hard gates in the pairs sweep; a pixel-only colour reader that arises under a receptive-field cost; "how many red triangles" with a pair held back. Ideas logged: i250 to i254.
