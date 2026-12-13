# Reading, squeeze (round eight). All from memory; none of the sources was opened in this session.

| Source | What it claims (as I remember it) | Checked? | What it suggests we try |
|---|---|---|---|
| Power et al. 2022, "Grokking: generalization beyond overfitting on small algorithmic datasets" | On modular addition a transformer reaches perfect training accuracy early and held-back accuracy rises to near 1 only after 10^3 to 10^5 more steps; weight decay (AdamW) speeds it up and the effect needs a large enough fraction of the table in training. | No | Train on past the first fit with decay (step 5, sq004). Our setting differs: one tanh layer, Adam with L2 on the first layer, a third held back from 100 sentences. |
| Krogh and Hertz 1991, "A simple weight decay can improve generalization" | A penalty on the sum of squared weights lowers the effect of noise and improves held-back error. | No | Weight decay as one of the ways of squeezing. |
| Han et al. 2015, "Learning both weights and connections for efficient neural networks"; Frankle and Carbin 2019 (lottery tickets) | Magnitude pruning with retraining removes most connections at equal accuracy; a small sub-network of a large one trains alone from its initial values. | No | Prune after training while training questions stay right (sq002). |
| Rissanen / minimum description length; Hinton and van Camp 1993 | A model that describes the data in fewer numbers generalises better. | No | The idea behind the round question: least work and least stored numbers as a bias towards rules. |
