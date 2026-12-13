# Reading, `sparse`, round six

Nothing was fetched from outside the repository; the points below come from the project's own pages named in the brief and from general knowledge (from memory, not rechecked against the sources).

- **L1 penalty on activations (sparse coding, Olshausen and Field 1996; sparse autoencoders).** Claim: a penalty on the size of hidden activity produces few active units. From memory. Suggests: penalise mean absolute activity of ReLU units (arm c). Used.
- **ReLU gives exact zeros (Glorot, Bordes and Bengio 2011, "Deep sparse rectifier neural networks").** Claim: rectifier networks are sparse (about half the units are zero at initialisation, more with a penalty). From memory. Matches the 12.6% of the Connect Four champion and my arm b (about 48% firing with no penalty).
- **Hard gating and mixtures of experts (Shazeer et al. 2017, sparsely gated mixture of experts).** Claim: a gate that selects a few experts per input makes compute scale with the chosen experts, not the total. From memory. Suggests the per-task gate row of arm d and the gate penalty of arm e.
- **Lottery-ticket style pruning is not used here.**
