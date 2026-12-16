# 20261213 What is already published: our main results set beside the literature (draft)

*Extended 16 December 2026 by the agent `sources` in round thirteen: topics 12 to 17, a block of new references, and additions to "Not checked". Details for each round-thirteen source are in `swarm/agents/sources/round13.md`.*

*Written 13 December 2026, evening UTC, by the agent `sources` in round eleven. Every reference below was opened in this session unless it is in the final list "Not checked". Sources were read on 13 December 2026 between about 23:20 and 00:30 UTC. Where a source was only partly read, the text says so.*

## What this document is for

The project owner asked whether "product neurons" exist in the literature, and said a multi-layer perceptron (a network of layers of neurons where each neuron adds up weighted inputs and applies a curve) was not thought to have multiply blocks. Before anything is shared, each main result is set beside published work so that we claim only what is ours and use the names the field uses.

**The short answer to the owner's question.** Yes. Neurons that multiply are published under several names: product units, sigma-pi units, quadratic neurons, gated linear units, multiplicative interactions, and attention (which multiplies one signal by another). A plain multi-layer perceptron has none, but this is a well-known extension. The original product-unit paper (Durbin and Rumelhart, 1989) is on the "not checked" list because the publisher refused access; a person should open it.

**How to read the verdicts.** Each topic ends with one of: *already known*; *known in another form*; *a small-scale confirmation of a known result*; *possibly new, with the nearest published work named*; *goes against published work*. I assumed a result was known until I had searched and failed to find it. I only read the abstract (and, for a few, the first part of the full text) of most sources; "possibly new" means "I did not find it in what I read", not "nobody has done it".

Terms used throughout: a *hidden neuron* sits between inputs and answer; *weight decay* is a small pull of every weight toward zero at each training step; *held-back questions* are questions kept out of training and used only for testing; *pruning* is deleting neurons or connections; *growing* is adding them.

---

## Topic 1. Adding a neuron when learning stalls, then removing what is not needed (findings C2, O2)

**What is known.** Growing networks one hidden unit at a time is old. *Cascade-correlation* (Fahlman and Lebiere, 1989) starts from a minimal network, adds hidden units one by one, freezes each unit's input weights once added, and lets the network choose its own size [Fahlman 1989]. Pruning is also old: *Optimal Brain Damage* removes weights ranked by second-derivative importance to trade size against error [LeCun 1989], and iterative prune-and-retrain is standard [Han 2015]. Methods that do both exist: NeST starts from a small seed, then alternates gradient-based growth with magnitude-based pruning of neurons and connections [Dai 2017]; Sparse Evolutionary Training and RigL drop and regrow connections at fixed sparsity [Mocanu 2018; Evci 2020]; newer growth rules add or split neurons by gradient information [Evci 2022; Wu 2021; Liu 2019; Radhakrishnan 2025]. A survey covers pruning and growth together [Hoefler 2021]. Gorban and Mirkes study "pruning coupled with learning" down to a minimal structure and note that the minimal structure is not unique [Gorban 2020].

**How our result relates: known in another form.** The policy "grow when stalled, then prune, ending small" is the grow-and-prune idea of NeST and of cascade-correlation plus pruning. The part I did not find in what I read is the check against a proven smallest network: on small true-or-false tasks, 360 of 360 runs ended at the smallest network found by exact search, and the list of which choices matter (line the new neuron up with the remaining error, add one at a time, keep a removal only if the network is right again after a little retraining). The "line up with the remaining error" step resembles how cascade-correlation trains candidate units, but I did not open the part of that paper that describes it, so I cannot say it is the same. The result is on tasks needing at most one hidden neuron, so it is a small-scale result.

**What we should call it.** "Constructive (growing) and destructive (pruning) training", or "grow-and-prune". Call the end point "the minimum-size network" and say it is checked against exact search only on tiny Boolean tasks.

**Read next.** [Fahlman 1989] with the survey by Kwok and Yeung (not checked); [Dai 2017]; [Gorban 2020].

---

## Topic 2. Small networks generalise, large ones memorise; long training after fitting helps slowly (findings M2, L1, M1)

**What is known.** "Grokking" is the finding that on small arithmetic tables a network first memorises its training answers, and only much later, sometimes after a hundred times more training, answers held-back questions; smaller training sets need more optimisation [Power 2022]. Weight decay is the main control: a theory of why a weight decay helps (it chooses the smallest weight vector that solves the problem) goes back to [Krogh 1992]; later work ties grokking to weight-norm and weight decay [Liu 2023 (Omnigrok); Liu 2022], to a competition between a memorising and a generalising circuit, the latter being more efficient per unit of weight [Varma 2023], and to three phases (memorise, form a circuit, clean up the memorising part) [Nanda 2023]. A controlled study finds weight decay to be the dominant setting, with a narrow useful range [Manir 2026]. How model size matters is described as a race between memorising and generalising timescales [Song 2026]. Against a simple "smaller is better": very large networks can fit random labels and still generalise on real data [Zhang 2017], and test error can fall again beyond the fit point ("double descent") [Belkin 2019].

**How our result relates: a small-scale confirmation of a known result.** That a network with room memorises (0.03 to 0.05 of held-back sums right for 20 hidden neurons) and a small one with weight decay answers far more (0.35 to 0.46) agrees with the weight-decay and capacity literature. That long training after fitting helped only slowly agrees with grokking. What is specific to us is the procedure (start from one neuron, add only when stalled, stop at the first size that fits) and the finding that squeezing an already-large network did nothing because it fits before any pressure acts. I did not find that procedure tested for grokking-type tasks in what I read; treat it as *possibly new as a procedure*, nearest work being [Dai 2017] and [Krogh 1992]. One caution: on sums our held-back accuracy (0.35 to 0.46) equals the score of the shortcut "a + b is the same as b + a" (0.38 to 0.46), so we have not shown that the arithmetic rule was found; the grokking papers reach full accuracy.

**What we should call it.** "Capacity control with weight decay", "constructive training with early stopping at the minimum size that fits"; link to "grokking" for the delayed rise.

**Read next.** [Power 2022]; [Varma 2023]; [Krogh 1992].

---

## Topic 3. Neurons that multiply; a group whose outputs add to one (findings K5, L2, N3)

**What is known.** Neurons that multiply inputs are called *sigma-pi units* (1986), *product units* (Durbin and Rumelhart 1989) and *pi-sigma networks* (not checked, see list). A *quadratic neuron* replaces the weighted sum by a second-order function of the inputs; it is shown to have more expressive power per neuron than an ordinary neuron [Fan 2017; Fan 2018], and the paper "One Neuron Saved Is One Neuron Earned" studies how many fewer neurons a quadratic network needs [Fan 2023]. A mix of ordinary and quadratic neurons can approximate a function with a polynomial number of neurons where either kind alone needs an exponential number [Liao 2022]. Polynomial networks (the output is a high-order polynomial of the input) stack products across layers [Chrysos 2020]. Gating multiplies one projection by another: gated linear units [Dauphin 2017; Shazeer 2020]. Attention is a multiplication of a softmax-weighted share by values [Vaswani 2017], and gated recurrent networks can implement it exactly [Zucchet 2023]. Learned arithmetic units: NALU gives gated add/multiply modules [Trask 2018]; the Neural Multiplication Unit learns to multiply subsets of a vector [Madsen 2020]. Searching over kinds of unit: activation-function search [Ramachandran 2017] and evolving whole algorithms from basic operations [Real 2020].

**How our result relates: known in another form.** "A neuron that multiplies two weighted sums halves the network on selection and arithmetic tasks" is a small-scale confirmation of the expressiveness results for quadratic and product neurons. "One layer multiplies two things, so three terms need two layers" is the degree of a polynomial (each layer of such neurons squares the degree). "A softmax group (shares that add to one) answers pairings never shown" is attention; ours was built by hand, as we say. "A growth rule offered four kinds of part chose the right one on two tasks" is, in what I read, nearest to [Liao 2022] and to searches over units [Ramachandran 2017]; I did not find a growth rule that chooses the kind of neuron by loss fall per unit of work, so that part is *possibly new*, on tiny tasks. The proposal to punish having many kinds of neuron I did not find stated elsewhere either, but I searched only briefly.

**What we should call it.** "Multiplicative units" or "quadratic neurons"; do not say "product neurons" as if we named them. Say "attention" or "softmax gating" for the softmax group.

**Read next.** [Fan 2017]; [Liao 2022]; Jayakumar et al. 2020 (not checked, opening it is a priority); [Madsen 2020].

---

## Topic 4. A learner that picks its own next task; going back only to tasks that slipped (findings K3, E1)

**What is known.** Choosing the next task by *learning progress* (how fast the learner is improving) has a long history: Kaplan and Oudeyer's hypothesis that interesting activities are those where prediction error is expected to fall [Kaplan 2007]; Graves et al. use learning-progress signals as bandit rewards to pick the next task [Graves 2017]; Teacher-Student Curriculum Learning trains the tasks "on which the student makes the fastest progress, i.e. where the slope of the learning curve is highest" and also picks tasks whose performance is getting worse, to deal with forgetting, and was tried on addition of decimal numbers [Matiisen 2017]; ALP-GMM does it with absolute learning progress [Portelas 2019]. Re-practising what is likely forgotten relates to prioritised replay [Schaul 2016] and to counting "forgetting events" [Toneva 2019]. Surveys: [Soviany 2022; Narvekar 2020; Hacohen 2019 on pacing].

**How our result relates: already known (K3), and known in another form (E1).** Matiisen et al. describe nearly our whole policy in one sentence: practise the task with the steepest learning curve, and revisit tasks that are getting worse. Our own finding K3 says most of the saving came from skipping tasks already learned, not from the progress signal (the progress rule was only 1% to 9% below "random among the not yet learned"), which fits. E1 (practise only a task that slipped, look every few steps, and pay for the looks) is a rehearsal schedule; I did not find a paper that counts the cost of the tests the way we do, so the compute accounting is a detail that may be useful but is not a new idea.

**What we should call it.** "Learning-progress-based automatic curriculum" and "rehearsal triggered by measured forgetting".

**Read next.** [Matiisen 2017]; [Graves 2017]; Bengio et al. 2009 (not checked).

---

## Topic 5. Teaching tasks one after another to one network (findings K1, N4, O1, L6, M6, M7)

**What is known.** The field calls this *continual* or *lifelong learning*; the main problem is *catastrophic forgetting*, where learning a new task wrecks old ones (McCloskey and Cohen 1989, not checked). Families of method: protect important weights [Kirkpatrick 2017; Zenke 2017]; keep a small store of old examples and rehearse them [Chaudhry 2019; Lopez-Paz 2017]; give each task its own parameters inside one network, by pruning and packing [Mallya 2018 (PackNet)], by learned masks [Mallya 2018 (Piggyback); Wortsman 2020], by hard attention masks [Serrà 2018]; or add capacity per task, with new neurons that read the frozen old ones [Rusu 2016], or expandable networks that grow and duplicate units [Yoon 2018]. Surveys and metrics, including *forward transfer* (how much old tasks help a new one) and *backward transfer* [Lopez-Paz 2017; Díaz-Rodríguez 2018; De Lange 2021; Parisi 2019; van de Ven 2019; Wang 2023]. On cost: multi-task work notes that one shared network can save computation but may lose accuracy unless the right tasks are grouped [Standley 2020].

**How our result relates: known in another form, with one possible new part.** "Fresh, protected neurons keep unrelated tasks at about the cost of separate networks" is parameter isolation: PackNet, Piggyback and progressive networks. "Reading old answers is very cheap when each task builds on the one before" is what progressive networks do with their lateral connections, which the authors report as transfer. "Open weights shorten training for nested tasks but old tasks slip and the repair bill grows" is the forgetting–plasticity trade-off. What I did not find is our comparison: the *learning compute* of one shared network, counted in multiplications and additions including tests and practice, divided by that of separate networks that were given every trick (grown from small, warm-up); and the finding, corrected three times in our own record, that the shared network wins only for nested tasks. Papers I read compare accuracy and memory, not that cost ratio. So this is *possibly new as a measurement*, small scale, and our history of corrections is itself worth stating.

**What we should call it.** "Continual learning", "parameter isolation", "rehearsal (or replay)", "forward transfer". Our "lessons" are rehearsal; "slipped" is forgetting; "open weights" is plain sequential fine-tuning with rehearsal; "freezing" is weight protection.

**Read next.** [Rusu 2016]; [Mallya 2018 PackNet]; [Lopez-Paz 2017].

---

## Topic 6. A quick test of whether a new task should share existing neurons (findings O1, M6)

**What is known.** *Transferability estimation* scores how well a trained source model suits a new target task without training. LEEP needs only one pass of the target data through the source classifier [Nguyen 2020]. Task2Vec embeds a task from a probe network's Fisher information [Achille 2019]; Taskonomy builds a map of which vision tasks transfer to which [Zamir 2018]; representation-similarity analysis gives a cheaper taxonomy [Dwivedi 2019]. In multi-task learning, deciding which tasks to train together is studied directly: by measuring cooperation and competition [Standley 2020], or by training all tasks together once and measuring how one task's gradient affects another's loss [Fifty 2021]; gradient conflict is treated in [Yu 2020]. Surveys: [Ruder 2017; Zhang and Yang 2022].

**How our result relates: known in another form.** Our test (answer 32 of the new task's questions once inside each existing group of neurons, no training, join the group if the loss is already low) is a close relative of LEEP, which also works from a single untrained pass. What may be different is its use as a join-or-start-fresh switch inside a growing network and its roughly zero cost. I did not find that exact use; treat as *possibly new combination*, tested on tiny tasks (bracket tasks, a task ladder).

**What we should call it.** "A transferability score" or "a no-training reuse test"; "task grouping" for the decision.

**Read next.** [Nguyen 2020]; [Fifty 2021]; [Standley 2020].

---

## Topic 7. Held-back tasks from a structured instruction; learned gates; held-back combinations (findings J6, M5, L3)

**What is known.** *Zero-data* (now *zero-shot*) learning is solving tasks for which no training data exist, given only a description of the task [Larochelle 2008]; see [Xian 2019] for an evaluation. Language models do this from written instructions [Brown 2020; Wei 2022]. Networks assembled from reusable parts that follow the structure of a question or a task sketch are in [Andreas 2016; Andreas 2017]; conditioning a network's features on an input signal by multiplication is FiLM [Perez 2018], and a network can generate another's weights [Ha 2016]. *Compositional generalisation* (answering new combinations of known parts) is known to be weak for ordinary networks when combinations differ much from training [Lake 2018] and is analysed in [Hupkes 2020]. A cost on open gates that drive weights or inputs to exactly zero is the $L_0$ hard-concrete method [Louizos 2018], building on the concrete / Gumbel-softmax relaxations [Maddison 2017; Jang 2017]; learned binary masks over a network are used for tasks [Mallya 2018 Piggyback; Wortsman 2020] and to find functional modules [Csordás 2021]. Ignoring a spurious input such as colour is the *shortcut learning* problem [Geirhos 2020] and the aim of invariant risk minimisation [Arjovsky 2019].

**How our result relates: known in another form.** A network answering held-back tasks from an instruction built of shared parts is zero-data learning; the finding that it could not learn the instruction itself, and that writing a number as one signed number beat six on-off neurons, is a detail about input encoding. M5 (a hard gate with a cost on open gates found which inputs the shape output should ignore) is, in mechanism, $L_0$ regularisation with hard-concrete gates, applied to input planes; the gate that stays closed for colour is the same idea as invariance to a spurious feature. What I did not find is our specific demonstration (naming never-shown shape-and-colour pairs, 83% to 87% right). It is a *small-scale confirmation* with a standard mechanism. I did not open a paper on attribute-object composition benchmarks, which is where the closest prior results will be.

**What we should call it.** "Zero-shot task generalisation from a task description", "compositional generalisation", "L0 gating" or "learned hard masks", and "removing a shortcut feature".

**Read next.** [Louizos 2018]; [Lake 2018]; [Larochelle 2008].

---

## Topic 8. Transfer between board games (finding O3)

**What is known.** Transfer between games has been studied since at least value-function transfer using game-tree lookahead features, which sped up learning in different games [Banerjee 2007]. Fully convolutional policy-value networks, whose weights do not depend on board size, were used for zero-shot and fine-tuned transfer between game variants and distinct games on the Ludii library [Soemers 2021]. One network can play many games or tasks [Silver 2017 (one algorithm for chess and shogi); Reed 2022 (Gato)], and self-play training can be made much cheaper by design [Wu 2019]. The reinforcement-learning transfer survey by Taylor and Stone is not checked.

**How our result relates: known in another form; the "winning rule" statement is possibly new in detail.** Transfer between board sizes and between variants is established, and our use of a network whose weights do not depend on board size matches [Soemers 2021]. Our observation, that transfer to a game requiring four in a row from a game requiring three is absent while the same win rule on another board or placement rule transfers (second game learned in about a tenth of the games), is a specific, controlled statement (with a control that trains as long on random winners) that I did not find in the abstracts I read. It is on tiny games with six runs per arm.

**What we should call it.** "Transfer across game variants" and "zero-shot transfer"; say "when the win condition is shared".

**Read next.** [Soemers 2021]; [Banerjee 2007].

---

## Topic 9. A learned model of a small world (finding N5)

**What is known.** *Model-based reinforcement learning* learns a model of how the world responds and plans inside it. It is known to need far fewer real interactions than model-free methods, often at a much higher computing cost for planning [Moerland 2023]. Examples: World Models [Ha 2018], PETS ("a handful of trials") [Chua 2018], PlaNet [Hafner 2019], Dreamer [Hafner 2020], SimPLe [Kaiser 2020], MBPO [Janner 2019], MuZero [Schrittwieser 2020], EfficientZero [Ye 2021].

**How our result relates: already known.** "About twenty times fewer real attempts when planning in a learned model, and a large increase in arithmetic" is the central finding of the field. Our comparison is against a table-based trial-and-error learner in a world with 16 positions, which is a weak baseline, so the twentyfold figure does not compare with published factors. What may be of interest is that the predictor was grown from one neuron (3, 7 and 10.5 hidden neurons) and held exactly right on what it was taught, and the finding that giving the answer as a number rather than one output per value helped on unseen situations (about 70% against 8%); the latter I did not find stated for dynamics models.

**What we should call it.** "Model-based reinforcement learning", "planning in a learned dynamics model", "sample efficiency" (attempts in the real world).

**Read next.** [Moerland 2023]; [Chua 2018]; [Schrittwieser 2020].

---

## Topic 10. Digit symbols' vectors in order of value; next-symbol prediction on arithmetic (findings K2, M1)

**What is known.** Standard word vectors already encode number magnitude: word2vec and GloVe accurately encode magnitude for numbers up to 1,000 [Wallace 2019], so learned embeddings ordered by value are a known outcome (for word vectors in general: [Mikolov 2013]). Studies of how trained models add: modular-addition networks use Fourier features and rotations on a circle [Nanda 2023; Zhong 2023; Chughtai 2023]; large language models use Fourier features, a "helix" of number representations, or digit-wise circular representations in base 10 [Zhou 2024; Kantamneni 2025; Levy 2024]. Small transformers learn arithmetic as next-token prediction and are sensitive to the way numbers are written [Lee 2023; Nogueira 2021; Saxton 2019]. For reading a sequence with a short window of recent symbols and a learned vector per symbol, the neural probabilistic language model used a window of previous words and learned word vectors, and it generalised because similar words get nearby vectors [Bengio 2003]; Elman's recurrent networks (not checked) are the memory-in-hidden-neurons alternative.

**How our result relates: known in another form.** Vectors lining up in value order for "less" (0.97) and "add" (0.81) and not for "equal" (about 0) is a small-scale confirmation that representations take the structure the task needs. The task-by-task contrast (order appears only where the task needs order) I did not find stated, and it should be read with the fact that digit-wise and circular structure, not a straight line, is what larger models are reported to use [Levy 2024; Zhou 2024]. The window-versus-hidden-memory result (a 4-symbol window costs 1.00 to 1.14 times a fixed layout; hidden memory 5 to 7 times) matches the fixed-window language model of [Bengio 2003] and is a small cost comparison.

**What we should call it.** "Number embeddings", "numeracy", "a fixed context window" against "recurrent memory".

**Read next.** [Wallace 2019]; [Nanda 2023]; [Bengio 2003].

---

## Topic 11. No outside hands; a mixture of experts that arises without design (finding L5)

**What is known.** A *mixture of experts* is a set of sub-networks with a gate that picks or weights them for each input; it was introduced by Jacobs, Jordan, Nowlan and Hinton in 1991 (not checked; the history is from [Wikipedia]). The gate is itself a trained part of the network, so nothing reaches in from outside at use time. Large sparse versions activate a few experts per input [Shazeer 2017; Lepikhin 2021; Fedus 2022; Zhou 2022; Dai 2024]; deep mixtures [Eigen 2013]; and conditional computation more generally [Bengio 2013; Davis 2013; Bengio 2015]. Modules learned end to end [Kirsch 2018; Rosenbaum 2018; Goyal 2021] and the survey [Pfeiffer 2023]. Mixtures that arise without being designed are reported: most inputs activate only a small share of a transformer's feed-forward neurons [Li 2023 (Lazy neuron), 3% to 6% non-zero], and the feed-forward layers can be converted into mixtures of experts, using 10% to 30% of the parameters with over 95% of the quality [Zhang 2022 (MoEfication)]; modular structure emerges early in pre-training [Zhang 2023; Qiu 2024]; ReLU sparsity is exploited for faster inference [Mirzadeh 2023; Liu 2023 (Deja Vu)]. Against: ordinary networks often fail to reuse submodules [Csordás 2021].

**How our result relates: known in another form; our "negative" finding is consistent with Csordás.** A task switching off 96% of a shared network, with tasks then grouping by skill, matches the emergent-sparsity and modularity reports. Our finding that each task still keeps as many neurons as it would need alone (so compute per question stayed at 1.2 times separate networks) is consistent with [Csordás 2021]. Where the literature differs is scale: all the emergence reports are in large pre-trained language models, not tiny task ladders. The owner's rule ("nothing reaches into the network from outside, though a neuron may inhibit another") is how a learned router already works, but large mixtures usually add outside training pressure, such as load-balancing losses, to make experts specialise (see the history in [Wikipedia]); that makes the owner's aim of an expert split arising by itself *possibly new at small scale*, and so far not achieved by us.

**What we should call it.** "Conditional computation", "activation sparsity", "emergent modularity", "learned routing".

**Read next.** [Zhang 2022]; [Csordás 2021]; [Kirsch 2018].


---

## Topic 12. Simple first, then complex; whether the order of teaching helps (findings Q1, Q8, B1, O3, P7; convictions 2 and 5)

*Added 16 December 2026, about 02:25 UTC, round thirteen. References marked (r13) are in the list "Added in round thirteen".*

**What is known.** The idea is *curriculum learning*: show easier examples or tasks first [Bengio 2009 (r13); Soviany 2022; Narvekar 2020]. Early support came from a recurrent network that learned sentences with embedded clauses only when it started with simple sentences or limited memory ("starting small") [Elman 1993 (r13)], and was then contradicted for a more natural language, where simplified input or limited memory delayed learning [Rohde and Plaut 1999 (r13)]. For programs and adding, a "naive" order from simplest to hardest sometimes did worse than no curriculum, while a *combined* order in which every case comes from either the naive order or a mix of all difficulties always did at least as well as no curriculum, reaching 99% on adding two 9-digit numbers [Zaremba and Sutskever 2014 (r13)]. Across thousands of orderings on image benchmarks, curricula had marginal benefit and random orderings matched them, except under a short time budget or noisy labels [Wu, Dyer and Neyshabur 2020 (r13)]. For ordered skills, training a prerequisite skill first let a later skill be learned with less data [Chen et al. 2023, Skill-it (r13), abstract only]. A 2026 preprint reports that sorting data by difficulty can block the sudden late generalisation called grokking, and that replaying examples from the whole training set restores it [Kotte 2026 (r13), abstract only]. Humans trained on one task at a time did better afterwards when they already represented the stimuli in an organised way; plain networks did worse under that order [Flesch et al. 2018 (r13)].

**How our results relate: known in another form.** Q1 (teaching the simpler task first helped on about one link in five of 51, raised exposures on one in three, and helped where the complex task is the simple task with more items) is what these papers predict: the effect appears when the later task uses the earlier one and is absent or negative otherwise. Q8 (true parts of four in a row cut the games needed about fifteen times, but the parts cost more than they saved) is the accounting of the cost of a curriculum that Narvekar et al. already treat as part of the cost. Finding B1 (a task read off what the network already has is learned about twenty times faster) is the case where the later task reuses an earlier answer, which is the best-supported case. What is ours is the measured table of 51 links with a control, and the "informs" test with an unrelated true task as control; I did not find that control in the papers I read, but I read only abstracts of most.

**What we should call it.** "Curriculum learning", "prerequisite skills", "forward transfer", "replay of the whole training set".

**Read next.** [Zaremba and Sutskever 2014]; [Wu 2020]; [Chen 2023].

---

## Topic 13. World models and emergent embeddings (findings K2, N5, Q7; conviction 3)

*Added 16 December 2026, about 02:26 UTC, round thirteen.*

**What is known.** A *world model* learns what happens next in an environment. A vision model and a memory model trained without rewards can feed a controller of 867 parameters that is found by an evolution strategy, and the agent can be trained inside the model's own predictions [Ha and Schmidhuber 2018]. Dreamer learns behaviour only from sequences imagined in a compact learned state [Hafner 2020; Hafner 2021; Hafner 2023 (r13)], and its third version uses a signed-log transform of targets and categorical outputs so that one setting works on more than 150 tasks. Embeddings that emerge from prediction carry structure: word vectors [Mikolov 2013], a board state inside a network trained only to predict legal Othello moves [Li et al. 2023 (r13)], linear readouts of board state, space and time [Nanda, Lee and Wattenberg 2023; Gurnee and Tegmark 2023 (r13)], grid-like units in recurrent networks that track position [Cueva and Wei 2018 (r13)], and Fourier features for modular addition [Nanda 2023; Zhong 2023]. The *Platonic representation* hypothesis argues that large networks converge on a shared model of the world [Huh et al. 2024 (r13)]. Against: generative models that pass the usual probes can have incoherent implied world models that fail on slightly changed tasks [Vafa et al. 2024 (r13)]; the same data can yield different internal algorithms [Zhong 2023]; single neurons stand for several features in superposition [Elhage et al. 2022 (r13)]. In brains: grid-like codes for non-spatial concepts [Constantinescu et al. 2016 (r13), search excerpt]; a model that keeps structure and remaps sensory content [Whittington et al. 2020 (r13)]. *A Thousand Brains*: the proposal that every cortical column learns complete object models in reference frames made of grid-cell-like locations [Hawkins et al. 2019 (r13)] is argued; a simulation shows hundreds of objects learned by moving a sensor [Lewis et al. 2019 (r13)]; the Monty system is an early implementation [Leadholm et al. 2024 (r13)] and I found no head-to-head result against deep networks. In networks, first learning an embedding with an unsupervised generative model reduced forgetting under one-task-at-a-time training [Flesch et al. 2018 (r13)].

**How our results relate.** K2 (digit vectors in order of value) is a small-scale confirmation of known emergent structure; it is one sign, not a world model, by Vafa's standard. N5 is model-based reinforcement learning at small scale (topic 9). Q7 (networks holding a hand-picked true quantity did not help later tasks more) is not a test of an emergent embedding space, and I found no published small-network test of one either: **possibly new as a gap**, not as a result. I found no published method for growing an embedding space as tasks are added (about four searches).

**What we should call it.** "Learned world model", "latent space", "linear representation", "probing", "superposition".

**Read next.** [Ha and Schmidhuber 2018]; [Flesch 2018]; [Vafa 2024].

---

## Topic 14. Second-order training of small networks (finding Q5)

*Added 16 December 2026, about 02:27 UTC, round thirteen.*

**What is known.** The Marquardt algorithm (Levenberg-Marquardt) was put into backpropagation in 1994 and reported much more efficient than conjugate gradient or a variable learning rate for networks with no more than a few hundred weights [Hagan and Menhaj 1994 (r13), abstract seen in a search excerpt]. For large networks the cost of curvature forces approximations: a Hessian-free method [Martens 2010 (r13)], Kronecker-factored curvature [Martens and Grosse 2015 (r13)], Shampoo and its scalable form [Gupta 2018; Anil 2020 (r13)], SOAP [Vyas 2024 (r13)]; a 2026 preprint says Levenberg-Marquardt beats Adam on small networks and is blocked on large ones by Jacobian cost [Wang et al. 2026 (r13)]. Different optimisers reach different solutions with equal training loss [Wilson et al. 2017 (r13)], and large-batch training tends toward sharper minima that generalise worse [Keskar et al. 2017 (r13)]. For Boolean functions, the function learned on unseen inputs is the one with least high-order content [Abbe et al. 2023 (r13)].

**How our result relates: known in another form.** Q5 (tens of showings of each question on 30 of 30 tasks, but no better held-back accuracy) is what these papers predict for a fast second-order method on a small network. The *hypothesis*, not a finding, that Levenberg-Marquardt works on the whole training set at each step and so lands in a minimum that fits shown questions but not held-back ones is cheap to test with Q5's held-back arms. Keep the split between "showings of each question" and "different questions shown" with held-back accuracy: I did not find it in the papers I read.

**What we should call it.** "Levenberg-Marquardt (Gauss-Newton with damping)", "second-order optimiser", "full-batch training".

**Read next.** [Hagan and Menhaj 1994]; [Wilson 2017]; [Abbe 2023].

---

## Topic 15. Showing learned tasks again at growing intervals (finding Q2)

*Added 16 December 2026, about 02:28 UTC, round thirteen.*

**What is known.** People remember more with spaced practice, and best when gaps grow (the lag effect) [Settles and Meeder 2016 (r13); Murre and Dros 2015 (r13)]. A "half-life regression" model of how long an item stays in memory cut prediction error by more than 45% on Duolingo data and raised daily engagement 12% in a live test [Settles and Meeder 2016]. Scheduling training *instances* with growing intervals used 34% to 50% of the data per epoch and was 2.9 to 4.8 times faster than standard training [Amiri et al. 2017 (r13)]. Replaying stored experience reduces forgetting, even without task labels [Rolnick et al. 2019; Buzzega et al. 2020 (r13)]; replaying a generative model or learned representations does so when data are not kept [Shin et al. 2017; van de Ven and Tolias 2019]. The brain account is complementary learning systems: a fast store reinstates memories so that the slow store learns them interleaved with others [McClelland, McNaughton and O'Reilly 1995 (r13)]. Two 2026 preprints do forgetting-curve and recall-probe scheduling for networks [Kline; Bamnodkar (r13), abstracts only].

**How our result relates: known in another form.** Q2 (slips cut from 88 to about 20 by showing tasks every 25 steps, with most of the effect from spacing the showings out) is the spacing and lag effects at the level of tasks in one shared network. The part I did not find in published work is charging for the tests that decide when to show a task again.

**What we should call it.** "Spaced repetition", "expanding rehearsal", "replay".

**Read next.** [Settles and Meeder 2016]; [Amiri 2017]; [McClelland 1995].

---

## Topic 16. A network that chooses the form of its answer (finding Q4)

*Added 16 December 2026, about 02:29 UTC, round thirteen.*

**What is known.** In continual learning it matters whether the task identity is given or must be inferred at test time; when inferred, regularisation methods fail and replay seems needed [van de Ven and Tolias 2019]. Distributed output codes, including error-correcting codes, are a published alternative to one output per class [Dietterich and Bakiri 1995 (r13)]; ordered categories have a neural method of their own [Cheng 2007 (r13)]; classification-style outputs scale better than regression for deep value learning [Farebrother et al. 2024 (r13)]; DreamerV3 reads numbers through a signed-log transform and categories.

**How our result relates: known in another form, with one possibly new part.** Choosing a channel by inferred task is head selection under inferred task identity. The part I did not find is a network that chooses among *meanings* of output, with an evaluator that holds only the set of acceptable forms.

**What we should call it.** "Head selection", "output code", "ordinal output".

**Read next.** [van de Ven and Tolias 2019]; [Dietterich and Bakiri 1995].

---

## Topic 17. Searching for the rules of learning (the owner's decision of 16 December)

*Added 16 December 2026, about 02:30 UTC, round thirteen.*

**What is known.** Optimisers can be learned [Andrychowicz et al. 2016 (r13); Metz et al. 2022 (r13)]; whole update rules can be discovered [Oh et al. 2020 (r13)]; losses evolved [Houthooft et al. 2018 (r13)]; plasticity rules searched [Najarro and Risi 2020; Miconi et al. 2018 (r13)]; learning algorithms evolved from basic operations [Real et al. 2020]; a weight-sharing network of tiny units can express backpropagation and new rules [Kirsch and Schmidhuber 2020 (r13)]; a learned optimiser reduced plasticity loss in reinforcement learning [Goldie et al. 2024 (r13)]. Loss of plasticity in continual learning is real and eased by weight decay and by re-initialising a small share of the least-used units [Dohare et al. 2023 (r13)].

**How our plan relates.** A search over rules fits this line of work. The abstracts I read agree on one condition: the rule is good on the tasks it was searched on, so it must be checked on tasks held out of the search.

**What we should call it.** "Learned optimiser", "meta-learning of update rules", "neuroevolution of plasticity".

**Read next.** [Metz 2022]; [Oh 2020]; [Real 2020].

---

## References (all opened in this session)

"Opened" means the abstract page, the arXiv record with abstract, or a publisher abstract page was read in full on 13 December 2026. Only those marked "(partly)" were read in less than that. arXiv links open the abstract; the version that appeared in a journal or conference is named where the record said so. For [Fahlman 1989], [LeCun 1989] and [Krogh 1992] the proceedings page showed the abstract but not the author names; the names are from the standard citation.

**Growing and pruning (topic 1)**
- [Fahlman 1989] S. E. Fahlman, C. Lebiere. The Cascade-Correlation Learning Architecture. NIPS 1989 (Advances in Neural Information Processing Systems 2). https://proceedings.neurips.cc/paper/1989/hash/69adc1e107f7f7d035d7baf04342e1ca-Abstract.html
- [LeCun 1989] Y. LeCun, J. S. Denker, S. A. Solla. Optimal Brain Damage. NIPS 1989. https://proceedings.neurips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Abstract.html
- [Han 2015] S. Han, J. Pool, J. Tran, W. J. Dally. Learning both Weights and Connections for Efficient Neural Networks. arXiv:1506.02626. https://arxiv.org/abs/1506.02626
- [Dai 2017] X. Dai, H. Yin, N. K. Jha. NeST: A Neural Network Synthesis Tool Based on a Grow-and-Prune Paradigm. arXiv:1711.02017. https://arxiv.org/abs/1711.02017
- [Mocanu 2018] D. C. Mocanu, E. Mocanu, P. Stone, P. H. Nguyen, M. Gibescu, A. Liotta. Scalable Training of Artificial Neural Networks with Adaptive Sparse Connectivity inspired by Network Science. Nature Communications 2018. https://arxiv.org/abs/1707.04780
- [Evci 2020] U. Evci, T. Gale, J. Menick, P. S. Castro, E. Elsen. Rigging the Lottery: Making All Tickets Winners. ICML 2020. https://arxiv.org/abs/1911.11134
- [Evci 2022] U. Evci, B. van Merriënboer, T. Unterthiner, M. Vladymyrov, F. Pedregosa. GradMax: Growing Neural Networks using Gradient Information. ICLR 2022. https://arxiv.org/abs/2201.05125
- [Wu 2021] L. Wu, B. Liu, P. Stone, Q. Liu. Firefly Neural Architecture Descent: a General Approach for Growing Neural Networks. arXiv:2102.08574. https://arxiv.org/abs/2102.08574
- [Liu 2019] Q. Liu, L. Wu, D. Wang. Splitting Steepest Descent for Growing Neural Architectures. arXiv:1910.02366. https://arxiv.org/abs/1910.02366
- [Radhakrishnan 2025] A. Radhakrishnan, J. F. Lindner, S. T. Miller, S. Sinha, W. L. Ditto. Growing Neural Networks: Dynamic Evolution through Gradient Descent. Proc. Royal Society A 481 (2025). https://arxiv.org/abs/2501.18012 (abstract only)
- [Hoefler 2021] T. Hoefler, D. Alistarh, T. Ben-Nun, N. Dryden, A. Peste. Sparsity in Deep Learning: Pruning and growth for efficient inference and training in neural networks. arXiv:2102.00554. https://arxiv.org/abs/2102.00554
- [Gorban 2020] A. N. Gorban, E. M. Mirkes. Pruning coupled with learning, ensembles of minimal neural networks, and future of XAI. arXiv:2005.06284. https://arxiv.org/abs/2005.06284

**Small networks, grokking, weight decay (topic 2)**
- [Power 2022] A. Power, Y. Burda, H. Edwards, I. Babuschkin, V. Misra. Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets. arXiv:2201.02177. https://arxiv.org/abs/2201.02177 (abstract and first section)
- [Krogh 1992] A. Krogh, J. A. Hertz. A Simple Weight Decay Can Improve Generalization. NIPS 1991. https://proceedings.neurips.cc/paper/1991/hash/8eefcfdf5990e441f0fb6f3fad709e21-Abstract.html
- [Liu 2023 (Omnigrok)] Z. Liu, E. J. Michaud, M. Tegmark. Omnigrok: Grokking Beyond Algorithmic Data. ICLR 2023. https://arxiv.org/abs/2210.01117
- [Liu 2022] Z. Liu, O. Kitouni, N. Nolte, E. J. Michaud, M. Tegmark, M. Williams. Towards Understanding Grokking: An Effective Theory of Representation Learning. arXiv:2205.10343. https://arxiv.org/abs/2205.10343
- [Varma 2023] V. Varma, R. Shah, Z. Kenton, J. Kramár, R. Kumar. Explaining grokking through circuit efficiency. arXiv:2309.02390. https://arxiv.org/abs/2309.02390
- [Nanda 2023] N. Nanda, L. Chan, T. Lieberum, J. Smith, J. Steinhardt. Progress measures for grokking via mechanistic interpretability. ICLR 2023. https://arxiv.org/abs/2301.05217
- [Manir 2026] S. B. Manir, A. P. Rupa. A Systematic Empirical Study of Grokking: Depth, Architecture, Activation, and Regularization. arXiv:2603.25009 (2026). https://arxiv.org/abs/2603.25009
- [Song 2026] Y. Song, H. Ye. How Large Must a Model Be to Grok? A competition between memorisation and generalisation timescales. NeurIPS 2026 (arXiv:2605.09724). https://arxiv.org/abs/2605.09724
- [Zhang 2017] C. Zhang, S. Bengio, M. Hardt, B. Recht, O. Vinyals. Understanding deep learning requires rethinking generalization. ICLR 2017. https://arxiv.org/abs/1611.03530
- [Belkin 2019] M. Belkin, D. Hsu, S. Ma, S. Mandal. Reconciling modern machine learning practice and the bias-variance trade-off. PNAS 2019. https://arxiv.org/abs/1812.11118
- [Chughtai 2023] B. Chughtai, L. Chan, N. Nanda. A Toy Model of Universality: Reverse Engineering How Networks Learn Group Operations. ICML 2023. https://arxiv.org/abs/2302.03025

**Multiplying units (topic 3)**
- [Fan 2017] F. Fan, W. Cong, G. Wang. A New Type of Neurons for Machine Learning. arXiv:1704.08362. https://arxiv.org/abs/1704.08362
- [Fan 2018] F. Fan, J. Xiong, G. Wang. Universal Approximation with Quadratic Deep Networks. arXiv:1808.00098. https://arxiv.org/abs/1808.00098
- [Fan 2023] F.-L. Fan, H.-C. Dong, Z. Wu, L. Ruan, T. Zeng, Y. Cui et al. One Neuron Saved Is One Neuron Earned: On Parametric Efficiency of Quadratic Networks. arXiv:2303.06316. https://arxiv.org/abs/2303.06316
- [Liao 2022] J.-X. Liao, B.-J. Hou, H.-C. Dong, H. Zhang, X. Zhang, J. Sun et al. Quadratic Neuron-empowered Heterogeneous Autoencoder for Unsupervised Anomaly Detection. arXiv:2204.01707. https://arxiv.org/abs/2204.01707
- [Chrysos 2020] G. G. Chrysos, S. Moschoglou, G. Bouritsas, Y. Panagakis, J. Deng, S. Zafeiriou. Π-nets: Deep Polynomial Neural Networks. arXiv:2003.03828. https://arxiv.org/abs/2003.03828
- [Dauphin 2017] Y. N. Dauphin, A. Fan, M. Auli, D. Grangier. Language Modeling with Gated Convolutional Networks. ICML 2017. https://arxiv.org/abs/1612.08083
- [Shazeer 2020] N. Shazeer. GLU Variants Improve Transformer. arXiv:2002.05202. https://arxiv.org/abs/2002.05202
- [Vaswani 2017] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez et al. Attention Is All You Need. NeurIPS 2017. https://arxiv.org/abs/1706.03762
- [Zucchet 2023] N. Zucchet, S. Kobayashi, Y. Akram, J. von Oswald, M. Larcher, A. Steger et al. Gated recurrent neural networks discover attention. arXiv:2309.01775. https://arxiv.org/abs/2309.01775
- [Trask 2018] A. Trask, F. Hill, S. Reed, J. Rae, C. Dyer, P. Blunsom. Neural Arithmetic Logic Units. NeurIPS 2018. https://arxiv.org/abs/1808.00508
- [Madsen 2020] A. Madsen, A. R. Johansen. Neural Arithmetic Units. ICLR 2020. https://arxiv.org/abs/2001.05016
- [Ramachandran 2017] P. Ramachandran, B. Zoph, Q. V. Le. Searching for Activation Functions. arXiv:1710.05941. https://arxiv.org/abs/1710.05941
- [Real 2020] E. Real, C. Liang, D. R. So, Q. V. Le. AutoML-Zero: Evolving Machine Learning Algorithms From Scratch. ICML 2020. https://arxiv.org/abs/2003.03384

**Choosing tasks, curricula, replay (topic 4)**
- [Kaplan 2007] F. Kaplan, P.-Y. Oudeyer. In search of the neural circuits of intrinsic motivation. Frontiers in Neuroscience 1(1):225-236. https://www.frontiersin.org/articles/10.3389/neuro.01.1.1.017.2007/full (partly: introduction; the learning-progress hypothesis was read in a search excerpt of the same paper)
- [Graves 2017] A. Graves, M. G. Bellemare, J. Menick, R. Munos, K. Kavukcuoglu. Automated Curriculum Learning for Neural Networks. ICML 2017. https://arxiv.org/abs/1704.03003
- [Matiisen 2017] T. Matiisen, A. Oliver, T. Cohen, J. Schulman. Teacher-Student Curriculum Learning. arXiv:1707.00183. https://arxiv.org/abs/1707.00183
- [Portelas 2019] R. Portelas, C. Colas, K. Hofmann, P.-Y. Oudeyer. Teacher algorithms for curriculum learning of Deep RL in continuously parameterized environments. CoRL 2019. https://arxiv.org/abs/1910.07224
- [Schaul 2016] T. Schaul, J. Quan, I. Antonoglou, D. Silver. Prioritized Experience Replay. ICLR 2016. https://arxiv.org/abs/1511.05952
- [Toneva 2019] M. Toneva, A. Sordoni, R. Tachet des Combes, A. Trischler, Y. Bengio, G. J. Gordon. An Empirical Study of Example Forgetting during Deep Neural Network Learning. ICLR 2019. https://arxiv.org/abs/1812.05159
- [Hacohen 2019] G. Hacohen, D. Weinshall. On The Power of Curriculum Learning in Training Deep Networks. ICML 2019. https://arxiv.org/abs/1904.03626
- [Soviany 2022] P. Soviany, R. T. Ionescu, P. Rota, N. Sebe. Curriculum Learning: A Survey. Int. J. Computer Vision 2022. https://arxiv.org/abs/2101.10382
- [Narvekar 2020] S. Narvekar, B. Peng, M. Leonetti, J. Sinapov, M. E. Taylor, P. Stone. Curriculum Learning for Reinforcement Learning Domains: A Framework and Survey. J. Machine Learning Research 21(181). https://arxiv.org/abs/2003.04960

**Continual learning and multi-task learning (topics 5 and 6)**
- [Kirkpatrick 2017] J. Kirkpatrick, R. Pascanu, N. Rabinowitz, J. Veness, G. Desjardins, A. A. Rusu et al. Overcoming catastrophic forgetting in neural networks. PNAS 2017. https://arxiv.org/abs/1612.00796
- [Zenke 2017] F. Zenke, B. Poole, S. Ganguli. Continual Learning Through Synaptic Intelligence. ICML 2017. https://arxiv.org/abs/1703.04200
- [Chaudhry 2019] A. Chaudhry, M. Rohrbach, M. Elhoseiny, T. Ajanthan, P. K. Dokania, P. H. S. Torr et al. On Tiny Episodic Memories in Continual Learning. arXiv:1902.10486. https://arxiv.org/abs/1902.10486
- [Lopez-Paz 2017] D. Lopez-Paz, M. Ranzato. Gradient Episodic Memory for Continual Learning. NeurIPS 2017. https://arxiv.org/abs/1706.08840
- [Mallya 2018 (PackNet)] A. Mallya, S. Lazebnik. PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning. CVPR 2018. https://arxiv.org/abs/1711.05769
- [Mallya 2018 (Piggyback)] A. Mallya, D. Davis, S. Lazebnik. Piggyback: Adapting a Single Network to Multiple Tasks by Learning to Mask Weights. ECCV 2018. https://arxiv.org/abs/1801.06519
- [Wortsman 2020] M. Wortsman, V. Ramanujan, R. Liu, A. Kembhavi, M. Rastegari, J. Yosinski et al. Supermasks in Superposition. NeurIPS 2020. https://arxiv.org/abs/2006.14769
- [Serrà 2018] J. Serrà, D. Surís, M. Miron, A. Karatzoglou. Overcoming catastrophic forgetting with hard attention to the task. ICML 2018. https://arxiv.org/abs/1801.01423
- [Rusu 2016] A. A. Rusu, N. C. Rabinowitz, G. Desjardins, H. Soyer, J. Kirkpatrick, K. Kavukcuoglu et al. Progressive Neural Networks. arXiv:1606.04671. https://arxiv.org/abs/1606.04671
- [Yoon 2018] J. Yoon, E. Yang, J. Lee, S. J. Hwang. Lifelong Learning with Dynamically Expandable Networks. ICLR 2018. https://arxiv.org/abs/1708.01547
- [Díaz-Rodríguez 2018] N. Díaz-Rodríguez, V. Lomonaco, D. Filliat, D. Maltoni. Don't forget, there is more than forgetting: new metrics for Continual Learning. arXiv:1810.13166. https://arxiv.org/abs/1810.13166
- [De Lange 2021] M. De Lange, R. Aljundi, M. Masana, S. Parisot, X. Jia, A. Leonardis et al. A continual learning survey: Defying forgetting in classification tasks. IEEE TPAMI 2021. https://arxiv.org/abs/1909.08383
- [Parisi 2019] G. I. Parisi, R. Kemker, J. L. Part, C. Kanan, S. Wermter. Continual Lifelong Learning with Neural Networks: A Review. Neural Networks 2019. https://arxiv.org/abs/1802.07569
- [van de Ven 2019] G. M. van de Ven, A. S. Tolias. Three scenarios for continual learning. arXiv:1904.07734. https://arxiv.org/abs/1904.07734
- [Wang 2023] L. Wang, X. Zhang, H. Su, J. Zhu. A Comprehensive Survey of Continual Learning: Theory, Method and Application. arXiv:2302.00487. https://arxiv.org/abs/2302.00487
- [Standley 2020] T. Standley, A. R. Zamir, D. Chen, L. Guibas, J. Malik, S. Savarese. Which Tasks Should Be Learned Together in Multi-task Learning? ICML 2020. https://arxiv.org/abs/1905.07553
- [Nguyen 2020] C. V. Nguyen, T. Hassner, M. Seeger, C. Archambeau. LEEP: A New Measure to Evaluate Transferability of Learned Representations. ICML 2020. https://arxiv.org/abs/2002.12462
- [Achille 2019] A. Achille, M. Lam, R. Tewari, A. Ravichandran, S. Maji, C. Fowlkes et al. Task2Vec: Task Embedding for Meta-Learning. ICCV 2019. https://arxiv.org/abs/1902.03545
- [Zamir 2018] A. R. Zamir, A. Sax, W. Shen, L. Guibas, J. Malik, S. Savarese. Taskonomy: Disentangling Task Transfer Learning. CVPR 2018. https://arxiv.org/abs/1804.08328
- [Dwivedi 2019] K. Dwivedi, G. Roig. Representation Similarity Analysis for Efficient Task taxonomy & Transfer Learning. CVPR 2019. https://arxiv.org/abs/1904.11740
- [Fifty 2021] C. Fifty, E. Amid, Z. Zhao, T. Yu, R. Anil, C. Finn. Efficiently Identifying Task Groupings for Multi-Task Learning. NeurIPS 2021. https://arxiv.org/abs/2109.04617
- [Yu 2020] T. Yu, S. Kumar, A. Gupta, S. Levine, K. Hausman, C. Finn. Gradient Surgery for Multi-Task Learning. NeurIPS 2020. https://arxiv.org/abs/2001.06782
- [Ruder 2017] S. Ruder. An Overview of Multi-Task Learning in Deep Neural Networks. arXiv:1706.05098. https://arxiv.org/abs/1706.05098
- [Zhang and Yang 2022] Y. Zhang, Q. Yang. A Survey on Multi-Task Learning. IEEE TKDE 2022. https://arxiv.org/abs/1707.08114

**Instructions, composition, gates, shortcuts (topic 7)**
- [Larochelle 2008] H. Larochelle, D. Erhan, Y. Bengio. Zero-data Learning of New Tasks. AAAI 2008. https://aaai.org/papers/00646-aaai08-103-zero-data-learning-of-new-tasks/ (partly: the publisher page gave title and authors; the problem statement was read in a search excerpt)
- [Xian 2019] Y. Xian, C. H. Lampert, B. Schiele, Z. Akata. Zero-Shot Learning - A Comprehensive Evaluation of the Good, the Bad and the Ugly. IEEE TPAMI. https://arxiv.org/abs/1707.00600
- [Brown 2020] T. B. Brown, B. Mann, N. Ryder, M. Subbiah, J. Kaplan, P. Dhariwal et al. Language Models are Few-Shot Learners. NeurIPS 2020. https://arxiv.org/abs/2005.14165
- [Wei 2022] J. Wei, M. Bosma, V. Y. Zhao, K. Guu, A. W. Yu, B. Lester et al. Finetuned Language Models Are Zero-Shot Learners. ICLR 2022. https://arxiv.org/abs/2109.01652
- [Andreas 2016] J. Andreas, M. Rohrbach, T. Darrell, D. Klein. Neural Module Networks. CVPR 2016. https://arxiv.org/abs/1511.02799
- [Andreas 2017] J. Andreas, D. Klein, S. Levine. Modular Multitask Reinforcement Learning with Policy Sketches. ICML 2017. https://arxiv.org/abs/1611.01796
- [Perez 2018] E. Perez, F. Strub, H. de Vries, V. Dumoulin, A. Courville. FiLM: Visual Reasoning with a General Conditioning Layer. AAAI 2018. https://arxiv.org/abs/1709.07871
- [Ha 2016] D. Ha, A. Dai, Q. V. Le. HyperNetworks. arXiv:1609.09106. https://arxiv.org/abs/1609.09106
- [Lake 2018] B. M. Lake, M. Baroni. Generalization without systematicity: On the compositional skills of sequence-to-sequence recurrent networks. ICML 2018. https://arxiv.org/abs/1711.00350
- [Hupkes 2020] D. Hupkes, V. Dankers, M. Mul, E. Bruni. Compositionality decomposed: how do neural networks generalise? J. Artificial Intelligence Research 2020. https://arxiv.org/abs/1908.08351
- [Louizos 2018] C. Louizos, M. Welling, D. P. Kingma. Learning Sparse Neural Networks through L0 Regularization. ICLR 2018. https://arxiv.org/abs/1712.01312
- [Maddison 2017] C. J. Maddison, A. Mnih, Y. W. Teh. The Concrete Distribution: A Continuous Relaxation of Discrete Random Variables. ICLR 2017. https://arxiv.org/abs/1611.00712
- [Jang 2017] E. Jang, S. Gu, B. Poole. Categorical Reparameterization with Gumbel-Softmax. ICLR 2017. https://arxiv.org/abs/1611.01144
- [Csordás 2021] R. Csordás, S. van Steenkiste, J. Schmidhuber. Are Neural Nets Modular? Inspecting Functional Modularity Through Differentiable Weight Masks. ICLR 2021. https://arxiv.org/abs/2010.02066
- [Geirhos 2020] R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge et al. Shortcut Learning in Deep Neural Networks. Nature Machine Intelligence 2020. https://arxiv.org/abs/2004.07780
- [Arjovsky 2019] M. Arjovsky, L. Bottou, I. Gulrajani, D. Lopez-Paz. Invariant Risk Minimization. arXiv:1907.02893. https://arxiv.org/abs/1907.02893

**Games and world models (topics 8 and 9)**
- [Banerjee 2007] B. Banerjee, P. Stone. General Game Learning Using Knowledge Transfer. IJCAI 2007. https://ijcai.org/proceedings/2007/107 (abstract page; author names from the IJCAI author index seen in a search)
- [Soemers 2021] D. J. N. J. Soemers, V. Mella, E. Piette, M. Stephenson, C. Browne, O. Teytaud. Transfer of Fully Convolutional Policy-Value Networks Between Games and Game Variants. arXiv:2102.12375. https://arxiv.org/abs/2102.12375
- [Silver 2017] D. Silver, T. Hubert, J. Schrittwieser, I. Antonoglou, M. Lai, A. Guez et al. Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm. arXiv:1712.01815. https://arxiv.org/abs/1712.01815
- [Reed 2022] S. Reed, K. Zolna, E. Parisotto, S. Gomez Colmenarejo, A. Novikov, G. Barth-Maron et al. A Generalist Agent. TMLR 2022. https://arxiv.org/abs/2205.06175
- [Wu 2019] D. J. Wu. Accelerating Self-Play Learning in Go. arXiv:1902.10565. https://arxiv.org/abs/1902.10565
- [Moerland 2023] T. M. Moerland, J. Broekens, A. Plaat, C. M. Jonker. Model-based Reinforcement Learning: A Survey. Foundations and Trends in Machine Learning. https://arxiv.org/abs/2006.16712
- [Ha 2018] D. Ha, J. Schmidhuber. World Models. arXiv:1803.10122. https://arxiv.org/abs/1803.10122
- [Chua 2018] K. Chua, R. Calandra, R. McAllister, S. Levine. Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models. NeurIPS 2018. https://arxiv.org/abs/1805.12114
- [Hafner 2019] D. Hafner, T. Lillicrap, I. Fischer, R. Villegas, D. Ha, H. Lee et al. Learning Latent Dynamics for Planning from Pixels. ICML 2019. https://arxiv.org/abs/1811.04551
- [Hafner 2020] D. Hafner, T. Lillicrap, J. Ba, M. Norouzi. Dream to Control: Learning Behaviors by Latent Imagination. ICLR 2020. https://arxiv.org/abs/1912.01603
- [Kaiser 2020] L. Kaiser, M. Babaeizadeh, P. Milos, B. Osinski, R. H. Campbell, K. Czechowski et al. Model-Based Reinforcement Learning for Atari. ICLR 2020. https://arxiv.org/abs/1903.00374
- [Janner 2019] M. Janner, J. Fu, M. Zhang, S. Levine. When to Trust Your Model: Model-Based Policy Optimization. NeurIPS 2019. https://arxiv.org/abs/1906.08253
- [Schrittwieser 2020] J. Schrittwieser, I. Antonoglou, T. Hubert, K. Simonyan, L. Sifre, S. Schmitt et al. Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model. Nature 2020. https://arxiv.org/abs/1911.08265
- [Ye 2021] W. Ye, S. Liu, T. Kurutach, P. Abbeel, Y. Gao. Mastering Atari Games with Limited Data. NeurIPS 2021. https://arxiv.org/abs/2111.00210

**Numbers and sequences (topic 10)**
- [Wallace 2019] E. Wallace, Y. Wang, S. Li, S. Singh, M. Gardner. Do NLP Models Know Numbers? Probing Numeracy in Embeddings. EMNLP 2019. https://arxiv.org/abs/1909.07940
- [Mikolov 2013] T. Mikolov, K. Chen, G. Corrado, J. Dean. Efficient Estimation of Word Representations in Vector Space. arXiv:1301.3781. https://arxiv.org/abs/1301.3781
- [Zhong 2023] Z. Zhong, Z. Liu, M. Tegmark, J. Andreas. The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks. NeurIPS 2023. https://arxiv.org/abs/2306.17844
- [Zhou 2024] T. Zhou, D. Fu, V. Sharan, R. Jia. Pre-trained Large Language Models Use Fourier Features to Compute Addition. arXiv:2406.03445. https://arxiv.org/abs/2406.03445
- [Kantamneni 2025] S. Kantamneni, M. Tegmark. Language Models Use Trigonometry to Do Addition. arXiv:2502.00873. https://arxiv.org/abs/2502.00873
- [Levy 2024] A. A. Levy, M. Geva. Language Models Encode Numbers Using Digit Representations in Base 10. arXiv:2410.11781. https://arxiv.org/abs/2410.11781
- [Lee 2023] N. Lee, K. Sreenivasan, J. D. Lee, K. Lee, D. Papailiopoulos. Teaching Arithmetic to Small Transformers. arXiv:2307.03381. https://arxiv.org/abs/2307.03381
- [Nogueira 2021] R. Nogueira, Z. Jiang, J. Lin. Investigating the Limitations of Transformers with Simple Arithmetic Tasks. arXiv:2102.13019. https://arxiv.org/abs/2102.13019
- [Saxton 2019] D. Saxton, E. Grefenstette, F. Hill, P. Kohli. Analysing Mathematical Reasoning Abilities of Neural Models. ICLR 2019. https://arxiv.org/abs/1904.01557
- [Bengio 2003] Y. Bengio, R. Ducharme, P. Vincent, C. Jauvin. A Neural Probabilistic Language Model. J. Machine Learning Research 3:1137-1155. https://www.jmlr.org/papers/v3/bengio03a.html

**Mixtures of experts and conditional computation (topic 11)**
- [Wikipedia] Wikipedia contributors. Mixture of experts (read 13 December 2026; used for history only). https://en.wikipedia.org/wiki/Mixture_of_experts
- [Shazeer 2017] N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton et al. Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. ICLR 2017. https://arxiv.org/abs/1701.06538
- [Lepikhin 2021] D. Lepikhin, H. Lee, Y. Xu, D. Chen, O. Firat, Y. Huang et al. GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. ICLR 2021. https://arxiv.org/abs/2006.16668
- [Fedus 2022] W. Fedus, B. Zoph, N. Shazeer. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. JMLR 23. https://arxiv.org/abs/2101.03961
- [Zhou 2022] Y. Zhou, T. Lei, H. Liu, N. Du, Y. Huang, V. Zhao et al. Mixture-of-Experts with Expert Choice Routing. NeurIPS 2022. https://arxiv.org/abs/2202.09368
- [Dai 2024] D. Dai, C. Deng, C. Zhao, R. X. Xu, H. Gao, D. Chen et al. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. arXiv:2401.06066. https://arxiv.org/abs/2401.06066
- [Eigen 2013] D. Eigen, M. Ranzato, I. Sutskever. Learning Factored Representations in a Deep Mixture of Experts. arXiv:1312.4314. https://arxiv.org/abs/1312.4314
- [Bengio 2013] Y. Bengio, N. Léonard, A. Courville. Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation. arXiv:1308.3432. https://arxiv.org/abs/1308.3432
- [Davis 2013] A. Davis, I. Arel. Low-Rank Approximations for Conditional Feedforward Computation in Deep Neural Networks. arXiv:1312.4461. https://arxiv.org/abs/1312.4461
- [Bengio 2015] E. Bengio, P.-L. Bacon, J. Pineau, D. Precup. Conditional Computation in Neural Networks for faster models. arXiv:1511.06297. https://arxiv.org/abs/1511.06297
- [Kirsch 2018] L. Kirsch, J. Kunze, D. Barber. Modular Networks: Learning to Decompose Neural Computation. NeurIPS 2018. https://arxiv.org/abs/1811.05249
- [Rosenbaum 2018] C. Rosenbaum, T. Klinger, M. Riemer. Routing Networks: Adaptive Selection of Non-linear Functions for Multi-Task Learning. ICLR 2018. https://arxiv.org/abs/1711.01239
- [Goyal 2021] A. Goyal, A. Lamb, J. Hoffmann, S. Sodhani, S. Levine, Y. Bengio et al. Recurrent Independent Mechanisms. ICLR 2021. https://arxiv.org/abs/1909.10893
- [Pfeiffer 2023] J. Pfeiffer, S. Ruder, I. Vulić, E. M. Ponti. Modular Deep Learning. arXiv:2302.11529. https://arxiv.org/abs/2302.11529
- [Li 2023] Z. Li, C. You, S. Bhojanapalli, D. Li, A. S. Rawat, S. J. Reddi et al. The Lazy Neuron Phenomenon: On Emergence of Activation Sparsity in Transformers. ICLR 2023. https://arxiv.org/abs/2210.06313
- [Zhang 2022] Z. Zhang, Y. Lin, Z. Liu, P. Li, M. Sun, J. Zhou. MoEfication: Transformer Feed-forward Layers are Mixtures of Experts. Findings of ACL 2022. https://arxiv.org/abs/2110.01786
- [Zhang 2023] Z. Zhang, Z. Zeng, Y. Lin, C. Xiao, X. Wang, X. Han et al. Emergent Modularity in Pre-trained Transformers. Findings of ACL 2023. https://arxiv.org/abs/2305.18390
- [Qiu 2024] Z. Qiu, Z. Huang, J. Fu. Unlocking Emergent Modularity in Large Language Models. NAACL 2024. https://arxiv.org/abs/2310.10908
- [Mirzadeh 2023] I. Mirzadeh, K. Alizadeh, S. Mehta, C. C. Del Mundo, O. Tuzel, G. Samei et al. ReLU Strikes Back: Exploiting Activation Sparsity in Large Language Models. arXiv:2310.04564. https://arxiv.org/abs/2310.04564
- [Liu 2023 (Deja Vu)] Z. Liu, J. Wang, T. Dao, T. Zhou, B. Yuan, Z. Song et al. Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time. ICML 2023. https://arxiv.org/abs/2310.17157

**Also opened, not cited above (abstract read):** Chen, Goodfellow, Shlens 2015, Net2Net, https://arxiv.org/abs/1511.05641; Cortes et al. 2016, AdaNet, https://arxiv.org/abs/1607.01097; Frankle and Carbin 2019, The Lottery Ticket Hypothesis, https://arxiv.org/abs/1803.03635; Lyu et al. 2023, Dichotomy of Early and Late Phase Implicit Biases Can Provably Induce Grokking, https://arxiv.org/abs/2311.18817; Li and Hoiem 2016, Learning without Forgetting, https://arxiv.org/abs/1606.09282; Misra et al. 2016, Cross-stitch Networks, https://arxiv.org/abs/1604.03539; Mohamadi et al. 2024, Why Do You Grok?, https://arxiv.org/abs/2407.12332; Chen et al. 2022, Towards Understanding Mixture of Experts in Deep Learning, https://arxiv.org/abs/2208.02813; Fan et al. 2021, On Expressivity and Trainability of Quadratic Networks, https://arxiv.org/abs/2110.06081; Peri et al. 2026, Spectral Higher-Order Neural Networks, https://arxiv.org/abs/2603.28420.

**Added in round thirteen (16 December 2026, 02:12 to 02:22 UTC; the full list with the marks "full text", "abstract page" and "search excerpt" is in `swarm/agents/sources/round13.md`)**
- [Ha and Schmidhuber 2018] D. Ha, J. Schmidhuber. World Models. arXiv:1803.10122 (already listed as [Ha 2018]; the project page https://worldmodels.github.io/ was also read, which states the 867-parameter controller found by an evolution strategy).
- [Hafner 2021] D. Hafner et al. Mastering Atari with Discrete World Models. arXiv:2010.02193. [Hafner 2023] D. Hafner et al. Mastering Diverse Domains through World Models. arXiv:2301.04104 (abstract and parts of the text).
- [Hawkins et al. 2019] J. Hawkins, M. Lewis, M. Klukas, S. Purdy, S. Ahmad. A Framework for Intelligence and Cortical Function Based on Grid Cells in the Neocortex. Front. Neural Circuits 12:121. https://www.frontiersin.org/articles/10.3389/fncir.2018.00121/full. [Lewis et al. 2019] Locations in the Neocortex. Front. Neural Circuits 13:22. https://www.frontiersin.org/articles/10.3389/fncir.2019.00022/full. [Hawkins and Ahmad 2016] Why Neurons Have Thousands of Synapses. Front. Neural Circuits 10:23. https://www.frontiersin.org/articles/10.3389/fncir.2016.00023/full. [Leadholm et al. 2024] The Thousand Brains Project. arXiv:2412.18354. (each: abstract and start of the text.)
- [Vafa et al. 2024] Evaluating the World Model Implicit in a Generative Model. arXiv:2406.03689. [Li et al. 2023] Emergent World Representations. arXiv:2210.13382. [Nanda, Lee and Wattenberg 2023] arXiv:2309.00941. [Gurnee and Tegmark 2023] Language Models Represent Space and Time. arXiv:2310.02207. [Huh et al. 2024] The Platonic Representation Hypothesis. arXiv:2405.07987. [Elhage et al. 2022] Toy Models of Superposition. arXiv:2209.10652. [Cueva and Wei 2018] arXiv:1803.07770. [Whittington et al. 2020] The Tolman-Eichenbaum Machine, bioRxiv 10.1101/770495 (abstract and introduction). (abstracts)
- [Constantinescu et al. 2016] Organizing conceptual knowledge in humans with a gridlike code. Science 352:1464 (search excerpt only).
- [Bengio 2009] Y. Bengio, J. Louradour, R. Collobert, J. Weston. Curriculum Learning. ICML 2009. https://ronan.collobert.com/pub/matos/2009_curriculum_icml.pdf (full text). [Elman 1993] Learning and development in neural networks: the importance of starting small. Cognition 48:71-99 (full text, opening). [Rohde and Plaut 1999] Cognition 72:67-109 (abstract and introduction). [Zaremba and Sutskever 2014] Learning to Execute. arXiv:1410.4615 (curriculum sections). [Wu, Dyer, Neyshabur 2020] When Do Curricula Work? arXiv:2012.03107. [Abbe et al. 2023] Generalization on the Unseen, Logic Reasoning and Degree Curriculum. arXiv:2301.13105. [Chen et al. 2023] Skill-it! arXiv:2307.14430. [Flesch et al. 2018] Comparing continual task learning in minds and machines. PNAS 115:E10313. https://pmc.ncbi.nlm.nih.gov/articles/PMC6217400/ (abstract and opening).
- [Hagan and Menhaj 1994] Training feedforward networks with the Marquardt algorithm. IEEE Trans. Neural Networks 5(6) (search excerpt only). [Martens 2010] Deep learning via Hessian-free optimization. ICML 2010 (abstract and introduction). [Martens and Grosse 2015] arXiv:1503.05671. [Gupta et al. 2018] Shampoo. arXiv:1802.09568. [Anil et al. 2020] arXiv:2002.09018. [Vyas et al. 2024] SOAP. arXiv:2409.11321. [Wilson et al. 2017] arXiv:1705.08292. [Keskar et al. 2017] arXiv:1609.04836. [Dauphin et al. 2014] arXiv:1406.2572. Preprints, 2026 and 2023, abstract only: [Wang et al. 2026] arXiv:2610.22925; [Rane et al. 2023] arXiv:2303.17732.
- [Settles and Meeder 2016] A Trainable Spaced Repetition Model for Language Learning. ACL 2016 (full text). [Amiri et al. 2017] Repeat before Forgetting. EMNLP 2017. https://aclanthology.org/D17-1255/. [Murre and Dros 2015] PLoS ONE 10(7):e0120644. [McClelland, McNaughton, O'Reilly 1995] Psychological Review 102:419 (section on interleaved learning). [Rolnick et al. 2019] arXiv:1811.11682. [Buzzega et al. 2020] arXiv:2004.07211. [Shin et al. 2017] arXiv:1705.08690. [Dohare et al. 2023] arXiv:2306.13812. [Tabibian et al.] arXiv:1712.01856. Preprints, 2025 and 2026, abstract only: [Kline] arXiv:2506.12034; [Bamnodkar] arXiv:2507.21109; [Kotte 2026] arXiv:2612.13412.
- [Dietterich and Bakiri 1995] arXiv:cs/9501101. [Cheng 2007] arXiv:0704.1028. [Farebrother et al. 2024] arXiv:2403.03950.
- [Andrychowicz et al. 2016] arXiv:1606.04474. [Metz et al. 2022] VeLO. arXiv:2211.09760. [Oh et al. 2020] arXiv:2007.08794. [Houthooft et al. 2018] arXiv:1802.04821. [Najarro and Risi 2020] arXiv:2007.02686. [Miconi et al. 2018] arXiv:1804.02464. [Kirsch and Schmidhuber 2020] arXiv:2012.14905. [Goldie et al. 2024] arXiv:2407.07082. (abstracts)
- [Feldman 2019] arXiv:1906.05271; [Arpit et al. 2017] arXiv:1706.05394; [Nakkiran et al. 2019] arXiv:1912.02292; [Michaud et al. 2023] arXiv:2303.13506; [Park et al. 2023] arXiv:2311.03658; [Park et al. 2024] arXiv:2406.01506; [Liu et al. 2019] arXiv:1910.02366; [Wu et al. 2020] arXiv:2102.08574; [Crawshaw 2020] arXiv:2009.09796. (abstracts)

---

## Not checked

I believe each of these exists, but I could not open it in this session. Nothing above relies on them for a factual claim except where the text says "not checked".

- R. Durbin, D. E. Rumelhart (1989). Product Units: A Computationally Powerful and Biologically Plausible Extension to Backpropagation Networks. Neural Computation 1(1):133-142. https://doi.org/10.1162/neco.1989.1.1.133. The publisher refused access. Title, authors and year were confirmed only from a Crossref record. This is the first thing a person should open for the owner's question.
- D. E. Rumelhart, G. E. Hinton, J. L. McClelland (1986). Parallel Distributed Processing, volume 1 (the sigma-pi unit), MIT Press. Its date and description were seen only in two other papers; the book was not opened.
- A. Jayakumar et al. (2020). Multiplicative Interactions and Where to Find Them. ICLR 2020. https://openreview.net/forum?id=rylnK6VtDH. The site blocked the fetch; the abstract was read in a search excerpt (it treats gating, attention, hypernetworks and dynamic convolutions as multiplicative interactions). Best single reference to place product neurons; open it.
- R. A. Jacobs, M. I. Jordan, S. J. Nowlan, G. E. Hinton (1991). Adaptive Mixtures of Local Experts. Neural Computation 3(1):79-87. https://doi.org/10.1162/neco.1991.3.1.79 (access refused).
- M. I. Jordan, R. A. Jacobs (1994). Hierarchical Mixtures of Experts and the EM Algorithm. Neural Computation 6(2).
- M. Frean (1990). The Upstart Algorithm. Neural Computation 2(2):198-209 (access refused).
- T.-Y. Kwok, D.-Y. Yeung (1997). Constructive algorithms for structure learning in feedforward neural networks for regression problems. IEEE Trans. Neural Networks 8(3) (access refused).
- M. Mézard, J.-P. Nadal (1989). Learning in feedforward layered networks: the tiling algorithm. J. Physics A 22 (known from memory).
- R. Reed (1993). Pruning algorithms - a survey. IEEE Trans. Neural Networks 4(5) (known from memory).
- Y. Shin, J. Ghosh (1991). The Pi-Sigma Network. IJCNN 1991 (known from memory).
- C. L. Giles, T. Maxwell (1987). Learning, invariance, and generalization in high-order neural networks. Applied Optics 26(23) (named in a search excerpt only).
- J. L. Elman (1990). Finding structure in time. Cognitive Science 14(2) (Crossref metadata only).
- M. McCloskey, N. J. Cohen (1989). Catastrophic interference in connectionist networks. Psychology of Learning and Motivation 24 (from memory).
- A. Robins (1995). Catastrophic Forgetting, Rehearsal and Pseudorehearsal. Connection Science 7(2) (Crossref metadata only; it is the early rehearsal reference).
- R. M. French (1999). Catastrophic forgetting in connectionist networks. Trends in Cognitive Sciences 3(4) (Crossref metadata only).
- R. Caruana (1997). Multitask Learning. Machine Learning 28 (Crossref metadata only).
- Y. Bengio, J. Louradour, R. Collobert, J. Weston (2009). Curriculum learning. ICML 2009 (Crossref metadata only).
- M. P. Kumar, B. Packer, D. Koller (2010). Self-Paced Learning for Latent Variable Models. NIPS 2010 (from memory).
- P.-Y. Oudeyer, F. Kaplan, V. V. Hafner (2007). Intrinsic Motivation Systems for Autonomous Mental Development. IEEE Trans. Evolutionary Computation 11(2). https://adapt.informatik.hu-berlin.de/pub/papers/ims.pdf (abstract seen in a search excerpt; the PDF could not be fetched).
- R. S. Sutton (1991). Dyna, an integrated architecture for learning, planning, and reacting. ACM SIGART Bulletin 2(4) (from memory).
- M. E. Taylor, P. Stone (2009). Transfer Learning for Reinforcement Learning Domains: A Survey. JMLR 10 (from memory).
- A paper on attribute-object composition benchmarks (topic 7), which I did not search for.

- (round 13) R. Caruana (1997), Multitask Learning; N. Cepeda et al. (2006), Distributed practice in verbal recall tasks; H. Ebbinghaus (1885); J. Hawkins (2021), A Thousand Brains (book); Y. LeCun (2022), A Path Towards Autonomous Machine Intelligence; O. Levy, Y. Goldberg (2014), Neural word embedding as implicit matrix factorization; the Cell version of Whittington et al. 2020; the journal pages of Behrens et al. 2018, Constantinescu et al. 2016 and Hagan and Menhaj 1994 (blocked); the results sections of the 2026 preprints named above.
