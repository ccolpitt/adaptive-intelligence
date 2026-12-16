# 20261216 Round thirteen, `sources`: what the published work says about the three new convictions and the round-twelve methods

*Written 16 December 2026 by the agent `sources`. Sources were read between about 02:12 and 02:22 UTC the same day. No experiment was run. Nothing outside this file and `docs/related-work-draft.md` was changed.*

## The three most important things

1. **Simple first is not a reliable rule in the published work; what works is a mixed stage and a later task that can reuse the earlier one.** A plain simplest-to-hardest order was sometimes worse than no curriculum (Zaremba and Sutskever 2014), random orderings matched curricula on standard benchmarks (Wu, Dyer and Neyshabur 2020), and the famous "starting small" result of Elman (1993) was contradicted by Rohde and Plaut (1999); what did help was keeping some hard examples in every stage (Zaremba 2014), replaying the whole training set (Kotte 2026), and teaching a prerequisite skill that the later skill uses (Chen et al. 2023). This matches our finding Q1 (help only where the complex task is the simple task with more items), so conviction 5 should be written with those conditions rather than as a general law.
2. **The best-supported route to conviction 3 is to learn an embedding first by prediction and let each task read it through a very small head, but a world-model claim needs a test of coherence.** Ha and Schmidhuber (2018) trained a world model without rewards and then found an 867-parameter controller by evolutionary search; Flesch and others (2018) found that a network that first learned an embedding of the stimuli with an unsupervised generative model forgot less when tasks were taught one block at a time; yet Vafa and others (2024) show that a generative model can pass the usual checks while its implied world model is incoherent, so our single hand-picked hidden number (finding Q7) is too weak a test either way.
3. **Our round-twelve results mostly rediscover known behaviour, and two of our headline numbers are what the literature predicts.** A curvature method that cuts showings on small networks but does not raise held-back accuracy (Q5) is known behaviour for second-order training (Hagan and Menhaj 1994; Wilson et al. 2017), and the one theory paper I found on held-back accuracy for exact functions (Abbe et al. 2023) argues for Boolean functions that learners of our kind favour low-order rules, which, if sums count as high order (not tested there), would explain why adding two numbers is not learned from a part of its questions; showing learned tasks again at growing intervals (Q2) is the spacing and lag effect, already used to train networks (Amiri et al. 2017; Settles and Meeder 2016), so we should claim the accounting of tests inside one shared network and nothing broader.

## How to read this page

- **How I opened each source.** *Full* means I read the text, at least the parts I cite. *Abstract page* means I read the arXiv or publisher abstract page only. *Search excerpt* means I saw the abstract in a search result and could not open the page. Every reference carries one of these three marks in the list at the end. The ones I could not open at all are listed in "Not opened".
- **Shown against argued.** *Shown* means the paper reports a measurement that supports the claim. *Argued* means the paper gives a theory, a proposal or an interpretation without the measurement that would settle it. I say which for each claim.
- **Preprints from 2026.** Several 2026 arXiv papers (Kotte; Kline; Bamnodkar; Kasliwal; Magiera and others; Wang and others) came up in searches. I read their abstracts only. They are not peer reviewed as far as I could tell, and I use them as pointers, not as support for a claim.
- **Our words.** A *task* is one member of a skill; a *question* is one set of inputs with its answer; an *exposure* is one showing of one question; *held-back accuracy* is the share of questions kept out of training that the learner answers right (1.00 is best; the commonest-answer share is the level of a guess). "A informs B" is the owner's measured definition (B takes fewer exposures after A than from nothing and than after an unrelated true task). A task is *learned*, not "mastered". *Rule state* is a number a learning rule keeps between steps.
- **Round-eleven references.** References marked "round 11" were opened on 13 December 2026 by the earlier `sources` agent and are listed with their links in `docs/related-work-draft.md`. I did not open them again today unless the list marks them opened today.

---

## 1. The three new convictions (and the older two), against the published work

*Read 16 December 2026, about 02:12 to 02:19 UTC.*

### Conviction 3. An embedding space that emerges by itself is a form of world model, and we must encourage such spaces to emerge

An embedding is a list of numbers that stands for a thing, such that things with similar meanings get similar lists. A world model, in the sense of Ha and Schmidhuber and of Dreamer, is a learned model that predicts what happens next in some world; it is not the same as an embedding. The conviction joins the two: the embedding space is the model.

**Evidence for.**

- *Shown, language models.* Word vectors trained only to predict nearby words carry relations between words as directions in the space (Mikolov et al. 2013, abstract page: it reports large accuracy gains at much lower cost on a word-similarity task; the well-known result that relations appear as directions was not displayed in the part of the paper I read, so treat that detail as recalled, not checked). A GPT-style network trained only to predict legal Othello moves, with no knowledge of the rules, holds a board state inside its activations that can be read out and that changes its moves when edited (Li et al. 2023, abstract page); the readout is linear when the "mine or theirs" colouring is used (Nanda, Lee and Wattenberg 2023, abstract page). Llama-2 models hold linear readouts for the position of places and the date of events (Gurnee and Tegmark 2023, abstract page).
- *Shown, small networks.* Recurrent networks trained to track their own position from velocity inputs grow grid-like and border-like units without being told to (Cueva and Wei 2018, abstract page). A transformer given recurrent position codes reproduces place and grid cells (Whittington, Warren and Behrens 2021, abstract page). In grokking, the learner that finally generalises has structured embeddings, and the right amount of weight decay and training data is needed for them to form (Liu et al. 2022, abstract page; Nanda et al. 2023, abstract page). That is the closest published match to our finding K2 (digit vectors in order of value).
- *Argued, convergence.* Huh and others argue that embeddings in large networks, across modalities, are converging on one shared statistical model of the world (Platonic Representation Hypothesis; abstract page). The authors list counterexamples and limits themselves.
- *Shown, neuroscience.* Entorhinal and prefrontal regions show a grid-like code for a non-spatial two-dimensional "bird space" in people (Constantinescu, O'Reilly and Behrens 2016, search excerpt). A model of the hippocampal formation (Tolman-Eichenbaum machine) that separates a structure code from a sensory code reproduces many recorded cell types and predicts that remapping keeps structure (Whittington et al. 2020, bioRxiv abstract and introduction read; Behrens et al. 2018 is the review that argues the cognitive-map idea, search excerpt).
- *Shown, the link to forgetting.* In people, learning one task for a block at a time helped when the person already represented the stimuli in a well-organised way; networks forgot under blocked training, but a network that first learned an embedding of the stimuli with an unsupervised generative model forgot less (Flesch et al. 2018, PMC page read; the paper's closing sentence suggests agents that first learn a model of the world as a route). **This is the strongest single published support for our conviction 3 combined with conviction 5.**

**Evidence against, or limits.**

- *Shown.* Vafa and others (2024, abstract page) test generative models of games, navigation and logic puzzles with metrics that ask whether the implied world model is a coherent automaton. The models pass the usual diagnostics and fail the new ones; they break on related but slightly different tasks. A positive probe is therefore not a world model.
- *Shown.* Zhong and others (2023, abstract page) show that the same data and the same modular-addition task produced qualitatively different internal algorithms from small changes in settings and starting weights, and sometimes several at once. So an "emergent embedding" is not unique, and a prediction of its structure from the task alone can fail.
- *Argued, with a toy model.* Elhage and others (2022, abstract page) show that a network packs more features than it has neurons by storing sparse features in superposition, so that single neurons stand for several things. Looking for a feature on one neuron, or one coordinate, can miss it. Our probes of vectors at neurons should read directions, not neurons.
- *Not shown for small exact tasks.* Everything above for language models is for very large networks and very large corpora. I found no paper that shows an emergent embedding space helping a *later, different* exact task in a network of dozens of neurons. Finding Q7 is, as far as I can tell, a first small test, and it is a "not yet" for a reason the literature also gives: a hand-picked single number is not an embedding space.

**What "encouraging" them to emerge means in the published work.** Four levers appear: a prediction objective on rich data (Mikolov; Li; Ha and Schmidhuber), weight decay and limited capacity, which push toward structured representations (Liu et al. 2022; Nanda et al. 2023: "intelligence from starvation" in Liu's words), many different tasks sharing the same network (Platonic hypothesis, argued), and learning the embedding before the supervised tasks (Flesch 2018). I found no published method for *growing* an embedding space as tasks are added; the nearest are methods that grow a network (Firefly, Splitting Steepest Descent; abstract pages) and that re-initialise unused units to keep plasticity (Dohare et al. 2023, abstract page), none of which says anything about the embedding. I searched arXiv for this (about four queries) and found nothing; "possibly new" here means only that.

### Conviction 4. Deep learning that lasts and transfers, over memorising

- *Shown.* Networks fit random labels perfectly (Zhang et al. 2017, abstract page, round 11), so a perfect fit says nothing about learning the rule. On real data networks pick up simple patterns before noise (Arpit et al. 2017, abstract page). Test error can rise then fall as the network grows or trains longer (Nakkiran et al. 2019, abstract page).
- *Shown, with a surprise for us.* Feldman (2019, abstract page) shows in theory that when the data have a long tail of rare sub-populations, memorising some training examples is *needed* for accurate prediction on the rest of the distribution. So memorisation is not always the enemy; it depends on whether the task has a rule that covers rare cases. For our exact tasks (adding, counting, brackets) there is a rule, so the owner's preference is the right test; for the bank's tasks that are tables of arbitrary facts, memorising is the correct way to learn.
- *Shown, the route from memorising to the rule.* Grokking is generalisation long after a perfect fit on training data, on small exact tasks such as modular addition (Power et al. 2022, round 11). Weight decay and the amount of data decide whether a network ends in the "comprehension", "grokking", "memorisation" or "confusion" phase, and structured representations appear only in a middle zone (Liu et al. 2022). Circuit efficiency explains it as a slow switch from a memorising circuit to a cheaper rule-following circuit (Varma et al. 2023, round 11). Progress can be measured before it shows in accuracy (Nanda et al. 2023). **Our Q7 result that growing with weight decay learned the rule best and lasted least has no published counterpart that I found; it is not contradicted either.**
- *Shown in theory and experiment, for Boolean functions only.* Abbe and others (2023, abstract page) show that for a class of networks (including some transformers) trained by gradient descent, the function learned on inputs never seen is the one that fits the training data with the least high-order content. "Order" counts how many input bits must be combined. Which of our tasks is high order depends on how numbers are written as bits, which that paper did not test. **My reading, offered as a hypothesis for the owner to refute and not as a published result:** this bias would explain finding Q5's held-back accuracy of 0.00 for adding two numbers at every share shown, and the 0.80 to 0.97 on comparisons.
- *Shown against purity.* Kasliwal (2026 preprint, abstract only) reports that, for small transformers, a step-by-step scratchpad format for long division raised accuracy on held-out problems from 4.0% to 86.7%, while multi-digit multiplication stayed hard. The format of the task, not only the amount of practice, decided what could be learned.

### Conviction 5. Simple first, then complex

I looked for evidence for and against separately, because this is the conviction the owner most wants kept.

**For.**

- *Shown.* Bengio and others (2009, full text) introduce "curriculum learning" and report, on a toy shape task and on language modelling, faster convergence and better final quality with a gradual order. They frame it as a continuation method: start with a smoothed, easier version of the objective and move toward the real one. The shape experiment is small and the authors say so.
- *Shown.* Elman (1993, full text) found that a recurrent network learned sentences with embedded clauses only when the training sentences started simple or when the network's memory started short and grew. This is the original "start small".
- *Shown.* Skill-it (Chen et al. 2023, abstract page) shows on synthetic and real data that ordered skills exist, and that training a prerequisite skill first lets the target skill be learned with less data; a sampler that moves weight toward skills whose loss still helps the target beats random sampling by 36.5 points on a synthetic task. This is the nearest published match to our "informs" test. I read only its abstract: it compares against random sampling and against training on the target skill's own data, and I could not tell from it whether any control used an unrelated skill.
- *Shown, with theory.* A "degree curriculum" (Abbe et al. 2023): train first on inputs where only a few bits vary, then more, which learns sparse parity-like monomials more cheaply.
- *Shown in a symbolic learner.* Magiera and others (2026 preprint, abstract only) teach a program learner arithmetic in a school-like order, from successor to addition to multiplication, and recursion emerges when an earlier learned predicate is reused. This is a different kind of learner from ours, and it fits the owner's "see Spot run, then Plato" picture exactly because later skills are written in terms of earlier ones.
- *Shown in people.* Humans learn better from a blocked order when they already represent the stimuli well (Flesch et al. 2018).

**Against, or conditions.**

- *Shown.* Zaremba and Sutskever (2014, full text): "naive" simplest-to-hardest ordering "sometimes" did worse than no curriculum for networks learning to run short programs and to add. A *combined* order, where every training case comes from either the naive order or a mix of all difficulties, always did at least as well as no curriculum and reached 99% on adding two 9-digit numbers. The paper says the key difference is that the combined order always shows at least some difficult examples.
- *Shown.* Wu, Dyer and Neyshabur (2020, abstract page): over thousands of orderings on standard image benchmarks, curricula have only marginal benefits, random orderings do as well, and the benefit is explained by the growing size of the training set. Curricula help when the time budget is short or the labels are noisy; "anti-curricula" (hardest first) do not.
- *Shown.* Rohde and Plaut (1999, full text, abstract and introduction): with a more natural language, starting with simplified input or limited memory was not needed and delayed learning. Elman's result is therefore specific to his grammar.
- *Shown.* Kotte (2026 preprint, abstract only): on six algorithmic tasks, sorting the data by difficulty can block the sudden generalisation (grokking) altogether for a given step budget; the cost depends on how long the sorted stretches are; replaying examples drawn from the whole training set restores it, sooner the larger the replayed share. This fits our finding that earlier tasks fade unless practised (Q1, Q3, Q7, Q8).
- *Shown for people, a warning for networks.* In Flesch et al. 2018 the plain networks did *worse* under blocked training, the opposite of the humans.

**Reading.** The published evidence says "simple first" is a real effect when (a) the later task literally contains or uses what was learned earlier, (b) the budget is short, (c) hard cases are still mixed in at every stage, and (d) the network can keep the earlier task alive. The conviction stands, but "never teach the complex task first as a method" should be joined by "and do not order by difficulty alone". Your finding Q1 (help on about one link in five, where the complex task is the simple task with more items) and Q8 (true parts of four in a row made the game fifteen times cheaper but the parts cost more) are what these conditions predict. The "not yet" notes should name the conditions (a) to (d) as what was in the way.

### Conviction 1. Skills that share neurons are learned faster, with fewer neurons

- *Shown for few neurons.* Networks hold more features than they have neurons by sharing neurons between sparse features (Elhage et al. 2022, abstract page); the cost is interference when features are active together. The Quantization Model (Michaud et al. 2023, abstract page) reports that network knowledge comes in discrete chunks learned in order of how often they are used; sharing is how many chunks fit.
- *Shown for speed.* Multi-task training with shared parameters is known to improve data efficiency and fast learning *when the right tasks are grouped*; choosing which tasks to train together is "non-trivial" (Crawshaw 2020 survey, abstract page; Standley et al. 2020, round 11). Skill-it above gives a measured case.
- *Shown against.* Sharing in one network causes forgetting unless tasks are interleaved or replayed (McClelland, McNaughton and O'Reilly 1995, full text: slow interleaved learning discovers shared structure; fast learning of new items disrupts it); deep networks also lose the ability to learn at all after many tasks (Dohare et al. 2023: "loss of plasticity"; the cure was to re-initialise a small share of the least-used units after each example, and weight decay eased it). Finding Q3 (shared tasks half forgotten without practice) is the forgetting side; the loss of plasticity is a warning for our "grow, then keep training one network" path.

### Conviction 2. Related tasks make the next one cheaper

The published form is *forward transfer*. Task2Vec (Achille et al. 2019, abstract page) gives a task a vector from the Fisher information of a probe network, and distances between those vectors match intuitive relations between visual tasks and help choose a feature extractor. Taskonomy (Zamir et al. 2018, round 11) measures a transfer graph on visual tasks. Both support the claim for large visual tasks, with a control of training from nothing. What I did not find is a published two-arm test with an *unrelated true task* as the control, which is what the owner defined as "informs"; the point matters because in our own finding Q7 spare room gave as much forward help as true knowledge, and in the published world the same trap is known as extra capacity or a "lottery ticket" (Frankle and Carbin 2019, round 11 "also opened").

---

## 2. World models: Dreamer, Ha and Schmidhuber, and the Thousand Brains work

*Read 16 December 2026, about 02:17 to 02:21 UTC.*

**Ha and Schmidhuber, World Models (2018; abstract page and the project page read in part).** Three parts. A *vision* model compresses each picture to a short code without any reward. A *memory* model predicts the next code. A *controller* is a single linear layer that reads the code and the memory state to choose an action. The project page states the controller has 867 parameters, and that the controller is found by an evolution strategy (CMA-ES), a search that needs no gradients, because it is so small. The agent can even be trained inside the world model's own predicted "dream" and then used in the real environment. *Shown* on two game environments (a racing task and a Doom task). Two things for us: the world model is learned without any task answers, and the task is learned by a head so small that search replaces gradients. That is the owner's search idea and the "read an old answer" effect (finding B1) in one design.

**Dreamer (Hafner et al. 2020, abstract page), DreamerV2 (2021, abstract page), DreamerV3 (2023, abstract page and parts of the full text).** Dreamer learns a world model from pictures, then learns behaviour *only* from imagined sequences inside the model's compact state space, passing analytic gradients through the imagined sequences. DreamerV2 uses discrete (categorical) latent states and reaches human-level play on the Atari set of 55 games with the same compute and clock time as top single-graphics-processor agents. DreamerV3 uses one fixed setting across more than 150 tasks and is the first reported to collect diamonds in Minecraft without human data. Its text lists the tools that made one setting work: a `symlog` transform (a signed logarithm that shrinks big values and keeps small ones) on targets, "free bits" (a floor under the model's prediction-loss term so it keeps learning), and categorical outputs for values and rewards. *Shown*, at large scale and with large compute. What carries to our scale is not the scale but two design lessons: the planning happens in a compact learned state, not in the raw inputs; and the way numbers are written as outputs (`symlog`, categories) decides whether one setting works across tasks, which bears on finding Q4.

**A Thousand Brains (Hawkins and others).** I opened three papers, not the book.

- *Hawkins, Lewis, Klukas, Purdy and Ahmad 2018/2019, "A framework for intelligence and cortical function based on grid cells in the neocortex" (full abstract and start of the text).* **Argued, not shown.** Proposes that every cortical column holds grid-cell-like locations, so each column learns complete models of objects as features at locations in the object's own reference frame, and that many columns each hold a model of the same object.
- *Lewis et al. 2019, "Locations in the neocortex" (abstract and introduction).* **Shown in simulation:** a two-layer network with grid-cell-like location modules learns hundreds of objects by moving a sensor over them, even when features alone cannot tell the objects apart.
- *Hawkins and Ahmad 2016, "Why neurons have thousands of synapses" (abstract and introduction).* **Shown in simulation:** a neuron with several thousand synapses on active dendrites recognises hundreds of patterns in sparse codes and predicts in hundreds of contexts. Our neurons that multiply have cousins here, in dendrites that act like local pattern detectors.
- *The Thousand Brains Project white paper (Leadholm et al. 2024; I read the abstract, the design principles and the start of the text).* Describes Monty, a first system of many "learning modules" that learn quickly by a Hebbian-like associative process, share a messaging protocol, and use reference frames. It lists wanted properties such as rapid continual learning without clear separation of learning from use. It is a design and an early implementation; I did not read results that show it beating a deep network on a shared benchmark, and I did not find any.

**Other neuroscience-motivated designs I opened.** Hinton's GLOM (2021, abstract) says outright that it describes no working system. Lake and others (2017, abstract) argue that people build causal models of the world and that networks lack them. Both are arguments.

**What can be built at our scale.**

1. *A small learned predictor of a true hidden quantity per task, frozen, with a tiny head per new task found by search* (Ha and Schmidhuber). Measure the exposures for the new task against an unrelated-task control (conviction 2's two-arm test).
2. *A small environment model for one of our games trained without rewards, then a policy learned inside it* (Dreamer's idea; finding N5 already used a model of a 16-position world and the draft's topic 9 notes this is published).
3. *Locations and object-centred coordinates for board games:* represent a board in coordinates that move with the line of four being checked, so the same small detector is reused at each place (this is what a convolution does; Thousand Brains argues it is the reference-frame idea). The finding Q8 parts of four in a row are such detectors.
4. *Many tiny learners that each see part of the input and vote* (Hawkins's many-models claim; Monty). Argued, not shown at small scale. It is cheap to try on the comparison tasks and could be dropped if it fails.
5. *A test of coherence for any claimed world model,* in the spirit of Vafa and others (2024): after the learner has learned a game or task, check whether it treats two situations that lead to the same continuations as the same. This replaces "a probe reads the number" with a test that can fail.

---

## 3. Emergent embeddings: how they arise and what is known about making them grow

*Read 16 December 2026, about 02:17 to 02:21 UTC.*

- **How they arise in language models.** From a prediction objective alone (Mikolov et al. 2013; Bengio et al. 2003, round 11). They are partly *linear*, with concepts as directions (Park, Choe and Veitch 2023, abstract page; and for categories and hierarchies, Park et al. 2024, abstract page, both *argued with a formal definition and checked on language models*). Large models across modalities converge toward similar distances (Huh et al. 2024, abstract page, *shown for vision and language models, argued as a cause*).
- **How they arise in small networks on exact tasks.** For modular addition, from random starting weights and with weight decay, the embeddings of the numbers become Fourier features (a set of sine and cosine waves) and the network adds by rotation (Nanda et al. 2023; Zhong et al. 2023 show a second, different algorithm). Structured embeddings form only in a middle range of weight decay and data size and, in a transformer, late (Liu et al. 2022). The owner's observation K2, digit vectors in order of value, is the same family of event at a smaller size.
- **What is known about making them grow.** Nothing I found directly. Adjacent results: (a) networks can grow by splitting or adding neurons chosen by a gradient test (Liu et al. 2019; Wu et al. 2020, abstract pages) but those papers measure accuracy, not whether an embedding space grows; (b) loss of plasticity is a risk of continuing to train one network (Dohare et al. 2023); (c) learning the embedding *first* and letting later tasks use it reduced forgetting (Flesch et al. 2018); (d) for brains, a structure code that is kept across environments and a sensory code that is remapped (Whittington et al. 2020) is the published picture of a space that is reused for new inputs.
- **Does an embedding space predict which tasks inform which?** Published form: Task2Vec shows that a vector from a probe network's Fisher information predicts which pretrained feature extractor suits a new visual task, at a fraction of the cost of trying each. Taskonomy and Fifty et al. (2021, round 11) give transfer or grouping graphs. In our setting we have unusually good ground truth: finding Q1 measured the exposures for 51 links of the task bank with controls. A Task2Vec-style task vector can be checked against those 51 measurements at no cost in new training.
- **Caution on reading embeddings.** Directions, not single neurons (superposition). One embedding is not unique (Zhong 2023). A readable probe does not make a coherent model (Vafa 2024).

---

## 4. The methods of round twelve

*Read 16 December 2026, about 02:17 to 02:22 UTC.*

### 4a. Second-order training of small networks (finding Q5)

- *Shown, the method.* Hagan and Menhaj (1994; abstract seen in a search excerpt, the paper itself not opened) put the Marquardt algorithm (Levenberg-Marquardt) into backpropagation for feedforward networks and report it much more efficient than conjugate gradient or a variable learning rate when the network has no more than a few hundred weights. Our Q5 networks (at most a few dozen neurons) are inside that range. Martens (2010, introduction read) describes a "Hessian-free" second-order method for deep auto-encoders and reports results better than the pre-training approach it was compared with. K-FAC (Martens and Grosse 2015), Shampoo (Gupta et al. 2018), a scalable Shampoo (Anil et al. 2020) and SOAP (Vyas et al. 2024) are cheaper approximations for large networks (abstract pages only). A 2026 preprint on scaling Levenberg-Marquardt to large networks (Wang et al.) opens by saying that for small networks the method gives better convergence and robustness than Adam and that its Jacobian cost blocks large ones (abstract only; preprint). A related 2023 preprint (Rane et al.; abstract only) reports that rescaling the inputs can give first-order methods a speed that rivals Levenberg-Marquardt for far less work.
- *Shown, a caution that matches Q5.* Different optimisers can find very different solutions with the same training loss, and adaptive methods can generalise worse on an example built to show it (Wilson et al. 2017, abstract page). Full-batch or large-batch training tends to find sharper minima that generalise worse (Keskar et al. 2017, abstract page). Levenberg-Marquardt is normally applied to the whole training set at each step, so it is a full-batch method (I did not check how the round-twelve code applied it). **Hypothesis, not a finding:** that is one reason fast fitting did not raise held-back accuracy in Q5. It is cheap to test, because Q5's held-back arms exist.
- *Argued.* Saddle points, not poor local minima, are the main obstacle to gradient methods in high dimensions (Dauphin et al. 2014, abstract page; the remedy the paper proposes was past the part I read).

### 4b. Spaced showings and rehearsal against forgetting (finding Q2)

- *Shown in people.* The forgetting curve, with an upward jump near 24 hours, was replicated (Murre and Dros 2015, abstract page); the lag effect (better retention when the gap between reviews grows) is described and used in Settles and Meeder (2016, full text), whose "half-life regression" model estimates how long an item stays in memory from past practice and reduced prediction error by more than 45% on Duolingo data, and raised daily engagement 12% in a live test.
- *Shown in networks.* Amiri and others (2017, abstract page) schedule training instances with increasing intervals and report using 34% to 50% of the data per epoch, 2.9 to 4.8 times faster than standard training. Their unit is the training *instance*; ours is the *task*. Replaying stored experience in place of protecting weights reduces forgetting, even with no task labels (Rolnick et al. 2019, abstract page; and its combination with distillation, Buzzega et al. 2020, abstract page). Replaying a generative model's samples (Shin et al. 2017, abstract page) and replaying learned representations (van de Ven and Tolias 2019, round 11 and abstract page today) are the variants for when old data are not kept; the second reports that for the case where the task is not told to the network, regularisation fails and replay is needed. Complementary learning systems (McClelland et al. 1995, full text) is the brain account: a fast store reinstates memories so that the slow store learns them interleaved with others.
- *Preprints, 2026, abstract only.* Kline (2025/2026) finds human-like forgetting curves in small multi-layer networks and schedules reviews from a retention score; Bamnodkar (2025) adds a "probe" that tests recall periodically and reports gains over plain replay on split image benchmarks. Both are what our Q2 does, at a different scale.
- *Optimal schedules.* Tabibian and others (2017/2019, abstract page) treat the review schedule as an optimal control problem for two human memory models.

### 4c. Simple to complex: the curriculum literature

Already covered under conviction 5. Surveys with the older work: Soviany et al. 2022, Narvekar et al. 2020, Hacohen and Weinshall 2019 (round 11). Two further points. First, Zaremba's mixed order and Kotte's replay fix agree with Q2's finding that showing learned tasks again at growing intervals cuts forgetting. Second, Narvekar's survey (round 11) treats *the cost of making the curriculum* as part of the cost; our Q8 finding (the parts cost three times more than they saved) is the same accounting.

### 4d. Output selection (finding Q4)

- *Known in another form: choosing a head.* In continual learning, whether the task identity is *given* or must be *inferred* at test time changes the problem a great deal; with inferred identity, regularisation methods fail and replay seems necessary (van de Ven and Tolias 2019). Our network choosing its own channel is a case where the "head" is inferred; the finding that its choice followed the words of the instruction is the published weakness of that case.
- *Known in another form: how to write an output.* Distributed output codes for classes: Dietterich and Bakiri (1995, abstract page) compare one-output-per-class with distributed output representations and propose error-correcting codes as a new kind. Ordinal regression, where the classes are ordered as the numbers are, is handled by a neural network adapted to ordered categories (Cheng 2007, abstract page; I recall its output coding as a staircase of "greater than k" units, called a thermometer code, but the abstract page does not say so). If that recollection is right, our "ten finger neurons where the answer is how many are on" is that staircase. Classification outputs with cross-entropy scale better than regression onto numbers in deep value learning (Farebrother et al. 2024, abstract page), and DreamerV3 reads numbers through a signed-log transform and categories. Our Q4 result (fingers answered held-back questions slightly worse than the number neuron, 0.92 to 0.94 against 1.00) is a small-scale case that points the other way; it is a different setting and only a few runs, so it does not contradict those papers.

### 4e. Searching for the rules of learning (the owner's decision 3)

*Shown.* A recurrent network can be trained to be the optimiser (Andrychowicz et al. 2016, abstract page), and a general learned optimiser trained on thousands of tasks needs no tuning and often beats hand-designed ones (Metz et al. 2022, VeLO, abstract page). An update rule can be discovered, including what to predict (Oh et al. 2020, abstract page). A loss can be evolved (Houthooft et al. 2018, abstract page). Plasticity rules can be searched in place of weights (Najarro and Risi 2020; Miconi et al. 2018, abstract pages). Whole learning algorithms can be evolved from basic operations (Real et al. 2020, round 11), at heavy cost. A weight-sharing network of tiny recurrent units can express backpropagation and new rules (Kirsch and Schmidhuber 2020, abstract page). A learned optimiser meta-learned for reinforcement learning cut plasticity loss (Goldie et al. 2024, abstract page). *Caution that the papers share:* a searched rule is good on the distribution of tasks it was searched on; the check is on held-out tasks, and the gain shrinks there. For us the task bank is the distribution, so rules must be tested on tasks that were not used in the search, and each task must be true.

---

## 5. Findings Q1 to Q8: known, known in another form, or possibly new

*Written 16 December 2026, about 02:21 UTC, from the headlines of the findings in `wiki/Findings.md` and the sources above. I did not re-run any result.*

| Finding (what it says, in a few words) | Verdict | The published work it meets | What would still be ours |
|---|---|---|---|
| **Q1.** Across 51 links of the task bank, teaching the simpler task first cut the exposures for the complex one on about one link in five, raised them on one in three, and made it more durable on two links; help came where the complex task is the simple task with more items. | **Known in another form.** | Naive curricula sometimes hurt, random orders match curricula (Zaremba 2014; Wu 2020); prerequisite skills help when the structure is there (Chen 2023; Bengio 2009). | The measured table of 51 links with a control; a rate of help (about 1 in 5) is a number the literature does not give for exact tasks. State it as a measurement on our bank. |
| **Q2.** Showing learned tasks again every 25 steps cut slips (a learned task answered wrong again) from 88 to about 20; spacing the showings got most of that for less. | **Known in another form.** | Spacing and the lag effect (Settles 2016; Murre 2015); networks trained on spaced instances (Amiri 2017; Kline 2026 preprint; Bamnodkar 2025 preprint); replay (Rolnick 2019; Kotte 2026 preprint). | Charging for the tests that decide when to show a task again, inside one shared network. Do not present spacing as new. |
| **Q3.** One program with no outside hands learns every task, at 1.4 to 2.5 times the cost of separate networks; shared tasks are half forgotten without practice. | **Known.** | Sharing costs accuracy or forgets unless interleaved or grouped (Standley 2020; McClelland 1995; van de Ven 2019); loss of plasticity (Dohare 2023). | The cost ratio counted in arithmetic done plus rule state (round 11 note: not in published comparisons). |
| **Q4.** A network chose its own output channel with an evaluator that knew only the acceptable forms; learned all 11 taught tasks on 6 of 9 runs; fingers a little worse than the number neuron on held-back questions. | **Known in another form, with one possibly new part.** | Head selection with inferred task identity (van de Ven 2019); thermometer codes and error-correcting output codes (Cheng 2007; Dietterich 1995); classification against regression outputs (Farebrother 2024; DreamerV3). | A network that picks among *meanings* of output under an evaluator that holds only a set of acceptable forms. I did not find that framing. |
| **Q5.** A curvature method cut showings from hundreds or thousands to tens on 30 of 30 tasks but did not raise held-back accuracy; adding two numbers held-back accuracy was 0.00 at every share shown. | **Known in another form.** | Marquardt training is fast on small networks (Hagan and Menhaj 1994; Wang 2026 preprint); optimisers differ in what they generalise to (Wilson 2017); full-batch sharpness (Keskar 2017); low-order bias on unseen inputs (Abbe 2023); fitting random labels (Zhang 2017). | The split of "showings of each question" from "different questions shown" and the per-task table. State it as a measurement. |
| **Q6.** One network of 128 neurons that sets its own gates kept the cost to answer level from 2 to 32 tasks; gates failed to close at 64. | **Known in another form.** | Gating and mixtures of experts (Shazeer 2017; Fedus 2022, round 11); routing collapse (Rosenbaum 2018, round 11). | A flat cost curve at 128 neurons is a small measurement; do not say a mixture of experts arises. |
| **Q7.** Networks holding more of the true quantity behind a task did not help later tasks more or last longer; the qualities of learning did not rise together; the way that learned the rule best lasted least. | **Known in another form (partly); not a test of conviction 3.** | Perfect fit is not learning (Zhang 2017); a Goldilocks zone of weight decay and data for structured representations (Liu 2022); the capacity effect (Frankle 2019, round 11); a single probe is not a world model (Vafa 2024). | The pairing of the qualities (held-back accuracy, durability, forward help) in one table with controls. |
| **Q8.** Connect Four with no search ties a perfect player looking 6 moves ahead and loses to one looking 8; true parts of four in a row cut the games needed about 15 times but cost more than they saved; one network choosing among four games was slower than four separate networks. | **Known in another form.** | Raw policy networks without search are well below search-backed play (Silver 2017, round 11); transfer between game variants (Soemers 2021, round 11); the cost of a curriculum counts (Narvekar 2020, round 11); multi-game networks and forgetting (Rusu 2016, round 11). | The per-part cost accounting. |

Two points about the table. First, nothing in it is "possibly new" without a qualifier, because I only read abstracts for most sources. Second, several verdicts are the same verdict seen from a new side: round twelve did not find a new law, it found where known laws apply to our small exact tasks, and the finding to keep is the *measurement*, not the mechanism.

---

## 6. Ten concrete things to try, each with its source

Each is a *design*, not a result. For each I name the agent of this round whose question it fits, a control, and what would show it wrong.

1. **Frozen predictor plus a tiny searched head** (Ha and Schmidhuber 2018). Train a small network without task answers to predict true hidden quantities (the sum, the order, the carry); freeze it; for a new task, search only the weights of a head with a few hundred parameters by an evolution strategy. Count exposures against an unrelated-task head as control. Agents: `callon`, `embeddings`. Shows wrong if the head needs as many exposures as a network trained from nothing.
2. **Embedding first, then blocked, simple-first teaching** (Flesch et al. 2018). Learn an embedding of the inputs with a generative or predictive objective, then teach tasks one block at a time, and compare forgetting with the same teaching on an untrained network. Agents: `embeddings`, `deepshallow`. Shows wrong if forgetting is no lower.
3. **Mixed stages, not sorted stages** (Zaremba and Sutskever 2014; Kotte 2026). For each simple-to-complex pair of the task bank, compare (a) simple then complex, (b) every stage a mix of some complex questions, (c) all mixed from the start. Count exposures to learn and the share of earlier tasks still answered right. Agents: `callon`, `deepshallow`. Shows wrong if (a) already beats (b) and (c) on the pairs where Q1 found no help.
4. **A task vector that predicts "informs"** (Achille et al. 2019). Compute for each task of the bank a vector from the Fisher information of one small probe network, then check whether the distance between two task vectors predicts the measured exposures in Q1's 51 links, using rank correlation. No new training of the pairs is needed. Agent: `embeddings`. Shows wrong if the correlation is near zero; then say that for exact tasks the vector does not carry it.
5. **A degree curriculum and a low-order test** (Abbe et al. 2023). On parity-like and counting tasks, raise the number of inputs that vary stage by stage; and, for comparison and sum tasks, test the hypothesis that held-back accuracy falls as the number of input digits that must be combined rises. Agent: `deepshallow`. Shows wrong if a task with a high-order rule is learned from a part of its questions.
6. **A weight-decay scan with a progress measure** (Liu et al. 2022; Nanda et al. 2023). Over a range of weight decay and of the share of questions shown, record exposures, held-back accuracy and durability, and a measure that rises before accuracy does (for example the share of the answer that a low-order readout explains). Agent: `deepshallow`. Shows wrong if no setting gives both held-back accuracy and durability above the commonest-answer share.
7. **Half-life scheduling of showings** (Settles and Meeder 2016; Tabibian 2019). Estimate from each task's recent slips a half-life, and show the task again when its predicted recall falls under a threshold. Compare with the fixed growing intervals of Q2 and count the cost of the tests. Agents: `recheck`, `deepshallow`. Shows wrong if slips and cost are no lower than the fixed schedule.
8. **Keep plasticity while growing** (Dohare et al. 2023). In the grow-and-train program, re-initialise a small share of the least-used neurons after each task, and compare exposures to learn the last task with and without it. This is a test of whether "spare room" in Q7 was this effect. Agent: `searchrules`. Shows wrong if there is no difference at a fixed neuron count.
9. **Search with held-out tasks** (Metz et al. 2022; Oh et al. 2020; Real et al. 2020; Ha and Schmidhuber's evolution strategy). Search the rules on some tasks of the bank, test on others not used in the search, and report the drop. A rule found only to fit the search tasks is not a finding. Agent: `searchrules`. Shows wrong if the held-out score falls to the hand-written rules' level.
10. **Write numbers on the answer channel in a staircase or in bins** (Cheng 2007; Farebrother et al. 2024; DreamerV3's signed-log and category outputs). Compare, on the same tasks, a single number neuron, a thermometer staircase, and a signed-log value read through bins, for held-back accuracy on values never shown. Agent: `channels`. Shows wrong if the single number neuron still gives the best held-back accuracy.

Also worth one cheap look: many tiny learners that vote (Hawkins; Monty); a coherence test for any claimed world model (Vafa et al. 2024); and an input rescaling that approaches second-order speed for less work (Rane et al. 2023, preprint) as a cheaper stand-in for Levenberg-Marquardt.

---

## 7. What to stop claiming, or to reword

1. **"Simple first helps."** Say what it needs: the later task uses the earlier one; hard cases stay mixed in; the earlier task is practised (Zaremba 2014; Wu 2020; Rohde and Plaut 1999; Kotte 2026).
2. **"Few exposures" as learning.** Known for a second-order method on small networks; it is fast fitting. Keep to the project's pair: showings of each question and different questions shown, with held-back accuracy.
3. **"Emergent embeddings are a world model."** Keep it as the conviction and test it with a test that can fail (Vafa 2024). The digit order of K2 is one sign.
4. **"Showing learned tasks again is new."** Call it spaced rehearsal.
5. **"Forward help"** needs the unrelated-task control every time (the capacity effect is known).
6. **Thousand Brains and Dreamer.** Say which are argued (the cortex theory) and which are shown (Dreamer at scale; Thousand Brains in simulation on objects). The Thousand Brains project is an early implementation; I found no head-to-head result.

---

## References

Mark: **[F]** full text read (at least the parts cited); **[A]** abstract page; **[S]** abstract seen in a search excerpt, page not opened. All read on 16 December 2026 between 02:12 and 02:22 UTC unless marked "round 11".

**World models and the Thousand Brains**

- D. Ha, J. Schmidhuber (2018). World Models. arXiv:1803.10122. https://arxiv.org/abs/1803.10122 and https://worldmodels.github.io/ **[A, and the project page in part]**
- D. Hafner, T. Lillicrap, J. Ba, M. Norouzi (2020). Dream to Control: Learning Behaviors by Latent Imagination. arXiv:1912.01603. **[A]**
- D. Hafner, T. Lillicrap, M. Norouzi, J. Ba (2021). Mastering Atari with Discrete World Models. arXiv:2010.02193. **[A]**
- D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap (2023). Mastering Diverse Domains through World Models. arXiv:2301.04104. https://arxiv.org/abs/2301.04104 **[A, and the PDF text in part: symlog, free bits, categorical critic]**
- J. Hawkins, M. Lewis, M. Klukas, S. Purdy, S. Ahmad (2019). A Framework for Intelligence and Cortical Function Based on Grid Cells in the Neocortex. Frontiers in Neural Circuits 12:121. https://www.frontiersin.org/articles/10.3389/fncir.2018.00121/full **[F in part: abstract and introduction]**
- M. Lewis, S. Purdy, S. Ahmad, J. Hawkins (2019). Locations in the Neocortex: A Theory of Sensorimotor Object Recognition Using Cortical Grid Cells. Frontiers in Neural Circuits 13:22. https://www.frontiersin.org/articles/10.3389/fncir.2019.00022/full **[F in part: abstract and introduction]**
- J. Hawkins, S. Ahmad (2016). Why Neurons Have Thousands of Synapses, a Theory of Sequence Memory in Neocortex. Frontiers in Neural Circuits 10:23. https://www.frontiersin.org/articles/10.3389/fncir.2016.00023/full **[F in part: abstract and introduction]**
- N. Leadholm and others (2024). The Thousand Brains Project: A New Paradigm for Sensorimotor Intelligence. arXiv:2412.18354. https://arxiv.org/abs/2412.18354 **[A, and the PDF text in part: design principles and wanted properties]**
- G. Hinton (2021). How to represent part-whole hierarchies in a neural network. arXiv:2102.12627. **[A]**
- B. M. Lake, T. D. Ullman, J. B. Tenenbaum, S. J. Gershman (2017). Building Machines That Learn and Think Like People. arXiv:1604.00289. **[A]**
- K. Vafa, J. Y. Chen, J. Kleinberg, S. Mullainathan, A. Rambachan (2024). Evaluating the World Model Implicit in a Generative Model. arXiv:2406.03689. https://arxiv.org/abs/2406.03689 **[A]**

**Emergent embeddings and representations**

- T. Mikolov, K. Chen, G. Corrado, J. Dean (2013). Efficient Estimation of Word Representations in Vector Space. arXiv:1301.3781. **[A]**
- K. Li, A. K. Hopkins, D. Bau, F. Viégas, H. Pfister, M. Wattenberg (2023). Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task. ICLR 2023. arXiv:2210.13382. https://arxiv.org/abs/2210.13382 **[A]**
- N. Nanda, A. Lee, M. Wattenberg (2023). Emergent Linear Representations in World Models of Self-Supervised Sequence Models. arXiv:2309.00941. **[A]**
- W. Gurnee, M. Tegmark (2023). Language Models Represent Space and Time. arXiv:2310.02207. **[A]**
- K. Park, Y. J. Choe, V. Veitch (2023). The Linear Representation Hypothesis and the Geometry of Large Language Models. arXiv:2311.03658. **[A]**
- K. Park, Y. J. Choe, Y. Jiang, V. Veitch (2024). The Geometry of Categorical and Hierarchical Concepts in Large Language Models. arXiv:2406.01506. **[A]**
- M. Huh, B. Cheung, T. Wang, P. Isola (2024). The Platonic Representation Hypothesis. arXiv:2405.07987. https://arxiv.org/abs/2405.07987 **[A]**
- N. Elhage and others (2022). Toy Models of Superposition. arXiv:2209.10652. **[A]**
- Z. Zhong, Z. Liu, M. Tegmark, J. Andreas (2023). The Clock and the Pizza. arXiv:2306.17844. **[A]**
- Z. Liu, O. Kitouni, N. Nolte, E. J. Michaud, M. Tegmark, M. Williams (2022). Towards Understanding Grokking: An Effective Theory of Representation Learning. arXiv:2205.10343. **[A]**
- N. Nanda, L. Chan, T. Lieberum, J. Smith, J. Steinhardt (2023). Progress measures for grokking via mechanistic interpretability. arXiv:2301.05217. **[A]**
- E. J. Michaud, Z. Liu, U. Girit, M. Tegmark (2023). The Quantization Model of Neural Scaling. arXiv:2303.13506. **[A]**
- C. J. Cueva, X.-X. Wei (2018). Emergence of grid-like representations by training recurrent neural networks to perform spatial localization. arXiv:1803.07770. **[A]**
- J. C. R. Whittington, J. Warren, T. E. J. Behrens (2021). Relating transformers to models and neural representations of the hippocampal formation. arXiv:2112.04035. **[A]**
- J. C. R. Whittington, T. H. Muller, S. Mark, G. Chen, C. Barry, N. Burgess, T. E. J. Behrens (2020). The Tolman-Eichenbaum Machine. Cell 183. bioRxiv preprint https://www.biorxiv.org/content/10.1101/770495v2.full **[A and the start of the introduction; the Cell version not opened]**
- T. E. J. Behrens and others (2018). What Is a Cognitive Map? Organizing Knowledge for Flexible Behavior. Neuron 100(2). https://www.cell.com/neuron/fulltext/S0896-6273(18)30856-0 **[S: abstract in a search excerpt; the page itself was not opened]**
- A. O. Constantinescu, J. X. O'Reilly, T. E. J. Behrens (2016). Organizing conceptual knowledge in humans with a gridlike code. Science 352:1464. https://www.science.org/doi/abs/10.1126/science.aaf0941 **[S]**
- A. Achille and others (2019). Task2Vec: Task Embedding for Meta-Learning. arXiv:1902.03545. **[A]** (round 11 also listed)

**Curricula, order and memorising**

- Y. Bengio, J. Louradour, R. Collobert, J. Weston (2009). Curriculum Learning. ICML 2009. https://ronan.collobert.com/pub/matos/2009_curriculum_icml.pdf **[F]**
- J. L. Elman (1993). Learning and development in neural networks: the importance of starting small. Cognition 48:71-99. https://www.coli.uni-saarland.de/crocker/Teaching/Connectionist/Cognition93-Elman.pdf **[F in part: the opening and the first section]**
- D. L. T. Rohde, D. C. Plaut (1999). Language acquisition in the absence of explicit negative evidence: how important is starting small? Cognition 72:67-109. https://www.cnbc.cmu.edu/~plaut/papers/pdf/RohdePlaut99Cog.startingSmall.pdf **[F in part: abstract and introduction]**
- W. Zaremba, I. Sutskever (2014). Learning to Execute. arXiv:1410.4615. https://arxiv.org/pdf/1410.4615 **[F in part: the curriculum strategies and results]**
- X. Wu, E. Dyer, B. Neyshabur (2020). When Do Curricula Work? arXiv:2012.03107. **[A]**
- E. Abbe, S. Bengio, A. Lotfi, K. Rizk (2023). Generalization on the Unseen, Logic Reasoning and Degree Curriculum. arXiv:2301.13105. **[A]**
- M. F. Chen, N. Roberts, K. Bhatia, J. Wang and others (2023). Skill-it! A Data-Driven Skills Framework for Understanding and Training Language Models. arXiv:2307.14430. **[A]**
- T. Flesch, J. Balaguer, R. Dekker, H. Nili, C. Summerfield (2018). Comparing continual task learning in minds and machines. PNAS 115(44):E10313. https://pmc.ncbi.nlm.nih.gov/articles/PMC6217400/ **[F in part: significance statement, abstract and the first page]**
- I. Papadimitriou, D. Jurafsky (2020). Learning Music Helps You Read. arXiv:2004.14601. **[A]** (not used for a claim above, listed because it shows structure in non-language data transfers; remove if unwanted)
- Z. Sun and others (2024). Easy-to-Hard Generalization. arXiv:2403.09472. **[A]** (not used for a claim above)
- V. Kotte (2026, preprint). Order, Exposure, or Support? Disentangling Curriculum Effects on Grokking. arXiv:2612.13412. **[A]**
- S. Kasliwal (2026, preprint). Algorithmic Scratchpads and Curriculum Staging for Arithmetic Reasoning in Tiny Transformers. arXiv:2610.09003. **[A]**
- D. Magiera, C. Wiebel-Herboth, F. Jäkel (2026, preprint). Teaching a Minimalist Machine to Discover Recursive Programs for Arithmetic. arXiv:2610.06304. **[A]**
- C. Zhang and others (2017). Understanding deep learning requires rethinking generalization. arXiv:1611.03530. **[A]**
- D. Arpit and others (2017). A Closer Look at Memorization in Deep Networks. arXiv:1706.05394. **[A]**
- P. Nakkiran and others (2019). Deep Double Descent. arXiv:1912.02292. **[A]**
- V. Feldman (2019). Does Learning Require Memorization? A Short Tale about a Long Tail. arXiv:1906.05271. **[A]**
- M. Crawshaw (2020). Multi-Task Learning with Deep Neural Networks: A Survey. arXiv:2009.09796. **[A]**

**Second-order training**

- M. T. Hagan, M. B. Menhaj (1994). Training feedforward networks with the Marquardt algorithm. IEEE Trans. Neural Networks 5(6):989-993. https://ieeexplore.ieee.org/document/329697 **[S]**
- J. Martens (2010). Deep learning via Hessian-free optimization. ICML 2010. https://icml.cc/Conferences/2010/papers/458.pdf **[F in part: abstract and introduction]**
- J. Martens, R. Grosse (2015). Optimizing Neural Networks with Kronecker-factored Approximate Curvature. arXiv:1503.05671. **[A]**
- V. Gupta, T. Koren, Y. Singer (2018). Shampoo. arXiv:1802.09568. **[A]**
- R. Anil, V. Gupta, T. Koren, K. Regan, Y. Singer (2020). Scalable Second Order Optimization for Deep Learning. arXiv:2002.09018. **[A]**
- N. Vyas and others (2024). SOAP. arXiv:2409.11321. **[A]**
- Y. Dauphin and others (2014). Identifying and attacking the saddle point problem. arXiv:1406.2572. **[A]**
- A. C. Wilson, R. Roelofs, M. Stern, N. Srebro, B. Recht (2017). The Marginal Value of Adaptive Gradient Methods in Machine Learning. arXiv:1705.08292. **[A]**
- N. S. Keskar and others (2017). On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima. arXiv:1609.04836. **[A]**
- X. Wang, J. Barthélemy, J. Taylor (2026, preprint). Scalable Levenberg-Marquardt Training Framework for Deep Learning. arXiv:2610.22925. **[A]**
- C. Rane, K. Tyagi and others (2023, preprint). Optimal Input Gain: All You Need to Supercharge a Feed-Forward Neural Network. arXiv:2303.17732. **[A]**

**Spacing, rehearsal and continual learning**

- B. Settles, B. Meeder (2016). A Trainable Spaced Repetition Model for Language Learning. ACL 2016. https://aclanthology.org/P16-1174.pdf **[F]**
- H. Amiri and others (2017). Repeat before Forgetting: Spaced Repetition for Efficient and Effective Training of Neural Networks. EMNLP 2017. https://aclanthology.org/D17-1255/ **[A]**
- B. Tabibian, U. Upadhyay, A. De, A. Zarezade and others (2017/2019). Optimizing Human Learning / Enhancing human learning via spaced repetition optimization. arXiv:1712.01856. **[A]**
- J. M. J. Murre, J. Dros (2015). Replication and Analysis of Ebbinghaus' Forgetting Curve. PLoS ONE 10(7):e0120644. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0120644 **[A]**
- J. L. McClelland, B. L. McNaughton, R. C. O'Reilly (1995). Why there are complementary learning systems in the hippocampus and neocortex. Psychological Review 102:419. https://web.stanford.edu/~jlmcc/papers/McCMcNaughtonOReilly95.pdf **[F in part: the section on interleaved learning]**
- D. Rolnick, A. Ahuja, J. Schwarz, T. Lillicrap and others (2019). Experience Replay for Continual Learning. arXiv:1811.11682. **[A]**
- P. Buzzega and others (2020). Dark Experience for General Continual Learning. arXiv:2004.07211. **[A]**
- H. Shin, J. K. Lee, J. Kim, J. Kim (2017). Continual Learning with Deep Generative Replay. arXiv:1705.08690. **[A]**
- G. M. van de Ven, A. S. Tolias (2019). Three scenarios for continual learning. arXiv:1904.07734. **[A today; round 11 also]**
- S. Dohare, J. F. Hernandez-Garcia, P. Rahman, A. R. Mahmood (2023). Maintaining Plasticity in Deep Continual Learning. arXiv:2306.13812. **[A]**
- D. Kline (2025, preprint). Human-like Forgetting Curves in Deep Neural Networks. arXiv:2506.12034. **[A]**
- P. Bamnodkar (2025, preprint). Task-Focused Consolidation with Spaced Recall. arXiv:2507.21109. **[A]**
- Q. Liu, L. Wu, D. Wang (2019). Splitting Steepest Descent for Growing Neural Architectures. arXiv:1910.02366. **[A]**
- L. Wu, B. Liu, P. Stone, Q. Liu (2020). Firefly Neural Architecture Descent. arXiv:2102.08574. **[A]**

**Output form**

- T. G. Dietterich, G. Bakiri (1995). Solving Multiclass Learning Problems via Error-Correcting Output Codes. JAIR 2. arXiv:cs/9501101. **[A]**
- J. Cheng (2007). A neural network approach to ordinal regression. arXiv:0704.1028. **[A]**
- J. Farebrother and others (2024). Stop Regressing: Training Value Functions via Classification for Scalable Deep RL. arXiv:2403.03950. **[A]**

**Searching for learning rules**

- M. Andrychowicz and others (2016). Learning to learn by gradient descent by gradient descent. arXiv:1606.04474. **[A]**
- L. Metz and others (2022). VeLO. arXiv:2211.09760. **[A]**
- J. Oh and others (2020). Discovering Reinforcement Learning Algorithms. arXiv:2007.08794. **[A]**
- R. Houthooft and others (2018). Evolved Policy Gradients. arXiv:1802.04821. **[A]**
- E. Najarro, S. Risi (2020). Meta-Learning through Hebbian Plasticity in Random Networks. arXiv:2007.02686. **[A]**
- T. Miconi, J. Clune, K. O. Stanley (2018). Differentiable plasticity. arXiv:1804.02464. **[A]**
- L. Kirsch, J. Schmidhuber (2020). Meta Learning Backpropagation And Improving It. arXiv:2012.14905. **[A]**
- A. D. Goldie and others (2024). Can Learned Optimization Make Reinforcement Learning Less Difficult? arXiv:2407.07082. **[A]**

**Opened in round eleven, cited here without reopening** (links in `docs/related-work-draft.md`): Standley et al. 2020; Zamir et al. 2018; Fifty et al. 2021; Soviany et al. 2022; Narvekar et al. 2020; Hacohen and Weinshall 2019; Rusu et al. 2016; Real et al. 2020; Power et al. 2022; Varma et al. 2023; Zhang et al. 2017 (reopened above); Frankle and Carbin 2019 ("also opened" list); Silver et al. 2017; Soemers et al. 2021; Shazeer et al. 2017; Fedus et al. 2022; Rosenbaum et al. 2018; Bengio et al. 2003.

## Not opened

Each is cited above only as a pointer, or not cited. A person should open them.

- R. Caruana (1997). Multitask Learning. Machine Learning 28 (round 11 also did not open it).
- N. Cepeda and others (2006). Distributed practice in verbal recall tasks. Psychological Bulletin 132 (known only from the reference list of Settles and Meeder).
- H. Ebbinghaus (1885), the original forgetting-curve work (known only through Murre and Dros and Settles and Meeder).
- J. Hawkins (2021). *A Thousand Brains: A New Theory of Intelligence* (the book). I read three of the papers and the white paper in part, not the book.
- Y. LeCun (2022). A Path Towards Autonomous Machine Intelligence (world model plus joint-embedding predictive architecture). Not searched for.
- O. Levy, Y. Goldberg (2014). Neural word embedding as implicit matrix factorization. Not opened.
- The Cell version of Whittington et al. 2020; the journal pages of Behrens et al. 2018, Constantinescu et al. 2016, Hagan and Menhaj 1994 and PubMed (blocked by the fetch tool); the text of Tabibian et al. 2019 beyond the abstract.
- R. Rohde and D. Plaut's 1997 conference version; G. Marcus's 1999 commentary on Rohde and Plaut.
- The results sections of the 2026 preprints, which I did not read.
