# Reading, round four (open-weights)

No source was opened this round; everything below is from memory and should be checked
before it is quoted.

- **McClelland, McNaughton and O'Reilly (1995), "Why there are complementary learning
  systems in the hippocampus and neocortex".** Claims that a slow-learning system with
  shared representations can only take in new knowledge without wrecking old knowledge if
  the new is interleaved with replay of the old. Suggests: periodic joint re-teaching
  (our "joint" arms) and mixed lessons. Our ow004 is consistent with it: only joint
  re-teaching moved old tasks onto newer shared nodes.
- **Rusu et al. (2016), "Progressive neural networks".** Freeze each old column, give each
  new task a new column that reads the old ones. This is our freezing arm. It never forgets
  but grows without bound, which is what ow002 shows failing at a fixed size.
- **Kirkpatrick et al. (2017), "Overcoming catastrophic forgetting" (elastic weight
  consolidation).** Graded protection: each weight is pulled back towards its old value in
  proportion to how much old tasks need it. A middle path between our freeze (infinite
  pull) and open (no pull). Not tested here; a natural next arm.
- **Rolnick et al. (2019), "Experience replay for continual learning"; and prioritised
  replay (Schaul et al. 2016).** Replaying the samples with the largest error first.
  Our "mixed, lowest accuracy" timetable is the task-level version, and it was the best
  timetable in ow003.
- **Fahlman and Lebiere (1990), cascade-correlation.** Hidden nodes that read earlier
  hidden nodes, frozen once trained. Our ow005 cascade.
