# Continual Learning: Problem Formulations, Settings, Benchmarks and Evaluation Protocols (state as of Dec 2026)

Source notes. [BG] = background material from before 2023, included to anchor the definitions. [CUR] = current material from 2023 to 2026. A few classic references come from known arXiv IDs rather than pages opened in this session; they are flagged "(not fetched this session)".

## Q1. Standard scenarios and their formal definitions

### Takeaway
The canonical taxonomy is still van de Ven et al.'s three scenarios: task-, domain- and class-incremental learning. Each is defined by what the model must infer at test time. Around that core, the field has added axes for data presentation: offline vs online/one-pass, task boundaries given vs task-free, disjoint vs blurry/stochastic class overlap, few-shot, unlabeled test-time streams, and continual pre-training of foundation models. From 2024 onward the frame has moved from "incremental classification from scratch" to "continually adapting a pretrained foundation model", and from 2025 to "agents and LLMs that learn after deployment".

### Cited Findings
- [BG] **Three scenarios (TIL / DIL / CIL).** The model sees a sequence of contexts or tasks t = 1..T, each with data D_t.
  - **Task-incremental (TIL):** the task identity is given at test time, so multi-head setups are allowed.
  - **Domain-incremental (DIL):** the output space is the same in every task, the input distribution shifts, and the task identity is neither given nor needed.
  - **Class-incremental (CIL):** new classes arrive in each task, and at test time the model must both identify the task and tell classes apart across all tasks seen so far, without a task ID.
  - CIL is by far the hardest. Regularization methods such as EWC and SI fail on it, while replay-based methods do well.
  - Sources: [van de Ven, Tuytelaars & Tolias, "Three types of incremental learning", Nature Machine Intelligence 2022](https://www.nature.com/articles/s42256-022-00568-3); original preprint ["Three scenarios for continual learning", arXiv 1904.07734 (2019)](https://arxiv.org/abs/1904.07734) (not fetched this session).
- [CUR] **Wang et al.'s scenario taxonomy.** The TPAMI 2024 survey generalizes these scenarios:
  - It adds instance-incremental (IIL), task-free CL (TFCL), online CL (OCL), blurred boundary CL (BBCL) and continual pre-training (CPT).
  - It defines CL formally as learning from a sequence of data distributions (D_t) with input X_t, labels Y_t and optional task ID.
  - It frames the goal as balancing stability against plasticity, plus intra-task and inter-task generalization, under resource efficiency.
  - Source: [Wang, Zhang, Su & Zhu, "A Comprehensive Survey of Continual Learning: Theory, Method and Application", TPAMI 2024, arXiv 2302.00487](https://arxiv.org/abs/2302.00487) (not fetched this session; the taxonomy is summarized from the paper).
- [BG] **Task-free / task-agnostic CL.** There are no task boundaries during training: the model gets a non-stationary stream and must decide for itself when and how to consolidate. Source: [Aljundi, Kelchtermans & Tuytelaars, "Task-Free Continual Learning", CVPR 2019, arXiv 1812.03596](https://arxiv.org/abs/1812.03596) (not fetched this session).
- [BG] **Online CL with blurry boundaries and anytime inference (i-Blurry).**
  - Online means single-pass. i-Blurry mixes "disjoint" classes with "blurry" classes that appear across tasks.
  - It requires anytime inference, so the model is evaluated at any point in the stream, and it introduces the A_AUC metric (area under the accuracy-vs-samples curve).
  - Source: [Koh et al., ICLR 2022, arXiv 2110.10031](https://arxiv.org/pdf/2110.10031.pdf).
- [CUR] **Si-Blurry (stochastic incremental blurry).**
  - The setting first splits classes at random into disjoint and blurry groups.
  - The number of classes per task is sampled at random, so tasks are not uniform.
  - A random proportion of blurry-class samples, set by the blurry sample ratio, is shuffled across tasks regardless of task boundaries.
  - The authors name the main challenges as inter-task and intra-task forgetting plus class imbalance.
  - Later work treats Si-Blurry as an online, one-pass instance of "generalized CIL" (GCIL).
  - Sources: [Moon et al., ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Moon_Online_Class_Incremental_Learning_on_Stochastic_Blurry_Task_Boundary_via_ICCV_2023_paper.pdf); [Advancing Prompt-Based Methods for Replay-Independent General CL, arXiv 2503.00677](https://arxiv.org/pdf/2503.00677).
- [BG] **Few-shot class-incremental learning (FSCIL).**
  - A large base session is followed by N-way K-shot incremental sessions; 5-way 5-shot on CIFAR-100, miniImageNet and CUB-200 is typical.
  - The model must learn new classes from very few examples without forgetting old ones or overfitting.
  - Source: [Tao et al., "Few-Shot Class-Incremental Learning", CVPR 2020, arXiv 2004.10956](https://arxiv.org/abs/2004.10956) (not fetched this session).
- [BG] **Continual test-time adaptation (CTTA).**
  - A source-pretrained model is adapted online, without labels, to a stream of shifting target domains, for example a sequence of CIFAR-10-C/ImageNet-C corruptions.
  - Each test batch is predicted and then used to update the model, which risks error accumulation and forgetting of source knowledge.
  - Source: [Wang et al., "Continual Test-Time Domain Adaptation" (CoTTA), CVPR 2022, arXiv 2203.13591](https://arxiv.org/abs/2203.13591) (not fetched this session).
  - By 2025-26 the term overlaps with "test-time continual learning" for agents; NeurIPS 2026 held a "Workshop on Towards Test-Time Continual Learning Agents" ([NeurIPS 2026 AgentCL page](https://neurips.cc/virtual/2026/165593)).
- [CUR] **Continual pre-training (CPT) / continual fine-tuning (CFT) of foundation models.**
  - Bell et al. (2025) organize the future of CL around three directions: continual pre-training, continual fine-tuning, and "continual compositionality and orchestration", meaning composing modules and agents.
  - Source: [Bell et al., "The Future of Continual Learning in the Era of Foundation Models: Three Key Directions", arXiv 2506.03320](https://arxiv.org/abs/2506.03320v1).
  - LLM-specific surveys use a parallel split into continual pre-training, continual instruction tuning / fine-tuning, and continual alignment: [Shi et al., arXiv 2404.16789](https://arxiv.org/html/2404.16789v3); [Chen et al., "Continual Learning in LLMs: Methods, Challenges, and Opportunities", arXiv 2603.12658 (Mar 2026)](https://arxiv.org/html/2603.12658).
- [CUR] **Time-incremental and data-incremental settings.** Prabhu et al. study class-, data- and time-incremental settings under a fixed per-step compute budget. Source: [Prabhu et al., "Computationally Budgeted Continual Learning: What Does Matter?", CVPR 2023, arXiv 2303.11165](https://arxiv.org/abs/2303.11165v2).
- [CUR] **Generalizing beyond classification.** A 20-author position paper argues the field is over-focused on incremental classification. It names three open challenges:
  - (C1) the nature of continuity in learning problems, which calls for formalizing temporal dynamics as distribution processes;
  - (C2) choosing similarity spaces and metrics;
  - (C3) learning objectives beyond classification, such as density estimation and generative objectives.

  Source: [Mitchell et al., "Continual Learning Should Move Beyond Incremental Classification", arXiv 2502.11927 (Feb 2025)](https://arxiv.org/abs/2502.11927).
- [CUR] **Three levels of CL in deployed AI systems.**
  - CL1: in-context.
  - CL2: storage/memory-based, for example RAG or agent memory.
  - CL3: parameter-based.

  Source: [Pacchiardi et al., "Continual Learning Requires Evaluating Trajectories", Zenodo, May 2026](https://cl-eval.github.io/).
- [CUR] **Memory now spans parameters, retrieval (RAG) and context tokens.** The Dagstuhl 2025 seminar proposes periodically distilling in-context knowledge into parameters. Source: [Dagstuhl Seminar 25432 report, "Deep Continual Learning in the Foundation Model Era" (Oct 2025)](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html).

### Inferences
- **2019-2021.** The settings were defined by what is hidden at test time (TIL/DIL/CIL) and by memory limits.
- **2022-2023.** They were defined more by how data arrives (online, blurry, anytime, real-time) and by compute.
- **2024-2026.** They are defined more by the starting point (a pretrained foundation model) and by where knowledge lives (weights vs retrieval store vs context).
- Today a "CL setting" is best specified along several axes:
  - starting model (scratch or pretrained);
  - task-ID availability;
  - whether boundaries are known;
  - class overlap or recurrence (disjoint, blurry, Si-Blurry);
  - passes over the data (offline or online);
  - label availability (supervised, few-shot, unlabeled/TTA);
  - resource budget (memory, compute, latency);
  - knowledge locus (parametric, external memory, in-context).
- CIL remains the default academic benchmark setting, but position papers from 2025-26 consider it narrow.

### Gaps
- I did not fetch the full Wang et al. TPAMI text, so its exact formal notation for each scenario is not reproduced here.
- I found no single 2025-26 paper that gives a unified formal definition covering both parametric and agent-memory CL; the trajectory paper is conceptual and gives no formulas.

## Q2. Metrics and their known flaws

### Takeaway
The standard metrics remain average accuracy after the final task, average forgetting, and BWT/FWT. Online settings use anytime or online accuracy and A_AUC. The best-documented flaws:
- task-end evaluation hides transient forgetting (the "stability gap");
- online accuracy can be gamed by exploiting label correlation;
- per-scenario hyperparameter tuning inflates results;
- compute is ignored;
- output-level forgetting misses representation-level forgetting;
- full re-evaluation is infeasible for foundation models.

### Cited Findings
- [BG] **Accuracy matrix and transfer metrics.**
  - Let R_{i,j} be accuracy on task j after training on task i.
  - Average accuracy: ACC = (1/T) Σ_j R_{T,j}.
  - Backward transfer: BWT = (1/(T−1)) Σ_{j<T} (R_{T,j} − R_{j,j}).
  - Forward transfer: FWT = (1/(T−1)) Σ_{j>1} (R_{j−1,j} − b̄_j), where b̄_j is the accuracy of a random initialization.
  - Source: [Lopez-Paz & Ranzato, GEM, NeurIPS 2017, arXiv 1706.08840](https://arxiv.org/abs/1706.08840) (not fetched this session).
- [BG] **Forgetting measure.** Forgetting for task j is the maximum previous accuracy on j minus its current accuracy, averaged over tasks; intransigence measures inability to learn new tasks. Source: [Chaudhry et al., RWalk, ECCV 2018, arXiv 1801.10112](https://arxiv.org/abs/1801.10112) (not fetched this session).
- [BG] **Anytime evaluation, A_AUC.** This is the area under the accuracy curve measured throughout the stream, which rewards fast learning and inference at any time. Source: [Koh et al., ICLR 2022](https://arxiv.org/pdf/2110.10031.pdf).
- [CUR] **Flaw: task-end evaluation hides the "stability gap".**
  - Common methods suffer substantial forgetting when they start learning a new task. The forgetting is temporary and is followed by recovery. It goes unseen because models are evaluated only after each task.
  - Replay, constraint-based replay, distillation and parameter regularization are all affected, across class-, task- and domain-incremental benchmarks. The gap grows as tasks become more dissimilar.
  - The authors propose per-iteration continual evaluation and worst-case metrics (min-ACC, WC-ACC).
  - Source: [De Lange, van de Ven & Tuytelaars, ICLR 2023, arXiv 2205.13452](https://arxiv.org/abs/2205.13452v2).
  - Follow-ups: [Harun & Kanan, TMLR 2024](https://arxiv.org/pdf/2205.13452) (as cited in search results), and the stability gap in continual RL ([arXiv 2611.26252](https://arxiv.org/pdf/2611.26252)).
- [CUR] **Flaw: online accuracy rewards spurious label correlations.**
  - Online accuracy is accuracy on the next few incoming samples. "Blind" classifiers that ignore the input can score unrealistically high on it by exploiting label correlations in the stream.
  - The proposed fix is near-future accuracy: evaluate S steps ahead, so a blind classifier falls to chance.
  - Existing OCL methods reach high online accuracy while keeping little useful information.
  - Source: [Hammoud et al., "Rapid Adaptation in Online CL: Are We Evaluating It Right?", ICCV 2023, arXiv 2305.09275](https://arxiv.org/pdf/2305.09275).
- [CUR] **Flaw: evaluation ignores training time and compute.**
  - Under a real-time protocol the stream keeps arriving while the model trains, so slow methods skip data.
  - On CLOC (39M images), simple experience replay beats all the OCL methods considered, including ACE.
  - Source: [Ghunaim et al., "Real-Time Evaluation in Online CL: A New Hope", CVPR 2023 highlight, arXiv 2302.01047](https://arxiv.org/abs/2302.01047v3).
- [CUR] **Flaw: hyperparameters tuned on the test scenario.**
  - The conventional protocol tunes hyperparameters on the same scenario it reports on, which overstates CL ability.
  - GTEP tunes on one dataset and evaluates on another with the same scenario configuration.
  - Across more than 8,000 experiments, most SOTA CIL algorithms (with and without pretrained models) failed to reach their reported performance.
  - Source: [Cha & Cho, "Hyperparameters in Continual Learning: A Reality Check", TMLR 2025, arXiv 2403.09066](https://arxiv.org/abs/2403.09066).
- [CUR] **Flaw: plasticity is under-measured.**
  - Standard deep learning gradually loses plasticity under long continual training, until it learns no better than a shallow network. This was shown on ImageNet and RL.
  - Plasticity is maintained only by continually injecting diversity, for example continual backprop, which reinitializes low-utility units.
  - Implication for metrics: you need long sequences and metrics on new-task learnability, not just forgetting.
  - Source: [Dohare et al., Nature 632 (2024) 768-774, arXiv 2306.13812](https://arxiv.org/abs/2306.13812v3).
- [CUR] **Flaw: output-level forgetting metrics miss representation forgetting.** Dagstuhl 2025 talks:
  - van de Ven, "How to look at forgetting?": feature forgetting, measured relative to what was learned, can be as severe as output-level forgetting.
  - Carta, "The Myth of Catastrophic Forgetting": calls for better measures of representation forgetting.
  - Prabhu: open problem of measuring retention and transfer at the sample level.
  - Kanan: the goal should be maximizing retained competence and forward transfer per unit of compute, not minimizing forgetting.
  - Hess: partial observability creates a real deficit relative to joint training, which is the usual upper bound.

  Source: [Dagstuhl 25432 report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html).
- [CUR] **Flaw: re-evaluating old tasks is infeasible for foundation models.**
  - Evaluation can cost more than the fine-tuning itself, and forgetting is "less visible".
  - Proposals:
    - reduced evaluation suites that still cover broad capabilities;
    - inferring forgetting from changes in parameters or representations;
    - compute-efficient protocols, such as shorter sequences or proxy datasets.
  - Source: [Dagstuhl 25432 report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html).
- [CUR] **Energy and efficiency.** Bagdanov (Dagstuhl 2025) argues there is still no systematic comparison of efficiency-accuracy trade-offs that includes energy use. [Dagstuhl 25432](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
- [CUR] **Flaw: point-in-time evaluation of deployed systems.**
  - Released systems are evaluated as fixed checkpoints. Pacchiardi et al. argue evaluation "should be centred on behavioural trajectories".
  - Failure modes to track: guardrail degradation, propensity cross-contamination, unbalanced specialisation, and capability degradation.
  - Proposed components: trajectory-elicitation sandboxes, and predictive monitors that forecast behaviour at several horizons with calibrated uncertainty.
  - Source: [Pacchiardi et al., May 2026](https://cl-eval.github.io/).

### Inferences
- A metric suite consistent with 2023-26 critiques would include:
  - final ACC/forgetting;
  - continual (per-iteration) worst-case accuracy;
  - near-future or anytime accuracy for online settings;
  - a plasticity/learnability measure over long horizons;
  - compute (FLOPs or wall-clock) and memory accounting;
  - cross-dataset hyperparameter transfer.
- BWT/FWT alone are increasingly considered insufficient.
- For LLMs and agents, metrics are moving toward capability-specific retention (facts vs reasoning vs safety behaviours) and trajectory-level monitoring. No standard metric set has emerged yet.

### Gaps
- I did not find a 2025-26 consensus paper that proposes one replacement metric suite. Proposals are fragmented.
- Exact formulas for the "plasticity" metrics in recent papers (for example Harun & Kanan's continual knowledge gap) were not fetched.

## Q3. Dominant benchmarks and recent critiques

### Takeaway
Vision CL is still dominated by Split CIFAR-10/100, (Split) Tiny-ImageNet, ImageNet-Subset/1k, and, for pretrained-model CL, ImageNet-R, ImageNet-A, CUB, OmniBenchmark, VTAB and DomainNet. CORe50 serves as a DIL/NI benchmark, and CLOC and CGLM as large-scale online/temporal streams. LLM CL uses TRACE and similar task sequences, plus temporal corpora for continual pre-training. The main critique from 2022 to 2025 is that pretrained-model CL benchmarks are saturated and contaminated: simple baselines on frozen features match SOTA, and leakage between pretraining data and benchmarks inflates results.

### Cited Findings
- [BG] **CLOC.** 39M time-stamped, geolocated images with 712 classes; used for online, time-ordered CL. Sources: [Cai, Sener & Koltun, ICCV 2021, arXiv 2108.09020](https://arxiv.org/abs/2108.09020) (not fetched this session); size from [Prabhu et al. arXiv 2305.09253](https://arxiv.org/abs/2305.09253v2).
- [CUR] **CGLM (Continual Google Landmarks).** 580K images with 10,788 classes. A simple kNN on a fixed pretrained extractor, with all data stored, outperforms existing OCL methods by more than 20% accuracy on CLOC and CGLM. This questions the memory-constrained premise. Source: [Prabhu et al., "Online CL Without the Storage Constraint", arXiv 2305.09253](https://arxiv.org/abs/2305.09253v2).
- [CUR] **Budgeted CL.** Under a fixed per-step compute budget on ImageNet2K and CGLM, most CL methods (sampling strategies, distillation losses, partial fine-tuning) are too computationally expensive. Simple baselines win. Sources: [Prabhu et al., CVPR 2023, arXiv 2303.11165](https://arxiv.org/abs/2303.11165v2); [BudgetCL code](https://github.com/drimpossible/BudgetCL/blob/main/README.md). The semi-supervised extension DietCL uses ImageNet10k, CLOC and CGLM ([arXiv 2404.12766](https://www.arxiv.org/pdf/2404.12766)).
- [CUR] **Pretrained-model saturation.**
  - A nearest-neighbour (NCM) baseline on pretrained features is competitive with sophisticated SOTA methods that use the same pretrained models. Benchmarks must be "sufficiently challenging and different from the data distributions employed for pretrained models". [Janson et al., arXiv 2210.04428](https://arxiv.org/pdf/2210.04428)
  - Pretrained models with simple fine-tuning reach SOTA on existing CL benchmarks because pretraining and benchmark distributions overlap, so these benchmarks cannot study continual representation learning. [Galashov et al., CoLLAs 2023, PMLR v232](https://proceedings.mlr.press/v232/galashov23a/galashov23a.pdf)
  - Zhou et al.'s APER/ADAM shows that a prototype classifier on frozen pretrained features is a strong CIL baseline, and introduces ImageNet-A, ObjectNet, OmniBenchmark and VTAB CIL splits with larger domain gaps. [Zhou et al., "Revisiting CIL with Pre-Trained Models: Generalizability and Adaptivity are All You Need", IJCV 2024, arXiv 2303.07338](https://arxiv.org/abs/2303.07338) (not fetched this session).
- [CUR] **Leakage.**
  - CLIP and full-ImageNet-pretrained backbones leak information about CIFAR/Tiny-ImageNet classes in both features and labels. L2P performs extremely well with full-ImageNet pretraining but "drops greatly" when overlapping classes are removed.
  - Kim et al.'s protocol pretrains on 611 ImageNet classes after removing 389 similar or identical classes.
  - Some 2025 papers adopt this protocol and rerun experiments to rule out leakage.
  - Sources: [summarized in arXiv 2503.00677](https://arxiv.org/pdf/2503.00677); [Kim et al. "Learnability and Algorithm for CL", arXiv 2306.12646](https://arxiv.org/pdf/2306.12646).
- [CUR] **What drives rehearsal-free PTM methods.** In a CoLLAs 2024 analysis, fine-tuning is the crucial shared driver of performance, and prompt/adapter variations on top give diminishing returns. Calibration issues are benchmark-specific and disproportionately affect parametric methods. Source: search summary of [Springer MLJ s10994-024-06524-z / related](https://link.springer.com/10.1007/s10994-024-06524-z). Attribution is uncertain: the search snippet mixed sources, so verify before citing.
- [CUR] **Static benchmarks are saturated; dynamic benchmarking.**
  - CLDyB (Chen et al., 2025) frames benchmark construction as a Markov decision process and uses MCTS to find task sequences that are hard for a given CL method.
  - It cites saturation of static benchmarks and concern about pretraining contamination.
  - Jointly searched sequences generalize across methods, and existing PTM-CL methods "tend to perform poorly" on them.
  - Source: [CLDyB, arXiv 2503.04655](https://arxiv.org/abs/2503.04655v2).
- [CUR] **Time-continual multimodal benchmark.** TiC-CLIP (TiC-DataComp, years 2014-2022) is used to evaluate continual pre-training of CLIP across time. Source: [Garg et al., ICLR 2024, arXiv 2310.16226](https://arxiv.org/abs/2310.16226) (not fetched this session).
- [CUR] **LLM CL benchmarks.**
  - TRACE contains 8 diverse task datasets (domain QA, multilingual, code, math) for continual instruction tuning. It measures both target-task performance and degradation of general ability and instruction following.
  - Source: [Wang et al., TRACE, arXiv 2310.06762](https://arxiv.org/abs/2310.06762) (not fetched this session).
  - Surveys list further continual instruction-tuning and continual pre-training benchmarks: [Shi et al. 2404.16789](https://arxiv.org/html/2404.16789v3); [CL for Generative AI survey, arXiv 2506.13045](https://arxiv.org/html/2506.13045v4).
- [CUR] **Agent CL benchmarks (2024-2026).**
  - StreamBench (2024): agents improve over a stream of inputs with feedback. [arXiv 2406.08747](https://arxiv.org/pdf/2406.08747)
  - Evo-Memory (Nov 2025): a streaming benchmark for self-evolving agent memory that tests more than ten memory modules. [arXiv 2511.20857](https://arxiv.org/abs/2511.20857v1)
  - AgentCL (NeurIPS 2026 workshop): argues naive task streams cannot tell memory designs apart, builds compositional streams with intended reuse, and finds that naive/held-out settings can expose memory-induced degradation. [NeurIPS 2026](https://neurips.cc/virtual/2026/165593)
  - CL-Bench (NeurIPS 2026): stateful real-world environments across six expert-validated domains, including concept drift such as a DB migration that invalidates past experience. Naive in-context learning outperforms dedicated memory-management systems. [arXiv 2606.05661](https://arxiv.org/html/2606.05661v1); [NeurIPS poster](https://neurips.cc/virtual/2026/poster/139270)
- [CUR] **Benchmarks are artificial.** The Dagstuhl 2025 working group calls current benchmarks "artificial and insufficient". It asks for application-grounded benchmarks: personalization over time, multi-agent interaction, self-improvement loops, unlearning, tool use, and deepfake detection. [Dagstuhl 25432](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)

### Inferences
- Answer to "Is CL solved by pretrained models?" on standard splits: largely yes, for in-distribution CIL. Frozen-feature prototypes and NCM approach the joint upper bound, so these benchmarks no longer discriminate between methods.
- The open problems that remain are:
  - large domain gaps (for example VTAB-like splits);
  - genuine representation learning (continual pre-training);
  - long horizons (plasticity loss);
  - compute- and latency-constrained streams.
- In the 2025-26 agent benchmarks, simple baselines (naive ICL, kNN, ER) repeatedly match or beat elaborate methods (CL-Bench; Prabhu et al.; Ghunaim et al.). Treat this as a recurring meta-finding on evaluation.

### Gaps
- I found no specific "RealCL" paper under that name. The "realistic evaluation" critiques are spread across the budgeted, real-time, storage-free, hyperparameter and CLDyB papers listed above.
- I did not verify CORe50 details (NI/NC/NIC scenarios) in this session. It is a well-known BG benchmark (Lomonaco & Maltoni, CoRL 2017).
- I did not retrieve quantitative contamination measurements for ImageNet-R with specific backbones.

## Q4. Consensus on which settings matter in practice, and new formulations from 2024 to 2026

### Takeaway
There is no formal consensus. The convergent view across Verwimp et al. (TMLR 2024), the budgeted and real-time CL papers, Dagstuhl 2025, and 2025-26 position papers is:
- (i) compute, not storage, is the binding constraint in practice;
- (ii) the realistic starting point is a pretrained foundation model;
- (iii) the settings that matter are tied to applications: model editing and knowledge updating, personalization, on-device learning, faster retraining (continual pre-training), RL, and, increasingly, agents that learn after deployment via memory, context and weights.

### Cited Findings
- [CUR] **Verwimp et al. (TMLR 2024).**
  - A survey of recent CL papers at four major ML conferences found that "memory-constrained settings dominate the field".
  - The paper names five problems that will need CL: model editing, personalization/specialization, on-device learning, faster (re-)training, and reinforcement learning.
  - It proposes four future directions based on the mismatch between current CL assumptions and these needs.
  - Source: [Verwimp et al., "Continual Learning: Applications and the Road Forward", arXiv 2311.11908](https://arxiv.org/abs/2311.11908).
- [CUR] **Storage is cheap; compute is the real constraint.** Relaxing storage limits and constraining compute favours simple kNN or replay methods over memory-limited CL methods. Sources: [Prabhu et al. 2305.09253](https://arxiv.org/abs/2305.09253v2); [Prabhu et al. CVPR 2023](https://arxiv.org/abs/2303.11165v2); [Ghunaim et al. CVPR 2023](https://arxiv.org/abs/2302.01047v3).
- [CUR] **Dagstuhl 2025 (Oct 19-24) on foundation models.**
  - Retraining from scratch as new data arrives is unsustainable.
  - Pretraining, scale and architecture change the stability-plasticity trade-off. Systematic studies are needed on when scale mitigates forgetting and when explicit CL mechanisms are still required.
  - Proposed directions: memory that combines parametric and in-context learning, and new benchmarks for personalization, multi-agent interaction, self-improvement loops, and unlearning under realistic compute.
  - Source: [Dagstuhl 25432](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html).
- [CUR] **Three directions for CL with foundation models.** Bell et al. argue CL remains essential and organize it around continual pre-training, continual fine-tuning, and continual compositionality and orchestration of modules and agents. [arXiv 2506.03320](https://arxiv.org/abs/2506.03320v1)
- [CUR] **CL for LLM agents.**
  - A roadmap survey (Jan 2025) frames lifelong learning of LLM agents around perception, memory and action modules. [arXiv 2501.07278](https://arxiv.org/pdf/2501.07278)
  - Benchmarks: StreamBench, Evo-Memory, AgentCL, CL-Bench (see Q3).
- [CUR] **Knowledge updating and model editing.** Verwimp et al. list model editing as a core application ([arXiv 2311.11908](https://arxiv.org/abs/2311.11908)). Mundt (Dagstuhl 2025) argues current CL tools are not suited to knowledge that becomes outdated, illustrated with a 250-year book dataset ([Dagstuhl 25432](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)).
- [CUR] **Continual pre-training of LLMs in practice.** Simple LR re-warming/re-decaying plus replay can match retraining from scratch on the union of the data, at much lower compute. Source: [Ibrahim et al., "Simple and Scalable Strategies to Continually Pre-train LLMs", arXiv 2403.08763](https://arxiv.org/abs/2403.08763) (not fetched this session).
- [CUR] **Safety and governance angle (2026).** Continually learning deployed systems need trajectory-centred evaluation. The paper recommends CL mechanisms designed to be easier to evaluate, such as contractive updates, gated adaptation, and circuit-breakers or rollback. [Pacchiardi et al. 2026](https://cl-eval.github.io/)
- [CUR] **Beyond classification.** Continuous task spaces, distribution-process formalisms, and generative objectives. [Mitchell et al. 2025](https://arxiv.org/abs/2502.11927)
- [CUR] **Unlearning and privacy as CL problems.** Dagstuhl 2025 names unlearning a benchmark domain. Twardowski reports that unlearning one concept in a VLM affects unrelated concepts. [Dagstuhl 25432](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)

### Inferences
- How the definitions shifted from 2019 to 2026:
  - **2019:** "learn a sequence of tasks from scratch with a small replay buffer; measure forgetting" (TIL/DIL/CIL).
  - **2021-23:** "learn from a non-stationary stream under compute and latency budgets; measure anytime and real-time accuracy" (online, blurry, budgeted, real-time).
  - **2023-24:** "adapt a pretrained model; beware saturation and leakage" (PTM-CIL, prompts, adapters).
  - **2025-26:** "keep a deployed foundation model or agent current: knowledge updates, personalization, memory, self-improvement; evaluate retention per capability and behavioural trajectories under realistic cost."
- Settings most defensible as practically relevant in late 2026:
  - compute-budgeted online or temporal streams;
  - continual pre-training and fine-tuning of foundation models with capability-retention evaluation;
  - knowledge updating and editing;
  - personalization;
  - agent memory and test-time CL.
- Classic offline CIL on Split CIFAR or ImageNet-R with an ImageNet-21k backbone is increasingly seen as a sanity check rather than a meaningful target.

### Gaps
- I found no quantitative meta-analysis from 2025-26 showing how venue papers split across settings, comparable to Verwimp et al.'s 2023 count.
- I did not fetch CoLLAs 2025/2026 or CLVision 2025/2026 challenge details, so it is unverified whether they adopted compute-budgeted or agent tracks.
- Knowledge-editing benchmarks (for example the CounterFact/zsRE lineage) and sequential-editing critiques were not researched in depth here.
