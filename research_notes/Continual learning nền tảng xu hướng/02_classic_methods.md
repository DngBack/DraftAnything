# Classic Continual Learning Method Families (c. 2016–2022, models trained from scratch)

Scope note: this covers methods trained largely from scratch (ResNet-18/32 on CIFAR, Tiny-ImageNet, ImageNet-100 and similar). Pre-trained-model and prompt-based CL (L2P, DualPrompt, CODA-Prompt, ADAM, RanPAC) are mentioned only where they appear in benchmark tables.

How sources were checked: numbers and empirical conclusions were taken from pages I fetched (the arXiv/ar5iv full texts of Masana et al. 2022, Zhou et al. 2024 and Buzzega et al. 2020, plus arXiv abstracts). Mechanism descriptions and equations are standard formulations from the original papers linked next to them. I did not re-fetch every original paper, so the report writer should treat equation notation as canonical rather than quoted. Where a fetched page did not confirm a detail (for example a venue), these notes say so.

Common notation: θ = parameters, θ*_A = parameters after task A, F_i = importance of parameter i, M = episodic memory (buffer), L_t = loss on current task t.

Settings (needed to read every result below): **Task-IL** gives the task id at test time (a multi-head classifier). **Domain-IL** keeps the same label space while the input distribution shifts. **Class-IL** uses a single head over all classes seen so far, with no task id. This split was formalised by van de Ven & Tolias, who show that the three scenarios differ sharply in difficulty — [Three scenarios for continual learning, van de Ven & Tolias, arXiv 2019 / NeurIPS-W 2018](https://arxiv.org/abs/1904.07734).

---

## Q1. Regularization-based methods (EWC, Online EWC, SI, MAS, LwF, distillation variants such as PODNet) and why they struggle in class-incremental learning

### Takeaway
Regularization methods add a penalty that keeps important weights (EWC, SI, MAS) or old outputs and features (LwF, PODNet, LUCIR) close to their earlier values. Weight-regularization methods fail almost completely in exemplar-free class-IL: on CIFAR-100 10-task class-IL, EWC ends at about 12–13% accuracy versus about 9% for plain finetuning. Data regularization (LwF) does better (23–30%) but still falls far short of replay. Distillation stays useful mainly when combined with exemplars (iCaRL, LUCIR, PODNet).

### Cited Findings
**Mechanisms (with key equation or idea)**
- **EWC (Elastic Weight Consolidation)**, Kirkpatrick et al., PNAS 2017, "Overcoming catastrophic forgetting in neural networks". It adds a quadratic penalty weighted by the diagonal of the Fisher information: L(θ) = L_B(θ) + Σ_i (λ/2) F_i (θ_i − θ*_{A,i})². This is a Laplace approximation to the posterior over old-task parameters, so weights important to old tasks become "stiff" — [arXiv:1612.00796](https://arxiv.org/abs/1612.00796)
- **Online EWC**, Schwarz et al., ICML 2018, "Progress & Compress". Instead of storing one Fisher per task, it keeps a single running Fisher F ← γF_old + F_new and one anchor θ*, so memory stays constant as the number of tasks grows — [arXiv:1805.06370](https://arxiv.org/abs/1805.06370)
- **SI (Synaptic Intelligence)**, Zenke, Poole & Ganguli, ICML 2017, "Continual Learning Through Synaptic Intelligence". Importance is accumulated online along the training path as ω_i = Σ_t −g_i(t)·Δθ_i(t), the parameter's contribution to the drop in loss. It is normalised as Ω_i = Σ ω_i / ((Δθ_i)² + ξ) and used in a quadratic penalty like EWC's — [arXiv:1703.04200](https://arxiv.org/abs/1703.04200)
- **MAS (Memory Aware Synapses)**, Aljundi et al., ECCV 2018. Importance is Ω_i = mean over x of |∂‖F(x;θ)‖²₂ / ∂θ_i|, the sensitivity of the squared L2 norm of the output. It needs no labels, so it can be computed on unlabeled data — [arXiv:1711.09601](https://arxiv.org/abs/1711.09601)
- **RWalk**, Chaudhry et al., ECCV 2018, "Riemannian Walk for Incremental Learning". It combines an online Fisher (EWC++) with path-integral importance (SI-like) and adds a small exemplar memory. The paper also introduced the forgetting and intransigence metrics — [arXiv:1801.10112](https://arxiv.org/abs/1801.10112)
- **LwF (Learning without Forgetting)**, Li & Hoiem, ECCV 2016 / TPAMI 2017. Before training on task t, it records the old model's outputs y_o on the new data, then trains with L = L_CE(y_n, ŷ_n) + λ_o L_KD(y_o, ŷ_o), using temperature-scaled distillation (T = 2) on the old heads. It is exemplar-free "data regularization" — [arXiv:1606.09282](https://arxiv.org/abs/1606.09282)
- **Distillation variants for class-IL**
  - Zhou et al. group distillation into three kinds: logit-level (LwF, iCaRL, BiC, GD, DMC, COIL), feature-level (UCIR/LUCIR, LwM, AFC, PODNet, GeoDL) and relational (TPCIL, TOPIC, R-DFCIL) — [Zhou et al., Class-Incremental Learning: A Survey, TPAMI 2024, arXiv:2302.03648](https://arxiv.org/abs/2302.03648)
  - **PODNet**, Douillard et al., ECCV 2020: "Pooled Outputs Distillation". It constrains spatially pooled intermediate feature maps (width- and height-pooled) across all stages, and uses a local-similarity (multi-proxy cosine) classifier — [arXiv:2004.13513](https://arxiv.org/abs/2004.13513)
  - **LUCIR**, Hou et al., CVPR 2019, "Learning a Unified Classifier Incrementally via Rebalancing": a cosine-normalised classifier, "less-forget" feature distillation and margin ranking. It is listed under feature distillation and weight rectification in [Zhou et al. 2024](https://arxiv.org/abs/2302.03648)

**Why they struggle in class-IL (evidence)**
- van de Ven & Tolias report that in class-IL "regularization-based approaches (e.g., elastic weight consolidation) fail", and that replaying representations of past experience "seems required" — [arXiv:1904.07734](https://arxiv.org/abs/1904.07734)
- Masana et al. (TPAMI 2022), final average accuracy on exemplar-free CIFAR-100 (10/10): LwF 30.2, MAS 13.9, EWC 13.1, FT+ 10.1. They conclude that data regularization (LwF, LwM) beats weight regularization, that exemplar-free methods "cannot yet compete" with rehearsal, and that the two should be evaluated separately — [Masana et al., Class-incremental learning: survey and performance evaluation on image classification, arXiv:2010.15277](https://ar5iv.labs.arxiv.org/html/2010.15277)
- Zhou et al. (PyCIL reproduction), CIFAR-100 B0-Inc10, average / last accuracy: Finetune 26.25 / 9.09, EWC 29.73 / 12.44, LwF 43.56 / 23.25. On ImageNet-100 B0-Inc10: EWC 27.78 / 11.10, LwF 55.50 / 33.10. The survey states that parameter regularization "performs poorly" in class-IL compared with task-IL — [arXiv:2302.03648 (HTML v2)](https://arxiv.org/html/2302.03648v2)
- Buzzega et al. (Mammoth), class-IL with no buffer: Seq-CIFAR-10 SGD 19.62, oEWC 19.49, SI 19.48, LwF 19.61, so all are at the level of finetuning. On Seq-Tiny-ImageNet: SGD 7.92, oEWC 7.58, SI 6.58, LwF 8.46. The JOINT upper bounds are 92.20 and 59.99 — [DER paper, NeurIPS 2020, ar5iv](https://ar5iv.labs.arxiv.org/html/2004.07211)
- Masana et al. found two things about adding exemplars. Adding LwF distillation on top of exemplars (LwF-E) does not improve over finetuning with exemplars (FT-E). By contrast, EWC-E "significantly outperforms" LwF-E in several scenarios, and they suggest the community's preference for LwF-style regularization should be reconsidered — [Masana et al.](https://ar5iv.labs.arxiv.org/html/2010.15277)

### Inferences
- Mechanistic explanation (synthesised from the sources above): weight penalties protect the parameters that matter for *within-task* discrimination. Class-IL also requires discriminating *between* classes that were never seen together, and the new output units are learned with no negatives from old classes. The result is task-recency bias and inter-task confusion, which no penalty on old weights can fix. That is why the methods do well in task-IL but collapse to finetuning-level accuracy in class-IL.
- The Fisher/importance estimates are also diagonal and local (a quadratic approximation), and they accumulate stiffness over long sequences. This is a known plasticity cost; I did not fetch a specific source quantifying it here.

### Gaps
- I did not fetch separate quantitative numbers for SI or MAS in task-IL from De Lange et al. 2021; the abstract alone does not state rankings.
- PODNet's original reported numbers were not fetched. The only PODNet figures here come from the PyCIL reproduction (Q6).

---

## Q2. Replay / rehearsal-based methods

### Takeaway
Replay is the most reliable family in class-IL. Even plain ER with reservoir sampling, or finetuning with exemplars, is a strong baseline. iCaRL (herding plus nearest-mean classifier plus distillation), DER/DER++ (logit replay), and bias-correction methods (BiC, WA, EEIL, IL2M) built the standard exemplar-based recipe. GDumb showed that simply training from scratch on a balanced buffer can match or beat many specialised methods. Gradient-constraint replay methods (GEM, A-GEM) are weak in class-IL.

### Cited Findings
**Core methods (mechanisms)**
- **Experience Replay (ER) / tiny episodic memories**, Chaudhry et al. 2019, "On Tiny Episodic Memories in Continual Learning". Each minibatch of new data is mixed with a minibatch drawn from a small memory, and training uses the joint loss; even very small memories help a lot — [arXiv:1902.10486](https://arxiv.org/abs/1902.10486)
- **Reservoir sampling**: the buffer keeps a uniform sample of the stream. The n-th item enters with probability |M|/n and replaces a random slot, so it needs no task boundaries. DER/DER++ use it, and the DER loss is defined as an expectation over a reservoir buffer M — [DER, ar5iv](https://ar5iv.labs.arxiv.org/html/2004.07211)
- **iCaRL**, Rebuffi, Kolesnikov, Sperl & Lampert, CVPR 2017, "iCaRL: Incremental Classifier and Representation Learning". It has three parts: (i) herding-based exemplar selection that best approximates each class mean in feature space; (ii) a nearest-mean-of-exemplars classifier; and (iii) representation learning with classification plus distillation losses. Total memory K is fixed, so each class gets K/#classes exemplars — [arXiv:1611.07725](https://arxiv.org/abs/1611.07725)
- **GEM**, Lopez-Paz & Ranzato, NeurIPS 2017, "Gradient Episodic Memory for Continual Learning". The update g is projected (by solving a QP) to the closest g̃ such that ⟨g̃, g_k⟩ ≥ 0 for each past task k's memory gradient g_k, so loss on memory never increases. The paper also defined the ACC, BWT and FWT metrics — [arXiv:1706.08840](https://arxiv.org/abs/1706.08840)
- **A-GEM**, Chaudhry, Ranzato, Rohrbach & Elhoseiny, ICLR 2019, "Efficient Lifelong Learning with A-GEM". It uses one constraint, against the average memory gradient g_ref: if g·g_ref < 0, then g̃ = g − (g·g_ref / g_ref·g_ref) g_ref. This is much cheaper than GEM's QP — [arXiv:1812.00420](https://arxiv.org/abs/1812.00420)
- **DER / DER++**, Buzzega, Boschini, Porrello, Abati & Calderara, NeurIPS 2020, "Dark Experience for General Continual Learning: a Strong, Simple Baseline". It stores logits z along with inputs in a reservoir buffer:
  - DER: L_t + α E_{(x,z)∼M} ‖z − h_θ(x)‖²₂
  - DER++: additionally + β E_{(x'',y'')∼M} ℓ(y'', f_θ(x''))
  
  The method targets "general continual learning" without task boundaries and introduced the MNIST-360 benchmark — [arXiv:2004.07211](https://arxiv.org/abs/2004.07211); equations from [ar5iv](https://ar5iv.labs.arxiv.org/html/2004.07211)
- **ER-ACE (and ER-AML)**, Caccia, Aljundi, Asadi, Tuytelaars, Pineau & Belilovsky, ICLR 2022, "New Insights on Reducing Abrupt Representation Change in Online Continual Learning". With ER, the representations of newly added classes overlap heavily with old ones and cause disruptive updates. The proposed "asymmetric update rule" makes new classes adapt to the old representations, which matters most at task boundaries. (In the paper, ACE masks the incoming-batch cross-entropy to the classes present in that batch. The fetched abstract does not use the name "ER-ACE".) — [arXiv:2104.05025](https://arxiv.org/abs/2104.05025)
- **GDumb**, Prabhu, Torr & Dokania, ECCV 2020, "GDumb: A Simple Approach that Questions Our Progress in Continual Learning". It greedily stores class-balanced samples, then trains a model *from scratch* on only the memory at inference time. Although not designed for CL, it achieved state-of-the-art results in most of the paper's experiments, beating methods built for the very settings they were designed for — [ECCV 2020 page](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/3587_ECCV_2020_paper.php); [Oxford record](https://intelligent-earth.ox.ac.uk/node/4023431); [code](https://www.github.com/drimpossible/GDumb)
- **ER "bag of tricks"**, Buzzega et al., ICPR 2020, "Rethinking Experience Replay: a Bag of Tricks for Continual Learning". With five fixes (for example independent buffer augmentation and bias control), "naive rehearsal can be patched" to match the state of the art. With a 1000-sample buffer it reports gains of +51.2 points on CIFAR-10 and +26.9 points on CIFAR-100 over plain ER — [arXiv:2010.05595](https://arxiv.org/abs/2010.05595)

**Generative, feature and latent replay**
- **DGR (Deep Generative Replay)**, Shin, Lee, Kim & Kim, NeurIPS 2017, "Continual Learning with Deep Generative Replay". A GAN generator plus a solver: generated past samples, labelled by the old solver, are interleaved with new data. No raw data is stored — [arXiv:1705.08690](https://arxiv.org/abs/1705.08690)
- Zhou et al. list generative replay variants (GR, ESGR, FearNet, and later the diffusion-based SDDR and DDGR) under "Data Replay → generative" — [Zhou et al. 2024](https://arxiv.org/abs/2302.03648)
- **Latent replay**, Pellegrini et al., IROS 2020, "Latent Replay for Real-Time Continual Learning". It stores activations at an intermediate layer and freezes or slows the layers below, which saves compute and memory and suits edge devices — [arXiv:1912.01100](https://arxiv.org/abs/1912.01100)

**Bias correction (task-recency bias in class-IL)**
- **EEIL**, Castro et al., ECCV 2018, "End-to-End Incremental Learning": distillation plus exemplars, followed by a class-balanced finetuning stage — [arXiv:1807.09536](https://arxiv.org/abs/1807.09536)
- **BiC**, Wu et al., CVPR 2019, "Large Scale Incremental Learning". It adds a two-parameter linear bias layer (α·o + β) on the new-class logits, trained on a small balanced validation split from exemplars — [arXiv:1905.13260](https://arxiv.org/abs/1905.13260)
- **WA (Weight Aligning)**, Zhao et al., CVPR 2020, "Maintaining Discrimination and Fairness in Class Incremental Learning". After each task it rescales the new-class classifier weights so their norm matches the old classes' average norm — [arXiv:1911.07053](https://arxiv.org/abs/1911.07053)
- Zhou et al. place EEIL/E2E, BiC and IL2M under "model rectify → logit", and UCIR, WA, SS-IL and RPC under "→ weight" — [Zhou et al. 2024](https://arxiv.org/abs/2302.03648)
- Masana et al.: methods that explicitly address task-recency bias generally perform better, although even the strongest (EEIL, LUCIR) still show some bias — [Masana et al.](https://ar5iv.labs.arxiv.org/html/2010.15277)

**Memory selection**
- **Gradient-based Sample Selection (GSS)**, Aljundi et al., NeurIPS 2019 — [arXiv:1903.08671](https://arxiv.org/abs/1903.08671). **MIR (Maximally Interfered Retrieval)**, Aljundi et al., NeurIPS 2019 — [arXiv:1908.04742](https://arxiv.org/abs/1908.04742)
- Masana et al. on selection:
  - Random sampling is close to herding, and both clearly beat entropy- and distance-based sampling.
  - Herding is marginally better for longer task sequences.
  - Gains from more memory diminish beyond about 20 exemplars per class.
  
  [Masana et al.](https://ar5iv.labs.arxiv.org/html/2010.15277)

**Reported results**
- **DER paper, class-IL accuracy (%)**, mean ± std over 10 runs — [ar5iv:2004.07211](https://ar5iv.labs.arxiv.org/html/2004.07211)

  | Buffer | Method | Seq-CIFAR-10 | Seq-Tiny-ImageNet |
  |---|---|---|---|
  | 200 | ER | 44.79 | 8.49 |
  | 200 | GEM | 25.54 | – |
  | 200 | A-GEM | 20.04 | 8.07 |
  | 200 | iCaRL | 49.02 | 7.53 |
  | 200 | GSS | 39.07 | – |
  | 200 | DER | 61.93 | 11.87 |
  | 200 | DER++ | 64.88 | 10.96 |
  | 500 | ER | 57.74 | 9.99 |
  | 500 | A-GEM | 22.67 | 8.06 |
  | 500 | iCaRL | 47.55 | 9.38 |
  | 500 | DER++ | 72.70 | 19.38 |
  | 5120 | ER | 82.47 | 27.40 |
  | 5120 | GEM | 25.26 | – |
  | 5120 | A-GEM | 21.99 | 7.96 |
  | 5120 | iCaRL | 55.07 | 14.08 |
  | 5120 | DER | 83.81 | 36.73 |
  | 5120 | DER++ | 85.24 | 39.02 |

  The JOINT upper bounds are 92.20 (Seq-CIFAR-10) and 59.99 (Seq-Tiny-ImageNet). GEM, GSS and HAL were intractable on Tiny-ImageNet.
- **Masana et al.**, CIFAR-100 (10/10) with 2,000 exemplars, final average accuracy: FT-E 37.9, EEIL 41.8, BiC 42.0. CIFAR-100 (5/20) with 2,000 exemplars: EEIL 47.6, LUCIR 47.3, BiC 45.7, IL2M 45.6, iCaRL 43.5, FT-E 40.9 — [Masana et al.](https://ar5iv.labs.arxiv.org/html/2010.15277)
- **Masana et al.**, ImageNet (25 tasks of 40 classes), ResNet-18, 20 exemplars per class: BiC 32.4%, iCaRL 30.2%. EWC-E and FT-E outperform LUCIR, EEIL and LwF-E (19.8%) there — [Masana et al.](https://ar5iv.labs.arxiv.org/html/2010.15277)

### Inferences
- Gradient-projection replay (GEM/A-GEM) only prevents loss *increase* on memory. It does not train the joint classifier on old and new classes together, which plausibly explains its near-finetuning class-IL accuracy (20–26% on Seq-CIFAR-10) next to ER's 45–82%.
- Logit replay (DER) carries more information per stored sample than labels alone ("dark knowledge"). This plausibly explains its edge at small buffers.
- GDumb's and the "bag of tricks" results suggest that much reported progress came from implementation details and the buffer, not from the core novelty.

### Gaps
- No specific GDumb accuracy numbers were extracted, because the PDF fetch failed. The abstract-level claim is verified.
- ER-ACE numbers were not extracted; the abstract gives no figures.
- The fetched sources did not quantify how well DGR scales to complex data (e.g., CIFAR-100). It is commonly reported to degrade, but that claim is unverified here.

---

## Q3. Optimization-based / gradient-projection methods (OGD, GPM, Adam-NSCL, TRGP)

### Takeaway
These methods restrict updates to directions that leave old-task responses (nearly) unchanged: orthogonal to stored gradients (OGD), or to the input or feature subspace of earlier tasks (OWM, GPM, Adam-NSCL). They have strong task-IL results without storing raw data, but they consume capacity as the protected subspace fills up. TRGP and similar methods try to restore some plasticity.

### Cited Findings
- **OGD (Orthogonal Gradient Descent)**, Farajtabar, Azizan, Mott & Li, AISTATS 2020. It stores gradient directions of the model's outputs on past-task samples and projects new gradients onto their orthogonal complement — [arXiv:1910.07104](https://arxiv.org/abs/1910.07104)
- **GPM (Gradient Projection Memory)**, Saha, Garg & Roy, ICLR 2021 (oral). After each task, SVD of layer activations gives a basis for the "core gradient space". Later updates are projected to be orthogonal to it: g ← g − B Bᵀ g, layer by layer. The authors report little or no interference and performance "better or on-par" with the state of the art on image classification benchmarks with short and long task sequences — [arXiv:2103.09762](https://arxiv.org/abs/2103.09762)
- **Adam-NSCL**, Wang et al., CVPR 2021, "Training Networks in Null Space of Feature Covariance for Continual Learning". Parameter updates are projected into the approximate null space of the uncentered feature covariance of previous tasks, obtained via SVD — [arXiv:2103.07113](https://arxiv.org/abs/2103.07113)
- **TRGP**, Lin et al., ICLR 2022, "TRGP: Trust Region Gradient Projection for Continual Learning". It selects old tasks that are strongly correlated with the current one (the "trust region"), then reuses their frozen subspaces through scaled weight projection. This improves forward transfer while keeping GPM-style protection — [arXiv:2202.02931](https://arxiv.org/abs/2202.02931)
- Zhou et al. group GEM, A-GEM, Adam-NSCL, OWM, LOGD, MER and iTAML as "data regularization": methods that constrain gradients using exemplar or feature statistics — [Zhou et al. 2024](https://arxiv.org/abs/2302.03648)

### Inferences
- Projection methods are mostly evaluated in task-IL (multi-head) on 10/20-split CIFAR-100, miniImageNet or 5-datasets. They share regularization's class-IL weakness: nothing calibrates new heads against old ones.
- Each task removes dimensions from the update space, so long sequences eventually saturate capacity. This trade-off motivates TRGP and later work (e.g., SGP, CUBER).

### Gaps
- Numeric results for GPM, Adam-NSCL and TRGP on their benchmarks were not fetched. Only the qualitative claims are verified.
- I found no head-to-head class-IL comparison of projection methods in the fetched benchmark papers.

---

## Q4. Architecture-based / parameter-isolation methods

### Takeaway
These methods give each task its own parameters, through new columns (PNN), pruned subnetworks (PackNet), learned attention masks (HAT), or masks over fixed random weights (SupSup). The result is zero or near-zero forgetting, but they usually need the task id. In class-IL, dynamic backbone expansion (DER by Yan et al. 2021, FOSTER, MEMO) combined with exemplars leads the from-scratch benchmarks. Part of that advantage comes from extra memory and parameters.

### Cited Findings
- **Progressive Neural Networks**, Rusu et al., arXiv 2016. They add a new column per task with lateral connections to frozen earlier columns. There is no forgetting, but parameters grow linearly and a task id is needed — [arXiv:1606.04671](https://arxiv.org/abs/1606.04671). In the DER benchmark, PNN appears only in task-IL, with no class-IL result — [ar5iv:2004.07211](https://ar5iv.labs.arxiv.org/html/2004.07211)
- **PackNet**, Mallya & Lazebnik, CVPR 2018. After each task it iteratively prunes weights, retrains, and freezes the remaining ones; later tasks use the freed weights — [arXiv:1711.05769](https://arxiv.org/abs/1711.05769)
- **HAT (Hard Attention to the Task)**, Serra et al., ICML 2018. It learns near-binary, per-task, per-unit attention masks through a gated sigmoid with annealed slope. Gradients to units used by earlier tasks are masked — [arXiv:1801.01423](https://arxiv.org/abs/1801.01423)
- **SupSup (Supermasks in Superposition)**, Wortsman et al., NeurIPS 2020. Each task gets a binary supermask over a fixed, randomly initialised network. Task identity can be inferred at test time by an entropy-gradient test over a superposition of masks — [arXiv:2006.14769](https://arxiv.org/abs/2006.14769)
- **DEN (Dynamically Expandable Networks)**, Yoon et al., ICLR 2018. Selective retraining, then neuron expansion when the loss is too high, then neuron splitting or duplication to limit drift — [arXiv:1708.01547](https://arxiv.org/abs/1708.01547)
- **DER (Dynamically Expandable Representation)**, Yan, Xie & He, CVPR 2021. For each new task it adds a new feature extractor, concatenates it with the frozen old ones, and trains with an auxiliary loss and channel-level mask-based pruning — [arXiv:2103.16788](https://arxiv.org/abs/2103.16788)
- **FOSTER**, Wang et al., ECCV 2022, "Feature Boosting and Compression for Class-Incremental Learning". It expands with a new module in a gradient-boosting style, then distils the two-backbone model back into a single backbone — [arXiv:2204.04662](https://arxiv.org/abs/2204.04662)
- **MEMO**, Zhou et al., ICLR 2023, "A Model or 603 Exemplars: Towards Memory-Efficient Class-Incremental Learning". It shares the shallow layers and expands only the deep layers, and compares methods at equal *total memory* (exemplars plus model parameters) — [arXiv:2205.13218](https://arxiv.org/abs/2205.13218)
- Zhou et al.'s taxonomy of dynamic networks:
  - neuron expansion: DEN, RCL
  - backbone expansion: PNN, Expert Gate, P&C, AANets, DER, FOSTER, MEMO
  - prompt expansion (pre-trained): DyTox, L2P, DualPrompt, CODA-Prompt, S-Prompt
  
  They call DER's multi-backbone design an implicitly unfair comparison against single-backbone methods — [Zhou et al. 2024 HTML](https://arxiv.org/html/2302.03648v2)
- PyCIL reproduction, CIFAR-100 B0-Inc10, average / last accuracy: DER 69.74 / 58.59, MEMO 70.20 / 58.49, FOSTER 66.49 / 53.21, versus iCaRL 64.42 / 49.52. On ImageNet-100 B0-Inc10: DER 77.08 / 66.84, MEMO 71.00 / 60.96, FOSTER 69.36 / 60.58 — [Zhou et al. 2024 HTML](https://arxiv.org/html/2302.03648v2)
- Memory-aligned comparisons:
  - With memory budgets aligned, the DER-vs-iCaRL gap in final accuracy shrinks from 9.07 points to 1.74 points (CIFAR-100 B0-Inc10).
  - Simpler methods (e.g., iCaRL) win at small budgets, and dynamic networks win at large budgets.
  - On CIFAR-100 B0-Inc5 under alignment, iCaRL has the best average accuracy (75.17), ahead of FOSTER (75.06).
  
  [Zhou et al. 2024 HTML](https://arxiv.org/html/2302.03648v2)

### Inferences
- Parameter isolation solves forgetting "by construction" in task-IL, but it moves the problem to task-id inference (SupSup, HAT) or to model growth (PNN, DER). Its class-IL success depends on exemplars plus a balanced classifier.
- Comparisons that ignore model size overstate expansion methods. MEMO's "a model or 603 exemplars" framing is the key corrective.

### Gaps
- I did not extract task-IL numbers for HAT, PackNet or SupSup from De Lange et al. 2021 (which reportedly ranks PackNet and HAT highly in task-IL); only the abstract was fetched. This ranking claim is therefore unverified here.

---

## Q5. Representation-learning views: self-supervised and contrastive CL (Co2L, CaSSLe, LUMP)

### Takeaway
Around 2021–2022 several works showed that self-supervised or contrastive representations forget less than supervised cross-entropy features. They turned SSL losses into distillation or replay mechanisms: Co2L (supervised contrastive plus self-distillation), CaSSLe (predictor-based SSL distillation), and LUMP (mixup replay for unsupervised CL).

### Cited Findings
- **Co2L**, Cha, Lee & Shin, "Co²L: Contrastive Continual Learning", arXiv:2106.14413 (published at ICCV 2021 per common citation; the fetched arXiv page lists no venue). It is a rehearsal-based method that learns representations with a contrastive objective and preserves them with self-supervised distillation. It is motivated by the observation that contrastively learned representations are more robust to forgetting than jointly trained ones. It claims a new state of the art on standard image benchmarks — [arXiv:2106.14413](https://arxiv.org/abs/2106.14413)
- **CaSSLe**, Fini, Turrisi da Costa, Alameda-Pineda, Ricci, Alahari & Mairal, "Self-Supervised Models are Continual Learners", arXiv:2112.04215 (CVPR 2022 per common citation; the fetched page names no venue). It converts the SSL loss into a distillation mechanism, with a predictor that maps current representations to their past state. It is compatible with several SSL objectives, was tested with six SSL methods, and needs little or no hyperparameter tuning — [arXiv:2112.04215](https://arxiv.org/abs/2112.04215)
- **LUMP**, Madaan, Yoon, Li, Liu & Hwang, ICLR 2022 (oral), "Representational Continuity for Unsupervised Continual Learning". Unsupervised continual representations are "surprisingly more robust to catastrophic forgetting" than supervised CL, generalise better out of distribution, and have a smoother loss landscape. LUMP interpolates current-task samples with buffer samples (mixup) — [arXiv:2110.06976](https://arxiv.org/abs/2110.06976)
- Related critique: RanDumb (Prabhu et al., arXiv 2024) reports that a fixed random transform plus a linear classifier outperforms CL methods that learn deep representations. This questions how much from-scratch "continual representation learning" actually adds — [arXiv:2402.08823](https://arxiv.org/abs/2402.08823v1)

### Inferences
- The common thread is that features learned with label-agnostic objectives are less tied to the current task's label set. They therefore drift less when new classes arrive, which links these methods to ER-ACE's diagnosis that representation drift happens at class arrival.

### Gaps
- Quantitative results for Co2L, CaSSLe and LUMP were not extracted, and the venues of Co2L and CaSSLe were not confirmed on the pages fetched.

---

## Q6. Which methods became strong baselines, what the large comparisons show (Mammoth, Avalanche, PyCIL/FACIL, Masana 2022, De Lange 2021, Zhou 2024), and the key empirical lessons

### Takeaway
Across independent benchmarks the same pattern holds:
- In class-IL, replay dominates.
- Finetuning with exemplars, ER, and iCaRL are hard to beat by much.
- DER++ is the standard strong baseline in Mammoth-style online and general CL.
- WA, BiC and PODNet are standard offline class-IL baselines.
- DER/MEMO/FOSTER top the from-scratch leaderboards, but much of their lead disappears once memory is accounted for.

Rankings are sensitive to architecture, task split, memory budget and domain shift.

### Cited Findings
**Libraries**
- **Mammoth** (aimagelab, Buzzega et al.) is the codebase behind DER/DER++ and the "bag of tricks" paper. It evaluates class-IL, task-IL and domain-IL on Seq-MNIST, Seq-CIFAR-10, Seq-Tiny-ImageNet, P-MNIST, R-MNIST and MNIST-360 — [DER paper](https://ar5iv.labs.arxiv.org/html/2004.07211); [repo](https://github.com/aimagelab/mammoth)
- **PyCIL** (LAMDA-CL) implements:
  - baselines: FineTune, Replay
  - regularization: EWC, LwF
  - exemplar-based: GEM, iCaRL, BiC, WA, PODNet, DER, PASS, RMM, IL2A, ACIL, MEMO, FOSTER, BEEF, TagFex
  - exemplar-free: SSRE, FeTrIL, DS-AL
  - pre-trained: SimpleCIL, Aper
  - other: Coil
  
  [PyCIL GitHub](https://github.com/LAMDA-CL/PyCIL)
- **FACIL** is the framework behind Masana et al. — [github.com/mmasana/FACIL](https://github.com/mmasana/FACIL), linked from [arXiv:2010.15277](https://arxiv.org/abs/2010.15277)
- **Avalanche** (ContinualAI), Lomonaco et al., CVPR-W 2021: an end-to-end PyTorch library for benchmarks, strategies and metrics — [arXiv:2104.00405](https://arxiv.org/abs/2104.00405) (not fetched; cited for existence only)

**Zhou et al. 2024 (PyCIL), CIFAR-100, average / last accuracy (%)** — [arXiv HTML](https://arxiv.org/html/2302.03648v2)

| Method | B0-Inc10 | B50-Inc10 |
|---|---|---|
| Finetune | 26.25 / 9.09 | – |
| EWC | 29.73 / 12.44 | – |
| LwF | 43.56 / 23.25 | – |
| GEM | 40.18 / 23.03 | – |
| Replay | 59.31 / 41.01 | – |
| PODNet | 55.22 / 36.78 | 64.45 / 55.21 |
| Coil | 60.27 / 39.85 | – |
| AANets | 61.73 / 45.53 | – |
| iCaRL | 64.42 / 49.52 | – |
| BiC | 65.08 / 50.79 | – |
| FOSTER | 66.49 / 53.21 | – |
| WA | 67.09 / 52.30 | – |
| RMM | 68.54 / 56.64 | – |
| DER | 69.74 / 58.59 | – |
| MEMO | 70.20 / 58.49 | – |
| DyTox | 71.07 / 58.72 | – |
| L2P* | 89.35 / 83.39 | – |

*L2P uses an ImageNet-21K pre-trained ViT, so it is not comparable with the from-scratch methods.

Two points stand out. PODNet is much stronger with a large first task (B50) than in B0-Inc10. And plain Replay beats LwF, EWC and GEM by a wide margin.

**Zhou et al. 2024, ImageNet-100 B0-Inc10, average / last accuracy (%):** EWC 27.78 / 11.10, LwF 55.50 / 33.10, Replay 59.21 / 41.00, iCaRL 67.11 / 50.98, WA 68.60 / 55.04, FOSTER 69.36 / 60.58, DER 77.08 / 66.84 — [arXiv HTML](https://arxiv.org/html/2302.03648v2)

**Memory-agnostic AUC (Zhou et al. 2024)**
- CIFAR-100 B0-Inc10, AUC-A: FOSTER 11.12, MEMO 10.85, iCaRL 10.81, WA 10.80, DER 10.74, BiC 10.73, Coil 10.60, Replay 10.49, PODNet 9.42, GEM 4.31.
- ImageNet-100 B50-Inc5, AUC-A: MEMO 713.0, PODNet 701.8, DER 699.0, WA 666.0.

The authors conclude that knowledge-distillation methods do better under tight memory, dynamic networks need larger budgets, and memory budgets should be aligned in evaluations — [arXiv HTML](https://arxiv.org/html/2302.03648v2)

**Masana et al. (TPAMI 2022) lessons** — [ar5iv](https://ar5iv.labs.arxiv.org/html/2010.15277)
1. FT-E (finetuning with exemplars) is a strong baseline that often beats more complex methods.
2. Exemplar-free methods cannot compete with rehearsal; among them, LwF is the best.
3. Bias-correction methods generally win. BiC is state of the art on several experiments, notably ImageNet. IL2M is consistently good and the most robust across architectures. LUCIR needs a strong starting representation (a large first task, small domain shift).
4. Under large domain shifts, no method significantly beats FT-E.
5. Rankings change substantially across architectures, and skip connections matter: iCaRL is best on AlexNet and VGG-11, while BiC is best with ResNet-style skip connections.
6. More memory helps, with diminishing returns beyond about 20 exemplars per class, and herding is roughly equal to random selection.

**Other lessons**
- Mammoth / DER: ER with 5120 samples (82.47) already approaches DER++ (85.24) on Seq-CIFAR-10. GEM and A-GEM stay near finetuning accuracy in class-IL regardless of buffer size — [ar5iv](https://ar5iv.labs.arxiv.org/html/2004.07211)
- "Simple baselines are strong": GDumb (ECCV 2020) and the ER bag of tricks (ICPR 2020) both show that simple rehearsal with good engineering matches or beats specialised CL methods — [GDumb](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/3587_ECCV_2020_paper.php); [arXiv:2010.05595](https://arxiv.org/abs/2010.05595)
- De Lange et al. (TPAMI 2021) compare 11 methods and 4 baselines in *task-IL* on Tiny-ImageNet, unbalanced iNaturalist and a sequence of recognition datasets. They study model capacity, weight decay, dropout and task order, and propose a framework for setting the stability-plasticity trade-off — [arXiv:1909.08383](https://arxiv.org/abs/1909.08383)

### Inferences
**Practical default recipe (synthesised from Masana, Zhou and Buzzega):**
- reservoir or herding buffer
- ER / DER++ or iCaRL-style distillation
- classifier rebalancing (WA or BiC, or a cosine classifier)
- add expansion (DER/MEMO) only if extra model memory is acceptable

Regularization-only methods are useful mainly when storing data is impossible (privacy), and even then LwF-style distillation beats EWC/SI/MAS in class-IL.

**Evaluation caveats the report should stress:**
- task-IL versus class-IL results are not comparable
- whether exemplars are allowed
- whether memory budget counts model parameters
- first-task size (B0 versus B50)
- architecture choice
- online versus offline (multi-epoch) training

These caveats explain much of the apparent disagreement across papers.

### Gaps
- No unified table across Mammoth, Avalanche and PyCIL using identical protocols was found. Numbers from different libraries (e.g., DER++ in Mammoth versus WA in PyCIL) should not be compared directly.
- Wang et al., "A Comprehensive Survey of Continual Learning: Theory, Method and Application", TPAMI 2024 ([arXiv:2302.00487](https://arxiv.org/abs/2302.00487)) was not fetched. Its taxonomy (regularization, replay, optimization, representation, architecture) matches the structure of these notes, but its specific claims are not cited here.
- Avalanche's own baseline results were not fetched.
