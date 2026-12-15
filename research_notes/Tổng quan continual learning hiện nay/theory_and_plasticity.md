# Theory and Fundamental Phenomena of Continual Learning (as of Dec 2026): Forgetting, Loss of Plasticity, and What Fixes Them

Labels used below: **[Foundational]** = pre-2023 work that later results build on; **[Recent]** = 2023-2026.

## Q1. Stability-plasticity dilemma and theoretical analyses of forgetting (linear, overparameterized/NTK, task similarity)

### Takeaway
The best theory of catastrophic forgetting comes from continual *linear* regression and classification, which map onto alternating projections and the Kaczmarz method. Worst-case forgetting can be catastrophic for adversarial task orders. Cyclic or random task orders give forgetting that provably shrinks with the number of tasks, and the 2025-26 rates depend on neither dimension nor problem complexity. Task similarity affects forgetting non-monotonically: in overparameterized models, forgetting is worst for tasks of *intermediate* similarity. A 2025 infinite-width analysis reframes "scale reduces forgetting" as "laziness (less feature learning) reduces forgetting".

### Cited Findings
- **[Foundational] Evron, Moroshko, Ward, Srebro, Soudry (COLT 2022):** they study an overparameterized linear model fit to a sequence of tasks and characterize worst-case forgetting. For T tasks in d dimensions presented cyclically for k iterations, forgetting is upper-bounded by T²·min{1/k, d/k}. A random ordering removes the T² factor. With no restrictions, one can build task sequences where forgetting is maximal ("essentially catastrophic"). The paper connects continual linear regression to alternating projections and the Kaczmarz method — [PMLR v178](https://proceedings.mlr.press/v178/evron22a.html); [arXiv 2205.09588](https://arxiv.org/abs/2205.09588v1)
- **[Recent] Evron, Levinstein, Schliserman, Sherman, Koren, Soudry, Srebro, "From Continual Learning to SGD and Back" (ALT 2026, PMLR v313):** under random task orderings, forgetting in continual linear regression is O(min(1/T^{1/4}, (d−r̄)/T)). The authors state that "randomization alone, without task repetition, prevents catastrophic forgetting in sufficiently long task sequences". The rates are *universal*: they do not depend on dimension or complexity. The results extend to block Kaczmarz and POCS. A similar O(k^{-1/4}) universal rate holds for continual linear classification on separable data. arXiv v1 appeared in April 2025 and v3 in January 2026 — [PMLR v313](https://proceedings.mlr.press/v313/evron26a.html); [arXiv 2504.04579](https://arxiv.org/abs/2504.04579)
- **[Recent] Lin, Ju, Liang, Shroff, "Theory on Forgetting and Generalization of Continual Learning" (ICML 2023, arXiv 2302.05836):** they analyze overparameterization, task similarity, and task ordering jointly. Generalization error always decreases as tasks become more similar, but forgetting is *not* monotonic in similarity. Their experiments support the empirical observation that intermediate task similarity causes the worst forgetting — [arXiv 2302.05836](https://arxiv.org/pdf/2302.05836)
- **[Recent] Goldfarb, Evron, Weinberger, Soudry, Hand, "The Joint Effect of Task Similarity and Overparameterization on Catastrophic Forgetting — An Analytical Model" (ICLR 2024):** in suitably overparameterized models, expected forgetting is non-monotonic in task similarity and peaks at *intermediate* similarity. In a *critically parameterized* model the relationship is monotonic and the most dissimilar tasks are hardest — [arXiv 2401.12617](https://arxiv.org/abs/2401.12617); [ICLR 2024 poster](https://iclr.cc/virtual/2024/poster/17591)
- **[Foundational/2022] Random orthogonal transformation tasks in the overparameterized regime:** an analytical study of forgetting in which tasks are random orthogonal transforms of the inputs — [arXiv 2207.06475](https://arxiv.org/pdf/2207.06475)
- **[Recent] "Replay can provably increase forgetting" (arXiv 2506.04377, June 2025):** uses the same continual linear regression framework to show that sample replay can, provably, *increase* forgetting in some configurations. Replay is therefore not monotonically beneficial in theory — [arXiv 2506.04377](https://arxiv.org/html/2506.04377v1)
- **[Recent] Banayeeanzade et al. (TMLR, March 2025):** analyze overparameterized linear models in multi-task learning and in replay-based continual learning — [arXiv 2408.16939](https://www.arxiv.org/abs/2408.16939)
- **[Recent] Fixed-design analysis of regularization-based CL:** a theoretical treatment of regularization-based methods (EWC-like, L2-to-previous solution) in a fixed-design linear setting — [arXiv 2303.10263](https://arxiv.org/pdf/2303.10263)
- **[Recent] Continual linear regression with a latent-space data model:** a two-task analysis that frames forgetting through double descent — [arXiv 2502.10442](https://web3.arxiv.org/pdf/2502.10442)
- **[Recent] Graldi, Breccia, Lanzillotta, Hofmann, Noci, "The Importance of Being Lazy: Scaling Limits of Continual Learning" (ICML 2025):** they use dynamical mean-field theory to go beyond lazy/NTK-only theory to infinite-width networks in the feature-learning regime. Findings:
  - "Increasing model width is only beneficial when it reduces the amount of feature learning, yielding more laziness."
  - "High feature learning is only beneficial with highly similar tasks."
  - Task similarity drives a transition from an effectively lazy, low-forgetting regime to a rich, high-forgetting regime.
  - An optimal, critical level of feature learning exists. It "depends on task non-stationarity and transfers across model scales".
  - The paper notes that the prior literature on scale and forgetting was conflicting.

  — [arXiv 2506.16884](https://arxiv.org/abs/2506.16884)
- **[Foundational] Formal survey view of the stability-plasticity trade-off:** the comprehensive CL survey by Wang et al. has a theory section organized around the general objectives of CL, including stability-plasticity and generalizability — [arXiv 2302.00487](https://arxiv.org/pdf/2302.00487)

### Inferences
- The linear theory gives an interpretable mechanism. Each task projects the solution onto that task's solution set (Kaczmarz/POCS), and forgetting depends on the angles between those subspaces. When subspaces are nearly identical, the projection barely moves the solution, so there is little forgetting. When they are orthogonal, the projection does not disturb the old task, so there is again little forgetting. At intermediate angles the projection moves the solution far along directions the old task cares about. This geometric picture is consistent with the "intermediate similarity is worst" result.
- Two results point the same way:
  - Evron et al. 2025/26: random ordering alone bounds forgetting.
  - "Replay can provably increase forgetting": replay can backfire.

  Together they suggest that, in theory, task *ordering and curriculum* matter as much as the choice of algorithm.
- Graldi et al. (2025) reconciles Ramasesh et al.'s "scale reduces forgetting" (Q3) with contrary reports. Scale helps when it pushes training toward the lazy, NTK-like regime, and that same regime limits adaptation to new tasks. In other words, the stability-plasticity dilemma shows up as a lazy-versus-rich dial.

### Gaps
- I found no source that formally proves an impossibility result for the general stability-plasticity trade-off in nonlinear networks. Formal theory is still largely limited to linear models, the NTK/lazy regime, and infinite-width mean-field limits.
- NTK-specific forgetting papers (e.g., Doan et al. 2021, Bennani et al. 2020) were not retrieved in this session, so they are not cited.
- I could not verify whether Lin et al. 2023 appeared at ICML 2023. The venue is from memory; the arXiv ID is verified.

---

## Q2. Loss of plasticity: phenomenon, causes, remedies, and status in 2025-2026

### Takeaway
Loss of plasticity (LoP) is a robust, separate failure from forgetting. Networks trained for a long time on non-stationary data eventually learn new tasks no better than a shallow or linear model. Its symptoms include dormant/dead units, weight-norm growth, feature-rank collapse, unit linearization, curvature/Hessian collapse, and shrinking effective learning rates. These are several partly independent mechanisms, and no single metric explains them all. Remedies with evidence fall into two groups:
- **Injecting randomness or regeneration:** continual backprop, ReDo, shrink-and-perturb, resets, noisy SGD.
- **Constraining parameter and feature geometry:** L2 or L2-to-init, LayerNorm plus weight projection (NaP), rank and isometry regularizers, activation-function choice.

In 2025-26 the theory caught up. LoP has been formalized as gradient-invariant "trap" manifolds (ICLR 2026) and as Hessian spectral collapse (ICML 2026), and some papers argue LoP is partly an artifact of *abrupt* task switches.

### Cited Findings
**Core phenomenon**
- **[Recent] Dohare, Hernandez-Garcia, Lan, Rahman, Mahmood, Sutton, "Loss of plasticity in deep continual learning" (Nature 632, 2024; DOI 10.1038/s41586-024-07711-7):**
  - Standard deep-learning methods gradually lose plasticity in continual-learning settings until they learn no better than a shallow network.
  - This is shown on continual ImageNet variants and in RL, across a wide range of network and algorithm variations.
  - Fix: *continual backpropagation*, which continually and randomly reinitializes a small fraction of less-used units.
  - The authors conclude that gradient descent alone is insufficient and that sustained learning needs a random, non-gradient component.

  — [PMC full text](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11338828/); [arXiv 2306.13812](https://arxiv.org/abs/2306.13812v3); [Amii summary](https://www.amii.ca/research/loss-of-plasticity-in-deep-continual-learning)
- **[Recent] Dohare et al., earlier preprint findings:**
  - L2 regularization substantially eases LoP, especially combined with weight perturbation, i.e. shrink-and-perturb.
  - LoP correlates with more dead units, very large weights, and loss of unit diversity.
  - The preprint was retitled from "Loss of…" to "Maintaining Plasticity in Deep Continual Learning" in a later version.

  — [arXiv 2306.13812](https://arxiv.org/abs/2306.13812v2)

**Causes (Lyle et al. line)**
- **[Recent] Lyle et al., "Understanding Plasticity in Neural Networks" (ICML 2023):** LoP is closely tied to changes in loss-landscape curvature and often occurs *without* saturated units — [arXiv 2303.01486](https://arxiv.org/html/2303.01486v4)
- **[Recent] Lyle, Zheng, Khetarpal, van Hasselt, Pascanu, Martens, Dabney, "Disentangling the Causes of Plasticity Loss in Neural Networks" (arXiv Feb 2024; CoLLAs 2024, PMLR v274):**
  - LoP decomposes into multiple *independent* mechanisms, and intervening on any single one does not prevent it in every case.
  - Many of these mechanisms are unified by an underlying *preactivation distribution shift*.
  - New mechanisms include *unit linearization*, alongside known ones such as dead units.
  - *Target magnitude* alone explains a significant share of previously reported LoP in deep RL.
  - A combination of layer normalization and weight decay was found to be robust.

  — [PMLR v274](https://proceedings.mlr.press/v274/lyle25a.html); [arXiv 2402.18762](https://arxiv.org/pdf/2402.18762)
- **[Recent] Lyle et al., "Normalization and Effective Learning Rates in Reinforcement Learning" (NeurIPS 2024):**
  - Normalization layers couple parameter-norm growth to a *shrinking effective learning rate*. In CL this implicit schedule can decay to near zero too quickly for the problem's timescale.
  - Fix: *Normalize-and-Project (NaP)*, which pairs normalization with weight projection to keep the effective LR constant.
  - NaP significantly mitigates LoP on random-label continual classification and sequential Atari (ALE).

  — [arXiv 2407.01800](https://arxiv.org/pdf/2407.01800); [NeurIPS 2024 poster](https://neurips.cc/virtual/2024/poster/94626)

**Remedies**
- **[Recent] Kumar, Marklund, Van Roy, "Maintaining Plasticity in Continual Learning via Regenerative Regularization" (arXiv 2023; CoLLAs 2025, PMLR v274):** *L2 Init* regularizes weights toward their *initial* values rather than toward zero. The authors call this "regenerative regularization": it rejuvenates parameters that are no longer useful — [PMLR v274](https://proceedings.mlr.press/v274/kumar25a.html); [arXiv 2308.11958](https://arxiv.org/abs/2308.11958)
- **[Foundational] Ash & Adams, "On Warm-Starting Neural Network Training" (NeurIPS 2020):**
  - A warm-started network reaches the same training accuracy as one trained from scratch but *generalizes worse* (the "warm-start problem").
  - Fix: *Shrink, Perturb, Repeat*. Shrink the weights toward zero and add small random noise; the shrinking preserves what was learned and the noise rebalances gradients between old and new data.
  - The paper's own text is mixed on whether this fully closes the gap. It is described as efficient in one place, and elsewhere as "drastically increas[ing] training time without fully closing" the gap.

  — [NeurIPS 2020 paper](https://proceedings.nips.cc/paper_files/paper/2020/file/288cd2567953f06e460a33951f55daaf-Paper.pdf); [arXiv 1910.08475](https://arxiv.org/pdf/1910.08475)
- **[Recent] Follow-ups on warm starting:** "Slow and Steady Wins the Race" (arXiv 2406.02596) revisits warm starting and finds re-initialization methods such as shrink-and-perturb among the most effective remedies for lost plasticity. DASH (Shin et al., arXiv 2410.23495) reports better generalization than both scratch training and S&P with fewer steps. "When Does Re-initialization Work?" (arXiv 2206.10011) studies S&P on stationary data — [arXiv 2406.02596](https://ar5iv.labs.arxiv.org/html/2406.02596); [arXiv 2410.23495](https://www.arxiv.org/pdf/2410.23495v1); [arXiv 2206.10011](https://arxiv.org/pdf/2206.10011)
- **[Recent] Sokar et al., "The Dormant Neuron Phenomenon in Deep RL" (ICML 2023):** the fraction of inactive units grows during training. *ReDo*, which periodically reinitializes dormant units, reduces dormancy and improves performance — [arXiv 2302.12902](https://arxiv.org/pdf/2302.12902)
- **[Recent] "Measure gradients, not activations!" (arXiv 2505.24061, 2025):** ReDo's activation-based dormancy metric fails to identify neurons that have lost learning capacity in modern architectures with residual paths and LayerNorm (BRO-net). The authors propose gradient-based measures of neuronal activity instead — [arXiv 2505.24061](https://arxiv.org/html/2505.24061v1)

**2025-2026 theory and status**
- **[Recent] He/Prakash, Guo, Tiwari, Serapio, Tao, Greenwald, Konidaris, "Spectral Collapse Drives Loss of Plasticity in Deep Continual Learning":** NeurIPS 2025 ARLET workshop, then ICML 2026, PMLR v306.
  - LoP is preceded by *Hessian spectral collapse at new-task initialization*: meaningful curvature directions vanish, so gradient descent stops being effective.
  - The paper introduces "τ-trainability" as a necessary condition for training and claims it unifies existing plasticity-preserving algorithms.
  - A Kronecker-factored Hessian analysis motivates combining an effective-feature-rank regularizer with L2. The combination preserves plasticity in continual supervised learning and RL.

  — [NeurIPS 2025 page](https://neurips.cc/virtual/2025/136070); [PMLR v306](https://proceedings.mlr.press/v306/prakash26b.html)
- **[Recent] Joudaki, Lanzillotta, Samragh, Mirzadeh et al. (ETH Zürich/Apple), "Barriers for Learning in an Evolving World: Mathematical Understanding of Loss of Plasticity" (ICLR 2026):**
  - Defines *LoP manifolds*: parameter sets on which the loss gradient is everywhere tangent, so gradient flow cannot escape without outside intervention.
  - Two classes: *Frozen-Unit manifolds*, from activation saturation, and *Cloned-Unit manifolds*, from duplicated units.
  - Argues that properties that help generalization in static settings, namely low-rank representations and simplicity biases, directly cause LoP in CL.
  - With plain SGD, cloned networks stay confined to the manifold. Noisy SGD or Dropout lets them escape.
  - Validated on MLPs, ResNets, and ViTs.

  — [ICLR 2026 proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/511c7fd69db9f1ce7492a57285975849-Abstract-Conference.html); [arXiv 2510.00304](https://arxiv.org/abs/2510.00304v2); [Apple ML Research](https://machinelearning.apple.com/research/barriers-for-learning)
- **[Recent] Rosseau, Müller, Nowé (ICML 2026, arXiv 2606.09762):** relates plasticity to the empirical NTK and identifies *dynamical isometry* as a key mechanism for preserving it. An isometry-promoting regularizer reactivates dormant ReLU units and matches or beats existing methods on supervised and RL LoP benchmarks — [arXiv 2606.09762](https://arxiv.org/abs/2606.09762)
- **[Recent] Liu & Mou (arXiv 2602.09234, Feb 2026):** argue that LoP "is an artifact of abrupt task changes" and can be largely mitigated if the world changes gradually. This directly challenges the view that LoP is inherent — [arXiv 2602.09234](https://arxiv.org/abs/2602.09234)
- **[Recent] Lillo & Cheney, "Activation Function Design Sustains Plasticity in Continual Learning" (arXiv 2509.22562, 2025/26):** activation-function choice is a primary, architecture-agnostic lever against LoP — [arXiv 2509.22562](https://arxiv.org/abs/2509.22562v2)

### Inferences
- **Consensus as of late 2026:** LoP is a family of optimization pathologies, not one disease. The 2026 theory papers offer two complementary formalizations:
  - Gradient-invariant manifolds (Joudaki et al.), which explain why some *non-gradient* intervention is needed: noise, dropout, resets, continual backprop.
  - Curvature collapse (spectral collapse; isometry), which explains why rank and L2 regularizers help.

  Both agree with Dohare et al.'s Nature conclusion that pure gradient descent is not enough.
- The most consistently supported practical recipe across sources:
  - Normalization (LayerNorm) plus weight decay or L2-to-init.
  - Some regeneration: selective reinit (CBP/ReDo), shrink-and-perturb, or noise.
  - Watching the effective learning rate when normalization is used (NaP).
- **Open question:** Liu & Mou (2026) suggest LoP benchmarks with abrupt switches, such as permuted or random-label tasks, may overstate how severe LoP is in naturally drifting streams. Benchmark design is therefore a live issue.

### Gaps
- I found no large-scale, independent head-to-head benchmark from 2025-26 that compares CBP, ReDo, S&P, L2-Init, NaP, and the spectral/isometry regularizers under a common protocol. Most claims are each paper's own.
- Whether LoP matters at LLM scale (continual pretraining or fine-tuning of foundation models) was not covered by the retrieved sources.
- Lyle et al. 2024's "LayerNorm + weight decay" recommendation comes from my recollection of the paper body. The retrieved abstract confirms the multiple-mechanism and preactivation-shift claims, but I did not re-verify this specific recommendation.

---

## Q3. Representation drift, pretraining and scale, linear mode connectivity, and the warm-start problem

### Takeaway
Pretrained and larger models forget less. One proposed explanation is that their class representations become more orthogonal with scale. The 2025 theory refines this: the benefit comes from *laziness* (less feature drift), not from size itself. Multitask and continual solutions reached from the same initialization are often linearly mode-connected, which motivates CL methods that search along low-loss paths. The warm-start problem (Ash & Adams) is the supervised, "new data appended" version of loss of plasticity.

### Cited Findings
- **[Foundational] Ramasesh, Lewkowycz, Dyer, "Effect of Scale on Catastrophic Forgetting in Neural Networks" (ICLR 2022):** pretrained models forget less than models trained from scratch, and this robustness grows with both model size and pretraining dataset size. Class representations in pretrained models become *more orthogonal* as scale increases — [Google Research](https://research.google/pubs/effect-of-scale-on-catastrophic-forgetting-in-neural-networks/); [OpenReview PDF](https://openreview.net/pdf/54d452543db390a26979d51399ae9c6ed01f4de1.pdf)
- **[Recent] Graldi et al. (ICML 2025):** wider models help only insofar as they reduce feature learning (laziness). Prior scale-versus-forgetting results conflicted, and whether scaling *alone* reduces forgetting was open before this analysis — [arXiv 2506.16884](https://arxiv.org/abs/2506.16884)
- **[Foundational] Mirzadeh, Farajtabar, Gorur, Pascanu, Ghasemzadeh, "Linear Mode Connectivity in Multitask and Continual Learning" (ICLR 2021):** when started from the same initialization, multitask and continual solutions are connected by a linear low-error path. This motivates *MC-SGD*, which beats several baselines on vision CL benchmarks — [arXiv 2010.04495](https://arxiv.org/abs/2010.04495v1); [ICLR 2021](https://iclr.cc/virtual/2021/poster/2876)
- **[Foundational] Ash & Adams (NeurIPS 2020), the warm-start problem:** see Q2. Warm-started networks generalize worse than freshly initialized ones trained on the same data, and shrink-and-perturb partially fixes this — [arXiv 1910.08475](https://arxiv.org/pdf/1910.08475)
- **[Recent] Joudaki et al. (ICLR 2026):** low-rank representations and simplicity biases, which are desirable for static generalization, are what drive parameters into plasticity-killing manifolds. This links representation geometry to plasticity — [arXiv 2510.00304](https://arxiv.org/abs/2510.00304v2)

### Inferences
- There is a tension between the two halves of the stability-plasticity problem:
  - Pretraining and laziness keep representations stable, which reduces forgetting.
  - Low-rank, simplicity-biased, collapsed representations reduce plasticity.

  Large pretrained models may therefore sit at a favorable point for *stability* while being vulnerable to *plasticity* loss under long fine-tuning streams. This is my inference; I found no direct test of it.
- Linear mode connectivity plus Kaczmarz-style projection theory suggest a geometric reason why weight averaging and merging, and regularization toward a previous solution, work reasonably well in practice.

### Gaps
- I found no 2025-26 source that quantifies representation drift (e.g., CKA-based) in large foundation models during continual fine-tuning.
- I did not retrieve recent LMC/model-merging-for-CL results (2024-26), so that line is not cited beyond Mirzadeh et al.

---

## Q4. Connections to online learning, computational and PAC views, Bayesian CL, and neuroscience

### Takeaway
On the computational side, optimal CL in general requires *perfect memory* and solving an NP-hard problem (Knoblauch et al. 2020). This gives a principled reason why replay and coreset methods dominate pure regularization, and it frames practical CL algorithms as polynomial-time heuristics. On the optimization side, continual linear models are now analyzed with SGD and Kaczmarz tools, which gives universal rates. On the neuroscience side, complementary learning systems (hippocampal fast learning, slow neocortical consolidation via replay) remain the main biological motivation for replay.

### Cited Findings
- **[Foundational] Knoblauch, Husain, Diethe, "Optimal Continual Learning has Perfect Memory and is NP-hard" (ICML 2020, PMLR 119:5327-5337):**
  - Optimal CL algorithms generally solve an NP-hard problem and need *perfect memory*, defined as storing at least one element from each equivalence set.
  - This explains the strong performance of experience replay, episodic memory, and coresets relative to regularization-based approaches.
  - Practical CL algorithms are best viewed as polynomial-time heuristics for an NP-hard problem.

  — [PMLR v119](https://proceedings.mlr.press/v119/knoblauch20a.html); [arXiv 2006.05188](https://arxiv.org/pdf/2006.05188)
- **[Recent] Evron et al. (ALT 2026):** transfers tools between continual learning and SGD analysis. A random task ordering in CL is like SGD over tasks, which yields universal forgetting rates. This is a direct bridge to stochastic optimization and online-learning theory — [arXiv 2504.04579](https://arxiv.org/abs/2504.04579)
- **[Recent] Abel et al., "A Definition of Continual Reinforcement Learning" (NeurIPS 2023):** formalizes CRL as a setting in which "the best agents never stop learning", an implicit, indefinite search. It shows that multi-task RL and continual supervised learning are special cases — [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9d8cf1247786d6dfeefeeb53b8b5f6d7-Abstract.html); [arXiv 2307.11046](https://arxiv.org/abs/2307.11046v2)
- **[Recent] The Big World Hypothesis (Javed & Sutton 2024)** formalizes the idea that real-world environments exceed any agent's representational capacity, so continual adaptation is necessary rather than optional. It is cited this way by later work, e.g. "Rethinking the Foundations for Continual RL" — [arXiv 2504.08161](https://arxiv.org/pdf/2504.08161)
- **[Foundational] Complementary learning systems (CLS):** the hippocampus and neocortex play complementary roles, with specialized mechanisms that protect consolidated knowledge. CLS was proposed by McClelland et al. (1995) and updated by Kumaran et al. Transfer from hippocampus to neocortex through *replay* is the proposed mechanism that could mitigate catastrophic forgetting in ML — [Parisi et al. review, arXiv 1802.07569](https://arxiv.org/pdf/1802.07569); [Towards continual task learning…, arXiv 2112.14146](https://arxiv.org/pdf/2112.14146)
- **[Recent] Wang et al. survey (TPAMI 2024; arXiv 2302.00487):** covers theory (stability-plasticity, generalizability) and interdisciplinary links to neuroscience — [arXiv 2302.00487](https://arxiv.org/pdf/2302.00487)

### Inferences
- The NP-hardness and perfect-memory result together with "Replay can provably increase forgetting" (Q1) give a nuanced theoretical picture: *some* memory is necessary in general, but naive replay is not guaranteed to help.
- Bayesian CL treats recursive posterior updating as the ideal, with EWC and VCL as approximations. Under Knoblauch et al.'s result, any tractable approximate posterior necessarily loses information, which explains why purely regularization-based (approximate-Bayesian) methods underperform replay.

### Gaps
- **Bayesian CL:** I did not retrieve a primary 2023-26 source on Bayesian CL theory (e.g., posterior-approximation error bounds, VCL follow-ups). Claims about EWC and VCL as approximate Bayesian filtering come from background knowledge and are not cited here.
- **Online learning and regret:** I found no 2024-26 primary source giving regret bounds specifically for continual or lifelong deep learning in this session. The search returned none.
- **PAC and computability:** apart from Knoblauch et al. 2020, I retrieved no newer learnability or computability results (e.g., PAC lifelong learning, impossibility results for task-agnostic CL).
- I retrieved no recent (2024-26) neuroscience-inspired mechanism papers (e.g., metaplasticity, sleep-like replay, synaptic consolidation models) with evidence.

---

## Q5. Relationship to non-stationarity and plasticity in deep reinforcement learning

### Takeaway
Deep RL is non-stationary by construction (changing policy, bootstrapped targets, growing replay data), so it is where much of the plasticity-loss literature began: primacy bias and resets, dormant neurons and ReDo, and target-magnitude effects. A 2024 survey (updated April 2026) organizes more than 50 mitigations and finds that *general regularization* (LayerNorm, SpectralNorm) often beats RL-specific interventions.

### Cited Findings
- **[Recent] Klein, Miklautz, Sidak, Plant, Tschiatschek, "Plasticity Loss in Deep Reinforcement Learning: A Survey" (arXiv 2411.04832; v3 18 Apr 2026):**
  - Proposes a unified definition and taxonomizes more than 50 mitigation strategies.
  - Lists symptoms: dormant neurons, rank collapse, parameter-norm growth, gradient issues.
  - Links plasticity loss to performance plateaus, scaling failures, overestimation bias, and insufficient exploration.
  - Finds that general regularization often outperforms domain-specific interventions, and recommends starting with LayerNorm or SpectralNorm.
  - Notes gaps in evaluation practice.

  — [arXiv 2411.04832](https://arxiv.org/abs/2411.04832)
- **[Recent] Nikishin et al., "primacy bias" (ICML 2022):** agents overfit early interactions and lose the ability to update on new data; periodic resets mitigate this. Later work moved from the early-overfitting hypothesis to mechanistic explanations: dead neurons, weight-norm growth, feature-rank collapse — [Klein et al. survey](https://arxiv.org/pdf/2411.04832); [arXiv 2505.24061](https://arxiv.org/html/2505.24061v1)
- **[Recent] Sokar et al. (ICML 2023):** dormant neurons grow during RL training, and ReDo reinitializes them — [arXiv 2302.12902](https://arxiv.org/pdf/2302.12902)
- **[Recent] Lyle et al. 2024:** *target magnitude* alone explains a significant fraction of previously reported plasticity loss in deep RL — [arXiv 2402.18762](https://arxiv.org/pdf/2402.18762)
- **[Recent] Lyle et al. NeurIPS 2024 (NaP):** effective-LR decay caused by normalization plus norm growth; NaP mitigates LoP in sequential Atari — [arXiv 2407.01800](https://arxiv.org/pdf/2407.01800)
- **[Recent] On-policy deep RL (NeurIPS 2024):** a class of "regenerative" methods consistently mitigated plasticity loss across contexts. Some methods that work elsewhere failed here, sometimes doing worse than no intervention. *The specific paper URL was not retrieved*; this claim comes from a search summary and should be verified.
- **[Recent] MEAL benchmark for continual multi-agent RL (arXiv 2506.14990, June 2025):** found *notably smaller* LoP than prior studies despite more than 10B environment steps — [arXiv 2506.14990](https://arxiv.org/pdf/2506.14990)
- **[Recent] Reset & Distill (arXiv 2403.05066):** a recipe against negative transfer in continual RL that combines resets with distillation to keep old knowledge — [arXiv 2403.05066](https://arxiv.org/pdf/2403.05066)
- **[Recent] AltNet (arXiv 2512.01034, Dec 2025):** targets the plasticity-stability dilemma in RL — [arXiv 2512.01034](https://arxiv.org/pdf/2512.01034)
- **[Recent] Dohare et al. (Nature 2024)** also showed LoP in RL and that continual backprop helps — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11338828/)

### Inferences
- In RL, plasticity loss and catastrophic forgetting interact. Resets restore plasticity but destroy knowledge, which is why reset-plus-distill and selective reinit (ReDo/CBP) designs appear.
- The RL findings and the supervised findings converge on the same toolkit: normalization, L2/L2-init, selective reinit, noise. This supports viewing LoP as a general property of gradient-based learning under non-stationarity rather than something specific to RL.
- MEAL's smaller-than-expected LoP and Liu & Mou's "abrupt change" argument both suggest that the measured severity of LoP depends heavily on the benchmark.

### Gaps
- I did not identify and verify the exact NeurIPS 2024 on-policy RL plasticity paper (likely Juliani & Ash, "A Study of Plasticity Loss in On-Policy Deep RL", but unverified).
- I retrieved no primary sources on plasticity with very large RL models (e.g., BRO, SimBa scaling) beyond the mention in arXiv 2505.24061.
