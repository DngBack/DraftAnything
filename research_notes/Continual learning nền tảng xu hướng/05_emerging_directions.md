# Emerging and Cross-Cutting Directions in Continual Learning (2023–2026)

Scope: non-LLM and non-PTM-prompt directions only. Items marked **[verified]** were confirmed by search or fetch in this session. Items marked **[prior knowledge, not re-verified]** are well-known papers whose arXiv IDs I am confident of but did not re-check here. The report writer should spot-check those before citing.

## 1. Loss of plasticity: findings and mitigations that work

### Takeaway
Loss of plasticity is now treated as a second core failure mode of continual learning, alongside catastrophic forgetting. Networks trained for a long time on non-stationary data gradually lose the ability to learn at all. The landmark result is Dohare et al. (Nature 2024). Mitigations that work all add some non-gradient "variability": selective reinitialization (continual backprop, ReDo), shrink-and-perturb, L2 or regenerative regularization, and resets in RL. Lyle et al. (2024) argue that plasticity loss has several independent causes, so combining remedies works best.

### Cited Findings
- **Dohare, Hernandez-Garcia, Lan, Rahman, Mahmood, Sutton, "Loss of plasticity in deep continual learning," Nature 632 (Aug 2024), DOI 10.1038/s41586-024-07711-7** [verified]. Standard deep-learning methods gradually lose plasticity in continual settings "until they learn no better than a shallow network." Shown on continual ImageNet variants and RL. — [PMC full text](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11338828/); [arXiv 2306.13812](https://arxiv.org/abs/2306.13812v3)
- In the ImageNet experiments, backprop lost plasticity at all step sizes. Continual backpropagation, L2 regularization and Shrink-and-Perturb kept plasticity "apparently indefinitely." — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11338828/)
- Continual backprop periodically reinitializes a small fraction of low-utility units. The authors argue that sustained deep learning needs "a random, non-gradient component to maintain variability and plasticity." — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11338828/)
- The preprint was first titled "Maintaining Plasticity in Deep Continual Learning" (June 2023). It reported L2 combined with weight perturbation as a strong mitigation. — [arXiv v1](https://arxiv.org/abs/2306.13812v1)
- Dohare noted that evidence is hard to gather because "you have to run these experiments for a long, long time and it requires a lot of computational power." — [U. Alberta Folio, Oct 2024](https://www.ualberta.ca/en/folio/2024/10/deep-learning-methods-lose-their-ability-to-learn-over-time.html)
- **Ash & Adams, "On Warm-Starting Neural Network Training," NeurIPS 2020** [verified]. Warm-started networks generalize worse than ones retrained from scratch when data arrives in chunks, even at similar training accuracy. The fix, Shrink and Perturb, scales weights by λ and adds noise scaled by γ (later works use λ=0.4, γ=0.1). Its benefit is not explained by L2 regularization alone. — [arXiv 1910.08475](https://arxiv.org/abs/1910.08475v3); [NeurIPS paper](https://proceedings.nips.cc/paper_files/paper/2020/file/288cd2567953f06e460a33951f55daaf-Paper.pdf)
- **Sokar, Agarwal, Castro, Evci, "The Dormant Neuron Phenomenon in Deep RL," ICML 2023** [title and venue verified via citation]. Dormant units are units with near-zero activations. The paper proposes ReDo, which recycles dormant neurons. A 2024 survey notes it is unclear whether dormant neurons cause plasticity loss or are only a symptom. — [arXiv 2302.12902](https://arxiv.org/abs/2302.12902) [prior knowledge]; [Plasticity Loss in Deep RL survey, arXiv 2411.04832](https://arxiv.org/pdf/2411.04832)
- **Lyle, Zheng, Khetarpal, van Hasselt, Pascanu, Martens, Dabney, "Disentangling the Causes of Plasticity Loss in Neural Networks," arXiv 2402.18762 (Feb 2024; Google DeepMind)** [verified]. Plasticity loss splits into several independent mechanisms. Fixing only one rarely prevents it, but fixes can be combined for additive benefit. (Recalled, not re-verified: the paper recommends layer normalization plus weight decay as a robust combination.) — [arXiv 2402.18762](https://arxiv.org/html/2402.18762v1)
- **Lyle et al., "Understanding Plasticity in Neural Networks," ICML 2023**: links plasticity loss to loss-landscape curvature changes [prior knowledge]. — [arXiv 2303.01486](https://arxiv.org/abs/2303.01486)
- **Nikishin et al., "The Primacy Bias in Deep Reinforcement Learning," ICML 2022**: periodically resetting the last layers of an RL agent counters overfitting to early experience. Data-efficient RL is cited as where resets have been particularly effective. — [arXiv 2205.07802](https://arxiv.org/abs/2205.07802) [prior knowledge]; citation context in [arXiv 2410.23495](https://www.arxiv.org/pdf/2410.23495v1)
- **Kumar, Marklund, Van Roy, "Maintaining Plasticity in Continual Learning via Regenerative Regularization"** (L2-Init: regularize toward the initial weights; CoLLAs 2024) [prior knowledge]. — [arXiv 2308.11958](https://arxiv.org/abs/2308.11958)
- **Elsayed & Mahmood, "Addressing Loss of Plasticity and Catastrophic Forgetting in Continual Learning" (UPGD), ICLR 2024** [prior knowledge]. — [arXiv 2404.00781](https://arxiv.org/abs/2404.00781)
- "DASH" (KAIST) and "Slow and Steady Wins the Race" (arXiv 2406.02596) are follow-ups on warm-starting and plasticity [verified existence]. — [arXiv 2410.23495](https://www.arxiv.org/pdf/2410.23495v1); [arXiv 2406.02596](https://ar5iv.labs.arxiv.org/html/2406.02596)
- A dedicated survey exists: "Plasticity Loss in Deep Reinforcement Learning: A Survey" (arXiv 2411.04832, Nov 2024). — [arXiv](https://arxiv.org/pdf/2411.04832)
- Plasticity remained a live topic at CoLLAs 2025. Accepted papers include "Preserving Plasticity in Continual Learning with Adaptive Linearity Injection" and "A Good Start Matters: Enhancing Continual Learning with Data-Driven Weight Initialization." — [mlanthology CoLLAs 2025](https://mlanthology.org/collas/2025/)

### Inferences
- There is broad agreement that pure gradient descent on a fixed architecture is not enough for indefinite learning. Mitigations fall into three families: (a) reinitialization or recycling of units (CBP, ReDo, resets), (b) pulling weights toward the initial distribution (Shrink-and-Perturb, L2-Init), and (c) normalization and optimizer fixes (LayerNorm, weight decay, Adam-related tweaks).
- Plasticity and forgetting pull in opposite directions: resets restore plasticity but can cause forgetting. Methods that address both at once (UPGD) are a natural next step.

### Gaps
- Not verified: the exact list of mechanisms in Lyle et al. 2024, and whether plasticity loss matters at LLM pretraining scale.
- Not covered: work on how plasticity loss interacts with large pretrained backbones (2025–2026).

## 2. Online / streaming and compute-bounded CL; continual test-time adaptation

### Takeaway
From 2023 the field moved away from evaluating with unlimited compute and memory-constrained replay. Under realistic compute or real-time constraints, simple experience replay or uniform sampling beats most sophisticated CL methods (Prabhu et al. CVPR 2023; Ghunaim et al. CVPR 2023). Continual test-time adaptation (CoTTA and successors) is the unlabeled counterpart. Its main known problem is error accumulation and model collapse over long shift sequences.

### Cited Findings
- **Prabhu, Hammoud, Dokania, Torr, Lim, Ghanem, Bibi, "Computationally Budgeted Continual Learning: What Does Matter?" CVPR 2023, pp. 3698–3707** [verified]. Over 1,500 GPU-hours on ImageNet2K and Continual Google Landmarks V2. Under compute budgets, traditional CL methods (sampling strategies, distillation, partial fine-tuning) did not beat a simple baseline that samples uniformly from memory. The paper argues compute, not storage, is the real constraint in deployed systems. — [CVF](https://openaccess.thecvf.com/content/CVPR2023/html/Prabhu_Computationally_Budgeted_Continual_Learning_What_Does_Matter_CVPR_2023_paper.html); [CVPR poster](https://cvpr.thecvf.com/virtual/2023/poster/22046); [arXiv 2303.11165](https://arxiv.org/abs/2303.11165v2); [code](https://github.com/drimpossible/BudgetCL/blob/main/README.md)
- **Ghunaim, Bibi, Alhamoud, Alfarra, Hammoud, Prabhu, Torr, Ghanem, "Real-Time Evaluation in Online Continual Learning: A New Hope," CVPR 2023 Highlight (top 2.5%), pp. 11888–11897** [verified]. The stream keeps moving while the model trains, so slower methods see fewer samples. On CLOC (39M time-stamped geolocated images), simple experience replay beat every method considered, including ACE. — [CVF](https://openaccess.thecvf.com/content/CVPR2023/html/Ghunaim_Real-Time_Evaluation_in_Online_Continual_Learning_A_New_Hope_CVPR_2023_paper.html); [arXiv 2302.01047](https://arxiv.org/abs/2302.01047v3); [code](https://github.com/Yasir-Ghunaim/RealtimeOCL)
- **CLOC: Cai, Sener, Koltun, "Online Continual Learning with Natural Distribution Shifts," ICCV 2021** introduced the 39M-image geolocation stream [prior knowledge]. — [arXiv 2108.09020](https://arxiv.org/abs/2108.09020)
- **Mai, Li, Jeong, Quispe, Kim, Sanner, "Online continual learning in image classification: An empirical survey," Neurocomputing 2022** [prior knowledge]. — [arXiv 2101.10423](https://arxiv.org/abs/2101.10423)
- **Wang, Fink, Van Gool, Dai, "Continual Test-Time Domain Adaptation" (CoTTA), CVPR 2022, pp. 7201–7211** [verified]. Pseudo-labels drift and become unreliable under a continually changing target distribution. CoTTA counters this with weight- and augmentation-averaged pseudo-labels (mean teacher) and by stochastically restoring a small fraction of weights to source values, which limits forgetting. — [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_Continual_Test-Time_Domain_Adaptation_CVPR_2022_paper.html); [code](https://github.com/qinenergy/cotta)
- **Döbler, Marsden, Yang, "Robust Mean Teacher for Continual and Gradual Test-Time Adaptation" (RMT), CVPR 2023** [prior knowledge]. — [arXiv 2211.13081](https://arxiv.org/abs/2211.13081)
- **Press, Schneider, Kümmerer, Bethge, "RDumb: A simple approach that questions our progress in continual test-time adaptation," NeurIPS 2023** [prior knowledge]. On a long-horizon benchmark (CCC), many continual TTA methods eventually collapse below a non-adapting model. A method that simply resets to the pretrained model periodically is competitive. — [arXiv 2306.05401](https://arxiv.org/abs/2306.05401)
- Continual TTA remains active in 2025, e.g. "Class-aware Domain Knowledge Fusion and Fission for Continual Test-Time Adaptation" (arXiv 2510.12150). — [arXiv](https://arxiv.org/pdf/2510.12150)
- A NeurIPS 2026 workshop titled "Towards Test-Time Continual Learning Agents" shows TTA and CL converging. — [NeurIPS 2026 workshop page](https://neurips.cc/virtual/2026/workshop/137567)

### Inferences
- A recurring finding is that "resets and simple replay are strong baselines": RDumb in TTA, uniform replay in budgeted CL, ER in real-time OCL. This echoes the plasticity literature, where resets also work. The common conclusion is that much CL progress may come from evaluation protocols that ignore cost.
- Realistic CL evaluation now needs to report compute (FLOPs or GPU-hours), wall-clock delay, and long horizons.

### Gaps
- Not verified: ViDA (ICLR 2024) and other 2024–2026 continual TTA methods.
- Not retrieved: a 2024–2026 online CL survey beyond Mai et al. 2022.

## 3. Continual reinforcement learning and the "big world" hypothesis

### Takeaway
Continual RL now has a formal definition: Abel et al. (NeurIPS 2023) define it as a setting where the best agents never stop learning. The Alberta/Sutton school pairs it with the "big world" hypothesis: the world is far larger than the agent, so it can never represent the optimal policy and must keep tracking. That makes continual learning a necessity, not a niche problem. Plasticity loss is the main empirical obstacle in deep continual RL.

### Cited Findings
- **Abel, Barreto, Van Roy, Precup, van Hasselt, Singh, "A Definition of Continual Reinforcement Learning," NeurIPS 2023** [verified]. A continual learning agent is one that can be understood as carrying out an implicit search indefinitely. Continual RL is the setting where the best agents are all continual learning agents. Multi-task RL and continual supervised learning are special cases. — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9d8cf1247786d6dfeefeeb53b8b5f6d7-Abstract.html); [arXiv 2307.11046](https://arxiv.org/abs/2307.11046v2); [DeepMind](https://deepmind.google/research/publications/a-definition-of-continual-reinforcement-learning/)
- **Khetarpal, Riemer, Rish, Precup, "Towards Continual Reinforcement Learning: A Review and Perspectives," JAIR 2022** [prior knowledge]. — [arXiv 2012.13490](https://arxiv.org/abs/2012.13490)
- **Javed & Sutton, "The Big World Hypothesis and its Ramifications for Artificial Intelligence," Finding the Frame Workshop, RLC 2024** [verified via citations]. For many problems the world is orders of magnitude larger than the agent, which cannot represent the optimal value function or policy even with infinite data. Cheap algorithms that learn continually are therefore promising. — [Amii seminar summary](https://www.amii.ca/latest-from-amii/ai-seminar-series-2023-khurram-javed/); citation in [Lewandowski et al. arXiv 2512.23419](https://arxiv.org/abs/2512.23419v1)
- **Kumar et al., "The Need for a Big World Simulator," 2024 workshop paper**: a small agent in a bigger world cannot store everything, so new simulators are needed. — [arXiv 2408.02930](https://arxiv.org/html/2408.02930v1)
- **Lewandowski et al., "The World Is Bigger! A Computationally-Embedded Perspective on the Big World Hypothesis," arXiv Dec 2025**: proposes an "interactivity" objective for continual adaptation by a computationally embedded agent. — [arXiv 2512.23419](https://arxiv.org/pdf/2512.23419)
- Sutton and Javed co-founded a lab (Oak Lab per Sequoia) built on the premise that approximations must be updated continually because the world is vastly more complex than any agent. — [Sequoia podcast](https://sequoiacap.com/podcast/rich-sutton-and-khurram-javed-why-ai-models-stop-learning-and-how-to-start-it-again)
- Plasticity loss in deep RL has its own survey (arXiv 2411.04832). — [arXiv](https://arxiv.org/pdf/2411.04832)

### Inferences
- Continual RL is becoming the "agent" framing of CL. The CoLLAs venue name ("Lifelong Learning Agents") and the 2026 workshops on lifelong and test-time-continual agents (ICLR 2026 "Lifelong Agents: Learning, Aligning, Evolving"; [ICLR page](https://iclr.cc/virtual/2026/workshop/10000805)) point the same way.

### Gaps
- Not verified: 2024–2026 continual RL benchmarks (e.g. Continual World successors) or empirical comparisons.

## 4. Theory, 2023–2026: overparameterization, task similarity and ordering, scale, scaling laws

### Takeaway
Theory has matured in linear and overparameterized models. Forgetting can be arbitrarily bad in the worst case (Evron et al. 2022), and it depends non-monotonically on task similarity and overparameterization (Goldfarb et al. 2024). Empirically, scale and pretraining reduce forgetting (Ramasesh et al. 2022) but do not remove it. Fine-tuning forgetting follows power laws in the number of parameters tuned and the number of steps (Kalajdzievski 2024). Injecting about 1% of pretraining data largely prevents it (Béthune et al. 2025).

### Cited Findings
- **Evron, Moroshko, Ward, Srebro, Soudry, "How catastrophic can catastrophic forgetting be in linear regression?" COLT 2022** [verified]. With overparameterized linear models, sequential training acts like a projection (Kaczmarz) process. Without restrictions, task sequences can be built that make forgetting maximal. — [arXiv 2205.09588](https://arxiv.org/abs/2205.09588v1)
- **Goldfarb, Evron, Weinberger, Soudry, Hand, "The Joint Effect of Task Similarity and Overparameterization on Catastrophic Forgetting," ICLR 2024** [arXiv ID verified; venue from prior knowledge]. In highly overparameterized models, intermediate task similarity causes the most forgetting. Near the interpolation threshold, forgetting decreases monotonically with task similarity. — [arXiv 2401.12617](https://arxiv.org/abs/2401.12617)
- "Analysis of Overparameterization in Continual Learning under a Linear Model" (arXiv 2502.10442, Feb 2025) continues this line. — [arXiv](https://arxiv.org/html/2502.10442v1)
- **Lin, Ju, Liang, Shroff, "Theory on Forgetting and Generalization of Continual Learning," ICML 2023** [prior knowledge]. — [arXiv 2302.05836](https://arxiv.org/abs/2302.05836)
- **Ramasesh, Lewkowycz, Dyer, "Effect of Scale on Catastrophic Forgetting in Neural Networks," ICLR 2022** [verified]. Large pretrained models forget less than models trained from scratch. The resistance grows with model and pretraining-data size, and class representations become more orthogonal with scale. — [OpenReview PDF](https://openreview.net/pdf/54d452543db390a26979d51399ae9c6ed01f4de1.pdf); [arXiv 2110.11526](https://arxiv.org/abs/2110.11526v2)
- **Kalajdzievski, "Scaling Laws for Forgetting When Fine-Tuning Large Language Models," arXiv 2401.05605 (Jan 2024)** [verified]. Forgetting grows as a shifted power law in the number of parameters fine-tuned and the number of update steps. LoRA still forgets, and forgetting cannot be avoided by early stopping or by changing the number of parameters tuned. — [arXiv](https://arxiv.org/abs/2401.05605v1)
- **Béthune et al., "Scaling Laws for Forgetting during Finetuning with Pretraining Data Injection," arXiv 2502.06042 (2025; Apple)** [verified]. Mixing in as little as 1% pretraining data protects against forgetting of the pretraining set. — [arXiv](https://arxiv.org/pdf/2502.06042)
- The Dagstuhl 2025 seminar named "scale and architecture" as needing systematic study because they change the stability–plasticity trade-off. — [Dagstuhl Report 15(10) 25432](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)

### Inferences
- Answer to "does scale reduce forgetting?": partly. Larger pretrained models forget less per unit of shift, but forgetting under fine-tuning still follows predictable laws. Cheap replay of a little original data is the most robust remedy, consistent with the "replay is strong" theme in Section 2.
- Theory still lags practice: most results are for linear or NTK regimes.

### Gaps
- Not retrieved: specific 2023–2026 theory papers on task ordering and curriculum (e.g. the Evron/Soudry group's work on task orderings, and the 2023 linear classification follow-up). Mark as a gap.
- Not checked: a theory of plasticity loss.

## 5. Other directions: federated, edge, generative, unlearning, graph, applications, neuroscience-inspired

### Takeaway
CL is spreading into many sub-communities, each with its own survey literature: federated CL (several surveys from 2023–2025), continual graph learning, continual diffusion and customization, and edge/on-device learning. The newest structural trend is merging CL with unlearning, model editing and test-time adaptation into one "post-deployment model updating" agenda. CoLLAs 2026 explicitly lists them together. Neuroscience inspiration (consolidation, sleep, neuromodulation) remains a standing theme.

### Cited Findings
- **Federated CL surveys** [verified existence]:
  - Wang et al., "Federated Continual Learning for Edge-AI: A Comprehensive Survey," arXiv 2411.13740 (Nov 2024). Splits the field into federated class-, domain- and task-incremental CL. — [arXiv](https://arxiv.org/html/2411.13740v1)
  - Yang et al., "Federated Continual Learning via Knowledge Fusion: A Survey," arXiv 2312.16475 (Dec 2023). Centers on "spatial-temporal catastrophic forgetting." — [arXiv](https://arxiv.org/html/2312.16475v1)
  - Hamedi et al., "Federated Continual Learning: Concepts, Challenges, and Solutions," arXiv 2502.07059 (2025). Covers heterogeneity, stability, communication overhead and privacy. — [arXiv](https://arxiv.org/html/2502.07059v2)
- **Edge/on-device**: Verwimp et al. list on-device learning among open problems where CL is inevitable. — [arXiv 2311.11908](https://arxiv.org/abs/2311.11908)
- **Continual generative models**: Smith et al., "Continual Diffusion: Continual Customization of Text-to-Image Diffusion with C-LoRA" (arXiv 2304.06027, 2023) [prior knowledge]. — [arXiv](https://arxiv.org/abs/2304.06027)
- **Continual graph learning**: Zhang, Song, Tao, "CGLB: Benchmark Tasks for Continual Graph Learning" (NeurIPS 2022 Datasets & Benchmarks) and the survey "Continual Learning on Graphs: Challenges, Solutions, and Opportunities" (arXiv 2402.11565, 2024) [prior knowledge, not re-verified]. — [arXiv 2402.11565](https://arxiv.org/abs/2402.11565)
- **Unlearning, editing and TTA merging with CL**: the CoLLAs 2026 call lists memory, learning without forgetting, non-stationary optimization, post-inference adaptation, modular/compositional architectures, data removal/editing for privacy and safety, feedback-driven adaptation, neuroscience-inspired approaches and failure-mode analyses. It names "continual learning, unlearning, meta-learning, model editing, and test-time adaptation" as related areas. — [CoLLAs 2026 CFP](https://groups.google.com/g/continualai/c/uOOz1D9uE6c); [ML-news CFP](https://groups.google.com/g/ml-news/c/fP11vk8F7Dc)
- The Dagstuhl 2025 seminar flagged side effects of unlearning on unrelated concepts (Twardowski talk) and proposed unlearning as a benchmark domain. — [Dagstuhl 25432 report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
- **Applications**: a CoPeP talk on continual pretraining of protein language models (Patil, Dagstuhl 2025) shows the move into scientific and bio domains. — [Dagstuhl report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html). The CoLLAs 2025 CFP shows particular interest in robotics, neuroscience and education. — [CoLLAs 2025 CFP](https://groups.google.com/g/ml-news/c/b6w-wd5uAgQ)
- **Neuroscience-inspired**: Kudithipudi et al., "Biological underpinnings for lifelong learning machines," Nature Machine Intelligence 4:196–210 (March 2022), DOI 10.1038/s42256-022-00452-0, from the DARPA Lifelong Learning Machines program. It lists the key features of lifelong learning (acquiring new skills without compromising old ones, adapting to change, transferring knowledge) and surveys neuronal and non-neuronal biological mechanisms and their ML analogues. — [Nature MI](https://link.springer.com/article/10.1038/s42256-022-00452-0); [OSTI](https://www.osti.gov/biblio/1902727)
- **Energy and sustainability** is a rising theme. Dagstuhl 2025 talks included "How green is continual adaptation of Foundation Models, really?" (Bagdanov), "Rethinking Efficiency in Continual Learning" (Kudithipudi) and "Continual, Decentralized Compositionality for Sustainable AI" (Lomonaco). — [Dagstuhl report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)

### Inferences
- Unlearning is the mirror image of CL: deliberately forgetting while keeping the rest. Venues now treat both as part of one "model lifecycle" problem.
- Medical and recommender-system CL are known application areas, but this session found no specific 2023–2026 primary sources for them.

### Gaps
- Not verified: specific papers on TinyML/edge CL, sleep/replay-based consolidation (2023–2026), medical CL, or recommender-system CL.
- The arXiv 2606.11272 FCL survey (2026) appeared in results but could not be verified.

## 6. Position papers, critiques and venues: where the field is heading (2025–2026)

### Takeaway
The main road-map documents are Verwimp et al. (TMLR 2024, from Dagstuhl 2023) and the Dagstuhl 2025 seminar "Deep Continual Learning in the Foundation Model Era." They share four messages: (1) memory-constrained class-incremental benchmarks are artificial and over-studied; (2) compute and evaluation cost are the real constraints; (3) CL is needed for model editing, personalization, on-device learning, faster retraining and RL; (4) memory now spans parameters, retrieval and context. The leading venues are CoLLAs (Philadelphia 2025, Bucharest 2026) and agent- and test-time-oriented workshops at ICLR and NeurIPS 2026.

### Cited Findings
- **Verwimp, Aljundi, Ben-David, Bethge, Cossu, Gepperth, Hayes, Hüllermeier, Kanan, Kudithipudi, Lampert, Mundt, Pascanu, Popescu, Tolias, van de Weijer, Liu, Lomonaco, Tuytelaars, van de Ven, "Continual Learning: Applications and the Road Forward," TMLR 2024** (author list partly from prior knowledge; arXiv v3 28 Mar 2024). It grew out of the March 2023 Dagstuhl seminar on Deep Continual Learning. Sampling papers from ECCV'22, NeurIPS'22, CVPR'23 and ICML'23, the authors found that memory-constrained settings dominate. They argue CL will be part of the solution to model editing, personalization, on-device learning, faster (re-)training and RL. — [arXiv 2311.11908](https://arxiv.org/abs/2311.11908); [ISTA record](https://research-explorer.ista.ac.at/record/19408); [dblp](https://dblp.dagstuhl.de/rec/journals/tmlr/VerwimpABBCGHHK24.html)
- **Dagstuhl Seminar 25432, "Deep Continual Learning in the Foundation Model Era," Oct 19–24 2025**. Organizers: Kanan, Mundt, Tuytelaars, van de Weijer. DOI 10.4230/DagRep.15.10.119. Directions: (a) memory, i.e. combining parametric and in-context learning and periodically distilling context into weights; (b) cheaper forgetting evaluation, since evaluation can cost more than fine-tuning; (c) systematic studies of scale and architecture; (d) new benchmarks beyond synthetic task sequences: personalization, multi-agent interaction, self-improvement loops and unlearning under realistic compute. Working groups concluded that current benchmarks are artificial and that kinds of forgetting matter unequally by application. Notable talks: "The Myth of Catastrophic Forgetting" (Carta), "The Death of 'AGI' and the Rebirth of Continual Learning" (Kanan), "Three forms of continual learning from foundation models" (Aljundi). — [Dagstuhl report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html); [seminar page](https://dagstuhl.de/25432)
- **Bell et al., "The Future of Continual Learning in the Era of Foundation Models: Three Key Directions," arXiv 2506.03320 (June 2025; TCAI workshop 2025)**. CL stays essential, starting with continual pretraining to keep foundation models current. — [arXiv](https://arxiv.org/abs/2506.03320v1)
- **Realism critiques**: Prabhu et al. 2023 (compute), Ghunaim et al. 2023 (real-time), RDumb 2023 (long-horizon TTA) and Dohare et al. 2024 (long-horizon plasticity) all show that standard short, compute-free benchmarks are misleading (see Sections 1–2).
- **CoLLAs 2025** (4th edition, UPenn, Philadelphia, Aug 11–14 2025). CFP topics: CL in LLMs, continual RL, knowledge transfer, streaming and on-device learning, open-world learning, neuroscience-inspired methods, datasets and benchmarks. mlanthology lists 37 proceedings papers. TMLR offers a "CoLLAs certification." — [CFP](https://groups.google.com/g/ml-news/c/b6w-wd5uAgQ); [mlanthology](https://mlanthology.org/collas/2025/)
- **CoLLAs 2026** (5th edition, POLITEHNICA Bucharest, Sep 14–18 2026; submissions due Apr 15 2026). Topics as in Section 5, now explicitly including unlearning, model editing, TTA and "from simple models to LLMs." Non-archival track for journal, sister-conference and work-in-progress papers. — [CFP](https://groups.google.com/g/continualai/c/uOOz1D9uE6c); [non-archival CFP](https://groups.google.com/g/rl-list/c/jpZctlzIBxI)
- **2026 workshops**: ICLR 2026 "Lifelong Agents: Learning, Aligning, Evolving" ([ICLR](https://iclr.cc/virtual/2026/workshop/10000805); [site](https://lifelongagent.github.io/)); NeurIPS 2026 "Towards Test-Time Continual Learning Agents" ([NeurIPS](https://neurips.cc/virtual/2026/workshop/137567)).

### Inferences
- Dominant themes for 2025–2026: (1) CL on top of foundation models, i.e. continual pretraining, memory and context; (2) compute, energy and evaluation-cost realism; (3) agents (continual RL, lifelong and test-time agents); (4) plasticity; (5) one combined agenda of CL, unlearning, editing and TTA; (6) benchmarks tied to real applications such as personalization and science.
- The talk title "The Myth of Catastrophic Forgetting" and the Ramasesh scale results suggest the field is questioning how severe forgetting really is for large pretrained models, and shifting attention to plasticity, efficiency and knowledge accumulation.

### Gaps
- **"Mitchell et al. 2025"**: no position paper matching this description was found. It may be misattributed. Do not cite it without verification.
- **CLVision 2025/2026 (CVPR workshop)**: no details were retrieved, so its themes are unverified.
- No single "Is continual learning ready for the real world?" paper was located. The critique is spread across Prabhu 2023, Ghunaim 2023, RDumb 2023, Verwimp 2024 and Dagstuhl 2025.
- The outcomes and best papers of CoLLAs 2026 (held Sept 2026) were not retrieved.
