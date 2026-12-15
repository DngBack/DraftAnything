# Continual Learning: Trends, Open Problems and Research Opportunities (as of Dec 2026)

Research notes compiled 2026-12-14. Dates of sources are marked inline. Items I could not verify via a fetched or searched source are listed under Gaps, not as findings.

## Q1. What do recent position papers and surveys (2024-2026) list as open problems?

### Takeaway
The position papers agree on four points. First, CL research has been dominated by memory-constrained incremental classification, which is a poor proxy for real needs. Second, compute, not storage, is usually the binding constraint. Third, in the foundation-model era the problem becomes how to keep large pretrained models current, personalized and composable: continual pre-training and fine-tuning, plus memory systems that combine in-context and in-weight learning. Fourth, evaluation is the bottleneck, because re-evaluating all prior capabilities is too expensive and benchmarks are artificial.

### Cited Findings
**Verwimp et al., "Continual Learning: Applications and the Road Forward" (TMLR 2024; arXiv Nov 2023, revised Mar 2024)**
- The authors surveyed 77 CL papers from ECCV'22 (20), CVPR'23 (20), NeurIPS'22 (20) and ICML'23 (17). Of these, 74/77 (96%) constrain the number of stored samples, and only 3 store all raw data — [arXiv 2311.11908v3](https://arxiv.org/html/2311.11908v3)
- On compute, 42/77 papers (more than 50%) do not discuss computational cost at all. 18 discuss it, 12 compare it, 3 constrain it and 2 optimize it — [arXiv 2311.11908v3](https://arxiv.org/html/2311.11908v3)
- Storing ImageNet-1K for a month costs about $0.66, while training on it once costs about $500, so 63 years of storage costs the same as one training run. The authors argue that many applications are "more compute-restricted than memory-restricted" — [arXiv 2311.11908v3](https://arxiv.org/html/2311.11908v3) (figure cited from Prabhu et al. 2023b)
- Five open problems where CL is expected to be part of the solution: model editing, personalization/specialization, on-device learning, faster (re-)training with warm starting, and reinforcement learning — [arXiv 2311.11908v3](https://arxiv.org/html/2311.11908v3)
- Four future directions: rethinking memory and compute assumptions, theory, large-scale CL, and CL in real-world environments — [arXiv 2311.11908v3](https://arxiv.org/html/2311.11908v3)

**Mitchell, Alliegro et al., "Continual Learning Should Move Beyond Incremental Classification" (arXiv Feb 2025)**
- Most CL work studies classification only, yet still claims state-of-the-art results. Current methods often fail on multi-target classification, robotics with constrained outputs, continuous task domains and higher-level concept memorization — [arXiv 2502.11927](https://arxiv.org/abs/2502.11927)
- Three challenges: (C1) the nature of continuity in learning problems, (C2) choosing spaces and metrics for similarity, and (C3) learning objectives beyond classification. Recommendations: formalize temporal dynamics as distribution processes, build methods for continuous task spaces, and use density-based objectives — [arXiv 2502.11927](https://arxiv.org/html/2502.11927v1)

**Bell, Quarantiello, ..., Lomonaco, "The Future of Continual Learning in the Era of Foundation Models: Three Key Directions" (arXiv Jun 2025, workshop paper)**
- Why foundation models still need CL: staleness after the knowledge cutoff, retraining costs ("tens of millions of dollars" at GPT-4.5 scale), personalization, task-shift and time-shift forgetting, centralization risks, and diminishing returns from scaling — [arXiv 2506.03320](https://arxiv.org/html/2506.03320v1)
- Three directions, each with open problems:
  - Continual Pre-Training: forgetting, the stability gap, and bias reinforcement from uncurated data.
  - Continual Fine-Tuning: specificity vs. generalization, and data scarcity and privacy. Relevant tools include LoRA, adapters, merging and federated learning.
  - Continual Compositionality & Orchestration: task decomposition, MoE specialization, multi-agent collaboration, and error cascades.
  — [arXiv 2506.03320](https://arxiv.org/html/2506.03320v1)
- The paper argues that continual pre-training belongs mainly to industrial labs, and that academia should focus on compositionality and orchestration — [arXiv 2506.03320](https://arxiv.org/html/2506.03320v1)

**Dagstuhl Seminar 25432, "Deep Continual Learning in the Foundation Model Era" (Oct 19-24, 2025; organizers Kanan, Mundt, Tuytelaars, van de Weijer; 23 participants)**
- Retraining foundation models from scratch is unsustainable. Four research directions came out of the seminar:
  1. New memory paradigms that mix parametric learning and in-context learning, with periodic distillation of context into weights.
  2. Efficient forgetting evaluation.
  3. The effect of scale and architecture on the stability-plasticity trade-off.
  4. Benchmarks beyond synthetic task sequences: personalization, multi-agent interaction, self-improvement loops, and unlearning, all under realistic compute.
  — [Dagstuhl Report 15(10)](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
- Kanan proposed changing the goal from minimizing forgetting to maximizing retained competence and forward transfer per unit of compute — [Dagstuhl Report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
- van de Ven and Hess found that feature-level forgetting, though small in absolute terms, is as severe as output-level forgetting relative to what was learned. Tuytelaars found that the slowest-learned samples are forgotten first. Twardowski found that unlearning one concept affects unrelated ones. van de Weijer introduced "open-world forgetting" in generative models, which occurs even with minimal updates. Mundt argued that adding knowledge without forgetting is unrealistic, since language and confounders drift (shown on a 250-year book corpus) — [Dagstuhl Report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
- Working-group conclusions:
  - Evaluation can cost more than the fine-tuning itself.
  - Factual, reasoning and behavioral forgetting may matter unequally.
  - Current benchmarks are "artificial" and should be grounded in unlearning, personalization and tool use.
  - Forgetting could be inferred from parameter or representation changes rather than full re-evaluation.
  — [Dagstuhl Report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)

**Dorovatas, Aljundi et al. (~25 authors incl. Mundt, Tuytelaars, van de Ven, Kanan), "Position: Modular Memory is the Key to Continual Learning Agents" (arXiv 2 Mar 2026; came out of Dagstuhl; keywords list ICML, venue unconfirmed)**
- Proposed architecture: a core pretrained model, a working memory (context) and a long-term memory, retrieved on demand and periodically consolidated into weights through infrequent in-weight-learning updates. It runs in an environment-driven regime and a self-driven consolidation regime that replays, compresses and forgets — [arXiv 2603.01761](https://arxiv.org/html/2603.01761v1)
- Open problems:
  - Learned policies for what to store, forget and retrieve.
  - Consolidation that generalizes rather than memorizes.
  - Transferring and merging neural memories across agents.
  - Metacognitive control.
  - Continued risks of forgetting, instability and loss of plasticity, even with infrequent updates.
  — [arXiv 2603.01761](https://arxiv.org/html/2603.01761v1)

**Other position work**
- "Position: Lifetime Tuning Is Incompatible with Continual Reinforcement Learning" (ICML 2025). Tuning hyperparameters over the whole lifetime does not identify algorithms that work well for continual RL (tested with DQN and SAC) — [mlanthology ICML 2025](https://mlanthology.org/icml/2025/mesbahi2025icml-position)

**LLM-specific surveys**
- Shi et al., "Continual Learning of LLMs: A Comprehensive Survey" (arXiv 2404.16789, ACM CSUR format). It splits continual LLM learning into vertical continuity (general to specific) and horizontal continuity (across time and domains) — [arXiv 2404.16789](https://arxiv.org/html/2404.16789v3)
- Guo et al., "Continual Learning for Generative AI: From LLMs to MLLMs and Beyond" (arXiv 2506.13045, 2025). Covers LLMs, MLLMs, VLA models and diffusion models — [arXiv 2506.13045](https://arxiv.org/pdf/2506.13045v4)
- Chen et al., "Continual Learning in LLMs: Methods, Challenges, and Opportunities" (arXiv 2603.12658, Mar 2026) — [arXiv 2603.12658](https://arxiv.org/html/2603.12658)

### Inferences
- The field's center of gravity has moved, between 2024 and 2026, from "class-incremental learning with small replay buffers" to "how to keep foundation models and agents updated under a compute budget". Memory is now redefined as weights + retrieval + context.
- The European CL community (KU Leuven, CVC, Pisa, Bremen, Toyota, Tübingen) is consolidating around a shared agenda. That makes position-aligned papers, on memory consolidation, cheap forgetting evaluation and compute-normalized metrics, more likely to get sympathetic reviews.

### Gaps
- I could not confirm whether arXiv 2502.11927 or 2603.01761 were accepted at ICML 2025 or 2026.
- I did not find an ICML 2026 CL position paper with a confirmed venue. arXiv 2608.16894 ("An Investigation of the NeurIPS and ICML 2025 Position Tracks") exists but was not read.
- I did not retrieve a primary Hadsell or Mitchell-style essay from 2024-2026.

## Q2. Emerging directions

### Takeaway
The most active emerging directions are:
- CL for LLM agents: memory, experience accumulation and self-evolution.
- Low-forgetting parameter updates for LLMs: sparse memory layers, test-time memorizing architectures, and the finding that on-policy RL forgets less than SFT.
- Data-free continual model merging.
- Continual unlearning.
- Embodied and multimodal CL.

Interest from industry and commentators rose sharply in late 2025, when CL was framed as a key missing capability for useful AI.

### Cited Findings
**Agents and self-evolution**
- "A Survey of Self-Evolving Agents" (arXiv 2507.21046; TMLR, Jan 2026) organizes the area by what to evolve, when and how. It flags open challenges in safety, scalability and co-evolution — [arXiv 2507.21046](https://arxiv.org/html/2507.21046v4)
- "Lifelong Learning of LLM-based Agents: A Roadmap" (arXiv 2501.07278, Jan 2025) — [arXiv 2501.07278](https://arxiv.org/html/2501.07278v1)
- Aljundi (Dagstuhl 2025) reported that in-context learning outperformed textual memory and fine-tuning in a core-reasoner plus short- and long-term memory design — [Dagstuhl Report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
- The ICLR 2026 workshop "Lifelong Agents: Learning, Aligning, Evolving" was held on Apr 26, 2026 — [lifelongagent.github.io](https://lifelongagent.github.io/)

**Architectures and updates for LLM CL**
- Google's Nested Learning (NeurIPS 2025; blog Nov 7, 2025) treats a model as nested multi-level optimization problems. Its proof-of-concept "Hope" is a variant of Titans and frames catastrophic forgetting as the central obstacle — [Google Research blog](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/?facet3=pdf)
- Sparse Memory Finetuning (Lin et al., FAIR/Berkeley, arXiv 2510.15103, Oct 2025) updates only the top memory-layer slots. When learning new facts (TriviaQA), held-out NaturalQuestions F1 drops 89% with full fine-tuning, 71% with LoRA and 11% with sparse memory fine-tuning — [arXiv 2510.15103](https://arxiv.org/html/2510.15103v1)
  - Follow-ups:
    - arXiv 2604.05248 (Apr 2026) adds TF-IDF and KL slot selection and retrofits Qwen-2.5-0.5B — [arXiv 2604.05248](https://arxiv.org/pdf/2604.05248)
    - arXiv 2605.03229 reports a smaller target gain than LoRA but less forgetting — [arXiv 2605.03229](https://arxiv.org/html/2605.03229)
- "RL's Razor" (Shenfeld, Pari, Agrawal, MIT; NeurIPS 2025 and ICLR 2026). At matched new-task accuracy, on-policy RL forgets less than SFT. Forgetting tracks the KL divergence between the fine-tuned and base policy on the new task — [arXiv 2509.04259](https://arxiv.org/abs/2509.04259); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10011312)

**Model merging and unlearning**
- Data-free continual model merging:
  - Null-space filtering — [arXiv 2509.21413](https://arxiv.org/pdf/2509.21413)
  - AIMMerging for LM CL — [arXiv 2509.17348](https://arxiv.org/pdf/2509.17348)
  - An ODE perspective (2026) — [arXiv 2605.19409](https://arxiv.org/pdf/2605.19409)
  - The modular-memory position paper names LoRA merging difficulties as a limitation — [arXiv 2603.01761](https://arxiv.org/html/2603.01761v1)
- Continual unlearning:
  - FIT (arXiv 2601.21682, Jan 2026) handles streams of deletion requests while resisting forgetting and post-unlearning recovery. It also introduces the PCH benchmark (personal info, copyright, harmful content) — [arXiv 2601.21682](https://arxiv.org/html/2601.21682v1)
  - A model-merging approach to continual MLLM unlearning — [arXiv 2608.04548](https://arxiv.org/pdf/2608.04548)

**Other directions**
- CL is being reframed as part of compositional, decentralized and federated systems: decentralized compositionality (Lomonaco) and modular robot learning (Mendez-Mendez) — [Dagstuhl Report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html); [arXiv 2506.03320](https://arxiv.org/html/2506.03320v1)
- Test-time and VLM adaptation (Ricci), CLIP-based CL (Liu), and continual pretraining benchmarks such as CoPeP (Patil) — [Dagstuhl Report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)

**Industry and commentator framing**
- Dwarkesh Patel (2025) calls CL "a huge bottleneck to the usefulness of these models" (secondary summary) — [Zvi Mowshowitz summary](https://thezvi.substack.com/p/dwarkesh-patel-on-continual-learning)

### Inferences
- Combining memory-augmented agents with periodic consolidation into weights is where the agent-memory community (NLP) and the classic CL community converge. This is an under-served intersection for ACL/EMNLP-type venues.
- The KL-to-base view of forgetting (RL's Razor) and sparse-update methods offer simple, testable hypotheses that can be extended to new settings: tool use, multi-turn agents, preference updates.
- Exemplar-free and data-free approaches such as merging, and the overlap of unlearning with CL, are motivated by privacy and retention constraints, but I found no single canonical survey on this.

### Gaps
- I did not verify primary sources for:
  - Titans and SEAL (Self-Adapting LMs).
  - The test-time training revival.
  - Dohare et al.'s loss-of-plasticity work (believed to be in Nature 2024; not confirmed in my searches).
  - Federated CL surveys and continual RL surveys from 2025-26.
- I did not retrieve explicit primary statements from DeepMind or Anthropic leadership calling CL a missing capability. I saw only an uncited LinkedIn claim, which I excluded.

## Q3. Publication trends, venues, workshops and groups

### Takeaway
I found no reliable per-venue CL paper counts for 2023-2026. Qualitatively, CL dropped out of ICLR's top-20 author keywords by 2025 even as overall submissions exploded, while dedicated events multiplied:
- CoLLAs, in its 5th edition in 2026
- NeurIPS workshops in 2024, 2025 and 2026
- an ICLR 2026 agents workshop
- Dagstuhl 2025

### Cited Findings
- ICLR 2025 had 11,603 submissions and 3,704 accepts — [ICLR2025 Fact Sheet](https://media.iclr.cc/Conferences/ICLR2025/ICLR2025_Fact_Sheet.pdf)
- ICLR 2026 had 19,525 valid submissions, 5,355 accepted (27.4%) — [ICLR 2026 retrospective](https://blog.iclr.cc/2026/03/31/a-retrospective-on-the)
- An analysis of ICLR author keywords from 2018 to 2025 found that "continual learning" was in the 2022 top 20 but not in the 2025 top 20, which is led by foundation model, evaluation and benchmark (search-snippet level; source not fully read) — [arXiv 2404.08403](https://arxiv.org/html/2404.08403v1)
- CoLLAs 2026 (5th edition) ran Sep 14-18, 2026 at POLITEHNICA Bucharest, with a main deadline of Apr 15, 2026 and a non-archival track due Jul 1, 2026. The CoLLAs 2025 proceedings are PMLR vol. 330 — [CFP](https://groups.google.com/g/continualai/c/uOOz1D9uE6c); [PMLR v330](https://proceedings.mlr.press/v330/)
- Workshops:
  - NeurIPS 2024: "Scalable Continual Learning for Lifelong Foundation Models" — [NeurIPS 2024](https://neurips.cc/virtual/2024/workshop/84716)
  - NeurIPS 2025: "AI That Keeps Up: Continual and Compatible Foundation Model Updates (CCFM)", Dec 7, 2025 — [CCFM schedule](https://sites.google.com/view/ccfm-neurips2025/schedule)
  - NeurIPS 2026: "Continual Learning in the Era of Foundation Models and Embodied Agents" — [NeurIPS 2026](https://neurips.cc/virtual/2026/workshop/137501)
  - ICLR 2026: "Lifelong Agents" — [site](https://lifelongagent.github.io/)
- Prominent groups, as seen in the Dagstuhl organizers and the position-paper author lists:
  - KU Leuven (Tuytelaars, Verwimp, Hess, van de Ven)
  - Rochester (Kanan)
  - Bremen (Mundt)
  - CVC Barcelona (van de Weijer, Liu)
  - Pisa (Lomonaco, Carta)
  - Toyota Motor Europe (Aljundi)
  - Tübingen (Prabhu)
  - Florence (Bagdanov)
  - Georgia Tech (Hayes)
  - MILA
  - On the industry side: Google (Nested Learning), FAIR/Meta (Sparse Memory FT) and MIT (Agrawal)
  — [Dagstuhl Report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html); [arXiv 2603.01761](https://arxiv.org/html/2603.01761v1)
- Paper lists: xialeiliu/awesome-incremental-learning on GitHub, and a HF dataset of CL papers — [GitHub](https://github.com/xialeiliu/awesome-incremental-learning); [HF dataset](https://huggingface.co/datasets/fineset-io/continual-learning-papers)

### Inferences
- In absolute numbers, CL papers have likely grown with conference size, while their share of keywords has shrunk. Much CL-like work is now labeled as "continual pre-training", "knowledge editing", "agent memory", "self-evolving", "model merging" or "test-time adaptation", so keyword counts undercount it.

### Gaps
- I could not find exact counts of CL papers per venue (NeurIPS, ICML, ICLR, CVPR, ACL) for 2023-2026. Getting them would require OpenReview or papercopilot metadata filtering, which I did not do.
- I did not confirm CLVision 2025/2026 (CVPR workshop) details, an ICML 2026 CL workshop, or the CoLLAs 2026 acceptance counts.

## Q4. Gaps between academic CL and real-world deployment

### Takeaway
In practice, teams periodically retrain from scratch, or warm-start, on all data. Academic CL optimizes for tight replay memory, which practitioners rarely face. The real constraints are compute, evaluation cost, the stability gap, and compatibility of updates. Case studies show warm-start or continual training can match retraining for much less compute, but broad cross-industry evidence is lacking.

### Cited Findings
- Common practice is full retraining on past and new data. Storage is cheap compared with compute, and most papers ignore compute — [arXiv 2311.11908v3](https://arxiv.org/html/2311.11908v3)
- In a Ubisoft case study (2023), lifelong learning matched retrain-from-scratch performance with roughly 2-40x less compute. Retraining happens only after noticeable decay — [arXiv 2305.09824](https://ar5iv.labs.arxiv.org/html/2305.09824)
- The stability gap, a temporary collapse on old tasks during new learning, is named as a key industrial obstacle — [paperswithcode: Overcoming the Stability Gap](https://cs.paperswithcode.com/paper/overcoming-the-stability-gap-in-continual)
- At the Dagstuhl seminar (2025), participants noted that evaluation can cost more than fine-tuning, that academic experimentation is limited by scale and cost, and that benchmarks are artificial — [Dagstuhl Report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
- Tuytelaars reported that careful initialization, regularization and batch sampling can roughly halve training time when updating — [Dagstuhl Report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
- Model updates need to be "compatible" for downstream users, which is the theme of the NeurIPS 2025 CCFM workshop — [CCFM](https://sites.google.com/view/ccfm-neurips2025/schedule)
- Unverified claim: Grubhub reportedly cut training compute 45x by moving from stateless to stateful daily training. This comes from a secondary MLOps blog only — [blog](https://deepak-karkala.github.io/blog/mlops/ch12_retrain_online_testing/guide_continual_learning.html)

### Inferences
- A deployment-relevant CL paper should report compute (FLOPs or GPU-hours) against a retrain-from-scratch and warm-start oracle, not only replay-buffer size.

### Gaps
- I found no large-scale industry survey quantifying retraining frequency or cost.
- The 2025 paper "Same Accuracy, Twice as Fast" (Verwimp, Hacohen, Tuytelaars) was seen only through a news summary and is unverified.

## Q5. Concrete research gaps that could make good paper topics

### Takeaway
The most defensible new projects sit where the 2025-26 position papers point but the evidence is still thin: cheap forgetting estimation, consolidation from agent memory into weights, compute-normalized benchmarks grounded in real update streams, continual unlearning, and testing whether the "low-KL ⇒ low forgetting" principle holds beyond the settings it was shown in.

### Cited Findings (gap -> source motivating it)
1. **Cheap forgetting measurement.** Predict forgetting from parameter or representation drift or a small probe set instead of full re-evaluation. Distinguish factual, reasoning and behavioral forgetting — [Dagstuhl Report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
2. **When and what to consolidate from context or memory into weights.** These are learned store, forget, retrieve and consolidate policies for agents, and generalization versus memorization during consolidation — [arXiv 2603.01761](https://arxiv.org/html/2603.01761v1)
3. **Compute-normalized CL metrics and benchmarks.** Kanan's "retained competence and forward transfer per unit compute", and compute-constrained rather than memory-constrained settings — [Dagstuhl Report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html); [arXiv 2311.11908v3](https://arxiv.org/html/2311.11908v3)
4. **Realistic benchmarks grounded in personalization, tool use, multi-agent interaction, self-improvement loops and unlearning** — [Dagstuhl Report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
5. **Beyond classification.** Continuous task spaces and generative or structured-output CL — [arXiv 2502.11927](https://arxiv.org/abs/2502.11927)
6. **Extending RL's Razor.** Does KL-to-base predict forgetting for agents, tool use, multi-turn or preference updates? Can KL-aware SFT close the gap with RL? — [arXiv 2509.04259](https://arxiv.org/abs/2509.04259)
7. **Sparse and modular updates at scale.** Sparse memory fine-tuning has been shown on fact learning only. Skills, reasoning and larger models are open questions — [arXiv 2510.15103](https://arxiv.org/html/2510.15103v1); [arXiv 2605.03229](https://arxiv.org/html/2605.03229)
8. **Continual unlearning.** This means long streams of deletion requests, cross-concept side effects, and robustness to relearning — [arXiv 2601.21682](https://arxiv.org/html/2601.21682v1); [Dagstuhl, Twardowski](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
9. **Error cascades and safety in continually evolving multi-agent or compositional systems** — [arXiv 2506.03320](https://arxiv.org/html/2506.03320v1); [arXiv 2507.21046](https://arxiv.org/html/2507.21046v4)
10. **Temporal drift where old knowledge should be revised, not preserved.** Mundt's argument that "no forgetting" is the wrong goal — [Dagstuhl Report](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
11. **Hyperparameter-selection protocols that don't leak future information** — [ICML 2025 position](https://mlanthology.org/icml/2025/mesbahi2025icml-position)

### Inferences
- For an NLP venue (ACL/EMNLP), items 1, 2, 4, 6 and 10 fit best. They can be done at academic scale with 0.5-8B models. They also match the agenda of senior CL researchers, who are likely reviewers and area chairs.
- Item 10 lines up with "knowledge revision" framings, where the goal is to overwrite outdated facts selectively. Evaluation would need to reward correct forgetting, which classic CL metrics penalize.

### Gaps
- I did not check whether items 1, 2 and 6 have been substantially addressed by papers from mid to late 2026 (e.g., NeurIPS 2026 accepts). A targeted arXiv search before committing to a topic is advised.
