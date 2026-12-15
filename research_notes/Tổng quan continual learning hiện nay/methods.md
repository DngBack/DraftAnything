# Continual Learning Methods: Taxonomy, Representative Methods, and State of the Art (2023–2026), with Emphasis on Pretrained Models

Scope: general ML methods. Class-incremental image classification is mentioned only because it is the standard testbed. LLM-specific CL is covered elsewhere and appears here only in passing. Pre-2023 material is labelled **[Background]**.

Research was done on 2026-12-14 with about 15 search/fetch calls. Original papers for the classic methods were cited by their arXiv IDs from memory and were **not re-fetched in this session**. Those citations are marked "(not re-fetched)".

---

## Q1. Classic families (regularization, replay, parameter isolation, optimization-based, distillation): which are still competitive?

### Takeaway
In the from-scratch setting, replay-based methods remain the most robust: simple experience replay beats elaborate methods once compute is constrained. Pure regularization and distillation methods (EWC, SI, LwF) are no longer competitive as standalone class-incremental methods. On a pretrained ViT, LwF ends at roughly 20–41% last accuracy, while simple prototype baselines reach 50–86%. The classic ideas mostly survive as components inside PTM-CL methods: gradient or subspace projection in InfLoRA, slow learning and classifier alignment in SLCA, distillation, and drift compensation.

### Cited Findings
- **[Background] Taxonomy (classic).** The families and their representative methods are:
  - Regularization: EWC ([arXiv 1612.00796](https://arxiv.org/abs/1612.00796)), SI ([arXiv 1703.04200](https://arxiv.org/abs/1703.04200)).
  - Distillation: LwF ([arXiv 1606.09282](https://arxiv.org/abs/1606.09282)), iCaRL, which combines distillation with exemplars and a nearest-mean classifier ([arXiv 1611.07725](https://arxiv.org/abs/1611.07725)).
  - Replay: DER/DER++ ([arXiv 2004.07211](https://arxiv.org/abs/2004.07211)).
  - Optimization-based: GEM ([arXiv 1706.08840](https://arxiv.org/abs/1706.08840)), A-GEM ([arXiv 1812.00420](https://arxiv.org/abs/1812.00420)), GPM gradient projection memory ([arXiv 2103.09762](https://arxiv.org/abs/2103.09762)).
  - Parameter isolation: PackNet ([arXiv 1711.05769](https://arxiv.org/abs/1711.05769)), Progressive Nets ([arXiv 1606.04671](https://arxiv.org/abs/1606.04671)).
  - All of these are (not re-fetched).
- **Compute-budgeted CL (CVPR 2023).** Prabhu et al. found that "sampling strategies, distillation, and FC layer corrections fail in a budgeted computational setup", and that "simple Naive methods based on experience replay outperform all the considered CL methods". This held across budgets and longer horizons on ImageNet2K and Continual Google Landmarks V2, in data-, class- and time-incremental settings. The authors argue that real systems are constrained by compute rather than storage. — [Prabhu et al., CVPR 2023](https://arxiv.org/pdf/2303.11165); [CVF page](https://openaccess.thecvf.com/content/CVPR2023/html/Prabhu_Computationally_Budgeted_Continual_Learning_What_Does_Matter_CVPR_2023_paper.html)
- A 2024 follow-up summarizes Ghunaim et al. as showing that simple and advanced regularization-based CL "struggle to perform effectively under computational budget constraints", and that simple replay is more effective. — [Adaptive Memory Replay, arXiv 2404.12526](https://arxiv.org/pdf/2404.12526)
- **Regularization and distillation collapse on top of a pretrained ViT-B/16-IN21K (exemplar-free, B0).**
  - LwF, Avg/Last: CIFAR-100 46.29/41.07; CUB 48.97/32.03; ImageNet-R 45.72/34.17; ImageNet-A 37.75/26.84.
  - Naive full Finetune: CIFAR-100 38.90/20.17.
  - SimpleCIL, which uses frozen-backbone prototypes and no training at all: CIFAR-100 87.57/81.26; CUB 92.20/86.73.
  - — [MOS, AAAI 2025, Table](https://arxiv.org/html/2412.09441v2)
- **Exemplar-free CIL from scratch ("cold start") is still an active area.** The core problem is feature drift of old-class prototypes when the backbone stays plastic.
  - SDC, 2020 [Background]: estimates drift of old classes from current-data drift. — [arXiv 2004.00440](https://arxiv.org/pdf/2004.00440)
  - EFC, ICLR 2024: a second-order drift approximation via an Empirical Feature Matrix. — [arXiv 2402.03917](https://arxiv.org/abs/2402.03917v2); [ICLR 2024](https://iclr.cc/virtual/2024/poster/19370)
  - LDC, 2024: a learnable drift-compensation projector. — [arXiv 2407.08536](https://arxiv.org/html/2407.08536v1)
  - EFC++, 2025: adds post-training prototype re-balancing. — [arXiv 2503.10439](https://arxiv.org/html/2503.10439v1)
- A 2026 preprint (CIRCLE) argues that drift-compensation methods get more expensive as the horizon grows, while frozen-backbone methods are cheap but weak under cold start. It proposes fixed "reservoir" features with streaming LDA heads. The venue and status are unverified and the arXiv ID looks unusual, so treat it with caution. — [arXiv 2606.27095](https://arxiv.org/pdf/2606.27095)
- **Hyperparameter-tuning critique (TMLR 04/2025).** Conventional CL evaluation is limited once hyperparameters are tuned. The paper compares final model size and total training time under each algorithm's best hyperparameters. — [TMLR 2025 (OpenReview PDF)](https://openreview.net/pdf/2a830c42806898fffb33b596a3f6cc6041b10767.pdf)

### Inferences
- **Still competitive:**
  - Replay, especially simple ER or DER++ given enough compute, in the from-scratch setting.
  - Subspace and gradient projection (GPM lineage), which reappears as InfLoRA (see Q2).
  - Prototype and nearest-mean classifiers (iCaRL lineage), which became the backbone of PTM-CL (SimpleCIL, RanPAC).
  - Classifier-bias correction, which reappears as SLCA's "classifier alignment".
- **No longer competitive as standalone CIL methods:** EWC, SI and LwF.
- **Weakened by pretrained models:** parameter isolation with growing architectures such as Progressive Nets. It is reborn as "one adapter or LoRA per task" (EASE, MOS, TUNA) and MoE adapters.
- In my reading, the field's centre of gravity shifted around 2023 from from-scratch ResNet-18 benchmarks (Mammoth, Avalanche) to frozen or lightly tuned pretrained ViTs (PILOT). The classic families now act mainly as design ingredients.

### Gaps
- I did not fetch Mammoth or Avalanche benchmark tables, so I have no 2024–2026 numbers for DER++/ER-ACE/X-DER on Seq-CIFAR-100 or TinyImageNet.
- I did not find a 2025–2026 head-to-head of GDumb versus modern replay methods.
- I did not verify current numbers for generative replay. It is generally considered expensive and largely superseded by prototype or feature replay in PTM settings, but this is unverified here.
- I could not retrieve the "Reflecting on the State of Rehearsal-free CL" paper ([OpenReview](https://openreview.net/pdf?id=34gnttpCr1)): it was blocked by a browser check.

---

## Q2. Pretrained-model-based CL (PTM-CL): prompts, adapters/LoRA, prototypes/first-session adaptation, analytic learning, SLCA, and 2024–2026 advances. Simple baselines vs complex methods?

### Takeaway
The evidence repeatedly shows that simple baselines are very strong:
- A frozen PTM with class-mean prototypes (SimpleCIL) beats L2P and DualPrompt on most benchmarks.
- RanPAC, which adds a random projection and decorrelated prototypes, cut error by 20–62% versus prior ViT methods with no replay.
- Methods that adapt the backbone a little (SLCA, EASE, MOS, TUNA) lead on harder, domain-shifted data such as ImageNet-R and ImageNet-A.
- A late-2026 preprint argues that one adapter plus a drift-corrected analytic classifier matches or beats multi-adapter methods at about 11x less energy.

### Cited Findings
- **Survey taxonomy.** Zhou et al. (IJCAI 2024) define three families. — [Zhou et al. survey](https://arxiv.org/html/2401.16386); [IJCAI 2024](https://ijcai.org/proceedings/2024/924.md)
  - **Prompt-based:** L2P (CVPR 2022), DualPrompt, S-Prompt (NeurIPS 2022), CODA-Prompt (CVPR 2023), DAP (ICCV 2023), APG (ICCV 2023), MoP-CLIP (WACV 2024).
  - **Representation-based:** SimpleCIL/ADAM (APER), RanPAC, LayUP, SLCA (ICCV 2023), EASE (CVPR 2024).
  - **Model-mixture-based:** ESN (AAAI 2023), PromptFusion, PROOF, LAE (ICCV 2023), ZSCL (ICCV 2023), CoFiMA, HiDe-Prompt.
- **Survey results (ViT-B/16-IN21K, B0, Avg/Last).**
  - SimpleCIL beats L2P and DualPrompt on most datasets. On CUB: SimpleCIL 92.20/86.73 vs L2P 67.05/56.25.
  - The authors conclude that "more complex systems do not guarantee better performance".
  - Representation-based methods are "generally competitive".
  - Methods struggle on datasets with a large domain gap from ImageNet, such as ImageNet-A.
  - — [Zhou et al. survey](https://arxiv.org/html/2401.16386)
- **Survey results (same setting), selected Avg/Last.**

  | Method | CIFAR-100 | ImageNet-R (Inc5) | ImageNet-A | VTAB |
  |---|---|---|---|---|
  | RanPAC | 93.51/89.30 | 75.74/68.75 | 64.16/52.86 | 92.56/91.83 |
  | EASE | 91.51/85.80 | 78.31/70.58 | — | 93.61/93.55 |
  | HiDe-Prompt | 91.22/89.92 | 76.20/74.56 | — | — |
  | CODA-Prompt | 89.11/81.96 | 64.42/55.08 | — | — |

  — [Zhou et al. survey](https://arxiv.org/html/2401.16386)
- **Evaluation pitfall: batch-wise task inference.** DAP uses batch-level voting at test time, which leaks task identity. With batch size 1, its CIFAR-100 Avg falls from 94.54 to 68.07 and ImageNet-A from 54.39 to 34.48, below L2P. The survey recommends batch-agnostic evaluation. — [Zhou et al. survey](https://arxiv.org/html/2401.16386)
- **RanPAC (NeurIPS 2023).**
  - Method: a frozen PTM, plus a fixed random projection with a nonlinearity to expand feature dimension, plus decorrelated class prototypes (an LDA- or ridge-style head).
  - Results: reduces final error by 20–62% versus prior ViT-B/16 methods on seven CIL benchmarks, with no rehearsal.
  - Scope: works with ViT, ResNet and CLIP features, and in class-, domain- and task-agnostic CL.
  - — [arXiv 2307.02251](https://arxiv.org/abs/2307.02251); [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/2793dc35e14003dd367684d93d236847-Abstract.html)
- **SLCA (ICCV 2023) and SLCA++ (2024).**
  - SLCA: sequential fine-tuning of the full backbone with a much lower learning rate ("slow learner") avoids representation overfitting. Post-hoc classifier alignment uses class-wise Gaussian statistics. — [SLCA](https://arxiv.org/html/2303.05118v4)
  - SLCA++: adds symmetric cross-entropy and a "Hybrid Slow Learner" that uses LoRA-style low-rank updates. It cuts learnable parameters from the full 85.80M. — [SLCA++ arXiv 2408.08295](https://arxiv.org/html/2408.08295v1)
- **Late-2024 SOTA snapshot (MOS, AAAI 2025; ViT-B/16-IN21K, exemplar-free, Avg/Last).**

  | Method | CIFAR-100 | CUB | ImageNet-R (Inc20) | ImageNet-A | ObjectNet | OmniBench | VTAB |
  |---|---|---|---|---|---|---|---|
  | MOS | 93.30/89.25 | 93.49/90.12 | 82.96/77.93 | 69.13/59.12 | 74.69/63.62 | 85.91/80.05 | 92.62/92.79 |
  | SLCA | 92.49/88.55 | — | 81.17/77.00 | 68.66/58.74 | — | — | — |
  | EASE | — | — | 81.74/76.17 | — | — | — | 93.61/93.55 |
  | CODA-Prompt | — | — | 77.97/72.27 | — | — | — | — |
  | SimpleCIL | — | — | 61.26/54.55 | — | — | — | — |

  - MOS uses adapter merging during training and training-free "self-refined" adapter retrieval at inference.
  - EASE still wins on VTAB.
  - MOS reports it is faster than L2P, DualPrompt and CODA-Prompt but gives only a figure. Its iterative retrieval inference cost is not quantified.
  - — [MOS arXiv 2412.09441](https://arxiv.org/html/2412.09441v2); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/34281)
- **InfLoRA (CVPR 2024).**
  - Method: LoRA branches constrained to a subspace that does not interfere with old tasks (GPM-style projection carried into PEFT).
  - Self-reported: CIFAR-100 86.51 ± 0.73 / 91.70 ± 0.32; DomainNet 74.53 / 79.57. — [arXiv 2404.00228](https://arxiv.org/html/2404.00228v3)
  - Independent C-LoRA reproduction (10 sessions): CIFAR-100 84.31; ImageNet-A 40.42; CUB 69.58; CARS 51.45.
  - Cost with 20 tasks: InfLoRA has 7.4M total expanded parameters (0.37M trainable per task) vs EASE's 23.6M. C-LoRA uses a fixed budget.
  - — [C-LoRA arXiv 2502.17920](https://arxiv.org/pdf/2502.17920)
  - Note: InfLoRA's ImageNet-A number in the C-LoRA reproduction (about 40) is far below the prototype methods (about 50–59 last). This is consistent with LoRA/prompt methods being weaker under domain shift, but the protocols differ.
- **TUNA (ICCV 2025).** Trains task-specific adapters with an orthogonality loss and fuses them into a universal adapter. At inference it selects the most confident task adapter by entropy and combines it with the universal adapter. It claims SOTA on CIFAR, ImageNet-R/A and ObjectNet; I did not retrieve exact numbers. — [arXiv 2508.08165](https://arxiv.org/html/2508.08165v1); [ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_Integrating_Task-Specific_and_Universal_Adapters_for_Pre-Trained_Model-based_Class-Incremental_Learning_ICCV_2025_paper.html)
- **"One Adapter, One Pass" (arXiv 2611.36251, 26 Nov 2026, under review at ESANN 2027).**
  - Claim: much of a single adapter's forgetting comes from the analytic classifier becoming stale, not from degraded representations.
  - Fix: closed-form drift compensation plus feature distillation lets one adapter outperform multi-adapter methods on all three benchmarks.
  - Cost: one forward pass instead of one per task, and about 11x less energy.
  - Separate adapters help only when tasks are clearly distinct.
  - Benchmark names and numbers were not on the abstract page.
  - — [arXiv 2611.36251](https://arxiv.org/abs/2611.36251)
- **Analytic learning (closed-form, exemplar-free).**
  - ACIL recasts CIL as recursive least squares and gives near-identical results across 5–50 phases.
  - DS-AL (AAAI 2024) proves equivalence to joint learning via concatenated RLS. It adds a compensation stream for linear under-fitting and reports results comparable to or better than replay methods on CIFAR-100 and ImageNet.
  - Follow-ups: REAL; GACL for generalized CIL.
  - Critique: analytic methods assume a fixed or slowly changing feature space (CIFNet).
  - — [DS-AL arXiv 2403.17503](https://arxiv.org/html/2403.17503v1); [REAL](https://ar5iv.labs.arxiv.org/html/2403.13522); [CIFNet arXiv 2509.11285](https://arxiv.org/pdf/2509.11285)
- **PEFT-CL survey (Apr 2025).** Coleman, Lomonaco et al. give a taxonomy of parameter-efficient continual fine-tuning (prompts, adapters, LoRA) and its trade-offs. — [arXiv 2504.13822](https://arxiv.org/html/2504.13822v2)
- **Tooling.** PILOT/LAMDA-PILOT uses official implementations and recommended hyperparameters, with the same checkpoints and task orders across methods. — [PILOT](https://www.researchgate.net/publication/389662915_PILOT_a_pre-trained_model-based_continual_learning_toolbox)
- **[Background, 2022]** "A Simple Baseline that Questions the Use of Pretrained-Models in CL" already showed that frozen-feature baselines rival PTM-CL methods. — [arXiv 2210.04428](https://arxiv.org/pdf/2210.04428)
- **LLM CL (brief, covered by another researcher).** Surveys organize LLM CL into continual pre-training, continual fine-tuning (instruction tuning) and continual alignment. — [arXiv 2603.12658](https://arxiv.org/html/2603.12658); [arXiv 2405.18653](https://arxiv.org/html/2405.18653v2)

### Inferences
- **Prompt methods (L2P, DualPrompt, CODA) appear to have been overtaken.** By 2024 they sit below prototype baselines on fine-grained or out-of-domain data. Their gains came partly from evaluation artefacts (DAP batch voting) and from the strength of the frozen backbone itself.
- **The current frontier (2024–2026) combines three ingredients:**
  1. Light backbone adaptation (first-session adapter, slow learner, or per-task adapters/LoRA).
  2. A statistics-based or closed-form classifier (prototypes, LDA, RLS, Gaussian classifier alignment).
  3. Some way to handle drift or interference (orthogonal subspaces, drift compensation, merging).
- The gap between the best complex method and RanPAC or SLCA is a few points on most benchmarks. For example, on CIFAR-100 Last: MOS 89.25, RanPAC 89.30 in the survey, SLCA 88.55. Simple baselines remain within noise on easy benchmarks, and the complex methods earn their keep mostly on ImageNet-R/A and ObjectNet.
- **Caveat on comparisons:** benchmark splits differ between papers (for example ImageNet-R Inc5 in the survey vs Inc20 in MOS). Numbers across tables are not strictly comparable.

### Gaps
- I did not retrieve exact numbers for TUNA, EASE vs RanPAC under one protocol, HiDe-Prompt follow-ups, CPrompt, or 2025–2026 CVPR/ICML/NeurIPS PTM-CL methods beyond MOS and TUNA. Other 2025–2026 SOTA claims are unverified.
- I found no independent 2025–2026 reproducibility study that re-runs all PTM-CL methods under identical hyperparameter tuning. PILOT uses authors' recommended hyperparameters, not per-method tuning.
- Almost all evidence uses ViT-B/16 pretrained on ImageNet-21K, so pretraining-data overlap with the downstream benchmarks is a confound (not quantified here).

---

## Q3. Model merging, weight interpolation and task arithmetic for CL; mixture-of-experts; exemplar-free CIL

### Takeaway
Merging has become a mainstream CL tool since 2024:
- Fine-tune sequentially, then merge task vectors (MagMax).
- Average with an exponential moving average (EMA) or Fisher weights (LAE, CoFiMA).
- Train models to be "merge-friendly" (MOBO, 2026).

Simple weight averaging is a strong baseline. MoE-adapter approaches add per-task experts and routers to frozen backbones, at the price of growing parameters and routing errors. Exemplar-free CIL is now the default setting for PTM-CL and is an active from-scratch subfield (EFC/LDC/EFC++).

### Cited Findings
- **MagMax (ECCV 2024).**
  - Method: sequentially fine-tune, form task vectors (fine-tuned minus pretrained weights), and merge by Maximum Magnitude Selection for each parameter.
  - Why it works: sequential fine-tuning reduces sign conflicts between task vectors.
  - Results: about 2.1% better on average than the second-best method in CIL; also gains in domain-incremental settings.
  - Plain weight averaging and random selection are also strong.
  - — [arXiv 2407.06322](https://arxiv.org/abs/2407.06322)
- **Mixture-based PTM-CL in the 2024 survey.**
  - LAE: an online and an offline model with EMA merging.
  - ZSCL: preserves CLIP's zero-shot ability.
  - CoFiMA: Fisher-weighted merging.
  - HiDe-Prompt: merges prompts after each stage.
  - Cost trade-off: ensembles must store all historical models; merging avoids that memory cost but adds compute for large backbones.
  - — [Zhou et al. survey](https://arxiv.org/html/2401.16386)
- **2025–2026 merging-for-CL papers.**
  - BECAME: Bayesian merging with a closed-form coefficient from a Laplace approximation. — [arXiv 2504.02666](https://arxiv.org/html/2504.02666v2)
  - Perturb-and-Merge: a two-stage framework that claims SOTA. — [arXiv 2505.22389](https://arxiv.org/html/2505.22389v4)
  - Holistic continual merging: interventions before, during and after merging (ICCV 2025 workshop). — [arXiv 2509.23592](https://arxiv.org/html/2509.23592v1)
  - MOBO (IJCAI 2026): optimizes new-task parameters to be merge-friendly during training; compared against ACMap and PM. — [IJCAI 2026](https://www.ijcai.org/proceedings/2026/0593.pdf)
  - MOS: adapter merging during training (see Q2). — [MOS](https://arxiv.org/html/2412.09441v2)
  - The common theme is that naive merging of task-specific models causes forgetting and scaling problems, and the fixes act on coefficients, training or pre/post steps. — [search summary of the above]
- **MoE.**
  - MoE-Adapters (CVPR 2024) expand a frozen CLIP with adapter experts and incrementally added task-specific routers.
  - Its Distribution Discriminative Auto-Selector sends out-of-distribution inputs to the original CLIP to keep zero-shot ability.
  - It claims SOTA with 60% less training-parameter burden.
  - — [arXiv 2403.11549](https://arxiv.org/html/2403.11549v2); [CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Yu_Boosting_Continual_Learning_of_Vision-Language_Models_via_Mixture-of-Experts_Adapters_CVPR_2024_paper.html)
  - SEMA (2024) self-expands modular adapters with an expandable weighting router. — [mentioned in search result for MOS](https://arxiv.org/abs/2412.09441)
  - CLARE (2026) applies adapter routing and expansion to vision-language-action models. — [arXiv 2601.09512](https://arxiv.org/pdf/2601.09512)
- **Exemplar-free CIL.** PTM-CL benchmarks in the survey and MOS are run exemplar-free by default. — [MOS](https://arxiv.org/html/2412.09441v2). For from-scratch exemplar-free methods (EFC, LDC, EFC++, analytic learning), see Q1 and Q2.

### Inferences
- **Merging and expansion are the two current answers to "parameter isolation".**
  - Expansion (EASE, MoE, per-task LoRA) keeps parameters separate but needs task or expert retrieval at inference, so cost grows with the number of tasks.
  - Merging keeps a single model (constant inference cost) but risks interference.
  - The 2026 "One Adapter" result and MagMax both suggest that consolidating into one model is often enough.
- The sign-conflict insight (sequential fine-tuning reduces conflicts) links task arithmetic to classic CL. Merging works better in CL than in independent multi-task merging.

### Gaps
- I have no unified benchmark comparing merging methods (MagMax, CoFiMA, BECAME, MOBO) against PTM-CL SOTA (MOS, TUNA, RanPAC) on the same splits.
- I did not find quantitative routing-error analyses for MoE-CL.

---

## Q4. What is SOTA on standard benchmarks now, and at what compute/memory cost?

### Takeaway
For exemplar-free CIL with ViT-B/16-IN21K, the top published numbers as of late 2024–2025 are around:
- 89–90% last accuracy on CIFAR-100 (B0 Inc5)
- about 90% on CUB
- about 78% on ImageNet-R
- about 59% on ImageNet-A
- about 64% on ObjectNet
- about 93% on VTAB

These come from MOS (AAAI 2025), with TUNA (ICCV 2025) claiming further gains. RanPAC and SLCA reach nearly the same level with far less machinery. Cost differences between methods are larger than accuracy differences:
- Prototype and analytic methods train only the head, in one pass.
- Per-task adapter methods grow parameters linearly and may need multiple forward passes.
- Ensembles store every model.
- In the compute-budgeted from-scratch regime, simple ER wins.

### Cited Findings
- **MOS best scores (Last):** CIFAR-100 89.25, CUB 90.12, ImageNet-R 77.93, ImageNet-A 59.12, ObjectNet 63.62, OmniBench 80.05. **EASE leads on VTAB** (93.55). — [MOS](https://arxiv.org/html/2412.09441v2)
- **RanPAC (no backbone training):** CIFAR-100 last 89.30; VTAB 91.83; ImageNet-A 52.86; ObjectNet 60.08. — [Zhou et al. survey](https://arxiv.org/html/2401.16386)
- **SLCA:** CIFAR-100 last 88.55; ImageNet-R 77.00; ImageNet-A 58.74; ObjectNet 61.30. — [MOS](https://arxiv.org/html/2412.09441v2)
- **Parameter costs.**
  - EASE: 23.6M expanded parameters at 20 tasks.
  - InfLoRA: 7.4M total, with 0.37M trainable per task. — [C-LoRA](https://arxiv.org/pdf/2502.17920)
  - MOS: adapter storage of B×L×2dr (no totals reported). — [MOS](https://arxiv.org/html/2412.09441v2)
  - SLCA: full fine-tuning (85.80M learnable parameters), cut by SLCA++'s hybrid low-rank version. — [SLCA++](https://arxiv.org/pdf/2408.08295)
- **Energy and inference.** Multi-adapter methods need one forward pass per task. A single-adapter method uses about 11x less energy. — [arXiv 2611.36251](https://arxiv.org/abs/2611.36251)
- **Per-family cost profile.**
  - Prompts are lightweight to store, which suits edge and federated settings.
  - Representation methods update only the classifier.
  - Ensembles store all models.
  - Merging adds compute for large backbones.
  - — [Zhou et al. survey](https://arxiv.org/html/2401.16386)
- **Compute-budgeted from scratch:** naive ER beats distillation, sampling and FC-correction methods. — [Prabhu et al. 2023](https://arxiv.org/pdf/2303.11165)

### Inferences
- **Practical recommendation the evidence supports:** start from a frozen or lightly adapted PTM with a prototype, LDA or analytic head (RanPAC, SimpleCIL/APER, ACIL-style). Add per-task adapters or merging only when the downstream domain is far from pretraining (ImageNet-A, ObjectNet). That is where MOS, SLCA and EASE gain roughly 5–10 points of last accuracy over RanPAC/SimpleCIL.
- **Benchmarks appear saturated on CIFAR-100, CUB and VTAB** (about 90%+), so differences there are within a point or two. Trends 2023–2026:
  - prompts → adapters/LoRA → merging and consolidation;
  - growing attention to energy, inference passes and fair evaluation;
  - CLIP/VLM-based CL (MoE-Adapters, ZSCL) that also preserves zero-shot ability.

### Gaps
- I found no verified 2026 leaderboard. TUNA's and 2025–2026 NeurIPS/ICLR methods' exact numbers were not retrieved, so "current SOTA" may be a few points higher than MOS.
- Wall-clock training and inference times across PTM-CL methods were not available numerically (MOS gives only a figure).
- No standardized compute-normalized PTM-CL comparison was found.
