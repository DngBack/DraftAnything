# Continual Learning with Pre-Trained Models (PTM-based CL) in Vision and Multimodal Settings, 2022–2026

Note on verification: items marked [verified] were confirmed this session via web search/fetch (Dec 2026). Items marked [bg] are well-known papers whose arXiv IDs come from background knowledge and were not re-fetched this session. Their existence is not in doubt, but the report writer should double-check exact URLs before publishing.

## 1. Paradigm shift and prompt-based methods (L2P → DualPrompt → CODA-Prompt → S-Prompts → HiDe-Prompt) and their critiques

### Takeaway
Starting in 2022, class-incremental learning (CIL) moved from training ResNets from scratch to freezing a pre-trained ViT (usually ViT-B/16 on ImageNet-21K) and learning only lightweight prompts. Later re-evaluations show that much of the gain comes from the frozen backbone, not from the prompt-selection machinery. A plain prototype classifier (SimpleCIL) beats L2P and DualPrompt on most benchmarks, and query-based prompt selection works "despite, not because of" its design.

### Cited Findings
- Main prompt-based line:
  - L2P (Wang et al., CVPR 2022) [bg]: https://arxiv.org/abs/2112.08654
  - DualPrompt (Wang et al., ECCV 2022) [bg]: https://arxiv.org/abs/2204.04799
  - CODA-Prompt (Smith et al., CVPR 2023) [bg]: https://arxiv.org/abs/2211.13218
  - S-Prompts (Wang et al., NeurIPS 2022, domain-incremental with CLIP/ViT) [bg]: https://arxiv.org/abs/2207.12819
- The Zhou et al. survey (IJCAI 2024) puts L2P, DualPrompt, CODA-Prompt, DAP, S-Prompt, MoP-CLIP and APG in the "prompt-based" family. These methods tune lightweight prompts and keep the backbone frozen — [Zhou et al. survey, ar5iv](https://ar5iv.labs.arxiv.org/html/2401.16386) [verified]
- HiDe-Prompt (Liyuan Wang, Jingyi Xie, Xingxing Zhang, Mingyi Huang, Hang Su, Jun Zhu; NeurIPS 2023 spotlight) [verified]:
  - It splits the CIL objective into within-task prediction, task-identity inference and task-adaptive prediction.
  - It optimizes these parts with task-specific prompts, representation statistics and contrastive regularization.
  - It targets the weakness of prompt methods under self-supervised pre-training and reports gains of up to 15.01% on Split CIFAR-100 and 9.61% on Split ImageNet-R.
  - Sources: [NeurIPS](https://papers.neurips.cc/paper_files/paper/2023/hash/d9f8b5abc8e0926539ecbb492af7b2f1-Abstract-Conference.html), [arXiv 2310.07234](https://arxiv.org/abs/2310.07234)
- Critique 1, benchmark fairness:
  - DAP's instance-level prompt generation uses batch-level information at test time, which effectively leaks task identity.
  - With test batch size 1 ("DAP w/o BI"), CIFAR average accuracy falls from 94.54 to 68.07, below L2P.
  - The survey concludes that "the core improvements come from the batch voting information" and calls for batch-agnostic evaluation.
  - Source: [Zhou et al. survey](https://ar5iv.labs.arxiv.org/html/2401.16386) [verified]
- Critique 2, simple baselines win: SimpleCIL (frozen PTM plus class-prototype/NCM classifier, no training) beats L2P and DualPrompt on most of the seven survey benchmarks — [Zhou et al. survey](https://ar5iv.labs.arxiv.org/html/2401.16386) [verified]
- Critique 3, "Reflecting on the State of Rehearsal-free Continual Learning with Pretrained Models" (Thede, Roth, Hénaff, Bethge, Akata; CoLLAs 2024) [verified]:
  - Input-conditional query mechanisms work "not because, but rather despite them". They collapse toward standard PEFT shortcut solutions.
  - A simple, lightweight PEFT baseline often matches the published results.
  - The authors attribute the methods' efficacy to an implicit limit on the number of tunable parameters.
  - They argue for separating CL from first-task adaptation and for revisiting EWC and SI.
  - Source: [arXiv 2406.09384](https://arxiv.org/abs/2406.09384)
- Critique 4, robustness: the performance of state-of-the-art prompt-based approaches "degrades remarkably" under self-supervised pre-training (e.g., iBOT-21K) and fine-grained tasks (Split CUB-200) — [Towards a General Framework for CL with Pre-training, arXiv 2310.13888](https://arxiv.org/html/2310.13888v2) [verified]
- Critique 5, frozen-feature baseline: "A Simple Baseline that Questions the Use of Pretrained-Models in Continual Learning" argues that a frozen pre-trained feature extractor alone can match or beat CL methods on Split-CIFAR100 and CoRe50. It reports roughly 88.5% on 10-split CIFAR-100 with ViT-B/16 (IN-21K). The PDF text was garbled, so treat the number as approximate — [OpenReview](https://openreview.net/pdf?id=dnVNYctP3S) [verified existence]

### Inferences
- Prompt-based CL was the "first wave" (2022–2023). By 2024 the community largely moved its attention to representation-based and adapter/LoRA methods, after showing that prompt selection is not the active ingredient.
- Fair-evaluation problems are recurring: batch-level information, task-identity leakage, and different splits and seeds. They make cross-paper SOTA claims fragile.

### Gaps
- I did not fetch the original L2P, DualPrompt or CODA-Prompt papers this session, so their headline numbers (e.g., L2P's CIFAR-100 accuracy) are not quoted. Use the survey's re-run numbers below instead.

## 2. Adapter/PEFT, representation-based and model-merging methods (SLCA, ADAM/APER, RanPAC, EASE, first-session adaptation, LAE, InfLoRA, MoE adapters, MagMax)

### Takeaway
The strongest and most reproducible family uses a frozen or lightly adapted PTM: first-session adaptation, then class prototypes or analytic classifiers (ADAM/APER, RanPAC, EASE, SLCA). On top of these sit LoRA/adapter-subspace methods (InfLoRA) and model-mixture or merging methods (LAE, HiDe, MagMax). In the survey's unified re-evaluation, representation-based methods (RanPAC, EASE) are the most competitive. 2025–2026 CVPR/ICCV papers keep adding a few points over EASE on ImageNet-R and ImageNet-A.

### Cited Findings
- Survey taxonomy [verified] — [Zhou et al. survey](https://ar5iv.labs.arxiv.org/html/2401.16386):
  - Representation-based: SimpleCIL, ADAM, RanPAC, LayUP, EASE, SLCA.
  - Model-mixture-based: ESN, LAE, PromptFusion, PROOF, ZSCL, CoFiMA, HiDe-Prompt.
- ADAM/APER, "Revisiting Class-Incremental Learning with Pre-Trained Models: Generalizability and Adaptivity are All You Need" (Zhou, Cai, Ye, Zhan; arXiv 2303.07338, later IJCV) [bg]: https://arxiv.org/abs/2303.07338
  - The method adapts the PTM on the first task with PEFT and then concatenates the adapted and original features for a prototype classifier.
- SLCA (Zhang et al., ICCV 2023) [verified existence]:
  - "Slow learner": a small learning rate for the backbone, plus classifier alignment.
  - It acknowledges that ImageNet-R categories overlap with ImageNet-21K but argues the images are out-of-distribution.
  - Its extension SLCA++ argues for "unleashing sequential fine-tuning".
  - Sources: [arXiv 2303.05118](https://arxiv.org/html/2303.05118), [SLCA++ 2408.08295](https://arxiv.org/html/2408.08295)
- RanPAC (McDonnell, Gong, Parveneh, Abbasnejad, van den Hengel; NeurIPS 2023) [verified]:
  - It inserts a frozen random projection layer with a nonlinearity between PTM features and the head, and uses decorrelated class prototypes (Gram-matrix / ridge-style).
  - It reduces final error rates by 20%–62% versus prior methods on seven CIL benchmarks, with no rehearsal.
  - Source: [arXiv 2307.02251](https://arxiv.org/abs/2307.02251)
- EASE, "Expandable Subspace Ensemble for PTM-Based CIL" (Zhou et al., CVPR 2024) [bg: https://arxiv.org/abs/2403.12030]. Its role as the standard CVPR 2025 baseline is verified: DIA reports gains over EASE (see below).
- First-session adaptation: Panos et al., "First Session Adaptation: A Strong Replay-Free Baseline for Class-Incremental Learning" (ICCV 2023) [bg]: https://arxiv.org/abs/2303.13199. Thede et al. likewise separate first-task adaptation from true CL ([arXiv 2406.09384](https://arxiv.org/abs/2406.09384)) [verified].
- LAE, "A Unified Continual Learning Framework with General Parameter-Efficient Tuning" (Gao et al., ICCV 2023) [bg]: https://arxiv.org/abs/2303.10070. The survey lists it as model-mixture-based [verified].
- InfLoRA (Yan-Shuo Liang, Wu-Jun Li; CVPR 2024, pp. 23638–23647) [verified]:
  - It constrains each new task's LoRA update to a subspace designed to remove interference with old tasks.
  - Sources: [CVF open access](https://openaccess.thecvf.com/content/CVPR2024/html/Liang_InfLoRA_Interference-Free_Low-Rank_Adaptation_for_Continual_Learning_CVPR_2024_paper.html), [arXiv 2404.00228](https://arxiv.org/abs/2404.00228)
- Model merging, MagMax: Leveraging Model Merging for Seamless Continual Learning (Marczak, Twardowski, Trzciński, Cygert; ECCV 2024) [verified]:
  - Method: sequential fine-tuning, then merging by maximum-magnitude parameter selection. Sequential fine-tuning reduces sign conflicts between task vectors.
  - Simple merges (weight averaging, random selection) work surprisingly well.
  - It is on average 2.1% better than the second-best method on class-incremental benchmarks, and also covers domain-incremental learning.
  - Code: github.com/danielm1405/magmax
  - Sources: [arXiv 2407.06322](https://arxiv.org/abs/2407.06322), [ECCV poster](https://eccv2024.ecva.net/virtual/2024/poster/2317)
- 2025–2026 adapter papers [verified existence via CVF/arXiv]:
  - DIA, "Dynamic Integration of Task-Specific Adapters for CIL" (CVPR 2025): improves over EASE by +3.88 (ImageNet-R), +6.24 (ImageNet-A), +1.62 (CUB-200) and +1.94 (CIFAR-100) — [CVF PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_Dynamic_Integration_of_Task-Specific_Adapters_for_Class_Incremental_Learning_CVPR_2025_paper.pdf)
  - MoAL, "Knowledge Memorization and Rumination for PTM-based CIL" (CVPR 2025): builds on APER/EASE adapter tuning — [CVF PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Gao_Knowledge_Memorization_and_Rumination_for_Pre-trained_Model-based_Class-Incremental_Learning_CVPR_2025_paper.pdf)
  - "Adapter Merging with Centroid Prototype Mapping for Scalable CIL" (CVPR 2025): adapter merging; emphasizes inference-time cost as well as accuracy — [CVF PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Fukuda_Adapter_Merging_with_Centroid_Prototype_Mapping_for_Scalable_Class-Incremental_Learning_CVPR_2025_paper.pdf)
  - SEMA, "Self-Expansion of Pre-trained Models with Mixture of Adapters" (CVPR 2025) — [CVF supp](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Wang_Self-Expansion_of_Pre-trained_CVPR_2025_supplemental.pdf)
  - "Integrating Task-Specific and Universal Adapters for PTM-based CIL" (ICCV 2025) — [CVF PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_Integrating_Task-Specific_and_Universal_Adapters_for_Pre-Trained_Model-based_Class-Incremental_Learning_ICCV_2025_paper.pdf)
  - RSIAT, "Representation-Steered Incremental Adapter-Tuning for CIL with PTMs" (CVPR 2026): claims +1.47 on ImageNet-R over the runner-up — [CVF PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhao_Representation-Steered_Incremental_Adapter-Tuning_for_Class-Incremental_Learning_with_Pre-Trained_Models_CVPR_2026_paper.pdf)
- Reproduction toolbox: LAMDA-PILOT, released with the Zhou et al. survey — [IJCAI page](https://www.ijcai.org/proceedings/2024/0924) [verified]; repo github.com/sun-hailong/LAMDA-PILOT [bg]

### Inferences
- The field has converged on a recipe: (i) adapt the PTM a little (first session, slow learner, or task-specific adapters/LoRA), (ii) keep a training-free or analytic classifier on class prototypes, (iii) optionally ensemble or merge adapters.
- Gains in 2025–2026 are incremental, about 1–6 points over EASE on the hard domain-shift sets (ImageNet-R/A). The field looks saturated on CIFAR and CUB.
- MoE adapters and merging (MagMax, adapter merging) link PTM-based CL to the model-merging / task-arithmetic literature. They treat CL as "fine-tune per task, then merge".

### Gaps
- I did not get the original APER (IJCV) or EASE tables, or a joint-training upper bound from RanPAC, this session (the PDF did not parse).
- MoE-Adapters for ViT-only CIL and task-arithmetic CL papers beyond MagMax were not individually verified.

## 3. CL for CLIP / VLMs and continual instruction tuning of multimodal LLMs

### Takeaway
For CLIP, the defining problem is to learn new tasks while keeping zero-shot transfer. The key works are ZSCL (ICCV 2023), MoE-Adapters (CVPR 2024), C-CLIP (ICLR 2025) and Mind the Gap (ICCV 2025). For MLLMs, 2024–2026 brought benchmarks (CoIN, MLLM-CL, MLLM-CTBench) and LoRA/MoE routing methods. A 2026 critique, however, argues that these benchmarks' tasks are so separable that a cheap prototype router solves them.

### Cited Findings
- ZSCL, "Preventing Zero-Shot Transfer Degradation in Continual Learning of Vision-Language Models" (Zheng et al., ICCV 2023) [verified]:
  - It distills between the current and initial model in feature space, using an unlabeled reference dataset, and averages weights in parameter space.
  - Sources: [IEEE](https://ieeexplore.ieee.org/document/10377061/); arXiv 2303.06628 [bg]
- MoE-Adapters, "Boosting Continual Learning of Vision-Language Models via Mixture-of-Experts Adapters" (Yu et al., CVPR 2024) [verified as cited in reference lists; arXiv 2403.11549 bg] — [Mind the Gap, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Huang_Mind_the_Gap_Preserving_and_Compensating_for_the_Modality_Gap_ICCV_2025_paper.pdf)
- Mind the Gap (Huang et al., ICCV 2025) [verified]:
  - It argues that CLIP CL should minimize forgetting and also keep the original zero-shot ability, by preserving and compensating for the modality gap.
  - It finds that replay-based CLIP methods (PROOF, RAPF, CLAP) lose more zero-shot performance than non-replay methods.
  - Sources: [CVF](https://openaccess.thecvf.com/content/ICCV2025/papers/Huang_Mind_the_Gap_Preserving_and_Compensating_for_the_Modality_Gap_ICCV_2025_paper.pdf), [arXiv 2507.09118](https://arxiv.org/pdf/2507.09118)
- C-CLIP (ICLR 2025): an image-caption benchmark for multimodal continual learning. The VLM should keep its general performance while learning new image-text data — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/72fb9ab442fc60b7ae5d53bf6b478273-Paper-Conference.pdf) [verified]
- Other 2025–2026 CLIP CL work [verified existence]:
  - AFA, "Beyond CLIP Generalization: Against Forward & Backward Forgetting Adapter": claims to exceed CLIP's original zero-shot transferability — [arXiv 2505.07690](https://arxiv.org/abs/2505.07690)
  - "Memory-Free CL with Null Space Adaptation for Zero-Shot VLMs" — [arXiv 2510.21175](https://arxiv.org/pdf/2510.21175)
  - "CL with VLMs via Semantic-Geometry Preservation" (Mar 2026) — [arXiv 2603.12055](https://arxiv.org/pdf/2603.12055)
  - TASSO, task-specific subspace optimization (2026) — [arXiv 2608.21487](https://arxiv.org/pdf/2608.21487)
  - PROOF, PTM CL for CLIP with a projection-fusion design (Zhou et al.) [bg: arXiv 2305.19270]. The survey cites it as the multimodal extension [verified].
- VLM CL survey: "Continual Learning for VLMs: A Survey and Taxonomy Beyond Forgetting" (2025). It defines zero-shot degradation relative to the initial model — [alphaXiv 2508.04227](https://www.alphaxiv.org/abs/2508.04227v1) [verified existence]
- CoIN: A Benchmark of Continual Instruction Tuning for Multimodal LLMs (Cheng Chen, Junchen Zhu, Xu Luo, Heng Tao Shen, Jingkuan Song, Lianli Gao; NeurIPS 2024 Datasets & Benchmarks) [verified]:
  - 10 datasets, 8 task categories; evaluates instruction following and general knowledge.
  - Finding: MLLMs still forget catastrophically, and the main cause is "failure in intention alignment" rather than knowledge loss.
  - It proposes MoELoRA. Code: github.com/zackschen/CoIN
  - Sources: [NeurIPS](https://neurips.cc/virtual/2024/poster/97786), [arXiv 2403.08350](https://arxiv.org/abs/2403.08350v2)
- MLLM-CL (Zhao et al., arXiv 2506.05453, June 2025; v2 Oct 2025) [verified]:
  - It covers Domain CL (remote sensing, medical, autonomous driving, science, finance; IID evaluation) and Ability CL (non-IID evaluation).
  - Its method is MR-LoRA, an MLLM-based router plus LoRA experts.
  - Source: [arXiv](https://arxiv.org/abs/2506.05453v1)
- Critique, "Is Our Benchmark Enough? An Analysis of Continual Learning for MLLMs" (Van-Tuan Tran, Shruthi Gowda, Merim Dzaferagic, Marco Ruffini; ICML 2026 workshop "Continual Adaptation at Scale", oral) [verified]:
  - RePro, a training-free, replay-free prototypical router on frozen features, matches MR-LoRA's MLLM router at much lower cost.
  - Shared experts do not help.
  - MLLM-CL tasks are "highly separable" in representation space, and the fixed task order makes conclusions curriculum-specific.
  - The authors recommend overlapping task manifolds, multiple orders, fine-grained shifts and forward-transfer metrics.
  - Source: [ICML](https://icml.cc/virtual/2026/74636)
- More MLLM CL work [verified existence]:
  - MLLM-CTBench (Aug 2025): weaker models degrade more under continual instruction tuning than stronger ones (e.g., Qwen2.5-VL) — [arXiv 2508.08275](https://arxiv.org/html/2508.08275v2)
  - "MCL for MLLMs: Benchmarking Forgetting in Task-Incremental Multimodal Learning" (ICCV 2025 Workshop MCL) — [CVF](https://openaccess.thecvf.com/content/ICCV2025W/MCL/html/Li_MCL_for_MLLMs_Benchmarking_Forgetting_in_Task-Incremental_Multimodal_Learning_ICCVW_2025_paper.html)
  - SEFE, Superficial and Essential Forgetting Eliminator for multimodal continual instruction tuning — [arXiv 2505.02486](https://arxiv.org/pdf/2505.02486)
  - Routing-based CL for MLLMs (v3, Apr 2026): token-level routing without task IDs. Under sequential fine-tuning, MMBench drops from 79.1 to 67.1 for the 2B model — [arXiv 2511.01831](https://arxiv.org/html/2511.01831)
  - MICL, Modality-Inconsistent CL of MLLMs (image/audio/video; captioning/QA; accepted TMLR 2026 per search summary) — [arXiv 2412.13050](https://arxiv.org/abs/2412.13050)
  - "Hidden Forgetting in Continual Multimodal Learning: When Accuracy Survives but Grounding Fails" (2026): accuracy metrics can hide forgetting of grounding — [arXiv 2607.02020](https://arxiv.org/pdf/2607.02020)
  - Surveys: "When Continual Learning Meets MLLMs: A Survey" — [arXiv 2503.01887](https://arxiv.org/pdf/2503.01887); "CL for Generative AI: From LLMs to MLLMs and Beyond" — [arXiv 2506.13045](https://arxiv.org/pdf/2506.13045)

### Inferences
- The 2025–2026 trend is: LoRA/MoE experts plus routing for MLLMs, and zero-shot preservation (modality gap, null-space, subspace) for CLIP.
- The ICML 2026 critique of MLLM CL benchmarks mirrors the 2024 critiques of ViT CIL: separable tasks plus strong frozen features mean a prototype or NCM router is enough. This is the "too easy" theme moving to multimodal settings.
- CoIN's finding (forgetting is mostly alignment / instruction-format loss) and SEFE's "superficial vs essential" split point to a distinct MLLM forgetting type that is not knowledge loss.

### Gaps
- I did not find a head-to-head quantitative table for ZSCL vs MoE-Adapters on the MTIL benchmark this session.
- The CVPR 2026 and NeurIPS 2025 CLIP-CL papers were not exhaustively enumerated.
- The venues of the dynamic cross-modal prompt and CRAM MLLM papers (seen in reference lists) were not confirmed.

## 4. Surveys, benchmarks and pretraining-data overlap concerns

### Takeaway
The reference survey is Zhou et al. (IJCAI 2024), with the LAMDA-PILOT code. The standard benchmarks are CIFAR-100, CUB-200, ImageNet-R, ImageNet-A, ObjectNet, OmniBenchmark and VTAB, using ViT-B/16 on IN-21K. The survey itself calls evaluating on ImageNet "meaningless" because of pre-training overlap, and it calls for new benchmarks with data PTMs have not seen.

### Cited Findings
- Zhou, Sun, Ning, Ye, Zhan, "Continual Learning with Pre-Trained Models: A Survey" [verified]:
  - IJCAI-24 Survey Track, pp. 8363–8371, DOI 10.24963/ijcai.2024/924; arXiv 2401.16386; code LAMDA-PILOT.
  - Sources: [IJCAI](https://www.ijcai.org/proceedings/2024/0924), [arXiv](https://arxiv.org/abs/2401.16386)
- The survey says that because PTMs are pre-trained on ImageNet-21K, evaluating on ImageNet is "meaningless". It uses large-domain-gap sets (ImageNet-A, ObjectNet, OmniBenchmark, VTAB) because CIFAR and CUB are less challenging. It notes PTMs "seldom encounter unfamiliar information" and calls for new benchmarks — [survey](https://ar5iv.labs.arxiv.org/html/2401.16386) [verified]
- The SLCA authors concede that ImageNet-R classes overlap with IN-21K but argue the images are OOD — [SLCA](https://arxiv.org/html/2303.05118) [verified]
- Thede et al. deliberately pick benchmarks that differ from ImageNet and highlight ObjectNet as realistic — [arXiv 2406.09384](https://arxiv.org/abs/2406.09384) [verified]
- Survey future directions: LLM CL / model editing; multimodal PTMs (CLIP, e.g., PROOF); resource-restricted / edge CL; new benchmarks with data PTMs have not seen — [survey](https://ar5iv.labs.arxiv.org/html/2401.16386) [verified]
- Field-level 2026 reflection: "Continual Learning in Transition" — [arXiv 2608.06216](https://arxiv.org/pdf/2608.06216). Also "Forget Forgetting: Continual Learning in a World of Abundant Memory", which questions memory-constrained assumptions — [arXiv 2502.07274](https://arxiv.org/pdf/2502.07274). Both verified to exist; content not read in detail.

### Inferences
- The "too easy" debate has two sides:
  - Critics: the backbone already knows the classes, so NCM on frozen features is near-SOTA and methods are mostly first-task adaptation.
  - Defenders: PTM-based CL is the realistic deployment setting, and ImageNet-A, ObjectNet, OmniBenchmark and VTAB still show large drops.
- The emerging consensus calls for pretraining-disjoint benchmarks, batch-agnostic evaluation, multiple task orders, and reporting a frozen-backbone NCM baseline.

### Gaps
- I found no systematic, quantitative audit of pretraining-data overlap (e.g., deduplication of LAION/IN-21K against the CL test sets) specifically for PTM-based CL.
- A dedicated McDonnell-authored survey was not found. McDonnell's main contribution here is RanPAC.

## 5. What results show (accuracy levels, gap to joint training) and open problems

### Takeaway
On ViT-B/16 IN-21K, the best rehearsal-free methods reach about 90–94% average accuracy on CIFAR-100, CUB and VTAB, but only about 64–78% on ImageNet-R and ImageNet-A. On ImageNet-A, last-task accuracy for the strongest survey methods is about 49–55%. Because the prototype-only baseline is close behind, much of the performance is "free" from pre-training.

### Cited Findings
Table 1. Survey re-run results, average accuracy / last-stage accuracy — [Zhou et al. survey](https://ar5iv.labs.arxiv.org/html/2401.16386) [verified]

| Method | CIFAR | CUB | IN-R | IN-A | ObjNet | Omni | VTAB |
|---|---|---|---|---|---|---|---|
| L2P | 85.94/79.93 | 67.05/56.25 | 66.53/59.22 | 49.39/41.71 | 63.78/52.19 | 73.36/64.69 | 77.11/77.10 |
| DualPrompt | 87.87/81.15 | 77.47/66.54 | 63.31/55.22 | 53.71/41.67 | 59.27/49.33 | 73.92/65.52 | 83.36/81.23 |
| CODA-Prompt | 89.11/81.96 | 84.00/73.37 | 64.42/55.08 | 53.54/42.73 | 66.07/53.29 | 77.03/68.09 | 83.90/83.02 |
| SimpleCIL (no training) | 87.57/81.26 | 92.20/86.73 | 62.58/54.55 | 59.77/48.91 | 65.45/53.59 | 79.34/73.15 | 85.99/84.38 |
| ADAM+Adapter | 90.65/85.15 | 92.21/86.73 | 72.35/64.33 | 60.47/49.37 | 67.18/55.24 | 80.75/74.37 | 85.95/84.35 |
| RanPAC | 93.51/89.30 | 93.13/89.40 | 75.74/68.75 | 64.16/52.86 | 71.67/60.08 | 85.95/79.55 | 92.56/91.83 |
| EASE | 91.51/85.80 | 92.23/86.81 | 78.31/70.58 | 65.34/55.04 | 70.84/57.86 | 81.11/74.85 | 93.61/93.55 |
| HiDe-Prompt | 91.22/89.92 | 89.75/89.46 | 76.20/74.56 | 61.41/49.27 | 70.13/62.84 | 76.60/77.01 | 91.24/92.78 |
| DAP (batch info) | 94.54/90.62 | 94.76/94.63 | 80.61/74.76 | 54.39/46.32 | 72.08/59.51 | 86.44/80.65 | 84.65/84.64 |
| DAP w/o batch info | 68.07/58.16 | 65.27/52.05 | 50.40/37.99 | 34.48/21.84 | 50.47/37.55 | 65.43/52.53 | 79.63/79.87 |

- Survey's reading of these results: representation-based methods (ADAM, RanPAC) are the most competitive, SimpleCIL beats L2P and DualPrompt on most benchmarks, and almost all methods do well on CIFAR-100 but struggle on large-domain-gap sets such as ImageNet-A — [survey](https://ar5iv.labs.arxiv.org/html/2401.16386) [verified]
- RanPAC cuts final error by 20–62% versus prior methods — [arXiv 2307.02251](https://arxiv.org/abs/2307.02251) [verified]
- MLLMs: sequential fine-tuning of a 2B MLLM drops MMBench from 79.1 to 67.1 — [arXiv 2511.01831](https://arxiv.org/html/2511.01831) [verified]

### Inferences (open problems)
1. Pretraining-disjoint, harder benchmarks: overlap, separable tasks and fixed orders make current results optimistic. This applies to both ViT CIL and MLLM-CL.
2. Real plasticity: most methods freeze or barely adapt the backbone after the first task. Learning genuinely new representations (large domain shift, e.g., ImageNet-A, specialized domains) is still weak.
3. Keeping zero-shot ability and generality in CLIP/VLMs while specializing, and measuring forgetting beyond accuracy (grounding, instruction alignment).
4. Scalability and cost: adapter or expert growth, inference-time routing cost, and merging as a constant-memory alternative.
5. Evaluation hygiene: batch-agnostic testing, consistent splits, and reporting the NCM / frozen-feature baseline and joint-training upper bound.

### Gaps
- I did not obtain an explicit joint-training (upper-bound) number for ViT-B/16 IN-21K on ImageNet-R/A from a verified source this session, so the "gap to joint training" cannot be quantified here. The original RanPAC, EASE or APER tables likely report it.
- There is no consolidated 2025–2026 leaderboard. Numbers across papers use different splits (e.g., B0-Inc10 vs Inc20) and are not directly comparable.
