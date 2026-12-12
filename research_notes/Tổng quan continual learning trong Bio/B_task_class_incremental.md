# Branch B: Capability / task accumulation (task-incremental and class-incremental CL) in biomedical AI

Scope: biomedical NLP task- and label-incremental learning (including medical LLMs), medical imaging class-incremental learning, and foundation-model-era approaches (prompts, adapters, LoRA, retrieval-guided distillation). As of Dec 2026.

Verification legend: **[V]** means the primary page or arXiv abstract was read in this session. **[S]** means it was confirmed only through search-result snippets or secondary summaries. **[M]** means it comes from prior knowledge and was not re-fetched in this session, so check it before citing. **[UNVERIFIED]** means it could not be found.

---

## Q1. Which settings are used (task-IL vs class-IL vs domain-IL), and is task identity assumed at test time?

### Takeaway
The biomedical literature mixes all three settings, often under one "task-incremental" label. NLP and LLM benchmarks (MedCL-Bench, JCBIE) are mostly task- or dataset-incremental, and task identity is implicitly available through task-specific prompts, heads or label spaces. Imaging work is split. Classification benchmarks such as LifeLonger report task-IL, class-IL and cross-domain-IL. Segmentation work is effectively class-incremental: new organs are added and there is no task ID at test time. Surveys call class-IL the hardest scenario.

### Cited Findings
- **MedCL-Bench (arXiv 2603.16738, Mar 2026; Zeng, Zhou, Zhan, Zhang; Univ. of Minnesota) [V]:** a stream of 10 biomedical NLP datasets across 5 task families, which makes it task/dataset-incremental. The families are QA (BioASQ, PubMedQA), fact checking (SciFact, PubHealth), relation extraction (GAD, ChemProt, DDI), document classification (PubMed-RCT, DRUGLIB) and multi-label topic classification (LitCovid). Each split is capped at 1,000 train, 500 val and 500 test instances. Because the T5 backbone is text-to-text, the task format and instruction implicitly carry task identity. — [arXiv HTML](https://arxiv.org/html/2603.16738); [abs](https://arxiv.org/abs/2603.16738)
- **JCBIE (He, Mao, Gong, Cambria, Li; BMC Bioinformatics 23:549, Dec 2022) [S]:** joint NER and relation extraction learned continually across multiple biomedical corpora. Multi-head classifiers expand the entity and relation label vocabulary as new datasets arrive by adding label-specific heads, which makes it label-expansion (class-incremental-like) across corpora. It uses two separate encoders to reduce feature confusion and entity-augmented inputs so NER and RE interact. It also introduces a "cross-corpus generalization error" measure. — [PMC9761970](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9761970/); [DOI 10.1186/s12859-022-05096-w](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/s12859-022-05096-w/tables/2)
- **LifeLonger (Derakhshani et al., MICCAI 2022) [V abstract]:** a MedMNIST-based continual disease-classification benchmark (BloodMNIST, OrganAMNIST, PathMNIST, TissueMNIST). It covers task-IL, class-IL (tasks with disjoint label sets) and a newly defined *cross-domain incremental* scenario for data arriving from different institutions. — [arXiv 2204.05737](https://arxiv.org/abs/2204.05737v2); [Springer](https://link.springer.com/10.1007/978-3-031-16434-7_31)
- **Lifelong nnU-Net (González et al., Scientific Reports 13:9381, 2023) [S]:** continual segmentation over *dataset sequences*, which is domain-incremental. It covers hippocampus and prostate MRI and pulmonary-embolism chest CT, with open-source implementations of 5 CL methods. The authors find that "maintaining task-specific heads", a common CL practice that assumes task identity, is "only minimally relevant for segmentation". — [Nature/DOI](https://doi.org/10.1038/s41598-023-34484-2); [PMC10256748](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10256748/); [code](https://github.com/MECLabTUDA/Lifelong-nnUNet)
- **Continual multi-organ and tumor segmentation (Zhang, Li, Chen, Yuille, Liu, Zhou; MICCAI 2023) [V abstract]:** class-incremental CT segmentation in which new organ and tumor classes are learned without access to earlier data, motivated by privacy. Lightweight class-specific heads replace the output layer, CLIP text embeddings encode class semantics, and pseudo-labels from the old model "alone can substantially reduce forgetting". — [arXiv 2306.00988](https://arxiv.org/abs/2306.00988)
- **MedIA review (arXiv 2312.17004; Medical Image Analysis 2025) [S]:** covers instance-, class- and domain-incremental scenarios. Its class-incremental organ segmentation episodes are liver, spleen, pancreas and kidneys built from separate CT datasets, which is the *partial-label* setting. — [ScienceDirect S1361841525002774](https://www.sciencedirect.com/science/article/pii/S1361841525002774); [arXiv 2312.17004](https://arxiv.org/pdf/2312.17004)
- A survey and practical analysis of CL in medical imaging states that "class-incremental learning stands out as the most challenging" scenario. — [ResearchGate 380820781](https://www.researchgate.net/publication/380820781_Continual_Learning_in_Medical_Imaging_from_Theory_to_Practice_A_Survey_and_Practical_Analysis) [S]
- **UniPrompt-CL (Oh and Shin; arXiv 2508.10954, accepted to WACV 2027 per arXiv comments) [V abstract]:** rehearsal-free *domain-incremental* medical classification (diabetic retinopathy, skin cancer) with a single backbone and single inference pass. It uses one unified prompt pool shared across layers, expanded by a few prompts per domain. — [arXiv 2508.10954](https://arxiv.org/abs/2508.10954v3)
- **Multi-label chest X-ray CL benchmark (arXiv 2404.06859, 2024) [S]:** proposes a "New Instances & New Classes" (NIC) scenario, a mix of domain- and class-IL, with 2 datasets, 7 tasks and 19 classes. — [ar5iv 2404.06859](https://ar5iv.labs.arxiv.org/html/2404.06859)
- **PRIMED / MGTIL (CVPR 2026) [V abstract]:** the "Medical Generalist Task Incremental Learning" benchmark has two parts. HieraMedTransfer covers intra- and inter-domain incremental learning across tasks. MedXtreme covers retention on hard classification tasks from 6 domains. This is a task- and domain-IL hybrid for VLMs (CLIP-style). — [arXiv 2512.13072](https://arxiv.org/abs/2512.13072); [CVPR 2026 poster](https://cvpr.thecvf.com/virtual/2026/poster/40245)

### Inferences
- "Task-incremental" in medical LLM papers usually means *dataset-sequential fine-tuning with task-identifying prompts*. That is closer to task-IL than to class-IL, so its forgetting numbers are not comparable to class-IL imaging numbers.
- In segmentation, class-IL and the partial-label problem are the same thing: each new dataset annotates only some organs. That makes pseudo-labeling with the old model the natural and dominant tool.
- Settings are often defined loosely: dataset-incremental and domain-incremental get conflated. A taxonomy section should normalize terminology using the three-scenario framework (van de Ven and Tolias) **[M]**.

### Gaps
- I did not verify how JCBIE's evaluation handles task identity at test time, for example whether the corpus ID selects the heads. Only the abstract-level description was available.
- I did not confirm whether MGTIL assumes task ID at inference; the abstract does not say.

---

## Q2. Which benchmarks exist and what metrics are used?

### Takeaway
There are only a few dedicated benchmarks. NLP has MedCL-Bench (2026), the most systematic, with 11 methods, 8 orders and GPU-hour accounting. Imaging classification has LifeLonger (MedMNIST, 2022) and a multi-label CXR benchmark (2024). Segmentation has Lifelong nnU-Net (2023) and organ-episode protocols in reviews. Generalist medical VLMs have MGTIL (CVPR 2026). Metrics are the standard accuracy matrix R(i,j): average accuracy (AP/ACC), BWT and FWT, plus forgetting. Only MedCL-Bench reports compute cost.

### Cited Findings
- **MedCL-Bench metrics [V]:** AP is mean accuracy over all T=10 tasks after the full stream. BWT is the mean of R(T,i) − R(i,i) over the first T−1 tasks. FWT is the mean of R(i−1,i) − R(0,i) relative to a zero-shot baseline. LitCovid uses exact-match subset accuracy. It also reports GPU-hours relative to sequential fine-tuning, and sensitivity to task order across 8 permutations. The 11 strategies are VANILLA, MULTI (joint upper bound), EWC, L2, REPLAY, GEM, A-GEM, LAMOL, ADAPTER, TCL and O-LoRA. The backbone is T5-base, with a scaling study on Qwen-0.6B and Qwen-4B. Training is **10 epochs per task**, or 5 for scaling, which is a multi-epoch protocol. — [arXiv HTML 2603.16738](https://arxiv.org/html/2603.16738)
- **LifeLonger [V abstract]:** MedMNIST (Blood, OrganA, Path, Tissue) in task-IL, class-IL and cross-domain-IL, with code, partitions and baselines public. The abstract does not name metrics. — [arXiv 2204.05737](https://arxiv.org/abs/2204.05737v2)
- CCSI (data-free class-IL, arXiv 2406.05631) reuses LifeLonger's four MedMNIST datasets, padded from 28×28 to 32×32, plus an in-house echocardiography dataset. This shows LifeLonger is becoming the de facto MedMNIST-CL protocol. — [arXiv 2406.05631](https://arxiv.org/pdf/2406.05631) [S]
- **Lifelong nnU-Net [S]:** a standardized segmentation CL benchmark on 3 use cases (hippocampus MRI, prostate MRI, pulmonary embolism CT) with Dice-based BWT and forgetting. — [PMC10256748](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10256748/)
- **MGTIL (HieraMedTransfer and MedXtreme), CVPR 2026 [V abstract]:** the abstract names no specific metrics. It claims "SOTA across all metrics". — [arXiv 2512.13072](https://arxiv.org/abs/2512.13072)
- **Continual Segment (arXiv 2302.00162) [S]:** a unified continual segmentation model of **143 whole-body organs** in CT, one of the largest class-incremental segmentation sequences. — [arXiv 2302.00162](https://arxiv.org/pdf/2302.00162)
- Other recent benchmark-like efforts seen in search but not read: TRACE, CL for pretrained ECG foundation models (arXiv 2612.05106, Dec 2026) [S], which compares L2P (71.30) and DualPrompt (71.70) on one metric with a frozen backbone — [arXiv 2612.05106](https://arxiv.org/html/2612.05106); class-incremental surgical-instrument segmentation with hierarchical prompts (arXiv 2604.02877) [S] — [arXiv 2604.02877](https://arxiv.org/pdf/2604.02877); class-incremental medical segmentation via prototype-guided calibration (arXiv 2511.07749) [S] — [arXiv 2511.07749](https://arxiv.org/pdf/2511.07749).
- **Surveys:** MedIA 2025 review (arXiv 2312.17004) — [link](https://www.sciencedirect.com/science/article/pii/S1361841525002774); IEEE survey "Incremental Learning in Medical Imaging: A Comprehensive Survey of DNN Advances and Challenges", which calls itself the first survey devoted only to incremental learning in medical imaging — [IEEE 11366640](https://ieeexplore.ieee.org/document/11366640/) [S]; Bioengineering (MDPI) 2026 systematic review "CL in Medical Imaging: Methods, Applications, and Clinical Translation" — [MDPI](https://www.mdpi.com/2306-5354/13/11/1312/pdf) [S]; general LLM CL survey "Continual Learning of Large Language Models: A Comprehensive Survey" (Shi et al., arXiv 2404.16789; ACM CSUR) — [arXiv 2404.16789](https://arxiv.org/abs/2404.16789) **[M]**.

### Inferences
- No single benchmark spans NLP and imaging. MedCL-Bench is the only one that treats **cost (GPU-hours)** and **order sensitivity** as first-class axes, and it is the methodological template the review should hold up.
- MedMNIST-CL (LifeLonger) uses 28×28 images, which is far from clinical resolution, so conclusions may not transfer.

### Gaps
- I did not locate a dedicated, widely adopted BioNLP CL benchmark for NER or RE before MedCL-Bench, beyond JCBIE-style multi-corpus setups. A targeted search on "continual NER biomedical" (for example lifelong BioNER and continual clinical NER) would be needed.
- I could not extract LifeLonger's per-method numbers; only the abstract was read.

---

## Q3. Key quantitative results: how much forgetting, which methods win, does replay still dominate?

### Takeaway
Naive sequential fine-tuning forgets catastrophically: MedCL-Bench reports BWT as low as −57.7 on T5-base. In NLP, parameter isolation (adapters, TCL) gives the best retention per GPU-hour, while gradient-episodic replay (GEM) gives the smallest BWT at higher cost. Plain replay is mid-pack on accuracy, regularization (EWC, L2) helps little, and O-LoRA still forgets heavily. In segmentation, rehearsal is still the least-forgetting family, but no method gets positive backward transfer. Replay therefore does not "dominate" outright in 2026: it is strong but expensive and privacy-constrained, and parameter isolation is competitive or better when task identity is available.

### Cited Findings
- **MedCL-Bench, T5-base, 8 orders [V]:**
  - MULTI (joint) AP ≈ 76%.
  - ADAPTER AP 72.01–73.27%; TCL 69.75–71.37%. These two are the least order-sensitive.
  - GEM AP 66.83–73.69%, more order-sensitive; GEM BWT −6.88 to −1.33, the best retention.
  - REPLAY AP 58.05–63.55%.
  - VANILLA BWT as low as **−57.69**.
  - O-LoRA BWT −43.92 to −29.33, so it forgets heavily despite being parameter-efficient.
  - FWT is negative for all methods.

  — [arXiv HTML 2603.16738](https://arxiv.org/html/2603.16738)
- **MedCL-Bench, by task family [V]:** multi-label topic classification (LitCovid) is most vulnerable to forgetting. QA and RE, which have constrained outputs, are more robust, especially under replay and stability-oriented methods. — [arXiv HTML 2603.16738](https://arxiv.org/html/2603.16738)
- **MedCL-Bench, cost [V]:** relative to VANILLA, replay methods cost about 4–9× GPU-hours, GEM on T5-base more than 6×, and MULTI about 2× (T5) up to about 6× (Qwen-4B). The abstract's headline is that "parameter-isolation provides the best retention per GPU-hour, replay offers strong protection at higher cost, and regularization yields limited benefit." — [arXiv HTML](https://arxiv.org/html/2603.16738); [abs](https://arxiv.org/abs/2603.16738)
- **Lifelong nnU-Net [S]:** "none of the explored CL methods consistently achieve positive backward transfer" for segmentation. Rehearsal-based methods showed the least forgetting while preserving plasticity. — [PMC10256748](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10256748/); [DOAJ](https://doaj.org/article/442049165b6b44fa8ac11f1a8fed4777)
- **Continual multi-organ segmentation (MICCAI 2023) [V abstract]:** high-quality pseudo-labels alone substantially reduce forgetting, and class-specific heads with CLIP embeddings improve both new and old classes over the baseline. The abstract gives no Dice numbers. — [arXiv 2306.00988](https://arxiv.org/abs/2306.00988)
- **Histopathology class-IL (Diagnostics/MDPI 2026, 16(11):1711) [S]:** prompt methods on a frozen ViT-B/16. DualPrompt was best among prompt methods, with average accuracy **88.97 ± 0.60** and forgetting **7.70 ± 1.21** at 5 training epochs. — [MDPI 2075-4418/16/11/1711](https://www.mdpi.com/2075-4418/16/11/1711); [PMC13256828](https://pmc.ncbi.nlm.nih.gov/articles/PMC13256828/)
- **UniPrompt-CL [V abstract]:** on diabetic retinopathy (domain-IL) it gains **+2.0 pp** average accuracy over the strongest backbone-matched baseline with "substantially reduced forgetting". It is competitive on skin cancer at the lowest training cost among DINOv2-B configurations. The benefit **reverses on DomainNet**. — [arXiv 2508.10954](https://arxiv.org/abs/2508.10954v3)

### Inferences
- For the "does replay still dominate?" question, the answer depends on the setting. Under task-IL in NLP with task ID available, parameter isolation beats replay on accuracy per cost (MedCL-Bench). Under class-IL or segmentation without task ID, rehearsal or pseudo-label (functional) replay is still the most reliable.
- Negative FWT everywhere in MedCL-Bench suggests that sequential biomedical tasks rarely help each other under fine-tuning. Capability *accumulation* is mostly about not losing ground rather than gaining transfer.

### Gaps
- No per-method Dice tables were extracted from Lifelong nnU-Net or the MICCAI 2023 organ paper. The full PDFs could not be parsed in this session.
- I found no medical study that reports BWT for continual instruction tuning of a ≥7B medical LLM over many task sequences.

---

## Q4. How does using pretrained foundation models change the picture?

### Takeaway
Pretraining scale reshuffles method rankings rather than uniformly helping. In MedCL-Bench, moving from T5 to Qwen raises naive fine-tuning but lowers GEM, adapters and TCL. Frozen-backbone prompt methods (L2P, DualPrompt, CODA-Prompt) are now standard baselines in medical CL and work well on in-distribution-like data, but their advantage can vanish when data are far from the pretraining distribution. For domain LLMs, continual pretraining on medical corpora erodes general abilities unless general data are replayed. Retrieval-guided distillation (PRIMED) is the newest foundation-model-era answer to the privacy limits on replay.

### Cited Findings
- **MedCL-Bench scaling (Order 1, 5 epochs per task, final AP) [V]:**
  - VANILLA: 23.2 (T5) → 41.43 (Qwen-0.6B).
  - EWC: 30.45 → 44.98.
  - GEM: 68.83 (T5) → 38.22 (Qwen-0.6B) → 55.60 (Qwen-4B).
  - ADAPTER: 68.43 → 59.67 (Qwen-0.6B).
  - TCL: 65.32 → 57.26.
  - MULTI: 75.08 → 77.89 (Qwen-4B).

  The authors conclude that "scaling reorders the methods". — [arXiv HTML 2603.16738](https://arxiv.org/html/2603.16738)
- **Continual pretraining of domain LLMs [S, via Me-LLaMA]:** Meditron-7B improved on MedQA but "faltered" on MMLU. PMC-LLaMA 7B/13B declined on *both* MedQA and MMLU after continual pretraining. Me-LLaMA (continual pretraining of LLaMA2 on a biomedical, clinical and general mix, plus instruction tuning) is reported to surpass LLaMA2 on both general and medical domains. These results are self-reported. — [arXiv 2402.12749](https://arxiv.org/pdf/2402.12749v5); [npj Digital Medicine 2025](https://www.nature.com/articles/s41746-025-01533-1)
- **Meditron mitigation [S]:** replays 420M tokens of general-domain RedPajama, about 1% of the corpus, to preserve general capability. — [Meditron (ResearchGate)](https://www.researchgate.net/publication/379556481_MEDITRON_Open_Medical_Foundation_Models_Adapted_for_Clinical_Practice)
- **Stability gap in medical continual pretraining (ACL 2025 long paper) [S]:** performance dips early in medical continual pretraining. The proposed strategies raised OpenLlama-3B's average medical-task performance from **36.2% to 40.7%** using **40% of the original training budget**, while also improving general-task performance. — [ACL 2025.acl-long.1578](https://aclanthology.org/2025.acl-long.1578.pdf)
- **Model merging against instruction-following forgetting (arXiv 2604.01538, 2026) [S]:** weight-space merging is proposed to counter catastrophic forgetting of instruction following after domain adaptation. It is relevant to "merge instead of sequential fine-tuning" for medical LLMs; I did not read the details. — [arXiv 2604.01538](https://arxiv.org/pdf/2604.01538)
- **PRIMED, "Forging a Dynamic Memory" (Chen, Gao, Han, Liu, Chen, Yang, Zhang; arXiv 2512.13072, Dec 2025; CVPR 2026) [V]:**
  - It brings RAG into CL for generalist biomedical VLMs, using an **18M image-caption retrieval database from PubMed** (built with a cleaning pipeline and Qwen3-embedding-8B) and about 3,000 medical label entries as a question pool.
  - Dynamic knowledge distillation adjusts parameter-space importance, distillation granularity and the reference-data distribution. Its components are contrastive knowledge transfer between the old and new CLIP on retrieved data, a cross-modality consistency loss, and Fisher-importance-weighted L2.
  - It claims SOTA on MGTIL (self-reported).
  - Retrieved public literature data act as a *privacy-free replay surrogate*.

  — [arXiv 2512.13072](https://arxiv.org/abs/2512.13072); [CVPR 2026 poster](https://cvpr.thecvf.com/virtual/2026/poster/40245); [CVPR supplemental](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_Forging_a_Dynamic_CVPR_2026_supplemental.pdf)
- **Frozen-backbone prompt CL in medicine [S]:** a 2026 systematic review describes foundation-model CL as keeping the backbone frozen (with priors from models such as MedSAM and BiomedCLIP) and training small adapters or prompts per stage. — [MDPI Bioengineering 13(11):1312](https://www.mdpi.com/2306-5354/13/11/1312/pdf)
- **Out-of-distribution caveat [S]:** a general CL paper argues that prompt methods depend on pretraining, and that when tasks are distributional outliers relative to the pretraining corpus, frozen backbones may lack the needed representational geometry. — [arXiv 2610.25150](https://arxiv.org/pdf/2610.25150). This is consistent with UniPrompt-CL's benefit reversing on DomainNet. — [arXiv 2508.10954](https://arxiv.org/abs/2508.10954v3)
- **Prompt-CL baselines (seminal, general CV):** L2P (CVPR 2022) — [arXiv 2112.08654](https://arxiv.org/abs/2112.08654) **[M]**; DualPrompt (ECCV 2022), rehearsal-free complementary prompting — [ECCV PDF](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136860617.pdf); CODA-Prompt (CVPR 2023) — [arXiv 2211.13218](https://arxiv.org/abs/2211.13218) **[M]**. The general finding that simple prototype classifiers on frozen pretrained models (SimpleCIL/ADAM) rival elaborate CIL methods comes from Zhou et al., "Revisiting Class-Incremental Learning with Pre-Trained Models" — [arXiv 2303.07338](https://arxiv.org/abs/2303.07338) **[M; not tested on medical data in that paper]**.

### Inferences
- The "strong frozen backbone beats CL methods" result is well established in general CV **[M]** but only *partially* replicated in medicine. Medical images are often out of distribution for ImageNet or CLIP backbones, so frozen-backbone approaches either need domain foundation models (BiomedCLIP, MedSAM, DINOv2-medical) or lose their edge.
- MedCL-Bench shows that PEFT is not automatically forgetting-free: O-LoRA forgets heavily. *Isolation* (separate adapters per task, which needs task ID) is what protects knowledge, not low-rankness by itself.
- For LLMs, "capability accumulation" collides with general-ability forgetting. Replaying general data at about 1% (Meditron) or using mixed corpora (Me-LLaMA) is the de facto mitigation.

### Gaps
- I found no head-to-head medical benchmark of (a) a frozen medical FM with a prototype or linear head versus (b) L2P, DualPrompt and CODA-Prompt versus (c) replay on the same class-IL sequence. This is a clear gap.
- I did not verify any study of LoRA-per-task merging (for example TIES or task arithmetic) for medical LLM task accumulation with forgetting metrics.
- I could not retrieve exact MMLU and MedQA deltas for Meditron and PMC-LLaMA; only the qualitative direction is reported via Me-LLaMA.

---

## Q5. Seed works: verification status

### Takeaway
Four of the five seed works are verified: JCBIE, Lifelong nnU-Net, MedCL-Bench and PRIMED. Two corrections apply. MedCL-Bench is an arXiv preprint (Mar 2026), with no peer-reviewed venue found. PRIMED was first posted Dec 2025 and appears at CVPR 2026. "Diagnose Like a Doctor" / Pitfall Graph (MICCAI 2026) could not be found.

### Cited Findings
- **JCBIE:** BMC Bioinformatics 23:549 (2022), DOI 10.1186/s12859-022-05096-w. **Verified [S].** — [PMC9761970](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9761970/)
- **Lifelong nnU-Net:** Scientific Reports 13:9381 (2023), DOI 10.1038/s41598-023-34484-2. **Verified [S].** — [DOI](https://doi.org/10.1038/s41598-023-34484-2)
- **MedCL-Bench:** arXiv 2603.16738 (17 Mar 2026), full codebase released. **Verified [V]** as a preprint; no venue found. — [arXiv](https://arxiv.org/abs/2603.16738)
- **PRIMED / "Forging a Dynamic Memory":** arXiv 2512.13072 (15 Dec 2025), CVPR 2026 poster #40245, with supplemental on CVF open access. **Verified [V].** — [CVPR poster](https://cvpr.thecvf.com/virtual/2026/poster/40245)
- **"Diagnose Like a Doctor" / Pitfall Graph (MICCAI 2026): [UNVERIFIED].** Two searches found no paper by this title. The closest related 2026 works are below; none is MICCAI or carries this title.
  - ECR-Agent / MedEinst (arXiv 2601.06636; ACL 2026 long) targets the Einstellung effect, a diagnostic fixation error. It has a critic-driven graph and memory evolution module that stores validated reasoning paths and illness graphs. — [arXiv 2601.06636](https://arxiv.org/pdf/2601.06636); [ACL 2026](https://aclanthology.org/2026.acl-long.1847.pdf)
  - SEA, a self-learning diagnostic agent with short- and long-term memory trained by RL. — [arXiv 2604.07269](https://arxiv.org/html/2604.07269v1)
  - GSEM, a graph-based self-evolving clinical-experience memory updated from diagnostic feedback. — [alphaXiv 2603.22096](https://www.alphaxiv.org/de/overview/2603.22096)

### Inferences
- If the Pitfall Graph paper exists, it is probably closer to Branch C/D (knowledge acquisition or revision via an external structured memory) than to classic task/class-IL. Its placement in B should be reconsidered once it is found.

### Gaps
- The authors, arXiv ID or MICCAI 2026 proceedings entry for "Diagnose Like a Doctor" are needed to verify it.

---

## Q6. Gaps in the literature (for the review's "open problems" section)

### Takeaway
The evidence supports several critiques: final-score-only reporting, multi-epoch offline protocols, short task sequences, arbitrary task orderings, little compute or memory accounting, and replay that conflicts with privacy rules. MedCL-Bench addresses order and compute, and PRIMED addresses privacy through public-literature retrieval, but neither covers long or online streams.

### Cited Findings
- **Multi-epoch protocols:** MedCL-Bench uses 10 epochs per task (5 in scaling), and the histopathology prompt-CL study uses 5 epochs. Neither is online or single-pass. — [MedCL-Bench](https://arxiv.org/html/2603.16738); [MDPI Diagnostics](https://www.mdpi.com/2075-4418/16/11/1711)
- **Short sequences:** MedCL-Bench has 10 tasks. Lifelong nnU-Net has 3 use cases, each a short dataset sequence. The CXR NIC benchmark has 7 tasks. The MedIA review's organ protocol has 4 episodes. Continual Segment (143 organs) is the outlier. — [MedCL-Bench](https://arxiv.org/html/2603.16738); [Lifelong nnU-Net](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10256748/); [ar5iv 2404.06859](https://ar5iv.labs.arxiv.org/html/2404.06859); [MedIA review](https://www.sciencedirect.com/science/article/pii/S1361841525002774); [arXiv 2302.00162](https://arxiv.org/pdf/2302.00162)
- **Order sensitivity:** in MedCL-Bench, GEM's AP ranges 66.83–73.69 across 8 orders, while the scaling study uses only *one* order (an author-acknowledged limitation). — [MedCL-Bench](https://arxiv.org/html/2603.16738)
- **Compute accounting:** in the sources read, only MedCL-Bench reports GPU-hours (replay 4–9× vanilla). — [MedCL-Bench](https://arxiv.org/html/2603.16738)
- **Metrics limited to accuracy:** MedCL-Bench's authors acknowledge they measure no calibration, robustness or clinically weighted errors. Its largest model is 4B parameters. — [MedCL-Bench](https://arxiv.org/html/2603.16738)
- **Privacy versus replay:** the MICCAI 2023 organ work is explicitly motivated by inaccessible past data because of privacy. UniPrompt-CL is rehearsal-free and stores no patient data. PRIMED substitutes public PubMed figure-caption retrieval. CCSI is data-free class-IL. — [arXiv 2306.00988](https://arxiv.org/abs/2306.00988); [arXiv 2508.10954](https://arxiv.org/abs/2508.10954v3); [arXiv 2512.13072](https://arxiv.org/abs/2512.13072); [arXiv 2406.05631](https://arxiv.org/pdf/2406.05631)
- **No positive backward transfer in segmentation:** "none of the explored CL methods consistently achieve positive backward transfer". — [Lifelong nnU-Net](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10256748/)

### Inferences
- Missing evaluation axes for the review to recommend:
  - the full accuracy matrix and anytime/average-incremental accuracy rather than only final AP;
  - single-pass or online protocols;
  - sequences of 20 or more tasks with realistic, clinically motivated orderings, for example a new disease emerging or new scanner deployment;
  - memory budget in MB or number of exemplars, alongside GPU-hours;
  - subgroup and fairness forgetting.
- The LLM side (continual instruction tuning across many medical tasks at ≥7B scale) is markedly under-benchmarked compared with imaging.

### Gaps
- I found no source that quantifies how often medical CL papers report only final-task scores. That would require a meta-analysis of the surveys.
- Continual NER and RE beyond JCBIE (for example clinical NER label expansion and continual relation extraction on BioRED or ChemProt) was not covered within the tool budget.
