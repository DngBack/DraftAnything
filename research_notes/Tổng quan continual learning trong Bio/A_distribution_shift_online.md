# Branch A — Continual learning under distribution shift (domain-incremental / data-source drift) in biomedical & clinical AI, plus the "online is a protocol constraint" question

Scope note: notes current as of 2026-12-11. "Seminal/older" = ≤2022; "recent" = 2023–2025; "latest" = 2026. Tool budget limited full-text access: several PMC/PubMed/bioRxiv fetches were blocked (cookie walls, HTTP 429), so some numbers come from search-result abstracts/snippets and are marked as such.

## Q1. What methods dominate, and which works are seminal vs. latest (per modality)?

### Takeaway
Replay/rehearsal (often with a diversity- or balance-aware memory) is the main strategy across imaging, EEG and single-cell. Regularisation (EWC/LwF) shows up mostly as a baseline. The 2024–2026 work moves toward (i) non-exemplar or prototype memories motivated by privacy, (ii) parameter-efficient adaptation of frozen foundation models (prompts/LoRA/adapters), and (iii) continual test-time adaptation (CTTA) that needs no labels. In EHR, "continual learning" usually means periodic or drift-triggered retraining or fine-tuning of one model, not a CL algorithm.

### Cited Findings

**Medical imaging: seminal**
- Perkonigg et al., "Dynamic memory to alleviate catastrophic forgetting in continual learning with medical imaging", *Nature Communications* 12:5678 (2021), DOI 10.1038/s41467-021-25858-z. It is a rehearsal method that keeps a small, diverse subset of the stream in memory. A variant balances the memory by detecting "pseudo-domains" (style clusters in the stream), so scanner/protocol boundaries need not be given. It was evaluated on cardiac MRI segmentation and lung-nodule detection in CT. The earlier arXiv/MICCAI-2020 version used routine clinical CT from two scanner protocols plus synthetic classification tasks — [PMC8479083](https://pmc.ncbi.nlm.nih.gov/articles/PMC8479083); [arXiv 2007.02639](https://arxiv.org/abs/2007.02639); [MedUni Wien press release](https://www.meduniwien.ac.at/web/en/ueber-uns/news/news-im-september-2021/machine-learning-in-medical-imaging-so-bleiben-computermodelle-up-to-date/). (Full-text numbers such as Dice/AP/BWT could not be fetched; PMC returned a bot-check page.)
- LifeLonger (MICCAI 2022, Derakhshani et al.) is the first CL benchmark on MedMNIST. It covers task-, class- and "cross-domain"-incremental settings. Note that its "cross-domain incremental" scenario treats BloodMNIST, OrganaMNIST, PathMNIST and TissueMNIST each as one episode, so it is really a dataset/task change, not scanner or site drift within one task — [arXiv 2204.05737](https://arxiv.org/abs/2204.05737); [Springer](https://link.springer.com/chapter/10.1007/978-3-031-16434-7_31).

**Medical imaging / pathology: recent and latest**
- ConSlide (ICCV 2023) describes itself as the first CL framework for WSI analysis. It uses a hierarchical interaction transformer with "breakup-reorganize rehearsal" — [CVF](https://openaccess.thecvf.com/content/ICCV2023/papers/Huang_ConSlide_Asynchronous_Hierarchical_Interaction_Transformer_with_Breakup-Reorganize_Rehearsal_for_Continual_ICCV_2023_paper.pdf).
- Zhu et al., "Lifelong Histopathology WSI Retrieval via Distance Consistency Rehearsal" (LWSR, MICCAI 2024). It frames forgetting as inconsistency in the returned retrieval queues for old tasks, and evaluates on four TCGA-derived WSI datasets — [arXiv 2407.08153](https://arxiv.org/abs/2407.08153); [MICCAI 2024](https://papers.miccai.org/miccai-2024/464-Paper1854.html).
- Follow-up (2026, *Pattern Recognition*): "Lifelong content-based histopathology image retrieval via bilevel coreset selection and distance consistency rehearsal" (LCBHIR), DOI 10.1016/j.patcog.2026.113135 — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0031320326000981).
- **CCBHIR (verified, 2026):** Xinyu Zhu, Zhiguo Jiang, Kun Wu, Jun Shi, Yushan Zheng, "Adapting pathology foundation models for continual cross-center WSI retrieval", *Medical Image Analysis* 2026 (PubMed ID 42456452). It targets feature drift and domain shift when pathology foundation models are deployed across centres. It uses a continual retrieval dataset of 10,837 WSIs from TCGA projects (curated "TCGA Pan-Cancer Multi-Center Datasets") and reports better intra- and cross-centre retrieval than existing CL methods. The repo lists the foundation models CHIEF, GigaPath, PRISM and TITAN; baselines finetune, A-GEM, ER-ACE and LWSR; PEFT comparisons (prompt, LoRA) plus joint training; and the method name `ccbhir_cvae`, which suggests a conditional-VAE-based generative or pseudo-rehearsal component. That last point is inferred from the name only — [PubMed 42456452](https://pubmed.ncbi.nlm.nih.gov/42456452/); [GitHub OliverZXY/CCBHIR](https://github.com/OliverZXY/CCBHIR). Volume and page numbers were not retrieved (PubMed page blocked).
- CTTA for segmentation under multi-site shift is a large 2025–2026 cluster:
  - Sequence-independent CTTA with mixture of incremental experts (MICCAI 2025): prostate MRI, 116 subjects from 6 sites, plus fundus. It reports that existing CTTA methods are **sensitive to the order in which target domains arrive** — [MICCAI 2025 paper 0652](https://papers.miccai.org/miccai-2025/paper/0652_paper.pdf).
  - SicTTA, single-image CTTA (*Medical Image Analysis* 2025): beats 7 SOTA TTA methods on fundus and heart segmentation — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1361841525004050).
  - EDCP, deformable convolutional prompts (AAAI 2025) — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/32591).
  - DiffCTA, diffusion-based CTTA for fundus classification (MICCAI 2025) — [MICCAI 2025 paper 1304](https://papers.miccai.org/miccai-2025/paper/1304_paper.pdf).
  - ReDi-FM, frozen foundation model for CTTA in OD/OC and prostate segmentation (IJCAI 2026) — [IJCAI 2026](https://ijcai.org/proceedings/2026/140).
  - "Wake the Sleeping Weights: sparsely-activated CTTA for medical segmentation" (CVPR 2026 Findings track per the URL): fundus OD/OC (5 public datasets as domains), prostate, polyp — [CVF](https://openaccess.thecvf.com/content/CVPR2026F/papers/Ji_Wake_the_Sleeping_Weights_Sparsely-Activated_Continual_Test-Time_Adaptation_for_Medical_CVPRF_2026_paper.pdf).
  - SPEGC (arXiv 2603.11492) — [arXiv](https://arxiv.org/pdf/2603.11492).
  - CIRSeg, source-free CTTA for liver (arXiv 2610.09784) — [arXiv](https://arxiv.org/pdf/2610.09784).
- Surveys: "Continual learning in medical image analysis: a comprehensive review of recent advancements and future prospects" (*Medical Image Analysis* 2025; arXiv 2312.17004) — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1361841525002774); [arXiv](https://arxiv.org/pdf/2312.17004). "Continual Learning in Medical Imaging: A Survey and Practical Analysis" (ACM Computing Surveys, DOI 10.1145/3785663) — [ACM](https://dl.acm.org/doi/full/10.1145/3785663). "Continual Learning in Medical Imaging: A Systematic Review of Methods, Applications, and Clinical Translation" (*Bioengineering* 13(11):1312, 2026) — [PMC13800167](https://pmc.ncbi.nlm.nih.gov/articles/PMC13800167/).

**EEG / BCI**
- Duan, Wang, Li, Doretto, Adjeroh, Yin, Tao, "Online continual decoding of streaming EEG signal with a balanced and informative memory buffer", *Neural Networks* 176:106338 (2024). Subjects arrive sequentially, which causes cross-subject forgetting. The method keeps a per-subject balanced and informative replay buffer that is maintained on the fly. The authors build streaming-EEG benchmarks with balanced and imbalanced per-subject data volumes — [NSF PAR](https://par.nsf.gov/biblio/10545038-online-continual-decoding-streaming-eeg-signal-balanced-informative-memory-buffer); [dblp](https://dblp.org/rec/journals/nn/DuanWLDAYT24). Companion paper: "Retain and Adapt: Online Sequential EEG Classification With Subject Shift" (*IEEE TAI* 2024), a bi-level meta-learning plus CL approach that shows fast forgetting on BCI IV-2a — [PDF](https://vision.csee.wvu.edu/publications/duanWLTDA24tai.pdf).
- ProNECL (arXiv 2511.20696, Nov 2025) is prototype-guided, non-exemplar CL for cross-subject EEG on BCI Competition IV 2a/2b. It argues that storing and replaying raw EEG faces privacy and high-dimensionality limits — [arXiv](https://arxiv.org/html/2511.20696).
- Memory-efficient continual adaptation for MI-EEG (IEEE, 2025) combines an extendable architecture, prototype consistency regularisation and limited replay — [IEEE 11260449](https://ieeexplore.ieee.org/document/11260449/).
- Cross-subject P300 audiovisual BCI via hybrid prototype CL for disorders of consciousness (*IEEE TNSRE* 2025). It reports BWT, a clinical deployment angle — [DOI 10.1109/tnsre.2025.3631664](https://doi.org/10.1109/tnsre.2025.3631664).
- Drift-aware experience replay (DAER) for continual EEG disease recognition (*Neurocomputing* 2026). Across 4 EEG datasets it reports +3.88% accuracy and −3.92% forgetting rate (from the search snippet) — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0925231226017868).
- An ultra-low-power wearable BMI with on-device CL (arXiv 2409.10654) lists LwF, EWC and ER as the standard remedies for inter-session forgetting — [arXiv](https://arxiv.org/pdf/2409.10654).

**EHR / clinical prediction**
- Subasri et al., "Detecting and Remediating Harmful Data Shifts for the Responsible Deployment of Clinical AI Models", *JAMA Network Open* 2025;8(6):e2513685, published 4 Jun 2025, DOI 10.1001/jamanetworkopen.2025.13685. The update mechanisms are transfer learning (hospital-type-specific pretraining/fine-tuning) and **drift-triggered continual learning**, i.e., repeated fine-tuning of an LSTM. Full details are under Q2 — [PMC12138723](https://pmc.ncbi.nlm.nih.gov/articles/PMC12138723/); [JAMA](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2834887); preprint [medRxiv 2023.03.26.23286718](https://www.medrxiv.org/content/10.1101/2023.03.26.23286718v2.external-links). An accompanying JAMA Netw Open commentary (Han) says clinical adoption of adaptive models lags behind the methods — [EurekAlert](https://www.eurekalert.org/news-releases/1086335).
- Wild-Time (NeurIPS 2022 D&B) includes MIMIC-IV readmission and mortality under temporal shift. **CL, invariant learning and SSL methods did not substantially beat standard ERM training** across its 13 benchmarked approaches. All tasks show a large ID→OOD gap — [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/43119db5d59f07cc08fca7ba6820179a-Abstract-Datasets_and_Benchmarks.html); [arXiv 2211.14238](https://arxiv.org/pdf/2211.14238).
- A large-scale study of temporal shift in health-insurance claims (arXiv 2305.05087) lists refitting, online learning, ensembling and model selection as the mitigations studied in healthcare — [arXiv](https://arxiv.org/pdf/2305.05087). "Dynamic updating of clinical survival prediction models in a rapidly changing environment" (arXiv 2305.00260) — [arXiv](https://arxiv.org/pdf/2305.00260).

**Single-cell / omics**
- scArches (Lotfollahi et al., *Nat Biotechnol* 2022) is architectural surgery: it adds new conditional/batch weights and does partial fine-tuning, so query data can be mapped onto a shared trained reference **without sharing the original data**. It iteratively updated a pancreas reference. This is effectively the seminal "adapter-style" domain-incremental method in single-cell — [PMC8763644](https://pmc.ncbi.nlm.nih.gov/articles/PMC8763644). treeArches (scArches + scHPL, *Nat Biotechnol* 2023) adds an updatable cell-type hierarchy. Labeled queries extend the hierarchy, and unseen cells are **rejected** as candidate new types, which gives continual annotation with novelty detection — [PMC10370450](https://pmc.ncbi.nlm.nih.gov/articles/PMC10370450).
- **MIRACLE (verified, 2026):** Zhou et al., "Continual integration of single-cell multimodal data with MIRACLE" (MIRACLE = Multimodal Integration with Continual Learning), *Nature Computational Science* 2026, DOI 10.1038/s43588-026-01030-9. Authors are from the Beijing Institute of Basic Medical Sciences. It builds on the MIDAS multimodal VAE, adds dynamic network expansion, and uses rehearsal with ball-tree-based reservoir sampling to cap memory. According to the preprint, it integrates across batches, modalities and cell types with limited memory, with accuracy comparable to offline integration on all data — [bioRxiv 2024.09.24.613833](https://www.biorxiv.org/content/10.1101/2024.09.24.613833.full.pdf); [RNA-seq blog](https://www.rna-seqblog.com/miracle-keeps-single-cell-atlases-up-to-date-with-continual-learning/); [docs](https://miracle-v002.readthedocs.io/en/latest/). (The journal page and preprint full text could not be fetched (bioRxiv 429), so the details come from the preprint abstract and secondary coverage.)
- Benchmark of 7 matching/label-transfer tools (scArches, Azimuth, CellTypist, scPred, …) for **incremental growth of reference atlases** across 10 organ systems (bioRxiv 2025). It found complementary strengths and no single winner, and it is motivated by the fact that current atlas updates re-analyse all cells — [bioRxiv 2025.04.10.648034](https://www.biorxiv.org/content/10.1101/2025.04.10.648034.full.pdf).

**General OCL baselines relevant to all modalities**
- Ghunaim et al. (CVPR 2023): under real-time, compute-aware evaluation, a simple replay of recent samples beats all OCL methods tested, including ACE — [CVF](https://openaccess.thecvf.com/content/CVPR2023/papers/Ghunaim_Real-Time_Evaluation_in_Online_Continual_Learning_A_New_Hope_CVPR_2023_paper.pdf).

### Inferences
- Across the four modalities, the dominant method family follows the privacy constraint of the data:
  - Imaging and pathology (public or de-identified data) still use raw replay.
  - EEG has moved toward prototype or non-exemplar memories, explicitly citing privacy.
  - Single-cell uses parameter-isolation/adapters (scArches) plus bounded replay (MIRACLE).
  - EHR mostly retrains on a recent window.
- 2026 imaging and pathology work (CCBHIR, ReDi-FM, TACT) treats a **frozen pathology/vision foundation model plus a small adaptable component** as the default. That moves the forgetting problem from the backbone to the adapter or retrieval index.
- In EHR, the strongest clinical evidence (Subasri 2025) concerns *when* to update. The update algorithm itself is plain fine-tuning on a recent window, not a CL algorithm.

### Gaps
- Exact Perkonigg 2021 quantitative results (Dice/AP, BWT/FWT, memory size) were not retrieved (PMC bot check).
- CCBHIR volume/pages and numeric retrieval metrics (mMV, mAP) were not retrieved. That the method uses a CVAE is inferred only from the code name.
- MIRACLE journal-version numbers (scIB-style metrics, memory sizes, dataset counts) were not retrieved.
- Federated CL in medicine (e.g., cross-hospital FCL) was not searched within budget. That remains a gap in these notes.
- No 2024–2026 EHR paper was found that applies a proper CL algorithm (EWC/replay) to a multi-year stream with evaluation on old and new periods, beyond Subasri's fine-tuning approach. None was found in the searches; that does not prove none exist.

## Q2. How is drift detected and how is the update decision made (monitoring, recalibration vs. retraining, FDA PCCP)?

### Takeaway
The best clinical evidence (Subasri et al. 2025) uses **label-agnostic** detection: black-box shift estimation (BBSE) plus a maximum-mean-discrepancy (MMD) two-sample test over a 14-day rolling window. It shows that **drift-triggered** updates beat fixed-interval updates. Calibration-drift monitoring (Davis et al.) is the older statistical line. The December 2024 FDA PCCP guidance is the regulatory framework for pre-specified updates, but automatic or continuous updating still requires FDA consultation via Q-Sub.

### Cited Findings
- Subasri et al. (JAMA Netw Open 2025), all from [PMC12138723](https://pmc.ncbi.nlm.nih.gov/articles/PMC12138723/):
  - **Data:** 7 GIM hospitals in Toronto (5 academic, 2 community). N = 143,049 adult inpatients admitted Jan 2010–Aug 2020. Train on 2010–2018 (80/20), time-separated test on 2019–2020.
  - **Task and model:** in-hospital mortality within 14 days, predicted every 24 h. Best model was an LSTM with 91 features.
  - **Detection pipeline:** shift application → dimensionality reduction → statistical test → sensitivity testing, run on a 14-day rolling window. BBSE + MMD was chosen on synthetic shifts.
  - **Harmful shifts found:**
    - Younger age groups.
    - Admissions from nursing homes and acute-care centres.
    - Community→academic transfer, in one direction only.
    - Lab-volume changes in BNP (hospital 2, 2015 and 2017–2019) and D-dimer (2018).
    - COVID-19 first wave around April 2020.
    - No shift for sex or for a troponin assay upgrade.
  - **Size of the harm:**
    - Community→academic: ΔAUROC −0.05, ΔAUPRC −0.02 for patients ≥65.
    - Respiratory diagnoses: ΔAUROC −0.12, ΔAUPRC −0.26.
    - D-dimer shift: neoplasms −0.11/−0.22, circulatory −0.09/−0.22, digestive −0.16/−0.21 (AUROC/AUPRC).
  - **Transfer learning:** all-site training gives ΔAUROC +0.04 and ΔAUPRC +0.06. Adding community data during fine-tuning consistently hurt academic sites.
  - **CL configuration:** drift-triggered updating beat fixed-interval updating. Best setup: update window 120 days, using the previous 60 days of data, shift-test p-threshold 0.01, 1,000 test encounters. Using all encounters beat subsampling, and longer training caused forgetting and overfitting.
  - **COVID period:** drift-triggered vs. locked model reported as ΔAUROC 0.44 (SD 0.02), p = .007. **Flag:** 0.44 is implausibly large given baseline AUROCs around 0.75–0.87. It may be a typo or a different quantity; check the original and supplement before citing.
  - Periodic vs. drift-triggered and recent vs. cumulative comparisons appear only in the supplement (eFigs 9–15).
- Davis et al., calibration-drift line:
  - "Detection of calibration drift in clinical prediction models to inform model updating" proposes a calibration-drift detection system that triggers updates instead of fixed schedules.
  - A companion study found calibration drift tied to **changing case mix** rather than changes in predictor–outcome associations or outcome rate, and drift depended on the modelling method.
  - A nonparametric updating test is designed for an existing model plus new observations.
  - Sources: [search hits on PMC: PMC7153129](https://pmc.ncbi.nlm.nih.gov/articles/PMC7153129), [PMC6460710](https://pmc.ncbi.nlm.nih.gov/articles/PMC6460710), [PMC5977580](https://pmc.ncbi.nlm.nih.gov/articles/PMC5977580), [Vanderbilt thesis](https://ir.vanderbilt.edu/handle/1803/11533). The mapping of each PMCID to a specific Davis paper was not verified.
- Review of detection and correction of medical-AI degradation (arXiv 2506.17442, 2025). It summarises monitoring and correction methods and cites the Wild-Time drop of about 20% over time (secondary figure) — [arXiv](https://arxiv.org/pdf/2506.17442).
- FDA final guidance, "Marketing Submission Recommendations for a Predetermined Change Control Plan for AI-Enabled Device Software Functions", Federal Register 4 Dec 2024 (one law firm says 3 Dec):
  - Its scope was broadened from ML-enabled to all AI-enabled devices, and it replaces the April 2023 draft.
  - Labeling must disclose ML use and the authorized PCCP.
  - Manufacturers planning **automatic** implementation of modifications should discuss it with FDA through the Q-Submission program.
  - Sources: [Federal Register](https://www.govinfo.gov/content/pkg/FR-2024-12-04/html/2024-28361.htm); [FDA PDF](https://www.fda.gov/media/187905/download); [Ropes & Gray](https://www.ropesgray.com/en/insights/alerts/2024/12/fda-finalizes-guidance-on-predetermined-change-control-plans-for-ai-enabled-device); [Foley](https://www.foley.com/insights/publications/2025/01/fda-final-guidance-ai-device-software-predetermined-change-control-plan/).
- Subasri et al. state that regulatory frameworks for updating authorized AI systems remain unclear and that prospective validation is needed — [PMC12138723](https://pmc.ncbi.nlm.nih.gov/articles/PMC12138723/).
- EEG: Duan's group also does subject-shift detection in online EEG streams. A 2026 IJCAI paper cites this line — [IJCAI 2026 PDF](https://www.ijcai.org/proceedings/2026/0418.pdf) (content not read; venue listing only).

### Inferences
- The update decision has three separable parts: (a) a **detector** (label-free: BBSE/MMD, feature or embedding drift; label-based: calibration drift), (b) a **harm test** (does the shift lower performance on slices?), and (c) an **update policy** (recalibrate, fine-tune on a recent window, or retrain cumulatively). Subasri is one of the few studies that tests all three end to end on real multi-year EHR.
- The PCCP makes "pre-specified update protocol + performance verification" the regulatory unit. That fits drift-triggered, window-based fine-tuning better than truly online per-sample updating. This regulatory pressure pushes deployed clinical CL toward batched, auditable updates.
- Imaging CL papers rarely include a drift detector at all: domain boundaries are given, or, as in Perkonigg, inferred by pseudo-domain clustering only to manage memory.

### Gaps
- No head-to-head study was found comparing recalibration-only vs. fine-tuning vs. full retraining under the same drift detector on imaging or omics data.
- No published PCCP for a continually learning imaging device with details of its update protocol was found in this search.

## Q3. What benchmarks exist?

### Takeaway
There is **no standard domain-incremental benchmark** in medical imaging. Surveys say most studies use MedMNIST or ad hoc multi-site splits, and that results depend on task order. Multi-site prostate (6 sites) and fundus OD/OC (about 5 datasets) are the de facto CTTA and segmentation streams. Wild-Time-MIMIC is the main temporal-shift EHR benchmark. EEG uses BCI IV-2a/2b arranged as subject streams. Pathology uses TCGA-derived multi-centre splits. Single-cell has no accepted CL benchmark beyond ad hoc batch sequences and the 2025 atlas-growth benchmark.

### Cited Findings
- The ACM survey says MedMNIST is the main CL dataset but "lacks a specific task structure for the CL problem", so authors invent tasks and settings, and small changes in **task order** visibly change results — [ACM CSUR 10.1145/3785663](https://dl.acm.org/doi/full/10.1145/3785663).
- The MedIA 2025 review states there are no standard benchmark datasets for CL in the medical field — [ScienceDirect S1361841525002774](https://www.sciencedirect.com/science/article/pii/S1361841525002774).
- A 2026 systematic review says there is still no shared continual benchmark spanning tasks, modalities and scenarios with a fixed protocol — [PMC13800167](https://pmc.ncbi.nlm.nih.gov/articles/PMC13800167/).
- LifeLonger (2022): MedMNIST task-, class- and cross-domain-incremental benchmark built on 4 MedMNIST subsets — [arXiv 2204.05737](https://arxiv.org/abs/2204.05737). CCSI (2024, data-free class-incremental) reuses that setup plus in-house echocardiography — [arXiv 2406.05631](https://arxiv.org/pdf/2406.05631).
- Prostate MRI multi-site stream: 116 subjects, 6 sites (RUNMC = site A, …), used for CTTA — [MICCAI 2025 0652](https://papers.miccai.org/miccai-2025/paper/0652_paper.pdf). Fundus OD/OC uses 5 public datasets as domains — [CVPR 2026 TACT](https://openaccess.thecvf.com/content/CVPR2026F/papers/Ji_Wake_the_Sleeping_Weights_Sparsely-Activated_Continual_Test-Time_Adaptation_for_Medical_CVPRF_2026_paper.pdf).
- Pathology: TCGA continual retrieval benchmark with 10,837 WSIs across centres (CCBHIR) — [PubMed 42456452](https://pubmed.ncbi.nlm.nih.gov/42456452/); [GitHub](https://github.com/OliverZXY/CCBHIR). LWSR used 4 TCGA WSI datasets — [MICCAI 2024](https://papers.miccai.org/miccai-2024/464-Paper1854.html).
- Wild-Time (NeurIPS 2022), 5 datasets including MIMIC-IV readmission and mortality:
  - Metrics are average and **worst-time** OOD accuracy (readmission) and ROC-AUC (mortality).
  - It has two protocols: Eval-Fix (a fixed time split, the primary one) and **Eval-Stream** (a data-stream protocol for CL methods).
  - Sources: [arXiv 2211.14238](https://arxiv.org/pdf/2211.14238); [OpenReview](https://openreview.net/forum?id=F9ENmZABB0).
- A typical MIMIC-IV temporal split is train 2008–2013, test 2014–2020 (as described in a related paper surfaced by search) — [HyperTime arXiv 2305.18421](https://arxiv.org/pdf/2305.18421).
- EEG streams:
  - Duan et al. built sequential-subject streaming benchmarks with balanced and imbalanced variants — [NSF PAR](https://par.nsf.gov/biblio/10545038-online-continual-decoding-streaming-eeg-signal-balanced-informative-memory-buffer).
  - ProNECL uses BCI IV-2a/2b — [arXiv 2511.20696](https://arxiv.org/html/2511.20696).
  - Kozyrskiy et al. 2026 benchmark 4 datasets (3 motor imagery + 1 movement decoding) under prequential evaluation — [arXiv 2610.07420](https://arxiv.org/abs/2610.07420).
- Single-cell: the incremental atlas-growth benchmark covers 7 tools across 10 organ systems — [bioRxiv 2025.04.10.648034](https://www.biorxiv.org/content/10.1101/2025.04.10.648034.full.pdf).

### Inferences
- The benchmarks that exist are short (about 3–6 domains), and order sensitivity is documented. That makes single-order results weak evidence. Reports should average over several domain orders, as the MICCAI 2025 sequence-independent CTTA paper argues.
- Wild-Time Eval-Stream is the closest thing to an EHR CL protocol. Its negative result (CL ≈ ERM) is an important counterpoint for the review.

### Gaps
- EHRSHOT (Wornow et al., NeurIPS 2023 D&B) did not appear in the searches, so its temporal-shift role is not verified here. As far as I know it is a few-shot benchmark rather than a temporal-shift CL benchmark; confirm before citing.
- No MedMNIST-based benchmark built specifically for scanner/site domain-incremental learning (as opposed to dataset-incremental) was found.
- No long (more than 10 domains or multi-year) imaging stream benchmark was found.

## Q4. How do papers handle calibration, update cost, privacy of stored data, and evaluation on old + new sources?

### Takeaway
Evaluation on old and new sources (BWT/forgetting, intra- vs. cross-centre) is standard in the imaging, pathology and EEG CL papers. **Calibration and fairness are almost absent** outside EHR. Privacy is the main stated motivation for non-exemplar or prototype methods (EEG), share-the-model-not-data (scArches), and bounded or generative replay (MIRACLE, CCBHIR). Compute and update cost are rarely reported, except in efficiency-oriented CTTA and PEFT work.

### Cited Findings
- **Calibration and slices:** Subasri evaluates AUROC and AUPRC by patient slice (age, admission source, diagnosis group) and treats harm as slice-level loss. It does not report post-update calibration in the main text (none surfaced in the extraction) — [PMC12138723](https://pmc.ncbi.nlm.nih.gov/articles/PMC12138723/). The Davis line makes calibration the monitored quantity itself, with drift driven by case mix — [PMC links above](https://pmc.ncbi.nlm.nih.gov/articles/PMC7153129).
- **Forgetting from over-updating:** Subasri found longer training at each update caused catastrophic forgetting and overfitting, and flags feedback loops as a CL risk — [PMC12138723](https://pmc.ncbi.nlm.nih.gov/articles/PMC12138723/).
- **Privacy:**
  - ProNECL: raw EEG replay faces significant privacy and high-dimensionality limits, so it stores class prototypes instead — [arXiv 2511.20696](https://arxiv.org/html/2511.20696).
  - scArches: references are shared as trained networks and updated without sharing the original data — [PMC8763644](https://pmc.ncbi.nlm.nih.gov/articles/PMC8763644).
  - MIRACLE: memory is capped by ball-tree reservoir sampling — [RNA-seq blog](https://www.rna-seqblog.com/miracle-keeps-single-cell-atlases-up-to-date-with-continual-learning/).
  - Perkonigg: a small, diverse memory subset — [PMC8479083](https://pmc.ncbi.nlm.nih.gov/articles/PMC8479083).
- **Old + new evaluation:** LWSR/CCBHIR measure retrieval consistency on old tasks and intra- vs. cross-centre performance — [arXiv 2407.08153](https://arxiv.org/abs/2407.08153); [PubMed 42456452](https://pubmed.ncbi.nlm.nih.gov/42456452/). The P300 BCI paper uses BWT — [TNSRE](https://doi.org/10.1109/tnsre.2025.3631664). Wild-Time reports worst-time performance — [arXiv 2211.14238](https://arxiv.org/pdf/2211.14238).
- **Update cost:** EDCP aims to reduce trainable parameters for CTTA — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/32591). ReDi-FM keeps the foundation model frozen — [IJCAI 2026](https://ijcai.org/proceedings/2026/140). There is also an on-device ultra-low-power CL BMI — [arXiv 2409.10654](https://arxiv.org/pdf/2409.10654).

### Inferences
- In imaging, CTTA methods usually evaluate only on the current target domain, while "CL" methods evaluate all past domains. CTTA papers that adapt the backbone therefore rarely measure forgetting on the source or earlier domains. This is a protocol mismatch worth flagging in the review.
- Calibration under domain-incremental updates (ECE before and after an update, per site) is a near-universal omission in imaging, EEG and single-cell CL. No paper found in this search reports it.

### Gaps
- No imaging or pathology CL paper reporting ECE or subgroup fairness across sites was found.
- Wall-clock or GPU cost per update is not reported in the papers whose details were retrieved.

## Q5. Online CL as a protocol constraint: single-pass, delayed labels, prequential evaluation, budgets — which bio works comply?

### Takeaway
In general ML, strict OCL means a single pass over a non-stationary stream, predict-then-train (prequential) evaluation, bounded memory and compute, and possibly delayed labels. Under realistic compute budgets, simple replay is hard to beat, and under label delay, SSL and TTA tricks do not beat naive training on the delayed labels. Among bio works:
- Strictly online, or close to it: Duan et al. 2024 (streaming EEG with an on-the-fly buffer), Kozyrskiy et al. 2026 (prequential EEG), and MIRACLE (online integration with bounded memory; label-free since integration is unsupervised).
- Batched and offline-per-domain: Perkonigg, which processes a stream but in mini-batches with given labels, and most imaging CL work (multi-epoch per domain, known boundaries).
- Periodic batch retraining: Subasri.
- Single-pass but unsupervised: CTTA is online by construction, but it adapts without labels and is not evaluated on forgetting.

### Cited Findings
- Ghunaim et al. (CVPR 2023): standard CL evaluation assumes no limit on training time or compute. Their real-time protocol makes a method that is k× more expensive update only every k-th stream step. On CLOC (39M time-stamped images), simple replay of recent samples beat all OCL methods including ACE — [CVF](https://openaccess.thecvf.com/content/CVPR2023/papers/Ghunaim_Real-Time_Evaluation_in_Online_Continual_Learning_A_New_Hope_CVPR_2023_paper.pdf); [arXiv 2302.01047](https://arxiv.org/pdf/2302.01047).
- Csaba et al., "Label Delay in Online Continual Learning" (arXiv 2312.00923; NeurIPS 2024 per OpenReview listing): at step t the learner sees unlabeled data from t and labels from t−d. Under a normalised compute budget, SSL and TTA methods do **not** beat the naive baseline that trains on delayed labels — [arXiv](https://arxiv.org/pdf/2312.00923).
- Kozyrskiy, Grachev, Camelo Guerrero (arXiv 2610.07420, 5 Oct 2026; preprint, not peer-reviewed):
  - Uses time-ordered **prequential (test-then-train)** evaluation of CSP and Riemannian BCI pipelines with **label-revealed** online updates.
  - Updates improve 13/14 model–dataset pairs on the two largest streams, with up to about 18% relative accuracy gain over a frozen model.
  - Shapley data valuation over temporal blocks gives the most recent block the highest value, while older blocks keep positive value. This argues for controlled forgetting rather than discarding old data.
  - Label delay is not specified in the abstract.
  - Source: [arXiv](https://arxiv.org/abs/2610.07420).
- Duan et al. 2024: streaming EEG, buffer maintained "on the fly" as subjects arrive sequentially — [NSF PAR](https://par.nsf.gov/biblio/10545038-online-continual-decoding-streaming-eeg-signal-balanced-informative-memory-buffer). (The full text could not be fetched (certificate error), so whether training is strictly single-pass and whether subject boundaries are known is not verified.)
- MIRACLE is described as an "online learning framework" achieving online multimodal integration through CL with limited memory, comparable to offline all-data integration — [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.09.24.613833.full.pdf). Its unit of arrival is a whole dataset or batch, not a cell stream (inference from the description), so it is "online at dataset granularity".
- Subasri: updates every 120 days on the last 60 days of data, triggered by drift, which is a batched retraining protocol. The model is evaluated on later held-out encounters, a temporally forward evaluation close in spirit to prequential evaluation — [PMC12138723](https://pmc.ncbi.nlm.nih.gov/articles/PMC12138723/).
- Wild-Time Eval-Stream is a stream protocol for CL methods on MIMIC — [arXiv 2211.14238](https://arxiv.org/pdf/2211.14238).
- Orabona, *A Modern Introduction to Online Learning* (arXiv 1912.13213), is the theoretical reference for regret-based online learning: online convex optimisation, adversarial or non-stationary sequences, and predict-then-update. In the deck it supports the claim that "online" is a protocol (sequential predict-then-learn with regret), not a method family — [arXiv 1912.13213](https://arxiv.org/abs/1912.13213). This is a known reference; it was not re-fetched in this session.

### Inferences
- **Labels are the main constraint in clinical settings.** Mortality and readmission labels arrive days to weeks later, pathology or cell-type labels require experts, and BCI labels are revealed only in calibration or cued paradigms. Most medical "online CL" papers assume immediate labels, which is unrealistic. Prequential evaluation with explicit label delay d, as in Csaba et al., is essentially missing from bio CL. Kozyrskiy 2026 does use prequential evaluation but assumes labels are revealed.
- In bio, OCL is better treated as a **protocol checklist** than as a method class: single pass, prequential metric, memory cap (in samples or bytes, accounting for privacy), compute cap per step, label delay, and unknown boundaries. Few if any bio works report all six. A compliance table in the review would expose this.
- Given the Ghunaim and Wild-Time results, any bio OCL method should be compared against "replay recent + fine-tune" and "periodic retrain on recent window" baselines under equal compute. Most imaging CL papers do not include these.

### Gaps
- Strict single-pass status and boundary knowledge for Duan 2024 and Perkonigg 2021 could not be confirmed from full text.
- No bio paper was found that evaluates OCL with explicit label delay.

## Q6. Explicit open gaps and weaknesses

### Takeaway
The recurring gaps are: no standard domain-incremental benchmarks and order sensitivity; short streams; label scarcity and delay ignored; calibration and fairness rarely evaluated; privacy limits on replay; negative or neutral results for CL vs. ERM under temporal shift; and an unclear regulatory path for automatic updates.

### Cited Findings
- No standard medical CL benchmark; results depend on order — [ACM CSUR](https://dl.acm.org/doi/full/10.1145/3785663); [MedIA 2025 review](https://www.sciencedirect.com/science/article/pii/S1361841525002774); [Bioengineering 2026 review](https://pmc.ncbi.nlm.nih.gov/articles/PMC13800167/).
- CTTA methods are sensitive to the order of target domains — [MICCAI 2025](https://papers.miccai.org/miccai-2025/paper/0652_paper.pdf).
- On real temporal shift (including MIMIC), CL, invariant and SSL methods show no substantial improvement over ERM — [Wild-Time](https://arxiv.org/pdf/2211.14238).
- Subasri's stated limitations: single health system; drift thresholds and hyperparameters must be re-tuned for each task; simple imputation; no social determinants; risks of forgetting, overfitting and feedback loops; prospective validation needed; regulatory frameworks unclear — [PMC12138723](https://pmc.ncbi.nlm.nih.gov/articles/PMC12138723/).
- Adoption of adaptive clinical models lags behind the methods (Han commentary) — [EurekAlert](https://www.eurekalert.org/news-releases/1086335).
- Privacy and high-dimensionality limits on raw EEG replay — [arXiv 2511.20696](https://arxiv.org/html/2511.20696).
- Atlas updates currently require re-analysing all cells, and no tool dominates — [bioRxiv 2025](https://www.biorxiv.org/content/10.1101/2025.04.10.648034.full.pdf).
- Under label delay, SSL and TTA do not close the gap cheaply — [arXiv 2312.00923](https://arxiv.org/pdf/2312.00923).
- FDA PCCP: automatic modifications need Q-Sub discussion — [Ropes & Gray](https://www.ropesgray.com/en/insights/alerts/2024/12/fda-finalizes-guidance-on-predetermined-change-control-plans-for-ai-enabled-device).

### Inferences
- The field has four clusters of activity: (1) imaging and pathology CL with replay or PEFT on short, labeled, known-boundary streams; (2) CTTA with label-free, single-pass adaptation but no forgetting or calibration accounting; (3) EHR monitoring with drift-triggered retraining but generic models; (4) single-cell reference updating (scArches, MIRACLE) that is unsupervised and bounded-memory. A unifying protocol that covers detection, update and evaluation (old + new + calibration + slices, prequential, label delay, budgets) is missing. This is a strong framing for the branch-A "gap" slide.
- **Promising directions** suggested by the evidence (inferences, not established findings):
  - A foundation model plus a small continual adapter, with drift-triggered updates under a PCCP-style protocol.
  - Prototype or generative memories for privacy.
  - Benchmarks built from long real streams (multi-year EHR, multi-centre TCGA, sequential cell atlases), averaged over domain orders.

### Gaps
- Fairness under continual updates (subgroup performance after each update) has not been studied systematically in any modality found here, beyond Subasri's slice analysis.
- Federated continual learning across hospitals was not covered within the tool budget.
- **Verification status of 2026 items:**
  - MIRACLE (Nat Comput Sci 2026, DOI 10.1038/s43588-026-01030-9): verified via secondary coverage and docs.
  - CCBHIR (MedIA 2026, Zhu/Jiang/Wu/Shi/Zheng, PubMed 42456452, GitHub): verified.
  - LCBHIR (Pattern Recognition 2026): verified via DOI listing.
  - ReDi-FM (IJCAI 2026) and TACT (CVPR 2026 Findings): proceedings URLs found.
  - Kozyrskiy et al. (arXiv Oct 2026): preprint only.
  - DAER (Neurocomputing 2026): ScienceDirect listing only; the journal is inferred from the S0925231226 PII prefix.
  - Bioengineering 2026 systematic review: PMC listing found.
