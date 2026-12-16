# Branch F: Continual Representation Learning and Retrieval Maintenance (biomedical emphasis)

Scope note: Branch F covers two separate problems. (1) **Representation compatibility**: a new query encoder against old index embeddings, ranking drift, whether to re-embed the corpus, alignment or distillation. (2) **Evidence applicability**: retrieving the "right" document is not enough; the evidence must also match the population, outcome and version. It also covers four roles retrieval plays in CL: (R1) retrieval for replay or distillation, (R2) retrieval for answering (RAG), (R3) learning the retriever or reranker continually, (R4) maintaining a compatible index.
Verification status as of 2026-12-11. All five seed papers were confirmed to exist; each one's venue status is given below. Numbers are only those read from primary pages, unless flagged.

---

## Q1. Seed papers: exact details, venues, numbers

### Takeaway
All five seeds exist. QDC, CCBHIR and Pitfall Graph are in archival venues (PMLR/CoLLAs, MedIA, MICCAI LNCS). PRIMED has a CVPR 2026 poster page and supplementary file. L²R is CIKM 2023. Only QDC and L²R are "pure" compatibility (R4) papers. CCBHIR is R4 in a biomedical setting. PRIMED and Pitfall Graph use retrieval as an external memory for distillation (R1/R2) and do not maintain an index.

### Cited Findings

**L²R: "L2R: Lifelong Learning for First-stage Retrieval with Backward-Compatible Representations"**. Cai, Bi, Fan, Guo, Chen, Cheng. CIKM '23, Birmingham. DOI 10.1145/3583780.3614947, arXiv 2308.11512 — [arXiv](https://arxiv.org/abs/2308.11512v1); [author PDF](https://jiafengguo.github.io/2023/CIKM2023-L2R.pdf); [DBLP](https://dblp1.uni-trier.de/rec/conf/cikm/CaiBFG0C23.html)
- Note on naming: "L²R" here means *lifelong learning for first-stage retrieval*, not learning-to-rank. — [arXiv](https://arxiv.org/abs/2308.11512v1)
- Setting: new documents keep arriving and are **unlabeled**, because relevance annotation cannot keep up. The model must learn from them and stay compatible with old document embeddings. — [arXiv](https://arxiv.org/abs/2308.11512v1)
- Method: a memory of past samples, plus a selection strategy for diverse "support negatives", plus a **ranking alignment** objective for backward-compatible learning. — [arXiv](https://arxiv.org/abs/2308.11512v1)
- Benchmarks: **LL-MultiCPR** and **LL-LoTTE**, built to simulate document-distribution drift. The paper reports that L²R "significantly outperforms" lifelong-learning baselines. — [arXiv](https://arxiv.org/abs/2308.11512v1)
- I could not extract per-session MRR/Recall numbers (the PDF did not parse). See Gaps.

**QDC: "Query Drift Compensation: Enabling Compatibility in Continual Learning of Retrieval Embedding Models"**. Goswami, Wang, Twardowski, van de Weijer (CVC/UAB, IDEAS). PMLR v330 (CoLLAs) — [PMLR](https://proceedings.mlr.press/v330/goswami26a.html); [arXiv 2506.00037v2](https://arxiv.org/html/2506.00037v2)
- **Venue/year conflict:** the PMLR volume carries a 2026 date ("goswami26a"), but mlanthology lists it as CoLLAs 2025. — [mlanthology](https://mlanthology.org/collas/2025/goswami2025collas-query/); [PMLR](https://proceedings.mlr.press/v330/goswami26a.html). Recommendation: cite it as "CoLLAs 2025, PMLR vol. 330 (published 2026)".
- Setting: "Continual Document Retrieval", task-incremental and exemplar-free. Task ID is known at inference. — [arXiv](https://arxiv.org/html/2506.00037v2)
- Method: contrastive InfoNCE fine-tuning with hard negatives, plus embedding distillation (cosine) on **both queries and documents**. QDC computes the mean query drift f_t(q) − f_{t−1}(q) on current-task queries, accumulates it across tasks, and at retrieval time subtracts it from new-model query embeddings. Old queries are then matched against the **old, un-re-indexed** document index. A multi-cluster drift variant gave little extra gain. — [arXiv](https://arxiv.org/html/2506.00037v2)
- Setup: BEIR sequence MS MARCO → NQ → HotpotQA → FEVER → FiQA-2018. Backbone nomic-embed (137M, 768-d), 7 hard negatives mined by gte-base, 1 epoch per task, 4×L40S. Metric nDCG@10, with Recall@10 and MAP@10 in the appendix. — [arXiv](https://arxiv.org/html/2506.00037v2)
- Average nDCG@10 after 5 tasks: BM25 43.0; FT 49.4; FT+re-indexing 50.1; FT+KD 50.8; FT+KD+re-indexing 50.4; FT+QDC 53.5; **FT+KD+QDC 54.1 = Joint training 54.1**. — [arXiv](https://arxiv.org/html/2506.00037v2)
- **Key finding for the "should we re-embed?" question:** re-indexing all old corpora was costly and also *worse* than QDC. It was even worse than plain FT on early tasks (MS MARCO, NQ). The authors attribute this to queries and (much longer) documents drifting unequally. — [arXiv](https://arxiv.org/html/2506.00037v2)
- No explicit BCT baseline was run. Related work cited includes Shen 2020, Ramanujan 2022, Biondi 2023, L²R, DSI++, IncDSI and Semantic Drift Compensation (Yu 2020). — [arXiv](https://arxiv.org/html/2506.00037v2)

**CCBHIR: "Adapting pathology foundation models for continual cross-center WSI retrieval"**. Zhu X, Jiang Z, Wu K, Shi J, Zheng Y. *Medical Image Analysis* 113:104213 (epub 10 Jul 2026, Sep 2026 issue). DOI 10.1016/j.media.2026.104213, PMID 42456452 — [PubMed](https://pubmed.ncbi.nlm.nih.gov/42456452/); [NCBI efetch](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=42456452&rettype=abstract&retmode=text)
- Method: **instance-wise prompts** align pathology-foundation-model outputs into a unified latent domain, which counters cross-center shift. **Embedding consistency replay** rehearses features **without rebuilding the entire index**, which keeps retrieval compatible over time. — [NCBI efetch](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=42456452&rettype=abstract&retmode=text)
- Data: a continual retrieval dataset of **10,837 WSIs from TCGA**. The paper reports better intra-center and cross-center retrieval than SOTA CL methods. Code: github.com/OliverZXY/CCBHIR. — [NCBI efetch](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=42456452&rettype=abstract&retmode=text)
- Lineage from the same group (Zheng Y., BUAA):
  - MICCAI 2024 **LWSR** "Lifelong Histopathology WSI Retrieval via Distance Consistency Rehearsal" — [arXiv 2407.08153](https://arxiv.org/html/2407.08153v2); [MICCAI](https://papers.miccai.org/miccai-2024/464-Paper1854.html)
  - Pattern Recognition 2026 **LCBHIR** "Lifelong content-based histopathology image retrieval via bilevel coreset selection and distance consistency rehearsal" (DOI 10.1016/j.patcog.2026.113135) — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0031320326000981)
- LWSR details:
  - Setup: TCGA NSCLC→RCC→BRCA→GAST, class-incremental, 3,053 cases, PLIP patch encoder + TransMIL.
  - Method: reservoir memory of feature cubes, plus a DCR loss (MSE on pairwise distances, so new-encoder distances match old-encoder distances).
  - Metrics: mAP, R@3, P@5, site-level variants, and **ranking-consistency metrics Spearman/Kendall (SRC/KRC)**.
  - Results: LWSR mAP 0.796, SRC 0.878, KRC 0.736. Finetune mAP 0.426, SRC 0.408. Joint mAP 0.908. ER-ACE 0.733, DER++ 0.680, A-GEM 0.496.
  - The paper does not state whether the gallery is re-extracted. There is an inconsistency in buffer-size units (text says ~5/10/15 WSIs; Table 5 says 100/200/300). — [arXiv 2407.08153](https://arxiv.org/html/2407.08153v2)

**PRIMED: "Forging a Dynamic Memory: Retrieval-Guided Continual Learning for Generalist Medical Foundation Models"**. Zizhi Chen, Yizhen Gao, Minghao Han, Yizhou Liu, Zhaoyu Chen, Dingkang Yang, Lihua Zhang (Fudan). arXiv 2512.13072 (15 Dec 2025). CVPR 2026 — [arXiv](https://arxiv.org/abs/2512.13072); [CVPR 2026 poster page](https://cvpr.thecvf.com/virtual/2026/poster/40245); [CVPR 2026 supplemental](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_Forging_a_Dynamic_CVPR_2026_supplemental.pdf)
- PRIMED = "Precision Retrieval-Infused model for MEDical". It uses an **~18M multimodal image-caption retrieval database derived from PubMed papers** and a ~3,000-entry question pool. — [arXiv PDF](https://arxiv.org/pdf/2512.13072v1)
- A multimodal, multi-layer RAG retrieves reference data during fine-tuning. Dynamic KD from the previous checkpoint modulates parameter importance (Fisher-information weighting), distillation granularity, and the reference-data distribution. — [arXiv](https://arxiv.org/abs/2512.13072); [arXiv PDF](https://arxiv.org/pdf/2512.13072)
- Benchmark **MGTIL** (Medical Generalist Task-Incremental Learning). Per a secondary summary, it has two parts: HieraMedTransfer (intra- and inter-domain transfer) and MedXtreme (retention on hard classification). The paper claims "SOTA across all metrics". The abstract gives no numbers, and I did not verify any. — [arXiv](https://arxiv.org/abs/2512.13072); [Moonlight review (secondary)](https://www.themoonlight.io/en/review/forging-a-dynamic-memory-retrieval-guided-continual-learning-for-generalist-medical-foundation-models)

**Pitfall Graph: "Diagnose Like a Doctor: Misdiagnosis-Aware Structured Memory for Continual Learning of Medical Vision-Language Models"**. Chendong Qin, Shuai Huang, Yifei Yao (page also lists Kitty K. Wong). MICCAI 2026, LNCS 16879, pp. 176–186 — [MICCAI 2026 open access](https://papers.miccai.org/miccai-2026/0273-Paper0321.html)
- Method: a **Hierarchical Pitfall Graph (HPG)** links entities to their definitions, visual mimics and exclusion criteria. Pipeline: dense retrieval from **Open-PMC-18M**, then visual-semantic reranking (VSR), then dual-model logit distillation. GPT-4 is used for the main runs, with Qwen-3-32B and DeepSeek-V3 in ablations. — [MICCAI page](https://papers.miccai.org/miccai-2026/0273-Paper0321.html)
- Evaluation: 11 datasets, 9 modalities, 10 organs, task-incremental (modality-wise and random order). Baselines: GIFT, ZSCL, CoOp, LwF, iCaRL, MoE-CL. Metrics: ACC, AUC, BWT. A reviewer summary gives **71.68% ACC / 88.79% AUC** (random order). — [MICCAI page](https://papers.miccai.org/miccai-2026/0273-Paper0321.html)
- Reviewer criticisms on the public page:
  - Baselines do not get access to the same 18M external database, so the comparison is unfair.
  - A predefined offline database is not realistic for CL.
  - The setting is task-incremental only.
  - No throughput or cost analysis for querying 18M items.
  - Noise in graph edges mined from PubMed.
  - No code was released at submission.
  - Unclear difference from rehearsal. The rebuttal says no old samples are stored.
  - Scores: Weak Reject→Accept, Accept, and Weak Reject→Reject. All meta-reviews recommend Accept. — [MICCAI page](https://papers.miccai.org/miccai-2026/0273-Paper0321.html)

### Inferences
- PRIMED and Pitfall Graph share the same external memory family (PubMed-derived ~18M image-caption corpus; Pitfall Graph names it Open-PMC-18M). Both use retrieval for **R1 (reference data for distillation)**, not R4. The corpus is static, so neither faces index-compatibility questions.
- The MICCAI reviewers' "external memory fairness" objection applies equally to PRIMED. Any review that treats these as CL methods should note that their gains are confounded with access to a large external corpus.
- QDC's result (re-indexing < QDC ≈ joint) is the strongest available evidence that "re-embed everything" is not automatically the quality-optimal choice, not just the cost-optimal one. The evidence comes from general-domain BEIR, not biomedical data.

### Gaps
- No L²R numbers were extracted (the PDF failed to parse). The report writer should take MRR/Recall from Tables in [arXiv 2308.11512](https://arxiv.org/abs/2308.11512v1) if needed.
- CCBHIR's numeric results, number of centers or sessions, metrics and baselines were not accessible (only the abstract was obtained).
- PRIMED numbers are unverified. The CVPR main-paper open-access PDF URL was not checked; only the poster page and supplemental were seen.
- Pitfall Graph has no arXiv or code. Its numbers come only from a reviewer summary.

---

## Q2. Backward-compatible representation learning and continual dense / generative retrieval (general domain)

### Takeaway
Compatibility work splits into two lines. The vision BCT line (2020→) trains a new model so its queries match old gallery features, avoiding "backfilling". The IR line (L²R, QDC, DSI++, CLEVER, LifelongIR) handles growing corpora. Re-indexing cost is consistently cited as the motivation, but it is rarely measured in compute units.

### Cited Findings
- **BCT** (Shen et al., CVPR 2020): new embedding models can be deployed without recomputing gallery features, using an influence loss through the old classifier. The paper reports little accuracy loss on face recognition. — [arXiv 2003.11942](https://arxiv.org/pdf/2003.11942)
- **UniBCT** (Zhang et al., IJCAI 2022) extends BCT to open-set and varied data-split upgrades with structural prototype refinement. — [IJCAI](https://ijcai.org/proceedings/2022/225); [arXiv 2203.01583](https://arxiv.org/pdf/2203.01583)
- **Hot-refresh** model upgrades with regression-free compatible training (Zhang et al.) refresh gallery features online. Old/new feature mixing during backfill causes "model regression", which is addressed with a regression-alleviating compatible loss. My search returned only citations to it. **Venue conflict:** the search summary said ICLR 2021; my recollection is ICLR 2022 (arXiv 2201.09724). Verify before citing. — [UniBCT citing it](https://ijcai.org/proceedings/2022/225.md)
- Other BCT successors mentioned in secondary listings: BT² (ICCV 2022), boundary-aware compatible representations (CVPR 2023), and a unified compatibility loss for old models of varying quality (arXiv 2308.06948). — [Liner review (secondary)](https://liner.com/review/towards-backwardcompatible-representation-learning); [arXiv 2308.06948](https://arxiv.org/pdf/2308.06948v2.pdf)
- **DSI++** (Mehta et al., EMNLP 2023) covers generative retrieval with incremental corpora.
  - Continual indexing causes considerable forgetting of earlier documents.
  - Sharpness-aware (flatter-minima) training gives +12% more documents memorized stably.
  - Generative memory with pseudo-queries for old docs gives **+25.0% Hits@1 (MS MARCO) and +21.1% Hits@10 (NQ)** over baselines, with **~6× fewer model updates than re-training** over 5 sequential corpora. — [arXiv 2212.09744](https://arxiv.org/abs/2212.09744); [ACL Anthology](https://aclanthology.org/2023.emnlp-main.510)
- **CLEVER** ("Continual Learning for Generative Retrieval over Dynamic Corpora", CIKM 2023) reports that DSI++ underperforms it by a large margin. It attributes this partly to atomic integer docids. This comparison is in CLEVER's own setup. — [arXiv 2308.14968](https://arxiv.org/pdf/2308.14968)
- **LifelongIR**: "Advancing continual lifelong learning in neural information retrieval: definition, dataset, framework, and empirical evaluation" (arXiv 2308.08378) proposes a CL-for-IR definition, dataset and framework. — [arXiv 2308.08378](https://arxiv.org/pdf/2308.08378)
- QDC's related work lists further continual dense retrieval: Lovón-Melgarejo et al. 2021, Gerald & Soulier 2022, Hou et al. 2025, and IncDSI (Kishore et al. 2023). — [QDC arXiv](https://arxiv.org/html/2506.00037v2)

### Inferences
- There is a common taxonomy of compatibility strategies:
  - (a) Train the new model to be compatible: BCT, UniBCT, L²R ranking alignment, LWSR/LCBHIR distance consistency, CCBHIR embedding-consistency replay.
  - (b) Map at query time: QDC drift subtraction. This is close to "transformation-based" compatibility.
  - (c) Re-index (backfill), possibly progressively: hot-refresh.
  - (d) Generative retrieval, where the "index" is the model weights: DSI++, CLEVER, IncDSI.
- Biomedical work so far sits only in (a).
- The standard IR metrics (nDCG, Hits@k) measure quality but not **ranking stability** between model versions. LWSR's Spearman/Kendall "queue consistency" is a rare exception that a review could recommend as a stability metric.

### Gaps
- No survey of compatible representation learning was found by search. A survey may exist but was not verified.
- I found no paper that reports re-indexing cost in GPU-hours vs. quality for a PubMed-scale (~24–36M) index.

---

## Q3. Biomedical retrieval specifics: text retrievers, PubMed-scale indexes, CBMIR / histopathology

### Takeaway
Strong static biomedical retrievers exist: MedCPT, BMRetriever, and the Yottixel/RetCCL/SISH/foundation-model WSI search. Their papers do not address model upgrades or index compatibility. The continual or cross-site retrieval variants found are almost all from one group (LWSR → LCBHIR → CCBHIR) on TCGA.

### Cited Findings
- **MedCPT** (Jin et al.) is a contrastive pretrained retriever and re-ranker trained on large-scale PubMed search logs. The 330M model reports SOTA on 3 of 5 BEIR biomedical tasks (TREC-COVID, NFCorpus, BioASQ, SciFact, SciDocs) and on the average, beating GTR-XXL (4.8B). Sources differ on whether there are 5 or 6 IR tasks. — [arXiv 2307.00589](https://arxiv.org/pdf/2307.00589); [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12478430/)
- **BMRetriever** (EMNLP 2024) uses unsupervised biomedical pretraining plus instruction fine-tuning on labeled and synthetic pairs. Evaluation: 5 tasks, 11 datasets, 18 baselines. The 410M model beats GTR-4.8B and SGPT-2.7B and is reported to beat E5-Mistral. — [arXiv 2404.18443](https://arxiv.org/abs/2404.18443v2); [ACL Anthology](https://aclanthology.org/2024.emnlp-main.1241/)
- PubMed-scale index in MedRAG: the PubMed corpus is **23.9M documents** (snippets), alongside StatPearls, Textbooks, Wikipedia and the combined MedCorp. — [MedRAG/MIRAGE](https://arxiv.org/abs/2402.13178)
- Histopathology search engines **Yottixel, SISH, RetCCL** and others have been compared in validation studies. Foundation-model embeddings enable zero-shot WSI retrieval. These are static and not continual. — [Analysis and Validation of Image Search Engines in Histopathology, arXiv 2401.03271](https://arxiv.org/pdf/2401.03271); [Zero-shot WSI retrieval with FM embeddings, arXiv 2409.04631](https://arxiv.org/pdf/2409.04631)
- Continual or cross-site histopathology retrieval: LWSR (MICCAI 2024), LCBHIR (Pattern Recognition 2026) and CCBHIR (MedIA 2026). See Q1. — [arXiv 2407.08153](https://arxiv.org/html/2407.08153v2); [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0031320326000981); [PubMed](https://pubmed.ncbi.nlm.nih.gov/42456452/)
- Cross-institution stain and scanner shift is a recognized cause of drift in continual WSI *classification*, for example in a 2025 breast-cancer MIL preprint whose venue is unconfirmed. — [arXiv 2503.06056](https://arxiv.org/pdf/2503.06056v2)

### Inferences
- The biomedical retriever literature (MedCPT, BMRetriever) treats the retriever as a one-shot artifact. When a new version ships, the implied practice is to re-embed the whole of PubMed. No paper quantifies that cost or ranking churn for users.
- In histopathology, compatibility matters more than in text, because re-embedding means re-tiling and re-encoding gigapixel WSIs. That is why CCBHIR's "without rebuilding the entire index" is a meaningful claim. Its compute savings, however, are not quantified in the accessible abstract.

### Gaps
- SISH (Nature BME 2022), RetCCL (MedIA 2023) and Yottixel (MedIA 2020) primary pages were not fetched here. Their venues come from my own background knowledge.
- No continual or compatible radiology CBMIR paper was found within the search budget.
- No continual update study of MedCPT or BMRetriever was found (e.g., new MeSH terms or new PubMed years).

---

## Q4. Medical RAG benchmarks: do they test temporal or population applicability? Metadata/PICO reranking

### Takeaway
The canonical benchmark (MIRAGE/MedRAG) measures QA accuracy given retrieval. It tests neither evidence currency nor population fit. A 2025–2026 wave of temporal benchmarks addresses *outdatedness*: MedRevQA/MedChangeQA, DriftMedQA, TempoMed-Bench, BioPulse-QA, LiveMedBench. **Population or PICO applicability is essentially unbenchmarked in RAG.**

### Cited Findings
- **MIRAGE / MedRAG** (Xiong, Jin, Lu, Zhang; Findings of ACL 2024):
  - Scale: 7,663 questions from 5 medical QA datasets. Retrievers: BM25, Contriever, SPECTER, MedCPT. Corpora: PubMed 23.9M, StatPearls, Textbooks, Wikipedia, MedCorp.
  - Results: up to **+18%** accuracy over CoT across 6 LLMs, bringing GPT-3.5 and Mixtral to GPT-4 level. BM25 and MedCPT perform best, and fusing retrievers helps. There is log-linear scaling with the number of snippets.
  - It does not evaluate temporal or population fit. — [arXiv 2402.13178](https://arxiv.org/abs/2402.13178); [ACL Anthology](https://aclanthology.org/2024.findings-acl.372); [GitHub](https://github.com/Teddy-XiongGZ/MedRAG)
- **"Facts Fade Fast"** builds MedRevQA from systematic reviews and **MedChangeQA**, a subset where answers changed over time. All 8 LLMs tested memorize outdated medical knowledge. It cites prior work that 20–30% of Cochrane reviews change conclusions. — [arXiv 2509.04304](https://arxiv.org/html/2509.04304v1)
- **"Contradictions in Context"** (RMIT): a key RAG challenge is handling conflicting or outdated information within retrieved documents (TGA and PubMed sources). Retrieval similarity alone is insufficient, which motivates contradiction-aware filtering and temporal-diversity-aware selection. — [arXiv 2511.06668](https://arxiv.org/abs/2511.06668v1)
- Other temporal benchmarks surfaced by search (I did not open them individually, so verify the URL mapping):
  - **DriftMedQA**: 4,290 guideline-change scenarios. Models have difficulty rejecting outdated recommendations.
  - **TempoMed-Bench**: 721 MCQs over evolving guidelines. Agentic RAG only partially solves it.
  - **BioPulse-QA**: built from newly released documents.
  - **LiveMedBench**: weekly harvested clinical cases.
  - Candidate URLs from the same search: — [arXiv 2605.13045](https://arxiv.org/html/2605.13045); [arXiv 2602.10367](https://arxiv.org/pdf/2602.10367); [arXiv 2601.12632](https://www.arxiv.org/pdf/2601.12632); [arXiv 2505.07968](https://arxiv.org/pdf/2505.07968v1)
- The search found **no** RAG benchmark that tests whether retrieved evidence matches the patient's population (age, sex, comorbidity, setting) or the outcome. BioPulse-QA's demographic bias analysis is about model bias, not evidence applicability. — [search synthesis; see arXiv 2511.06668 and related](https://arxiv.org/abs/2511.06668v1)

### Inferences
- This supports the Branch F framing that **compatibility ≠ applicability**. A perfectly compatible, up-to-date index can still return an RCT in the wrong population. No current benchmark would penalize that.
- PICO-aware reranking is a natural applicability filter. Candidate metadata signals: publication date, study design, population descriptors, guideline version and retraction status. No benchmark found here measures it within RAG.
- Temporal benchmarks overlap with Branch E (temporal correctness). The Branch F angle is the *retrieval-side* mechanisms: recency-aware ranking, version metadata, contradiction filtering.

### Gaps
- PICO-based reranking studies (e.g., in evidence-based-medicine retrieval or TREC Precision Medicine and Clinical Trials tracks) were not searched within the budget.
- I could not confirm the exact arXiv IDs or venues for DriftMedQA, TempoMed-Bench, BioPulse-QA or LiveMedBench.

---

## Q5. Memory-based CL and retrieval-augmented replay in medical imaging; precedent check for "RAG/memory + CL is novel"

### Takeaway
Retrieval-augmented CL in medicine has clear precedents. Episodic replay with memory banks appears in LWSR (2024). External-corpus retrieval as distillation reference appears in PRIMED (arXiv Dec 2025 → CVPR 2026), followed by Pitfall Graph (MICCAI 2026). In general IR, generative-memory replay goes back to DSI++ (2022/23). Any 2026+ paper claiming "first to add RAG/memory to CL" should be challenged.

### Cited Findings
- LWSR (2024) uses a reservoir-sampled feature memory bank for replay in WSI retrieval. — [arXiv 2407.08153](https://arxiv.org/html/2407.08153v2)
- DSI++ (2022 preprint, EMNLP 2023) uses generative memory (pseudo-queries) to rehearse old documents. — [arXiv 2212.09744](https://arxiv.org/abs/2212.09744)
- PRIMED uses retrieval from an 18M PubMed-derived database to supply reference data for distillation during medical CL. — [arXiv 2512.13072](https://arxiv.org/abs/2512.13072)
- Pitfall Graph's retrieval memory is from Open-PMC-18M, with reranking and distillation. A MICCAI reviewer explicitly flagged that its novelty relative to retrieval-guided and graph-enhanced medical methods "is not fully clarified". — [MICCAI 2026](https://papers.miccai.org/miccai-2026/0273-Paper0321.html)
- Structured or hierarchical memory also appears at MICCAI 2026 in report generation: hierarchical memory combines cross-patient retrieved reports with longitudinal history. — [MICCAI 2026 Paper1067](https://papers.miccai.org/miccai-2026/0462-Paper1067.html)

### Inferences
- Precedent chain for retrieval in CL: replay buffers (classic) → generative or pseudo-query replay (DSI++) → external-corpus retrieval for distillation (PRIMED) → structured, error-aware retrieval memory (Pitfall Graph). The incremental contribution of each step is the *structure or selection* of what is retrieved, not retrieval itself.
- Fairness caveat: external-corpus methods change the information budget. CL comparisons should either give baselines the same corpus or report "no-external-data" variants. MICCAI reviewers raised exactly this point.

### Gaps
- Medical-imaging episodic-memory CL papers outside retrieval were not enumerated here because they fall under Branch B. Examples would be replay for segmentation or classification across sites.

---

## Q6. Cost metrics and the index cost–quality trade-off; consolidated gaps for Branch F

### Takeaway
Cost is invoked qualitatively ("re-indexing is expensive") in nearly every paper. Only DSI++ gives a quantitative compute proxy (~6× fewer updates). Only QDC directly compares re-indexing quality against a no-re-index method. No biomedical paper reports a cost–quality curve.

### Cited Findings
- QDC states that re-indexing after every task is computationally expensive. Empirically, re-indexing reached 50.1 avg nDCG@10 vs. 53.5 for QDC without re-indexing. No GPU-hour figure is given. — [arXiv 2506.00037](https://arxiv.org/html/2506.00037v2)
- DSI++ needs ~6× fewer model updates than re-training across 5 corpora. — [arXiv 2212.09744](https://arxiv.org/abs/2212.09744)
- CCBHIR claims replay "without rebuilding the entire index". No cost numbers appear in the abstract. — [PubMed](https://pubmed.ncbi.nlm.nih.gov/42456452/)
- Pitfall Graph reviewers asked for throughput and overhead analysis of querying 18M samples during training, and none was provided at review. — [MICCAI 2026](https://papers.miccai.org/miccai-2026/0273-Paper0321.html)
- LWSR introduces ranking-stability metrics (Spearman SRC, Kendall KRC) alongside mAP. — [arXiv 2407.08153](https://arxiv.org/html/2407.08153v2)

### Inferences
Gaps the review can state, each supported above:
1. **Compatibility and applicability are conflated.** Compatibility papers (L²R, QDC, CCBHIR) measure whether old relevant items are still found. Applicability (population, outcome, version) is measured nowhere. Temporal RAG benchmarks cover version and recency only.
2. **No index cost–quality frontier in bio.** No paper reports embedding-throughput, GPU-hours or storage for re-embedding PubMed (~24M) or WSI galleries against the retrieval gain. A proposed metric is quality-per-re-indexing-compute, alongside SRC/KRC ranking churn.
3. **Evaluation is mostly task-incremental with known task ID.** This holds for QDC and Pitfall Graph. Real index maintenance is task-agnostic.
4. **Biomedical compatibility work is concentrated in a single group and dataset (TCGA).** There are no text-side (PubMed) continual-retriever studies and no radiology CBMIR compatibility studies.
5. **Novelty claims for "RAG/memory + CL"** must account for DSI++, LWSR and PRIMED as precedents. External-corpus methods also need information-budget-matched baselines.
6. Re-indexing can *hurt* quality (QDC), so "always backfill" is not a safe default. This finding has not been replicated on biomedical corpora.

### Gaps
- No reliable source was found for actual PubMed re-embedding cost (GPU-hours) for MedCPT or BMRetriever.
- Hot-refresh's venue (ICLR 2021 vs. 2022) needs verification.
- QDC's year needs a consistent choice: CoLLAs 2025 per mlanthology, PMLR v330 dated 2026.
