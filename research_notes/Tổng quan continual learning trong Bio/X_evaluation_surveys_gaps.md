# X. Cross-cutting: Evaluation Methodology, Surveys, Deployment/Regulatory Context, and Meta-level Gaps for Continual Learning (CL) in Biomedicine

Notes compiled 2026-12-11. Sources were checked by web search or fetch unless marked "[not re-fetched; from known literature]". For those items the URL is the canonical arXiv/DOI record; the report writer should spot-check them before final citation.

---

## 1. Existing surveys and position papers on CL in medicine/biology, and how a 6-branch problem-centric taxonomy differs

### Takeaway
Medical CL surveys (2020–2025) almost all reuse the **method-centric** taxonomy from general CL (replay / regularization / architecture, sometimes plus hybrid). They also reuse the **scenario** taxonomy (task-, class-, domain-, instance-incremental). Most are imaging-dominated. They repeatedly name the same gaps: no standard benchmarks, unrealistic clean task boundaries, privacy limits on replay, and little engagement with regulation. None organizes the field by **what kind of change happens to knowledge** (adaptation vs. accumulation vs. acquisition vs. revision vs. temporal validity vs. retrieval). A problem-centric 6-branch taxonomy is therefore a real reframing, not a relabelling.

### Cited Findings
**Position papers / commentaries**
- Lee CS & Lee AY, "Clinical applications of continual learning machine learning," *Lancet Digital Health* 2(6):e279–e281, June 2020 (DOI 10.1016/S2589-7500(20)30102-3). This is a short commentary, not a study. It defines CL as updating a model on new data while retaining prior knowledge, and treats it as roughly the same as "lifelong/online ML". Use cases it discusses: labeling-based updates and predictive analytics where outcomes can be captured automatically, diagnostic testing, and real-time management (drug dosing, ventilator settings). Challenges it names: **no established methods to evaluate the quality of such models**, and privacy concerns from pooling patient data. It recommends cautious adoption that starts with lower-risk applications — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7444947); [UW summary](https://comp.ophthalmology.uw.edu/2020/06/01/clinical-applications-of-continual-learning-machine-learning)
- Vokinger KN, Feuerriegel S, Kesselheim AS, "Continual learning in medical devices: FDA's action plan and beyond," *Lancet Digital Health* 3(6), June 2021 (DOI 10.1016/S2589-7500(21)00076-5). Note: the journal is Lancet Digital Health, not Communications Medicine — [ETH record](https://www.research-collection.ethz.ch/entities/publication/88761940-bf4c-4373-9e0e-7b7019c68def); [DOAJ](https://doaj.org/article/6a5f799684834a46a771ed3098288599). Full text not retrieved.
- González C, …, Mukhopadhyay A, "Regulating radiology AI medical devices that evolve in their lifecycle," arXiv:2412.20498 (v3, Jan 2025). Its argument: medical image data drifts, models degrade, and regulators are moving from "static learning" to a lifecycle approach. Requirements it lists: real-world performance monitoring, privacy, bias mitigation, transparency, version-control traceability, CL methods that avoid forgetting, uncertainty quantification, and radiologist involvement. **Key gap:** current guidances "do not define appropriate evaluation metrics, datasets, or performance deterioration thresholds" and do not address performance trade-offs across subpopulations. These are "left to the discretion of the manufacturers and regulatory bodies." It recommends that metrics, substantial-change boundaries and statistical tests be pre-defined, and that hospitals keep in-house test sets — [arXiv](https://arxiv.org/html/2412.20498v3)

**Surveys (medical imaging)**
- Kumari P, Chauhan J, Bozorgpour A, Huang B, Azad R, Merhof D, "Continual Learning in Medical Image Analysis: A Comprehensive Review of Recent Advancements and Future Prospects," arXiv:2312.17004. Journal version in *Medical Image Analysis* (2025; received Jan 2024, accepted Jul 2025) — [arXiv v4](https://arxiv.org/html/2312.17004v4); [journal PDF](https://epub.uni-regensburg.de/77510/1/1-s2.0-S1361841525002774-main.pdf)
  - Taxonomy: scenarios (instance-, class-, task-, domain-incremental, hybrid such as "New Instances and New Classes"). Methods are rehearsal (experience, latent, generative replay, buffer optimization), regularization (prior-focused, data-focused), architecture-based, and hybrid. Supervision levels are task/domain ID, task boundaries, and annotation — [arXiv](https://arxiv.org/html/2312.17004v4)
  - Distribution of reviewed works: domain-incremental 44.4%, class-incremental 32.1%, instance-incremental least explored — [arXiv](https://arxiv.org/html/2312.17004v4)
  - Metrics: BWT (stability), FWT (plasticity), and per-episode task metrics (accuracy, Dice, AUC, HD95…). Joint training is the upper bound and naive fine-tuning the lower bound — [arXiv](https://arxiv.org/html/2312.17004v4)
  - Gaps named: costly annotation, temporal drift, lack of standard benchmark datasets, label drift in instance-incremental settings, task-free scenarios, privacy constraints on storing past data — [arXiv](https://arxiv.org/html/2312.17004v4)
- Qazi MA, Hashmi AUR, Sanjeev S, Almakky I, Saeed N, Gonzalez C, Yaqub M, "Continual Learning in Medical Imaging: A Survey and Practical Analysis," arXiv:2405.13482 — [arXiv v2](https://arxiv.org/html/2405.13482v2)
  - Search funnel: ~2,100 hits → 177 CS/engineering papers since 2018 → **67 included** — [arXiv](https://arxiv.org/html/2405.13482v2)
  - Taxonomy: regularization (more than half of the reviewed works), replay (exemplar, feature, generative/pseudo-rehearsal), and dynamic model. Settings: task-, domain-, class-incremental — [arXiv](https://arxiv.org/html/2405.13482v2)
  - Gaps named: no standard protocols or datasets. MedMNIST is the main dataset but lacks task structure, so authors pick arbitrary task orders, and **small changes in task order significantly change results**. Most studies assume clean, known task boundaries, while real drift is gradual (scanners, demographics). Regularization degrades over long sequences. Reproducibility is poor (no code or split details, private data). Replay conflicts with privacy. Little work addresses regulatory requirements (transparency, preserved prior-task performance, validation). Hospital compute is limited — [arXiv](https://arxiv.org/html/2405.13482v2)
- A further CL-in-medical-domain review was published in ACM (DOI 10.1145/3785663, Dec 2025). Only the abstract was seen — [Crossref](https://api.crossref.org/works/10.1145%2F3785663)

**Surveys / benchmarks for CL with LLMs (general and biomedical)**
- Shi et al., "Continual Learning of Large Language Models: A Comprehensive Survey," arXiv:2404.16789. Organizes LLM CL by training stage (continual pre-training, continual instruction tuning, continual alignment). Not medicine-specific — [arXiv](https://arxiv.org/html/2404.16789v3)
- A 2026 arXiv benchmark (arXiv:2603.16738) builds a CL benchmark from **10 public biomedical NLP datasets** and compares strategies including naive fine-tuning. It explicitly motivates CL by "clinical knowledge drift" (diagnostic standards, treatment guidelines, pathogen profiles) — [arXiv](https://arxiv.org/html/2603.16738)
- I found **no dedicated, peer-reviewed survey of CL / knowledge updating for medical LLMs** as of Dec 2026. The search surfaced only general LLM-CL surveys and the benchmark above — see Gaps.

**General method-centric taxonomies, for contrast** [not re-fetched; from known literature]
- De Lange et al., "A continual learning survey: Defying forgetting in classification tasks," TPAMI 2021. Categories: replay, regularization, parameter isolation — [arXiv:1909.08383](https://arxiv.org/abs/1909.08383)
- Wang, Zhang, Su, Zhu, "A Comprehensive Survey of Continual Learning: Theory, Method and Application," TPAMI 2024. Categories: regularization, replay, optimization, representation, architecture — [arXiv:2302.00487](https://arxiv.org/abs/2302.00487)
- Verwimp et al., "Continual Learning: Applications and the Road Forward" (2023). Argues CL should be motivated by real applications and compute constraints — [arXiv:2311.11908](https://arxiv.org/pdf/2311.11908)

### Inferences
- Existing medical surveys answer "**which mechanism** prevents forgetting?" A problem-centric taxonomy answers "**what change** is happening to the world or the knowledge, and what counts as correct behaviour after it?" The difference matters most for branches D (knowledge revision) and E (temporal/version correctness). There, "forgetting" the old answer is the *desired* outcome, and method-centric surveys have no category for it. Their metrics (BWT) would score correct supersession as forgetting.
- Branch C (knowledge acquisition: LLM knowledge injection and editing) and F (representation & retrieval: RAG, frozen foundation-model embeddings) are essentially absent from the imaging-dominated medical surveys. They are covered only by general LLM surveys that are not medical.
- Medical surveys concentrate on imaging, and on segmentation/classification in particular (Qazi). Omics, EHR-sequence, clinical NLP and biological knowledge bases are under-surveyed. This gives a cross-branch argument for a broader taxonomy.

### Gaps
- Could not confirm whether a 2024–2026 peer-reviewed survey exists specifically on CL for **medical LLMs / clinical knowledge updating**. Searches found none.
- Full text of Vokinger et al. 2021 and of the final section of Kumari et al. (future directions) was not retrieved.
- A 2026 preprint "Beyond Static AI" (preprints.org 202607.1301) appeared in search results but was unverified.

---

## 2. General CL evaluation methodology and its critiques

### Takeaway
The standard toolkit is an accuracy matrix R[i,j], average accuracy, BWT/FWT and forgetting. It was designed for short, task-segmented class-incremental benchmarks. A line of critiques (GDumb, online-CL surveys, real-time and compute-budgeted evaluation, pretrained-model baselines, Wild-Time) shows the same pattern under realistic constraints: when compute, time and strong pretrained features are accounted for, **simple baselines match or beat sophisticated CL methods**. Any biomedical gap analysis should require these baselines.

### Cited Findings
**Metrics**
- Lopez-Paz & Ranzato (GEM, NeurIPS 2017) formalized the accuracy matrix R ∈ ℝ^{T×T}, average accuracy, **Backward Transfer (BWT)** and **Forward Transfer (FWT)** — [arXiv:1706.08840](https://arxiv.org/abs/1706.08840) [not re-fetched]
- Díaz-Rodríguez et al., "Don't forget, there is more than forgetting" (2018). Proposes adding memory size, compute efficiency and model size to accuracy/BWT/FWT — [arXiv:1810.13166](https://arxiv.org/abs/1810.13166) [not re-fetched]
- Medical surveys adopt the same set: BWT = stability, FWT = plasticity, plus per-episode Dice/AUC, with joint training and fine-tuning as bounds — [Kumari et al.](https://arxiv.org/html/2312.17004v4)

**Critiques: simple baselines**
- **GDumb** (Prabhu, Torr, Dokania, ECCV 2020 oral). It greedily stores samples in a buffer and retrains a model *from scratch* on the buffer at test time. Despite not being designed for CL, it "reaches state-of-the-art accuracy in almost all experiments, often by large margins," which "raises concerns regarding our progress in CL" — [ECCV](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/3587_ECCV_2020_paper.php); [code](https://www.github.com/drimpossible/GDumb). Critics ask whether GDumb is a "continual learner" at all, since there is no transfer between tasks — [Verwimp et al., Rehearsal revealed](https://arxiv.org/pdf/2104.07446)
- Mai et al., "Online continual learning in image classification: An empirical survey," *Neurocomputing* 2022. Found that simple replay (ER) with tricks is very competitive in online CL, and flagged evaluation inconsistencies such as tuning hyperparameters on the whole stream — [arXiv:2101.10423](https://arxiv.org/abs/2101.10423) [not re-fetched]

**Critiques: compute and time**
- Ghunaim, Bibi, …, Prabhu, …, "Real-Time Evaluation in Online Continual Learning: A New Hope," CVPR 2023 Highlight. Under a protocol where the **stream does not wait** for training to finish, costlier methods see proportionally fewer data. A simple replay-of-recent-samples baseline **outperforms all considered OCL methods including SOTA (e.g., ACE)** on CLOC (39M timestamped geolocated images) — [CVF](https://openaccess.thecvf.com/content/CVPR2023/html/Ghunaim_Real-Time_Evaluation_in_Online_Continual_Learning_A_New_Hope_CVPR_2023_paper.html); [arXiv:2302.01047](https://arxiv.org/abs/2302.01047v3)
- Prabhu, Hammoud, Dokania, Torr, Lim, Ghanem, Bibi, "Computationally Budgeted Continual Learning: What Does Matter?" CVPR 2023. Tested on ImageNet2K and Continual Google Landmarks V2 under data-, class- and time-incremental settings with per-step compute budgets. Sampling strategies, distillation losses and partial fine-tuning **mostly fail to beat simple uniform-replay baselines under a fixed budget**. Most CL methods are "too computationally expensive for realistic budgeted deployment" — [CVF](https://openaccess.thecvf.com/content/CVPR2023/html/Prabhu_Computationally_Budgeted_Continual_Learning_What_Does_Matter_CVPR_2023_paper.html); [arXiv:2303.11165](https://arxiv.org/pdf/2303.11165)

**Pretrained / foundation models change the picture**
- RanPAC (McDonnell et al., NeurIPS 2023) uses a frozen pretrained ViT-B/16, random projection and class prototypes, with no rehearsal. It reduces final error by **20%–62%** versus prior pretrained-model CL methods on 7 class-incremental benchmarks — [arXiv:2307.02251](https://arxiv.org/html/2307.02251v2)
- "First-session adaptation" (tune on task 1, then freeze; APER/RanPAC) is now a standard strong baseline. Later work (AnaCP, NeurIPS 2025) argues that frozen-after-first-task limits adaptation to downstream shift — [AnaCP](https://www.cs.uic.edu/~liub/publications/NeurIPS_2025-AnaCP.pdf); [LoRanPAC](https://arxiv.org/pdf/2410.00645)
- Janson et al. 2022, "A simple baseline that questions the use of pretrained-models in continual learning". Frozen features plus a nearest-mean classifier are competitive with prompt-based CL methods — [arXiv:2210.04428](https://arxiv.org/abs/2210.04428) [not re-fetched]

**Temporal benchmarks and real shift**
- Wild-Time (Yao et al., NeurIPS 2022 D&B). 5 datasets with real temporal shift, **including MIMIC-IV ICU readmission/mortality**, evaluated by training on the past and testing on the future. Invariant learning, self-supervised and **CL approaches show no substantial improvement over ERM**. Average ID→OOD drop is ~20% — [arXiv:2211.14238](https://arxiv.org/pdf/2211.14238); [NeurIPS](https://nips.cc/virtual/2022/57555)
- TiC-CLIP (Garg et al., ICLR 2024). 12.7B timestamped image-text pairs spanning 2014–2022. Continuing from the last checkpoint with replay cuts compute **2.5×** vs. retraining from scratch, so retrain-from-scratch is the reference baseline — [arXiv:2310.16226](https://arxiv.org/html/2310.16226v3)

**LLM CL evaluation**
- TemporalWiki (Jang et al., EMNLP 2022). Trains on diffs between consecutive Wikipedia snapshots and evaluates on Wikidata diffs. Training on only the changed text reaches similar or better perplexity at **~1/12 the compute** — [arXiv:2204.14211](https://arxiv.org/abs/2204.14211v3); [ACL](https://aclanthology.org/2022.emnlp-main.418)
- EvolvingQA / "Carpe Diem" (Kim et al., NAACL 2024). Existing CL baselines struggle both to *update* and to *remove outdated* knowledge, and are especially weak on numerical and temporal facts. TemporalWiki-style perplexity does not test forgetting of outdated facts — [NAACL](https://aclanthology.org/2024.naacl-long.302.pdf)

### Inferences
- BWT treats any drop on old test items as harm. In biomedicine, old labels can become *wrong*: guideline changes, reclassified variants, renamed taxa, retracted findings. Evaluation must split "retention of still-valid knowledge" from "correct supersession of invalidated knowledge". EvolvingQA is the closest existing protocol, and it is general-domain.
- Four realistic-evaluation lessons transfer directly to clinical settings: a compute/latency budget per update, a real timestamped order, no task IDs, and strong pretrained baselines. Medical CL benchmarks (task orders over MedMNIST, per Qazi) violate most of them.
- Wild-Time's MIMIC result is the most direct evidence that published CL methods do not help under real clinical temporal shift.

### Gaps
- I did not find a medical-domain replication of the real-time or compute-budgeted protocols (Ghunaim/Prabhu).
- I found no benchmark that scores "correct supersession" for biomedical knowledge.

---

## 3. Regulatory and deployment context

### Takeaway
The US (PCCP) and the EU AI Act both allow **pre-specified, pre-assessed** changes without new review. Neither framework endorses truly autonomous, unbounded online learning. The EU MDR has no exemption for learning devices. In practice, uptake is small: about **5% of recent FDA AI devices carry a PCCP**, about 2% reported updates with new data, and continuous-learning devices are reported as not approved on the EU market. "Adaptive" clinical AI in deployment therefore means **discrete, versioned, validated updates**, not online CL.

### Cited Findings
**FDA**
- The final guidance "Marketing Submission Recommendations for a Predetermined Change Control Plan for Artificial Intelligence-Enabled Device Software Functions" was announced in the Federal Register on **4 Dec 2024** (docket FDA-2022-D-2628). The scope widened from ML-enabled to all AI-enabled device software functions (ML-DSF → AI-DSF) — [Federal Register](https://www.govinfo.gov/content/pkg/FR-2024-12-04/html/2024-28361.htm); [Ropes & Gray](https://ropesgray.com/en/insights/alerts/2024/12/fda-finalizes-guidance-on-predetermined-change-control-plans-for-ai-enabled-device); [King & Spalding](https://www.kslaw.com/insights/articles/fda-publishes-final-predetermined-change-control-plan-guidance-for-ai-enabled-device-software-functions)
- The FDA guidance page now shows the guidance dated **August 2025** (content current as of 08/18/2025). A PCCP has three components: (1) **Description of Modifications**, (2) **Modification Protocol** (methods to develop, validate, implement), and (3) **Impact Assessment**. It applies to 510(k), De Novo and PMA, and avoids "additional marketing submissions for implementing each modification" covered by the plan — [FDA](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/marketing-submission-recommendations-predetermined-change-control-plan-artificial-intelligence). What changed between the Dec 2024 and Aug 2025 versions was not verified.
- The final guidance focuses on marketing-submission content and does not explain how design controls apply to PCCP-implemented changes — [King & Spalding](https://www.kslaw.com/insights/articles/fda-publishes-final-predetermined-change-control-plan-guidance-for-ai-enabled-device-software-functions)
- Under PCCPs, changes that alter intended use or introduce new risks still need premarket review. The draft was Apr 2023, finalized Dec 2024 — [González et al.](https://arxiv.org/html/2412.20498v3)
- FDA's AI-enabled device list: **over 1,600** devices authorized as of Sept 2026. FDA says the list is not comprehensive and does not record locked vs. adaptive status — [FDA list](https://www.fda.gov/medical-devices/artificial-intelligence-enabled-medical-devices/list-artificial-intelligence-enabled-medical-devices); [FDA AI devices page](https://www.fda.gov/medical-devices/digital-health-center-excellence/artificial-intelligence-enabled-medical-devices)
- **PCCP uptake:**
  - Dabek et al., *JAMA Health Forum* research letter (29 May 2026): of **794** AI-enabled devices authorized 2023–2025, **43 (5.4%)** had FDA-authorized PCCPs. The first PCCP was granted in Q3 2023. Elements reported: modification list 90%, modification protocol 83%, notification plan 74%, impact assessment 72%, all four 72%. Notification is mostly via labeling/IFU changes (70%) — [RAPS](https://www.raps.org/resource/study-finds-low-pccp-utilization-among-ai-enabled-devices.html)
  - An RSNA *Radiology: AI* study covering 2015–2025 counted 170 devices cleared with a PCCP across all panels. Radiology led AI/ML-specific PCCP adoption (34 of 37 radiology PCCP devices, 91.9%) — [RSNA](https://pubs.rsna.org/doi/pdf/10.1148/ryai.260385)
  - Innolitics year-in-review: **30 of 295 (10%)** AI/ML clearances in 2025 had a PCCP — [Innolitics](https://innolitics.com/articles/year-in-review-ai-ml-medical-device-k-clearances/index.md)
  - These figures use different windows and denominators and are not directly comparable.
- Only **2%** of FDA-approved AI devices reported being updated with new data (Wu et al. 2024, cited in González et al.). Of 130 devices, 126 had only retrospective evaluation, and of 54 high-risk devices none had prospective evidence (Wu et al. 2021) — [González et al.](https://arxiv.org/html/2412.20498v3)
- History: FDA published a discussion-paper framework (Apr 2019) and an AI/ML SaMD Action Plan (Jan 2021) — [Vokinger & Gasser via search](https://api.crossref.org/works/10.1038%2FS41746-022-00611-Y)

**EU**
- **EU AI Act** (Reg. 2024/1689; in force Aug 2024). Art. 43(4) requires a new conformity assessment on "substantial modification". Recital 128 / Art. 43(4) carve out changes to a high-risk system that **continues to learn after being placed on the market** *if they were pre-determined by the provider and assessed at the initial conformity assessment* and are documented in the technical documentation. This is the EU analogue of a PCCP — [AI Act Service Desk, Recital 128](https://ai-act-service-desk.ec.europa.eu/en/ai-act/recital-128); [artificialintelligenceact.eu](https://artificialintelligenceact.eu/recital/128/)
- Medical-device software with AI that requires notified-body assessment is a high-risk AI system under the AI Act — [Team-NB position paper](https://team-nb.org/wp-content/uploads/2025/02/Team-NB-PositionPaper-Artificial-Intelligence.pdf)
- "Substantial modification" (Art. 3(23)) is still vaguely defined. CERRE (June 2026) urges the AI Office to give practical criteria — [CERRE](https://cerre.eu/wp-content/uploads/2026/06/CERRE_Evolving-AI-Systems-under-the-AI-Act-Substantial-Modification-and-AI-Value-Chain.pdf). Commentators place fine-tuning and scope expansion in a risk zone (vendor view, not settled law) — [Luxgap](https://luxgap.com/lois/ai-act/cons-128/index.md?lang=en)
- **EU MDR**: "in contrast to the AIA, the MDR does not provide for an exemption from conformity assessment requirements for learning devices" — [Hogan Lovells](https://www.hoganlovells.com/en/publications/conformity-assessment-of-continuously-learning-aibased-medical-devices-in-the-eu)
- VDE: continuous-learning AI systems for medical applications "are currently not approved as medical devices for the EU market" — [VDE](https://www.vde.com/resource/blob/2270412/118ee15da5cc1e03dcce229950bc109c/market-access-of-continuous-learning-ai-systems-in-medicine-data.pdf)
- Notified-body capacity: in July 2023 only 7 of 35 tracked notified bodies offered audits within one year — [González et al.](https://arxiv.org/html/2412.20498v3)

### Inferences
- The regulatory unit of change is a **pre-specified, validated model version**. Research CL that evaluates only the endpoint of an unbounded online stream does not map onto PCCP or AI Act practice. Research should evaluate *bounded update protocols*: what changes are allowed, which acceptance tests are pre-registered, and what rollback criteria apply. The PCCP "modification protocol + impact assessment" structure can serve as an evaluation template.
- Since roughly 95% of recent FDA AI devices have no PCCP, "locked model + periodic resubmission" is the realistic status-quo baseline that CL must beat.

### Gaps
- I found no authoritative count of FDA devices that are truly **adaptive / continuously learning** (as opposed to locked with a PCCP). The FDA list does not tag this.
- The exact Article 43(4) text and any Commission guidance on pre-determined changes were not retrieved from EUR-Lex.
- The difference between the FDA's Dec 2024 and Aug 2025 versions was not verified.
- UK MHRA, Health Canada and IMDRF positions (the joint PCCP guiding principles of Oct 2023) were not researched.

---

## 4. Privacy and data governance constraints on replay; federated CL; synthetic/generative replay

### Takeaway
Replay is the most reliable CL mechanism, but it means keeping patient data past its original use. Medical surveys consistently name privacy as the reason to prefer regularization, feature replay or generative replay. Federated CL (FCL) is a growing area, but healthcare-specific FCL evidence is thin, and FL by itself "does not provide waterproof privacy protection."

### Cited Findings
- Replay methods can conflict with privacy rules, so pseudo-rehearsal and generative replay are proposed, at the cost of added complexity. Regularization and replay are favored for compute and privacy compatibility — [Qazi et al.](https://arxiv.org/html/2405.13482v2)
- Privacy constraints on storing past data are listed as an open challenge — [Kumari et al.](https://arxiv.org/html/2312.17004v4)
- Lee & Lee 2020 flag privacy concerns from merging data across patients as a core CL challenge — [UW summary](https://comp.ophthalmology.uw.edu/2020/06/01/clinical-applications-of-continual-learning-machine-learning)
- FL trains a shared model while sensitive data stays local, which suits fragmented healthcare data — [Xu et al. via PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9995203/). But FL "does not provide waterproof privacy protection" — [Review of privacy enhancement for FL in healthcare](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10418741/)
- An FCL survey (Hamedi et al.) covers heterogeneity, stability, communication and privacy, and lists experience replay among the techniques — [arXiv:2502.07059](https://arxiv.org/html/2502.07059v2)
- FedER: federated learning via experience replay plus privacy-preserving data synthesis (medical imaging). Only the title and references were verified — [arXiv:2206.10048](https://arxiv.org/pdf/2206.10048)
- FeDMRA (2026): federated class-incremental learning for healthcare, with category expansion and cross-institution distribution shift, using dynamic exemplar memory allocation — [arXiv:2603.28455](https://arxiv.org/html/2603.28455v1)
- Privacy requirements are a prerequisite of lifecycle regulation — [González et al.](https://arxiv.org/html/2412.20498v3)

### Inferences
- In practice, institutional retention policies often allow the *hospital* to keep historical data. The constraint is mostly on *moving* or *pooling* data and on re-purposing it, not on storage. Many "privacy-motivated" generative-replay papers may therefore be solving a weaker problem than claimed. Retrain-from-scratch on retained local data is often legally feasible and should be a baseline.
- Generative replay carries its own memorization and re-identification risk. Evaluations rarely audit it with membership-inference tests.
- For LLM/RAG systems (branches C, E, F), the governance question shifts from replaying training data to **index retention, deletion and versioning**. Right-to-erasure under GDPR implies an *unlearning* requirement that is the mirror image of CL.

### Gaps
- I did not retrieve primary legal analysis mapping HIPAA's minimum-necessary rule or GDPR purpose limitation and storage limitation (Art. 5(1)(b),(e)) specifically to replay buffers. This should be added from legal sources.
- I found no healthcare-specific FCL survey and no quantitative privacy audit of generative replay in medical CL.

---

## 5. Fairness/subgroup drift, calibration under updates, and safety of updates (regression, negative flips, compatibility)

### Takeaway
Updates that improve aggregate metrics can harm specific patients, subgroups or human-AI workflows. Three documented risks follow: negative flips (newly wrong cases), broken user mental models, and fairness drift that updating does not reliably fix. Standard CL metrics measure none of these.

### Cited Findings
- **Bansal, Nushi, Kamar, Weld, Lasecki, Horvitz, "Updates in Human-AI Teams: Understanding and Addressing the Performance/Compatibility Tradeoff," AAAI 2019** (33(01):2429–2437). Updates that increase AI accuracy **can lower human-AI team performance** by breaking users' learned trust and mental models. It introduces *compatibility* of an update with prior user experience, and a retraining objective that penalizes new errors to trade accuracy for compatibility — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/4087); [PDF](https://aiweb.cs.washington.edu/ai/pubs/bansal-aaai19.pdf); [MSR blog](https://www.microsoft.com/en-us/research/blog/creating-better-ai-partners-a-case-for-backward-compatibility/)
- **Srivastava, Nushi, Kamar, Shah, Horvitz, "An Empirical Analysis of Backward Compatibility in Machine Learning Systems," KDD 2020**. Shows that updates, including retraining on more data, introduce new errors on previously correct inputs. Proposes backward-trust compatibility and error-compatibility scores — [arXiv:2008.04572](https://arxiv.org/abs/2008.04572) [not re-fetched]. An open-source Backward Compatibility ML library exists — [MSR](https://www.microsoft.com/en-us/research/blog/creating-better-ai-partners-a-case-for-backward-compatibility/)
- **Yan et al., "Positive-Congruent Training: Towards Regression-Free Model Updates," CVPR 2021**. Defines a **negative flip** (old model correct, new model wrong) and the **negative flip rate (NFR)**. Plain distillation does not remove regression because it also copies the old model's errors. *Focal Distillation* weights samples the old model got right, and ensembles as the reference reduce NFR — [CVF](https://openaccess.thecvf.com/content/CVPR2021/papers/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.pdf); [arXiv:2011.09161](https://arxiv.org/abs/2011.09161v1). Follow-up ELODI distills an ensemble to reach ensemble-level NFR at single-model cost — [arXiv:2205.06265](https://arxiv.org/abs/2205.06265)
- **Fairness drift**: Davis et al. (JAMIA 2025) tracked fairness over **11 years** in a national population. Fairness drift occurred in both original and temporally updated models, and **updating improved overall performance more than it closed fairness gaps**. Updating restored fairness in some cases and *worsened* gaps in others — [PMC12012346](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12012346/); [JAMIA](https://academic.oup.com/jamia/article/32/5/845/8074959)
- **Calibration drift**: Davis et al. proposed calibration-drift detection to trigger updates instead of fixed schedules, reducing interim periods of poor accuracy — [PMC6857513](https://pmc.ncbi.nlm.nih.gov/articles/PMC6857513). Comparisons of dynamic updating strategies for clinical prediction models — [PMC8647501](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8647501/). Bayesian online recalibration with performance guarantees — [arXiv:2110.06866](https://arxiv.org/pdf/2110.06866)
- A 2026 preprint on pediatric diabetes models notes that "relatively limited attention" has been paid to the interaction between CL strategies and algorithmic fairness — [arXiv:2604.23954](https://arxiv.org/html/2604.23954). Another preprint notes that updates change error disparities between demographic groups, which complicates auditing — [arXiv:2609.09788](https://arxiv.org/pdf/2609.09788)
- Regulatory guidance does not address performance trade-offs across subpopulations under updates — [González et al.](https://arxiv.org/html/2412.20498v3)

### Inferences
- A clinically meaningful CL evaluation should report, per update: aggregate Δ, **NFR overall and per subgroup**, calibration (ECE or calibration slope) per subgroup, and the stability of individual predictions. This maps onto the PCCP "impact assessment".
- Negative flips are not the same as forgetting. BWT averages over tasks and hides patient-level churn: a model can have BWT ≈ 0 and still a high NFR. In clinical settings, churn erodes clinician trust (Bansal).
- For knowledge revision (branch D), some negative flips are *intended* (the old "correct" answer is now outdated). NFR must therefore be computed against **time-indexed ground truth**.

### Gaps
- I found no study measuring NFR or backward compatibility in a deployed medical imaging or EHR model update.
- I found no medical CL benchmark that reports subgroup-level BWT or calibration.

---

## 6. Synthesis: meta-level research gaps (for the cross-branch gap analysis)

### Takeaway
The evidence above supports a short list of cross-cutting gaps. Most are about *evaluation validity*, not about methods.

### Cited Findings (evidence base for each gap)
1. **Scarcity of realistic long, timestamped streams.** Medical CL relies on arbitrary task orders over static datasets (MedMNIST), and results are sensitive to order — [Qazi](https://arxiv.org/html/2405.13482v2). Instance-incremental and task-free settings are least studied — [Kumari](https://arxiv.org/html/2312.17004v4). Wild-Time is one of the few benchmarks with real clinical time ordering (MIMIC-IV) — [Wild-Time](https://arxiv.org/pdf/2211.14238). General-domain timestamped corpora exist at web scale (TiC-DataComp 12.7B pairs, 2014–2022; CLOC 39M images) — [TiC-CLIP](https://arxiv.org/html/2310.16226v3); [Ghunaim](https://arxiv.org/abs/2302.01047v3). There is no biomedical equivalent.
2. **Lack of versioned biomedical knowledge corpora.** TemporalWiki-style snapshot-diff benchmarks exist for Wikipedia/Wikidata — [TemporalWiki](https://arxiv.org/abs/2204.14211v3). The biomedical NLP CL benchmark found uses 10 public datasets, not time-versioned knowledge — [arXiv:2603.16738](https://arxiv.org/html/2603.16738).
3. **Conflating forgetting with correct supersession.** BWT penalizes any drop on old items — [GEM](https://arxiv.org/abs/1706.08840). EvolvingQA shows CL baselines fail to *remove outdated* knowledge, and that perplexity-style benchmarks do not test it — [EvolvingQA](https://aclanthology.org/2024.naacl-long.302.pdf).
4. **No cost accounting.** Under fixed per-step compute or real-time streams, sophisticated CL methods lose to simple replay — [Prabhu 2023](https://arxiv.org/pdf/2303.11165); [Ghunaim 2023](https://arxiv.org/abs/2302.01047v3). Hospital compute is limited — [Qazi](https://arxiv.org/html/2405.13482v2).
5. **Missing strong simple baselines.** Baselines that should be required:
   - GDumb / retrain-from-scratch on retained data — [GDumb](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/3587_ECCV_2020_paper.php)
   - Frozen pretrained features + prototype/linear head — [RanPAC](https://arxiv.org/html/2307.02251v2); [Janson et al.](https://arxiv.org/abs/2210.04428)
   - Plain ERM on recent data — [Wild-Time](https://arxiv.org/pdf/2211.14238)
   - Warm-start + replay vs. from-scratch — [TiC-CLIP](https://arxiv.org/html/2310.16226v3)
   - Locked model with periodic revalidation, the regulatory status quo — [RAPS/Dabek](https://www.raps.org/resource/study-finds-low-pccp-utilization-among-ai-enabled-devices.html)
6. **Update-safety metrics absent from CL evaluation:** NFR, compatibility, subgroup fairness and calibration — [Yan 2021](https://arxiv.org/abs/2011.09161v1); [Bansal 2019](https://ojs.aaai.org/index.php/AAAI/article/view/4087); [Davis JAMIA 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12012346/).
7. **Regulatory misalignment.** Regulators accept bounded, pre-specified changes (PCCP; AI Act Recital 128). MDR has no learning-device exemption. Guidances define no metrics or deterioration thresholds. Only about 5% of devices have PCCPs — [FDA](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/marketing-submission-recommendations-predetermined-change-control-plan-artificial-intelligence); [Hogan Lovells](https://www.hoganlovells.com/en/publications/conformity-assessment-of-continuously-learning-aibased-medical-devices-in-the-eu); [González](https://arxiv.org/html/2412.20498v3); [RAPS](https://www.raps.org/resource/study-finds-low-pccp-utilization-among-ai-enabled-devices.html).
8. **Reproducibility.** Code is not shared, split details are missing, and data is private — [Qazi](https://arxiv.org/html/2405.13482v2).
9. **Privacy claims are not audited.** Generative replay is justified by privacy, but FL and synthesis carry no guarantee — [PMC10418741](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10418741/).

### Inferences
- **Leakage via time cutoffs.** With pretrained foundation models or LLMs, the pretraining corpus may already contain "future" stream data, such as later guideline versions or later papers. This inflates both forward transfer and "acquisition" scores. Benchmarks need documented pretraining cutoffs and post-cutoff test items. This is inferred from the TemporalWiki/TiC design rationale; I found no biomedical study quantifying it.
- **Leakage via paraphrase and near-duplicate groups.** Knowledge-editing and acquisition benchmarks that split paraphrases of the same fact across train and test, or that let the same patient or study appear across time slices, overstate generalization. Splits should be grouped by fact, patient and source document. This is an inference; I found no medical audit.
- **Metadata/rule-based baselines.** For temporal/version correctness (branch E), a trivial baseline that filters retrieved documents by publication or version date, or that applies a rule-based "latest guideline wins" policy, may match learned approaches. This is rarely reported (inference).
- **Recommended evaluation protocol for the review:**
  - Real timestamps; train-past / test-future.
  - Per-update compute and latency budget.
  - Required baselines: frozen foundation model, retrain-from-scratch, ERM-on-recent, locked model, metadata rule.
  - Separate metrics for retention of still-valid knowledge vs. correct supersession.
  - Overall and subgroup NFR and calibration.
  - Leakage controls: pretraining cutoff, grouped splits.
  - Results reported in PCCP-like form: modification scope, acceptance criteria, impact assessment.

### Gaps
- I found no quantitative estimate of how often clinical "ground truth" changes over time (e.g., guideline revision rates, variant reclassification rates) for calibrating supersession benchmarks. Other branch researchers (D/E) may have this.
- I found no study quantifying pretraining-cutoff leakage in biomedical LLM CL benchmarks.
- I found no medical CL paper that reports all of: compute budget, NFR, subgroup calibration and strong pretrained baselines together. This absence is inferred from the surveys reviewed, not from a systematic count.
