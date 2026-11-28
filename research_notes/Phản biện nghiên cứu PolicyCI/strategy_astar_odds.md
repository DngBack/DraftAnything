# Strategy review: A* (ACL/EMNLP main) odds for PolicyCI, and framings that would raise them (devil's-advocate, 2026-11-28)

Labels: **[E]** = evidence with a source; **[O]** = my opinion or inference; **[U]** = unverified (secondary source, search snippet, or from memory). This note builds on `research_notes/Lộ trình paper personalized privacy/` (venue criteria, novelty gap, methods, scooping full-text check) and does not repeat them. The probabilities below are subjective calibrations, not measurements.

## 1. What kinds of privacy, safety and evaluation papers got main track or awards in 2025–2026, and what patterns do they share?

### Takeaway
Top-tier awards in 2025–2026 went to four kinds of work. (1) Theory or mechanism papers. (2) Methods with large efficiency gains. (3) Benchmarks with **one sharp contrast**: same content, different presentation, large drop (*LLMs Get Lost*; XYBench; "depends on how you phrase it"). (4) A growing group of **evaluation-of-evaluation** papers ("Do benchmarks measure the same thing?", "Are we measuring language or locality?", "Rethinking the evaluation of … multi-agent systems"). Privacy appears among ACL/EMNLP awards exactly once: the EMNLP 2026 Social Impact Award went to a paper arguing that **existing privacy evaluations measure the wrong thing** and proposing a grounded alternative. That is the closest precedent for our audit-plus-fix story. In our sub-field, two benchmark-style papers on personalized privacy went to Findings (PEEP, P3Bench). Papers with one sharp finding, a method with a large gain, or a validity audit backed by a user study went to main (Leaky Thoughts, Puerto et al., User Perceptions vs Proxy Judges).

### Cited Findings
**ACL 2025 (Vienna)**
- [E] The committee chose 4 best papers, 27 outstanding, 2 best social impact, 3 best resource and 3 theme papers. — [ACL BPC chairs report 2025Q3](https://www.aclweb.org/adminwiki/index.php/2025Q3_Reports%3A_Best_Paper_Committee_Chairs)
- [E] Best Papers:
  - "A Theory of Response Sampling in LLMs: Part Descriptive and Part Prescriptive";
  - "Fairness through Difference Awareness: Measuring Desired Group Discrimination in LLMs";
  - "Language Models Resist Alignment: Evidence From Data Compression";
  - "Native Sparse Attention".

  Best Resource papers: UniMoral, BRIGHTER, Palm. Best Social Impact: AfriMed-QA and "The AI Gap". — [ACL 2025 awards page](https://2025.aclweb.org/program/awards/)
- [E] Outstanding papers relevant to us:
  - "LLMs know their vulnerabilities: Uncover Safety Gaps through Natural Distribution Shifts";
  - "Llama See, Llama Do: A Mechanistic Perspective on Contextual Entrainment and Distraction in LLMs";
  - "Beyond N-Grams: Rethinking Evaluation Metrics and Strategies for Multilingual Abstractive Summarization";
  - "Revisiting Compositional Generalization Capability of LLMs Considering Instruction Following Ability";
  - "HALOGEN";
  - "MiniLongBench".

  No title is about privacy. — [ACL 2025 awards page](https://2025.aclweb.org/program/awards/)
- [U, from memory] "Fairness through Difference Awareness" argues that existing fairness benchmarks penalise *all* group differentiation, and proposes benchmarks for when differentiation is desired. Structurally that is "existing benchmarks measure the wrong construct; here is a reframed benchmark". The paper should be opened to confirm.

**EMNLP 2025 (Suzhou)**
- [E] The only main-conference Outstanding Paper confirmed is LingGym, a benchmark for meta-linguistic reasoning. The full list was not retrieved. — [Waterloo news](https://uwaterloo.ca/computer-science/news/freda-shi-colleagues-win-emnlp-2025-outstanding-paper-award-research-llm-meta-linguistic-reasoning)
- [E] Leaky Thoughts was EMNLP 2025 main. — [ACL Anthology 2025.emnlp-main.1347](https://aclanthology.org/2025.emnlp-main.1347)

**ACL 2026 (San Diego)**
- [E, secondary] Best Papers:
  - "The Imperfective Paradox in LLMs";
  - "Characterizing the Expressivity of Local Attention in Transformers";
  - "Memory Efficiency and Resource-Rational Encoding in Sentence Processing".

  Best Resource: four benchmarks (HSCodeComp, ImplicitMemBench, Audio MultiChallenge, VeriTaS). Best Theme (interpretability): CoSToM (causal steering for ToM). 18 Outstanding papers, among them "Rethinking Entropy Interventions in RLVR", an LLM-unlearning paper, CAR-bench and MediEval. No privacy paper. — [Bohrium ACL 2026 summary](https://www.bohrium.com/en/blog/acl-2026-accepted-papers-highlights/); [NII release](https://www.nii.ac.jp/en/news/release/2026/0722.html); [36kr](https://www.36kr.com/p/3888326643104513). Sources disagree on the number of best papers; NII confirms Imperfective Paradox.
- [E, secondary] ACL 2026 had 12,148 submissions (+45.3% over 2025). Main accepted 18.9%, Findings 17.8%. Title-level counts: "evaluation, benchmarks, reliability" papers went from 245 to 295, and "safety, privacy, robustness, hallucination" from 103 to 125. Over 100 camera-ready papers were desk-rejected for non-existent references. — [Bohrium](https://www.bohrium.com/en/blog/acl-2026-accepted-papers-highlights/) (unofficial counts)
- [E] **"User Perceptions vs. Proxy LLM Judges: Privacy and Helpfulness in LLM Responses to Privacy-Sensitive Scenarios"** was ACL 2026 *main long*. It ran a user study with 94 participants on 90 PrivacyLens scenarios. Five proxy judges agree strongly with each other but correlate poorly with users. The authors conclude that the proxy-judge evaluations behind ConfAIde/PrivacyLens-style benchmarks do not capture user perception. — [ACL Anthology 2026.acl-long.1645](https://aclanthology.org/2026.acl-long.1645/)
- [E] PEEP (Ramírez, Birch, Titov) went to **Findings** of ACL 2026. — [ACL Anthology](https://aclanthology.org/2026.findings-acl.1990/)

**EMNLP 2026 (Budapest, 24–29 Oct)**
- [E] Best Papers: "DiscoTrace" (comparing human and LLM answering strategies) and "Don't Read Everything" (linear attention). — [EMNLP 2026 awards page](https://2026.emnlp.org/program/awards_papers/); [NTU](https://www.ntu.edu.sg/computing/news-events/news/detail/ntu-ccds-faculty-sweep-emnlp-2026-best-paper-awards)
- [E] Outstanding papers relevant to us:
  - "**Do Benchmarks Measure the Same Thing?** Evaluation-Free Benchmark Redundancy Analysis with SAE";
  - "**Rethinking the Evaluation of Efficiency Methods for Multi-Agent Systems**";
  - "SkillHarm" (an agent-attack benchmark);
  - "Counterfactual Constraint-Conditioned On-Policy Distillation for Multi-Constraint Instruction Following";
  - "From Token Probabilities to Semantic Constraints: Towards Declarative Probabilistic Evaluation";
  - "When Must Faithful CoT Fail?".

  SAC Highlights include "Gold vs. Translation: Are We Measuring Language, Knowledge, or Locality in Translated Benchmarks?", "**Whether LLMs Can Navigate Beliefs and Facts Depends on How You Phrase It**", and "Investigating Length Bias … in LVLMs for MCQA". Best Resource: **XYBench**. **Social Impact Award: "Clinically Grounded Privacy Evaluation of Medical LMs"** (Ronaghi et al.). — [EMNLP 2026 awards page](https://2026.emnlp.org/program/awards_papers/)
- [E] "Clinically Grounded Privacy Evaluation" argues that privacy evaluations of medical LMs often test recovery of training text rather than disclosure under realistic threat models. It proposes leakage graded by level of adversarial access. — [ACL Anthology 2026.emnlp-main.2388](https://aclanthology.org/2026.emnlp-main.2388); [arXiv 2606.09590](https://arxiv.org/abs/2606.09590)
- [E, unofficial] XYBench: models address the literal request 75–92% of the time but the true objective only 33–71%. "Do Benchmarks Measure the Same Thing?" finds SAE-based redundancy correlates with performance-based redundancy across 17 benchmarks. — [Elith EMNLP 2026 report](https://note.com/elith/n/na1998a57c81b?hl=en)
- [E] Puerto et al. (UKP) and P3Bench/REPAIR are EMNLP 2026 main and Findings respectively. — [S2 API record, queried 2026-11-28](https://api.semanticscholar.org/graph/v1/paper/batch); [ACL Anthology 2026.findings-emnlp.1540](https://aclanthology.org/2026.findings-emnlp.1540/)

**NeurIPS / ICLR (for comparison)**
- [E] NeurIPS 2025 Best Papers: "Artificial Hivemind: The Open-Ended Homogeneity of LMs" (from the D&B track), "Gated Attention for LLMs", "1000 Layer Networks for Self-Supervised RL", and "Why Diffusion Models Don't Memorize". Runner-ups include "**Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?**", a skeptical or negative finding about RLVR. — [NeurIPS blog](https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/)
- [E] ICLR 2026 Outstanding Papers: "Transformers are Inherently Succinct" and "**LLMs Get Lost In Multi-Turn Conversation**". The committee cited "a marked decrease in LLM aptitude and reliability" when instructions are underspecified across turns, and praised the experimental design despite "dated models". — [ICLR blog](https://blog.iclr.cc/2026/04/23/announcing-the-iclr-2026-outstanding-papers/)
- [U, from memory of the abstract] *LLMs Get Lost* "shards" the same fully specified instruction across turns and reports an average drop of about 39% across six tasks. This is a within-item, same-content manipulation, the same design logic as our H1. — [arXiv 2505.06120](https://arxiv.org/abs/2505.06120)
- [E] CI-RL (GRPO for contextual integrity) is NeurIPS 2025 with 63 citations. — [S2 API](https://api.semanticscholar.org/graph/v1/paper/batch); [arXiv 2506.04245](https://arxiv.org/abs/2506.04245)
- [U, from memory] ICLR 2025 Outstanding included "Safety Alignment Should Be Made More Than Just a Few Tokens Deep", a mechanistic safety finding plus a fix. Not verified this session.

**Audit / "benchmarks are broken" precedents (venue and S2 citations as of 2026-11-28)**
- [E] Gururangan et al. 2018, "Annotation Artifacts in NLI Data": NAACL 2018, 1,484 citations. McCoy et al. 2019, HANS ("Right for the Wrong Reasons"): ACL 2019, 1,633 citations. — [S2 API](https://api.semanticscholar.org/graph/v1/paper/batch); [arXiv 1803.02324](https://arxiv.org/abs/1803.02324); [arXiv 1902.01007](https://arxiv.org/abs/1902.01007)
- [E] More recent audits:
  - "Are We Done with MMLU?": NAACL 2025, 242 citations;
  - GSM-Symbolic: ICLR 2025, 771;
  - Safetywashing: NeurIPS 2024, 97;
  - The Leaderboard Illusion: NeurIPS 2025, 95;
  - "Measuring what Matters: Construct Validity in LLM Benchmarks": NeurIPS 2025, 176 (a review of 445 benchmarks).

  — [S2 API](https://api.semanticscholar.org/graph/v1/paper/batch); [arXiv 2406.04127](https://arxiv.org/abs/2406.04127); [arXiv 2410.05229](https://arxiv.org/abs/2410.05229); [arXiv 2407.21792](https://arxiv.org/abs/2407.21792); [arXiv 2504.20879](https://arxiv.org/abs/2504.20879); [arXiv 2511.04703](https://arxiv.org/abs/2511.04703)
- [E] **The closest privacy precedent for a lookup-baseline audit.** "Blind Baselines Beat Membership Inference Attacks for Foundation Models" (Das, Zhang, Tramèr) shows that blind attacks, which ignore the model, beat state-of-the-art MIAs on 8 published evaluation datasets, so these evaluations "tell us nothing" about membership leakage. Its venue was only **IEEE S&P Workshops 2025** (an ICLR 2025 DATA-FM workshop version also exists), yet it has 98 citations. A 2026 follow-up finds the blind-baseline problem strongest on datasets with distribution shift. — [arXiv 2406.16201](https://arxiv.org/abs/2406.16201); [S2 API](https://api.semanticscholar.org/graph/v1/paper/batch); [arXiv 2608.00144](https://arxiv.org/abs/2608.00144)
- [U] Poliak et al. 2018 (hypothesis-only baselines) won *SEM best paper, and Dehghani et al.'s "Benchmark Lottery" (2021) appeared at a NeurIPS venue. Both are from memory; neither venue was verified.

### Inferences
- [O] The audits that reached main track or got highly cited share three traits:
  1. the audited benchmark was **central to the field** (SNLI/MNLI, MMLU, GSM8K, MIA suites);
  2. the paper **shipped a diagnostic replacement** (HANS, MMLU-Redux, GSM-Symbolic);
  3. the shortcut was **simple and devastating**: a hypothesis-only classifier, or a blind baseline beating published methods.

  Audits of niche targets, or audits without a replacement, landed at workshops or in Findings (Blind Baselines went to a workshop despite a strong result).
- [O] For our sub-field the record is: benchmark-style → Findings (PEEP, P3Bench), sharp finding, method or validity audit → main (Leaky Thoughts, Puerto, User Perceptions). So the PolicyCI headline must be a *finding about models or methods*, not the artifact.
- [O] The strongest stylistic templates for PolicyCI are *LLMs Get Lost* (ICLR 2026 Outstanding: same content, different presentation, large reliability drop) and "Clinically Grounded Privacy Evaluation" (EMNLP 2026 Social Impact: privacy evals measure the wrong thing, here is a grounded alternative). Together they suggest a title of the form "**Policies get lost in paraphrase**", or "**Privacy controls learn the field key, not the user**".
- [O] Award odds are not worth planning around. Across the ACL 2025, ACL 2026 and EMNLP 2026 lists retrieved here, no privacy paper received a best or outstanding award; the only privacy award was Social Impact. Main track is the realistic A* target.

### Gaps
- NAACL 2025 award list: the official page returned 404 and was not retrieved.
- EMNLP 2025 full award list was not retrieved; only LingGym is confirmed.
- ACL 2026 full list exists only via secondary sources.
- The ICLR 2025 outstanding list was not verified.
- No public ARR reviews for PEEP or P3Bench exist, so *why* they went to Findings is inference.

## 2. Is there evidence of "benchmark fatigue" in 2025–2026 reviewing, and how do benchmark papers still stand out?

### Takeaway
There is strong indirect evidence of saturation but no official "too many benchmarks" statement from ARR. Venues responded by **re-defining what counts as a contribution**, not by closing the door. NeurIPS renamed D&B to **Evaluations & Datasets** and now explicitly welcomes "negative results, critical analyses". EMNLP 2026's theme asked for evaluation "beyond static leaderboards". Award committees rewarded evaluation-of-evaluation work. A benchmark still stands out when it (i) exposes a **construct-validity** failure in existing evaluation, (ii) shows a crisp **controlled contrast**, or (iii) reveals that **apparent progress is an artifact**. A benchmark that only adds coverage ("first X benchmark") is the fatigued genre.

### Cited Findings
- [E] On 23 March 2026 NeurIPS renamed the Datasets & Benchmarks Track to the **Evaluations & Datasets (ED) Track**. Evaluation becomes "an object of scientific study in its own right". Negative results, critical analyses and use-case-inspired evaluations are welcome, and a submission need not "beat a baseline". The track is double-blind by default, and datasets and code are not supplementary. — [NeurIPS blog](https://blog.neurips.cc/2026/03/23/introducing-the-evaluations-datasets-track-at-neurips-2026/); [ED CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)
- [E] The EMNLP 2026 special theme was "New Missions for NLP Research". It included going **beyond static leaderboards** (real-world impact, trustworthiness, robustness, longitudinal behaviour) and "Rethinking progress and evaluation in NLP". — [LINGUIST List CFP](https://listserv.linguistlist.org/pipermail/linguist/2026-March/122870.html)
- [E, unofficial] At EMNLP 2026, the share of papers mentioning "benchmark" rose from 37% to 47%, and agent benchmarks grew from 17 to 98. 258 papers were desk-rejected over unverifiable references, and an AI-peer-review experiment ran. — [Elith report](https://note.com/elith/n/na1998a57c81b?hl=en)
- [E, unofficial] ACL 2026 had 12,148 submissions, with a main acceptance rate of 18.9%. "Evaluation/benchmark" titles went from 245 to 295. — [Bohrium](https://www.bohrium.com/en/blog/acl-2026-accepted-papers-highlights/)
- [E] Evaluation-critique papers won at EMNLP 2026: "Do Benchmarks Measure the Same Thing?" and "Rethinking the Evaluation of Efficiency Methods for MAS" (both Outstanding), plus several SAC Highlights. — [EMNLP 2026 awards](https://2026.emnlp.org/program/awards_papers/)
- [E] Construct validity is now a recognised review lens: Bean et al. reviewed 445 LLM benchmarks and found nearly all weak on at least one validity dimension (NeurIPS 2025). — [arXiv 2511.04703](https://arxiv.org/abs/2511.04703)
- [E] An ACL Anthology workshop venue for evaluation critique exists: EvalEval 2026. — [ACL Anthology EvalEval 2026](https://aclanthology.org/2026.evaleval-1/)
- [E] Prior notes: the ARR form states "the main criteria for Findings are soundness and reproducibility", so main track hinges on Excitement. — [ARR review form](https://aclrollingreview.org/reviewform) (via `venue_acceptance_timeline.md`)
- [E] **Privacy-benchmark proliferation in 2026 alone.** Each item below was seen this session or in prior notes:
  - POLAR-Bench, CIDER (COLM 2026), SPY-Bench, ConCI, AgentCIScope, MuPPET, MPCI-Bench, PrivacyAlign, QuasiLeak-Bench, MedPriv-Bench, HUSH-Bench, PiSAs, Loose Lips;
  - plus PEEP and P3Bench.

  — [ConCI](https://arxiv.org/abs/2610.24494); [CIDER](https://arxiv.org/abs/2608.09164); [SPY-Bench](https://arxiv.org/abs/2611.13997); [MuPPET](https://arxiv.org/pdf/2606.23217); [MPCI-Bench](https://arxiv.org/pdf/2601.08235); [MedPriv-Bench](https://arxiv.org/abs/2603.14265)

### Inferences
- [O] "Benchmark fatigue" is real for *coverage* benchmarks: a new setting, modality or domain where models score low. It is not real for benchmarks that change a conclusion. The bar has moved from "here is a harder test" to "here is why the current tests mislead you, measured cleanly".
- [O] For PolicyCI specifically, the fatigue risk is high. Reviewers in 2027 will have seen 10+ contextual-privacy benchmarks from 2026. A paper whose abstract starts "We introduce PolicyCI, a controlled benchmark…" (our current proposed abstract) invites the reflex "another privacy benchmark". The abstract should instead lead with the finding that invalidates prior conclusions: lookup solves prior benchmarks, and published fixes do not generalise.
- [O] NeurIPS 2027 ED is an explicitly better fit than ARR for an audit-heavy paper, because "critical analyses" and "need not beat a baseline" are written into its CFP. ARR main needs Excitement ≥ 4.

### Gaps
- I found no ARR or ACL program-chair blog that explicitly discusses limiting benchmark papers or changing guidance for them in 2025–2026. The search returned only general benchmark-quality literature.
- Acceptance rates of benchmark vs non-benchmark papers at ARR are not published.

## 3. Evaluating framings (a)–(e): novelty vs the 2026 literature, feasibility, reviewer objections, expected outcome (with honest odds for the current plan)

### Takeaway
The current plan (d) is sound, but as written it is a **Findings-median paper**. Its headline H1 ("implicit policies are harder") is *predictable*, so it is weak on Excitement. Its substrate is synthetic (AirGapAgent-R: 20 profiles, LLM-generated norms). It depends on a human-annotation programme that is the main solo bottleneck. A newly found competitor, **ConCI** (Oct 2026), already owns the "controlled counterfactual CI benchmark" and "existing CI benchmarks reward refusal priors" claims.

Each alternative on its own is weaker:
- (a) audit-only lands at a workshop, Findings or ED unless it goes beyond the AirGapAgent family;
- (b) GRPO is crowded and GPU-heavy;
- (c) mechanistic is partly pre-empted by Wang/Xiong/Shu 2026.

The strongest 8-page story is a **combination (e)** with the headline re-ordered. H3 and the audit go first: published privacy controls learn the *field key / cell*, not the *user*, and a lookup baseline matches them. PolicyCI's within-item explicitness and grant manipulation is the controlled demonstration and fix. Compile-then-enforce and GRPO are placed so that *either* outcome is evidence.

### Cited Findings (evidence bearing on each option)
**Bearing on (d), the current plan**
- [E] POLAR-Bench's per-level results were nearly null (78.74–82.57 average privacy across levels). Our position is that this null is confounded, but the base rate that frontier models are *not* much worse on implicit phrasing is non-trivial. — [arXiv 2605.19127](https://arxiv.org/html/2605.19127) (via the prior report)
- [E] The PolicyCI v0.5 substrate:
  - 20 profiles × 4 policies, on 8 Leaky-Thoughts scenarios × 26 fields (208 cells);
  - norms from AirGapAgent-R are Gemini-generated;
  - Consent-Disclosure has 197 cells and Safety-Refusal 71;
  - Safety-Refusal is bounded by 2 fields × 8 scenarios;
  - recipient is confounded with scenario.

  — `privacy-llm/docs/BENCH_SPEC.md` §8
- [E] The plan budgets about 165 + 100 + 60 Prolific participants, an IRB, 2 annotators plus adjudication for 100% of L2 renderings, and about 300 judge-calibration pairs. — `reports/Lộ trình paper personalized privacy.md` §5
- [E] **ConCI** (Park, Yu, Moon; 17 Oct 2026; under review):
  - each anchor CI flow is paired with two counterfactuals that change one CI parameter; a triplet is correct only if all three are;
  - 1,592 flows / 556 triplets drawn from six existing benchmarks, 7 human annotators per flow;
  - the authors argue that existing CI benchmarks vary many parameters at once and are dominated by inappropriate flows, so correctness may reflect "a general refusal tendency";
  - models are near ceiling on inappropriate flows and weak on appropriate ones.

  — [arXiv 2610.24494](https://arxiv.org/abs/2610.24494)
- [E] **CIDER** (Tianshi Li's group; COLM 2026) has **real per-user** disclosure boundaries: 169 users, 14,850 annotations, 60 scenarios × 9 variants. In-context personalization from 6 historical examples gives up to +11.41 points. — [arXiv 2608.09164](https://arxiv.org/abs/2608.09164)

**Bearing on (a), audit-first**
- [E] Our own audit:
  - P3Bench is 100% solvable by a (scenario, field) lookup learned from 3 train profiles;
  - train and test share all 208 cells;
  - REPAIR probes are trained per policy on the test distribution;
  - in P3Bench, 74–87% of OS is base-refusal, not policy refusal;
  - there are numerous reproducibility inconsistencies.

  — `privacy-llm/reports/P3BENCH_REPORT.md`
- [E] Citation centrality of potential audit targets (S2, 2026-11-28): ConfAIde 365, PrivacyLens 276, AirGapAgent 159, Leaky Thoughts/AirGapAgent-R 50, POLAR 6, PEEP 2, Puerto 2, **P3Bench 0**. — [S2 API](https://api.semanticscholar.org/graph/v1/paper/batch)
- [E] SPY-Bench (personalized NL privacy instructions for VLMs; arXiv 10 Nov 2026; listed as ACM MM): the best zero-shot model reaches about 24% compliance and a trained alignment variant reaches **96.88%**. That near-ceiling trained jump is the signature our audit tests for. Whether its train and test share categories or cells is **unverified**. — [arXiv 2611.13997](https://arxiv.org/abs/2611.13997)
- [E] Validity critiques of judges already exist and are accepted at main: User Perceptions vs Proxy Judges (ACL 2026 main). Others report that a Qwen2.5-32B leakage judge erred on at least one configuration for 40% of 50 sampled PrivacyLens rows. — [ACL 2026](https://aclanthology.org/2026.acl-long.1645/); [arXiv 2604.20904](https://arxiv.org/html/2604.20904) (search snippet)
- [E] Blind Baselines is the closest privacy audit precedent, at workshop level only. — [arXiv 2406.16201](https://arxiv.org/abs/2406.16201)

**Bearing on (b), method-first RLVR**
- [E] Prior or concurrent RL and alignment work for privacy:
  - CI-RL (GRPO, about 590 examples; NeurIPS 2025);
  - Context Reasoner (RL for privacy/safety compliance, 2505.14585);
  - "Need to Know" (GRPO with a verifiable CI reward for query rewriting, 2606.04067);
  - normative-simulacra SFT+GRPO (2604.20904);
  - PrivacyAlign (599 annotators);
  - PrivAct;
  - "It Takes Two" (self-distillation for CI, 2605.20258);
  - Puerto et al. (SFT plus staged decoding for trace privacy, EMNLP 2026 main).

  — [CI-RL](https://arxiv.org/abs/2506.04245); [Context Reasoner](https://arxiv.org/abs/2505.14585); [Need to Know](https://arxiv.org/abs/2606.04067); [PrivacyAlign](https://arxiv.org/abs/2606.21710); [PrivAct](https://arxiv.org/abs/2602.13840); [It Takes Two](https://arxiv.org/abs/2605.20258); [Puerto](https://arxiv.org/abs/2602.24210)
- [E] CI-RL transferred to PrivacyLens for Qwen but gave **no** improvement for Llama-3.1-8B (18.2 → 18.5). — prior notes, [arXiv 2506.04245](https://arxiv.org/html/2506.04245v4)
- [E] The reviewer climate on RLVR is skeptical: "Does RL Really Incentivize Reasoning Capacity…" was a NeurIPS 2025 runner-up, and "Rethinking Entropy Interventions in RLVR" was an ACL 2026 Outstanding paper. — [NeurIPS blog](https://blog.neurips.cc/2025/11/26/announcing-the-neurips-2025-best-paper-awards/); [Bohrium](https://www.bohrium.com/en/blog/acl-2026-accepted-papers-highlights/)
- [E] Compute estimates: 0.5–1.5 days per LoRA-GRPO run on 4–8B; 5–8 runs is 1–2 GPU-weeks on the shared H200; full fine-tuning is infeasible. — `methods_models_compute.md` (prior notes, estimates)
- [E] EMNLP 2026 gave an Outstanding award to a method for multi-constraint instruction following (counterfactual constraint-conditioned on-policy distillation). Constraint-following *methods* can win when the gains are clear. — [EMNLP 2026 awards](https://2026.emnlp.org/program/awards_papers/)

**Bearing on (c), mechanistic**
- [E] Wang, Xiong, Shu, "Do LLMs Know What Is Private Internally?" (arXiv 2604.00209; v2 Aug 2026):
  - the three CI parameters (information type, recipient, transmission principle) are linearly separable, functionally independent directions;
  - there is a representation-behaviour gap;
  - "CI-parametric steering" beats monolithic steering.

  — [arXiv 2604.00209](https://arxiv.org/abs/2604.00209)
- [E] REPAIR already does head-level probe-and-intervene for personalized policies (Findings EMNLP 2026). — [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1540/)
- [E] Interpretability was the ACL 2026 special theme; the Best Theme paper was causal steering for ToM (CoSToM). — [Bohrium](https://www.bohrium.com/en/blog/acl-2026-accepted-papers-highlights/)

### Inferences: option-by-option assessment [all O]

Base rate: ACL 2026 main acceptance was 18.9% of all submissions. For a complete, well-executed paper the main-track base rate is plausibly about 25–35%. Comparable papers in our niche: benchmark-style 0/2 main, finding/method/validity-style 3/3 main.

| Option | Novelty vs 2026 lit | Feasibility (solo, shared H200, ~25 weeks) | Most likely reviewer objections | P(main) / P(Findings) / P(reject or withdraw) |
|---|---|---|---|---|
| **(d) Current plan as written** | Medium. Within-item explicitness, grants and held-out splits are open, but ConCI owns "controlled counterfactual CI", CIDER owns "real per-user boundaries", POLAR owns "graded policies" | Medium-low. Human-annotation programme (IRB, about 325 Prolific participants, 800 cells) plus 8 models plus baselines is a lot for one person also running HTG and a handwriting ACL paper | "Of course implicit is harder"; "synthetic profiles, LLM norms"; "8 scenarios is a toy"; "compile-then-enforce near ceiling ⇒ easy"; "how is this different from ConCI/POLAR?" | ~20–30 / 35–45 / 30–40 if H1 positive; ~10–15 main if H1 null |
| **(a) Audit-first, standalone** ("CI benchmarks measure memorization, not judgment") | Medium-low. ConCI already argues refusal-prior dominance; the judge-validity critique exists (ACL 2026). Our unique part is **cell-overlap lookup solvability plus trained-method collapse on re-splits** | High. Mostly CPU plus small-model retraining; 4–8 weeks | "Audits a 0-citation Findings paper"; "obvious that in-distribution probes memorise"; "where is the fix?"; tone risk (naming errors in a specific paper) | ~10–20 / 30–40 / 40–55 at ARR. Better fit for NeurIPS ED, or as a section |
| **(b) Method-first GRPO** (verifiable policy reward plus trace-privacy reward, held-out generalisation) | Low-medium. At least 5 RL/alignment-for-privacy papers in 2025–26; novelty only in held-out-phrasing generalisation plus trace reward | Low-medium. 1–2 GPU-weeks minimum on a contended GPU; high engineering variance; seeds needed | "Incremental over CI-RL/Need-to-Know"; "RL sharpens base model" (NeurIPS 2025 runner-up climate); "a no-training compile pipeline beats it" (self-inflicted); "only 4–9B LoRA" | Conditional on a large held-out gain: ~25–35 main. P(getting that gain) ~30–40% ⇒ unconditional ~10–15 main, high reject risk |
| **(c) Mechanistic-first** (user-policy vs norm representations, causal tests) | Low-medium. Wang/Xiong/Shu 2026 plus REPAIR cover CI-parameter directions and head steering; open part is *how a user override composes with the norm direction*, and *probe transfer to held-out cells* | Medium. Forward passes are cheap, but solo mech-interp is high-variance and slow to make crisp | "Probing ≠ mechanism"; "small open models only"; "synthetic prompts"; "pre-empted by 2604.00209" | ~10–15 / 35–45 / 40–50 |
| **(e) Combination**, re-ordered: *"Privacy controls learn the field key, not the user"* | **Highest.** Takes the unique audit element (lookup/cell overlap) plus H3 collapse as headline #1, within-item explicitness and grants as headline #2, and a one-section probe-transfer analysis (REPAIR heads as field-key detectors) as the mechanism | Medium. The audit and H3 are cheap; H1 needs the PolicyCI harness, which exists. Human work can shrink (see §5) | "Two papers in one"; "still synthetic"; "difference from ConCI" (answer: ConCI has no user policy, no phrasing manipulation, no train/test generalisation, no grants) | ~25–35 / 35–40 / 25–35 if G1 signals hold; falls back to Findings or ED if not |

Why (e) beats (d) even though the ingredients overlap:
1. **It leads with the least predictable claim.** "Published fixes that report 86–99% state accuracy fall to majority level when cells are held out, and a lookup table matches them" is falsifiable and surprising, and it is the Blind-Baselines / HANS pattern. "Implicit wording is harder" is not surprising.
2. **H1 becomes more interesting when tied to H3.** The test is whether the explicitness gap is *larger for trained or steered methods* than for prompting. If trained methods key on lexical field names, they should collapse most at L2. That converts a predictable result ("harder text is harder") into a diagnostic one ("methods that look solved learn the key").
3. **It makes every method outcome publishable.** GRPO or SFT that generalises is a positive mitigation; one that does not is H3 evidence. Compile-then-enforce near ceiling at L0/L1 shows the benchmark is *diagnostic*, as long as the parse step fails measurably on human rewrites at L2.
4. **It reduces dependence on the slowest solo bottleneck**, large-scale norm annotation.

Where (e) is weakest:
- **Audit breadth.** If only the AirGapAgent family (AirGapAgent-R, P3Bench) is lookup-solvable, the audit is a motivation section, not a headline.
- **Synthetic substrate.** The answer is human rewrites of policies with known gold plus a CIDER cross-check, not 800 cells of norms.

What would push any option to main (O):
- a human baseline at L2 of at least 90% alongside a large model drop (pre-empts "L2 is just ambiguous");
- **human-written policy rewrites with gold specs** (no prior work has these; this is the "Useful/Enabling" dataset lever);
- evidence on at least 2 benchmarks beyond our own (e.g. POLAR, SPY-Bench, CIDER re-splits);
- results on at least one frontier API model at answer level.

### Gaps
- Whether POLAR, PEEP, CIDER, SPY-Bench or ConCI are lookup-solvable, and whether their trained methods use overlapping cells, is **untested**. This is the single most important unknown for framings (a) and (e).
- The ConCI full text was not read: which six source benchmarks, whether data is released, which venue it is under review at.
- Whether REPAIR's public code can be retrained on PolicyCI splits in under 2 days is untested.
- The probability numbers are my calibration, not derived from data.

## 4. Scooping and timing risk: active groups and 2026 preprints in this exact direction

### Takeaway
No preprint found pre-empts the core PolicyCI combination: the same structured per-user policy at several explicitness levels, plus grants and a safety bound, plus held-out splits with lookup baselines. But the space closed in markedly in Aug–Nov 2026:
- **ConCI** (SNU, Moon group): a controlled counterfactual CI benchmark that critiques existing CI benchmarks for rewarding refusal;
- **CIDER** (COLM 2026): real per-user disclosure boundaries;
- **SPY-Bench** (Nov 2026): personalized NL privacy instructions for VLMs;
- **Wang/Xiong/Shu**: probing and steering CI parameters.

ConCI is the most dangerous because it targets the same reviewer intuition ("existing CI benchmarks don't measure context judgment") and is likely to be published before our submission.

### Cited Findings
- [E] **ConCI** (Juhyeon Park, Sumin Yu, Taesup Moon), arXiv 2610.24494, 17 Oct 2026, "Under Review". It has no per-user policies, phrasing or explicitness manipulation, held-out splits, lookup baselines or grants, according to the abstract. — [arXiv](https://arxiv.org/abs/2610.24494)
- [E] **CIDER** (Guo, Xu, Zhou, Zhang, Tianshi Li), COLM 2026: real users, history-based personalization, 12 models; only Claude Sonnet 4.6 improves both FP and FN rates. The abstract does not mention held-out splits, grants or explicitness. — [arXiv 2608.09164](https://arxiv.org/abs/2608.09164)
- [E] **SPY-Bench** (Wang, Yi, Xie, Jia), arXiv 2611.13997, 10 Nov 2026; venue listed as ACM MM 2025 (Brave New Ideas), which is inconsistent with the submission date. 32,700 image–question pairs with personalized privacy instructions; best model about 24%; trained variant 96.88%. — [arXiv](https://arxiv.org/abs/2611.13997); [S2 lists ACM MM](https://api.semanticscholar.org/graph/v1/paper/batch)
- [E] **Wang, Xiong, Shu** (2604.00209, v2 5 Aug 2026): probing and steering CI parameters. — [arXiv](https://arxiv.org/abs/2604.00209)
- [E] **Ganesh, More, Romanelli, Fioretto, Farnadi**, "Privacy in Context Is Being Overlooked in the Age of General-Purpose LLMs" (arXiv 2610.29925, 21 Oct 2026; AAAI 2026 Personalization workshop). This position paper calls for context-specific evaluation. It names no benchmark-level shortcut. — [arXiv](https://arxiv.org/abs/2610.29925)
- [E] **Puerto et al. (UKP)**. arXiv 2602.24210 appears as "Controllable Reasoning Models Are Private Thinkers" (Puerto, Li, Han, Baldwin, Gurevych). S2 records an EMNLP 2026 entry titled "From Leaky Thoughts to Private Reasoning: Controlling What LRMs Say to Themselves". The title differs between sources; verify before citing. No 2026 paper co-authored by Gubri or Oh was found in this session's search. — [arXiv](https://arxiv.org/abs/2602.24210); [S2 API](https://api.semanticscholar.org/graph/v1/paper/batch)
- [E] **Ramírez/Birch/Titov**: no 2026 follow-up to PEEP found beyond the Findings ACL 2026 version. — [ACL Anthology](https://aclanthology.org/2026.findings-acl.1990/)
- [E] **ARIEL** (Flemings/Annavaram line): S2 lists the venue as *Proceedings on Privacy Enhancing Technologies*, which resolves the earlier "unverified PoPETs" flag at metadata level. — [S2 API](https://api.semanticscholar.org/graph/v1/paper/batch)
- [E] Other active 2026 entries: AgentCIScope (2610.19158), MuPPET (2606.23217; judge κ 0.869–0.922), PrivacyAlign (2606.21710), QuasiLeak-Bench (2610.21333, "policy-conditioned"), MPCI-Bench (2601.08235). — [AgentCIScope](https://arxiv.org/abs/2610.19158); [MuPPET](https://arxiv.org/pdf/2606.23217); [QuasiLeak-Bench](https://arxiv.org/pdf/2610.21333)
- [E] The P3Bench audit target has 0 S2 citations as of 2026-11-28. — [S2 API](https://api.semanticscholar.org/graph/v1/paper/batch)

### Inferences
- [O] **Timing.** If ConCI went to the ARR October 2026 cycle, it would appear at ACL 2027 (August 2027) or be visible on OpenReview and arXiv well before our late-May 2027 submission. It must be treated as prior work, not as contemporaneous [U: the ARR contemporaneous-work window, about 3 months, is from memory]. The differentiation sentence should be written now:
  > "ConCI controls *which CI parameter* changes; we control *how a fixed user policy is worded* and *which cells are unseen at training time*, and we add user grants that override norms."
- [O] **Pre-emption by threat level.**
  - **High:** ConCI on the "existing CI benchmarks reward refusal" claim. We should not make that our audit claim; ours is *cell memorization / lookup*.
  - **Medium:** CIDER on "synthetic users", since reviewers can say "real per-user data exists". Mitigation: use CIDER as an external re-split or audit target if its data is released.
  - **Medium:** SPY-Bench on "personalized NL privacy instructions". It is in VLMs, which is a different community, but its 24% → 96.88% pattern is an audit target.
  - **Low-medium:** 2604.00209 on (c).
  - **Low:** Ganesh et al.
- [O] The likeliest *full* scoop would be a POLAR v2 adding within-item levels, or a REPAIR v2 adding held-out splits. Neither was found, but neither group was searched specifically this session.
- [O] The pace is about 1–2 directly relevant preprints per month. Over the 6 months to submission, expect 6–12 more, so the paper's novelty must rest on **design properties that are slow to copy**: human rewrites with gold specs, a multi-benchmark lookup audit, and grant semantics. "First" claims will not hold.

### Gaps
- Flemings/Annavaram 2026 (PrivacySIM follow-ups), Kim/Yang/Jung (REPAIR v2), POLAR authors (Zheng/Yang/Gao/Schlag) and AI2/UW privacy groups were not searched individually this session (tool budget). Run a monthly arXiv alert on author names plus "privacy policy".
- I could not determine ConCI's target venue or whether its data is released.

## 5. Concrete recommendation: the next 6 weeks (to the 8 Jan 2027 G1 gate), kill criteria, and ranked options

### Takeaway
**Sharpen and combine; do not pivot.** Spend the next 6 weeks on the three cheapest, highest-information experiments, in this order:
1. **Multi-benchmark lookup audit** (CPU).
2. **H3 pilot**: retrain REPAIR and LoRA-SFT on PolicyCI splits, plus a probe-transfer check.
3. **Small H1/H-grant pilot** with a human sanity set.

Submit the IRB now because it has a long lead time. Defer the 800-cell norm study, Task B, GRPO and the 27–31B models until after G1. At G1, choose a headline from a pre-written decision table. If neither the audit nor H3 nor H1 nor H-grant clears its threshold, downgrade to a resource paper (NeurIPS ED or Findings) and move the hours to HTG rather than escalating effort.

### Cited Findings
- [E] ACL 2027's ARR deadline is 4 Jan 2027 (confirmed in prior notes). The EMNLP 2027 ARR deadline is *estimated* at about 17–31 May 2027, and NeurIPS 2027 ED at about early May (estimate); no dual submission is allowed. — `venue_acceptance_timeline.md`; [ACL 2027](https://2027.aclweb.org/)
- [E] The project's own handwriting research also targets ACL (memory note). The ARR cycle is unconfirmed here, but if it is 4 Jan, December is already contended. — user memory `handwriting-acl-target.md`
- [E] The PolicyCI v0.5 harness, splits and lookup baseline already exist: lookup is at 100% on iid/phrasing and about 74–77% (majority) on held-out axes. — `BENCH_SPEC.md` §8
- [E] REPAIR code is public; the data is not, but we reconstructed P3Bench exactly. — `P3BENCH_REPORT.md`
- [E] POLAR is CC BY 4.0 on HF, and PEEP pairs are ODC-BY. — `scooping_fulltext_check.md`
- [E] NeurIPS ED welcomes critical analyses and negative results. — [ED CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)

### Inferences: ranked strategic options [O]

| Rank | Option | Expected payoff | Risk | Solo effort |
|---|---|---|---|---|
| 1 | **Sharpen + combine (e)**: headline "privacy controls learn the key, not the user" = audit plus H3; H1/H-grant as the controlled demonstration; compile-then-enforce as diagnostic; probe transfer as mechanism | Highest P(main), ~25–35%, with a solid Findings or ED floor | Audit breadth may fail beyond the AirGapAgent family; ConCI differentiation | Medium (about 60% of current plan's human-annotation load) |
| 2 | **Keep (d) but re-title and re-order the abstract** around the most surprising pilot result | ~20–30% main | "Predictable H1", synthetic substrate, bandwidth | High (full annotation programme) |
| 3 | **Audit-first (a) to NeurIPS 2027 ED** as a fallback if H1 and H3 are weak but the audit is broad | Good ED fit; ~10–20% at ARR main | Workshop-level reception if the targets are niche | Low |
| 4 | **Method-first (b)** only if H3 shows collapse *and* a one-run GRPO probe shows at least +15 points on held-out cells over SFT | ~10–15% unconditional main | GPU contention; crowded field; compile-then-enforce may beat it | High |
| 5 | **Mechanistic-first (c)**: keep only as a single section (probe transfer and lexical-key control) | Low as standalone | Pre-empted; high variance | Medium |

**6-week plan** (week of; holidays and a possible 4 Jan handwriting deadline taken into account):

| Week | Work | Output and why |
|---|---|---|
| W1 (30 Nov–6 Dec) | **E1 audit sweep (CPU).** For AirGapAgent-R, P3Bench (done), POLAR, PEEP, and CIDER/SPY-Bench/ConCI if the data is released: (i) a key-only lookup/blind baseline fitted on the official train split, (ii) train–test cell overlap, (iii) whether published trained methods were fitted on overlapping cells. Also read the ConCI full text and write the differentiation paragraph. Submit the IRB (rewrite study plus human baseline plus a small norm study). | Table "benchmark × lookup acc × overlap". **This decides whether the audit is headline #1.** |
| W2 (7–13 Dec) | **E2 H3 pilot (GPU, ≤ 9B, shared).** Retrain REPAIR (public code) and LoRA-SFT on Qwen2.5-7B / Llama-3.1-8B on the PolicyCI `iid` train set; evaluate on `iid` vs `field`/`scenario`/`phrasing`. **E3 probe transfer** (hours): REPAIR-style head probes trained on train fields, tested on held-out fields, plus a "field key present vs paraphrased" control. G0 on 11 Dec. | Is there a collapse to majority on held-out cells? Are the probes field-key detectors? |
| W3 (14–20 Dec) | **E4 H1/H-grant pilot.** Three open models (Qwen3.5-9B with thinking on and off, Gemma, gpt-oss-20b) plus Haiku/Sonnet batch on about 2k balanced items at L0/L1/L2. **100-item human sanity check of L2** (self plus one helper) as a pre-registered proxy for the later human baseline. **E5**: compile-then-enforce parse accuracy by level. | L0→L2 gap per model; deny-vs-grant asymmetry; parse accuracy at L2. |
| W4–W5 (21 Dec–3 Jan) | Holidays, and the handwriting ACL deadline if it is 4 Jan. PolicyCI work is analysis only: compute MDE from the pilot variance and draft the OSF pre-registration. | No new GPU jobs that compete with HTG. |
| W6 (4–8 Jan) | Write the G1 memo using the decision table below. If GO, launch the Prolific rewrite study (about 50–100 people) **before** any large norm study. | G1 decision. |

**G1 decision table (8 Jan 2027)** [O; thresholds set now to avoid motivated reasoning]

| Pilot outcome | Decision |
|---|---|
| **H3 strong** (a trained or steered method loses ≥ 15 points of OS_policy or state accuracy from iid to held-out, with lookup at the same level) **and** **H1** ≥ 10 points in ≥ 2/3 models, with human sanity accuracy at L2 ≥ 90% | GO (e) for EMNLP 2027 main. Headline: "learn the key, not the user". |
| H3 strong, H1 null | GO (e) without H1 as a headline; H1 becomes "explicitness hurts trained methods more than prompting", if that holds. Lean towards NeurIPS 2027 ED if the audit breadth is also ≥ 3 benchmarks. |
| H3 weak (trained methods generalise), H1 ≥ 10 points | (d)-style paper led by H1 plus H-grant. Expect Findings; consider ED. |
| H3 weak, H1 null, H-grant asymmetry ≥ 10 points (over-refusal on Consent-Disclosure, or grant spill-over into Safety-Refusal) | Narrow paper on "when users override norms"; Findings or ED target. |
| All weak, and the audit holds only for the AirGapAgent family | **Kill the A* attempt.** Write a 4-page audit (EvalEval-style workshop or ED short) and reallocate time to HTG/PartScribe. |

**Kill criteria and tripwires** [O]
- **Audit breadth:** if E1 finds fewer than 2 external benchmarks (beyond AirGapAgent-R and P3Bench) that are lookup-solvable or have overlap-fitted trained methods, the audit is demoted to a motivation section by 8 Jan.
- **Scoop:** if a preprint appears with *same-spec explicitness manipulation plus held-out splits for user policies*, drop H1 as a headline within 1 week and centre on grants plus the audit plus human rewrites.
- **Bandwidth:** if E1–E4 are not done by 8 Jan (for example because the GPU is held by PartScribe gates or by the handwriting deadline), do **not** launch the full human-annotation programme. Shrink to (e) without the 800-cell norms: use about 150–250 consensus cells relabelled by humans, enough to quantify AirGapAgent-R label error as an audit finding.
- **GRPO:** run it only if H3 shows collapse *and* one LoRA-GRPO run finishes in ≤ 1.5 days. Otherwise drop it; SFT and REPAIR cover H3.
- **Venue (G3, 1 Apr):** if the strongest result is the audit or negative-results set, choose NeurIPS ED over ARR. If ARR returns about 3 overall with fixable issues, withdraw and target ICLR 2028 or ARR for ACL 2028 rather than committing to Findings (consistent with the earlier plan).

**Scope cuts that raise odds per hour** [O]
- Cut or postpone: Task B; 800 cells × 7 raters of norms (go to ≤ 250 targeted cells); H2 trace leakage as anything more than one analysis paragraph; 27–31B models before G2.
- Keep and prioritise: human **policy rewrites with gold specs** (the most novel data asset, and the answer to "synthetic"); a 900-item human baseline at L2; at least one frontier API model; cell-cluster bootstrap CIs.
- Re-frame the abstract. Start from the finding, not "We introduce PolicyCI". Put the contrast with ConCI, POLAR and CIDER in one table on page 2.
- Tone of the audit: lead with the *structural* issue (train/test cell overlap; base-refusal dominance of OS). Put the P3Bench reproducibility inconsistencies in an appendix in neutral language. Consider contacting the REPAIR authors before submission; reviewers in this niche may include them.

### Gaps
- The exact ARR 2027 dates and the handwriting paper's target cycle are unconfirmed; recheck the ARR dates page in January 2027.
- The pilot-variance-based MDE does not exist yet, so the "≥ 10 points" and "≥ 15 points" thresholds are carried over from the spec's priors, not from power analysis.
- The A* probabilities are subjective. No public data gives acceptance rates by paper type at ARR.
