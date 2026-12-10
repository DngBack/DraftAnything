# Publication landscape for LLM/agent privacy at A* venues, 2024–2026: which questions are crowded and which are open

Method note: The main inventory comes from the OpenReview search API (`api2.openreview.net/notes/search`, queried 2026-11-25) for these terms: "contextual integrity", "privacy agent", "privacy leakage LLM agents", "data minimization LLM", "PII leakage vision language", "privacy multimodal agent", "medical privacy language model", "privacy memory LLM agent", "contextual privacy" and "privacy benchmark language model". I added web searches on top. Each venue label below is the `venue` field OpenReview returns. That label is reliable for ICLR, ICML, NeurIPS, COLM and the workshops. For ACL, EMNLP and NAACL it comes from DBLP-imported records, so it is mostly reliable. OpenReview indexes USENIX Security, IEEE S&P and CCS poorly, so security-venue counts are **undercounts**. Search results return at most 100 hits per term, so all counts are **estimates and lower bounds**.

Main inventory sources:
- [OpenReview search: "contextual integrity"](https://api2.openreview.net/notes/search?term=contextual%20integrity&type=terms&content=all&source=forum&limit=50)
- The same endpoint with the other terms listed above.

I tried to fetch the OpenReview forum and review pages through the API and the website. Every request returned `ChallengeRequiredError` / 403 (a bot check). **No reviewer text was retrieved verbatim.** The reviewer-criticism section therefore relies on indirect evidence: critique papers, withdrawn or desk-rejected submissions, and how accepted papers frame themselves.

---

## Q1. Accepted papers by theme (NeurIPS 2024/25, ICLR 2025/26, ICML 2025/26, ACL/EMNLP/NAACL 2025–26, security venues, workshops)

### Takeaway
Contextual-integrity (CI) benchmarks for agents dominate the field. They now cover single agents, memory, multi-agent setups, multi-party settings, enterprise settings, VLMs, speech and the physical world. Method papers on CI alignment (RL, preference training, self-distillation, latent steering) took off at ICML and NeurIPS 2026. Medical LLM privacy is thin: almost all of it is about model memorization, and it does not study agents.

### Cited Findings

**Foundational, pre-2025 (cited everywhere)**
- ConfAIde: "Can LLMs Keep a Secret? Testing Privacy Implications of Language Models via Contextual Integrity Theory" (Mireshghallah et al.), **ICLR 2024 spotlight** — [OpenReview search](https://api2.openreview.net/notes/search?term=contextual%20integrity&type=terms&content=all&source=forum&limit=50)
- PrivacyLens (Shao et al., Stanford / Diyi Yang group), **NeurIPS 2024 Datasets & Benchmarks**. It turns privacy seeds into vignettes and then agent trajectories. — [Stanford AI blog](https://ai.stanford.edu/blog/privacylens)
- AirGapAgent (Bagdasarian et al., Google), **CCS 2024** — [OpenReview search results](https://api2.openreview.net/notes/search?term=privacy%20agent&type=terms&content=all&source=forum&limit=100)
- GoldCoin (grounding LLMs in privacy law via CI), **EMNLP 2024** — [OpenReview search](https://api2.openreview.net/notes/search?term=contextual%20integrity&type=terms&content=all&source=forum&limit=50)
- PrivLM-Bench, **ACL 2024** — OpenReview search ("privacy benchmark language model")
- CI-Bench (Google DeepMind, synthetic data) and "Operationalizing Contextual Integrity in Privacy-Conscious Assistants" (Ghalebikesabi et al.) appear only as CoRR (arXiv) records in this search. I did not verify their venues.

**(a) Benchmarks / evaluation**
- AgentDAM: Privacy Leakage Evaluation for Autonomous Web Agents (Zharmagambetov et al., Meta), **NeurIPS 2025 D&B** — [NeurIPS proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/c9826b9ea5e1b49b256329934a578d83-Paper-Datasets_and_Benchmarks_Track.pdf)
- PUO-Bench (panel understanding, with a privacy-preserving framework), **NeurIPS 2025 D&B**. Only loosely on topic. — OpenReview search
- PrivaCI-Bench: Evaluating Privacy with CI and Legal Compliance (Li et al.), **ACL 2025 main** — OpenReview search
- CIMemories: A Compositional Benchmark for CI in LLMs (persistent memory, synthetic profiles with more than 100 attributes, "up to 69% attribute-level violations"), **ICLR 2026 poster** — [ICLR virtual](https://iclr.cc/virtual/2026/poster/10008868)
- Do Vision-Language Models Respect Contextual Integrity in Location Disclosure?, **ICLR 2026 poster** — OpenReview search
- VoxPrivacy: interactional privacy of speech LMs, **ICLR 2026 poster** — OpenReview search
- Measuring Physical-World Privacy Awareness of LLMs, **ICLR 2026 poster** — OpenReview search
- MultiPriv: individual-level privacy reasoning in VLMs, **ICML 2026** — OpenReview search
- MPCI-Bench: Multimodal Pairwise CI for LM agents, **NeurIPS 2026 Evaluations & Datasets** — OpenReview search
- CI-Work: CI in enterprise LLM agents, **ACL 2026 (Industry Track)** — OpenReview search
- PII-Bench: query-aware privacy protection systems, **ACL 2026 main** — OpenReview search
- PII-VisBench: PII safety in VLMs along a visibility continuum, **ACL 2026** — OpenReview search
- PAC-Bench: multi-agent collaboration under privacy constraints, **ACL Findings 2026** — OpenReview search
- Topology Matters: memory leakage in multi-agent LLMs, **ACL Findings 2026** — OpenReview search
- Controlling What You Share: adherence to privacy preferences, **ACL Findings 2026** — OpenReview search
- CIDER: a dataset of contextual disclosure boundaries for preference alignment, **COLM 2026** — OpenReview search
- Privacy in Action: realistic privacy mitigation and evaluation for LLM agents, **EMNLP Findings 2025** — [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.925/)

**(b) CI reasoning / alignment methods**
- Contextual Integrity in LLMs via Reasoning and RL (Lan, Inan, Abdelnabi, Kulkarni, Wutschitz, Shokri, Brinton, Sim; Microsoft Research and NUS). It trains on about 700 synthetic examples and transfers to PrivacyLens. **NeurIPS 2025 poster** — [NeurIPS virtual](https://neurips.cc/virtual/2025/poster/117480)
- Privacy Checklist: privacy violation detection grounded in CI, **NAACL 2025** — OpenReview search
- PrivAct: internalizing contextual privacy via multi-agent preference training, **ICML 2026** — OpenReview search
- Contextualized Privacy Defense for LLM Agents, **ICML 2026** — OpenReview search
- PrivGate: steering CI via latent-space geometry, **ICML 2026** — OpenReview search
- It Takes Two: complementary self-distillation for CI, **NeurIPS 2026 poster** — OpenReview search
- A Generative Model of Contextual Integrity: appropriate vs. inappropriate sharing, **NeurIPS 2026 poster**. This is one of the few theory or modelling papers. — OpenReview search
- Privacy-R1: privacy-aware multi-LLM collaboration via RL, **ACL 2026** — OpenReview search
- Do LLMs Know What Is Private Internally? Probing and steering CI norms in representations, **COLM 2026** — OpenReview search

**(c) Rewriting / data minimization / sanitization**
- Operationalizing Data Minimization for Privacy-Preserving LLM Prompting (Zhou, Mireshghallah, Li), **ICLR 2026 poster** — OpenReview search; author list from the [Mireshghallah search](https://arxiv.org/pdf/2510.03662) (not directly verified)
- PAPILLON: Privacy Preservation from Internet-based and Local LM Ensembles, **NAACL 2025** — OpenReview search
- Protecting Users From Themselves: safeguarding contextual privacy with conversational agents, **ACL Findings 2025** — OpenReview search
- Adaptive Backtracking for Privacy Protection in LLMs, **ACL Findings 2026** — OpenReview search
- ObfusLM (defence against embedding inversion), **ACL 2025** — OpenReview search
- Preprints with no confirmed venue: Minim (trusted local sanitization for agents, [arXiv 2606.13949](https://arxiv.org/html/2606.13949)) and ToolMinimize (rewriting tool calls, [arXiv 2608.24957](https://arxiv.org/pdf/2608.24957)).

**(d) Agent guards / system-level defences and attacks**
- MCIP: Protecting MCP safety via a Model Contextual Integrity Protocol, **EMNLP 2025** — OpenReview search
- Searching for Privacy Risks in LLM Agents via Simulation (search-based red-teaming), **ICLR 2026 poster** — OpenReview search
- SOPE: indistinguishable privacy exfiltration for MCP agents (attack), **ICML 2026** — OpenReview search
- LeakAgent: RL-based red-teaming agent for privacy leakage, **COLM 2025** — OpenReview search
- Unveiling Privacy Risks in LLM Agent Memory (MEXTRA; the running example is a clinician agent), **ACL 2025 main** — [ACL Anthology PDF](https://aclanthology.org/2025.acl-long.1227.pdf)
- Recovering and Rehosting Mobile Local LLM Conversations via Memory Forensics, **IEEE S&P 2026**. This is on-device privacy. — OpenReview search
- The data-centric survey lists a large set of system-level guards, mostly preprints or security venues: information-flow labels, CaMeL-style capability designs (Debenedetti et al. 2025), and programmable privilege control. — [Survey arXiv 2606.26627](https://arxiv.org/html/2606.26627v1)

**(e) Multimodal leakage**
- VLM location-disclosure CI (ICLR 2026), MultiPriv (ICML 2026), PII-VisBench (ACL 2026), MPCI-Bench (NeurIPS 2026), VoxPrivacy for speech (ICLR 2026). All are listed above.
- Withdrawn at ICLR 2026: Safe-LLaVA (biometric privacy dataset) and Defeating Cerberus (concept-guided multimodal leakage mitigation). Withdrawn at ICLR 2027: PrivMark (pixel-space steering). — OpenReview search
- Preprints or workshop papers only: VisualLeakBench (FAGEN@ICML 2026 workshop; [arXiv](https://arxiv.org/html/2603.13385)), WebPII (computer-use agents, [arXiv 2603.17357](https://arxiv.org/pdf/2603.17357)), PriMobiBench (mobile GUI agents, [arXiv 2609.13873](https://arxiv.org/pdf/2609.13873)).

**(f) Mechanistic / model-editing / unlearning interventions**
- Proactive Privacy Amnesia, **ICLR 2025 poster** — OpenReview search
- Private Memorization Editing, **ACL 2025** — OpenReview search
- PrivGate (ICML 2026) and the probing/steering paper (COLM 2026), listed above.
- Submissions only (ARR 2025–26): PATCH (circuit patching for PII, [arXiv 2510.07452](https://arxiv.org/pdf/2510.07452)), "Cross-lingual privacy neurons" ([arXiv 2506.00759](https://arxiv.org/pdf/2506.00759)), and "Reducing Logprob Without Causal Verification: Diagnosing SAE-Based PII Suppression" (ARR May 2026). The last one is a critique of the mechanistic line. — OpenReview search
- Workshop: "Reinforcement Learning on Benign Facts Amplifies Leakage of Memorized Private Data" (NeurIPS 2026 workshop). "Privacy Collapse: Benign Fine-Tuning Can Break Contextual Privacy" (ICLR 2026 DATA-FM workshop). — OpenReview search

**(g) Medical**
- "An Investigation of Memorization Risk in Healthcare Foundation Models" (Tonekaboni, Ghassemi et al.; MIT Jameel Clinic / Healthy ML / CSAIL / IMES and the Broad Institute's Eric and Wendy Schmidt Center), **NeurIPS 2025**. It covers EHR foundation models and tiered-attacker tests. — [MIT News](https://news.mit.edu/2026/mit-scientists-investigate-memorization-risk-clinical-ai-0105)
- "Clinically Grounded Privacy Evaluation of Medical LMs", **EMNLP 2026 main**. The model is continually pretrained on 378k clinical notes. Encounter metadata elicits verbatim memorization. Sensitive diagnoses can be inferred (AUROC 0.91 for abortion, 0.82 for HIV). — [ACL Anthology](https://aclanthology.org/2026.emnlp-main.2388/)
- "Enhancing Small Medical Learners with Privacy-preserving Contextual Prompting", **ICLR 2024** — OpenReview search
- An EMNLP 2025 Findings survey on the trustworthiness of medical LLMs says "real-world audits are scarce" and that memorization-severity frameworks lack medical-specific benchmarks. — [ACL Anthology PDF](https://aclanthology.org/2025.findings-emnlp.356.pdf)
- Submissions only: MedPriv-Bench (privacy–utility trade-off in medical QA, ARR May 2026) and PrivMeSA (privacy-aware self-evolving multi-agent system for medicine with local–remote collaboration, ICLR 2027 submission, [arXiv 2609.38458](https://arxiv.org/abs/2609.38458)). — OpenReview search

**Notable workshops:** MTI-LLM@NeurIPS 2025 ("Disclosure Audits for LLM Agents"); the InfPriv 2026 workshop (SkillXray on privacy harms in agent skills, PII leakage via LLM-judge rationales, VLM geolocation steering, subgroup privacy gaps in medical FM adaptation); the HAIPS workshop @ COLM 2026 ("Loose Lips: privacy leakage in agentic dialogue"); ICLR 2026 DATA-FM; the AAAI 2026 TrustAgent workshop (SALT, leakage-free chain-of-thought); GenAI4Health@NeurIPS 2026. — OpenReview search

### Inferences
- The A* venues accepted about 15–17 privacy benchmark/evaluation papers on this topic in 2025–2026, but only about 3–4 medical-privacy papers. None of the medical ones is an agentic medical-privacy paper at a top venue.
- ML venues (NeurIPS, ICML, ICLR) moved in 2026 toward training-time CI methods: RL, preference training, distillation and steering. ACL venues still take many benchmarks, often in Findings or Industry tracks.

### Gaps
- USENIX Security 2025/26, S&P 2025/26 and CCS 2025 accepted lists were not enumerated, because OpenReview does not index them well. Security-venue agent-privacy papers (for example CaMeL-style, information-flow and prompt-injection exfiltration work) are therefore under-represented here.
- NeurIPS 2024 and ICLR 2025 coverage is thin. The keyword search may have missed papers whose titles avoid "privacy" or "contextual integrity".
- I did not verify the ICLR 2026 decision for CIMemories beyond the ICLR virtual poster page.

---

## Q2. Cluster counts: benchmark vs. method vs. theory, and evidence of benchmark fatigue

### Takeaway
At A* main tracks in 2025–2026, I estimate about 45% benchmark/evaluation papers, about 45% methods (defences and attacks) and under 10% position or theory papers. In the ICLR 2027 submission pool, CI benchmarks for multi-agent and multi-user settings are proliferating almost interchangeably. Withdrawals and a dedicated paper on "challenges in evaluating CI" point to emerging benchmark fatigue.

### Cited Findings
- My tally from the inventory above (accepted only, 2025–2026 main or findings tracks, excluding workshops), all **estimates**:
  - Benchmarks/evaluations: about 17. They are AgentDAM, PrivaCI-Bench, CIMemories, VLM-location CI, VoxPrivacy, Physical-world, MultiPriv, MPCI-Bench, CI-Work, PII-Bench, PII-VisBench, PAC-Bench, Topology Matters, Controlling What You Share, CIDER, Privacy in Action, and the clinical EMNLP 2026 paper.
  - Methods (defences, alignment and minimization): about 15.
  - Attacks or red-teaming: about 5. They are MEXTRA, LeakAgent, Searching via Simulation, SOPE and the S&P forensics paper.
  - Position or theory: about 2–3. They are Shvartzshnaider & Duddu (ICML 2025 position track), the generative model of CI (NeurIPS 2026), and "Privacy Is Not Just Memorization" (position; venue not verified).
  - Source: the OpenReview searches above.
- The ICLR 2027 submission pool (under review in Nov 2026) contains at least 8 new benchmark-style submissions on agent privacy: AgentCIScope, PiSAs, MAPLEBench, CredLeakBench, CoSec, "From Local Leakage to Global Privacy Risk in Sequential MAS", "Do Not Assume Users Are Privacy-Aware", and PAUSE (withdrawn). It also contains at least 12 method submissions: PrivacyAlign, TAPER, task-graph CI, CINFA, MemSAGE, DualMem, span-level CI via probing, CI parameter disambiguation via uncertainty quantification, Ghost Tool Calls, PrivMeSA, VLM location steering, and Purpose IR (desk-rejected). — OpenReview search
- MuPPET, a multi-party CI benchmark, was **withdrawn** from ICLR 2027. — OpenReview search
- Near-duplicate benchmark axes exist: multi-agent or multi-user CI is covered by MAGPIE (ARR), PiSAs, MAPLEBench, PAC-Bench, Topology Matters, ConVerse ([arXiv 2511.05359](https://arxiv.org/pdf/2511.05359)) and "Got a Secret? LLM Agents Can't Keep It" ([arXiv 2605.27766](https://arxiv.org/pdf/2605.27766)).
- PiSAs reports that "no studied configuration achieves acceptable privacy". This kind of "everything leaks" headline is now standard. — [PiSAs arXiv](https://arxiv.org/html/2607.05318)
- An ICLR 2027 submission is titled "Challenges in Evaluating Contextual Integrity for Large Language Models", and ConCI ("A Controlled Counterfactual Benchmark for CI", ARR Oct 2026) exists. Both suggest the community now treats evaluation validity itself as the problem. — [OpenReview search](https://api2.openreview.net/notes/search?term=contextual%20integrity&type=terms&content=all&source=forum&limit=50)
- The data-centric survey says CI "provides the framing and early benchmarks provide measurement" but reliable norm-aware behaviour remains open, and it calls for a single **end-to-end, cross-surface benchmark**. That is an implicit critique of fragmented single-surface benchmarks. — [Survey](https://arxiv.org/html/2606.26627v1)

### Inferences
- Benchmark fatigue is real but specific. Yet another "LLM agents leak X% in setting Y" benchmark is saturated, especially for multi-agent or multi-user CI. A benchmark still gets accepted when it adds a new modality (speech, physical world, VLM), real-world grounding (law, court cases, clinical notes) or a methodological fix (controlled counterfactuals).
- The method space is filling quickly at ML venues. A new method needs a differentiator beyond "RL or DPO on synthetic CI data", because CI-RL, PrivAct, It Takes Two and PrivacyAlign already occupy that slot.

### Gaps
- These counts come from keyword search, not full proceedings, and are probably undercounts by 20–40%. That figure is my guess, not a measured number.
- I could not compute acceptance rates for privacy benchmarks versus methods, because decisions on rejected papers were not accessible.

---

## Q3. Recurring reviewer criticisms (OpenReview)

### Takeaway
I could not retrieve review text, because OpenReview blocked the requests. Indirect evidence (critique papers, how papers position themselves, withdrawals) consistently points to the same criticisms. Benchmarks use synthetic scenarios and LLM-generated profiles. CI is applied loosely, and results are prompt-sensitive. Evaluation relies on an LLM judge. The privacy–utility trade-off is missing. There are no real users or real norms. Probing results are shown to have no causal effect.

### Cited Findings
- The ICML 2025 position paper by Shvartzshnaider & Duddu argues that CI is "inadequately applied" to LLMs, which leads to "incorrect conclusions and flawed privacy-preserving designs". It flags **prompt sensitivity and positional bias** as experimental problems. Its v1 title was "Contextual Integrity Washing for Language Models". — [PMLR](https://proceedings.mlr.press/v267/shvartzshnaider25a.html), [arXiv](https://arxiv.org/html/2501.19173v2)
- PrivacyLens's authors criticize ConfAIde for "primarily employ[ing] probing questions" and covering "a single application". In other words, probing is not actions. — [search summary of PrivacyLens arXiv](https://arxiv.org/pdf/2409.00138v2)
- CI-Bench is explicitly "on Synthetic Data", and CIMemories uses synthetic user profiles. Synthetic data is the norm, which makes it the default attack surface for reviewers. — [ICLR virtual CIMemories](https://iclr.cc/virtual/2026/poster/10008868), OpenReview search
- PrivaCI-Bench's selling point is grounding in **real regulations and court cases**. That positioning answers the synthetic-data critique. — [search result summary](https://arxiv.org/html/2610.19158v1)
- CI-RL stresses that its gains transfer to **human-annotated** PrivacyLens *while preserving task performance*. That framing anticipates the "LLM-judge on synthetic data" and "no utility" criticisms. — [NeurIPS virtual](https://neurips.cc/virtual/2025/poster/117480)
- PrivacyPeek's subtitle, "Auditing What LLM-Based Agents Acquire, Not Just What They Say", criticizes output-only leakage metrics. — [arXiv 2606.00152](https://arxiv.org/pdf/2606.00152)
- "Reducing Logprob Without Causal Verification: Diagnosing SAE-Based PII Suppression" (ARR May 2026) criticizes mechanistic privacy papers for claiming suppression without causal evidence. — OpenReview search
- "PII Leakage via Verdict Rationale in LLM Evaluators" (InfPriv 2026) shows that LLM judges themselves leak. This is another reason to distrust LLM-judge pipelines. — OpenReview search
- The medical-LLM survey (EMNLP 2025 Findings) says "real-world audits are scarce". — [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.356.pdf)
- A 2026 COLM paper, "Autonomy Reshapes How Personalization Affects Privacy Concerns and Trust in LLM Agents", is one of the few user studies. That points to how rare real-user evidence is. — OpenReview search

### Inferences
- Likely reviewer checklist for privacy benchmarks: (1) synthetic or LLM-generated scenarios with no human validation of norms; (2) an LLM-as-judge leakage metric with no agreement with human judgments; (3) leakage reported without task utility, since refusing everything scores perfectly; (4) CI parameters such as sender, recipient, subject and transmission principle under-specified (the "CI washing" critique); (5) no mitigation baseline, or only a weak prompt-based one; (6) incremental over PrivacyLens or ConfAIde.
- Likely checklist for methods: training and testing on the same synthetic distribution; no adaptive attacker; utility measured on unrelated benchmarks rather than the same task; no comparison with system-level controls such as information-flow control or minimization.
- **These inferences are not verified against actual review text.**

### Gaps
- No verbatim OpenReview reviews were retrieved. A follow-up should open, for example, the CIMemories (ICLR 2026), "Operationalizing Data Minimization" (ICLR 2026), Safe-LLaVA (withdrawn ICLR 2026), and AgentCIScope / PiSAs (ICLR 2027) forums in a logged-in browser.

---

## Q4. Leading groups and recent directions; MIT-relevant work

### Takeaway
The CI-for-LLMs agenda is led by Mireshghallah (CMU / Meta FAIR) and collaborators (Tianshi Li, Northeastern), the Stanford Diyi Yang group (PrivacyLens), Microsoft Research with Shokri (CI-RL), Google and DeepMind (AirGapAgent, CI-Bench, operationalizing CI), and Meta (AgentDAM). Systems-security work on agent exfiltration is centered on the Tramèr group at ETH (AgentDojo, CaMeL). MIT's visible contribution is clinical memorization from the Ghassemi group and the Broad Institute. MIT has no visible agent-privacy line.

### Cited Findings
- **Mireshghallah (CMU / Meta FAIR):** ConfAIde (ICLR 2024); data minimization for prompting (ICLR 2026, with Zhou and Tianshi Li); "Position: Privacy Is Not Just Memorization!" (with Tianshi Li, Northeastern); a CAMLIS 2025 keynote, "What Does It Mean for Agentic AI to Preserve Privacy?", on new data sinks in agentic systems. — [arXiv 2510.01645](https://arxiv.org/pdf/2510.01645), [CAMLIS slides](https://static1.squarespace.com/static/59b5d23659cc681cdd75f9dc/t/6917382c6fdd41143e73bda8/1763129388365/CAMLIS_2025_Niloofar+Keynote+Slides.pdf)
- **Stanford (Diyi Yang group; Yijia Shao):** PrivacyLens (NeurIPS 2024 D&B). — [Stanford AI blog](https://ai.stanford.edu/blog/privacylens)
- **Microsoft Research and Shokri (NUS):** CI-RL (NeurIPS 2025), with Abdelnabi, Inan, Wutschitz, Kulkarni and Sim. — [NeurIPS](https://neurips.cc/virtual/2025/poster/117480), [MSR](https://www.microsoft.com/en-us/research/?p=1153106)
- **Google and DeepMind:** AirGapAgent (Bagdasarian et al., CCS 2024), CI-Bench, and Operationalizing CI (Ghalebikesabi et al. 2024). — [Survey](https://arxiv.org/html/2606.26627v1)
- **Meta:** AgentDAM (NeurIPS 2025 D&B). — [proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/file/c9826b9ea5e1b49b256329934a578d83-Paper-Datasets_and_Benchmarks_Track.pdf)
- **ETH (Tramèr) and Google:** AgentDojo (2024) and capability-based provable exfiltration blocking (Debenedetti et al. 2025, i.e. CaMeL), cited in the survey's guards section. — [Survey](https://arxiv.org/html/2606.26627v1)
- **CI theory critics:** Shvartzshnaider (York University) and Duddu (Waterloo) wrote the ICML 2025 position paper. — [PMLR](https://proceedings.mlr.press/v267/shvartzshnaider25a.html)
- **MIT:** Tonekaboni (Broad Institute's Eric and Wendy Schmidt Center) and Ghassemi (MIT EECS, IMES, Jameel Clinic, CSAIL Healthy ML) wrote "An Investigation of Memorization Risk in Healthcare Foundation Models" (NeurIPS 2025). They plan to involve clinicians, privacy experts and legal experts. — [MIT News](https://news.mit.edu/2026/mit-scientists-investigate-memorization-risk-clinical-ai-0105)
- The search found no MIT CSAIL or Media Lab paper on privacy in **agents** in 2025–2026. — [search results, MIT query]

### Inferences
- MIT-relevant positioning: the Ghassemi group owns clinical memorization and evaluation. A student at or near MIT could connect clinical privacy evaluation with agentic delegation, for example a clinician agent that consults remote models or tools. That combination appears only in unaccepted submissions (PrivMeSA) and in MEXTRA's toy clinician example.
- I could not confirm current directions for Carlini (Anthropic since 2025), Yejin Choi, or Tramèr's privacy-specific 2026 work from these sources.

### Gaps
- Not verified: the Carlini and Yejin Choi groups' 2025–26 agent-privacy outputs; the exact authors of CIMemories, MPCI-Bench, PrivAct and It Takes Two; MIT Media Lab work (for example on AI companions) that touches privacy.

---

## Q5. Emerging directions (late 2026) with little privacy work yet

### Takeaway
Persistent memory and self-evolving personal agents, multi-agent delegation and propagation, tool, skill and MCP ecosystems, on-device and local–remote split agents, and biomedical or clinical agents are all emerging. Only the first two already have crowded benchmark pools. Clinical and biomedical **agent** privacy and on-device delegation have almost no accepted A* papers.

### Cited Findings
- **Memory:** CIMemories (ICLR 2026) and MEXTRA (ACL 2025) are accepted. ICLR 2027 submissions include "Disclosure Begets Disclosure: A Self-Reinforcing Privacy Loop in LLM Agents with Persistent Memory", MemSAGE and DualMem. The survey lists "forgetting, revocation, rollback across memory/caches/indexes" as open. — OpenReview search; [Survey](https://arxiv.org/html/2606.26627v1)
- **Multi-agent delegation:** there are many benchmarks (see Q2). Task-graph CI ("Judging Before Propagation") and "From Local Leakage to Global Privacy Risk" are ICLR 2027 submissions. Composition into end-to-end guarantees is listed as open. — OpenReview search; [Survey](https://arxiv.org/html/2606.26627v1)
- **Tools, skills and MCP:** MCIP (EMNLP 2025), SOPE (ICML 2026), SkillXray (InfPriv 2026 workshop), PrivacySkills and Ghost Tool Calls (ICLR 2027 submissions), and ToolMinimize (preprint). The survey lists "vetting and scoping third-party plugins/skills/protocol servers" as open. — OpenReview search; [Survey](https://arxiv.org/html/2606.26627v1)
- **On-device / local–remote split:** PAPILLON (NAACL 2025), Minim (preprint), the S&P 2026 mobile local LLM forensics paper, and PrivMeSA (submission). — OpenReview search; [Minim](https://arxiv.org/html/2606.13949)
- **Mobile and GUI agents:** PriMobiBench and PrivacyFragBench (cross-app inference, ARR Oct 2026) are not yet accepted. — OpenReview search
- **Deep-research agents:** MosaicLeaks ("Privacy Risks in Querying-in-the-Open for Deep Research Agents", ARR Aug 2026) is not yet accepted. — OpenReview search
- **Biomedical / genomic:** GenoFA (privacy leakage of genomic LMs, an ICLR 2027 submission) and PrivMeSA (medical multi-agent, a submission). The clinical memorization papers (NeurIPS 2025, EMNLP 2026) are about models, not agents. — OpenReview search; [MIT News](https://news.mit.edu/2026/mit-scientists-investigate-memorization-risk-clinical-ai-0105)
- **The survey's open problems:** policy representation over multi-step workflows (purpose, recipient, consent); the unit of enforcement; composing protections, including DP budgets; minimization that preserves utility; monitoring intermediate channels (queries, tool arguments, memory writes, inter-agent messages); moving enforcement onto deterministic infrastructure; an end-to-end benchmark and a definition of compliance evidence. — [Survey](https://arxiv.org/html/2606.26627v1)
- **Practitioner signal:** memory persists across raw logs, embeddings and provider copies, which makes deletion hard. A child agent should receive only a subset of its parent's authority. EDPB draft guidance (2026) suggests user embeddings often fail the anonymisation test. These are blog and secondary sources, so treat them with low confidence. — [search summary: personal agents memory privacy](https://arxivsignals.io/papers/2611.26983)

### Inferences
- Defensible, less-crowded questions for a PhD student:
  - (1) Delegated privacy in clinical or biomedical agents: what a local clinical agent may reveal to remote LLMs, tools and other agents. The evaluation would use real clinical norms such as HIPAA minimum-necessary and clinician-annotated flows rather than synthetic profiles.
  - (2) Minimization with **measured task utility** and formal or composable guarantees across multi-step delegation, as opposed to another leakage-rate benchmark.
  - (3) Intermediate-channel monitoring (tool arguments, memory writes) with deterministic enforcement.
  - (4) Revocation and forgetting in persistent agent memory.
- To survive review, pair any benchmark with a method. Validate the LLM judge against humans (ideally domain experts). Report a privacy–utility frontier, and spell out CI parameters explicitly.

### Gaps
- I found no accepted A* paper on privacy in clinical **agents** (as opposed to models) in 2025–2026. This is a negative result from limited search and should be rechecked against the full EMNLP 2026 and NeurIPS 2026 proceedings and ML4H / CHIL 2026.
- The status of on-device agent privacy at MobiSys, MobiCom and USENIX Security 2026 was not checked.
