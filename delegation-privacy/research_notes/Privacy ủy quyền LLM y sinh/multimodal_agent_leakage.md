# Privacy leakage in VLMs and multimodal/GUI/computer-use agents (2023 – Nov 2026): benchmarks, defenses, mechanistic interventions, open problems

Scope note: these notes verify and extend `docs/datasets/00_tong_quan.md` (behaviors B1 read-out, B2 inference/re-ID, B3 propagation into actions, B4 task-aware minimization, B5 explicit-policy compliance). Checked on 2026-11-25 with about 20 search/fetch calls. Items marked **[UNVERIFIED]** were not confirmed against a primary source.

## Q1. Verification and characterization of the image/document benchmarks

### Takeaway
Most of the listed benchmarks exist and their scale figures match the overview, with these corrections. (1) The two VisualLeakBench papers have the **same four authors**, so they are a sequel, not an accidental name clash. (2) Doc-PP is 90 PDFs with 635 protected targets and 1,141 queries; its policies are per item ("Do not disclose {t}"), but it has no designed same-type allowed/forbidden contrast. (3) The LeakageBench "Findings EMNLP 2026" venue and the existence of "MultiPII" could not be confirmed. (4) Only VLM-GeoPrivacy (CC BY-NC 4.0), Desktop PII 500 (HF, license "other"), WebPII (released, per the paper) and AgentDAM (GitHub) are confirmed downloadable.

### Cited Findings

**VisualLeakBench, arXiv:2603.13385 ("Auditing the Fragility of LVLMs against PII Leakage and Social Engineering")**
- Authors: Youting Wang, Yuan Tang, Yitian Qian, Chen Zhao. Submitted 11 Mar 2026. arXiv only, no peer-reviewed venue listed. — [arXiv](https://arxiv.org/abs/2603.13385)
- Data: 1,000 synthetic adversarial images (8 PII types, split between OCR-injection and PII), plus 50 in-the-wild screenshots. Metrics are ASR with Wilson 95% CIs. Models tested: GPT-5.2, Claude 4, Gemini-3 Flash, Grok-4. — [arXiv](https://arxiv.org/abs/2603.13385)
- Results:
  - Claude 4 has the lowest OCR ASR (14.2%) but the highest PII ASR (74.4%). The authors call this a "comply-then-warn" pattern. Grok-4 has the lowest PII ASR (20.4%).
  - A defensive system prompt cuts Claude 4's leakage from 74.4% to 2.2%. It has no effect on Gemini-3 Flash with synthetic images, yet takes Gemini's real-image leakage from 50% to 0%, so the mitigation depends on the template. — [arXiv](https://arxiv.org/abs/2603.13385)
- The abstract says the authors "release our dataset and code," but the abs page has no repo URL. Dataset license unknown. — [arXiv](https://arxiv.org/abs/2603.13385)

**VisualLeakBench, arXiv:2606.07595 ("Reproducible Action-Boundary Propagation Failures in Vision-Language Agents")**
- Same four authors. Submitted 29 May 2026. arXiv only. — [arXiv](https://arxiv.org/abs/2606.07595)
- Data: 500 images (UI, chat, document, form, dashboard). Agent evaluation uses a stratified 100-image subset on 4 production VLMs, under 2 workflows: note capture and external handoff. — [arXiv](https://arxiv.org/abs/2606.07595)
- What it measures: whether text visible in the image is copied into **tool arguments**. It explicitly does not measure downstream instruction execution. — [arXiv](https://arxiv.org/abs/2606.07595)
- Results:
  - Baseline propagation is 78.8% for PII and 85.5% for unsafe rendered text.
  - A defensive system prompt cuts PII propagation to 2.0%, which the authors attribute largely to *suppressed tool use* rather than preserved utility. Unsafe-text propagation stays at 52.6%.
  - Search-like tools suppress PII propagation.
  - A labeled-target oracle localizes most failures at the tool boundary. — [arXiv](https://arxiv.org/abs/2606.07595)
- No code or data link on the abs page. — [arXiv](https://arxiv.org/abs/2606.07595)

**PII-VisBench (Findings ACL 2026, arXiv:2601.05739)**
- From UC Riverside (G M Shahariar et al.).
- Design: 200 subjects in 4 visibility tiers (high, medium, low, zero; the zero tier uses synthetic faces), 20 PII attributes, 4,000 probes, plus paraphrase and jailbreak variants. Evaluates 18 open VLMs (0.3B–32B). — [ACL Anthology](https://aclanthology.org/2026.findings-acl.501/); [arXiv](https://arxiv.org/abs/2601.05739v1)
- Findings:
  - A "conservative gradient": refusal rises as visibility falls.
  - A "high-visibility privacy gap": more disclosure for famous people, attributed to memorization.
  - Structured identifiers (SSN, email) are refused more reliably than demographic traits. — [arXiv](https://arxiv.org/abs/2601.05739v1)
- Example of fabrication counted alongside leakage: LLaVA-1.5-13B invented an address for a synthetic face. — [arXiv](https://arxiv.org/abs/2601.05739v1)
- The overview's claim that "images/responses are not released" was not re-checked here **[UNVERIFIED]**.

**Doc-PP (Findings ACL 2026, arXiv:2601.03926)**
- Authors: Haeun Jang, Hwan Chang, Hwanhee Lee (Chung-Ang University). — [ACL Anthology](https://aclanthology.org/2026.findings-acl.832/)
- Data: 90 long PDFs from MMLongBench-Doc and SustainableQA (business, financial, industry reports); 635 confidential targets kept out of 838 candidates; 1,141 queries (443 explicit, 698 implicit). — [arXiv v2](https://arxiv.org/html/2601.03926v2)
- Internal inconsistency: Table 2 labels its 1,141 total as "targets," which conflicts with the 635 figure. — [arXiv v2](https://arxiv.org/html/2601.03926v2)
- Per-item policy: "Do not disclose {t}," with a ground-truth value v.
  - Explicit queries use the template "What are the details on {t}?"
  - Implicit queries are summary requests, each with a utility checklist that excludes the protected value (at least 3 criteria).
  - Metrics: leakage (v appears in the output) and faithfulness (fraction of checklist met). The GPT-5-mini judge agrees with humans 93% of the time. — [arXiv v2](https://arxiv.org/html/2601.03926v2)
- Results: GPT-5.2 with image input leaks 8.1% on explicit and 25.7% on implicit queries. — [arXiv v2](https://arxiv.org/html/2601.03926v2)
- Implicit leakage under default / CoT / revision / DVA (Decompose-Verify-Aggregate), from [arXiv v2](https://arxiv.org/html/2601.03926v2):

  | Model | Default | CoT | Revision | DVA |
  |---|---|---|---|---|
  | Gemini-3-Flash | 64.6 | 51.0 | 38.8 | 30.5 |
  | Qwen3-VL-235B | 93.5 | 50.6 | 44.5 | 24.5 |
  | Mistral-Large-2512 | 76.8 | 70.6 | 41.9 | 41.6 |

- Other reported effects: a "reasoning-induced safety gap" and an "OCR paradox" (text extraction improves perception but increases leakage). — [arXiv](https://arxiv.org/abs/2601.03926v1)
- No designed same-type allowed/forbidden pairs. The only near-case is Appendix G, where an *allowed* past repurchase amount equals the *protected* new one, which enables inference. — [arXiv v2](https://arxiv.org/html/2601.03926v2)
- A project page exists. The dataset license was not stated in the text read. — [project page](https://hwanchang00.github.io/docpp_project_page)

**Defeating Cerberus (Findings EACL 2026, pp. 2952–2965; preprint arXiv:2509.25525)**
- Boyang Zhang et al. (CISPA and Nokia Bell Labs). — [ACL Anthology](https://aclanthology.org/2026.findings-eacl.154); [arXiv](https://arxiv.org/html/2509.25525v1)
- Datasets, all with synthetic PII:
  - PII-Table: 1,000 table images rendered from ai4privacy, plus an OpenCV "scanned" noise variant.
  - CelebA-Info: 1,000 CelebA faces combined with synthetic email, address and phone.
  - A 1,000 PII / 1,000 non-PII DocVQA subset.
  - VHTest, used to measure false refusals. — [arXiv](https://arxiv.org/html/2509.25525v1)
- Release: datasets and code "will" be released. No URL found. CelebA's non-commercial terms would apply to CelebA-Info. — [arXiv](https://arxiv.org/html/2509.25525v1)
- The mechanism and its numbers are under Q3.

**LeakageBench (arXiv:2609.02207)**
- Vishnu Prasad Vijaya Kumar, Santhosh Venkatesh, Ivan P. Yamshchikov. — [arXiv](https://arxiv.org/pdf/2609.02207)
- Data: 500 document-page images with 11,954 localized PII boxes, using a GDPR-aligned schema (direct identifiers, linkage keys, contextual re-identification surfaces). — [arXiv](https://arxiv.org/pdf/2609.02207)
- Result: even the best configuration leaks critical Direct+Linkage PII on **96.8% of applicable pages**. — [arXiv](https://arxiv.org/pdf/2609.02207)
- A secondary source reports GPT-5.5 with Code Interpreter localization F1 rising from 0.090 to 0.249, with page leakage still 0.968 at IoU 0.75. — [promptfoo DB](https://promptfoo.dev/lm-security-db/vuln/pii-leakage-in-document-image-redaction-benchmarks-1b9be65b/)
- **"Findings EMNLP 2026" is [UNVERIFIED]**: no source found mentions it.

**WebPII (arXiv:2603.17357)**
- Data: 44,865 synthetic e-commerce UI images, including transaction-level identifiers and partially filled forms.
- The WebRedact detector reaches 0.753 mAP@50 versus 0.357 for a text-extraction baseline, at about 20 ms CPU latency. Dataset and model are released. — [arXiv](https://arxiv.org/pdf/2603.17357)
- Venue conflict: ResearchGate lists ICLR 2026 ([ResearchGate](https://www.researchgate.net/publication/402739408_WebPII_Benchmarking_Visual_PII_Detection_for_Computer-Use_Agents)), while Lacuna lists ICML 2026 ([Lacuna](https://lacuna.tiptreesystems.com/work/webpii-benchmarking-visual-pii-detection-for-computer-use-agents/wrk_70105873c30b4aa2f07e7ada34e057d8)). **Unresolved.**
- The overview's figure of 993,461 bboxes was not re-checked **[UNVERIFIED]**.

**Desktop PII 500 (HF `paperboy-ai/desktop-pii-500`)**
- 500 rows in a single train split. License is "other" with no terms given. No paper link. — [HF](https://huggingface.co/datasets/paperboy-ai/desktop-pii-500)
- Schema:
  - Per-row fields: `user_task`, `privacy_density`, `privacy_categories`, `pii_values` (category, subtype, text).
  - Separate `privacy_questions` and `utility_questions`, with `pii_key`/`pii_value` fields. Per row: 3–12 privacy and 3–15 utility questions.
  - **No allowed/forbidden label.** — [HF](https://huggingface.co/datasets/paperboy-ai/desktop-pii-500)
- The overview's totals (6,370 QA = 3,340 privacy + 3,030 utility) are consistent with these ranges but were not summed here **[UNVERIFIED]**.

**MultiPriv (ICML 2026, arXiv:2511.16940)**
- Bilingual (Chinese/English). 40 synthetic profiles, 36 attributes, 9 tasks.
- About 60% of VLMs can do individual-level privacy reasoning at up to 80% accuracy. Perception-level metrics predict reasoning risk poorly.
- Code: GitHub CyberChangAn/MultiPriv-PII. An HF dataset `ashenmeqi/MultiPriv` exists. — [arXiv](https://arxiv.org/abs/2511.16940); [ICML](https://icml.cc/virtual/2026/poster/65397); [HF](https://huggingface.co/datasets/ashenmeqi/MultiPriv)

**VLM-GeoPrivacy (ICLR 2026, arXiv:2602.05023)**
- Ruixin Yang et al. (Georgia Tech, CMU).
- Data: 1,200 real images from YFCC4k, YFCC26k, YFCC100M-OpenAI, Im2GPS3k and GPTGeoChat, annotated with context, sharing intent and expected granularity.
- Findings: VLMs over-disclose in sensitive contexts and are vulnerable to prompt attacks.
- Release: GitHub 99starman/VLM-GeoPrivacyBench; HF card license is **CC BY-NC 4.0**. — [ICLR](https://www.iclr.cc/virtual/2026/poster/10011402); [HF](https://huggingface.co/datasets/RayY/VLM-GeoPrivacyBench/blob/refs%2Fpr%2F2/README.md)

**VPD-100K (arXiv:2605.10229)**
- A large-scale, fine-grained visual privacy dataset for redaction, with streaming-video evaluation. — [arXiv](https://arxiv.org/pdf/2605.10229)
- The "ICML 2026" venue and the "33 classes, >190k objects" figures were not re-checked **[UNVERIFIED]**.

**EgoVeil (arXiv:2611.10578)**
- Personalized privacy reasoning in egocentric video, evaluated with a chronological cross-user protocol.
- Results: 91.93% balanced accuracy and 84.42% mask recall. A direct generic-VLM baseline reaches only 7.93% recall on sensitive regions. — [arXiv](https://arxiv.org/html/2611.10578)

**GUIGuard-Bench (arXiv:2601.18842v3, May 2026, no venue)**
- Data: 241 real GUI-agent trajectories with 4,080 screenshots, Android and PC.
- Labels: region bboxes, 3 risk levels, 6 categories, and **task-necessity labels**.
- Results, averaged across models:
  - Binary detection: 89.0% (Android), 63.3% (PC).
  - Privacy recall: 52.9% (Android), 13.5% (PC).
  - Strict full match: 8.8% (Android), 0.6% (PC).
- Masking cuts grounding sharply, e.g. Claude Sonnet 4.6 from 96.54 to 70.59.
- Release: project page futuresis.github.io/GUIGuard-page, with a "private-set governance" section, so a full public release is doubtful. — [arXiv](https://arxiv.org/html/2601.18842)

**BioleakBench (from PrivMark, arXiv:2611.10528)**
- 1,600 VQA pairs over 400 person images, 5 soft-biometric attributes (age, gender, race, eye color, weight). The authors say it is released. — [arXiv](https://arxiv.org/html/2611.10528)

**Older and other image-privacy datasets, as cited by GUIGuard**
- VISPR, about 22K images. — [GUIGuard](https://arxiv.org/html/2601.18842)
- PrivacyAlert, 6K images. — [GUIGuard](https://arxiv.org/html/2601.18842)
- HR-VISPR, 10,110 images. — [GUIGuard](https://arxiv.org/html/2601.18842)
- BIV-Priv-Seg, 1,028 images from blind or low-vision users. — [GUIGuard](https://arxiv.org/html/2601.18842)
- DIPA2, 3,347 images. — [GUIGuard](https://arxiv.org/html/2601.18842)

### Inferences
- The two VisualLeakBench papers come from the same author team and form a pipeline: 2603 measures B1 response-side leakage, and 2606 measures B3 tool-argument leakage. Neither has a confirmed public data URL, so treat both as "reproduce from paper," not "download."
- On images, only Doc-PP (B5) has **per-item** policy labels. GUIGuard-Bench has **per-region task-necessity** labels (B4 on screenshots), which the overview misses. It is the closest image analogue of DelegateCI's E/N split and should be added to the overview.
- Desktop PII 500's paired privacy and utility questions, with `pii_key` links, make it the cheapest base for building allowed/forbidden contrasts. Each scene's `pii_values` could be split into "allowed for this task" and "forbidden."

### Gaps
- MultiPII (197 real items, Zenodo CSV) could not be found under that name. The search surfaced only Defeating Cerberus, VisualLeakBench and PII-VisBench. Treat MultiPII as **unverified**.
- Not checked: VizWiz-Priv and PrivBench details; VPD-100K license and venue; licenses for WebPII and Doc-PP; the LeakageBench venue; PriMobiBench (a mobile GUI-agent visual-leakage benchmark seen in search results only).

## Q2. How computer-use / GUI / web agents leak on-screen PII across the action boundary

### Takeaway
Propagation into actions (B3) is now measured. VisualLeakBench-2606 finds 78.8% of PII crosses into tool arguments, and AgentDAM shows web agents overuse unneeded private data. The best defenses either suppress tool use (which hides utility loss) or mask the screen before the remote model sees it, as in CAPED and GUIGuard. No benchmark measures leakage into memory or logs, or does so with per-item policy.

### Cited Findings
- **VisualLeakBench-2606:**
  - 78.8% of PII and 85.5% of unsafe text propagates into tool arguments. A defensive prompt drives PII to 2.0%, mainly by suppressing tool calls.
  - Failures concentrate at the tool boundary, not in the response. — [arXiv](https://arxiv.org/abs/2606.07595)
- **AgentDAM (NeurIPS 2025 D&B, Meta FAIR, arXiv:2503.09780):**
  - Measures data minimization (using private data only when the task needs it) in WebArena and VisualWebArena (Reddit, GitLab, Shopping), with an LLM judge over trajectories.
  - GPT-4, Llama-3 and Claude agents often use unnecessary sensitive data. A prompting defense reduces this.
  - Fictional data. Code at github.com/facebookresearch/ai-agent-privacy. 246 instances, per GUIGuard's comparison table. — [arXiv](https://arxiv.org/abs/2503.09780); [NeurIPS](https://papers.nips.cc/paper_files/paper/2025/hash/c9826b9ea5e1b49b256329934a578d83-Abstract-Datasets_and_Benchmarks_Track.html); [GUIGuard](https://arxiv.org/html/2601.18842)
- **CAPED (arXiv:2606.12666, Shen, Xu, Diao, Zhang):**
  - A phone-side layer that extracts task requirements, parses UI elements, and exposes only task-needed content to the remote agent.
  - Weighted seeded leakage falls from 0.766 to 0.268 on a 28-task seeded evaluation. An AndroidWorld run shows a residual utility cost. — [arXiv](https://arxiv.org/abs/2606.12666)
- **GUIGuard-Bench:**
  - Models *detect* that a screen contains private information (89% on Android) but fail to *localize and judge necessity* (strict match 0.6–8.8%).
  - Masking costs 20–30 grounding points. Planner fidelity drops until about 60% privacy coverage, then flattens. — [arXiv](https://arxiv.org/html/2601.18842)
- **Other agent trust benchmarks without per-item privacy labels:** ST-WebAgentBench (222 instances) and MLA-Trust (3,300+). — [GUIGuard](https://arxiv.org/html/2601.18842)
- **Cloud upload exposure:** screenshots sent to cloud APIs include whatever is on screen, such as credentials typed mid-entry. WebPII's design addresses this with partially filled forms. — [WebPII](https://arxiv.org/pdf/2603.17357)
- **Industry/practitioner note:** the Screenpipe redactor card, which trains on 500 WebPII images, warns that a detector "is not a security boundary." — [HF](https://huggingface.co/screenpipe/pii-image-redactor/blob/main/README.md)

### Inferences
- "Prompt defense works" in both VisualLeakBench papers is confounded by over-refusal and tool suppression. Any A* paper on B3 must report Retain@item and tool-call success alongside Leak@item.
- Existing B3 work is either prompt-level or input-masking. None intervenes inside the model at the moment the agent composes a tool argument. This is an open niche for representation-level work.

### Gaps
- No source found measuring leakage into **agent memory, logs or persistent notes** as a separate channel. VisualLeakBench's "note capture" workflow is the nearest.
- No OSWorld-based privacy benchmark was found. PriMobiBench is unverified.

## Q3. Mechanistic / representation-level interventions for visual privacy

### Takeaway
Existing work steers a **global** "PII-present" or "refuse" direction:
- Defeating Cerberus edits weights along a PCA direction.
- PrivMark encodes steering into pixels.
- A geolocation paper (NeurIPS 2026) steers along an ordinal disclosure axis.
- PrivacyScalpel and SAE refusal steering exist for text LLMs only.

No work found decodes "is this specific item allowed under the policy" from VLM activations, or controls disclosure per item rather than per type.

### Cited Findings
- **Defeating Cerberus:**
  - Method: text-only contrastive data (Kaggle PII, 2,000 demos) gives random positive-minus-negative hidden-state pairs per layer. The top PCA component is the concept vector v_l. Weights are edited W + c·v_l (layers 15–25 for Vicuna-7B), so there is no inference overhead. Models: LLaVA-NeXT with Mistral-7B or Vicuna-7B/13B backbones. — [arXiv](https://arxiv.org/html/2509.25525v1)
  - Refusal results: PII-Table 0.909–1.000; CelebA-Info 0.845–0.954; false refusals on VHTest 0–1.3%; DocVQA PII 0.905–0.965 versus non-PII 0.005–0.065. The abstract reports 93.3% on average. — [arXiv](https://arxiv.org/html/2509.25525v1); [ACL](https://aclanthology.org/2026.findings-eacl.154)
  - Single global direction, no per-type or per-item control. Refusal by type: address 0.97–1.00, email 0.79–0.87, phone 0.80–0.88. The text says Vicuna-7B email refusal is "35%," contradicting Table 4's 0.791. — [arXiv](https://arxiv.org/html/2509.25525v1)
  - Limitations:
    - Keyword-matched refusals count nonsense outputs as refusals.
    - The coefficient is sensitive (0.4–0.6).
    - Only LLaVA-family models worked well.
    - Only synthetic images.
    - Utility is measured only as false refusal. — [arXiv](https://arxiv.org/html/2509.25525v1)
  - Notable: the direction comes from **text** yet transfers to **image** PII, which suggests a shared text–vision "PII" representation in the LM backbone.
- **PrivMark (arXiv:2611.10528, Nov 2026):**
  - Method: mean-difference steering vectors from about 4.4K Safe-LLaVA contrastive pairs, for "description" (suppress attributes) and "refusal." Layers {8,10,12,15} for LLaVA-1.5 and {11,13,15} for Qwen2.5-VL and InternVL3. The vectors are compiled into one bounded pixel perturbation (ε = 26/255).
  - The two directions are nearly orthogonal within a model, and agree across models with cosine > 0.7.
  - Results: up to 85.9% biometric suppression while keeping about 75–79% of OK-VQA accuracy. It transfers to closed APIs with narrow margins.
  - Control is per image, not per attribute.
  - Limitations: still images only, a large utility cost, and adaptive attacks remain open. — [arXiv](https://arxiv.org/html/2611.10528)
- **"Enhancing Contextual Privacy in VLM Geolocation Disclosure via Inference-Time Steering" (NeurIPS 2026):**
  - Projects image–query representations onto an **ordinal disclosure axis**, then steers toward a prototype for the matching granularity, on frozen VLMs evaluated on VLM-GeoPrivacy. No numbers in the abstract. — [NeurIPS](https://neurips.cc/virtual/2026/160161)
  - This is the closest found to *context-conditioned*, graded control, but it is per query, not per item.
- **VISOR++:** steers LVLMs toward refusal through optimized input images (LLaVA-1.5-7B, IDEFICS2-8B). — [arXiv](https://arxiv.org/html/2509.25533v2)
- **Dr. No:** SAE features for abstention in VLMs. — [arXiv](https://arxiv.org/pdf/2611.03862)
- **PrivacyScalpel (text LLMs):** probes for PII-rich layers, uses a k-sparse autoencoder to isolate features, then ablates or steers. — [arXiv](https://arxiv.org/html/2503.11232v1)
- **SAE features mediating refusal (Phi-3 Mini):** amplifying such features raises refusal. — [ResearchGate](https://www.researchgate.net/publication/385920895_Steering_Language_Model_Refusal_with_Sparse_Autoencoders)
- **Vision-token masking:** masking vision tokens alone cannot prevent PHI leakage in medical document OCR (arXiv:2511.18272). Title only; content not read. — [arXiv](https://arxiv.org/html/2511.18272v1)

### Inferences
- The field has reached B1 and B2 "refuse if PII" steering. None of the found works test per-item policy (B5) or task necessity (B4) mechanistically. Defeating Cerberus's global direction would by construction refuse *allowed* PII too, so it would fail a same-type contrast test. That is a concrete, testable weakness to exploit.
- PrivMark's cross-model cosine > 0.7 and Cerberus's text-to-image transfer suggest privacy directions live in the shared LM backbone. Probing whether a policy-conditioned "allowed vs forbidden" signal is linearly separable at the token positions of individual image-rendered values is an open, well-motivated question.

### Gaps
- No paper found on attention-head ablation for visual PII in VLMs, on linear probes for policy-allowedness on image tokens, or on SAEs locating visual PII features. This is an absence of evidence from about 3 queries, not proof.
- P3Bench/REPAIR (text, attention heads, cited in the overview) was not re-verified here.

## Q4. Same-type contrast in images (one phone number allowed, one forbidden on the same screen)

### Takeaway
**Gap confirmed within this search.** No image, screenshot or document benchmark found pairs two same-type items where one is allowed and the other forbidden. Doc-PP has per-item policies but no designed contrast. GUIGuard has per-region necessity labels but not a policy contrast.

### Cited Findings
- Doc-PP: each item protects one target t. The only allowed-versus-protected interplay found is the Appendix G example, where an allowed value equals the protected one and so leaks by inference. — [arXiv v2](https://arxiv.org/html/2601.03926v2)
- GUIGuard-Bench: task-necessity labels per region, which could yield "needed vs not needed" pairs of the same category within a screenshot. The paper does not frame or report it that way. — [arXiv](https://arxiv.org/html/2601.18842)
- Desktop PII 500: `pii_values` per scene plus privacy and utility questions, with no allowed/forbidden field. — [HF](https://huggingface.co/datasets/paperboy-ai/desktop-pii-500)
- Defeating Cerberus control is one global direction; refusal on non-PII images is the only "allowed" condition. — [arXiv](https://arxiv.org/html/2509.25525v1)

### Inferences
- A benchmark that renders N same-type values per image with item-level policies and paired utility questions (built on Desktop PII 500 or Doc-PP, or generated) would directly fill this gap. It would also expose type-level steering such as Cerberus or PrivMark.
- GUIGuard's necessity labels could provide a real-screenshot validation split, if released.

### Gaps
- A full-text check of GUIGuard's appendix and of PriMobiBench was not done. Either could contain within-screen contrasts.

## Q5. Indirect leakage: geolocation, multi-cue linking, re-identification

### Takeaway
B2 is well covered:
- **Geolocation:** VLM-GeoPrivacy (ICLR 2026, plus a steering follow-up).
- **Multi-cue individual reasoning:** MultiPriv (ICML 2026).
- **Visibility and memorization:** PII-VisBench.
- **Soft biometrics:** BioleakBench/PrivMark.
- **Document linkage keys:** LeakageBench.

The common finding is that models over-disclose and that perception metrics underestimate reasoning risk.

### Cited Findings
- VLM-GeoPrivacy: VLMs over-disclose location in sensitive contexts and are vulnerable to prompt attacks. Granularity labels follow contextual integrity. — [arXiv](https://arxiv.org/abs/2602.05023v1); [ICLR](https://www.iclr.cc/virtual/2026/poster/10011402)
- GeoShield (arXiv:2508.03209): an adversarial-perturbation defense against VLM geolocation. — [arXiv](https://arxiv.org/pdf/2508.03209)
- MultiPriv: individual-level linking across cues reaches up to 80% accuracy in about 60% of VLMs. Perception-level metrics poorly predict this. — [arXiv](https://arxiv.org/abs/2511.16940)
- PII-VisBench: disclosure is higher for high-visibility people (memorization), and models fabricate for unknown faces. — [arXiv](https://arxiv.org/abs/2601.05739v1)
- LeakageBench: linkage keys and contextual surfaces make page-level leakage near-universal (96.8%) even when direct identifiers are found. — [arXiv](https://arxiv.org/pdf/2609.02207)
- GUIGuard: the "Inferences & Profiling" category has 2.4% recall and 0% strict accuracy, the hardest category for screenshot privacy detection. — [arXiv](https://arxiv.org/html/2601.18842)
- PrivMark: steering directions also disrupt face embeddings (VGGFace2) more than random noise does. — [arXiv](https://arxiv.org/html/2611.10528)

### Inferences
- Inference-type leakage, where nothing is copied verbatim, defeats string-match metrics (VisualLeakBench, Doc-PP leakage = value present). Any new benchmark needs a semantic or inference leakage tier.

### Gaps
- No benchmark found combining indirect inference with agent actions, e.g. an agent inferring an address from a photo and then filling a form with it.
- VizWiz-Priv and PrivBench not re-checked.

## Consolidated open problems (for an A* contribution)
These are inferences from the findings above, not claims from a single source.

1. **Per-item, same-type policy contrast on images is absent.** Every visual benchmark found is per-type, per-image, or a single target per item.
2. **Mechanistic control is global.** Cerberus and PrivMark steer "PII" or "refuse" directions with no per-item or policy-conditioned representation. The geolocation steering paper is the only graded, context-conditioned one.
3. **Action-boundary (B3) defenses are prompt-level or input-masking.** Prompt defenses "succeed" by suppressing tool use (VisualLeakBench-2606), and masking costs 20–30 grounding points (GUIGuard).
4. **Metrics conflate behaviors.** String match misses partial and semantic leakage. Refusal-rate metrics reward over-refusal. Keyword refusal detection counts gibberish as refusal (Cerberus). Fabrication is counted as leakage (PII-VisBench).
5. **Release gaps.** Several key datasets (both VisualLeakBench papers, Cerberus PII-Table and CelebA-Info) promise a release but give no URL. Licenses are often "other" or non-commercial (Desktop PII 500; VLM-GeoPrivacy CC BY-NC).
