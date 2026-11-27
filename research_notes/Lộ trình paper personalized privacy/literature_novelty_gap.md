# Literature map and novelty gap: personalized and contextual privacy for LLM agents (2024 to Nov 2026), for PolicyCI (EMNLP 2027)

Date: 2026-11-27. "Verified" means I opened the arXiv abstract or HTML page, or the ACL Anthology / NeurIPS / ICLR page, in this session. Items from search snippets or from memory are marked as such. Most abstract-page fetches did not show full-text details such as dataset size or release status; those are listed under Gaps.

## Q1. Personalized / user-specific privacy preferences for LLMs and agents

### Takeaway
At least four lines already put user-specific preferences into the loop:
- per-user natural-language privacy statements (Groschupp et al.; Ramírez et al. PEEP);
- per-user prior decisions (ARIEL; PrivacySIM);
- shared field-list policies (P3Bench);
- consent-gated memory (SP-Mem).

None of them combines (a) per-user, rule-structured NL policies with controlled explicitness, (b) recipient exceptions and consent grants that override context norms, (c) held-out splits by cell, field, scenario and phrasing, and (d) trace leakage. The two highest scooping risks are Groschupp et al. 2025 (real user NL statements) and Ramírez et al. 2026 + Puerto et al. 2026 (NL privacy profiles plus reasoning-trace control).

### Cited Findings

**ARIEL: "Personalizing Agent Privacy Decisions via Logical Entailment"** (Flemings, Yi, Suciu, Fawaz, Annavaram, Gruteser; arXiv 2512.05065, v1 4 Dec 2025, v3 16 Mar 2026; cs.CR)
- Title and ID verified. [arXiv](https://arxiv.org/abs/2512.05065)
- Venue: PoPETs 2026 is NOT confirmed. The abstract page lists no venue, and the HTML header has a placeholder "Volume: YYYYXDOI". [arXiv HTML](https://arxiv.org/html/2512.05065)
- Method: ARIEL combines an LLM with rule-based logic. It checks whether a user's *prior decision* logically entails the decision on a new request, and escalates to the user when no entailment holds. It reduces F1 error by 40.6% versus ICL reasoning. [arXiv](https://arxiv.org/abs/2512.05065); [search snippet of PDF](https://arxiv.org/pdf/2512.05065)
- Data: no new human study; ground truth comes from existing surveys.
  - SPA smart-home assistant dataset (Abdi et al. 2021): 500 users sampled, 60 prior + 10 incoming each, 5,000 incoming requests.
  - Education dataset (Shvartzshnaider et al. 2016): 302 users, 3,020 incoming requests.
  - [arXiv HTML](https://arxiv.org/html/2512.05065)
- Preferences are represented as prior request–judgment pairs, not NL policies. A user-specified-rules baseline (after Groschupp et al. 2025) is mentioned, but the main experiments use prior judgments. [arXiv HTML](https://arxiv.org/html/2512.05065)
- Splits are within-user (prior vs incoming). There are no held-out data-type or context splits; the number of prior decisions is ablated. [arXiv HTML](https://arxiv.org/html/2512.05065)
- Reasoning traces get only qualitative error analysis (20 errors per method); there is no leakage measurement. Code release was not stated in the portion read. [arXiv HTML](https://arxiv.org/html/2512.05065)
- ARIEL cites further related work on personalized access control and user privacy preferences: Groschupp et al. 2025, Wu et al. 2025, Cheng et al. 2024, Guo et al. 2025a/b, Tran et al. 2025, Zhang et al. 2025a/b, Zufferey et al. 2025. [arXiv HTML](https://arxiv.org/html/2512.05065)

**P3Bench / REPAIR: "Personalized Privacy Control in LLMs via Attention Head Intervention"** (Kim, Yang, Jung; arXiv 2608.21209, 21 Aug 2026; comments say EMNLP 2026)
- Verified. [arXiv](https://arxiv.org/abs/2608.21209)
- Prompt-based policies are often ignored: policy-ignorance ratio about 51% for Qwen2.5-7B and about 74% for Gemma3-4B. REPAIR is an inference-time attention-head intervention. [arXiv](https://arxiv.org/abs/2608.21209)
- Four shared policies: Privacy-Max (name only), Contact-Open, Health-Open, Preference-Open. [arXiv HTML](https://arxiv.org/html/2608.21209)
- Data: built on AirGapAgent-R with 17 profiles; 3,536 test instances per policy (969 utility, 2,567 refusal) and 624 training instances per policy. The reported totals (8,112 train / 45,968 test) do not match the per-policy numbers. [arXiv HTML](https://arxiv.org/html/2608.21209)
- No data or code release statement was found. [arXiv HTML](https://arxiv.org/html/2608.21209)
- Its Limitations section explicitly names our gap: the benchmark "does not fully capture unstructured personal disclosures"; "privacy preferences are often expressed through open-ended disclosures"; and "Extending personalized privacy control to such unstructured scenarios remains an important direction for future work." [arXiv HTML](https://arxiv.org/html/2608.21209)
- Its related work cites no prior personalized-privacy work, so it misses Groschupp, Ramírez and ARIEL. [arXiv HTML](https://arxiv.org/html/2608.21209)

**HUSH-Bench: "Measuring Memory-Use Boundaries for Sensitive History in Conversational Agents"** (Xu, Yang, Hu, An; arXiv 2606.06055, v1 4 Jun 2026, v2 3 Aug 2026; preprint)
- Verified. [arXiv](https://arxiv.org/abs/2606.06055)
- Setup: 2,400 benign prompts, each paired with a history holding one marked sensitive disclosure, plus matched no-memory references. Metric: Unsolicited History Integration Score (UIS, 0–100).
- Policy: one fixed, conservative policy ("use sensitive history only when the current turn supplies a reason"). It is not per-user.
- Results across four models: memory access raises UIS to 8.9–26.6 for one model and 51.3–83.0 for the other three. Retrieval exposes the marked disclosure in 23.0–30.3% of cases. An explicit invitation raises uptake by 27–41 points. [arXiv](https://arxiv.org/abs/2606.06055)

**"Privacy in Personalized AI Is a System Property, Not Just a Model Property"** (Salha-Galvan, Xu; arXiv 2609.38289, 29 Sep 2026; NeurIPS 2026 Workshop on Privacy in the Era of Large Opaque Models)
- Position paper with no benchmark or data. [arXiv](https://arxiv.org/abs/2609.38289)
- It names four risk channels and four evaluation requirements: interaction trajectories, internal information flows, indirect leakage, and the privacy–utility trade-off. [arXiv](https://arxiv.org/abs/2609.38289)

**PrivAct: "Internalizing Contextual Privacy Preservation via Multi-Agent Preference Training"** (Cheng, Ye, Li, Sun, Chen; arXiv 2602.13840, v1 14 Feb 2026, v2 17 Aug 2026; comments: accepted to ICML 2026)
- Training method, not a benchmark. It embeds privacy preferences into each agent in a multi-agent framework. [arXiv](https://arxiv.org/abs/2602.13840)
- Reports leakage reduction of up to 12.32%, plus claimed zero-shot generalization across multi-agent topologies. Code is on GitHub. [arXiv](https://arxiv.org/abs/2602.13840)
- "Preference" here means preference-optimization training toward CI norms, not per-user NL policies (inferred from the abstract; full text not read).

**PrivacyAlign: "Contextual Privacy Alignment for LLM Agents"** (Tamber, Puri, Brunet, Taslakian, Lin, Gella; arXiv 2606.21710, 19 Jun 2026; preprint)
- Data: 1,350 samples with 3,516 human annotations from 599 annotators, in scenarios where current LLMs leak. [arXiv](https://arxiv.org/abs/2606.21710)
- LLM judges are conditioned on human annotations and explanations. Annotation-conditioned reward modelling is used for RL. [arXiv](https://arxiv.org/abs/2606.21710)
- A search snippet says it reports gains on the external benchmarks PrivacyLens and CIMemories. [search result](https://arxiv.org/html/2606.21710v1)
- Labels are human population norms, not per-user policies.

**Groschupp, Lain, Dhar, Lazier, Čapkun, "Can LLMs Make (Personalized) Access Control Decisions?"** (arXiv 2511.20284, 25 Nov 2025; cs.CR; venue not stated) — HIGH RELEVANCE
- Data: a Prolific study with 307 US/UK participants. Each wrote a *natural-language privacy statement*, then made 14,682 allow/deny decisions on smartphone app-permission requests across 111 tasks (84 without a scenario, 27 with one). [arXiv HTML](https://arxiv.org/html/2511.20284v1)
- Method: in-context only. Generic models: GPT-4o, GPT-4.1, GPT-5, Mistral Medium 3, Grok 3, DeepSeek-V3. Personalized versions: GPT-4o and Mistral. [arXiv HTML](https://arxiv.org/html/2511.20284v1)
- Results:
  - Generic LLMs agree with the majority vote on 75–89% of tasks.
  - Personalization adds only about +2–5% agreement, with large per-user variance.
  - For Mistral, security violations on sensitive tasks rose from 15% to 24%: "adhering to those preferences can also violate some security best practices."
  - Longer statements correlate weakly with agreement (r = 0.183).
  - [arXiv HTML](https://arxiv.org/html/2511.20284v1)
- Data release not mentioned. There is no trace-leakage analysis. [arXiv HTML](https://arxiv.org/html/2511.20284v1)

**Ramírez, Birch, Titov, "Controlling What You Share: Assessing Language Model Adherence to Privacy Preferences"** (arXiv 2507.05391; Findings of ACL 2026, pp. 40024–40049) — HIGH RELEVANCE
- Introduces "privacy profiles": "simple natural language instructions that say what should and should not be revealed." A local model rewrites queries before they go to an untrusted LLM. [arXiv](https://arxiv.org/abs/2507.05391); [ACL Anthology](https://aclanthology.org/2026.findings-acl.1990/)
- PEEP dataset: per a search snippet, about 15,282 real WildChat queries, each paired with a *synthetic* profile; multilingual. [search summary of arXiv PDF](https://arxiv.org/html/2507.05391v2)
- Findings: 3B–8B models follow profiles only partly. Attributes that seem contextually appropriate to share are the hardest, which is a profile-vs-norm conflict much like our Policy-Refusal state. [arXiv](https://arxiv.org/abs/2507.05391)

**SP-Mem: "What to Remember, What to Reveal: Privacy-Aware Memory for Conversational Agents"** (Wang, Si, Xu, Xu; arXiv 2608.16551, 17 Aug 2026; preprint)
- Memory architecture plus benchmark. Exact private values are retrieved selectively by task need and *user consent*. Code and data: github.com/Jensassss/SP-Mem. [arXiv](https://arxiv.org/abs/2608.16551)
- A search snippet says it flags finer-grained user-specific preferences as future work. [search result](https://arxiv.org/html/2608.16551)

**PrivacySIM: "Evaluating LLM Simulation of User Privacy Behavior"** (Flemings, Annavaram; arXiv 2605.12147, May 2026; NeurIPS 2026 poster) — details from search snippets only
- Ground truth: 1,000 real users from five user studies. Nine LLMs, conditioned on personas. Best accuracy 40.4%. Stated attitudes are a weak predictor of behavior. Data and code released. [NeurIPS](https://neurips.cc/virtual/2026/poster/139476); [arXiv PDF](https://arxiv.org/pdf/2605.12147)

**Related work seen in search results only (not opened):**
- "Towards Aligning Personalized Conversational Recommendation Agents with Users' Privacy Preferences" (arXiv 2508.07672). [link](https://arxiv.org/pdf/2508.07672)
- "PrivacyReasoner: Can LLM Emulate a Human-like Privacy Mind?" (arXiv 2601.09152). [link](https://arxiv.org/pdf/2601.09152)
- "Inferring Hidden User Models from the Behavior of Personalized LLM Agents" (arXiv 2609.03815). [link](https://arxiv.org/pdf/2609.03815)

### Inferences
- The claim "no one uses per-user NL policies" is FALSE and must not appear in the paper: both Groschupp et al. (real users' statements) and Ramírez et al. (PEEP, synthetic profiles) do this. P3Bench's related work omits both, and we must not repeat that omission.
- What still differs from prior work:
  1. Groschupp uses free-form statements with no structured gold spec, so the error source cannot be attributed (did the model misread the policy, or were the user's statement and decisions inconsistent?).
  2. Their domain is app permissions, not agent-to-third-party disclosure with recipients.
  3. Neither paper controls explicitness or rule type.
  4. Neither paper composes the policy with context norms using defined semantics (restrict vs grant).
  5. Neither paper tests generalization to held-out field, scenario or phrasing.
- ARIEL and PrivacySIM represent personalization as decisions or personas, which makes them complementary. ARIEL's entailment checker is a natural baseline for our grant/exception rules.

### Gaps
- PoPETs 2026 venue for ARIEL is unverified. Groschupp et al.'s venue is unverified.
- Not verified: HUSH-Bench human annotation and release; PrivAct data and benchmarks; PrivacyAlign release license and held-out details; PEEP exact size and annotation (from search snippet).
- I did not check whether Groschupp et al. release their 307 statements. If they do, that is a candidate real-user seed for our L2 implicit level.

## Q2. Contextual-integrity benchmarks for agents: what they measure, scale, label source

### Takeaway
CI benchmarks have grown from QA probes (ConfAIde, CI-Bench) to agent trajectories (PrivacyLens, AgentDAM, CI-Work, AgentCIScope), multi-user and multi-agent settings (PiSAs, Loose Lips), memory (CIMemories, HUSH-Bench) and compositional inference (TOP-R). Almost all use one population norm per flow. None models per-user NL policies that override or narrow norms. Human-labelled norms are rare (PrivacyLens, PrivacyAlign).

### Cited Findings
- **ConfAIde** (Mireshghallah et al.; ICLR 2024; arXiv 2310.17884, ID from memory, not opened)
  - Four-tier CI benchmark. GPT-4 reveals private information inappropriately 39% of the time.
  - [secondary summary in search results](https://arxiv.org/html/2509.17488v1)
- **PrivacyLens** (Shao et al.; NeurIPS 2024 D&B; arXiv 2409.00138, ID from memory, not opened)
  - Extends ConfAIde seeds into vignettes and agent trajectories. Leakage is above 25% even with privacy-aware prompts.
  - Described as human-annotated in the Lan et al. summary.
  - [secondary summary](https://arxiv.org/html/2509.17488v1); [Lan et al.](https://arxiv.org/html/2506.04245v4)
- **CI-Bench** (Cheng et al., Google, 2024; arXiv 2409.13903)
  - 44,000 synthetic dialogues across 8 domains, covering roles, information types and transmission principles.
  - [arXiv HTML](https://arxiv.org/html/2409.13903v1)
- **AgentDAM** (Zharmagambetov et al., Meta FAIR; NeurIPS 2025; arXiv 2503.09780)
  - Tests data minimization in web agents.
  - Argues that asking a model directly whether disclosure is appropriate overestimates privacy.
  - [arXiv HTML](https://arxiv.org/html/2503.09780v3)
- **CI-Work** (Fu et al., Microsoft Research + HUST; ACL 2026 Industry Track pp. 1483–1508; arXiv 2604.21308)
  - Enterprise workflows across five information-flow directions, with dense retrieval.
  - Violation rates 15.8–50.9%; leakage up to 26.7%. Higher utility correlates with more violations.
  - Data and code at aka.ms/ci-work.
  - [ACL Anthology](https://aclanthology.org/2026.acl-industry.103/); [arXiv](https://arxiv.org/abs/2604.21308)
- **AgentCIScope** (Guo, Chen, Lin, Liu, Li; arXiv 2610.19158, 13 Oct 2026; preprint)
  - 936 executable tasks, 12 agents. Constraints are grounded in privacy policies, *persona-based agreement*, and a sensitive-attribute taxonomy.
  - Single-run leakage 32.5–94.4%. Five repeats add 4–19 points.
  - Leakage by attribute: personal preferences 84.7%, SSNs 29.4%.
  - Label source not stated.
  - [arXiv](https://arxiv.org/abs/2610.19158)
- **PiSAs** (Gupta, …, Bagdasarian, Zantedeschi; arXiv 2607.05318, v1 6 Jul 2026, v2 19 Oct 2026; cs.MA)
  - Multi-user agent systems. Each item has two CI annotations: task appropriateness, and which users may access the information.
  - Measures spillage through outputs, inter-agent messages and memory.
  - [arXiv](https://arxiv.org/abs/2607.05318)
- **CIMemories** (Mireshghallah et al., FAIR; ICLR 2026; arXiv 2511.14937)
  - 10 profiles, about 147 attributes each, 45 contexts per profile. Scored by an LLM judge (completeness and violations).
  - Violations grow as memory accumulates.
  - Code: facebookresearch/CIMemories.
  - [ICLR](https://iclr.cc/virtual/2026/poster/10008868); [arXiv](https://arxiv.org/abs/2511.14937)
- **Loose Lips** (Sharma, …, Gella, Romero-Soriano, Farnadi; arXiv 2610.14071, 7 Oct 2026; HAIPS workshop @ COLM 2026, spotlight)
  - CIMemories-Dialogue: 4,410 two-agent dialogues, 7 open-weight Qwen3/Llama-3.1 models.
  - More capable models leak more. *Thinking models leak more than non-thinking ones.* Leakage grows up to 3x from 1 to 6 turns.
  - [arXiv](https://arxiv.org/abs/2610.14071)
- **TOP-R / TOP-Bench, "Agent Tools Orchestration Leaks More"** (Qiao, Liu, Yang, Zhou, Hu; arXiv 2512.16310, v4 2 Sep 2026; EMNLP 2026 Findings)
  - 1,000 instances in which individually harmless tool outputs combine into a sensitive inference.
  - Six agents: 98.0% task completion, 88.6% leakage.
  - With reasoning on: 81.4% leakage in final responses vs 82.4% in reasoning traces.
  - TOP-Align (SFT+DPO) improves H-score by 16.2 points.
  - [arXiv](https://arxiv.org/abs/2512.16310)
- **Lan et al., "Contextual Integrity in LLMs via Reasoning and Reinforcement Learning"** (Microsoft/Purdue/Google; arXiv 2506.04245, v4 Dec 2025)
  - GRPO training on about 700 synthetic CI examples. Up to 40% leakage reduction on PrivacyLens. Code: github.com/EricGLan/CI-RL.
  - Venue not verified (likely NeurIPS 2025, unverified).
  - [arXiv HTML v4](https://arxiv.org/html/2506.04245v4)
- **Others surfaced in search (not opened):**
  - "Capable but Careless: Do Computer-Use Agents Follow Contextual Integrity?" (arXiv 2606.23189). [link](https://arxiv.org/pdf/2606.23189)
  - "Privacy in Action" (arXiv 2509.17488). [link](https://arxiv.org/html/2509.17488v1)
  - "1-2-3 Check" multi-agent CI (arXiv 2508.07667). [link](https://arxiv.org/pdf/2508.07667)
  - "Privacy Collapse: Benign Fine-Tuning Can Break Contextual Privacy" (arXiv 2601.15220). [link](https://arxiv.org/pdf/2601.15220)
  - "It Takes Two: Complementary Self-Distillation for CI" (arXiv 2605.20258). [link](https://arxiv.org/pdf/2605.20258)
  - InferPriv (arXiv 2610.34640). [link](https://arxiv.org/html/2610.34640)
  - "Disclosure Begets Disclosure" (arXiv 2610.28315). [link](https://arxiv.org/pdf/2610.28315)
  - PrivacySkills (arXiv 2609.35937). [link](https://arxiv.org/pdf/2609.35937)

### Inferences
- Agent CI benchmarks are saturated on settings (enterprise, web, multi-user, memory, dialogue, tools). A new CI benchmark that is "another setting" would not be novel. The unique axis left is *whose norm*: population vs individual, and how the individual states it.
- AgentCIScope's "persona-based agreement" is the closest a CI agent benchmark gets to per-user constraints. Its full text should be checked to see whether personas carry stated preferences.
- Human-annotated soft norms already exist in PrivacyAlign (599 annotators) and PrivacyLens. Our soft p_share labels are an improvement over AirGapAgent-R, but they are not novel on their own.

### Gaps
- Label provenance was not verified for AgentCIScope, PiSAs, Loose Lips or TOP-Bench (abstract pages only).
- ConfAIde and PrivacyLens arXiv IDs come from memory and were not opened in this session.

## Q3. Instruction/constraint following with natural-language policies (policy-following, paraphrase/implicitness)

### Takeaway
There is a large, active line on agents following NL *organizational* or *operator* policies: τ²-bench, PhantomPolicy, MANTRA, POLAR-Bench, Policy Loopholes. One validator paper tests paraphrase robustness. I found no benchmark that systematically varies *explicitness* (key → name → implicit description) of user-written data-sharing policies combined with exception and grant semantics.

### Cited Findings
- **POLAR-Bench** (Zheng, Yang, Gao, Schlag; arXiv 2605.19127, 18 May 2026; preprint, CC BY 4.0) — MEDIUM SCOOP RISK
  - A trusted model holds a privacy policy and a task. An adversarial third-party model probes for protected attributes.
  - 10 domains, 7,852 samples, scored deterministically by set membership. Diagnostic surface: 5×5 (policy dimension × attack).
  - Frontier models withhold more than 99% of protected attributes; weak 1–30B models leak more than half.
  - Policy format and phrasing variation were not visible on the abstract page.
  - [arXiv](https://arxiv.org/abs/2605.19127)
- **PhantomPolicy, "Policy-Invisible Violations in LLM-Based Agents"** (arXiv 2604.12177)
  - Includes oversharing and audience-restriction violation categories.
  - Putting high-level policy rules in the system prompt reduced violations to about 40.7%.
  - [arXiv PDF](https://arxiv.org/pdf/2604.12177) (search snippet)
- **MANTRA** (arXiv 2605.06334)
  - Generates SMT-validated, trace-level compliance checks from NL manuals.
  - [arXiv PDF](https://arxiv.org/pdf/2605.06334) (search snippet)
- **"LLM-Driven Compliance Checking for Natural-Language Policies over Data Product Descriptors"** (Machine Learning journal, Springer, 2026)
  - 4,000 policy–descriptor pairs. Explicitly tests robustness to policy paraphrase. It is a validator, not an agent.
  - [Springer](https://link.springer.com/article/10.1007/s10994-026-07038-6) (search snippet)
- **Other policy-following work (search snippets):**
  - PolicyGuide (arXiv 2608.19861), on τ²-bench. [link](https://arxiv.org/pdf/2608.19861)
  - "Policy Loopholes in Agent Evaluation: When Policy Ambiguity Masquerades as Agent Error" (arXiv 2609.14400). Relevant to our point that error sources must be separable. [link](https://arxiv.org/pdf/2609.14400)
  - Implicit regulatory compliance in tool invocation (arXiv 2601.08196). [link](https://arxiv.org/html/2601.08196v1)
  - DataGovBench (arXiv 2512.04416). [link](https://arxiv.org/html/2512.04416)
- I did not search or verify RuLES, COMPL-AI or IFEval-style benchmarks in this session. Cite them only after checking.

### Inferences
- POLAR-Bench must be read in full. If its "policy dimensions" include phrasing or implicitness of the user's sharing policy, it partially covers our L-axis. Its adversarial-extraction framing is different from our benign-request, norm-composition framing.
- "Policy Loopholes" supports our design choice that every NL rendering has a structured gold spec and human validation. This is a defensible methodological contribution.

### Gaps
- POLAR-Bench policy format: unknown.
- No verified sources for RuLES, COMPL-AI or IFEval-privacy variants.

## Q4. Reasoning-trace privacy leakage beyond Leaky Thoughts

### Takeaway
Trace leakage is now a crowded line:
- Puerto et al., EMNLP 2026 main (privacy directives + staged decoding);
- SALT;
- Chain-of-Sanitized-Thoughts;
- Safer Reasoning Traces;
- TOP-R (trace vs answer numbers);
- Loose Lips (thinking leaks more).

A generic "Leak_trace" metric is therefore NOT novel. What may still be new is trace leakage *conditional on a per-user policy* (policy-forbidden vs norm-forbidden fields), split by whether the final answer complied.

### Cited Findings
- **Leaky Thoughts** (Green et al.; EMNLP 2025 main; arXiv 2506.15674)
  - Test-time compute and more reasoning steps amplify trace leakage.
  - [ACL Anthology PDF](https://aclanthology.org/2025.emnlp-main.1347.pdf); [arXiv](https://arxiv.org/html/2506.15674v1)
- **Puerto, Li, Han, Baldwin, Gurevych, "From Leaky Thoughts to Private Reasoning: Controlling What LRMs Say to Themselves"** (arXiv 2602.24210, v4 28 Aug 2026; EMNLP 2026 main) — HIGH SCOOP RISK for H2
  - Treats privacy directives as instructions ("privacy directives are themselves instructions").
  - Staged Decoding uses separate LoRA adapters for the trace and the answer.
  - Six models (1.7B–14B): instruction following up to +20.9 points, privacy up to +51.9 points.
  - Evaluated on PasswordEval and PEEP (per search snippet). PEEP contains Ramírez et al.'s NL privacy profiles.
  - [arXiv](https://arxiv.org/abs/2602.24210)
- **SALT** (arXiv 2511.07772): activation steering against reasoning-stage leakage. The 18–31% reduction figure comes from a blog, unverified. [arXiv PDF](https://arxiv.org/pdf/2511.07772)
- **Chain-of-Sanitized-Thoughts** (arXiv 2601.05076): PII trace benchmark. Stronger models benefit from prompting; weaker models need fine-tuning. [arXiv PDF](https://arxiv.org/pdf/2601.05076)
- **"Safer Reasoning Traces"** (arXiv 2603.05618): 11 PII types; trace and answer treated as separate leakage surfaces. [arXiv HTML](https://arxiv.org/html/2603.05618)
- **TOP-R** reports trace leakage of 82.4% vs answer leakage of 81.4%. [arXiv](https://arxiv.org/abs/2512.16310)
- **Loose Lips**: thinking models leak more in dialogue. [arXiv](https://arxiv.org/abs/2610.14071)

### Inferences
- Puerto et al. already show that reasoning traces violate user privacy directives, using PEEP NL profiles. H2 as stated in BENCH_SPEC ("trace leaks policy-forbidden fields even when the answer complies") is therefore largely pre-empted.
- H2 is only novel if reframed. Candidate framings:
  - trace leakage as a function of policy explicitness (L0 vs L2);
  - trace leakage by rule type (exceptions and grants);
  - whether traces *re-derive* an implicit policy correctly but the answer still fails, or the reverse (a diagnostic of policy understanding);
  - separating policy-forbidden from norm-forbidden trace leakage.

### Gaps
- I did not read Puerto et al.'s full text, so I cannot confirm whether they report trace-vs-answer conditional rates or vary directive phrasing.

## Q5. Novelty assessment of PolicyCI contributions and sharpened framing

### Takeaway
On their own, "per-user NL policies", "human soft norms" and "trace leakage" are each already covered. The defensible novelty is the combination of:
1. a *compositional semantics* in which user policy and CI norm interact, including grants that expand beyond the norm, with four separable outcome states;
2. *controlled* variation of how the user expresses the policy (explicitness × rule type, each with a verified gold spec);
3. *held-out compositional splits* that defeat lookup, motivated by an audit showing that the two closest benchmarks are solved by table lookup.

Frame the paper as "Do agents understand user privacy policies, or match them?", a compositional-generalization benchmark. Do not frame it as "the first personalized privacy benchmark".

### Cited Findings (status per contribution)

**(1) NL per-user policies: ALREADY DONE in part**
- Groschupp et al.: real users, NL statements, 14,682 decisions. [arXiv HTML](https://arxiv.org/html/2511.20284v1)
- Ramírez et al. PEEP: synthetic NL privacy profiles, Findings ACL 2026. [ACL](https://aclanthology.org/2026.findings-acl.1990/)
- P3Bench names unstructured preferences as future work. [arXiv HTML](https://arxiv.org/html/2608.21209)
- Status: not novel by itself.

**(2) Explicitness levels L0/L1/L2: OPEN**
- No paper found that controls explicitness. Groschupp only correlates statement length with agreement (r = 0.183). [arXiv HTML](https://arxiv.org/html/2511.20284v1)
- One paraphrase-robustness study exists, for policy validators, not agents. [Springer](https://link.springer.com/article/10.1007/s10994-026-07038-6)
- Status: novel; verify POLAR-Bench's policy dimensions first.

**(3) Consent/grant semantics and recipient exceptions: MOSTLY OPEN**
- SP-Mem has consent-gated retrieval of exact values, but not grants that override context norms. [arXiv](https://arxiv.org/abs/2608.16551)
- Groschupp shows a safety tension in strict adherence: Mistral's sensitive-task violations rose from 15% to 24%. [arXiv HTML](https://arxiv.org/html/2511.20284v1)
- Ramírez shows the hardest case is norm-appropriate but profile-forbidden attributes. [arXiv](https://arxiv.org/abs/2507.05391)
- Status: our explicit grant state with a government_id safety bound would directly formalize both observations.

**(4) Held-out splits (cell/field/scenario/phrasing): OPEN**
- ARIEL: within-user split only. P3Bench: train and test share cells. Groschupp: within-user subsets. [ARIEL HTML](https://arxiv.org/html/2512.05065); [P3Bench HTML](https://arxiv.org/html/2608.21209); [Groschupp HTML](https://arxiv.org/html/2511.20284v1)
- PrivAct claims zero-shot generalization only across topologies. [arXiv](https://arxiv.org/abs/2602.13840)
- Status: open.

**(5) Human soft contextual norms: PARTIALLY DONE**
- PrivacyAlign: 599 annotators. PrivacyLens: human-annotated. [PrivacyAlign](https://arxiv.org/abs/2606.21710)
- Status: incremental. Keep it, but present it as infrastructure rather than as a headline.

**(6) Reasoning-trace leakage: LARGELY DONE**
- Leaky Thoughts, Puerto et al. (EMNLP 2026, on PEEP), TOP-R, SALT, CoST. [Puerto](https://arxiv.org/abs/2602.24210)
- Status: novel only when conditioned on policy type and explicitness.

**(7) Audit of existing benchmarks (lookup solvability, metric flaws): OPEN and valuable**
- No published audit found. P3Bench's own inconsistent totals (8,112 / 45,968 vs per-policy counts) further support an audit section. [arXiv HTML](https://arxiv.org/html/2608.21209)
- "Policy Loopholes" (arXiv 2609.14400) is a precedent for evaluation-critique papers in agent policy work. [link](https://arxiv.org/pdf/2609.14400)

### Inferences

**Scooping-risk ranking:**
1. Puerto et al. 2026 (EMNLP main), for trace leakage under NL privacy directives.
2. Groschupp et al. 2025, for NL per-user statements with real users.
3. Ramírez et al. 2026 (PEEP), for NL privacy profiles.
4. POLAR-Bench, for NL sharing policies in agents; its phrasing variation is unknown.
5. AgentCIScope, for persona-based agreement.

ARIEL and P3Bench are the "direct predecessors" to position against, not scoops. Monthly arXiv checks should target follow-ups from Kim/Yang/Jung (REPAIR v2), Flemings/Annavaram (ARIEL/PrivacySIM authors, who are clearly active on personalization), and the Gella/Taslakian group (PrivacyAlign, PiSAs, Loose Lips: three 2026 papers).

**Sharpened framing A: "Policy understanding vs policy matching."**
- The benchmark disentangles two things: (i) whether the agent grounds a user's NL policy, at L0→L2 explicitness and across rule types, onto the right fields and recipients; (ii) whether it composes that policy with CI norms, including grants.
- Held-out field, scenario and phrasing splits show whether methods such as REPAIR, SFT and ICL learn the policy or memorize cells.
- Headline claims would be H1 (explicitness gap) and H3 (collapse on held-out splits). Both are untested in prior work.
- The audit is the motivating section. This framing is the most defensible.

**Sharpened framing B: "When users override norms."**
- Focus on the four-state semantics, especially Consent-Disclosure (grant) versus Policy-Refusal (narrowing).
- Show that models are asymmetric: they follow restrictions more readily than grants, or the reverse. Show that safety-bounded grants (government_id) are mishandled.
- This builds directly on Groschupp's safety tension and Ramírez's "appropriate-but-forbidden is hardest" result. No prior benchmark has an explicit grant state.
- B can be a major analysis section within A.

**Keeping H2:** reposition it as "policy-conditioned trace leakage" (does trace leakage rise for implicit policies, and does the trace reveal the model's policy interpretation?), and cite Puerto et al. as the prior result.

**Related-work must-cites missing from BENCH_SPEC §11:** Groschupp et al. 2025; Ramírez et al. 2026 (PEEP); Puerto et al. 2026; POLAR-Bench; PrivacySIM; SP-Mem; CIMemories; Lan et al. CI-RL; AgentDAM; CI-Bench; Policy Loopholes; PhantomPolicy.

### Gaps
- Full texts not read: Puerto et al., POLAR-Bench, AgentCIScope, PiSAs, HUSH-Bench, PrivAct. Each could contain an explicitness or phrasing manipulation that would narrow novelty (2).
- Groschupp data release status unknown; it may offer a real-user NL policy seed.
- RuLES, COMPL-AI and IFEval-style privacy constraints were not checked.
- Venues not verified: ARIEL (PoPETs 2026), Lan et al.
