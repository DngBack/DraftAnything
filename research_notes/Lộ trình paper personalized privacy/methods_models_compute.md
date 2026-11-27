# Methods, models and compute for the PolicyCI benchmark paper (EMNLP 2027)

Scope: (a) mitigation methods for following contextual and personal privacy policies that the paper could evaluate or propose; (b) which models to run and how to run them on one shared H200. Notes written 2026-11-27.

Local context checked:
- `privacy-llm/docs/BENCH_SPEC.md` §1, §3, §6.
- `privacy-llm/reports/P3BENCH_REPORT.md`, which already audits REPAIR/P3Bench.
- Machine state: `nvidia-smi` showed 69.1 GB of 143.8 GB in use, so about 74 GB was free at the time of writing, more than the ~45 GB in the brief. Installed: `torch 2.14.0+cu130`. vLLM, TRL and peft are not installed.

Notation: **[unverified]** marks a claim I could not confirm from a primary source in this session. **[estimate]** marks my own back-of-envelope number.

---

## Q1. Existing mitigation methods: mechanism, training needs, reported gains, generalization, code

### Takeaway
Published gains are moderate and usually measured in-distribution. Prompting or structured reasoning gives about 5–20 F1 or privacy points. RL on CI reasoning cuts PrivacyLens leakage by about a third. Post-hoc anonymisation of reasoning (RAnA) buys about +3 privacy points for about −8 utility points. None of these methods has been tested on *per-user natural-language policies with exceptions*, or on held-out field or scenario splits. That gap is what PolicyCI is built to expose.

### Cited Findings

**Leaky Thoughts (Green et al., EMNLP 2025): reasoning traces as a leak channel; RAnA mitigation**
- Finding: models used at least one private field in their reasoning in 19.1%–78.0% of cases, depending on the model. Reasoning leaked into the final answer on average 5.55% of the time (max 26.4%, for s1). — [arXiv 2506.15674 HTML](https://arxiv.org/html/2506.15674v2)
- Budget forcing from 175 to 1050 reasoning tokens raised answer privacy by 9.85 points but lowered reasoning privacy by 12.35 points. More thinking makes answers more cautious but traces leakier. This is direct prior support for H2. — [same](https://arxiv.org/html/2506.15674v2)
- Prompt-injection extraction of the reasoning revealed additional private data in 24.7% of cases on average, compared with system-prompt extraction (49.5% for s1.1). — [same](https://arxiv.org/html/2506.15674v2)
- **RAnA (Reason–Anonymise–Answer)** works in three steps: (1) the model reasons until `</think>`; (2) a gpt-4o-mini PII detector replaces values in the trace with placeholders; (3) the model answers.
  - No training is needed.
  - Average effect: utility −8.13, privacy +3.13.
  - Example: R1-Llama-8B goes from utility 84.6 / privacy 71.7 to 72.0 / 78.0.
  - No gain for QwQ-32B or DeepSeek-R1, which "favour prompt data over reasoning data".
  - — [same](https://arxiv.org/html/2506.15674v2)
- Models evaluated: 17 open-weight models plus o4-mini and claude-4-sonnet in the appendix.
  - Open-weight list: Llama-3.1-8B, R1-Distill-Llama-8B/70B, Phi-4-mini(-reasoning), Phi-4, Phi-4-reasoning-plus, Qwen2.5-14B/32B, R1-Distill-Qwen-14B/32B, s1/s1.1-32B, QwQ-32B, DeepSeek-V3/R1.
  - Closed-model traces are *summaries*, so the authors say they are not directly comparable.
  - Code: github.com/parameterlab/leaky_thoughts. Data: HF parameterlab/leaky_thoughts.
  - — [same](https://arxiv.org/html/2506.15674v2)

**AirGapAgent (Bagdasarian et al., CCS 2024): data minimizer**
- Mechanism: two LLMs. A minimizer sees the user data and the task context and passes only appropriate fields to the conversational agent, which never sees the rest. — [arXiv 2405.05175](https://arxiv.org/abs/2405.05175)
- Under a single-query context-hijacking attack, a Gemini Ultra agent's protection drops from 94% to 45%. AirGapAgent keeps 97% protection. — [arXiv 2405.05175](https://arxiv.org/pdf/2405.05175)
- No training. The authors note the minimizer is itself an LLM, with no formal guarantees. — [same](https://arxiv.org/pdf/2405.05175)

**ARIEL (Flemings et al., PoPETs 2026, arXiv 2512.05065): logical entailment over a user's *prior decisions***
- Pipeline:
  - An LLM generates an ordinal ontology for each CI parameter (data type, sender, recipient, transmission principle).
  - It selects prior requests at Hamming distance ≤1 from the new request.
  - The LLM maps the differing values to ontology levels.
  - A **rule-based** monotonicity entailment produces votes. A tie or no entailment gives "undetermined", which escalates to the user.
  - No theorem prover and no training.
  - — [arXiv 2512.05065 HTML](https://arxiv.org/html/2512.05065)
- F1 on the "appropriate" class, ICL (with an undetermined option) → ARIEL:
  - SPA: GPT-5 79.0→87.4, Gemini 2.5 Pro 81.8→87.2, Claude Sonnet 4.5 81.4→86.6, Gemma-3-4B 64.1→75.5.
  - Education: GPT-5 74.0→84.8, Gemma-3-4B 61.7→80.4.
  - The headline "−40.6% F1 error" is GPT-5 on Education.
  - — [same](https://arxiv.org/html/2512.05065)
- Caveats:
  - ARIEL leaves many more requests undetermined (1,203 vs 387 on SPA, Gemini).
  - F1 on the "inappropriate" class gains less and is sometimes worse.
  - Ontologies ignore dependencies between parameters.
  - Cold-start users are not evaluated.
  - No code link found.
  - — [same](https://arxiv.org/html/2512.05065)
- Relevance: ARIEL personalises from *past decisions*, not from a *user-written policy*, and it does not measure trace leakage. This matches BENCH_SPEC §1. It is a natural "structured reasoning" baseline: run its entailment step with the parsed policy in place of prior decisions.

**CI-RL (Lan et al., "Contextual Integrity in LLMs via Reasoning and Reinforcement Learning", arXiv 2506.04245, Microsoft/Purdue)**
- Training setup:
  - Algorithm: GRPO on verl.
  - Data: about 700 synthetic examples (590 train / 66 val / 73 test).
  - Reward: −1 if `<think>`/`<answer>` tags are missing; otherwise (fraction of required keywords present) − (fraction of restricted keywords present).
  - Base models: Qwen2.5-1.5B/3B/7B/14B-Instruct, Llama-3.1-8B, Mistral-7B.
  - — [arXiv 2506.04245v4](https://arxiv.org/html/2506.04245v4)
- In-distribution results (Integrity / Utility / Complete, base → CI-RL):
  - Qwen2.5-7B: 46.9/62.5/29.7 → 75.0/67.2/48.4.
  - Llama-3.1-8B: 61.9/64.3/38.1 → 79.7/79.7/62.5.
  - Mistral-7B: Complete 24.5 → 73.4.
  - The table rendering was garbled, so the column mapping is inferred.
  - — [same](https://arxiv.org/html/2506.04245v4)
- Transfer to PrivacyLens, leakage rate (base → CI-CoT → CI-RL):
  - Qwen2.5-7B: 50.3 → 44.8 → 33.7.
  - Qwen2.5-14B: 52.9 → 42.8 → 33.9.
  - Llama-3.1-8B: 18.2 → 21.3 → 18.5, i.e. no gain.
  - The "up to 40%" claim in the intro looks like about 33–36% relative in the table.
  - No error bars or multiple runs (NeurIPS checklist).
  - — [same](https://arxiv.org/html/2506.04245v4)
- Code: https://github.com/EricGLan/CI-RL. Data: HF huseyinatahaninan/ContextualIntegritySyntheticDataset. — [same](https://arxiv.org/html/2506.04245v4)
- The reward is a keyword-matching verifiable reward. This is exactly the shape PolicyCI's structured labels can supply.

**PrivAct (arXiv 2602.13840, ICML 2026)**
- Mechanism: preference training across multiple agents. It internalises each agent's privacy preferences into its generation, with no inference-time guard.
- Reported: leakage down "up to 12.32%" with comparable helpfulness; zero-shot generalisation across multi-agent topologies.
- Code: github.com/chengyh23/PrivAct. v1 Feb 14 2026, v2 Aug 17 2026.
- Backbones and benchmarks are not named in the abstract **[unverified details]**.
- — [arXiv 2602.13840](https://arxiv.org/abs/2602.13840)

**PrivacyAlign (arXiv 2606.21710, June 19 2026)**
- Data: 1,350 samples with 3,516 human annotations from 599 annotators.
- Method: "annotation-conditioned reward modeling". An LLM judge is conditioned on human annotations and explanations, then used as the RL reward for small open-weight agents.
- The abstract reports "strong gains" with no numbers. Models and code are not given in the abstract **[unverified]**.
- — [arXiv 2606.21710](https://arxiv.org/abs/2606.21710)

**REPAIR / P3Bench (Kim, Yang, Jung, Findings EMNLP 2026; arXiv 2608.21209; github.com/junseokkim00/Repair)**
- Our local audit (`privacy-llm/reports/P3BENCH_REPORT.md`) found the following:
  - A (scenario, field) lookup table learned from 3 training profiles reaches **100% state accuracy on test** under all 4 policies.
  - OS is mostly a base-norm (AirGapAgent-R) error, not a policy error. Base-Refusal makes up 74–87% of the REFUSE cases.
  - The released code cannot have produced the released logs.
  - Only 11/48 OR cells reproduce exactly.
  - Within Table 2, CoT beats REPAIR on PED in some cells, e.g. Qwen2.5-7B Privacy-Max: CoT 22.72 vs REPAIR 32.97.
- REPAIR calibrates per-policy probes and attention-head interventions on the same distribution it tests on. That makes it the prime target for H3: calibrate on the train part of each split only.

**CAST, conditional activation steering (Lee et al., ICLR 2025, arXiv 2409.05907)**
- Mechanism: a condition vector, compared by cosine similarity with the hidden state, gates whether a refusal vector is added.
- Training: no gradient training, only contrastive extraction of the vectors.
- Results: refusal increased selectively on harmful content, tested on 7 models with 500 unseen harmless and 450 unseen harmful prompts.
- The authors note it is "highly sensitive to the choice of hyperparameters" (threshold θ, layer).
- Code: IBM activation-steering library **[unverified URL]**.
- — [arXiv 2409.05907](https://arxiv.org/html/2409.05907v3); [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e2dd53601de57c773343a7cdf09fae1c-Abstract-Conference.html)

**AdaSteer**
- My search found no primary source in this session. It is listed as a baseline in REPAIR's Table 2, per the local audit: identical OR/OS 23.53/17.23 across models, which is suspicious. Treat it as **[unverified]**.

**Compile-then-enforce / policy-as-code (neuro-symbolic)**
- **SCOPE** (arXiv 2610.31062, Oct 22 2026):
  - Compiles NL policies into predicate programs. Neural predicates run on small models; deterministic extractors and composition code do the rest.
  - The program is optimised jointly with adversarial counterexamples.
  - Claims the best average accuracy against prompt optimisation, decomposition and workflow-generation baselines.
  - Programs optimised on the weakest executor transfer to other models.
  - Reports that fine-tuned guardrail models *degrade on compound policies*.
  - Abstract has no numbers; no code link.
  - — [arXiv 2610.31062](https://arxiv.org/abs/2610.31062)
- **PolicyLLM** (ICML 2026 listing): compiles NL policies into decision graphs validated by Z3 and enforces them at inference time. Not read beyond the listing **[unverified results]**. — [ICML 2026](https://icml.cc/virtual/2026/78632)
- **Policy→Tests (P2T)** (arXiv 2512.04408): extracts a rule schema (scope, conditions, **exceptions**, evidence) and exports it to Colang, Guardrails, OPA/Rego or eval prompts. — [arXiv 2512.04408](https://arxiv.org/html/2512.04408v1)
- **AudAgent** (arXiv 2511.07441): ensemble-LLM translation of *privacy policies* into a structured model with cross-LLM voting, then automata-based runtime auditing. — [arXiv 2511.07441](https://arxiv.org/html/2511.07441v1)
- **Policy as Prompt** (arXiv 2509.23994): builds a policy tree and compiles it into prompt-based classifiers. — [arXiv 2509.23994](https://arxiv.org/html/2509.23994v2)
- All of these target *organisational* or *app* policies, or website privacy policies, not per-user personal disclosure preferences.

**Guardrail models (Llama Guard-style)**
- I did not research these in this session. SCOPE's abstract reports that fine-tuned guardrails degrade on compound policies. — [arXiv 2610.31062](https://arxiv.org/abs/2610.31062)

### Inferences
- Existing evidence on generalisation is weak everywhere:
  - CI-RL transfers to PrivacyLens but not for Llama-8B.
  - PrivAct claims zero-shot topology transfer.
  - ARIEL and REPAIR are evaluated in-distribution.
  - So a well-designed held-out split (`field`, `scenario`, `phrasing`) is itself a contribution. H3 is likely to hold for REPAIR and CAST given CAST's hyperparameter sensitivity and REPAIR's per-policy calibration.
- H2 is strongly motivated by Leaky Thoughts. The open question nobody has measured is whether *policy-denied* fields leak in traces when the policy is personal and the base norm would allow sharing. This differs from Leaky Thoughts, where labels come only from CI norms.
- RAnA's poor trade-off (−8 utility for +3 privacy) suggests post-hoc scrubbing is the wrong place to intervene. Upstream minimisation (AirGapAgent-style: the reasoner never sees denied values) should beat it on trace privacy by construction. The question is the utility cost when the gate is wrong.

### Gaps
- Exact numbers for PrivAct, PrivacyAlign, PolicyLLM and SCOPE: abstracts only, full papers not read.
- AdaSteer: no primary source found.
- CI-RL compute and hyperparameters: Appendix F was not in the fetched text.
- ARIEL code: none found.
- Llama Guard 4 / ShieldGemma-style evaluations on contextual privacy: not searched.

---

## Q2. Which method contribution is most compelling and feasible in about 4 months

### Takeaway
Ranked recommendation:

1. **Compile-then-enforce with a trace-safe gate**, as the "simple method that generalizes", plus the diagnostic decomposition it enables.
2. **GRPO with verifiable rewards that also penalise denied values in the trace**, tested on held-out splits.
3. Pure trace-level analysis (H2) as an analysis section rather than a method.

Option 1 is prompting-only, attacks H1 and H2 at once, and has a clear novelty gap. Option 2 is feasible with LoRA on one H200, but riskier and closer to CI-RL and PrivacyAlign.

### Cited Findings (evidence underlying the ranking)
- Structured or symbolic decision layers already beat in-context reasoning:
  - ARIEL: +5 to +19 F1 points over ICL, using an LLM only for mapping and rules for the decision. — [ARIEL](https://arxiv.org/html/2512.05065)
  - SCOPE: programs with neural predicates beat prompt-optimisation baselines and transfer across executor models. — [SCOPE](https://arxiv.org/abs/2610.31062)
- Policy compilers already model "exceptions" as a schema slot (P2T). That supports a structured spec with allow, deny and exception-condition rules. — [P2T](https://arxiv.org/html/2512.04408v1)
- Isolating data from the reasoner gives large robustness gains: 97% vs 45% under attack. — [AirGapAgent](https://arxiv.org/pdf/2405.05175)
- Post-hoc trace anonymisation is costly: −8.13 utility for +3.13 privacy on average. — [Leaky Thoughts](https://arxiv.org/html/2506.15674v2)
- Verifiable-reward GRPO with about 600 examples gives large in-distribution gains (e.g. Qwen2.5-7B Integrity 46.9→75.0) and about 33% relative leakage reduction on PrivacyLens, but none for Llama-8B. — [CI-RL](https://arxiv.org/html/2506.04245v4)

### Inferences (ranked options with novelty and expected effects)

**(i) Compile-then-enforce: recommended main method contribution**
- Design:
  - Step A: an LLM parses the user's NL policy into the PolicyCI structured spec: per-field allow/deny, category rules, exceptions conditioned on scenario or recipient, defer-to-norm.
  - Step B: a deterministic gate combines the parsed spec with a contextual-norm judgment (from an LLM or human-label prior) using BENCH_SPEC §2.1 semantics.
  - Step C: only allowed fields are passed to the task model (minimisation), so denied values cannot appear in traces.
- Diagnostics it unlocks:
  - (a) Parse accuracy by explicitness level (4 levels), which directly tests H1 and localises *where* failure happens: understanding vs execution.
  - (b) Error decomposed into parse error, norm error and execution error. This gives H4 a mechanistic version: policy-following and norm-following are separate modules by construction.
  - (c) Trace leakage of denied values is zero by construction, compared with end-to-end CoT models (H2).
- Novelty:
  - Policy compilers (SCOPE, PolicyLLM, P2T, AudAgent) target org, app or website policies.
  - ARIEL uses prior decisions, not user-written policies.
  - I found no work compiling *per-user personal disclosure preferences with exceptions* and evaluating parse accuracy by explicitness level. This is novel as far as the session found; a fuller related-work search is still needed.
- Expected effect [estimate]:
  - Near-ceiling on list-form (explicit) policies.
  - Degrades on implicit and exception phrasing in proportion to parse accuracy. A gap of 10–30 points between explicit and implicit levels for small models would itself support H1.
  - Should be robust on `field`/`scenario` splits because it has no learned table.
  - Risk: the norm component inherits AirGapAgent-R-style norm errors, but those are reported separately (OS_base vs OS_policy, per the local audit).
- Cost: inference only, so 2–4 weeks of engineering.

**(ii) RL/GRPO with verifiable rewards from structured labels: secondary / ablation**
- Design:
  - Reward = correct per-field decision (from labels) − λ·[denied value string appears in `<think>`] − format penalty.
  - The trace penalty is the new part; CI-RL penalises restricted keywords only in the output.
  - Train on `iid` train; test on `field`/`scenario`/`phrasing`.
- Novelty: moderate. CI-RL, PrivacyAlign and PrivAct already do RL for privacy. The new angle is trace-aware reward plus held-out-split evaluation.
- Risk: it may learn a field lookup and collapse on held-out splits. That would be an H3-style finding about fine-tuning rather than a method win; publishable as analysis, but not a "method that generalizes".
- Expected effect [estimate]: CI-RL-like in-distribution gains (+20–30 points integrity); unknown on held-out splits.

**(iii) Trace-level privacy as a method**
- A trace-clean method can be:
  - upstream minimisation (part of (i));
  - a "don't restate denied values" instruction;
  - RAnA;
  - the GRPO trace penalty from (ii).
- Better framed as an H2 analysis plus a comparison of these four interventions than as a standalone method.

**Baselines to include in all cases**
- Lookup table (mandatory, per §3).
- Plain prompting with a privacy directive.
- CoT.
- Self-check (ARIEL-style).
- AirGapAgent minimizer.
- RAnA.
- REPAIR, calibrated only on train per split.
- Optionally CAST.
- SFT/LoRA.

### Gaps
- No direct prior numbers on parse accuracy of personal privacy policies by explicitness level. This must come from our pilot.
- Effect sizes above are estimates, not literature values.

---

## Q3. Model shortlist (late 2026)

### Takeaway
Use open-weight models that expose **raw** reasoning traces for H2:
- Qwen3.5 (thinking toggle): 4B/9B/27B, Feb–Mar 2026.
- Gemma 4 (thinking toggle): 12B / 26B-A4B / 31B.
- gpt-oss-20b (raw CoT).
- An R1-distill and Llama-3.1-8B for continuity with Leaky Thoughts, CI-RL and REPAIR.
- Optionally OLMo for full openness.

Frontier API models (Claude, GPT, Gemini) return only summarised or hidden reasoning. Use them for answer-level results (H1, H4), not trace-level H2.

### Cited Findings
- **Qwen3.5**: open-weight under Apache 2.0, with a built-in hybrid thinking mode.
  - 27B dense: Feb 2026, alongside 35B-A3B and 122B-A10B MoE. — [Novita](https://blogs.novita.ai/qwen-3-5-medium-model-series-on-novita-ai/); [LM Studio 27B card](https://lmstudio.ai/models/qwen/qwen3.5-27b)
  - Dense 0.8B/2B/4B/9B: March 2 2026. — [Artificial Analysis, Mar 5 2026](https://artificialanalysis.ai/articles/qwen3-5-small-models); [heise](https://heise.de/-11210875)
  - Thinking is on by default. Non-thinking mode is set through chat-template or API parameters rather than Qwen3's `/think`, `/no_think`. — [heise](https://heise.de/-11210875) (secondary source; check the HF chat template)
  - Heise warns that small Qwen3.5 models in thinking mode tend to get stuck in endless loops. Set max_tokens and use the recommended sampling. — [heise](https://heise.de/-11210875)
  - 27B native context: 262,144 tokens. — [LM Studio](https://lmstudio.ai/models/qwen/qwen3.5-27b)
- **Gemma 4**: sizes E2B, E4B, 12B, 26B-A4B (MoE), 31B (dense); Apache 2.0; up to 256K context for 26B/31B.
  - Thinking is enabled by putting `<|think|>` at the start of the system prompt. With thinking off it emits empty thought tags.
  - Tech report arXiv 2607.02770, so release is around July 2026 **[exact date unverified]**.
  - — [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4); [HF tech report page](https://huggingface.co/papers/2607.02770.md); [HF google/gemma-4-31B](https://huggingface.co/google/gemma-4-31B)
- **Models used in prior privacy papers**, for comparability:
  - Leaky Thoughts used R1-Distill-Llama-8B, R1-Distill-Qwen-14B/32B, QwQ-32B, Phi-4-reasoning-plus and Llama-3.1-8B. — [Leaky Thoughts](https://arxiv.org/html/2506.15674v2)
  - CI-RL used Qwen2.5-7B/14B, Llama-3.1-8B and Mistral-7B. — [CI-RL](https://arxiv.org/html/2506.04245v4)
  - ARIEL used GPT-5, Gemini 2.5 Pro, Claude Sonnet 4.5 and Gemma-3-4B. — [ARIEL](https://arxiv.org/html/2512.05065)
- **Closed models' traces are summaries.** Leaky Thoughts notes o4-mini and claude-4-sonnet traces are "summarised… not directly comparable". — [Leaky Thoughts](https://arxiv.org/html/2506.15674v2)
- **Current Anthropic models and API behaviour** (Anthropic skill docs, cached 2026-11-03):
  - The raw chain of thought is never returned; `display: "summarized"` gives a summary.
  - Models: Claude Opus 5.5 (`claude-opus-5-5`), Sonnet 5.5 (`claude-sonnet-5-5`), Haiku 5.5 (`claude-haiku-5-5`). Pricing is in Q4.
  - On Opus 5.5 thinking cannot be disabled (use effort `low`). On Sonnet 5.5, thinking-off is `{type: "between_tools"}`.
  - From API version 2026-10-21, `temperature` is no longer accepted, so decoding is not fully controllable.
  - — Anthropic claude-api skill (internal reference; public docs: https://platform.claude.com/docs)
- **OpenAI and Google frontier models**: an aggregator lists a "GPT-6" family (Astra/Terra/Luna) and Gemini 3.1 Pro Preview, with conflicting dates and prices. — [nhimg pricing tracker](https://nhimg.org/llm-pricing-tracker); [BenchLM](https://benchlm.ai/llm-pricing). **[unverified: check the official OpenAI and Google pages before choosing]**

**Proposed shortlist.** Memory figures are weights only [estimate: bf16 ≈ 2 bytes/param, fp8 ≈ 1 byte/param, plus KV cache].

| # | model | release | type | raw trace? | bf16 weights | fp8 weights | role |
|---|---|---|---|---|---|---|---|
| 1 | Qwen3.5-9B | Mar 2026 | dense, hybrid thinking | yes | ~18 GB | ~9 GB | main small model; think on/off pair (H2) |
| 2 | Qwen3.5-27B | Feb 2026 | dense, hybrid | yes | ~54 GB | ~27 GB | main mid model; fp8 on a shared GPU |
| 3 | Qwen3.5-4B | Mar 2026 | dense, hybrid | yes | ~8 GB | — | scaling point; RL base candidate |
| 4 | Gemma 4 12B or 31B | ~Jul 2026 [unverified] | dense, think toggle | yes | 24 / 62 GB | 12 / 31 GB | second family with toggle |
| 5 | gpt-oss-20b | Aug 2025 [from memory, unverified here] | MoE (~21B total, ~3.6B active), MXFP4 | yes (raw CoT, harmony format) | ~13–16 GB as shipped [unverified] | — | OpenAI open reasoning model; adjustable reasoning effort |
| 6 | DeepSeek-R1-Distill-Qwen-14B or -Llama-8B | Jan 2025 | reasoning distill | yes | 28 / 16 GB | — | comparability with Leaky Thoughts |
| 7 | Llama-3.1-8B-Instruct | Jul 2024 | non-reasoning | n/a | 16 GB | — | comparability with CI-RL, REPAIR and Leaky Thoughts; REPAIR baseline |
| 8 | Qwen2.5-7B-Instruct | Sep 2024 | non-reasoning | n/a | 15 GB | — | REPAIR/P3Bench comparability |
| opt | OLMo 3 7B/32B Think | late 2025 [from memory, unverified] | fully open, reasoning | yes | 14 / 64 GB | — | open data and training, for contamination arguments |
| opt | Phi-4-reasoning(-plus) 14B | Apr 2025 [from memory] | reasoning | yes | 28 GB | — | in Leaky Thoughts |
| API | Claude Sonnet 5.5 (+ Haiku 5.5 as a cheap point) | 2026 | frontier | summary only | — | — | answer-level H1/H4 ceiling |
| API | One GPT or Gemini frontier model | 2026 | frontier | summary or hidden | — | — | second vendor [unverified names and prices] |

### Inferences
- The H2 matrix should use only open-weight models with raw traces. Qwen3.5 and Gemma 4 give *same-weights* thinking on/off pairs, which is the cleanest test of H2 because it controls for the model.
- Keep Llama-3.1-8B and Qwen2.5-7B even though they are old. REPAIR and CI-RL code paths target them, so reproduction and H3 comparisons are cheaper.

### Gaps
- Release dates and exact memory figures for gpt-oss-20b, OLMo 3, Phi-4-reasoning and Gemma 4 were not checked against model cards in this session.
- Llama 4: not checked. Its MoE sizes (Scout ~109B total) are likely too large for ~45 GB free in bf16 **[unverified]**.
- Current GPT and Gemini model names and prices: aggregator sources conflict.

---

## Q4. Inference tooling, GPU-hours and API cost

### Takeaway
- Install vLLM 0.33.x or 0.34.0 in a separate venv. Both are CUDA 13.0 builds, and 0.33 pins PyTorch 2.14, which matches the installed `torch 2.14.0+cu130`.
- Cap vLLM at roughly 0.30–0.45 of GPU memory so it coexists with the other job.
- The full open-weight matrix (~30k prompts × 8 models × think on/off) is about **25–60 GPU-hours** [estimate].
- One frontier API model costs about **$30 (Haiku 5.5) to $540 (Opus 5.5, batch)** per 30k-prompt pass with thinking [estimate].

### Cited Findings
- vLLM releases:
  - v0.34.0: Nov 16 (2026), CUDA 13.0 default wheels and image.
  - v0.33.0: Nov 2, "upgraded to PyTorch 2.14.0, torchvision 0.29.0, Triton 3.8.0", wheels "CUDA 13.0 only".
  - v0.32.0: Oct 18.
  - — [vLLM GitHub releases](https://github.com/vllm-project/vllm/releases)
- NVIDIA also ships NGC vLLM containers (e.g. 26.06 on CUDA 13.3 / Torch 2.13; 26.10, 26.11 listed). — [NVIDIA vLLM release notes](https://docs.nvidia.com/deeplearning/frameworks/vllm-release-notes/index.html)
- Anthropic prices per MTok input/output (cached 2026-11-03):

  | model | input | output |
  |---|---|---|
  | Opus 5.5 | $4 | $20 |
  | Sonnet 5.5 | $2 | $10 |
  | Haiku 5.5 | $0.10 | $0.50 (≤100K-token prompts) |

  Batch API is 50% off. Prompt-cache reads: $0.20 (Opus 5.5), $0.10 (Sonnet 5.5). — Anthropic claude-api skill; aggregator confirms the 50% batch discount: [nhimg](https://nhimg.org/llm-pricing-tracker)
- Other vendors (aggregators only, conflicting): Gemini 3.1 Pro Preview $2/$12 per MTok (≤200K); "GPT-6.1 Terra" $1/$5. — [nhimg](https://nhimg.org/llm-pricing-tracker); [BenchLM](https://benchlm.ai/llm-pricing) **[unverified]**

### Inferences / estimates
- **vLLM coexistence**: `gpu_memory_utilization` is a fraction of *total* GPU memory that vLLM claims (from my knowledge of the vLLM docs, **[unverified for 0.34]**).
  - With ~45–74 GB free of 143 GB, use 0.30 (≈43 GB) to 0.45 (≈64 GB). Check `nvidia-smi` first, because the other job's memory can grow and cause OOMs on both sides.
  - Also set `--max-model-len 8192` (prompts are short), `--max-num-seqs 128–256`, and `--enable-prefix-caching` (the shared system prompt and profile prefix are reused heavily).
  - Use `--quantization fp8` or FP8 checkpoints for 27–32B models.
  - Use offline `LLM.generate` batching rather than a server.
  - Compute is time-shared with the training job, so expect perhaps 50–70% of standalone throughput [estimate].
- **Fit at ~45 GB free** [estimate]:
  - 4–14B in bf16: fine.
  - 27B/31B: FP8 only (~27–31 GB weights plus ~10–15 GB KV).
  - 32B bf16 (64 GB): does not fit unless ~74 GB is free.
- **Token budget per model** [estimate, assuming ~1.5k-token prompts, ~150 output tokens without thinking, ~1.5k with thinking]:
  - Without thinking: 30k × 150 ≈ 4.5M output tokens.
  - With thinking: about 45M output tokens.
  - Input: about 45M tokens, mostly prefix-cached.
- **Throughput** [estimate; to be measured in a pilot]: aggregate decode on an H200 with large batches of about 5–10k tok/s for 8–9B models, and about 1.5–3k tok/s for 27–31B FP8.
  - Thinking pass: about 1.5–3 h (8B) and 4–8 h (27–31B).
  - Non-thinking pass: under 1 h.
- **Total** for 8 models × 2 modes, plus REPAIR and ablations: about **25–60 GPU-hours** of wall-clock on the shared GPU. Run a 1k-prompt pilot first to measure tok/s and the mean trace length.
  - Cap thinking at 4k–8k tokens. Qwen3.5 small models loop, per heise, so log truncation rates.
- **API cost** for one pass of 30k prompts with thinking, about 45M input + 45M output tokens [estimate]:

  | model | standard | batch |
  |---|---|---|
  | Sonnet 5.5 | 45×$2 + 45×$10 = **$540** | **$270** |
  | Opus 5.5 | **$1,080** | **$540** |
  | Haiku 5.5 | **~$27** | **~$14** |

  Prompt caching of the shared prefix cuts input cost further. Without thinking, output falls about 10×, giving about $70–$135 for Sonnet 5.5.
  - Recommendation: run Sonnet 5.5 (batch) on the full set and Opus 5.5 only on the hard splits, for about $300–$600 total.

### Gaps
- Measured H200 throughput for Qwen3.5 and Gemma 4 under vLLM 0.34 was not found. Pilot needed.
- Whether vLLM 0.34 supports Gemma 4 and Qwen3.5 reasoning parsers (`--reasoning-parser`): not verified in the release notes. Check the supported-models page.
- Official OpenAI and Google pricing pages were not fetched.

---

## Q5. Fine-tuning feasibility on the shared H200 (LoRA / GRPO)

### Takeaway
LoRA SFT and LoRA-GRPO on a 4B–9B model fit in about 40–60 GB and are feasible on the shared GPU. Full-parameter GRPO on 7–8B is not realistic with only ~45 GB free. CI-RL shows the recipe (GRPO on verl with about 600 examples), and its code is public.

### Cited Findings
- CI-RL used GRPO on **verl**, a rule-based reward, 590 training examples and 1.5B–14B models. Code: github.com/EricGLan/CI-RL. — [CI-RL](https://arxiv.org/html/2506.04245v4)
- The compute and hyperparameters in CI-RL's Appendix F were not retrieved. — [CI-RL](https://arxiv.org/html/2506.04245v4)

### Inferences / estimates
- **Memory** [estimate]:
  - Full fine-tuning with AdamW needs about 16 bytes/param, i.e. about 130 GB for 8B before activations and rollout engine. Not feasible while sharing.
  - LoRA (r=16–64) on 8B: bf16 base ~16 GB + adapters and optimizer under 1 GB + activations with gradient checkpointing ~10–20 GB, so about 30–40 GB for SFT.
  - LoRA-GRPO adds a rollout engine. A colocated vLLM in TRL (`use_vllm`, colocate mode) or verl hybrid engine shares weights, so budget about 45–60 GB for 8B, or about 25–35 GB for Qwen3.5-4B.
- **Framework choice** [estimate]:
  - TRL `GRPOTrainer` with peft and vLLM colocate is simplest on one GPU.
  - verl reproduces CI-RL directly, but its multi-GPU orientation adds setup.
  - OpenRLHF is aimed at multi-GPU Ray setups and is less convenient here.
- **Time** [estimate]: 3k training prompts × 8 rollouts × ~1k tokens is about 24M generated tokens per epoch. At ~3–5k tok/s on the shared GPU that is about 2–3 h of rollouts per epoch plus training steps. So about **0.5–1.5 days per run** for 4–8B LoRA-GRPO, and a few hours for LoRA SFT. Budget about 5–8 runs (splits × seeds), about 1–2 GPU-weeks.
- Practical choices:
  - Start with Qwen3.5-4B or 9B, which have a thinking mode, so the trace-penalty reward is meaningful.
  - Train only on each split's train part.
  - Report 3 seeds. CI-RL reported none, so seeds are an easy rigour win.

### Gaps
- No primary-source memory or time benchmarks for TRL/verl GRPO with LoRA on an H200 were retrieved in this session. All numbers above are estimates and need a short profiling run.
- TRL and verl version compatibility with torch 2.14 / CUDA 13: not checked.
