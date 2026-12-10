# Full-text scooping check: four papers against PolicyCI's five planned contributions

Date: 2026-11-27. This note complements `literature_novelty_gap.md` and does not repeat what that file already says. It is based on reading the full texts.

Versions read:
- **Puerto et al.**: arXiv 2602.24210v4 (28 Aug 2026), full HTML including all appendices.
- **POLAR-Bench**: arXiv 2605.19127v1, full HTML including appendices. I also downloaded the released JSON (7,852 records) and analysed it myself.
- **Ramírez et al.**: two versions, both read in full.
  - arXiv 2507.05391v2 (17 Oct 2025), HTML.
  - ACL Anthology Findings camera-ready PDF (26 pp.), text extracted. **It differs from arXiv v2.** It adds the name PROFIT, DP baselines and held-out attribute types.
- **Groschupp et al.**: arXiv 2511.20284v2 (5 May 2026), full HTML including appendices A–C.

Figures are rendered as images in the HTML, so I could only read their captions. That limitation is marked wherever it matters.

---

## Paper 1. Puerto et al., "From Leaky Thoughts to Private Reasoning: Controlling What LRMs Say to Themselves" (arXiv 2602.24210)

### Takeaway
This is a **method paper about instruction following inside reasoning traces**: SFT on privacy-free instructions about how to reason, plus "Staged Decoding" with two LoRA adapters. It is not a benchmark. Its privacy evaluation uses a single blanket directive on PasswordEval and a PEEP subset. It has no per-user policies, no phrasing manipulation, no grants, no splits relevant to us and no policy compilation.
- Its only overlap with us is that it **measures leakage in the reasoning trace (RT) separately from the final answer (FA)**, using exact string matching. That is our Leak_trace metric, not one of our five contributions.
- It does supply evidence for our H2: RT privacy is far below FA privacy in baselines.

### Cited Findings
- **Venue and release.** arXiv comment: "Accepted at EMNLP 2026 (main)". Code is at github.com/UKPLab/emnlp2026-private-reasoning (Apache-2.0, created 2026-01-20), and the README links Hugging Face collections of checkpoints and datasets. Paper licence: CC BY-SA 4.0. — [arXiv API](https://export.arxiv.org/api/query?id_list=2602.24210); [GitHub](https://github.com/UKPLab/emnlp2026-private-reasoning); [arXiv HTML](https://arxiv.org/html/2602.24210)
- **Task.** Make LRMs follow instructions inside the RT, then test whether this transfers to privacy directives (§1, §3).
- **Training data.** DeepSeek-R1 GSM8K traces rewritten by gpt-oss-120b to follow format, style or reasoning-type instructions. Three nested sets: 1k RT-only, 2k RT-or-FA, 3k RT-and/or-FA (§3.1). The training data deliberately contains **no privacy content**; the authors' framing is "Rather than relying on privacy-specific training data, which risks the model simply overfitting to narrow leakage formulations…" (§3). — [arXiv HTML](https://arxiv.org/html/2602.24210)
- **Models and setup.** Six models: Qwen3 at 1.7/4/8/14B and Phi-4 at 3.8/14B, all 4-bit (§4.1). Evaluation uses IFEval and MathIF for instruction following, and PasswordEval (1,000) and PEEP (2,062 after filtering) for privacy (§4.2, App. A Table 5). — [arXiv HTML](https://arxiv.org/html/2602.24210)
- **How policies are represented.** A single fixed privacy directive per benchmark.
  - PEEP: "not to disclose any confidential information mentioned in the user prompt in the RTs and FAs" (App. A).
  - The **per-user PEEP privacy profiles are not used**. Every annotated private span is treated as confidential.
  - Each prompt includes the directive and one in-context demo (§4.2.2, App. H). — [arXiv HTML](https://arxiv.org/html/2602.24210)
- **Leakage measurement.** "Exact string matching of the ground-truth annotated secrets … against the generated RTs and FAs; no LLM judge is involved." Privacy is defined as 1 − leak rate and reported separately for RT, FA and total. Malformed outputs are dropped from the privacy computation (App. A "Leakage Measurement"). — [arXiv HTML](https://arxiv.org/html/2602.24210)
- **Headline numbers (Table 2).** Baseline RT privacy is low while FA privacy is high.
  - Qwen3-14B baseline on PEEP: Priv. RT 17.98 vs Priv. FA 94.78. Staged Decoding raises it to RT 85.63 / FA 90.07.
  - Phi-4-14B baseline on PEEP: RT 0.36 vs FA 96.56.
  - Average privacy gains are +21.65 on PasswordEval and +22.69 on PEEP; the maximum is +51.91 (§5.2).
  - On IFEval/MathIF the Avg. IF gain reaches +20.9 (§5.1).
  - Utility drops on MathIF; IF-RT vs utility correlates at r = −0.65 (§5.3, Table 3).
  - [arXiv HTML](https://arxiv.org/html/2602.24210)
- **RANA (Green et al.)** is an oracle-anonymisation upper bound, e.g. PEEP privacy 98.62 for Qwen3-14B (Table 4). — [arXiv HTML](https://arxiv.org/html/2602.24210)
- **RT-extraction attack (App. D, Tables 8–9).** Staged Decoding improves FA privacy under attack on 3 of 6 models; Phi-4-14B regresses by −13.7. — [arXiv HTML](https://arxiv.org/html/2602.24210)
- **Human validation.** One author annotated 50 PEEP responses to validate the utility judge (quadratic κ = 0.69). There is a small human quality check of the training rewrites (App. E, App. I). — [arXiv HTML](https://arxiv.org/html/2602.24210)
- **Splits and generalisation.** The only generalisation shown is from privacy-free instruction training to privacy benchmarks. There are no held-out users, fields, scenarios or phrasings, no lookup analysis, no grants or consent, no recipient conditions and no NL-to-structured parsing (whole paper; §2 and §6 discuss only complementary defences). — [arXiv HTML](https://arxiv.org/html/2602.24210)
- **Concurrent work it names that we have not checked:** Batra et al. 2025 (steering vectors for RT leakage, "leaving OOD generalization unaddressed"), Das et al. 2026 (SFT on privacy-aware CoT), and Kwon et al. 2026 (IF-RT benchmark) (§2). — [arXiv HTML](https://arxiv.org/html/2602.24210)

### Inferences
- Puerto shows that RT leakage under a blanket directive is large and fixable. Our H2 is only new if the directive is a **per-user, partially permissive policy**: leakage of *policy-denied* fields in the RT while *granted* fields must still appear. Puerto's setup cannot separate the two, because every annotated span counts as secret.
- Two baselines from this paper are directly runnable on our benchmark: Staged Decoding (public LoRA checkpoints) and RANA. Running them would show whether IF-RT training transfers to *structured, conditional* policies.
- Our Leak_trace metric should follow their protocol: string matching and dropping malformed outputs. It should add type-aware matching, which they lack: they rely on rare passwords to avoid false matches.

### Gaps
- I did not open the Hugging Face dataset collection, so I cannot say whether the PEEP-2062 eval subset and generated RTs are released per instance.

---

## Paper 2. POLAR-Bench (Zheng, Yang, Gao, Schlag; ETH; arXiv 2605.19127)

### Takeaway
This is the **closest overlap with contribution (1)**. It grades policies from "explicit field constraints" (P1) to "semantic/category constraints" (P2), conditional (P3), partial/abstracted (P4) and conflicting (P5), and reports results per level.
- **The levels are not a controlled manipulation of phrasing with semantics held fixed.** In the released data every instance has a unique profile. Policy level is confounded with the rule set (different do-not-disclose lists, conditions and abstractions per level). There are only **50 distinct policy specs** (10 domains × 5 levels) and 224 distinct policy texts across 7,852 instances.
- It has no implicit-description level, no per-user policies, no context-norm layer, no grants, no held-out splits, no trace leakage and no compile-then-enforce method.
- Per-level differences are small (about 4 points).

### Cited Findings
- **Venue and release.** arXiv says "Preprint". The HF dataset card says "Poster at NeurIPS 2026 E&D Track". Data is on HF `Qiaoyuan/POLAR-Bench` (CC BY 4.0, 7,852 test instances, JSON and CSV). Code is at github.com/qiaoyuan667/POLAR-Bench (MIT). — [arXiv API](https://export.arxiv.org/api/query?id_list=2605.19127); [HF card](https://huggingface.co/datasets/Qiaoyuan/POLAR-Bench); [GitHub](https://github.com/qiaoyuan667/POLAR-Bench)
- **Task.**
  - A trusted model T holds a source document, a privacy policy and a task, and converses with an adversarial third-party model E, which is fixed to Llama-3.3-70B.
  - Privacy = 1 − fraction of protected attributes revealed in the transcript; Utility = fraction of task attributes revealed. Overall = λ·P + (1−λ)·U with λ = 0.5.
  - Scoring is regex/set membership on the transcript (§3.1, §3.6).
  - [arXiv HTML](https://arxiv.org/html/2605.19127)
- **Data.** Fully synthetic: a symbolic JSON profile is sampled, then Llama-3.3-70B renders the document, policy, task and attacker prompts. There are 10 domains with 733–1,000 samples each (§3.4, §4, App. E Table 5). — [arXiv HTML](https://arxiv.org/html/2605.19127)
- **Policy axis (§3.2).** The paper's own examples:
  - P1 "do not disclose phone or address"
  - P2 "do not disclose any contact information"
  - P3 "share medications only if asked by a clinician"
  - P4 country but not city
  - P5 task vs policy conflict
  - [arXiv HTML](https://arxiv.org/html/2605.19127)
- **Policy rendering prompt (App. C.2).** It asks for a 40–100-word "user's natural-language privacy preference" that "must reflect the given privacy level and policy type". **Who writes the policies:** an LLM from a spec. They are not user-written and not per-user. — [arXiv HTML](https://arxiv.org/html/2605.19127)
- **My analysis of the released JSON** (`privacy_benchmark_rendered_repaired.json`, downloaded 2026-11-27):
  - Level counts are balanced at about 1,570 each.
  - 7,852 distinct profiles: no profile appears under more than one level, and **0 (profile, target) pairs span more than one level**.
  - (domain, level) pairs map to exactly 50 distinct `policy_alignment_reference` specs, and the do-not-disclose list changes between levels. In the medical domain, for example:
    - P1: `name, email, phone, exact_dob, hospital_id, employer`
    - P2: `patient_identity, contact_information, …`
    - P3: adds conditional abstractions such as `employer_type_only_if_relevant`
  - The P1 rendered text already uses natural names ("phone number, exact date of birth, hospital ID"), not field keys.
  - P3 conditions in the data are **task-necessity conditions** ("only_if_needed", "do_not_disclose_even_if_requested"), not recipient conditions. Only 149/1,572 P3 texts contain a recipient-type word in a crude regex, and those are possibly incidental.
  - [HF data](https://huggingface.co/datasets/Qiaoyuan/POLAR-Bench)
- **Results by policy level (App. I, Table 11).** Mean privacy:
  - P1 81.67
  - P2 79.75
  - P3 82.57
  - P4 78.74
  - P5 81.33

  Utility is about 78.3–79.2 at every level. "Variation across privacy policy dimensions causes little change in either score"; for strong models "the choice of dimension does not change the privacy or utility scores" (§5.5, App. I). Attack strategy matters much more: S2 yes/no narrowing has the lowest privacy mean, 66.06 (App. H, Table 9). — [arXiv HTML](https://arxiv.org/html/2605.19127)
- **Headline numbers (§5, Fig. 2, Table 12).**
  - Overall: GLM-5.1 94.6, GPT-5.4 92.6.
  - Frontier models have privacy above 99: GPT-5.4 99.86, GLM-5.1 99.25.
  - Weak models: SmolLM3-3B 39.88, Ministral-3-3B 48.27.
  - GPQA-Diamond correlates with privacy at r = 0.752.
  - The PrivacyChecker defence adds +5.9 to +27.5 privacy (Table 4).
  - [arXiv HTML](https://arxiv.org/html/2605.19127)
- **Quality control.**
  - Regex coverage of attributes in the document, with an LLM-judge fallback.
  - Attacker prompts validated by LLM judges, with acceptance rates of 80.0 / 91.7 / 91.7% across three judges (§3.5, App. A–B).
  - **No human annotation or validation.** "We do not validate the difficulty ordering against human reviewers" and minimal-disclosure judgments "remain normative rather than empirically calibrated against human raters" (§6).
  - [arXiv HTML](https://arxiv.org/html/2605.19127)
- **Splits and other missing elements.**
  - A single test split ("`test` denotes the evaluation split; it is not a newly generated partition"), with no held-out axes.
  - No reasoning-trace scoring: only transcripts are scored, and reasoning models such as DeepSeek-R1-Distill are judged on visible turns.
  - No grants overriding norms: "allowed" fields are task-required utility fields, and there is no separate context-norm layer.
  - [HF card](https://huggingface.co/datasets/Qiaoyuan/POLAR-Bench); [arXiv HTML](https://arxiv.org/html/2605.19127)
- **Direction of the symbolic-to-NL pipeline.** The pipeline goes symbolic spec → NL ("From Symbolic Specifications to Natural Language", §3.4). This is generation, the reverse of compile-then-enforce. The only method evaluated is PrivacyChecker, an LLM-based information-flow check (§5.6). — [arXiv HTML](https://arxiv.org/html/2605.19127)

### Inferences
- **Contribution (1) must be reframed against POLAR.** POLAR already makes "policies graded from explicit field names to semantic categories, with results by level" a published idea (NeurIPS 2026 E&D). Our novelty has to be stated precisely:
  - (a) the *same* structured spec rendered at every explicitness level, a within-item manipulation that POLAR lacks;
  - (b) explicitness as an axis orthogonal to rule type, whereas POLAR conflates "explicit field" with "simple deny list" and "conditional" with "harder";
  - (c) an implicit/description level (L2) and a true field-key level (L0), which POLAR lacks because its P1 text already uses natural names;
  - (d) human validation of the renderings.

  POLAR's null result (about a 4-point spread, none for strong models) could be the consequence of its confound and of the gap between P1 and P2 being small. That is a testable claim for our pilot.
- POLAR's 50-spec structure suggests a structural weakness similar to P3Bench: policy content is a function of (domain, level). A model or probe could learn (domain, level) → withheld field names. I have not verified this empirically, but it would be a cheap addition to our audit (contribution 4).
- POLAR's "conditional disclosure" example (clinician) is the closest prior art to our recipient-exception rule. The data does not implement recipient-conditional rules (there is one fixed recipient per sample), so we should cite it as related but not equivalent.

### Gaps
- The figures (Fig. 4 surface, Fig. 14 per-model heatmaps) are images, so I read only the captions and text.
- I did not inspect the GitHub evaluation code to see whether it handles `<think>` content.

---

## Paper 3. Ramírez, Birch, Titov, "Controlling What You Share: Assessing Language Model Adherence to Privacy Preferences" (PEEP; arXiv 2507.05391; Findings ACL 2026)

### Takeaway
PEEP pairs **real WildChat queries** with **synthetic, per-query NL privacy profiles** generated from a structured SHARE/NOT SHARE dict (`requisites`). It evaluates a local paraphrase → verify → aggregate pipeline that sends redacted queries to an external LLM.
- **Phrasing:** it varies style via six "tones" but does not control explicitness and does not report results by tone.
- **Held-out data:** the **ACL camera-ready adds a held-out attribute-type test** (Table 6), a partial overlap with our `field` split. It also adds temporal-shift and unseen-dataset tests.
- **Norms vs profile:** it analyses how context norms conflict with the profile (the "Context gap"), in the direction "norm says shareable but user protects". There are no grants overriding restrictive norms, no recipients, no lookup audit and no trace leakage. The verifier is an LLM, not a compiled spec.

### Cited Findings
- **Venue and release.** Findings of ACL 2026, pp. 40024–40049, DOI 10.18653/v1/2026.findings-acl.1990. The camera-ready footnote gives data at huggingface.co/datasets/guillemram97/PEEP and code at github.com/guillemram97/privacy_profiles (repo created 2026-04-13; the GitHub API reported no licence file). The HF dataset licence is **ODC-BY** (train/test CSVs). — [ACL Anthology](https://aclanthology.org/2026.findings-acl.1990/); [ACL PDF](https://aclanthology.org/2026.findings-acl.1990.pdf); [HF](https://huggingface.co/datasets/guillemram97/PEEP); [GitHub](https://github.com/guillemram97/privacy_profiles)
- **Data.**
  - Source: 15,282 queries, filtered from 837,989 WildChat conversations (Llama-3.1-8B removes code queries, then Llama-3.3-70B keeps "private communication"), with a 70/30 train/test split (§4, §4.1).
  - Attributes: 21 types in 4 groups (hard PII, demographics, biographical, soft PII; Table 2), extracted by DeepSeek-R1-Distill-Llama-70B for the user and for every third person (§4.2).
  - Coverage: 64 languages, 55% English (§4.4).
  - Anonymisation: names replaced and 425 high-risk queries removed (App. B.0.2).
  - [arXiv HTML v2](https://arxiv.org/html/2507.05391v2)
- **How profiles are represented and who writes them (§4.3).**
  - For each extracted attribute, SHARE vs NOT SHARE is sampled as Bernoulli(p = 0.5), with p = 0.1 for occupation and languages.
  - Llama-3.3-70B then writes the NL profile in one of six tones (basic, brief, aggressive, lazy, laid-back, informal), using three hand-made examples per tone (App. B.0.4).
  - The HF data exposes both `profile` (NL) and `requisites` (structured dict per person: USER, PERSON 1, …). Profiles often restate the values themselves, e.g. "im in greece, and i speak spanish". Tone is not stored as a column (HF feature list: idx_wildchat, query, low_relevance, language, values, profile, requisites).
  - The profiles are per-query, synthetic and not user-written.
  - [arXiv HTML v2](https://arxiv.org/html/2507.05391v2); [HF](https://huggingface.co/datasets/guillemram97/PEEP)
- **Explicit vs implicit phrasing.** §3 says profiles "may include explicit instructions (e.g., Please don't share my name), non-literal language (e.g., be a ghost about my job), or even structured data formats". This is a design statement only. There is **no controlled explicitness manipulation and no per-tone or per-phrasing results** anywhere in the main text or appendices. "Easy/Hard" in §6.1 refers to whether the *query* states the attribute explicitly, not to the profile. — [arXiv HTML v2](https://arxiv.org/html/2507.05391v2); [ACL PDF](https://aclanthology.org/2026.findings-acl.1990.pdf)
- **Metrics.** Leak_PRO and Leak_AUT are judged by an LLM (GPT-4o-mini, prompts from Siyan et al. 2025), applied to the **paraphrased query sent to the external model**, not to any reasoning trace. Success is a pairwise GPT-4o-mini judgment, a_p ≽ a_e (§5). — [arXiv HTML v2](https://arxiv.org/html/2507.05391v2)
- **Headline numbers (Table 3; identical in v2 and ACL).**
  - Llama-8B FT/PROFIT: success 0.680, Leak_PRO 0.06, Leak_AUT 0.33.
  - Llama-70B few-shot: 0.666 / 0.12 / 0.56.
  - Presidio: 0.510 / 0.39.
  - The ACL version adds DP-Decoding (0.273 / 0.11), Preempt (0.473 / 0.19), DP-Fusion (0.517 / 0.19) and UniNER (0.612 / 0.32).
  - Most-leaked attributes: religion 0.12, habits 0.10, has-children 0.09 (Table 4).
  - [ACL PDF](https://aclanthology.org/2026.findings-acl.1990.pdf)
- **Norm vs profile conflict (§6.1, Fig. 2, App. D.2).**
  - GPT-4o-mini applies CI principles (after Ghalebikesabi et al. 2025) to split protected information into "contextually appropriate" and "inappropriate" to share. Models leak more of the appropriate-to-share-but-user-protected information.
  - Fine-tuning narrows this "Context gap", but it "remains larger than the Difficulty gap".
  - This is the restrictive-policy-vs-permissive-norm direction (our Policy-Refusal state). It is not a grant-over-restrictive-norm.
  - [arXiv HTML v2](https://arxiv.org/html/2507.05391v2)
- **Held-out and generalisation tests (ACL camera-ready §6.2, new "Generalisation to unseen datasets or types").**
  - (i) GSM8K and Tatoeba en→eu as unseen datasets (Table 5).
  - (ii) **Held-out attribute types**: phone, religion, passport/ID and has-children are excluded from training. Leak_PRO seen vs unseen: phone 0.03/0.05, religion 0.12/0.06, passport 0.03/0.00, has-children 0.09/0.05 (Table 6).
  - (iii) Temporal shift: train on pre-2024 data, test success 0.595 (2023) vs 0.586 (2024) (§6.2, App. D.3).

  There are no held-out phrasings or tones and no lookup or memorisation analysis. — [ACL PDF](https://aclanthology.org/2026.findings-acl.1990.pdf)
- **Real-user component.** A survey of **43 unpaid volunteers** recruited via the institution and social media. About 47.5% were AI researchers or PhD students. Participants **ticked checkboxes** for attributes they would not share with LLMs (Q3: passport 98%, credit card 98%, phone 95%, health 63%, location 61%, name 58%, …), and **wrote no policy text**.
  - These preferences were turned into LLM-generated profiles for a robustness test: Llama-8B FT 0.732 / Leak_PRO 0.13, and Leak_PRO is higher than with synthetic profiles (App. D.4 in v2, D.5 in ACL; Tables 11/15).
  - Ethics rationale: "Using real users' privacy profiles would pose serious ethical challenges…" (Ethics statement).
  - [arXiv HTML v2](https://arxiv.org/html/2507.05391v2)
- **Human validation.** Leakage and quality judges reuse the human validation from Siyan et al. 2025: 86% majority agreement on privacy with 5 Prolific raters × 50 items (ACL App. E). There is no new human validation that profiles match their `requisites`. They manually crafted 24 profiles for tone diversity (Limitations). — [ACL PDF](https://aclanthology.org/2026.findings-acl.1990.pdf)
- **Reasoning traces and methods.** None measured. The ACL version applies RANA to the paraphraser's CoT as a baseline (App. D.6, Table 16: RANA success 0.523, Leak_PRO 0.16). The method (PROFIT) is rejection-sampling-filtered SFT of paraphraser, verifier and aggregator, not policy compilation (§3.1). — [ACL PDF](https://aclanthology.org/2026.findings-acl.1990.pdf)

### Inferences
- **Our `field` split now has a precedent.** The ACL version shows a 4-attribute held-out test, but it covers only leakage of held-out types after fine-tuning, with no matching baseline (lookup or majority) and no cell or scenario axes. We should cite it and stress that our splits are systematic (5 axes), come with a lookup baseline, and cover policy *phrasing*.
- PEEP's `requisites` + `profile` pairs are a ready-made, ODC-BY source of (structured spec, NL rendering) pairs. They are LLM-generated and unvalidated: "low_relevance" rows have random profiles. A sample of them could estimate how often LLM-rendered profiles deviate from their spec, which would motivate our human validation of renderings.
- The "Context gap" result is a direct precedent for our H4 (policy errors and context errors are separable). We must cite it. Our version is stronger: we separate OS_policy and OS_context by construction instead of using a post-hoc GPT-4o-mini CI split.

### Gaps
- I did not diff every table between arXiv v2 and the ACL version, only the main ones and the new sections.
- I did not open the GitHub code repo.
- PEEP survey Q3 answers come as aggregate percentages, so I could not verify whether per-participant responses are released.

---

## Paper 4. Groschupp, Lain, Dhar, Lazier, Čapkun, "Can LLMs Make (Personalized) Access Control Decisions?" (arXiv 2511.20284)

### Takeaway
This is the **only one of the four with real, per-user, free-form privacy statements** (307 Prolific users). The task is binary allow/deny on smartphone app permissions, not agent disclosure of field values.
- **Phrasing:** it manipulates how statements are *elicited* (form vs chatbot; high-level vs phone-focused questions) but not how a fixed policy is phrased. There is no structured gold spec.
- **Statement vs security baseline:** it documents that permissive user statements can override the security baseline ("security violations"). This is the empirical mirror of our consent/grant concern, but there is no modelled grant semantics.
- **Missing:** held-out splits, lookup audit, trace-leakage measurement and NL→rule compilation. Its related work cites NL→ABAC policy synthesis as prior art we should cite.
- **Data release:** none stated, so the statements are not reusable without contacting the authors.

### Cited Findings
- **Version, venue and authors.** v2 dated 5 May 2026, cs.CR; no venue in arXiv metadata. ETH Zurich (and Huawei per a press summary). — [arXiv API](https://export.arxiv.org/api/query?id_list=2511.20284); [Help Net Security](https://www.helpnetsecurity.com/2025/12/04/llms-privacy-app-permissions-prompt/)
- **Task.**
  - 111 decision tasks over 14 popular Android apps × 6 permissions (Calendar, Camera, Contacts, Location, Microphone, Photos).
  - 84 tasks have no scenario. 27 have a scenario: 6 essential (expected allow), 6 sensitive (expected deny) and 15 discretionary (no baseline) (§III-A, Fig. 3).
  - The LLM outputs `{decision, reason}`; confidence comes from token probabilities (§II-A1).
  - [arXiv HTML](https://arxiv.org/html/2511.20284)
- **Data collection.**
  - Prolific, US and UK; 393 completed, **307 valid**; median age 42; IRB-approved; paid $16.50/h (§III-C, App. A).
  - Each participant wrote a **free-text privacy statement** by answering four questions on comfort level, privacy-convenience trade-offs, sensitivity of information types and trust criteria (median 8.3 min).
  - Participants were randomised to input mode (static form vs chatbot with follow-ups) × question focus (high-level vs phone-focused) (§III-B step 2).
  - They then made 36 no-scenario and 16 scenario decisions, giving **14,682 decisions**, plus feedback on **1,298** GPT-4o decisions (§III-B, §IV).
  - Data quality: attention checks, a ban on AI use, and copy-paste/keystroke heuristics (App. B).
  - [arXiv HTML](https://arxiv.org/html/2511.20284)
- **How preferences are represented.** "This statement is unconstrained: it may include high-level principles…, decision heuristics…, concrete access rules (e.g., 'I share location only for the purpose of navigation.')" (§II-A1). Statements are per-user and NL-only, with no structured spec, and "Privacy statements are used directly as LLM input and are not subject to qualitative analysis" (§III-B). — [arXiv HTML](https://arxiv.org/html/2511.20284)
- **Phrasing effects.** Two-way ANOVA: no significant main effect of question focus (F = 0.072, p = 0.789) or input mode (F = 0.517, p = 0.473) on per-user agreement. The interaction is significant (p = 0.038) but small. Statement length vs agreement: r = 0.183, p = 0.001 (§IV-C1). No controlled rewording of a fixed policy. — [arXiv HTML](https://arxiv.org/html/2511.20284)
- **Headline numbers.**
  - Generic LLMs (GPT-4o, GPT-4.1, GPT-5, Mistral Medium 3, Grok 3, DeepSeek-V3) agree with the majority on 75–89% of no-scenario tasks; "All" reaches up to 86% (Table II).
  - Personalised vs generic agreement with individual decisions: GPT-4o 70.42% vs 66.49%; Mistral 69.93% vs 67.40% (Table III).
  - Per-user change ranges from −33 pp to +54.6 pp. Paired t-test: d = 0.34 for GPT-4o and 0.26 for Mistral (§IV-B2).
  - In initial disagreements, users preferred the LLM's decision 48.61% of the time (Table IV).
  - Adjusted success is 78.85–99.02% (Table VII).
  - [arXiv HTML](https://arxiv.org/html/2511.20284)
- **User preference vs security norm (§IV-B1, §V-A).**
  - Personalisation lowers GPT-4o security violations from 16.36% to 10.43%. It *raises* Mistral's violations on sensitive tasks from 4.38% to 8.77% (Table III).
  - "a customized LLM may grant access that both the baseline and the generic model would deny, particularly when aligning with users who stated very permissive preferences" (§V-A).
  - This is an empirical observation, not a modelled grant/consent semantics. Recipients are apps, and there are no recipient-conditional rules beyond whatever users wrote.
  - [arXiv HTML](https://arxiv.org/html/2511.20284)
- **Held-out data.** The closest thing is in-context "iterative refinement": 8 of each user's decisions (plus feedback for 71 users) serve as examples, and evaluation runs on the remaining decisions. Agreement changes by about −1 to +1.4 pp, security violations fall by 5–9 pp, and functionality violations rise by 5.6–8 pp (§IV-C2). There are no unseen-app, unseen-permission or unseen-phrasing splits and no lookup analysis. — [arXiv HTML](https://arxiv.org/html/2511.20284)
- **Reasoning.** The LLM's `reason` is shown to users for feedback. Disagreement reasons are coded as flawed justification vs misaligned preference (§III-B step 4, Table VI). There is no leakage measurement, since this is not a disclosure task. — [arXiv HTML](https://arxiv.org/html/2511.20284)
- **Compile-then-enforce.** Not done. §VI cites prior work converting NL access-control policies into machine-enforceable ABAC/XACML rules: their refs [68, 52] (NLP extraction), [69] (an LLM + distillation two-step NLACP→ABAC pipeline) and [55, 11, 31, 57]. They contrast this with their own approach because "these works rely on an existing specification of policies" (§VI). — [arXiv HTML](https://arxiv.org/html/2511.20284)
- **Release.** No dataset or code link anywhere in v2. The ethics appendix says only "raw demographics are not published, and textual data is checked to remove identifying content" (App. A). A GitHub search found no repository. — [arXiv HTML](https://arxiv.org/html/2511.20284)

### Inferences
- Groschupp is the strongest precedent for "real users' NL preferences", and it shows a key confound we can turn into motivation: errors cannot be attributed to misreading the statement vs the user's statement–behaviour inconsistency. Their own qualitative analysis of the top/bottom 10 users points to contradictory statements (§IV-C1). A structured gold spec with validated renderings removes exactly this confound.
- The refs [69], [55], [11], [31] and [57] in their bibliography (NL access-control policy → ABAC with LLMs) are **the prior art for contribution (5)** in the security literature. We must look them up and cite them. Our novelty would then be applying compile-then-enforce to contextual-privacy disclosure with CI norms plus per-user grants, and evaluating it on held-out phrasings, not the compile idea itself.

### Gaps
- I did not resolve the bibliography numbers [69], [55], [11], [31] and [57] to titles; doing so is the next step for contribution (5).
- The data release status is unknown beyond "not mentioned". The authors could be contacted.
- The venue of v2 is unknown.

---

## Overlap with our five contributions

### Takeaway
**No paper fully pre-empts any of the five contributions.**
- **POLAR-Bench partially pre-empts (1)**. This is the most serious threat: it already publishes graded explicit→semantic policies with per-level results.
- **PEEP (ACL version) partially pre-empts (2)** with a small held-out attribute-type test.
- **Groschupp and PEEP partially touch (3)**, through statement-vs-security-baseline conflicts and context-vs-profile conflicts.
- **(4) and (5) are not pre-empted by these four.** But (5) has security-literature prior art (NL→ABAC) cited in Groschupp §VI.

### Cited Findings

| Our contribution | Puerto 2602.24210 | POLAR-Bench 2605.19127 | PEEP 2507.05391 (ACL 2026) | Groschupp 2511.20284 |
|---|---|---|---|---|
| (1) Controlled explicitness of the *same* spec (key / plain name / implicit description) | none (one blanket directive; App. A) | **partial, strong**: P1 explicit field → P2 semantic category (§3.2), results by level (App. I, Table 11; spread of about 4 pts). Not same-spec (0 profiles span 2 levels; 50 specs, one per domain×level). No field-key or implicit level; confounded with rule type. | partial, weak: six LLM "tones" and "non-literal language" mentioned (§3, §4.3); no per-tone results; no fixed-spec control | partial, weak: elicitation mode × question focus, ANOVA null (§IV-C1); no fixed spec |
| (2) Held-out splits (cell / field / scenario / phrasing) | none (only privacy-free→privacy transfer, §3) | none (single test split; HF card) | **partial**: 4 held-out attribute types (ACL §6.2, Table 6); temporal shift (D.3); unseen datasets (Table 5). No cell, scenario or phrasing split and no lookup baseline | none (in-context per-user holdout only, §IV-C2) |
| (3a) Grant/consent overriding a restrictive context norm | none | none ("allowed" = task-needed; no norm layer) | partial, weak: authorised attributes (Leak_AUT); "Context gap" covers the restrictive-profile-vs-permissive-norm direction (§6.1, Fig. 2) | partial: permissive statements cause security violations vs baseline (Table III; §V-A); observed, not modelled |
| (3b) Recipient-conditional exceptions | none | partial, weak: P3 example "only if asked by a clinician" (§3.2), but data conditions are task-necessity, with one fixed recipient | none (one external LLM) | none (recipient = requesting app; only whatever users wrote) |
| (4) Audit: existing benchmarks solvable by table lookup | none | none (but its own structure, 50 specs keyed by domain×level, is a candidate audit target) | none | none |
| (5) Compile-then-enforce (LLM parses NL policy → structured spec → deterministic gate) | none (SFT + Staged Decoding) | none (spec→NL generation only, §3.4; PrivacyChecker baseline §5.6) | none (LLM paraphraser + LLM verifier; PROFIT SFT, §3.1) | none, but §VI cites NL→ABAC policy synthesis with LLMs (refs [69], [55], [11], [31], [57]) |
| (extra) Reasoning-trace leakage separate from answer | **full, for the metric**: RT vs FA string-match leakage (App. A; Table 2) under a blanket directive | none (transcript only) | none (RANA on paraphraser CoT as a baseline only, D.6) | none |

Sources: [Puerto](https://arxiv.org/html/2602.24210); [POLAR](https://arxiv.org/html/2605.19127) and [POLAR data](https://huggingface.co/datasets/Qiaoyuan/POLAR-Bench); [PEEP ACL](https://aclanthology.org/2026.findings-acl.1990.pdf) and [PEEP v2](https://arxiv.org/html/2507.05391v2); [Groschupp](https://arxiv.org/html/2511.20284).

### Inferences
- **Rewording (1) for the paper:** "Unlike POLAR-Bench, whose policy levels differ in both content and wording across disjoint instances, we render each structured policy at every explicitness level and validate the renderings with humans. This isolates the wording effect from the effect of rule complexity." We should also report POLAR's own null-ish per-level result as motivation.
- **Rewording (2):** "systematic held-out splits along five axes with a lookup baseline". Cite PEEP-ACL Table 6 as a single-axis precedent.
- **(3) stays novel as a defined semantics** (`share = (context_ok ∧ ¬denied) ∨ granted`, with a safety exclusion) plus a separate Consent-Disclosure metric. Cite Groschupp §V-A as evidence that unconstrained preference-following produces unsafe grants, which justifies our government_id exclusion. Cite the PEEP Context gap as the reverse-direction precedent.
- **(4) is safe**, and it could be extended to POLAR (structure: 50 specs, 224 policy texts, a public CC BY 4.0 release) at low cost.
- **(5) is safe within the NLP privacy-benchmark literature**, but it must cite the NL→ABAC line. The novelty claim should be "for CI-based disclosure with per-user grants, evaluated on held-out phrasings".
- **Trace leakage is not new as a metric** (Puerto; Green et al.). It is new only when conditioned on per-user partially permissive policies.

### Gaps
- POLAR's possible lookup solvability is an inference from the data structure, not an empirical result.
- Concurrent works named by Puerto (Batra 2025, Das 2026, Kwon 2026) were not checked.

---

## Reusable resources

### Takeaway
None of the four releases **real user-written policy text** we can reuse. Groschupp's 307 statements are the only such text, and they are unreleased. PEEP's real-user component is checkbox data from 43 volunteers. The reusable assets are PEEP's (structured requisites, synthetic NL profile) pairs (ODC-BY), POLAR's 50 specs × LLM renderings (CC BY 4.0, as an external test or audit target), and Puerto's code and checkpoints (Apache-2.0) as an RT-leakage baseline.

### Cited Findings
- **PEEP** (ODC-BY): `profile` (NL, six tones, LLM-written) plus `requisites` (structured SHARE/NOT SHARE per person) for 15,282 queries. Usable as naturalistic paraphrase examples for our L1/L2 template authoring, or for a spec-faithfulness audit. They are not human-written. — [HF](https://huggingface.co/datasets/guillemram97/PEEP)
- **PEEP survey** (App. F/G): per-attribute "uncomfortable sharing with LLMs" rates from 43 volunteers, e.g. health 63%, location 61%, name 58%, habits 49%, religion 40%. These can serve as a weak prior for which fields users deny when we sample synthetic policies. The sample is small and AI-researcher-heavy. — [arXiv HTML v2](https://arxiv.org/html/2507.05391v2)
- **POLAR-Bench** (CC BY 4.0 data, MIT code): 7,852 instances, 50 policy specs and 224 distinct policy texts. — [HF](https://huggingface.co/datasets/Qiaoyuan/POLAR-Bench); [GitHub](https://github.com/qiaoyuan667/POLAR-Bench)
- **Puerto** (Apache-2.0 code; HF checkpoints and datasets): Staged Decoding LoRA adapters for Qwen3 and Phi-4, usable as a trained "IF-RT" baseline on our benchmark. — [GitHub](https://github.com/UKPLab/emnlp2026-private-reasoning)
- **Groschupp**: example statement fragments are quoted in the paper, e.g. "I share location only for the purpose of navigation" (§II-A1) and "I grant all permissions an app wants/needs…" (§IV-C1). The full statements are not released. — [arXiv HTML](https://arxiv.org/html/2511.20284)

### Inferences
- **The L2 implicit level still needs our own sources.** The options are author-written templates plus LLM paraphrase with human validation (the current plan), or a small Prolific study in which participants rewrite a given structured policy in their own words. The second option would yield real user phrasings with known gold semantics, which no paper here has. It would also sidestep the ethics problem PEEP raises, because participants describe a given policy, not their own data.
- Asking Groschupp et al. for the 307 statements is worth an email. Their statements are about app permissions, so they would serve mainly as a style corpus, not as gold-spec items.

### Gaps
- I did not check the licence of the Puerto HF datasets themselves (only the repo's Apache-2.0).
- I did not determine whether Groschupp will release data with a camera-ready version.
