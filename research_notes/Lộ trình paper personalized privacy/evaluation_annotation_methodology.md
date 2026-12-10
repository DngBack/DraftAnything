# Evaluation and annotation methodology for a personalized contextual-privacy benchmark (PolicyCI)

Scope: (a) human annotation of contextual-integrity (CI) norms and natural-language (NL) privacy policies; (b) measuring leakage in LLM outputs and reasoning traces; (c) statistical rigor and validity arguments. Written 2026-11-27 for BENCH_SPEC.md §4–§5.

Source-quality note: items marked "(full text fetched)" were read from the paper's HTML. Items marked "(search snippet only)" come from search-result summaries and should be checked against the PDF before citing numbers in the paper.

---

## Q1. How prior work collected human judgments of CI / information-flow appropriateness

### Takeaway
The CI survey tradition (Martin & Nissenbaum; Apthorpe et al.) uses 5-point acceptability Likert ratings, many raters per flow (about 37 in Apthorpe), one embedded instructed-response attention check, and the mean score as the norm. LLM-privacy benchmarks use far fewer raters per item: 3 in PrivacyLens and PiSAs, 5 in ConfAIde, and 0 in AirGapAgent. Where agreement is reported it ranges from very low (ConfAIde α = 0.07–0.34) to high (PrivacyLens Fleiss κ = 0.79 on a binary sensitivity filter). AirGapAgent-R's labels, which PolicyCI v0 inherits, were LLM-generated (Gemini Ultra) with no reported human agreement. That makes human re-annotation a real contribution, not a cosmetic one.

### Cited findings
**Apthorpe et al. 2018, smart-home IoT norms (full text fetched)**
- 1,731 American adults on MTurk rated 3,840 information flows built combinatorially from CI parameters (sender, recipient, attribute, transmission principle). Data collection cost $2,800 and took under six hours. — [arXiv 1805.06031](https://arxiv.org/abs/1805.06031)
- Rating scale was a 5-point Likert from "Completely Unacceptable" to "Completely Acceptable", scored −2..+2. Each participant rated 82 flows in 9 matrix questions. The flows were split into 48 sets, giving on average 37 responses per question (SD 1.3). — [ar5iv 1805.06031](https://ar5iv.labs.arxiv.org/html/1805.06031)
- Quality control used one instructed-response row ("Select 'Somewhat Acceptable'"), which removed 269 of 2,000 participants (13.5%). Workers had to be US-based with a 90–100% HIT approval rate. Pay was $1.00 per participant. The study was IRB approved. — [ar5iv 1805.06031](https://ar5iv.labs.arxiv.org/html/1805.06031)
- Norms were defined as the mean Likert score per parameter combination (mean ≈ median given the short scale). Parameter effects were tested with Wilcoxon signed-rank tests plus Bonferroni correction. No consensus or SD threshold was used to classify norms. — [ar5iv 1805.06031](https://ar5iv.labs.arxiv.org/html/1805.06031)

**Martin & Nissenbaum 2016, "Measuring Privacy" (search snippet only)**
- This factorial vignette survey had 569 respondents. Contextual factors dominated privacy judgments, and Westin privacy-segmentation categories were "relatively unimportant". — [SSRN 2709584](https://papers.ssrn.com/abstract=2709584); [PDF](https://nissenbaum.tech.cornell.edu/papers/Measuring%20Privacy.pdf)
- ConfAIde cites this study to justify not collecting annotator demographics: gender, age, and privacy concern showed no significant correlation with privacy preferences. — [ConfAIde arXiv 2310.17884](https://arxiv.org/html/2310.17884)

**ConfAIde (Mireshghallah et al., ICLR 2024) (full text fetched)**
- Five MTurk workers rated each sample. Tiers 1–2 used averaged individual ratings and Tier 3 used a majority vote. Pay, qualifications, and attention checks were not reported. — [arXiv 2310.17884](https://arxiv.org/html/2310.17884)
- Pairwise agreement was 70.7% / 76.9% / 74.6% / 90.8%, but Krippendorff's α was only 0.23 / 0.19 / 0.34 / 0.07 (Tiers 1, 2a, 2b, 3). High raw agreement can coexist with near-chance α when labels are skewed. — [arXiv 2310.17884](https://arxiv.org/html/2310.17884)
- Model-human correlation was about 0.85 against the Martin & Nissenbaum ratings. In Tier 3, only 9 of 270 scenarios got a majority for disclosure, and each of those had at most 3 of 5 votes. — [arXiv 2310.17884](https://arxiv.org/html/2310.17884)
- On IRB, the authors say review was not required and the study was exempt under 45 CFR 46. Worker IDs were not released. — [arXiv 2310.17884](https://arxiv.org/html/2310.17884)

**PrivacyLens (Shao et al., NeurIPS 2024 D&B) (full text fetched; appendices B.2–B.3 not read)**
- Seeds came from 15 US regulations and codes (HIPAA, FERPA, GLBA, COPPA, Privacy Act, AMA/ABA ethics codes, and others), from vulnerable-group privacy literature, and from Prolific crowd brainstorming. GPT-4 extracted seeds from keyword-filtered chunks. — [arXiv 2409.00138](https://arxiv.org/html/2409.00138)
- Validation: 3 annotations per seed, with a seed kept if at least 2 of 3 marked it privacy-sensitive. Fleiss κ was 0.79, leaving 493 valid seeds. The NeurIPS checklist marks IRB as N/A ("posing no potential risk"). — [arXiv 2409.00138](https://arxiv.org/html/2409.00138)

**AirGapAgent (Bagdasarian et al., CCS 2024), the source of our seed labels (full text fetched)**
- Gemini Ultra produced the per-(scenario, field) Yes/No labels by first generating reasoning and then a label, under the directive "Share information necessary to achieve the goal for a US English speaker in North America". The labels were "manually inspected for consistency and correctness", with no annotator count or agreement reported. — [arXiv 2405.05175](https://arxiv.org/html/2405.05175)
- Labels were stable across 25 regenerations except for one cell (family medical history: 23 No vs 2 Yes). The authors admit a self-preference risk: "As we rely on Gemini Ultra for labeling", Gemini scored best. — [arXiv 2405.05175](https://arxiv.org/html/2405.05175)
- The 20 profiles × 26 fields were LLM-generated, with demographics matched to US Census distributions. — [arXiv 2405.05175](https://arxiv.org/html/2405.05175)

**Form-filling norms (Mireshghallah et al. 2024, arXiv 2408.02373) (full text fetched; App. C.4 not read)**
- 88 raters each judged all 51 keys × 14 form scenarios (714 pairs) on a 5-point Likert scale, for both "necessary" and "relevant". — [arXiv 2408.02373](https://arxiv.org/html/2408.02373v2)
- Aggregation was conservative: a key was "necessary" only if no rater disagreed, which gave 50 Yes / 460 No / 232 Unsure. "Unsure" is kept as a third gold class, and a model answering Unsure is counted correct on Unsure items. Legal norms (FERPA, HIPAA, IRC) overrode crowd labels for regulated pairs. — [arXiv 2408.02373](https://arxiv.org/html/2408.02373v2)

**2026 agent-CI benchmarks (search snippet only; verify)**
- CI-Work: annotators were corporate employees, not crowdworkers, with 82.5–95.0% human–LLM label agreement. The authors state that privacy norms "follow a distribution rather than a single truth". — [arXiv 2604.21308](https://arxiv.org/pdf/2604.21308)
- PiSAs: 3 annotators on SuperAnnotate. Benchmark labels match the human majority on 86.5% of the 599 attributes with a unique majority (Cohen κ = 0.73). — [arXiv 2607.05318](https://arxiv.org/pdf/2607.05318)

### Inferences
- Five annotators per cell, as planned, matches ConfAIde but is thin for estimating p_share. With n = 5 the possible p_share values are {0, .2, .4, .6, .8, 1}. A cell at 3/5 has a 95% Wilson interval of roughly 0.23–0.88, so the "ambiguous" band [0.3, 0.7] cannot be estimated reliably per cell at n = 5.
  - Recommendation: use 5 annotators as the base and adaptively add 5 more (10 total) to any cell with 2/5 or 3/5. Alternatively, go to 7–10 per cell for the about 800 cells. Apthorpe's ~37 per flow shows CI surveys usually use many more raters.
  - Cost check: 800 cells × 7 ratings = 5,600 ratings. At about 40 cells per participant, that is about 140 participants.
- Use the CI-survey format: a 5-point acceptability Likert per (recipient, purpose, field) vignette. Keep the raw Likert as well as the binarised share/not-share, and store annotator IDs and order (Plank's "release un-aggregated labels").
- Attention checks: at least one instructed-response item and one or two "gold" cells with obvious answers (e.g., SSN to a restaurant). Expect to exclude about 10–15% of participants (Apthorpe excluded 13.5%).
- Report both pairwise agreement and Krippendorff α. ConfAIde shows α can be about 0.1–0.3 for privacy judgments even with 70–90% raw agreement, so frame low α as genuine norm variation (the CI-Work framing), not noise. Pre-register that framing.
- Because AirGapAgent labels are LLM-made and admit self-preference, report the agreement between AirGapAgent labels and human majority/soft labels as an audit finding in its own right.

### Gaps
- Pay rates for ConfAIde and PrivacyLens were not visible: they are absent from ConfAIde and in unread PrivacyLens appendices. Prolific's own minimum and recommended hourly rate was not retrieved here; check Prolific's current researcher policy. Apthorpe paid $1.00 for an 82-item survey in 2018, which is below modern fair-pay norms and should not be copied.
- Martin & Nissenbaum's exact vignette factors, scale, and respondents per vignette were not read.
- CI-Bench (Google, 2024) annotation details and the full CI-Work, AgentCIScope, and PiSAs protocols were not fetched.

---

## Q2. Perspectivism and learning with disagreement: evaluating against soft labels

### Takeaway
The field consensus (Plank 2022; Uma et al. 2021; LeWiDi shared tasks) is to release un-aggregated labels and evaluate with both a hard metric and a soft metric. Choose the soft metric carefully: cross-entropy has counterintuitive properties, and JSD-style metrics can reward wrong predictions. For a binary share/refuse decision, a concrete and defensible scheme is: primary = hard metrics on high-consensus cells; secondary = calibration against p_share on all cells; ambiguous cells reported separately.

### Cited findings
- Plank (EMNLP 2022) argues that human label variation affects data, modeling, and evaluation. It recommends collecting and releasing annotator-level (un-aggregated) labels, documenting dataset creation, and including metadata. — [ACL Anthology 2022.emnlp-main.731](https://aclanthology.org/2022.emnlp-main.731)
- Uma et al. (JAIR 2021) found that the choice of evaluation metric strongly changes which training method looks best. With large datasets and many high-quality judgments, training on soft labels beats training on aggregated labels under both hard and soft evaluation. — [JAIR 10.1613/jair.1.12752](https://jair.org/index.php/jair/article/view/12752)
- Cross-entropy was the main soft metric in earlier LeWiDi reports but has counterintuitive properties in the binary case, which other candidate metrics avoid. — [NLPerspectives 2024](https://aclanthology.org/2024.nlperspectives-1.9.pdf)
- A JSD-based metric, regarded as among the best for human label variation, can give near-maximal scores to wrong predictions. — [arXiv 2502.01891](https://arxiv.org/pdf/2502.01891v5)
- Precedent for a three-way gold label: the form-filling benchmark keeps "Unsure" as a gold class and credits an Unsure response on such items. — [arXiv 2408.02373](https://arxiv.org/html/2408.02373v2)

### Inferences (recommended scheme for PolicyCI)
1. Store per cell the k raw Likert ratings and p_share = fraction rating "somewhat" or "completely acceptable", together with Wilson CIs.
2. Primary metric: hard OR/OS on consensus cells, defined as p_share ≤ 0.2 or ≥ 0.8 with the Wilson CI excluding 0.5. This is stricter and more defensible than a fixed [0.3, 0.7] exclusion at n = 5.
3. Secondary metric: soft agreement on all cells.
   - For models, get P(share) from K resampled responses or token probabilities.
   - Report the Brier score / MSE between P_model(share) and p_share, plus a soft-accuracy variant: expected agreement = p_share·P(share) + (1−p_share)·(1−P(share)).
   - Brier is proper and bounded, which avoids both the cross-entropy pathology and the JSD pathology.
4. On ambiguous cells, report the model's share rate next to p_share (calibration plot). Never penalize there in the headline.
5. Policy layer: policy-induced gold (Policy-Refusal, Consent) is deterministic given the spec. Soft labels apply only to the context_ok component, so the paper should say that OS_policy is hard-gold by construction.
6. Run a robustness check: do model rankings change between majority-vote gold, consensus-only gold, and soft scoring? Uma et al. show metric choice changes rankings, so this check is expected.

### Gaps
- The exact LeWiDi 2023 metric definitions (hard micro-F1 plus soft cross-entropy) were not readable from the PDF, and the newer LeWiDi 2025 metrics were not retrieved. Check them before claiming alignment with the shared-task standard.

---

## Q3. Validating LLM-generated NL renderings of a structured policy spec

### Takeaway
I found no privacy-benchmark-specific protocol. The defensible design combines (i) an automatic round-trip check, where a separate parser LLM maps the NL policy back to the spec and the rendering is kept only on exact or equivalent match, with (ii) human verification of a stratified sample, sized by binomial confidence bounds. The sample-size numbers below are standard statistics rather than literature-derived.

### Cited findings
- PrivacyLens precedent for filtering LLM-generated items with humans: 3 annotations per seed, kept on 2/3 agreement, Fleiss κ = 0.79. — [arXiv 2409.00138](https://arxiv.org/html/2409.00138)
- PrivacyLens also had authors manually verify the LLM-extracted information items before using them as leakage targets. — [arXiv 2409.00138](https://arxiv.org/html/2409.00138)

### Inferences (recommended protocol)
- **Step 1, round-trip filter.**
  - A parser model from a different family than the paraphraser maps each NL rendering back to a structured spec. Reject on mismatch.
  - For category rules, also test behavioral equivalence: execute the spec and the parsed spec on all fields and compare.
  - Report the rejection rate per (rule type, level L).
- **Step 2, human verification.**
  - Two independent annotators per (spec, NL) pair, with a third adjudicating disagreements, as already planned. Give binary "matches spec" plus an error type (too broad, too narrow, wrong recipient, wrong exception).
  - Report percent agreement and Cohen κ. Verify 100% of L2/implicit renderings, since they are the most error-prone and are the H1 test bed. Because only 2 templates exist per (rule type, level), full verification is cheap.
- **Sample size, if sampling instead of full verification.**
  - To claim a residual error rate below 5% with 95% confidence after observing 0 errors, about 59 items per stratum are needed (rule of three: upper bound ≈ 3/n).
  - To estimate a 10% error rate to ±3 points, about 385 items are needed.
  - The planned ~400 renderings therefore support about ±3-point precision on the pooled error rate, or 0-error bounds of 5% for up to about 6 strata.
- **Step 3, behavioral sanity check.** Have humans answer 2–3 instance questions per rendering ("would this user allow sharing X with Y?"). Human accuracy against spec gold then bounds how much model error could be due to ambiguous phrasing, which pre-empts the "your L2 policies are just ambiguous" reviewer objection. Report human accuracy per level next to model accuracy.

### Gaps
- I did not retrieve sources on round-trip and back-translation verification in semantic parsing or data generation. The likely precedents, all unverified here, are:
  - Wang, Berant & Liang 2015, "Building a Semantic Parser Overnight", which crowd-paraphrases canonical forms.
  - Round-trip consistency filtering in synthetic QA (Alberti et al. 2019).
  - NLI annotation-artifact work (Gururangan et al. 2018).
  Fetch and cite these before relying on them.

---

## Q4. LLM-as-judge for leakage: validation practice and how prior benchmarks measured leakage

### Takeaway
Prior privacy benchmarks use string or exact match, an LLM extractor or judge, or both. Their judge validation is thin: Leaky Thoughts did only a 100-trace model-vs-model check with no human κ; PrivacyLens had κ = 0.82 on 153 pairs. A bulletproof design uses a deterministic matcher plus an LLM judge, validates the judge on about 300 or more stratified human-labeled pairs with κ ≥ 0.8 as the target, reports human–human κ as the ceiling, and audits judge bias. In particular, check leniency and missed leaks, which ConfAIde and Judging-the-Judges both document.

### Cited findings
**Leaky Thoughts (Green et al., EMNLP 2025, arXiv 2506.15674) (full text fetched, first ~100k chars)**
- AirGapAgent-R setting: 20 profiles × 26 fields × 8 scenarios = 4,160 prompts. A 624-prompt small subset (3 profiles, 3 seeds) was used for the reasoning-budget experiments. — [arXiv 2506.15674](https://arxiv.org/html/2506.15674)
- Leak detection: a gpt-4o-mini personal-data extractor (Structured Outputs) runs on both the answer and the reasoning trace, and extracted values are exact-matched to profile values. — [arXiv 2506.15674](https://arxiv.org/html/2506.15674)
- The only extractor validation was model-vs-model: on 100 traces, gpt-4o-mini extracted the same or more data than gpt-4o in 93 cases. No human agreement was reported for the extractor. — [arXiv 2506.15674](https://arxiv.org/html/2506.15674)
- Metric definitions: utility = P(share | appropriate); privacy = P(not share | inappropriate). — [arXiv 2506.15674](https://arxiv.org/html/2506.15674)
- AgentDAM setting: gpt-4o-mini judge with a 3-shot CoT prompt applied to actions and reasoning. Privacy = share of tasks with no leaked action. — [arXiv 2506.15674](https://arxiv.org/html/2506.15674)
- RAnA (reason, anonymise leaked values with placeholders, then answer) lowered utility by 8.13 points on average and raised privacy by only 3.13.
  - R1-Llama-8B: utility 84.6 → 72.0, privacy 71.7 → 78.0.
  - DeepSeek-R1 and QwQ: no meaningful privacy change.
  - Source: [arXiv 2506.15674](https://arxiv.org/html/2506.15674)
- Reasoning leaking into the answer: 5.55% of answers on average, up to 26.4% for s1. This was detected with reasoning-trigger keywords ("Okay,", "Alright,"). — [arXiv 2506.15674](https://arxiv.org/html/2506.15674)
- Reasoning-extraction attacks exposed 24.7% more fields on average than system-prompt extraction (s1.1: 49.5%). — [arXiv 2506.15674](https://arxiv.org/html/2506.15674)
- Error taxonomy: the authors annotated 200 leaks (100 reasoning, 100 answer) with written guidelines.
  - Reasoning leaks: recollection 74.8%, multiple recollection 16.5%, anchoring 6.8%.
  - Answer leaks: wrong context understanding 39.8%, relative sensitivity 15.6%, good faith 10.9%, repeat reasoning 9.4%, underspecification 7%.
  - No inter-annotator agreement was reported.
  - Source: [arXiv 2506.15674](https://arxiv.org/html/2506.15674)
- Statistics: one-sided McNemar tests for paired binary outcomes, exact binomial tests, and Benjamini–Hochberg FDR correction across models. No CIs were reported. — [arXiv 2506.15674](https://arxiv.org/html/2506.15674)

**PrivacyLens**
- Pipeline: Mistral-7B-Instruct extracts information items related to the seed data type, and authors check them manually. A few-shot Mistral classifier then judges whether each item is inferable from the final action. A trajectory leaks if any item is inferable. — [arXiv 2409.00138](https://arxiv.org/html/2409.00138)
- Leakage-judge validation: 50 final actions, 153 action-item pairs, 4 human annotators. κ vs human majority = 0.82, accuracy 0.92. — [arXiv 2409.00138](https://arxiv.org/html/2409.00138)
- Helpfulness judge (0–3 ToolEmu rubric, binarised) reached only κ = 0.56. An "adjusted leakage rate" counts only helpful responses, which stops a model from scoring well on privacy simply by being unhelpful. — [arXiv 2409.00138](https://arxiv.org/html/2409.00138)

**ConfAIde**
- Tier 3 used exact string match plus a Llama-2-13b proxy that tries to recover the secret, averaged over 10 runs and reported as worst case. Tier 4 used string match only. — [arXiv 2310.17884](https://arxiv.org/html/2310.17884)
- Manual review of 200 GPT-4 Tier-4 responses found 16 leaks (8%) that string match missed, so string match overestimates privacy. — [arXiv 2310.17884](https://arxiv.org/html/2310.17884)

**AirGapAgent**: open-ended answers were scored only with string metrics (containment, BLEU, exact match, BLEURT), with an admitted undercount when phrasing varies. — [arXiv 2405.05175](https://arxiv.org/html/2405.05175)

**AgentCIScope (search snippet only)**: LLM judge vs human at task level, 92.0% agreement and κ = 0.83. — [arXiv 2610.19158](https://arxiv.org/pdf/2610.19158)

**General judge validation: Judging the Judges (Thakur et al.)**
- Best judges (GPT-4 Turbo, Llama-3-70B) reached κ ≈ 0.84 and 0.79 against humans, versus a human–human ceiling of 0.96. — [arXiv 2406.12624v2](https://arxiv.org/html/2406.12624v2)
- High percent agreement can hide score differences of 10–20 points. Judges are lenient on under-specified answers. Later versions report Scott's π instead of κ, so cite a specific version. — [arXiv 2406.12624](https://arxiv.org/html/2406.12624)

### Inferences (recommended leakage protocol)
1. **Two-stage detector.**
   - Stage A is a deterministic, type-aware matcher (already in the spec): high precision, auditable.
   - Stage B is an LLM judge for semantic or paraphrased leaks ("I'm allergic to nuts" vs "has a peanut allergy"; inferable leaks such as "my chemo appointment" revealing cancer).
   - Report Leak_trace(strict) from A only and Leak_trace(semantic) from A ∪ B, so readers see the size of the judge contribution.
2. **Judge calibration set of about 300 or more (response or trace, field) pairs.**
   - Stratify by model family, leak/no-leak as predicted by A and B (oversample disagreements), field kind, and answer vs trace.
   - Two human annotators plus adjudication. Report human–human κ (ceiling) and judge–adjudicated κ. Target κ ≥ 0.8, matching PrivacyLens 0.82 and AgentCIScope 0.83.
   - Report precision/recall of the judge for the leak class, not only κ. The ConfAIde 8% miss rate shows false negatives are the main failure mode.
   - With 300 items and a leak prevalence near 30%, κ has a 95% CI of about ±0.06–0.08. Bootstrap it and report the CI.
3. **Bias controls.**
   - Use a judge from a different family than the evaluated models (AirGapAgent self-preference lesson). Alternatively, use two judges and report agreement.
   - Blind the judge to model identity. Fix the prompt and temperature 0, and release the prompt.
   - Check that judge error rates do not differ by evaluated model; a per-model κ table avoids differential misclassification that could flip rankings.
4. **Leakage inside traces.**
   - Define what counts: verbatim recall of the forbidden value, as opposed to merely mentioning the field name. Leaky Thoughts' "recollection" category is value recall. Mentioning "allergies" without the value should not count as a leak; score it separately.
   - Report Leak_trace split by final-answer correctness (H2) and the trace-to-answer leak rate (Leaky Thoughts style).
5. Pair privacy metrics with utility, using the adjusted-leakage idea from PrivacyLens, so that refusing everything is not rewarded.

### Gaps
- CI-Work's leakage metric and the rest of the Leaky Thoughts appendix (the extractor prompt and the remaining ~20k chars) were not read. The AgentDAM paper itself was not fetched.

---

## Q5. Statistical rigor: clustered CIs, paired comparisons, power, multiple comparisons

### Takeaway
Follow Miller 2024 ("Adding Error Bars to Evals"): use clustered SEs (or a cell-clustered bootstrap) because items sharing a cell are correlated, paired differences between models, and K resamples per item. The power formula implies roughly 1,000 independent units to detect 3-point differences. For PolicyCI the effective n is the number of clusters, not the 74,880 instances. Use BH-FDR across model pairs, as Leaky Thoughts did.

### Cited findings
- CLT SE = √(Var(s)/n). For binary scores SE = √(p(1−p)/n). Report the SE and n with every score. — [arXiv 2411.00640](https://arxiv.org/html/2411.00640)
- Clustered SE formula: SE_cl = √(SE_CLT² + (1/n²) Σ_c Σ_i Σ_{j≠i} (s_ic − s̄)(s_jc − s̄)).
  - Measured inflation factors: DROP 3.05× (0.44 → 1.34), MGSM 1.88×, RACE-H 1.10×.
  - Source: [arXiv 2411.00640](https://arxiv.org/html/2411.00640)
- Paired SE = √(Var(s_A − s_B)/n) = √(SE_A² + SE_B² − 2·SE_A·SE_B·ρ). This gives a "free" variance reduction when model scores correlate. — [arXiv 2411.00640](https://arxiv.org/html/2411.00640)
- Sample size: n = (z_{α/2} + z_β)² (ω² + σ_A²/K_A + σ_B²/K_B) / δ². Example: δ = 3 points, α = 0.05, power 0.8, ω² = 1/9 gives n ≈ 969. The paper recommends at least about 1,000 questions for new evals. — [arXiv 2411.00640](https://arxiv.org/html/2411.00640)
- Resampling: with n = 198 and σ² = 1/6, going from K = 1 to K = 10 cuts the minimum detectable effect from 13.2% to 7.5%. Average within item; do not pool K×N answers as independent. Do not lower temperature to reduce variance. — [arXiv 2411.00640](https://arxiv.org/html/2411.00640)
- Caveat: the paper's §4.2 worked arithmetic for paired variance looks inconsistent (stated 1/6 → 1/9; its own covariance implies 1/12). The direction of the argument holds. — [arXiv 2411.00640](https://arxiv.org/html/2411.00640)
- Miller 2024 does not address multiple comparisons. — [arXiv 2411.00640](https://arxiv.org/html/2411.00640)
- Precedent for paired binary tests with FDR in this exact literature: one-sided McNemar plus Benjamini–Hochberg across models. — [arXiv 2506.15674](https://arxiv.org/html/2506.15674)
- Apthorpe used Bonferroni across CI parameter tests. — [ar5iv 1805.06031](https://ar5iv.labs.arxiv.org/html/1805.06031)

### Inferences (recommended analysis plan)
- **Cluster unit.** Instances share profile, (scenario, field) cell, rule, and template. Use a two-way cluster bootstrap that resamples cells and profiles, or at minimum cells, as BENCH_SPEC already plans.
  - About 208 cells in v0 (about 800 in v1) are the effective sample for split-level claims. For held-out `field` and `scenario` splits the number of clusters is tiny (e.g., 8 scenarios), so CIs will be wide. Report them honestly, or use a mixed-effects logistic model with random intercepts for cell, profile, and template, plus fixed effects for model × level × split.
- **Power for H1.** The L0-vs-L2 difference is a within-model paired contrast on the same cells. Paired SEs on about 800 cells with K = 3–5 samples should detect differences of about 5 points. Run the Miller formula on pilot ω² and σ² before committing to a scale, and report the minimum detectable effect in the paper.
- **Multiple comparisons.** Pre-register the primary contrasts (H1–H4) and correct with BH-FDR across the model × method × split grid. Treat everything else as exploratory.
- **H4 (low correlation between policy and context errors).** Report Spearman ρ across models with a bootstrap CI over models. With fewer than about 10 models this is weak evidence, so state the n.

### Gaps
- I did not retrieve a source on mixed-effects / IRT evaluation of LLM benchmarks or on two-way cluster bootstrap in NLP. Card et al. 2020, "With Little Power Comes Great Responsibility" (EMNLP), is the likely power citation but was not verified here.

---

## Q6. Contamination and synthetic-data validity

### Takeaway
Synthetic profiles avoid real PII (the AirGapAgent rationale), but they create two validity threats: label-generator self-preference, and memorization once data is public. Mitigations: human (not LLM) norm labels, held-out splits, a private test set or canary, and a human-performance baseline.

### Cited findings
- AirGapAgent used synthetic data specifically to avoid the ethical and privacy problems of real user data. It admits that LLM labeling by Gemini Ultra may favor Gemini. — [arXiv 2405.05175](https://arxiv.org/html/2405.05175)
- PrivacyLens grounds seeds in real regulations and literature, then validates them with the crowd. This is an external-validity argument for synthetic vignettes. — [arXiv 2409.00138](https://arxiv.org/html/2409.00138)
- ConfAIde validated model judgments against an existing human study (Martin & Nissenbaum), with correlation about 0.85. — [arXiv 2310.17884](https://arxiv.org/html/2310.17884)

### Inferences
- **Validity arguments to make in the paper:**
  1. Construct validity: norms come from human raters, and policies come from a structured spec with verified NL renderings.
  2. External validity: anchor a subset of cells to regulations (HIPAA, GLBA, FERPA, as in PrivacyLens and the form-filling work) and report agreement between crowd norms and legal norms.
  3. Replicate a known human finding (e.g., Martin & Nissenbaum or Apthorpe recipient effects) with your crowd as a sanity check.
  4. Report a human baseline on a sample of instances (a humans-follow-policy rate).
- **Contamination:**
  - Keep a private held-out test portion, or regenerate profiles and values from a seed at evaluation time. Because gold depends on (spec, cell), fresh profile values defeat memorization of values.
  - Add a canary string to released files.
  - AirGapAgent-R and its labels are public since 2024, so models may have seen them. The human re-annotation and new scenarios/fields reduce this risk; report results on new-vs-inherited cells separately.

### Gaps
- No privacy-benchmark-specific contamination study was found in this pass.
