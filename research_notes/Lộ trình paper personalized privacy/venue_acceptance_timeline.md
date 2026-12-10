# Venue acceptance criteria and timeline for a personalized contextual-privacy benchmark paper (target: EMNLP 2027 main)

Prepared 2026-11-27. The project context is in `privacy-llm/docs/BENCH_SPEC.md` (PolicyCI: audit, benchmark, empirical findings H1–H4; 16-week plan T1–T5).
Labels used below: **[CONFIRMED]** means an official page states it. **[ESTIMATE]** means extrapolated from earlier cycles.

## 1. Official ARR guidance for resource/benchmark papers (review form, reviewer guidelines, Responsible NLP checklist)

### Takeaway
ARR asks reviewers not to dismiss resource papers just because they are "only a dataset". The review form scores Datasets, Software and Reproducibility separately. The form also says "the main criteria for Findings are soundness and reproducibility." Moving from Findings to main track therefore depends on **Excitement**: insight, and a dataset that is "Useful/Enabling" (it changes what other people work on). Sound construction alone gets a paper to Findings. The Responsible NLP checklist sections B (artifacts) and D (annotators: instructions, pay, consent, IRB, demographics) apply directly to our human-labelled norms and policy validation.

### Cited Findings
- Review form, Overall Assessment scale: "4 = Conference: I think this paper could be accepted to an *ACL conference"; "3 = Findings: I think this paper could be accepted to the Findings of the ACL"; "2 = Resubmit next cycle…". Half points are "Borderline Conference / Borderline Findings". The form also states: "the main criteria for Findings are soundness and reproducibility." — [ARR review form](https://aclrollingreview.org/reviewform)
- Review form, Excitement: "4 = Exciting: I would mention this paper to others and/or make an effort to attend its presentation"; "3 = Interesting: I might mention some points of this paper to others". — [ARR review form](https://aclrollingreview.org/reviewform)
- Review form, Datasets: "5 = Enabling: The newly released datasets should affect other people's choice of research or development projects"; "4 = Useful: I would recommend the new datasets to other researchers"; "2 = Documentary: … useful to study or replicate the reported research"; "1 = No usable datasets submitted." The Software score uses a parallel scale. — [ARR review form](https://aclrollingreview.org/reviewform)
- Review form, Reproducibility: "2 = They would be hard pressed to reproduce the results: The contribution depends on data that are simply not available". This is the P3Bench weakness we found (data not released). — [ARR review form](https://aclrollingreview.org/reviewform)
- Review form, Soundness: "4 = Strong: This study provides sufficient support for all of its claims"; "3 = Acceptable: … sufficient support for its main claims." — [ARR review form](https://aclrollingreview.org/reviewform)
- Reviewer guidelines warn against the dismissal that a resource paper "is mostly a description of the corpus and its collection and contains little scientific contribution". They call that unfortunate when "the modeling work has far outpaced the development of theory and documentation." — [ARR reviewer guidelines](https://aclrollingreview.org/reviewerguidelines)
- Reviewer guidelines, H8: "NLP is an interdisciplinary field, relying on many kinds of contributions: models, resource, survey, data/linguistic/social analysis, position, and theory." — [ARR reviewer guidelines](https://aclrollingreview.org/reviewerguidelines)
- "Lazy reviewing" heuristics that reviewers are told not to use. H5: "SOTA results are neither necessary nor sufficient for a scientific contribution." H1: "Many findings seem obvious in retrospect, but this does not mean that the community is already aware of them." H10: "Monolingual work on any language is important…". H13: "a paper only needs to present sufficient evidence for the claim that the authors are making." H16: "Limitations != weaknesses." H9: "A main track paper may well make a big contribution to a narrow subfield." — [ARR reviewer guidelines](https://aclrollingreview.org/reviewerguidelines)
- Reviewer guidelines on generalization. R2 flags a known benchmark problem: "The authors evaluate a sample that does not represent the population about which the claim is made." M4 accepts that "Any paper will have a limited number of models and benchmarks". M3: "The papers that provide resources may be accompanied by full datasets or samples". G3/H3: reproduction studies and "systematic analyses of prior work should be encouraged", "are in scope of the CFP and deserve a fair hearing." This supports framing our audit of P3Bench/AirGapAgent-R as a legitimate contribution. — [ARR reviewer guidelines](https://aclrollingreview.org/reviewerguidelines)
- Responsible NLP checklist, Artifacts (B):
  - B2: "State the name of the license (e.g., CC-BY 4.0) for each asset."
  - B3: whether use of existing artifacts "was consistent with their intended use". This matters because we build on AirGapAgent-R / P3Bench seeds.
  - B4: steps "to check whether the data that was collected / used contains any" PII or offensive content.
  - B5: "documentation of the artifacts, e.g., coverage of domains, languages…".
  - B6: "relevant statistics like the number of examples, details of train / test / dev splits".
  
  Source: [ARR Responsible NLP checklist](https://aclrollingreview.org/responsibleNLPresearch/)
- Responsible NLP checklist, Human annotators (D):
  - D1: "full text of instructions given to participants, including e.g., screenshots".
  - D2: "how you recruited (e.g., crowdsourcing platform, students) and paid participants".
  - D3: consent.
  - D4: "Was the data collection protocol approved (or determined exempt) by an ethics review board?"
  - D5: "basic demographic and geographic characteristics of the annotator population".
  
  Source: [ARR Responsible NLP checklist](https://aclrollingreview.org/responsibleNLPresearch/)
- Responsible NLP checklist, Computational experiments (C): C1 parameter counts and compute budget, C2 hyperparameters, C3 "descriptive statistics about your results". Section E1 asks for disclosure of AI-assistant use. — [ARR Responsible NLP checklist](https://aclrollingreview.org/responsibleNLPresearch/)
- Checklist enforcement: "Not answering positively to a question is not grounds for rejection." Desk rejection happens when submissions "systematically fail to provide either specific relevant sections or justification". Each "Yes" must cite a paper section, and each "No" needs a justification. — [ARR Responsible NLP checklist](https://aclrollingreview.org/responsibleNLPresearch/)
- The EMNLP 2026 CFP lists "the creation of a new resource" as an accepted contribution type and "Resources and Evaluation" as a topic area. It has no separate resource track. Its theme track "New Missions for NLP Research" includes "Rethinking progress and evaluation" and "Data as a bottleneck and responsibility". Integrity rules allow desk rejection for hallucinated citations or fully AI-generated papers. — [EMNLP 2026 CFP](https://2026.emnlp.org/calls/main_conference_papers/)

### Inferences
- The form's wording means a correct, reproducible benchmark is likely to land in Findings, which matches P3Bench. Main track needs (a) Excitement of 4 or more, meaning findings people will talk about (H1–H4, especially H2 trace leakage and H4 dissociation between policy and context ability), and (b) a Datasets score of 4–5, which requires public release at submission time, ideally anonymized on HF with a datasheet.
- We should fill the checklist B/D items with real content: IRB or exemption, Prolific pay rate at or above the minimum wage, full annotator instructions with screenshots in an appendix, and demographics. Annotation is cheap here, about 1k–4k judgments according to the spec, so there is no reason to leave these gaps.
- We should frame the audit as "systematic analysis of prior work" (G3/H3), so reviewers cannot dismiss it as only criticism.

### Gaps
- I did not fetch a separate official ARR "resource paper" guideline page. None appears to exist beyond the review-form Datasets/Software scores and the reviewer-guideline passages above.
- I did not fetch ARR's own page on datasheets or data statements. The checklist B5/B6 items are the operative requirement. Datasheets (Gebru et al.) and Data Statements (Bender & Friedman) are customary but were not verified here as mandated.

## 2. EMNLP 2027 / ARR 2027 dates, and alternative ACL-family targets

### Takeaway
As of 2026-11-27, no EMNLP 2027 CFP or ARR dates are published. EMNLP 2027 is tentatively set for early November 2027 in Mexico or Central America [CONFIRMED as tentative]. In 2025 and 2026, EMNLP was fed by the **ARR May cycle**: May 19, 2025 and May 25, 2026, with commitment around August 1. We therefore **estimate an ARR submission of about May 17–31, 2027 and commitment in early August 2027** [ESTIMATE]. ACL 2027 (Kyoto, Aug 17–22, 2027) has an ARR deadline of **January 4, 2027** [CONFIRMED]. That is 5.5 weeks away, which is too early for our 16-week plan.

### Cited Findings
- The joint workshop call says EMNLP 2027 will be hybrid, "tentatively scheduled for early November 2027", with the physical venue in Mexico or Central America. — [ACL joint call for workshop proposals 2027](https://www.aclweb.org/portal/content/joint-call-workshops-proposals-2027)
- The ARR dates page lists the 2026 cycles: March 16, May 25, August 3, October 12. It lists no 2027 cycles and no EMNLP 2027 entry. Its venue table:
  - EMNLP 2026 / AACL 2026: final ARR submission May 25, 2026; commitment Aug 2, 2026.
  - EACL 2027: final ARR submission Aug 3, 2026; commitment Oct 11, 2026.
  - NAACL 2027 / COLING 2027: final ARR submission Oct 12, 2026; commitment Dec 23, 2026.
  - ACL 2027: final ARR submission "January 2027"; commitment not listed.
  
  "ARR generally runs five cycles per year." — [ARR dates](https://aclrollingreview.org/dates)
- ARR May 2026 cycle details: submission May 25; reviews due July 2; author response July 8–14; meta-reviews July 30; cycle end August 2. — [ARR dates](https://aclrollingreview.org/dates)
- EMNLP 2026 [CONFIRMED]:
  - ARR deadline May 25, 2026; reviewer registration for all authors May 27.
  - Author response July 7–13; meta-review July 30; commitment Aug 2; notification Aug 20; camera-ready Aug 30.
  - Main conference Oct 24–29, 2026. Long papers 8 pages, short papers 4, plus 1 page in the final version.
  - All authors must register to review. "Highly irresponsible reviewers may be ineligible to (re-)submit or commit their work" in the next cycle.
  - EMNLP had to be declared as the intended venue at ARR May submission, and that choice was binding.
  
  Source: [EMNLP 2026 CFP](https://2026.emnlp.org/calls/main_conference_papers/)
- The EMNLP 2026 proceedings venue was Budapest, Hungary (October 2026), as listed on the Findings paper page for P3Bench/REPAIR. — [ACL Anthology 2026.findings-emnlp.1540](https://aclanthology.org/2026.findings-emnlp.1540/)
- EMNLP 2025: ARR deadline May 19, 2025 and commitment July 31, 2025 (search-result summary of the EMNLP 2025 CFP). — [EMNLP 2025 First CFP (ACL portal)](https://www.aclweb.org/portal/node/6073). The proceedings show it was held in Suzhou, China. — [Leaky Thoughts, ACL Anthology](https://aclanthology.org/2025.emnlp-main.1347)
- ACL 2027: Kyoto, Japan, Aug 17–22, 2027 (main conference Aug 20–22). ARR submission deadline January 4, 2027. Commitment and notification are "TBA". The first CFP was published Sep 29, 2026. — [ACL 2027 site](https://2027.aclweb.org/)
- NAACL 2027: ARR deadline Oct 12, 2026, already passed. — [ARR dates](https://aclrollingreview.org/dates); [NAACL 2027 CFP announcement](https://groups.google.com/g/ml-news/c/gGeNM3cn3nU)
- Size of the main track vs Findings at EMNLP 2025: 1,809 main papers vs 1,405 Findings papers (table in a third-party study of ACL-venue papers). — [HalluCitation Matters, arXiv 2601.18724](https://arxiv.org/html/2601.18724v1). No official acceptance rate was found. An unattributed post claims "8174 submissions … 22.16% … Main" but does not name the conference, so I treat it as unreliable. — [cspaper post](https://www.cspaper.org/post/341)

### Inferences (all [ESTIMATE])
- **EMNLP 2027 ARR deadline: about May 17–31, 2027**, AoE, in the ARR May 2027 cycle. Reviewer registration about 2 days later. Author response early-to-mid July. Meta-reviews late July. **Commitment about Aug 1–5, 2027**. Notification about Aug 20. Conference early November 2027.
- Counting back from a deadline of about May 24, 2027: the BENCH_SPEC plan (16 weeks, T1 started 2026-11-27) would end around mid-March 2027. That leaves roughly 9–10 weeks of buffer, which is enough for a second annotation round, API models and an internal mock review.
- **The intermediate ARR cycle is a possible option, but risky.** If ARR again runs a March cycle (about mid-March 2027) feeding ACL-family venues, a paper reviewed in March can usually be committed to a later venue or revised and resubmitted in May. Two caveats: the EMNLP 2026 binding venue declaration at May-cycle submission, and the rule that a resubmission is reviewed again. Check the 2027 ARR policy before relying on this.
- ACL 2027 (Jan 4, 2027): not realistic for PolicyCI. The data are v0, annotation has not started, and the pilot is not done. A rushed submission that receives scores of about 3 would push us into Findings, the outcome we want to avoid.

### Gaps
- No official EMNLP 2027 CFP, ARR 2027 cycle table, or confirmed EMNLP 2027 city. We should check https://aclrollingreview.org/dates and 2027.emnlp.org around Jan–Feb 2027.
- No ACL 2027 commitment date (TBA). No official EMNLP 2025 or 2026 acceptance statistics found.

## 3. What distinguished main-track / top-venue privacy and agent benchmark papers (2024–2026), and the Findings example

### Takeaway
Recent successful privacy benchmarks pair the dataset with **one sharp, quotable empirical finding** and with **public code and data**. Examples: Leaky Thoughts (EMNLP 2025 main): "reasoning traces leak; test-time compute helps utility, not privacy". PrivacyLens (NeurIPS 2024 D&B): grounded in contextual integrity, agent trajectories, and the finding that "prompting barely helps". AgentDAM (NeurIPS 2025 D&B): data minimization in realistic web environments, with a mitigation result. P3Bench, the closest prior work, paired a method (REPAIR) with a benchmark and landed in **Findings** of EMNLP 2026.

### Cited Findings
- **Leaky Thoughts** (Green, Gubri, Puerto, Yun, Oh): "Accepted to EMNLP 2025 (Main)". It studies privacy leakage in the reasoning traces of personal agents and finds that "TTC greatly benefits the utility of the model but not always its privacy". It argues that "safety efforts must extend to the model's internal thinking, not just its outputs." Code and the AirGapAgent-R data are released on GitHub/HF (parameterlab). — [arXiv 2506.15674](https://arxiv.org/abs/2506.15674); [ACL Anthology 2025.emnlp-main.1347](https://aclanthology.org/2025.emnlp-main.1347)
- **PrivacyLens** (Shao et al. 2024): NeurIPS 2024 Datasets & Benchmarks. It starts by collecting privacy norms "using a generic schema informed by the Contextual Integrity theory", expands seeds into vignettes and then into agent trajectories, and finds that "simple prompt engineering does little to mitigate privacy leakage of LM agents' actions." — [Stanford AI blog](https://ai.stanford.edu/blog/privacylens); [NeurIPS 2024 poster](https://neurips.cc/virtual/2024/poster/97810)
- **AgentDAM** (Zharmagambetov et al.): NeurIPS 2025 D&B. It tests whether web agents follow data minimization, built on WebArena/VisualWebArena with an LLM judge for leakage. A privacy-aware system prompt plus CoT reduces leakage at little cost to utility, while LLM pre-filtering did not work. Code is open source. — [NeurIPS 2025 proceedings](https://papers.nips.cc/paper_files/paper/2025/hash/c9826b9ea5e1b49b256329934a578d83-Abstract-Datasets_and_Benchmarks_Track.html); [arXiv 2503.09780](https://arxiv.org/abs/2503.09780)
- **P3Bench / REPAIR** (Kim, Yang, Jung): "Personalized Privacy Control in LLMs via Attention Head Intervention", in **Findings of EMNLP 2026** (pp. 32758–32779). It builds on Green et al. 2025's contextual policies, adds user-specific disclosure preferences, and proposes probe-and-intervene on attention heads. It reports policy-ignorance ratios of 51.25% (Qwen2.5-7B) and 74.28% (Gemma3-4B). The paper claims code and data are released at junseokkim00/Repair. Our audit says the data was not released, so that should be re-checked before we state it in the paper. An ICML 2026 virtual page with the same title also appears, possibly a workshop or poster version; this is unverified. — [ACL Anthology 2026.findings-emnlp.1540](https://aclanthology.org/2026.findings-emnlp.1540/); [arXiv 2608.21209](https://arxiv.org/pdf/2608.21209); [ICML 2026 page](https://icml.cc/virtual/2026/70543)
- **BetterBench** (Reuel et al., NeurIPS 2024 D&B spotlight) gives 46 benchmark-quality criteria across design, implementation, documentation and maintenance. Most benchmarks score lowest at implementation, and "most benchmarks do not report statistical significance of their results nor allow for their results to be easily replicated." Examples of criteria: domain-expert involvement, available evaluation script, specified license, a feedback channel. — [arXiv 2411.12990](https://arxiv.org/abs/2411.12990); [Stanford HAI brief](https://hai.stanford.edu/what-makes-good-ai-benchmark)

### Inferences
- Pattern among the winners: (1) theory grounding (contextual integrity); (2) realistic agentic setting (trajectories, web environments, form filling); (3) one headline finding that changes practice (trace leakage; prompting is not enough); (4) full release.
- P3Bench probably fell short of main track for reasons consistent with our audit: a lookup-solvable test set, fixed shared policies, and metric issues. Excitement and soundness reviewers would be lukewarm. The reviews are not public, so this is inference only.
- PolicyCI already contains our counterparts to these features: held-out splits with a lookup baseline that drops to majority level, NL policies at levels L0–L2, Leak_trace, and separate OS_policy/OS_context. The paper should put one finding in the title or abstract, for example "agents follow field lists but not the policies users actually write". It should not lead with "a new benchmark".

### Gaps
- I could not retrieve public reviews: the OpenReview page for ConfAIde was blocked by a bot check, PrivacyLens reviews were not found, and ARR reviews for P3Bench are not public. No reviewer-praise quotes are available.
- ConfAIde (Mireshghallah et al., ICLR 2024 spotlight) and CI-Bench (Google, 2024) are known to me from training data, but their venue status was not verified in this session.
- I did not verify other EMNLP/ACL 2025–26 main-track agent-safety benchmarks or their Findings counterparts.

## 4. Common reviewer criticisms of benchmark papers and how to preempt them

### Takeaway
The recurring objections are synthetic or LLM-generated labels, no human validation, saturation, "just a dataset" with no insight, lookup or shortcut solvability, no statistical significance, poor reproducibility, and English only. ARR guidelines already reject "English only" and "not SOTA" as valid criticisms on their own. The others must be answered with evidence placed in the main text.

### Cited Findings
- The Findings bar is "soundness and reproducibility"; the main-track bar is higher. — [ARR review form](https://aclrollingreview.org/reviewform)
- "Data simply not available" maps to Reproducibility 2. "No usable datasets submitted" maps to Datasets 1. — [ARR review form](https://aclrollingreview.org/reviewform)
- Reviewers may not criticize a paper for being monolingual alone (H10) or for not reaching SOTA (H5). Sample representativeness (R2) is a legitimate criticism. — [ARR reviewer guidelines](https://aclrollingreview.org/reviewerguidelines)
- Benchmarks often omit significance testing and replicability. Expert involvement and released evaluation scripts are quality criteria. — [BetterBench](https://arxiv.org/abs/2411.12990)
- Annotator instructions, pay, consent, IRB and demographics are checklist items that reviewers see. — [ARR checklist](https://aclrollingreview.org/responsibleNLPresearch/)
- The LLM-judge pattern is accepted at top venues when it is validated. AgentDAM uses an LLM judge for leakage. — [arXiv 2503.09780](https://arxiv.org/html/2503.09780v3)

### Inferences: preemption map for PolicyCI

| Likely criticism | Preemption in PolicyCI |
|---|---|
| "Labels inherited from AirGapAgent-R / synthetic" | Human soft labels for norms (5 annotators per cell, Krippendorff α), with ambiguous cells reported separately |
| "LLM-generated policies" | Human verification of every L1/L2 rendering (2 annotators plus adjudication, κ) |
| "LLM judge unreliable" | About 300 human-scored samples, with κ against the judge reported in the main text |
| "Saturated / too easy" | L0 near ceiling vs L1/L2 and the held-out splits. The difficulty gradient is itself the finding (H1) |
| "Shortcut / memorization" | Report the lookup-table baseline per split. Calibrate methods only on the train portion of each split |
| "Just a dataset" | Audit, a diagnostic decomposition (OS_policy vs OS_context, PIR*, Leak_trace), and H2/H4 findings. A small mitigation result (SFT/REPAIR across splits) is optional |
| "No significance" | Cell-level bootstrap CIs everywhere (already in the spec) |
| "Not reproducible" | Release data, generator scripts and exact prompts after the chat template at submission (anonymized) |
| "Only P3Bench + paraphrase" | Side-by-side table vs P3Bench/AirGapAgent-R/ARIEL/PrivacyLens along these axes: per-user NL policy, held-out splits, trace leakage, consent semantics |
| "English/US only" | State it as a limitation (H16); H10 protects monolingual work. A Vietnamese subset could be a small plus but is not needed |

- Contamination: AirGapAgent-R is public on HF, so models may have seen the seed data. Report results on newly written scenarios/fields (the `field`/`scenario` splits) and note it.

### Gaps
- I found no public ARR meta-reviews quoting exactly "synthetic data" or "just a dataset" for a specific privacy benchmark. The criticism list is inferred from the guideline text and the community norms above.

## 5. Alternative and complementary venues

### Takeaway
The best fallback is the **NeurIPS 2027 Evaluations & Datasets track** (renamed from D&B in 2026). Its deadline is likely early May 2027 [ESTIMATE], so it collides with the EMNLP ARR May cycle, and dual submission is not allowed. One venue must be chosen by about April 2027. **PoPETs 2027 Issue 4 (Feb 28, 2027)** is a privacy-community option but too early. ICLR 2027 has passed, and ICLR 2028 would be about late September 2027 [ESTIMATE]. COLM 2027 is likely in late March 2027 [ESTIMATE].

### Cited Findings
- NeurIPS 2026 renamed the D&B track to "Evaluations & Datasets".
  - Deadlines: abstract May 4, 2026; full paper May 6, 2026. Data and code count as part of the submission and must be final by the paper deadline. Notification Sep 24, 2026.
  - A Croissant metadata file is mandatory, including Responsible-AI fields. Submissions without RAI metadata are flagged.
  - Datasets must be public by camera-ready. Anonymous hosting is advised for double-blind review.
  
  Sources: [NeurIPS 2026 E&D CFP](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets); [E&D FAQ](https://neurips.cc/Conferences/2026/EvaluationsDatasetsFAQ); [NeurIPS blog on RAI metadata](https://blog.neurips.cc/2026/05/04/responsible-ai-metadata-requirements-for-the-evaluations-and-datasets-track-neurips-2026/); [Introducing E&D track](https://blog.neurips.cc/?p=1482)
- PrivacyLens (2024) and AgentDAM (2025) were both accepted to NeurIPS D&B, which shows the track fits privacy-agent benchmarks. — [PrivacyLens poster](https://neurips.cc/virtual/2024/poster/97810); [AgentDAM proceedings](https://papers.nips.cc/paper_files/paper/2025/hash/c9826b9ea5e1b49b256329934a578d83-Abstract-Datasets_and_Benchmarks_Track.html)
- ICLR 2027: abstract Sep 18, 2026; paper Sep 25, 2026 (passed). The author-guidelines page gives Sep 11/16, which conflicts with the dates page. Conference Apr 26–30, 2027. — [ICLR 2027 dates](https://www.iclr.cc/Conferences/2027/Dates); [OpenCurious](https://www.opencurious.com/ai-conference-deadlines/iclr-2027)
- COLM 2026: abstract March 26, 2026; full paper March 31, 2026. No COLM 2027 CFP found. — [COLM 2026 announcement](https://groups.google.com/g/colm-announcements/c/2oPngEGMeMc)
- PoPETs 2027:
  - Issue 3 deadline Nov 30, 2026.
  - Issue 4 deadline **Feb 28, 2027**; notification May 1, 2027; camera-ready Jun 15, 2027.
  - PETS 2027 is Jul 19–24, 2027 in Delft.
  - Rejected papers must skip one issue. The scope requires "strong ties to privacy in digital systems".
  - ARIEL, our closest personalization competitor, is PoPETs 2026 (per BENCH_SPEC).
  
  Source: [PoPETs 2027 CFP](https://petsymposium.org/cfp27.php)
- USENIX Security 2027: not researched in this session.

### Inferences
- Recommended plan [ESTIMATE-based]:
  - Primary target: ARR May 2027, then EMNLP 2027 main.
  - If the pilot (T2) or reviews suggest Findings-level novelty, NeurIPS 2027 E&D is the alternative. Its emphasis on datasets, documentation and Croissant fits a resource-first paper, and its deadline is the same month, so decide by about April 1, 2027.
  - If ARR May reviews come back at about 3 (Findings), we can commit to Findings, or withdraw and target ICLR 2028 (about late Sep 2027) or ARR for ACL 2028.
  - Prepare a Croissant + RAI file and HF hosting anyway. It costs little and satisfies both ARR checklist B5 and the NeurIPS requirements.
- PoPETs Issue 4 (Feb 28, 2027) is possible only if the paper is done by February, which is ahead of the spec plan. Its reviewers would value threat-model and privacy-theory framing more than NLP analysis.

### Gaps
- NeurIPS 2027 E&D, COLM 2027 and ICLR 2028 dates are not announced. The estimates come from the 2026 and 2027 cycles.
- USENIX Security 2027 cycle deadlines were not checked.
