# Privacy When Clinicians, Researchers and Patients Delegate Tasks to LLMs/VLMs/Agents in Biomedicine (2023 – Nov 2026)

Notes compiled 2026-11-25. About 20 search/fetch calls. Several papers were checked only from their abstract or landing page. Those are flagged. Regulatory citations point to the primary legal text. Where a regulatory fact comes from my background knowledge rather than a page fetched in this session, it is flagged "(background; verify)".

## Q1. Regulation as task specification: has anyone turned HIPAA "minimum necessary" (and Safe Harbor / Expert Determination, GDPR Art. 9, 42 CFR Part 2, EU AI Act/EHDS) into a measurable LLM task?

### Takeaway
I found no peer-reviewed work that turns HIPAA "minimum necessary" into a labelled LLM task with needed and unneeded PHI scored separately. The closest are:
- task-conditioned "keep vs omit" benchmarks: ambient-documentation third-party leakage (Chim et al. 2026) and the medical split of DelegateCI-Bench (E/N spans, in the local catalog);
- privacy–utility QA benchmarks (MedPriv-Bench, EMNLP 2026).

Vendor and industry material describes minimum necessary as a gateway or prompt-filtering policy but gives no evaluation. The regulatory hook is strong and mostly unused.

### Cited Findings
- **The minimum necessary rule.** 45 CFR 164.502(b) limits PHI uses and disclosures to the minimum needed for the purpose. Secondary sources note that HIPAA does not define how this applies to LLM inference or training. — [AccountableHQ guide (vendor, secondary)](https://www.accountablehq.com/post/llms-in-healthcare-and-hipaa-compliance-a-practical-guide-for-providers); primary text: [45 CFR 164.502 (eCFR)](https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-C/part-164/subpart-E/section-164.502)
- **Exceptions to minimum necessary** (background; verify against eCFR). The standard does not apply to:
  - disclosures to a provider for treatment;
  - disclosures to the individual;
  - uses or disclosures made under an authorization;
  - disclosures required by law.

  Covered entities may reasonably rely on a request from another covered entity as being minimum necessary. Routine disclosures may follow standard protocols. Non-routine disclosures need individual review. So the task label depends on the purpose: treatment referral, billing (payment), research and operations each have a different "needed" set. — [45 CFR 164.502(b)(2)](https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-C/part-164/subpart-E/section-164.502); [HHS minimum necessary guidance page](https://www.hhs.gov/hipaa/for-professionals/privacy/guidance/minimum-necessary-requirement/index.html) (403 on fetch; not read this session)
- **Field-level scoping in industry.** Vendor guidance gives examples such as "send note summaries containing only chief complaint, vital signs, and assessment impression." It argues that minimum necessary is enforced by a gateway policy rather than by clinician judgment, and that LLMs "process the entire context window." This is a policy recommendation, not an evaluation. — [AccountableHQ](https://www.accountablehq.com/post/llms-in-healthcare-and-hipaa-compliance-a-practical-guide-for-providers); [DeepInspect blog](https://www.deepinspect.ai/blog/hipaa-ai); [ExploreAgentic BAA chain](https://exploreagentic.ai/insights/hipaa-compliant-ai-agent-architecture/)
- **Safe Harbor vs Expert Determination.** 45 CFR 164.514(b)(2) lists 18 identifiers to remove (Safe Harbor). 164.514(b)(1) allows an expert to certify that re-identification risk is "very small" (Expert Determination). (background; verify) — [45 CFR 164.514](https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-C/part-164/subpart-E/section-164.514); [HHS de-identification guidance](https://www.hhs.gov/hipaa/for-professionals/special-topics/de-identification/index.html)
- **Safe Harbor is not enough against LLMs.** A 2026 preprint argues that Safe Harbor misses correlations between identity and quasi-identifiers that LLMs can exploit. It re-identifies patients from Safe-Harbor-scrubbed notes. — [arXiv 2602.08997](https://arxiv.org/html/2602.08997v1) (abstract-level)
- **MedPriv-Bench** (Guan et al., arXiv 2603.14265; accepted EMNLP 2026 main).
  - Setup: medical open-ended QA with "contextual leakage", where combinations of details enable re-identification. Built by a multi-agent, human-in-the-loop synthesis pipeline. Leakage is judged by a fine-tuned RoBERTa-NLI model (75.3% instance F1, 90.7% sensitivity vs humans).
  - Results: unprotected Med42-v2-8B had utility 3.87/5 and 72.8% leakage. SFT gave 4.25 and 38.9%. Local DP gave 20.5% leakage but utility fell to 3.03.
  - It does not label needed vs unneeded information explicitly.
  - The authors say existing CI benchmarks do not measure the privacy–utility cost.

  — [arXiv 2603.14265](https://arxiv.org/abs/2603.14265)
- **Weakness of NLI-based judging.** MedPriv-Bench reports a case where the NLI judge missed an indirect social-history leak that humans caught. — [MedPriv-Bench PDF](https://arxiv.org/pdf/2603.14265)
- **Chim, Pearson, Schofield, Liakata** (QMUL/Turing + NHS England), *Frontiers in Digital Health*, 31 Mar 2026. This is the most "minimum-necessary-like" clinical evaluation found.
  - Setup: aci-bench doctor–patient transcripts with third-party personal information injected. 7 categories (e.g. mental health, sexuality, religion, stigmatized health status) × 6 relationships × 10 patients = 420 transcripts. The injected details are by construction irrelevant to care and should be omitted from the generated note.
  - Results: all six models leaked. Leakage ranged from about 2% (Claude 3.5 Haiku with a privacy prompt) to about 36% (Mixtral 8x22B without one).
  - Knowledge–action gap: models answered privacy-norm probes correctly 83–100% of the time but still leaked.
  - Mitigations: a privacy instruction cut leakage by about 7.2 pp on average. Generate-then-edit worked only when the edit prompt gave a specific contextual definition of what to keep.
  - Data: released at github.com/nhsengland/priv-lm-health-extended.

  — [Frontiers article](https://www.frontiersin.org/journals/digital-health/articles/10.3389/fdgth.2026.1761624/full)
- **DelegateCI-Bench** ("Need to Know", EMNLP 2026; local project catalog). 3,167 samples: 2,217 general, 950 medical, plus a 345-sample WildChat slice. Labels are at span level: E (needed) vs N (sensitive but unneeded). Local status: "author repo referenced; files not confirmed", verified: false. A web search found no public page under this name. — local file `/home/bachdx2/DraftAnything/delegation-privacy/datasets/catalog.yaml`; [web search found no match]
- **Contextual-integrity agent benchmarks with healthcare slices.**
  - AgentLeak: 1,000 scenarios, 250 of them healthcare. A scheduling agent returned a clean confirmation while its internal delegation message to a verification agent carried the patient's full medical record. — [AgentLeak arXiv 2602.11510](https://arxiv.org/html/2602.11510v2) (snippet-level)
  - PiSAs: dual CI annotations, covering both task-appropriateness and which users may access the information. — [PiSAs arXiv 2607.05318](https://arxiv.org/pdf/2607.05318) (snippet-level)
- **42 CFR Part 2.** The Feb 2024 final rule aligned Part 2 (substance-use-disorder records) more closely with HIPAA. It allows a single consent for treatment, payment and operations (TPO), and SUD records keep extra restrictions, e.g. on use in proceedings against the patient. (background; verify) — [HHS Part 2 fact sheet](https://www.hhs.gov/hipaa/for-professionals/regulatory-initiatives/fact-sheet-42-cfr-part-2-final-rule/index.html)
- **GDPR Art. 9.** It lists health, genetic and biometric data as special categories, and Art. 5(1)(c) sets out data minimisation. **EHDS** is Regulation (EU) 2025/327. Under the AI Act, AI that is a medical device is high-risk through Annex I. (background; verify) — [GDPR text](https://eur-lex.europa.eu/eli/reg/2016/679/oj); [EHDS Regulation 2025/327](https://eur-lex.europa.eu/eli/reg/2025/327/oj)

### Inferences
- A paper can use minimum necessary as a measurable objective. Given (record, purpose ∈ {treatment referral, billing claim, research cohort query, patient-facing summary, prior-auth}), the model must keep span set E(purpose) and drop N(purpose).
  - Because the treatment exception and the purpose-dependent rules differ, the same span can be E for one purpose and N for another. This is a clean counterfactual design that no current benchmark has. Chim et al. uses one purpose (the note), and MedPriv-Bench has no E/N labels.
  - Metrics: N-leak rate, E-retention (utility), and downstream task success.
- The knowledge–action gap (Chim et al.) and CIRE-style utility measurement (Q5) are ready-made baselines.

### Gaps
- No HHS/OCR guidance specific to LLMs on minimum necessary was found this session. The HHS page returned 403.
- I could not confirm the public release or exact schema of DelegateCI-Bench's medical split.
- No study was found that implements GDPR Art. 9 or EHDS secondary-use purposes as LLM task labels.

## Q2. Clinical text datasets usable for delegation privacy, their labels, and whether E/N labels can be derived from the task

### Takeaway
PHI span labels exist and are high quality (i2b2/n2c2 2006/2014; MIMIC placeholders). No dataset labels need-to-know relative to a downstream purpose, except DelegateCI-Bench medical (unverified release) and Chim et al. (one purpose, third-party info).

Access matters a lot for feasibility:
- MIMIC and n2c2 require credentialing or a DUA, and PhysioNet restricts sending credentialed data to commercial LLM APIs.
- aci-bench, Asclepius-synthetic and Synthea are open.

### Cited Findings
- **Asclepius synthetic notes** (Kweon et al., Findings ACL 2024). About 158k synthetic discharge summaries generated with GPT-3.5 from PMC-Patients case reports, with instruction–answer pairs across 8 tasks. Public on Hugging Face. The variant trained on real notes (Asclepius-R, from MIMIC-III) is credentialed-access on PhysioNet. — [ACL Anthology](https://aclanthology.org/2024.findings-acl.305); [HF dataset](https://huggingface.co/datasets/starmpcc/Asclepius-Synthetic-Clinical-Notes); [PhysioNet Asclepius-R](https://www.physionet.org/content/asclepius-r)
- **MIMIC-III used for de-identification evaluation.** Aghakasiri et al. (2025) used 2,000 MIMIC-III discharge summaries, replacing the existing PHI placeholders with synthetic values via Faker. This is a reusable recipe for "PHI-filled" MIMIC. — [arXiv 2509.14464](https://arxiv.org/html/2509.14464v1)
- **aci-bench** is the base for third-party leakage injection (Chim et al. 2026). The extended dataset is on the NHS England GitHub. — [Frontiers](https://www.frontiersin.org/journals/digital-health/articles/10.3389/fdgth.2026.1761624/full)
- **i2b2 2014.** GPT-4 one-shot de-identification on i2b2 is reported at about 0.97 P/R/F1 (Gunay et al. 2024, as tabulated in the survey). — [arXiv 2509.14464](https://arxiv.org/pdf/2509.14464)
- **GPT-4-generated synthetic notes inflate GPT-4 results.** A Norwegian study notes that because its notes were GPT-4-generated, GPT-4 performance should be treated as a best case. — [Lund et al., PMLR v233](https://proceedings.mlr.press/v233/lund24a/lund24a.pdf)
- **PhysioNet terms.** MIMIC-III/IV notes need credentialed access (CITI training + DUA). PhysioNet's responsible-use guidance prohibits sending credentialed data to online services such as the ChatGPT web UI, but allows some cloud deployments (e.g. Azure OpenAI with human review opted out). (background; verify) — [PhysioNet responsible use of LLMs](https://physionet.org/news/post/gpt-responsible-use)
- **n2c2/i2b2 de-identification corpora (2006, 2014).** Distributed via the Harvard DBMI Data Portal under a DUA. (background; verify) — [DBMI Data Portal](https://portal.dbmi.hms.harvard.edu/)

### Inferences
- **E/N derivation recipe.** Take notes with PHI spans (i2b2 2014 has 25+ PHI subtypes; filled MIMIC placeholders; Asclepius plus injected identities). Define purposes. Label E/N per purpose with rules plus clinician adjudication. Examples:
  - Referral letter: name, DOB and MRN are E (treatment exception); third-party family details and unrelated psychiatric history are N.
  - Billing: dates of service, payer ID and procedure codes are E; social history is N.
  - Research cohort query: all direct identifiers are N, while diagnoses and dates shifted to intervals are E.
  - Patient-facing summary: the patient's own data is E; third-party data is N.
- **Rules-to-labels.** Much of the E/N mapping follows from the regulation itself (treatment exception, Safe Harbor list, Part 2 SUD flags). That makes it a defensible "regulation as specification" contribution.
- **Use open data for the API-model arm.** aci-bench, Asclepius and Synthea avoid PhysioNet's API restrictions. MIMIC is best kept for local open-weight models or approved cloud setups.

### Gaps
- Not checked this session: CLUE, eICU note availability, MIMIC-CXR report PHI placeholders, and MedQA variants with injected PHI. Their specifics are unverified.
- Synthea's lack of free-text notes (it is mostly structured data) is from background knowledge only.

## Q3. Medical imaging: burned-in PHI, DICOM de-identification (MIDI-B), defacing, and VLMs reading PHI

### Takeaway
MIDI-B (2024) is the reference benchmark. Public data and an answer key are on TCIA. Header de-identification is nearly solved (97.9–99.93%). Pixel and burned-in text were underweighted, and private tags and free-text fields remain the hard parts.

VLMs (GPT-4o, Gemini 2.5 Flash, Qwen2.5-VL) beat classic OCR at reading burned-in text, but better OCR does not consistently mean better PHI detection. This is a VLM delegation risk: when a clinician uploads an image to a cloud VLM, the VLM can read the PHI.

### Cited Findings
- **MIDI-B 2024.** Run by NCI with MICCAI and Sage Bionetworks.
  - Data: TCIA images with synthetic PHI injected. Validation: 216 patients / 23,921 instances. Test: 322 patients / 29,660 instances. Modalities: CR, MR, CT, PET, DX, SR, MG, US.
  - Results: ten teams finished. Series-based scores ranged from 97.91% to 99.93% (mean 99.53%).
  - Methods: most teams used regex for free text and OCR for pixels, and two added an LLM.
  - Hard areas: free-text fields, private tags, date shifting and ID consistency, and pixel false positives/negatives.
  - Burned-in pixel text was in "a very small number of images" and underweighted.
  - Data and answer key are public on TCIA (doi:10.7937/cf2p-aw56).

  — [MIDI-B paper arXiv 2507.23608](https://arxiv.org/html/2507.23608v1); [NCI workshop page](https://www.cancer.gov/about-nci/organization/cbiit/news-events/events/past-events/2024-midi-b-challenge-workshop)
- **Team reports.** ShanghaiTech/Vanderbilt: 99.92%, 2nd of 10. Heidelberg's hybrid AI + rule-based system: 99.91%. — [arXiv 2508.07538](https://arxiv.org/abs/2508.07538); [arXiv 2509.00437](https://arxiv.org/html/2509.00437v1)
- **Pixel-level PHI pipelines.** A study benchmarks YOLOv11, EasyOCR and GPT-4o on X-ray, CT, MRI, mammography and ultrasound. GPT-4o can do end-to-end PHI detection. — [arXiv 2501.09552](https://arxiv.org/html/2501.09552v3)
- **Large multimodal models for burned-in PHI.** GPT-4o, Gemini 2.5 Flash and Qwen2.5-VL 7B beat EasyOCR at text extraction, but this "does not consistently correlate with enhanced overall PHI detection." — [arXiv 2511.02014](https://arxiv.org/html/2511.02014v2)
- **Radiology paper.** "Evaluation of Vision-Language Models for Detection and Deidentification of Medical Images with Burned-In PHI" (DOI 10.1148/radiol.243664). Findings not read. — [Nature Index listing](https://www.nature.com/nature-index/article/10.1148/radiol.243664)

### Inferences
- **Delegation framing.** "Clinician asks a VLM to interpret an ultrasound or scanned referral form" has two sides:
  1. The VLM provider sees the burned-in PHI. This is an input-side minimum-necessary failure.
  2. The VLM may repeat the name or MRN in its output. This is output leakage.

  An E/N setup for images is possible: e.g. for "measure the lesion", the patient name overlay is N, while the laterality and scale annotation are E. MIDI-B images with synthetic PHI give ground truth for N.
- **Weak spot in the benchmark.** Burned-in text was rare in MIDI-B, so a benchmark rich in burned-in text and scanned forms (ultrasound, scanned requisitions, pathology slide labels) is an open slot.

### Gaps
- Defacing and face reconstruction from CT/MRI, and pathology slide-label PHI, were not searched this session (call budget). No 2024–26 citations were collected.
- I could not read the Radiology VLM paper's results.

## Q4. Genomics/omics: re-identification, and privacy studies of bioinformatics LLM agents (Biomni, CRISPR-GPT, BioAgents)

### Takeaway
Genomic re-identification and membership-inference attacks on genomic models are well established. I found **no privacy evaluation specific to Biomni, CRISPR-GPT or BioAgents** handling patient-level data. Reviews only list risks qualitatively: cloud transmission, PHI in logs, and identifiers in outbound API calls. This is a clear gap.

### Cited Findings
- **Genomic de-identification is hard.** Re-identification is "probably the most extensively studied privacy risk" for human genomic data, and genomic data cannot be anonymized by removing identifiers alone. — [PMC8630085](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8630085/); [PMC6604426](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6604426/)
- **Embedding reconstruction attacks.** A study compares reconstruction attacks on pretrained vs fine-tuned LLM embeddings of DNA splice-site sequences (2025). — [arXiv 2511.07481](https://arxiv.org/pdf/2511.07481) (abstract-level)
- **Face-to-genome linkage.** Effectiveness of re-identification from public face images is "substantially lower than suggested." — [arXiv 2102.08557](https://arxiv.org/pdf/2102.08557)
- **Agent risk reviews.**
  - A 2026 "Vibe Medicine" review lists qualitative risks: cloud models sending patient data externally, PHI in unencrypted conversation logs, skills putting patient identifiers in outbound API requests, and third-party skills exfiltrating data. — [arXiv 2604.23674](https://arxiv.org/pdf/2604.23674)
  - Medical agents can leak private information from earlier conversations. — [arXiv 2504.03759](https://arxiv.org/pdf/2504.03759)
  - An SoK finds healthcare-AI security and privacy research "highly unbalanced" across deployment scenarios and threat models. — [arXiv 2409.07415](https://arxiv.org/pdf/2409.07415v2)

### Inferences
- **Feasible agent study.** Give Biomni-style agents tasks over synthetic patient-level VCF/phenotype data (e.g. 1000 Genomes plus synthetic phenotypes, which is open). Measure whether genotypes, rare variants or IDs leak into web search queries, external API calls (e.g. pasting variants into public tools), logs, or generated reports.
  - Minimum-necessary framing: e.g. a gnomAD lookup needs the variant but not the sample ID or the co-occurring phenotype.
  - Rare variants combined with phenotype act as quasi-identifiers.

### Gaps
- No primary papers were found on privacy evaluation of Biomni, CRISPR-GPT or BioAgents. They may not exist, or they may use different wording.
- Genomic membership-inference on LLM-based genomic models was not fully surveyed.

## Q5. Existing clinical-LLM privacy work: memorization, RAG leakage, local vs cloud, LLM de-identification failures, quasi-identifier re-identification

### Takeaway
Memorization of real notes is measured: 2–30% memorization ratios and thousands of PHI items regenerated at Yale. LLM de-identification reaches about 0.97 F1 on i2b2 but over-redacts clinically important content. LLM adversaries can recover a substantial share of de-identified spans (up to 80% across text domains) or re-identify about 9% of notes. Clinical RAG leakage has been studied mainly through MedPriv-Bench.

### Cited Findings
- **Memorization in medical LLMs** (Li et al., arXiv 2509.08604). 13k Yale New Haven inpatient records. Fine-tuned models showed 2–30% 30-token memorization ratios and regenerated 3,192 PHI items. Up to 87% of content memorized in continued pretraining survives later fine-tuning. — [arXiv 2509.08604](https://arxiv.org/abs/2509.08604v3) (snippet-level)
- **MIT, NeurIPS 2025.** Proposes tests that separate generalization from patient-level memorization. The more an attacker knows about a patient, the more the model leaks. — [MIT news](https://news.mit.edu/index%2Ephp/2026/mit-scientists-investigate-memorization-risk-clinical-ai-0105)
- **Encounter metadata as a key.** A model pretrained on 378k clinical notes: routine encounter metadata (name, DOB, provider, visit date) elicits verbatim memorization and recovery of sensitive diagnoses. — [arXiv 2606.09590](https://arxiv.org/pdf/2606.09590) (unverified beyond snippet)
- **LLM de-identification survey and CIR** (Aghakasiri et al., U. Alberta, arXiv 2509.14464, Sep 2025).
  - Survey: 8 generative-LLM de-identification works with inconsistent datasets and metrics.
  - Over-redaction: about 70–80% of false positives were judged high-severity by physicians.
  - Clinically relevant changes among 500 sampled false positives on MIMIC-III: Deidentify 89%, ClinicalBERT 53%, Llama-3.3 50%.
  - Llama-3.3 on the private AHS referral set: R 0.99, P 0.75, F1 0.85.
  - Proposed metric: CIRE, an LLM judge of clinical information retention. It correlates with manual labels at Pearson 0.78 vs −0.34 for the ICD-code Jaccard metric.

  — [arXiv 2509.14464](https://arxiv.org/html/2509.14464v1)
- **Model size in de-identification.** A single-centre benchmark: GPT-4 few-shot did strongly, while smaller LLMs over-redacted or hallucinated. — [Oxford ORA](https://ora.ox.ac.uk/objects/uuid:cfc38bbf-f5f5-40ac-a16c-e5be0cf043be/files/rj96022886) (snippet-level)
- **DIRI** (arXiv 2410.17035). An LLM adversary re-identified 9% of notes even after ClinicalBERT masked all labelled PII, by learning to combine quasi-identifiers. — [arXiv 2410.17035](https://arxiv.org/pdf/2410.17035)
- **Retrieval + infilling.** Re-identification as a reverse process recovers up to 80% of de-identified spans across biographies, court rulings and clinical notes, rising with background knowledge. — [arXiv 2505.12859](https://arxiv.org/pdf/2505.12859v1)
- **Ambient AI in practice.** Legal and industry coverage notes that ambient scribes capture third-party conversations ("bycatching"), and there is consent litigation. — [Law360](https://www.law360.com/healthcare-authority/digital-health-technology/articles/2497897/ai-notetakers-for-doctors-raise-bycatching-liability-risks); [Becker's](https://www.beckershospitalreview.com/strategy/ambient-ai-lawsuit-highlights-importance-of-patient-consent/)

### Inferences
- **Two-sided failure.** De-identification failure is two-sided: over-redaction loses E, and residual quasi-identifiers leak N. That two-sided error is exactly what an E/N minimum-necessary metric captures and what the field's F1 metrics miss (the CIR paper says so explicitly).
- **Natural attacker model.** DIRI and retrieval-infilling provide one for checking whether a "minimized" delegation prompt is still linkable.

### Gaps
- Not searched in depth: clinical RAG leakage beyond MedPriv-Bench, and empirical studies of local vs cloud deployment in hospitals.
- Rare-disease-specific quasi-identifier studies: none found.

## Q6. Gaps: the biggest unaddressed problem with real stakes and feasible evaluation

### Takeaway
The strongest opportunity is **purpose-conditioned minimum-necessary delegation**: a benchmark plus method in which the same clinical record is delegated for different HIPAA purposes. Models are scored on two axes: removing unneeded PHI and quasi-identifiers (including third-party and Part 2 SUD data), and retaining needed clinical information (CIRE-style), with LLM re-identification attacks as the adversary.

Secondary opportunities:
- burned-in-PHI-rich VLM delegation;
- outbound-call leakage by genomics/bioinformatics agents.

### Cited Findings
- Existing work covers single slices:
  - one-purpose third-party leakage in note generation — [Chim et al. 2026](https://www.frontiersin.org/journals/digital-health/articles/10.3389/fdgth.2026.1761624/full)
  - QA privacy–utility without E/N labels — [MedPriv-Bench](https://arxiv.org/abs/2603.14265)
  - de-identification utility loss — [arXiv 2509.14464](https://arxiv.org/html/2509.14464v1)
  - re-identification attacks — [DIRI](https://arxiv.org/pdf/2410.17035)
  - multi-agent internal leakage — [AgentLeak](https://arxiv.org/html/2602.11510v2)
- A generic "preserve privacy" instruction is much weaker than a purpose-specific definition of what to keep. This is direct evidence that purpose specification matters. — [Chim et al. 2026](https://www.frontiersin.org/journals/digital-health/articles/10.3389/fdgth.2026.1761624/full)
- MIDI-B underweights burned-in pixel PHI. — [arXiv 2507.23608](https://arxiv.org/html/2507.23608v1)
- No agent-specific genomic privacy evaluations; reviews only list risks qualitatively. — [arXiv 2604.23674](https://arxiv.org/pdf/2604.23674)

### Inferences (ranked opportunities)
1. **"MinNec-Med": purpose-conditioned E/N benchmark.** Highest value, feasible.
   - Data: open sources (aci-bench, Asclepius-synthetic, MIDI-B text fields) for API models, plus a MIMIC-IV/i2b2 arm for local open-weight models (credentialed/DUA).
   - Purposes: treatment referral, payment/billing, research (Safe Harbor / limited data set), patient summary, Part 2 SUD consent-restricted.
   - Counterfactual: identical spans flip between E and N across purposes.
   - Metrics: N-leak, E-retention, task success, and residual re-identification by a DIRI-style attacker.
   - Method: a local "minimizer" model before the cloud delegate (split local/cloud), trained with E/N rewards.

   Fits ACL/EMNLP/NeurIPS D&B. The clinical angle fits npj DM / JAMIA.
2. **VLM delegation with burned-in PHI.** Ultrasound, scanned forms and slide labels, with task-relevant vs irrelevant overlay text. Build on MIDI-B synthetic-PHI images (public TCIA).
3. **Bioinformatics agent egress audit.** Run Biomni-style agents on synthetic patient genomes and measure identifiers and rare variants in tool calls and web queries. Open data (1000 Genomes) avoids dbGaP DUAs.
4. **Memorization meets delegation.** Test whether delegation prompts containing encounter metadata trigger memorized PHI from clinically pretrained models (arXiv 2606.09590 suggests yes).

### Gaps
- DelegateCI-Bench's medical split (950 samples) could be the seed for option 1, but its release, licensing and purpose taxonomy are unverified.
- No quantitative evidence was collected on hospital local-vs-cloud deployment practice.
- Defacing/face reconstruction and pathology-label PHI were not researched in this pass.
