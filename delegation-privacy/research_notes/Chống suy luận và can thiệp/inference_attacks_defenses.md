# Inference and Reconstruction Attacks on Sanitized Data, and Inference-Aware Defenses, in LLM Delegation (2020 – Nov 2026)

Tags: **[V]** means I read the primary arXiv abstract or metadata page this session. Numbers marked [V] are taken from that page, which is usually the abstract only, not the full paper. **[S]** means I saw only a search-engine summary or snippet, so treat exact numbers as unverified. **[K]** means prior knowledge. I did not open the URL this session, so verify before citing. Many 2026 items are non-peer-reviewed arXiv preprints.

Scope note: this file extends `../Privacy ủy quyền LLM y sinh/evaluation_attacks_theory.md` and `biomedical_privacy.md`. These items are already covered there and are only cross-referenced here: Staab ICLR 2024 basics, DIRI's 9%, retrieval+infilling's 80%, PAPILLON's 50.8% combination leaks, DP-Prompt, "The Attacker Moves Second", and the classical rate–distortion/privacy-funnel references.

---

## Q1. Attacks: what can an LLM adversary recover or infer from redacted, masked, rewritten or DP-sanitized text, documents and images?

### Takeaway
Every sanitization family has now been broken by an LLM adversary in at least one published setting:
- **Removing explicit identifiers:** Azure PII removal leaves 74% of MedQA information inferable. Masking all labelled PHI still lets DIRI re-identify 9% of notes.
- **Entity masking:** an agentic attacker with web search still succeeds on 85.3% of masked transcripts.
- **Word-level DP:** black-box LLMs reconstruct 72–94% of word-level-DP-sanitized text.
- **Answer-level inference:** with a privacy prompt, direct leakage is near zero, yet inferential leakage stays at 16–25%.

The strongest attacks of 2025–2026 are **agentic**: they combine an LLM with web search or retrieval. Without retrieval, attacks are weak. Once the target appears in a retrieved result, they succeed more than 88% of the time.

### Cited Findings

**Attribute inference from text (the Staab line)**
- *Beyond Memorization* (Staab, Vero, Balunović, Vechev, ICLR 2024). The dataset is PersonalReddit: 520 profiles labelled with 8 attributes (location, income, sex, age and others). GPT-4 reaches about 85% top-1 and 95.8% top-3 accuracy, at roughly 100× lower cost and 240× less time than human labellers. Text anonymizers and model alignment did not stop it. — [arXiv 2310.07298](https://arxiv.org/abs/2310.07298) [K for exact numbers]
- *SynthPAI* (Yukhymenko, Staab, Vero, Vechev; NeurIPS 2024 D&B). A synthetic dataset of about 7.8k Reddit-style comments with attribute labels, built so attribute-inference research can be shared without real users. Humans could barely tell its comments from real ones. — [arXiv 2406.07217](https://arxiv.org/abs/2406.07217) [K]
- *InferPriv* (Huang, Fu, Meng, Chaudhuri; arXiv 2610.34640, 25 Oct 2026). The setting is an honest-but-curious recipient inferring a user's sensitive attribute from an assistant's *reply* to a routine task. "Inferential leakage substantially exceeds direct leakage across models and prompts." With a privacy-aware system prompt, three frontier models reach near-zero direct leakage but keep 16.2–25.2% inferential leakage. — [arXiv 2610.34640](https://arxiv.org/abs/2610.34640) [V]
- TRACE ("Stop Tracking Me!") claims to cut attribute-inference accuracy from about 50% to below 5%. It is already covered in evaluation_attacks_theory.md. — [arXiv 2602.11528](https://arxiv.org/html/2602.11528) [S]

**Re-identification of anonymized / de-identified text**
- *A False Sense of Privacy* (Xin, Mireshghallah, Li, Duan, Kim, Choi, Tsvetkov, Oh, Koh; arXiv 2504.21035, v4 Mar 2026). The paper attacks released, sanitized data with a re-identification framework that targets "nuanced textual markers". The dataset is MedQA. Azure PII removal "fails to protect 74% of information". Harmless auxiliary details, such as routine social activities, let the attacker infer age or substance-use history. DP reduces risk but "significantly reduces utility". — [arXiv 2504.21035](https://arxiv.org/abs/2504.21035) [V]
- *AgentDoxx* (Wen & Li; arXiv 2610.05586, Oct 2026):
  - Setup: 822 synthetic interview transcripts grounded in real public people with known identities, and 15 model configurations, with web search isolated as a variable.
  - Without search, open-weight models identify 15–28% of transcripts.
  - Once the target appears in a retrieved result, identification succeeds in more than 88% of cases.
  - **With entity masking, at least one attacker still succeeds on 85.3%** of a stratified sample.
  - Privacy instructions "suppress naming but not retrieval". Some configurations score 0% on naming yet still retrieve the subject in up to 62% of transcripts.
  - The authors propose using attack trajectories to localize identifying spans for anonymization. This is proposed, not shown.
  - [arXiv 2610.05586](https://arxiv.org/abs/2610.05586) [V]
- *RAT-Bench* (Krčo, Yao, Meeus, de Montjoye; arXiv 2602.12806, Feb 2026):
  - Synthetic text is generated from US demographic statistics, with direct and indirect identifiers across domains and languages.
  - Risk is scored as **population-level re-identification** from the attributes an LLM attacker infers correctly.
  - Even the best tools fail on non-standard direct identifiers and on indirect identifiers. Presidio and Anthropic's PII purifier are among those tested.
  - LLM anonymizers trade off privacy and utility better, at higher compute cost.
  - [arXiv 2602.12806](https://arxiv.org/abs/2602.12806) [V; no numbers on abstract page]
- *Paradox of De-identification* (NYU, arXiv 2602.08997, Feb 2026):
  - Data: 222,949 NYU Langone notes scrubbed with Philter.
  - An LLM predicts six demographic attributes for a linkage attack.
  - The maximum *unique* re-identification risk is only 0.34%, but accuracy is "significantly exceeding random chance".
  - The authors warn about agentic attackers that use web search.
  - [arXiv 2602.08997](https://arxiv.org/pdf/2602.08997) [S]. The 0.34% figure is from a snippet; verify it.
- Classical baselines that an LLM attacker should be compared against:
  - TAB, the Text Anonymization Benchmark (Pilán et al., *Computational Linguistics* 2022), with span-level disclosure-risk metrics — [arXiv 2202.00443](https://arxiv.org/abs/2202.00443) [K]
  - ML-based re-identification attacks for evaluating anonymized documents (Manzanares-Salor, Sánchez, Lison, *DMKD* 2024) — [Springer](https://link.springer.com/article/10.1007/s10618-024-01066-3) [K, URL unverified]

**Reconstruction of masked spans / DP-sanitized text**
- *Reconstruction of DP Text Sanitization via LLMs* (Pang, Lu, Wang, Fu, Zhou, Xue; arXiv 2410.12443, v3 Sep 2025, RAID 2025):
  - There are two attacks: a black-box attack that gives the LLM sample pairs as instructions, and a white-box attack that fine-tunes on them.
  - Black-box reconstruction of **word-level DP** on WikiMIA: 72.18% (LLaMA-2-70B), 82.39% (LLaMA-3-70B), 75.35% (Gemma-2), 91.2% (GPT-4o), 94.01% (Claude-3.5 Sonnet).
  - A search snippet ties the word-level result to ε = 12. The abstract does not state ε.
  - [arXiv 2410.12443](https://arxiv.org/abs/2410.12443) [V for the rates; S for ε]
- *Limits of word-level DP* (Mattern, Weggenmann, Kerschbaum; NAACL Findings 2022) shows that word-level metric-DP (embedding-noise) mechanisms give weak protection, and that their guarantees are calibrated per word, not per document. — [arXiv 2205.02130](https://arxiv.org/abs/2205.02130) [K]
- *RedactBuster* (2025) infers the **entity type** of redacted tokens in real redacted documents with 0.958 accuracy, using only context and the shape of the redaction. — [PDF](https://enrichers.ngi.eu/wp-content/uploads/2025/05/RedactBuster-Entity-Type-Recognition-from-Redacted-Documents.pdf) [S]
- Retrieval+infilling recovers up to 80% of de-identified spans; see biomedical_privacy.md. — [arXiv 2505.12859](https://arxiv.org/pdf/2505.12859v1)
- Embedding inversion (vec2text, Morris et al., EMNLP 2023) recovers 92% of 32-token inputs exactly from text embeddings. This matters when a delegated pipeline sends embeddings instead of text. — [arXiv 2310.06816](https://arxiv.org/abs/2310.06816) [K]

**Mosaic / multi-turn aggregation**
- The direct literature here is thin. CAMP (arXiv 2604.16521) states that progressive cross-turn PII accumulation "has not yet been directly studied". "The Sum Leaks More Than Its Parts" (arXiv 2509.14284) studies compositional leakage across agents. Both are covered in evaluation_attacks_theory.md [S].
- My searches found no Staab-style follow-up that benchmarks attribute inference *accumulated over turns* of one user session. InferPriv's abstract does not say whether it is multi-turn. [gap]
- The theoretical analogue is the minimax setting in which several adversaries pool side information: no single adversary can reconstruct the data, but together they can. — [arXiv 2507.17942](https://arxiv.org/abs/2507.17942) [V]; [Entropy e28101054](https://doi.org/10.3390/e28101054) [S]

**Images and documents (blur, pixelation, masking, defacing)**
- *On the (In)effectiveness of Mosaicing and Blurring* (Hill, Zhou, Saul, Shacham; PETS 2016). Hidden Markov models recover redacted text of arbitrary length from mosaiced or blurred images. — [PDF](https://hovav.net/ucsd/dist/redaction.pdf) [S]
- *Defeating Image Obfuscation with Deep Learning* (McPherson, Shokri, Shmatikov, 2016). CNNs re-identify faces and digits through pixelation, blur and P3 encryption well above chance. — [arXiv 1609.00408](https://arxiv.org/abs/1609.00408) [K]
- Bishop Fox's *Unredacter* (2021) recovers pixelated text by brute force: it renders candidate strings and compares them with the pixelated image. — [blog summary](https://stateofsurveillance.org/articles/technical/blur-pixelation-censorship-false-security/) [S]
- A redaction paper simulates a "strong adversary" by prompting Claude-3.5-Sonnet to reconstruct redacted spans, and reports the fraction of tokens recovered. — [arXiv 2608.14693](https://arxiv.org/pdf/2608.14693) [S]
- Medical imaging:
  - Diffusion models regenerate faces resembling the originals from **defaced head MRIs**. Surface distance to the original face is significantly smaller than to a population-average face (p < 0.05). — [arXiv 2501.18834](https://arxiv.org/abs/2501.18834v1) [S]
  - A 2026 red-team study applies diffusion-based reconstruction to mri_reface. — [project page](https://chenyugoal.github.io/research_projects/2026_AAIC_Red_Team/) [S]
  - "From Redaction to Restoration" uses Stable Diffusion 2 inpainting to regenerate redacted medical image content. — [arXiv 2604.11376](https://arxiv.org/pdf/2604.11376) [S]
- A PETS 2026 paper (popets-2026-0037) reportedly trains a conditional GAN on protected/original pairs and recovers originals from ten privacy-preserving image methods "with high accuracy". — [PDF](https://www.petsymposium.org/popets/2026/popets-2026-0037.pdf) [S]. I downloaded the PDF but could not extract its text, so title and numbers are unverified.
- PriDM (IEEE TDSC 2025) uses diffusion to recover private content from arbitrarily masked images, including masked faces. — [WSU listing](https://researchers.westernsydney.edu.au/en/publications/pridm-e%EF%AC%80ective-and-universal-privacy-recovery-via-di%EF%AC%80usion-models/) [S]
- A black box drawn over live PDF text leaves the text layer underneath intact. This failure is trivial but still common. — [vendor guide](https://www.screensnap.pro/blog/redact-text) [S, non-academic]

### Inferences
- Attack strength depends mainly on **(i) retrieval/background knowledge** and **(ii) the attacker seeing sanitized/original pairs**. The AgentDoxx search ablation shows (i). Pang et al.'s white-box attack, and its black-box attack with demonstrations, show (ii). A defense evaluated against a zero-shot, no-retrieval LLM is therefore evaluated against a weak adversary.
- The success metrics are not comparable across papers. "% information unprotected" (False Sense), "% transcripts identified" (AgentDoxx), "unique re-identification risk" (NYU), "population risk" (RAT-Bench) and "reconstruction rate" (Pang) measure different things. A clinical method paper should report at least one population-level metric (k-map / uniqueness) and one per-record adversary success rate.
- In medical images, the visual counterpart of text inference attacks is reconstruction by generative inpainting or "refacing". Masking a region is not equivalent to removing information when the anatomy around it is correlated with what was masked.

### Gaps
- No Staab-style benchmark directly measures cumulative attribute inference over a multi-turn delegation session.
- I found no direct reconstruction attack on DP-MLM, and none on DP-BART at small ε, in the abstracts I read.
- I found no peer-reviewed 2024–2026 study of LLM/VLM *deblurring of pixelated text in clinical documents or screenshots*.
- The PETS 2026 image-reconstruction paper's details are unverified.

---

## Q2. Defenses: adversarial/feedback anonymization, RL with an adversary in the reward, DP rewriting, k-anonymity-style, IB/minimax, and surrogate replacement. What do they report?

### Takeaway
The dominant 2024–2026 paradigm puts an **LLM adversary in the loop**, either at inference time or as a training signal: Staab ICLR 2025, then SEAL, AgentStealth, GRASP, IncogniText, RUPTA, AURA and adaptive prompt optimization. These methods beat NER scrubbers and DP rewriting on the privacy–utility trade-off. But almost all of them train and evaluate against the **same kind of fixed, non-retrieving inference adversary**, and none gives a formal guarantee. DP rewriting gives a formal ε, but that ε is hard to interpret, and audits find mechanisms with similar nominal ε differ widely in empirical distinguishability.

### Cited Findings

**Adversarial / feedback-guided anonymization**
- *Language Models are Advanced Anonymizers* (Staab, Vero, Balunović, Vechev; ICLR 2025). An adversarial feedback loop: an inference LLM tries to infer attributes, and its reasoning drives an anonymizer LLM through several rounds. It beats commercial anonymizers, including Azure, on both utility and privacy, and more iterations give a finer trade-off. In the failure cases the paper reports, the adversary can still confidently infer attributes after 5 rounds. — [arXiv 2402.13846](https://arxiv.org/abs/2402.13846); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/f478b2e8ad9ff0756bf5b79fb31c330f-Paper-Conference.pdf) [S]
- *IncogniText* (2024; IJCNLP-AACL 2025). Conditional anonymization that *randomizes* the private attribute toward a false target value, so the adversary is misled rather than left uncertain. The adversary model serves as an early-stopping criterion, which improves both privacy and utility. It reports reducing private-attribute leakage by more than 90%. — [arXiv 2407.02956](https://arxiv.org/pdf/2407.02956); [ACL Anthology 2025.ijcnlp-long.134](https://aclanthology.org/2025.ijcnlp-long.134.pdf) [S; 90% is K]
- *RUPTA, Robust Utility-Preserving Text Anonymization* (ACL 2025). An LLM-based anonymizer that optimizes privacy, judged by a re-identification evaluator, and utility, judged by a task evaluator, with lexicographic optimization. — [ACL Anthology 2025.acl-long.1404](https://aclanthology.org/2025.acl-long.1404.pdf); [arXiv 2407.11770](https://arxiv.org/abs/2407.11770) [S]
- *SEAL* (arXiv 2506.01420, 2025). Distils adversarial anonymizer–inferrer trajectories from a strong teacher into small language models through SFT and preference learning. Outputs that resist inference better and keep more utility are preferred. Inference stays local. — [arXiv 2506.01420](https://arxiv.org/abs/2506.01420) [S]
- *AgentStealth* (arXiv 2506.22508, 2025). One small model plays both anonymizer and attacker. It is trained with online RL, using its own adversarial feedback as the reward. — [arXiv 2506.22508](https://arxiv.org/pdf/2506.22508) [S]
- *GRASP* (Ghiasvand & Sehatbakhsh; arXiv 2608.06526, Aug 2026):
  - Method: GRPO on a Llama-3.1-8B anonymizer. The same model acts as anonymizer, adversary and utility judge, with a self-generated reward and a design "that guards against reward hacking".
  - Evaluation uses frontier-driven adversarial anonymization (Gemini 2.5 Flash, Claude) and three LLM judges.
  - Results: better trade-off than SFT+DPO distillation; comparable or better than frontier pipelines; about 1% of the GPT-4o teacher's cost.
  - The abstract gives no numeric privacy score and does not say whether the evaluation adversaries adapt.
  - [arXiv 2608.06526](https://arxiv.org/abs/2608.06526) [V]
- *Adaptive Text Anonymization* (arXiv 2602.20743, 2026). Treats anonymization as a multi-objective prompt-optimization problem over privacy and utility. — [arXiv 2602.20743](https://arxiv.org/pdf/2602.20743) [S]
- *AURA* (Li, Wen, Li; arXiv 2605.30848, v3 Oct 2026):
  - Method: "mask-reconstruct". It localizes the private spans, then reconstructs them with utility retention, choosing among candidates with adversarial-privacy and utility checks.
  - Evaluation: **agentic web-search re-identification attacks** with three attacker models.
  - Results: lowest agentic re-identification counts among non-DP methods, and +6.4 pp contextual utility at comparable privacy versus the prior LLM anonymizer.
  - Its own search snippet concedes that its scores reflect how the anonymizer interacts with the attacker's search and inference abilities, "rather than a model-independent privacy guarantee". It also finds that one-shot LLM rewriting gives limited protection.
  - [arXiv 2605.30848](https://arxiv.org/abs/2605.30848) [V; caveat quote S]
- *RL-finetuned synthetic rewriting* (Shi et al.; arXiv 2508.19286). Its composite reward covers explicit and implicit privacy, using semantic cues plus an MST-over-latents structure, along with fidelity and diversity. The abstract describes no explicit adversary model and gives no numbers. — [arXiv 2508.19286](https://arxiv.org/abs/2508.19286) [V]
- Need-to-Know (GRPO rewriter, 6.6% hallucination), PAPILLON, PEEP/PROFIT and CAPID are covered in text_delegation_sota.md.

**DP text rewriting**
- DP-BART (Igamberdiev & Habernal 2023) applies local DP with clipping and noise to BART encoder representations. It needs strong pruning and fine-tuning on noise to stay usable. — [arXiv 2302.07636](https://arxiv.org/pdf/2302.07636) [S]
- DP-MLM (Meisenbacher et al., ACL Findings 2024) rewrites token by token with a masked language model under the exponential mechanism. It reports better utility than prior methods at low per-token ε, and calls for unified evaluation. — [arXiv 2407.00637](https://arxiv.org/abs/2407.00637) [S]
- *TeDA* (Li, Grivet Sébert, Xu, McIver, Dras; arXiv 2603.22968, Mar 2026). Empirical calibration of LDP text rewriting by hypothesis-testing distinguishability audits in both surface and embedding space. Mechanisms "with similar nominal ε bounds can imply very different levels of distinguishability". A snippet lists ADePT, DP-BART, DP-MLM, DP-Paraphrase and DP-Prompt as audited. — [arXiv 2603.22968](https://arxiv.org/abs/2603.22968) [V; mechanism list S]
- "Thinking Outside the DP Box" and DP-GTR are covered in evaluation_attacks_theory.md.

**k-anonymity / population-risk style**
- RAT-Bench scores anonymizers by population-level re-identification from inferred attributes, a k-map-style view that accounts for "disparate impact of identifiers". This is the closest 2026 analogue to k-anonymity for free text. — [arXiv 2602.12806](https://arxiv.org/abs/2602.12806) [V]
- I found no 2024–2026 paper that enforces k-anonymity or l-diversity *as a constraint* during LLM rewriting of free text. [gap]

**Minimax / information-theoretic formulations**
- *Minimax Data Sanitization with Distortion Constraint and Adversarial Inference* (Moatazedian, Yakimenka, Chou, Kliewer; IEEE ITW 2025):
  - A privatizer maximizes the minimum loss across two adversaries, each with correlated side information, under a distortion constraint for an authorized reconstructor.
  - It is trained by alternating updates.
  - Closed-form optima exist for the Gaussian and binary cases and serve as benchmarks.
  - The authors relate it to "secret-sharing principles, but with lossy rather than perfect recovery".
  - It is not text-specific.
  - [arXiv 2507.17942](https://arxiv.org/abs/2507.17942) [V]
- *Minimax Filter* (Hamm, JMLR 2017) learns filters as a minimax game between the data owner and an inference adversary. — [arXiv 1610.03577](https://arxiv.org/html/1610.03577) [S]
- Privacy funnel, secure information bottleneck and rate–distortion with equivocation are covered in evaluation_attacks_theory.md.

**Surrogate replacement ("hiding in plain sight", HIPS)**
- HIPS (Carrell et al., JAMIA 2013, with hostile human re-identification tests in 2020). PHI is replaced with realistic same-type surrogates, so residual missed PHI is camouflaged among the fakes. — [Carrell 2013, JAMIA](https://doi.org/10.1136/amiajnl-2012-001034) [K, DOI unverified]
- BRATsynthetic / Markov-chain replacement argues that *consistent* surrogate replacement inherits a "Single Occurrence Re-identification Vulnerability" and proposes Markov-chain replacement to reduce it. — [arXiv 2210.16125](https://arxiv.org/pdf/2210.16125); [Electronics 14:3945 / PMC12536513](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12536513/) [S]
- A multi-detector equivalence study argues surrogates should match the detectability of real PHI. Faker values are often *easier* to detect than real PHI, which lets an attacker separate the fakes from the leaked real values. — [arXiv 2608.03172](https://arxiv.org/html/2608.03172) [S]
- The Dutch HIPS pipeline GHMSCHRFT reports 21 residual PHI spans among 1,039 surrogates in 100 reports. — [SSRN 7556607](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7556607) [S]

**Image defenses**
- Structure Disruption (arXiv 2505.19425) perturbs self-attention queries so diffusion inpainting cannot rebuild the masked structure. — [arXiv 2505.19425](https://arxiv.org/html/2505.19425v1) [S]
- HYDRO claims non-reversible face de-identification without access to the noise process. — [arXiv 2609.27011](https://arxiv.org/pdf/2609.27011) [S]

### Inferences
- **Training and evaluation adversaries are coupled.** SEAL, AgentStealth and GRASP train against themselves or a teacher, and evaluate with LLM inferrers of the same kind: zero-shot, no retrieval, no sanitized/original pairs. AURA is the only defense found that is evaluated against *agentic retrieval* attackers. None is evaluated against a *fine-tuned inverter* of the Pang white-box kind trained on the defense's own outputs. That is the natural "attacker moves second" test.
- IncogniText-style *misdirection* (planting a false attribute value) and HIPS surrogates follow the same principle: **raise adversary confidence in the wrong answer instead of only lowering confidence in the right one.** In clinical settings this risks corrupting task-relevant content, since a planted false age or sex can change the clinical meaning. This tension has not been measured.
- The weakness of surrogates is distributional: if the fakes are distinguishable from real PHI, the camouflage fails. A learned surrogate generator could be trained with a *discriminator* adversary (real vs. surrogate) **and** an *inference* adversary. I found no paper that does both.

### Gaps
- No numeric privacy scores were available for GRASP, SEAL or AgentStealth from the abstract pages I read. Full-text extraction is needed.
- Whether any adversarial anonymizer has been tested against an adaptive attacker that fine-tunes on its outputs is unknown. None was found.

---

## Q3. What guarantees exist against an adaptive inference adversary, and what are the impossibility / trade-off results?

### Takeaway
Formal guarantees against an *adaptive* adversary exist only for DP-style mechanisms, which bound distinguishability of the input regardless of the adversary, and for information-theoretic leakage measures such as mutual information and maximal leakage, which bound any adversary's gain given a known prior. Both come with classic impossibility results under arbitrary auxiliary information. Every LLM anonymizer gives only empirical robustness against the attackers it was tested on, and AURA's authors say so explicitly.

### Cited Findings
- **Impossibility under auxiliary information.** Dwork & Naor (JPC 2010) prove that no useful mechanism can satisfy Dalenius-style semantic security against adversaries with arbitrary auxiliary information. Their example: if the adversary knows "X is 2 inches shorter than the average", releasing the average height reveals X's height. This motivates DP's "participation" guarantee over "nothing learnable". — [JPC paper](https://doi.org/10.29012/jpc.v2i1.585) [K]
- **No free lunch.** Kifer & Machanavajjhala (SIGMOD 2011) show that privacy against inference requires assumptions about how the data is generated. DP does not bound inference about correlated attributes. — [ACM DL](https://doi.org/10.1145/1989323.1989345) [K]
- **Pufferfish.** Kifer & Machanavajjhala (TODS 2014) give an inference-aware framework: secrets, discriminative pairs and data-evolution scenarios. It is the formal template for "protect the masked attribute S, not the record". — [ACM DL](https://doi.org/10.1145/2514689) [K]
- **Maximal leakage.** Issa, Wagner & Kamath (IEEE TIT 2020) define an operational leakage measure that bounds the multiplicative gain of *any* adversary guessing *any* function of the secret. It is adversary-agnostic, which makes it a candidate guarantee for "masked attribute S". — [arXiv 1807.07878](https://arxiv.org/abs/1807.07878) [K]
- **DP text rewriting's ε is not interpretable across mechanisms.** TeDA finds that similar nominal ε gives different empirical distinguishability. Word-level DP at the ε used in practice (about 12) still lets LLMs reconstruct 72–94% of text. — [arXiv 2603.22968](https://arxiv.org/abs/2603.22968) [V]; [arXiv 2410.12443](https://arxiv.org/abs/2410.12443) [V/S]
- **The DP privacy–utility trade-off on semantics.** False Sense reports that DP "significantly reduces the utility". Others note that lowering ε degrades semantic quality and forces a harsh trade-off. — [arXiv 2504.21035](https://arxiv.org/abs/2504.21035) [V]; [arXiv 2508.19286](https://arxiv.org/pdf/2508.19286) [S]
- **Explicit disclaimer of guarantees in LLM anonymization.** AURA states that its re-identification scores are not "a model-independent privacy guarantee". — [arXiv 2605.30848](https://arxiv.org/html/2605.30848) [S]
- **Multi-adversary minimax.** It has closed-form optima only in the Gaussian and binary cases. For high-dimensional data it relies on alternating training, with no convergence-to-robustness guarantee stated in the abstract. — [arXiv 2507.17942](https://arxiv.org/abs/2507.17942) [V]
- **Adaptive-attack precedent.** Twelve jailbreak and injection defenses that reported near-zero ASR were broken at more than 90% by adaptive attacks (USENIX Sec '26). This is the methodological standard an inference-defense paper will be judged against. — covered in evaluation_attacks_theory.md, [arXiv 2510.09023](https://arxiv.org/abs/2510.09023) [S]

### Inferences
- If the task answer Y itself is correlated with the sensitive attribute S (for example, a diagnosis implies sex or age), **perfect privacy for S is incompatible with full utility for Y**. That follows from the privacy-funnel / IB-under-perfect-privacy line (covered elsewhere), where perfect privacy is achievable only when some of the information in X is independent of S. A clinical method should therefore target a *bounded* leakage, such as maximal leakage or an adversary-advantage ≤ δ above a population prior, not zero leakage.
- A defensible guarantee for the user's setting would be a Pufferfish/maximal-leakage bound with respect to an *explicit generative prior over the masked attribute*. The prior could be estimated from population statistics, as RAT-Bench does, and paired with an empirical adaptive-attack evaluation. I found no paper that combines the two for LLM text. This is an inference.

### Gaps
- I found no impossibility result specific to *LLM* rewriting against LLM adversaries; RAT-Bench's "impossible" statement concerns memorization in training. No theorem connects adversary capability (retrieval, model scale) to residual leakage.

---

## Q4. Clinical-specific: surrogate PHI, rare-disease re-identification, LLM de-id vs LLM attackers

### Takeaway
Clinical evidence now shows three things:
- LLM de-identifiers beat purpose-built systems on recall. Best F1 is 0.918 against TiDE's 0.779, and LLMs even find PHI that gold standards miss.
- LLM attackers still re-identify above chance from Safe-Harbor-clean notes: DIRI 9%, NYU 0.34% unique risk, and 74% of MedQA information inferable.
- Surrogates are vulnerable when they are consistent or distinguishable from real PHI.

Rare-disease re-identification has no dedicated LLM-attack study in what I found.

### Cited Findings
- *Institution-Specific LLM Prompting Recovers PHI…* (Palacios et al.; arXiv 2608.17051, Aug 2026):
  - Data: 100 pediatric-oncology notes (5,322 PHI spans) from Texas Children's.
  - Eight LLMs × 3 prompts. The best F1 is 0.918±0.001 against TiDE's 0.779.
  - Naming the missed institutional categories recovered 79% (48/61) of them.
  - 14 agentic/ensemble configurations did not beat a single prompt (F1 0.906–0.907).
  - LLMs surfaced 414 candidate gaps in the gold annotations, of which 227 PHI spans were confirmed.
  - Final recall is 0.981.
  - [arXiv 2608.17051](https://arxiv.org/abs/2608.17051) [V]
- A false sense of protection on the medical text MedQA (74% unprotected after Azure PII removal) — [arXiv 2504.21035](https://arxiv.org/abs/2504.21035) [V]
- Safe Harbor critique: 222,949 NYU notes, 0.34% maximum unique re-identification risk, above chance. — [arXiv 2602.08997](https://arxiv.org/pdf/2602.08997) [S]
- Surrogate weaknesses: consistent-replacement vulnerability (BRATsynthetic), detectability mismatch (2608.03172), and residual PHI of 21 in 1,039 (GHMSCHRFT). See Q2 for sources [S]. A radiology-report study notes that synthetic substitutions "may alter subtle contextual relationships" in clinical text. — [BMC MIDM 2026](https://link.springer.com/article/10.1186/s12911-026-03744-2) [S]
- The healthcare-LLM SoK states that anonymization cannot fully prevent re-identification or linkage by high-resource external attackers. — [arXiv 2601.10004](https://arxiv.org/pdf/2601.10004) [S]
- Medical imaging: defaced MRI can be "refaced" by diffusion models (Q1) — [arXiv 2501.18834](https://arxiv.org/abs/2501.18834v1) [S]
- DIRI (9%) and retrieval+infilling (80%) are covered in biomedical_privacy.md.

### Inferences
- In clinical text, **the diagnosis is the quasi-identifier**. For rare diseases, the condition plus age band plus region can be unique, so masking names and dates is not enough. The task usually needs the diagnosis, so the defense must generalize or perturb the *other* quasi-identifiers. That makes it a conditional k-anonymity / population-risk problem in the style of RAT-Bench, conditioned on the task-necessary field.
- The Palacios result implies the *detector* is no longer the bottleneck. The bottleneck is **semantic inference from what is legitimately kept**, which is exactly what a funnel- or adversary-trained rewriter must address.

### Gaps
- I found no paper on LLM re-identification risk specific to **rare diseases** in 2024–2026 within this search budget.
- I found no evaluation of HIPS surrogates against **LLM** attackers that try to tell surrogates from real PHI. Earlier attack tests used human readers (Carrell 2020).

---

## Q5. Open gaps: which defenses face only weak or fixed adversaries, and is anything robust to an adaptive LLM adversary while keeping utility?

### Takeaway
No method I found is shown to be robust to an adaptive LLM adversary while keeping task utility in a clinical setting. Adversarial anonymizers are robust only to the inference model they loop against. AURA adds agentic retrieval attackers but disclaims guarantees. DP methods have guarantees but lose utility, and empirically their ε does not predict reconstruction.

### Cited Findings
- Defenses evaluated with a fixed or same-family adversary: Staab ICLR 2025 (a GPT-4 inferrer in the loop and at evaluation), SEAL (distilled teacher trajectories), AgentStealth and GRASP (self-adversary in training; frontier LLM inferrers at evaluation), and IncogniText (the adversary used for early stopping). — [2402.13846](https://arxiv.org/abs/2402.13846), [2506.01420](https://arxiv.org/abs/2506.01420), [2506.22508](https://arxiv.org/pdf/2506.22508), [2608.06526](https://arxiv.org/abs/2608.06526), [2407.02956](https://arxiv.org/pdf/2407.02956) [V/S]
- The one defense evaluated against agentic retrieval attackers is AURA. It reports no guarantee and covers only interview transcripts. — [2605.30848](https://arxiv.org/abs/2605.30848) [V]
- Entity masking and privacy instructions fail against agentic attackers: 85.3% succeed, and 62% retrieve the subject with 0% naming. — [2610.05586](https://arxiv.org/abs/2610.05586) [V]
- Prompt-level defenses leave 16.2–25.2% inferential leakage. — [2610.34640](https://arxiv.org/abs/2610.34640) [V]
- Attacks that use sanitized/original pairs reach up to 94% reconstruction. No adversarial anonymizer reports results against such a trained inverter. — [2410.12443](https://arxiv.org/abs/2410.12443) [V]

### Inferences: concrete openings for a PhD method
1. **Evaluation protocol gap.** Define a ladder of adversaries for clinical delegation:
   - A0: zero-shot LLM inferrer.
   - A1: few-shot with sanitized/original pairs.
   - A2: fine-tuned inverter on the defense's own outputs, the Pang-style white-box attack.
   - A3: retrieval/agentic linkage against an auxiliary clinical or population table.
   - A4: multi-turn accumulation over a session.

   Each rung maps to a published attack above. No defense paper reports all five.
2. **Method gap.** Train the rewriter against an **ensemble of adversaries that is refreshed adversarially**, using PSRO or population-based min-max rather than one fixed inferrer. Bound the result by a target maximal-leakage or advantage-over-prior δ for the masked attribute S, and constrain task utility. Utility can be measured by downstream clinical QA or summary fidelity, as PAPILLON and Need-to-Know do. This combines the minimax data-sanitization formulation (ITW 2025) with GRASP-style GRPO.
3. **Surrogate + discriminator.** Generate surrogates so that (a) a discriminator cannot tell surrogate from real PHI, which fixes the Faker detectability issue, and (b) an inference adversary's posterior over the true value stays near the prior. This targets the HIPS weaknesses directly.
4. **Rare-disease conditional anonymity.** Keep the task-necessary diagnosis. Generalize the other quasi-identifiers until the population-level match set (k-map), computed from registry or population statistics as in RAT-Bench, reaches k. Then evaluate with A3.
5. **Cross-modal.** Apply the same ladder to burned-in PHI and defaced images, where diffusion refacing and inpainting are the A2/A3 analogues.

### Gaps
- Full-text numbers are missing for SEAL, AgentStealth, GRASP, RUPTA, IncogniText and RAT-Bench, because only abstracts or snippets were read. Verify them before citing figures.
- Unverified from this session: PETS 2026-0037 contents; the NYU 0.34% figure; the ε used in Pang et al.; the exact Staab 2024 accuracies (85% / 95.8%); IncogniText's ">90%".
