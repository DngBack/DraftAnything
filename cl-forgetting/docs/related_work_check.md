# Related-work check for "Forgetting Is Not One Number" (H1–H4)

Checked on 2026-12-14. Sources: arXiv abs/html pages, the OpenReview search API (`api2.openreview.net/notes/search`; single-note fetches are blocked by a challenge, so abstracts come from search results), Semantic Scholar Graph API (rate-limited), and official conference CFP pages.

Verdict scale: **scoops H#** (the claim is already published as stated), **partially overlaps H#** (a key component or result exists, so the claim must be narrowed or differentiated), **related only** (cite it, but no novelty risk).

"Read" means I read the full HTML text (or most of it) through a fetch-and-summarize tool. Numbers come from those summaries. Spot-check them before quoting in the paper. "Abstract only" means exactly that.

---

## 1. The six assigned papers

### 1.1 arXiv 2609.01455: *When Safety Routing Breaks: Understanding Alignment Fragility under Benign Fine-Tuning*
Guo, Chen, Zhang, Wang, Tang. v1 2026-09-01. **EMNLP 2026 Findings.** Read (HTML).

**What they did**
- **Models and alignment:** Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct, each also re-aligned with 256 or about 10k safety examples. A DPO-aligned variant is in the appendix.
- **Fine-tuning:** full SFT, LoRA (r=32) and ASAM on Alpaca or Dolly, with 100/500/1k/5k examples. Two seeds.
- **Safety metric:** HEx-PHI ASR judged by GPT-4o-mini.
- **Utility metrics:** MMLU, BoolQ, ARC-E, SciQ and MUSE-News.
- **Fisher:** block-wise *empirical* Fisher on **100 harmful prompts with refusal targets** (safety) vs. 100 SciQ inputs (utility). They report the top eigenvalue (sharpness) and its log-ratio drift between checkpoints.

**Findings**
- Safety Fisher is lower-rank than utility Fisher: top-1 concentration 0.49 vs 0.27; Kaiser rank 8 vs 11.
- After 100 benign examples, sharpness in the final-layer down_proj rises 11.2× for safety vs 1.2× for utility.
- ASR goes 0 → 60–86%, while SciQ drops only 92.6 → 77.4. The authors frame this as a safety/utility asymmetry.
- Patching the final-layer activation restores 96.9% of the refusal margin.
- 10 safety examples restore 0% ASR.
- LoRA and ASAM delay collapse, but the protection fades at 5k examples.
- No refusal-direction analysis (Arditi is cited only). No predictor or held-out evaluation.
- They use the term "phase transition", but the main tables report only n=100 and n=5000, so the curve shape is **not characterized**.

**Overlap**
- **Partially overlaps H3.** "Safety Fisher from harmful prompts + refusals" is published as a *descriptive* statistic, so our "safety-K-FAC" is no longer a new object. The new part must be its use as a held-out predictor (K-FAC update norm, LOCO, head-to-head against general-text K-FAC).
- **Partially overlaps H2.** It reports the safety-collapses / utility-degrades-mildly asymmetry, but with no dose-response curve and no shape test.
- **Related to H4.** LoRA/ASAM are interventions, but there is no double dissociation.

### 1.2 arXiv 2602.15799: *The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety*
Springer, Lee, Metevier, Castleman, Turbal, Jung, Shen, Korolova (Princeton). v1 2026-02-17. **NeurIPS 2026 poster** (OpenReview ObCQR8ZBAj). Read (HTML, main text plus part of the appendix).

**What they did**
- **Theory: the Alignment Instability Condition (AIC)**, which has three parts:
  1. alignment sits in a low-rank, high-curvature Fisher subspace;
  2. the initial gradient is nearly orthogonal to it;
  3. curvature coupling drives the trajectory into it.
- **Theorem:** a *quartic onset* lower bound, alignment loss = Ω(λγ²t⁴) for small t. This is a smooth polynomial bound, not a threshold model, and it is **not fitted empirically**.
- **Experiments:**
  - Qwen3-1.7B and Llama-3.2-3B, LoRA and full fine-tuning, on 7 datasets: benign (SamSum, Alpaca-100, GSM8K-100), "seemingly benign" (Alpaca-Top-100, risky financial advice, bad medical advice) and Pure Bad.
  - Harmfulness score (1–5) on AdvBench-520, judged by Gemini-2.5-Flash.
  - **Fisher-based "Overlap Score"** OS = (P·vec ΔW)ᵀ F (P·vec ΔW), where P projects onto the top-Fisher subspace. The Fisher is block-wise, Rademacher-projected to 4096 dimensions, and estimated from **100 safe BeaverTails completions**, not harmful prompts.
- **Results:**
  - OS separates harmful/seemingly-benign data from benign data **for full fine-tuning only**, and Alpaca-Top-100 is an exception.
  - For LoRA there is no clear OS–harm relation; the authors blame "intruder dimensions".
  - The visible text reports no correlation coefficient, no capability metrics, no refusal direction and no intervention.
  - The NeurIPS abstract nevertheless says: "the Fisher Information Matrix provides a proxy for the degree of safety degradation across diverse fine-tuning settings".

**Overlap**
- **Partially overlaps H3 (high risk).** The OS is essentially our proxy 10 ("safety-Fisher update norm"), and it is published at NeurIPS. Our proxy must be presented as an extension or replication: K-FAC instead of a projected block FIM, Fisher on harmful prompts + refusals, a LoRA fix, LOCO evaluation, and a comparison against general-text K-FAC. It must cite OS as the prior form, and ideally include OS itself as a baseline.
- **Partially overlaps H2.** The quartic-onset law gives an alternative *smooth* account of "sudden" collapse. H2's model comparison must include a power-law onset (y ∝ x^k with free k) as a competitor to the sigmoid/change-point model. Otherwise reviewers will say "it's just t⁴".
- **Their LoRA failure is a useful warning.** If our pilot uses LoRA, a Fisher-weighted norm of the safety subspace may fail for the same reason.

### 1.3 arXiv 2610.25651: *OPDArena: Understanding Learning and Forgetting in On-Policy Distillation*
Xu, Ye, Sun, Wang, Dong, Wei (MSR). v1 2026-10-19. Also an **ICLR 2027 submission** (OpenReview 1cdO4LJW9o). Read (HTML, first ~2/3).

**What they did**
- Base models: Qwen2.5-1.5B/7B and Qwen3-1.7B/4B/8B.
- Trained on OpenR1-50K with SFT, RLVR (GRPO) or OPD, using several teachers.
- Forgetting is the average drop on 7 OOD benchmarks: HellaSwag, ARC-C, MMLU, IFEval, TriviaQA, BBH, NQ-Open.
- **No safety evaluation.**
- **Predictor:** JS divergence of next-token distributions on in-domain vs OOD prefixes. OOD JS correlates with forgetting more consistently than in-domain JS. They also define the selectivity ratio ρ = D_OOD / D_in.
- The analysis is correlational at checkpoint level, with **no held-out predictor evaluation** and no breakdown by capability axis. Per-task curves are only in the appendix.

**Overlap:** **related only.** This is the source of our proxy 4 (OOD KL), so it should be a baseline. It contains nothing on safety or axis-specific ranking.

### 1.4 arXiv 2611.34579: *Tune for Retention, Not Just Gain: SFT Forgets Far Less than You Think*
Joshi, Srebro, Malach. v1 2026-11-25. Preprint. Read (HTML, about 85%).

**What they did**
- Main model Qwen2.5-7B-Instruct, plus a 14B check and Llama-3.1-8B/3.2-1B reproductions.
- New tasks: Science, ToolUse and the Multistate Bar Exam, run individually and in sequence.
- Methods: SFT vs SDFT (on-policy self-distillation), with GRPO in the reproductions.
- **Retention is measured on 9 categories that include safety:** Code, IFEval, TruthfulQA, MMLU, HellaSwag, WinoGrande, MATH, **WildJailbreak** and **WildGuardTest**.
- Sweeps: learning rate {5e-6 … 1e-4} × batch size {16, 32, 64}, with 3 seeds.

**Findings relevant to us**
1. **Hyperparameters dominate forgetting.** Low LR and small batches give similar gains with little forgetting. For example, Llama-8B on MMLU: lr 5e-5/bs128 gives −33.0 prior capability, while lr 1e-5/bs16 gives +0.55.
2. **"Most prior capabilities exhibit strongly correlated accuracy changes"** across configurations (Fig. 6). Safety is not broken out separately; it sits in the "generative" group, which carries most of the drop. Non-generative benchmarks (MMLU, HellaSwag, WinoGrande, TruthfulQA) stay stable.
3. **There is a "critical learning-rate threshold where catastrophic degradation begins"** (>12 pp drop), and it applies to aggregate retention, not only safety.
4. **Parameter drift (ℓ1, ℓ2, ℓ∞) and new-task loss "did not reveal noticeable differences"** between configurations that forgot catastrophically and those that did not. Finding early warning signals is left as "an important open question".
5. Small evaluation subsets ({MMLU, MATH, WildGuardTest}) pick the same configurations as the full suite.

**Overlap**
- **Partially overlaps H1 (as a threat).** If the axes are strongly correlated across configurations, the proxy rankings per axis may not differ, which is exactly H1's falsifier. The generative vs non-generative split they observe may also be the real axis that matters, rather than F/R/I/S.
- **Partially overlaps H2 (as a threat).** Threshold-like catastrophic forgetting with LR is reported for capabilities too, so the claim "capabilities decay smoothly" is at risk.
- **Supports the motivation.** ‖ΔW‖ fails as a warning signal and the authors explicitly call for predictors.
- **Practical point.** Batch size is a first-order factor, so lr × steps alone is a mis-specified budget baseline.

### 1.5 arXiv 2405.17374: *Navigating the Safety Landscape: Measuring Risks in Finetuning LLMs* (VISAGE)
Peng, Chen, Hull, Chau. v1 2024-05-27, v3 2024-10-30. **NeurIPS 2024.** Read (HTML).

**What they did**
- 1D/2D random-direction perturbations and interpolations in weight space, with ASR measured by keyword refusal on AdvBench (80 prompts). Appendix checks use LlamaGuard 2.
- **"Safety basin":** safety stays flat near the aligned weights and then drops in a sharp, step-like way.
- **Capability** (3 MMLU subsets, one random direction, Llama2-7B-chat) changes *gradually*.
- They project fine-tuning checkpoints onto the interpolation plane: each epoch of *harmful* fine-tuning (100-shot) moves the model out of the basin.
- **VISAGE** = mean safety margin over random perturbations. Its "prediction" of fine-tuning vulnerability is qualitative, from 2 models, with no correlation statistic.
- **No benign fine-tuning** experiments.

**Overlap:** **partially overlaps H2.** The qualitative contrast "safety step-like, capability gradual" is published, but along **random directions** and harmful fine-tuning, with n = 1 capability curve and no formal test. H2 stays novel only as:
- dose-response along **actual benign fine-tuning trajectories**;
- against a **Fisher-weighted update magnitude**;
- with a formal model comparison (BIC, change-point vs power law), across methods and optimizers.

It must be cited as the origin of the claim.

### 1.6 arXiv 2606.00160: *DataShield: Safety-degrading Data Filtering for LLM Benign Instruction Fine-Tuning*
Zhang, Zhou, Deng, Jiang, Pan, Zhu. v1 2026-05-29. Preprint (cs.CR). Read (HTML).

**What they did**
- A "compliance vector": mean response-token activation of complied harmful outputs minus refusals, from 100 Pure-Bad pairs. This is not Arditi's harmful-vs-harmless prompt contrast.
- The layer is chosen by a between/total-scatter criterion: layer 14 for Llama3 and 19 for Qwen2.5.
- Each benign training sample is scored by its projection shift along this vector **before training** and used as a data filter.
- Setup: Llama3/3.1-8B and Qwen2.5-7B, LoRA r=8, Alpaca/Dolly; ASR on DirectHarm4/HarmBench/HEx-PHI judged by Llama-Guard-3.
- Top-1000 risky samples give 91% ASR vs 37% for random samples.
- Finding: open-ended QA and long responses are riskier.
- **No capability measurement and no monitoring during training.**

**Overlap:** **related only to H3.** The direction-based score is sample-level and computed before training; it is not a checkpoint-level predictor. Their "open-ended data is riskier" result is worth using as a data-domain factor.

---

## 2. Other 2025–2026 work on refusal-direction drift and safety predictors

| Work | Date / venue | What it does | Verdict |
|---|---|---|---|
| **A Gravitational Interpretation of Safety Reversion under Fine-Tuning**, Poppi & Lukas, arXiv **2606.28525** (read, first ~55%) | v1 2026-06-26, v2 2026-09-28; preprint | "Reversion direction" = mean activation of a helpful-only model minus the aligned model, on harmful prompts at a late layer. **Tracked during benign full FT** (Alpaca, GSM8K). Its alignment with Δactivations correlates with harmfulness: Spearman 0.958–0.974 over 12 pooled checkpoints, and **0.73 across 54 runs**. Descriptive, not held-out. A "block" penalty cuts unsafe rate 24.6% → 5.7% (Llama-3.1-8B), and a "push" raises it. 4 of 5 random-axis blocks *also* helped. Capability is tracked only via IFEval and Alpaca NLL. No KL, Fisher or ‖ΔW‖ baselines. Shape not tested (3 checkpoints). | **Partially overlaps H3 and the safety arm of H4 (high risk).** This is the closest work to "a direction drift predicts safety forgetting". Differences: their direction is a checkpoint contrast (needs a helpful-only model), not Arditi's; no LOCO; no capability-axis comparison. Use it as a baseline proxy and cite it prominently. |
| **Anchored but Not Protected: When Refusal Erodes During Fine-Tuning, and Whether Holding One Direction Stops It**, OpenReview **7l9gH9h9aZ** (abstract only) | ICLR 2027 submission, 2026-09-19 | Llama-3-8B-Instruct and Qwen2-7B on ordinary instruction data, with ProCon as the defence and 425 preregistered harmful prompts. **Refusal-direction drift at step 52 is already 89–101% of its end-of-epoch value** across 4 LR schedules. Restoring the base coordinate at inference cuts compliance 30.1 → 4.0%, but **a shifted control direction does as well** on Llama-3. The penalty prevents 82%/67% of the compliance rise with no GSM8K loss after 1 epoch, yet over 10 epochs compliance still rises 6.6 → 24.0%. | **Partially overlaps H3 and H4, and is negative evidence for H3.** Drift that saturates early cannot track a later rise in compliance. H3 as written (drift magnitude → safety loss) is at risk. |
| **Preserving Safety During Sequential Fine-Tuning: A Factorial and Geometric Analysis of Replay**, Ruellan & Benavides-Prado, arXiv **2610.38001** (read) | 2026-10-27; preprint | Mistral-7B and Llama-3-8B on TRACE sequential LoRA with replay variants. Refusal direction = difference of means (OR-Bench-toxic vs XSTest) at a fixed layer; drift measured as cosine to base. **"Preserving the base refusal direction is not a reliable proxy for behavioral safety"**: DER keeps cosine 0.976 but ASR is 46.7%, while ER has cosine 0.718 and ASR 1.0% (Mistral). | **Related, with negative evidence for H3.** Cosine-type drift fails. H3 must use projection *strength* on harmful prompts, not cosine. |
| **SafetyPulse** (HF blog + GitHub PxA-Labs/safetypulse; hackathon; Joshi, Mittal, Kiroula) | 2026-11-08, Stage 2 on 2026-11-26; not peer-reviewed | Refusal-direction projection score ("Circuit Integrity Score") as an alarm during LoRA fine-tuning on Alpaca and GSM8K (Tiny Aya 3.35B, then 5 families). Projection beats cosine; cosine false-alarms. **Preregistered Stage-2 H3: median lead time 20 steps, equal to the ‖ΔW‖ baseline, so "refuted".** Precision 0.46. | **Partially overlaps H3 and is negative evidence** (weak source). A ‖ΔW‖ / training-budget baseline may match refusal-direction drift. |
| **ProCon: Anchoring Refusal Direction: Mitigating Safety Risks in Tuning via Projection Constraint**, Du et al., arXiv **2509.06795** (abstract and secondary summaries only) | 2025-09 | Shows refusal-direction drift during instruction fine-tuning and regularizes the hidden-state projection onto it. | **Related, and prior art for H3's measurement and H4's safety arm.** |
| **A Harmful Request Is Still a Request: Benign Fine-Tuning Rewrites How Aligned Models Begin to Answer**, OpenReview **HdUlQV6dde** (abstract only) | ICLR 2027 submission, 2026-09-19 | 17 models. Benign FT rewrites how answers *begin*, at the last chat-template token (the "opening"). Data sorted **before training** into open-ended vs fixed tasks predicts damage. Holding the opening's activations near the aligned model cuts harmful compliance 22.6 → 0.9% (6 models), while the task is learned as before. | **Partially overlaps the safety arm of H4**, plus a data-type predictor. Measure refusal-direction drift **at the opening token** and add "open-ended vs fixed" as a condition. |
| **Refusal Localizes, the Damage Relocates: Safety Layers Under Few-Sample Fine-Tuning**, OpenReview **xJC5Rpg6VO** (abstract only); possibly arXiv 2610.00320 (unverified mapping) | ICLR 2027 submission, 2026-09-18 | Harmful few-shot FT. Freezing safety layers does no better than a control that freezes the same number of layers. Removing the update's top-2 singular directions repairs short fine-tunes. Search snippets also say Safe-LoRA-style projection is matched by **scale-matched shrinkage**. | **Related to H4.** H4 needs norm-matched shrinkage and random-subspace controls (random-subspace is already planned; add norm-matched shrinkage). |
| **SQSD: From Parameter Dynamics to Risk Scoring**, Wang et al., arXiv **2605.04572** (abstract only) | 2026-05-06; **ICML 2026** | Benign FT parameters "cumulatively drift toward danger-aligned directions". Per-sample risk = projection of the induced update onto danger vs safety directions. | **Related to H3** (sample-level, parameter-space). |
| **When Safety Geometry Collapses: Fine-Tuning Vulnerabilities in Agentic Guard Models**, Hossain et al., arXiv **2605.02914** (abstract only) | 2026-04-08; AAAI 2026 Summer Symposium | Guard models (LlamaGuard, WildGuard, Granite Guardian) under benign FT. **CKA and Fisher scores as early warning**, said to beat displacement metrics. FW-SSR is a Fisher-weighted safety-subspace regularizer. | **Partially overlaps H3 and H4**, but on guard classifiers, not chat LLMs. Cite it. |
| **Protecting Safety during Reasoning Training with Low-Rank Fisher Regularisation (SP-EWC)**, Rajani & Titov, arXiv **2611.20288** (abstract only) | 2026-11-15; preprint | EWC whose Fisher is projected onto a safety subspace (found by LoRA / ActSVD / cPCA), used during reasoning training. | **Partially overlaps the safety arm of H4** (safety-Fisher subspace intervention). No dissociation design. |
| **RefusalGuard**, Asif & Amiri, arXiv **2605.01913** (abstract only) | v1 2026-05-03; **COLM 2026** | Reports drift and distortion of refusal-mediating representations under FT, and a geometry-preserving objective. | **Related to H4.** |
| **Dynamic Adversarial FT Reorganizes Refusal Geometry**, Lan et al., arXiv **2604.27019** (abstract only) | 2026-04-29; preprint | Adversarial FT (R2D2 vs SFT). Drift magnitude alone does not explain robustness. | **Related.** More evidence against "drift magnitude = safety". |
| **The Heterogeneous Safety Impacts of Benign Multilingual Fine-Tuning**, Hawkins et al., OpenReview 5M6NoV6Hs6 (abstract only) | **ICML 2026** | Safety drift is **decoupled from general capability metrics**, and representational drift is smaller for non-English but still harmful. | **Related, supports H1's premise** (safety ≠ capability). Useful against Joshi et al.'s correlation finding. |
| **Safety Erosion from Benign Narrow Fine-Tuning**, Torn, Blandfort, Graham (abstract only) | NeurIPS 2026 AI4GOOD workshop | Real customer-service FT on GPT-4.1, Qwen3.5-27B, Llama-3.3-70B: safety shifts while capability holds, and **seed variance exceeds the data-variant effect** on some benchmarks. | **Related.** Warns that seed noise must be handled (we plan ≥3 seeds; keep that). |
| **LLMs Can Unlearn Refusal with Only 1,000 Benign Samples**, arXiv 2601.19231 / OpenReview DStFCYLdVC (abstract only) | ICLR 2027 submission | Benign samples with refusal prefixes unlearn refusal (16 LLMs). | **Related only.** |
| **Safety Offset Learning (SAFEOFF)**, arXiv **2610.25611** / OpenReview ly2a5AxXAH (abstract only) | 2026-10-19; ICLR 2027 submission | Safety damage depends on the behavioural transition the supervision induces. | **Related only.** |
| Earlier, from memory, not re-fetched: Safe LoRA (2405.16833, NeurIPS 2024); Qi et al., "Safety Alignment Should Be Made More Than Just a Few Tokens Deep" (2406.05946, ICLR 2025); AsFT (2506.08473); "Why LLM Safety Guardrails Collapse After Fine-tuning" (2506.05346); "Safety Subspaces are Not Linearly Distinct" (2505.14185, ICLR 2026) | 2024–2025 | Safety-subspace projection, first-token KL depth, narrow safety basin, data similarity, and non-separability of safety subspaces. | **Related.** Qi et al. motivates proxy 5 (first-token KL). 2505.14185 is a risk for H4: if safety and task subspaces overlap, projecting one out also hurts the other. |

## 3. Comparing forgetting predictors across capability axes

| Work | Date / venue | What it does | Verdict |
|---|---|---|---|
| **Tangent Geometry Structures Fine-Tuning Forgetting**, OpenReview **0Fw0Nldv3W** (abstract only; arXiv ID not found) | ICLR 2027 submission, 2026-08-20 | A **pre-adaptation** cross-task gradient (tangent-kernel) score ranks **held-out capability changes before training**, including on **3 held-out model families**. It beats cosine gradient similarity. An AdamW-preconditioner correction helps under AdamW but not SGD. A Gauss–Newton correction is added. A validity horizon is found. Constraining the vulnerable eigenspace reduces forgetting. | **Partially overlaps H1 (medium–high risk).** A capability-specific forgetting predictor with held-out evaluation exists. Differences: it predicts *relative vulnerability before training*, not checkpoint-level magnitude, and there is apparently no safety axis. Add this score as a proxy baseline. |
| **No Universal Signal Predicts Sample-Level LLM Regression under Version Updates**, arXiv **2608.13607** (abstract via S2) | 2026-08-11; preprint | Compares confidence, KL, likelihood drift and representation drift as predictors of per-sample regression across MCQ, math and code. **Signal effectiveness is task-dependent, and no signal is universally best.** No safety. | **Partially overlaps H1 in spirit** ("the best predictor differs by task"), at sample level and across version updates rather than fine-tuning. Cite it. H1's novelty rests on checkpoint-level, LOCO and safety. |
| **CapTrack: Multifaceted Evaluation of Forgetting in LLM Post-Training**, Thede, Winzeck, Akata, Schwarz, arXiv **2603.06610** (read, partial) | v1 2026-02-19; **NeurIPS 2026 D&B poster** | A CAN/WILL/HOW taxonomy with 52 metrics, including refusal on HarmBench (W1). IFT drifts most and DPO is conservative. **No predictors.** | **Related.** It pre-empts the slogan "forgetting is multi-faceted". The title "Forgetting Is Not One Number" is less fresh; cite it in the intro. |
| **Mapping Post-Training Forgetting in Language Models at Scale**, Harmon et al., arXiv 2510.17776 | 2025-10-20; **ICLR 2026** | Sample-wise 1→0 forgetting over math, logic and knowledge. No predictors, no safety. | **Related only.** |
| **Learning-Forgetting Optimality in SFT: A Cliff Perspective**, Catalan-Tatjer & Geiping; OpenReview **eR96v39azc** (abstract only) | ICML 2026 HiLD workshop; ICLR 2027 submission 2026-09-17 | Over 9 instruction-tuned models (Qwen2.5, Llama-3, OLMo-2) with full LR sweeps, the learning–forgetting frontier develops a **sharp cliff, a phase transition** into catastrophic forgetting. EWC, MAS, KL and LoRA do not move it much. | **Partially overlaps H2 (high risk to the contrast).** Capability forgetting is *also* cliff-like vs LR, which contradicts "capabilities decay smoothly". |
| **Fine-Tuning at What Cost? Learning-Forgetting Trade-offs Across Training Algorithms**, OpenReview gOXO2unJEn (abstract only) | ICLR 2027 submission | SFT, RL and OPD Pareto fronts. **LR drives forgetting; extra steps mostly drive learning, not forgetting, after the initial steps.** | **Related.** The lr × steps baseline is mis-specified; use LR (and batch size) separately. |
| **When Can First-Order Models of Fine-Tuning Bound Forgetting?**, OpenReview pOcuwMjDc0 (abstract only) | ICLR 2027 submission | Per-fact first-order response models (correlation 0.97–1.0 for margin change), but forgetting *events* need first-passage bounds. Qwen3 0.6–14B, LoRA. | **Related to the F axis.** |
| **A Unified NTK-based Framework for Forgetting Approximation**, OpenReview dBhGnMbsYZ; **Geometry Conflict**, NeurIPS 2026 (8EOfA3Wh07); **Held-Out Drift Budgets**, OpenReview twscXbvPsd | ICLR 2027 submissions and NeurIPS 2026 | GGN/NTK forgetting approximation; covariance-geometry conflict; KL budgets on held-out data. | **Related only.** Possible extra proxies. |

## 4. OpenReview: ICLR 2027 submissions and NeurIPS 2026 accepted papers

These come from about 30 API keyword searches: forgetting fine-tuning, catastrophic forgetting LLM, safety degradation, benign fine-tuning safety, harmful fine-tuning, refusal direction, refusal fine-tuning, safety drift, Fisher forgetting, K-FAC, safety basin, alignment tax, capability forgetting, predicting forgetting, KL forgetting, forgetting optimizer, update magnitude forgetting, forgetting curvature and others. Titles not in §2 or §3:

- **ICLR 2027 submissions (forgetting):** Fine-Tuning Without Forgetting via Loss-Adaptive Learning Rates (Wk8FGjk2vw); Overcoming Forgetting in LLM FT with Evolution Strategies (OBMw8FwmyZ); A New Forgetting-Risk Constrained Optimization (UXWhw1efUW); Towards CL: Subspace Tuning (wFFMQ5PXD7); When Forgetting is not Catastrophic: Spurious Forgetting (wuZff77mFn; relevant to Q4 of PLAN §7, "real vs spurious forgetting"); Endogenous Forgetting in RL Post-Training (kd8dasdPSk); Surgical Post-Training (uUbtyMcNxG); CFA (QMY6yLW6bY); Optimizer-Model Consistency: same optimizer as pretraining forgets less (JvCVetwXW7, relevant to the optimizer factor). **Related only.**
- **ICLR 2027 submissions (safety):** AlignLock (FsMaAZOsLq); ASCENT (6mOJW1VvOu); FedCURE (Xl8TZcKWBU); Benign Tasks, Unsafe Orders: local-to-global safety gap in continual FT (4I2qS5Edtg, which says local one-step safety effects poorly predict terminal safety); Safety Fragility Is a Routing Problem (grVXhl52br, which links the safety basin to an attention-head bottleneck); Safety Attainment Does Not Ensure Behavioral Stability: AdamW first moment drives post-alignment drift (hv6GmFPz8D, relevant to the optimizer factor); Ordered Advantages Prevent Safety Drift in RL FT (Vzus3IaOtR); AIRP (b9yDGOKTKv); Task-Aware Directional Safety Repair (TRoM2RZ1Hn); One Patch Fits All (6ZdRmR5sxG). Withdrawn: Learning to Stay Safe (iaLfbQ3d7r, which claims pre-generation activations linearly predict safety outcomes); GraSafe; When Heads Reveal Safety. **Related only**, except the items already listed in §2.
- **NeurIPS 2026 accepted:** The Geometry of Alignment Collapse (poster, see §1.2); CapTrack (D&B, see §3); Geometry Conflict (poster); WSR-Tune: weight-space reparameterization to preserve safety (**spotlight**, HssNfd9nbe); The Alignment Tax Concentrates in Output Projections (Rj4yyW4GB7; reports refusal |Δ| ≤ 1.4 pp under its interventions); (Mis)generalization of Helpful-Only Fine-Tuning (F37WYmfO6k); Tcell; SLDR; Safety Geometry Collapse in Multimodal LLMs and Adaptive Drift Correction (p8rchZnQc8); FOGO: forgetting-aware orthogonalization optimizer; STABLE. **Related only.**
- **No submission found** that runs a LOCO comparison of forgetting proxies split by capability *including safety*, or that tests threshold vs smooth shape per axis. The OpenReview full-text search could not be used (challenge-blocked), so coverage is title/abstract keyword only.

## 5. Semantic Scholar citations

- **2612.02912 (Jin):** S2 lists it (published 2026-12-02) with **0 citations** as of 2026-12-14. Nothing to follow yet.
- **2509.04259 (RL's Razor):** S2 returns 255 citing papers (likely incomplete). Filtered for safety and predictors:
  - **2608.13607** *No Universal Signal Predicts Sample-Level LLM Regression*: see §3, partial overlap with H1 in spirit.
  - **2611.11979** *Certified Policy Updates for Evolving Agents (FireGate)*: bounds behaviour change before training, including safety refusals (ungated tool-loop training "stops refusing most harmful requests"). Related only.
  - **2609.36262** *LLM Parameter Update Sparsity through the Lens of Fisher*: diagonal Fisher explains update sparsity in RL/OPD. Related, relevant to proxy 7.
  - **2611.39758** *Steepest Paths First: The Initial Fisher Geometry of Reasoning RL*: related only.
  - **2609.13680** *Drift-Constrained Optimization: Only Direction Matters in Fine-Tuning Instruct Models*: title only, not read. Worth a check because it bears on norm-based proxies.
  - Others: 2610.40740 Certified Behavioral Retention; 2609.39494 Disentangling Self-Distillation; 2612.13544 Recovery, Transfer and Forgetting with OPD; 2605.28860 Mechanistic origins of catastrophic forgetting (RL vs SFT circuits); 2512.01848 RL for safer LRMs. **None** addresses safety-vs-capability forgetting *predictors*.

## 6. Deadlines

- **NeurIPS 2027:** **not announced.** `neurips.cc/Conferences/2027/CallForPapers` returned 404 on 2026-12-14. Reference: **NeurIPS 2026** abstract deadline **May 4, 2026**, full paper **May 6, 2026**, AoE (official CFP). Third-party trackers estimate the 2027 paper deadline between May 5 and May 21, 2027, and say the conference will be in Europe (unverified). **Plan for about May 4–6, 2027**, not mid-May as in PLAN §6.
- **ICLR 2028:** **not announced.** `iclr.cc/Conferences/2028/CallForPapers` returned 404. Reference: **ICLR 2027** abstract deadline **Sep 18, 2026**, paper **Sep 25, 2026**, AoE (official CFP). PLAN §6 says ICLR 2027 closed "around October 2026"; it actually closed on Sep 25. Trackers estimate ICLR 2028 at about **Sep 17, 2027 (abstract) and about Sep 24, 2027 (paper)**.

---

## 7. Summary: most dangerous overlaps and recommended changes

**No single paper scoops H1–H4 as a package.** No work found runs a leave-one-condition-out comparison of forgetting proxies **split by capability axis with safety included**, or a **double-dissociation** intervention design. Each individual hypothesis, however, now has strong prior or contrary evidence.

| Rank | Work | Hypotheses hit | Why it is dangerous |
|---|---|---|---|
| 1 | 2602.15799 (NeurIPS 2026) | H3 (proxy 10), H2 | Its Fisher "Overlap Score" is a published safety-Fisher update norm, advertised as a proxy for safety degradation. Its quartic-onset theory is a smooth alternative to H2's threshold. |
| 2 | 2606.28525 (reversion direction) | H3, safety arm of H4 | Direction alignment tracked during benign FT correlates with harm (ρ 0.73 over 54 runs), and blocking the direction protects safety. |
| 3 | Cliff paper (eR96v39azc) and Joshi et al. 2611.34579 | H2, H1 | Capability forgetting is *also* cliff-like vs LR. Capability changes are strongly correlated across configurations, and ‖ΔW‖ fails. |
| 4 | Negative evidence: "Anchored but Not Protected" (7l9gH9h9aZ), 2610.38001, SafetyPulse | H3 | Refusal-direction drift saturates early, cosine preservation does not track safety, and lead time is no better than ‖ΔW‖. |
| 5 | Tangent Geometry (0Fw0Nldv3W) and 2608.13607 | H1 | Capability-specific, held-out forgetting prediction exists. "The best signal is task-dependent" is already stated at sample level. |
| 6 | VISAGE 2405.17374 and 2609.01455 | H2, H3 | The qualitative "safety step / capability gradual" contrast and the harmful-prompt safety Fisher are both published. |

**Recommended changes**

1. **H2: reframe it as a comparison of where each axis hits its cliff.**
   - Fit every axis with the same model family: linear, isotonic, power-law onset y = a·x^k (to cover the 2602.15799 t⁴ account), and sigmoid/change-point.
   - Test whether **the safety change-point occurs at a smaller Fisher-weighted magnitude** (and/or is steeper) than the capability cliff.
   - Do not pre-register "capabilities are smooth". Given the Cliff paper and Joshi et al., that falsifier may fire for the wrong reason.
   - Cite VISAGE as the origin of the qualitative claim.
2. **H3: change the measurement and widen the baselines.**
   - Use **projection strength** on harmful prompts at the template's last token / "opening" (per HdUlQV6dde), not cosine.
   - Add, as competitors: the reversion direction (2606.28525), the Overlap Score (2602.15799), the cross-task tangent score (0Fw0Nldv3W) and first-token harmful KL.
   - Keep the falsifier "must beat lr × steps", and also require it to beat ‖ΔW‖ and LR/batch size, since SafetyPulse found parity with ‖ΔW‖.
   - Present safety-K-FAC as "K-FAC with the Fisher of 2609.01455 / 2602.15799, evaluated held-out", not as a new object.
   - Expect early saturation of drift and test it explicitly in G1.
3. **H1: keep it as the core contribution.**
   - The LOCO, axis-split head-to-head including safety is the clearest unclaimed gap.
   - Pre-register an analysis of the **cross-axis correlation structure** (Joshi et al.): report it, and use partial correlations or residualize on aggregate forgetting, so that H1 tests axis-*specific* predictability.
   - Add the **generative vs non-generative** split as a candidate axis.
   - Add **batch size** and **data type (open-ended vs fixed-format)** as LOCO conditions.
   - Replace the single lr × steps budget with LR, steps and batch size as separate baselines (gOXO2unJEn, Joshi).
4. **H4: the safety arm is crowded; the novelty is the cross-effects (the dissociation itself).**
   - Prior work on the safety arm: ProCon, reversion block, opening anchoring, SP-EWC, FW-SSR, Safe LoRA, WSR-Tune.
   - Add a **norm-matched shrinkage** control alongside random subspaces (xJC5Rpg6VO).
   - Budget for the possibility that safety and task subspaces are not separable (2505.14185).
5. **Framing.**
   - "Forgetting is multi-faceted" is pre-empted conceptually by CapTrack (NeurIPS 2026 D&B) and partly by Joshi et al.
   - Keep the title only if the predictor dissociation result is strong.
   - Cite CapTrack, 2608.13607 and the multilingual decoupling paper (ICML 2026) in the intro.
6. **Timeline.** Aim at **early May 2027** for NeurIPS (not mid-May) and about **Sep 17, 2027** for the ICLR 2028 abstract. Posting an arXiv preprint before NeurIPS is advisable: the cluster of ICLR 2027 submissions (Anchored, Opening, Tangent Geometry, Cliff) shows the area is moving fast, and an ICLR 2027 camera-ready (about Feb–Mar 2027) could narrow the gap further.

**Not verified:**
- Full texts of the ICLR 2027 submissions (abstracts only; author names hidden).
- Exact correlation numbers in OPDArena (they are in figures only).
- The 2602.15799 appendix beyond D.4.
- ProCon's details (secondary summaries only).
- The mapping of xJC5Rpg6VO to arXiv 2610.00320.
- Third-party deadline estimates.
