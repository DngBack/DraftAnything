# Novelty check: forgetting in fast-weight memories (delta rule / GDN / TTT) as continual linear regression

Date: 2026-12-12. Coverage 2019-2026, focused on 2024-2026. Sources: web search, arXiv abstract and HTML pages.
Caveat: for many 2026 preprints only the abstract was checked. The KLA full text was checked. The FALCON PDF could not be text-extracted, so I read its abstract only. **Read FALCON (2608.27763) and ICCL-theory (2605.28705) in full before submission.**

Planned contribution (for reference): treat the recurrent state S_t of DeltaNet/GDN/TTT/Longhorn/Titans as an online
linear-regression learner over in-context segments (tasks). Derive closed-form in-context forgetting as a function of d_k, beta,
alpha, segment length, and inter-segment similarity (principal/Friedrichs angles of key subspaces, target-map similarity), using
Evron'22 / Goldfarb'24 / Lin'23 / Kaczmarz theory. Then derive a theory-motivated gate and test it on multi-segment AR and small LMs.
Paper 2: consolidate fast-weight state into slow sparse-memory weights across sessions.

---------------------------------------------------------------------------------------------------
## A. HIGHEST-OVERLAP PAPERS (must cite and differentiate)

| Paper | What it shows | Overlap |
|---|---|---|
| **Kaczmarz Linear Attention (KLA)**, Zou, Ren, Liu, May 2026. https://arxiv.org/abs/2605.08587 | Reads the GDN write as a Kaczmarz projection and derives a key-norm-normalized step beta/||k||^2. Thm 1: projection = exact line search = normalized SGD. Prop 2: per-token residual contraction. Results: +7 pts MQAR over GDN, better ppl at 0.4B. **No multi-segment forgetting analysis, no rates, no task similarity or angles, and no citation of Evron/continual-regression work** (full text checked). | **Medium-high.** Takes the Kaczmarz to delta-rule link (our item 2) and the "theory-derived step size" idea. Our gate must go beyond normalization (it is a baseline). We supply the missing multi-step and multi-segment analysis. |
| **Fast Weight Attention for Continual Learning (FALCON)**, Zhang, ..., Gu, Yao, Aug 2026. https://arxiv.org/abs/2608.27763 | Treats fast-weight and SSM state updates as online continual-learning rules (read-after-write). Derives normalized first-order updates for squared-error and inner-product objectives (Falcon-1/2/3). Frames the design as "temporal alignment, plasticity, forgetting, bounded rehearsal". Experiments: LM and length extrapolation on addition. Abstract only; theory content not verified. | **Medium-high on framing** ("state = continual learner"). Appears to be a design paper, not a forgetting-vs-similarity theory. Read it in full. |
| **Understanding Generalization and Forgetting in In-Context Continual Learning**, Li, Ding, Hu, ICML 2026. https://arxiv.org/abs/2605.28705 | Claims the "first theoretical framework" for in-context CL. (Masked) linear self-attention over sequential tasks in one prompt. Closed-form errors with a bias-variance-interference decomposition. Aligned future tasks amplify forgetting, and forgetting comes from attention reweighting, not information loss. Explains order effects. | **Medium-high on the question, low-medium on the object.** It studies a trained LSA doing ICL of regression tasks (the ICL-as-GD line), with no delta rule, no decay gate, no capacity/d_k effect, and no Kaczmarz angles. We must position against it explicitly: our learner is the recurrent memory state (memorization of key-to-value maps), with erasure via the delta rule and gates. |
| **Palimpsa: Learning to Remember, Learn, and Forget in Attention-Based Models**, Bonnet, ..., Neftci, Feb 2026. https://arxiv.org/abs/2602.09075 | Views ICL as continual learning with a stability-plasticity dilemma. Bayesian metaplasticity for gated linear attention: GLA variants are posterior approximations, and Mamba2 is the forgetting-dominated case. Better on MQAR. | **Medium.** Same framing, and also a "principled gate". Bayesian/metaplastic, not a closed-form forgetting theory. A gate baseline. |
| **Learning to Adapt: ICL Beyond Stationarity**, Qin, Jiang, Zhu, ICLR 2026. https://arxiv.org/abs/2604.10946 | Theory of GLA on non-stationary (AR(1)-drifting) regression. The gate is a learnable recency bias, and GLA beats LA. Convergence to a global minimum. | **Medium for the gate part.** Drift, not piecewise segments. No delta rule, no key-subspace geometry. |
| **Gating is Weighting**, Li et al., 2025. https://arxiv.org/abs/2504.04308 | GLA implements weighted preconditioned GD for ICL; optimal weighting under multitask prompts. | **Low-medium.** |

## B. Delta rule / fast-weight / TTT as online regression (framing, all cite)
- Schlag, Irie, Schmidhuber 2021, Linear Transformers are Secretly FWPs. https://arxiv.org/abs/2102.11174 . Introduces the delta rule for linear attention. Argues capacity is limited by d_k (at most d orthogonal keys) and that the additive (Hebbian) rule causes interference. Qualitative capacity argument only. Overlap: low (it motivates our question).
- Irie et al. 2021, Going Beyond Linear Transformers with Recurrent FWPs. https://arxiv.org/abs/2106.06295 . Low.
- Yang et al. 2024, Parallelizing Linear Transformers with the Delta Rule (DeltaNet). https://arxiv.org/abs/2406.06484 . Delta rule as online SGD on ||Sk-v||^2. Low.
- Yang, Kautz, Hatamizadeh, ICLR 2025, Gated Delta Networks. https://arxiv.org/abs/2412.06464 . Gate as adaptive weight decay in the online-learning view. Qualitative "erase vs. decay" story. Low-medium: our theory should explain *when* alpha helps (segment switches).
- Liu et al. 2024, Longhorn: SSMs are Amortized Online Learners. https://arxiv.org/abs/2407.14207 . Per-token implicit online regression gives beta = 1/(1+k^T k), which is closely related to KLA. Medium on the "derive the update from an objective" idea, low on forgetting.
- Wang, Shi, Fox 2025, Test-time regression. https://arxiv.org/abs/2501.12352 . Unifies sequence layers as weighted regression (weights, function class, optimizer). Explains linear attention's failure under correlated keys. Medium framing; no cross-segment forgetting.
- Behrouz et al. 2025, MIRAS: It's All Connected. https://arxiv.org/abs/2504.13173 . Attentional bias plus retention gate as a regularizer, in an online-optimization view. Medium on framing ("retention = forgetting gate derived from an objective"); no forgetting theory.
- Behrouz et al. 2025, Titans. https://arxiv.org/abs/2501.00663 . Behrouz et al. 2025, ATLAS. https://arxiv.org/abs/2505.23735 (states that delta-rule matrix memory has sub-linear capacity in its parameters, and proposes the Omega rule over windows). Nested Learning, https://arxiv.org/abs/2512.24695 . Low-medium.
- Sun et al. 2024, TTT layers (Learning to (Learn at Test Time)). https://arxiv.org/abs/2407.04620 . Low.
- von Oswald et al. 2025, MesaNet (ICLR 2026). https://arxiv.org/abs/2506.05233 . Solves in-context ridge regression exactly at every step, which is the "optimal offline learner" baseline for our forgetting curves. Medium as a reference point.
- Siems et al. 2025, DeltaProduct. https://arxiv.org/abs/2502.10297 . Multiple Householder/Kaczmarz steps per token, with expressivity theory. Low-medium (a multi-sweep Kaczmarz analogue).
- Comba (2025) https://arxiv.org/abs/2506.02475 ; RWKV-7 Goose (2025) https://arxiv.org/abs/2503.14456 (generalized delta rule, vector gates, expressivity theory) ; Lattice (2025) https://arxiv.org/abs/2504.05646 (orthogonal-complement updates to reduce interference, which our principal-angle analysis can explain); Preconditioned DeltaNet (2026) https://arxiv.org/abs/2604.21100 . Low-medium; all are architecture papers.
- Gated DeltaNet-2 (NeurIPS 2026). https://arxiv.org/abs/2605.22791 . Decouples channel-wise erase and write gates; interference discussed qualitatively. Medium as a gate baseline.
- KDA+ (Nov 2026). https://arxiv.org/abs/2611.34051 . Stability theory: non-normal erase operators cause exponential state growth; gives a sqrt(T) bound. Low-medium (stability, not forgetting); cite as complementary.
- FG^2-GDN (2026) https://arxiv.org/abs/2604.19021 (channel-wise beta). Kalman Linear Attention (2026) https://arxiv.org/abs/2602.10743 . Low.
- Learning in the Recurrent State: GD with linear RNNs (2024). https://arxiv.org/abs/2410.11687 . Low.

## C. Recency, forgetting and capacity analyses of SSMs / linear attention
- Wang et al. 2025, Understanding and Mitigating Bottlenecks of SSMs through Recency and Over-smoothing. https://arxiv.org/abs/2501.00658 . Recency bias is intrinsic to SSMs and linear attention. Low-medium.
- Primacy and recency in Mamba (2025) https://arxiv.org/abs/2506.15156 ; Understanding Input Selectivity in Mamba (2025) https://arxiv.org/abs/2506.11891 ; Characterizing Mamba's selective memory (2025) https://arxiv.org/abs/2512.15653 . Low.
- Stuffed Mamba / state collapse (Chen et al. 2024). https://arxiv.org/abs/2410.07145 . Forgetting is learned only when the training length exceeds state capacity. Low-medium (empirical).
- Arora et al. 2023, Zoology (MQAR, with a state-size vs. recall bound for gated convolutions). https://arxiv.org/abs/2312.04927 ; Based (2024) https://arxiv.org/abs/2402.18668 (recall-memory tradeoff). Low-medium.
- Lindqvist and Orvieto, Nov 2026, Eliciting the Recall Capacity of Linear Attention. https://arxiv.org/abs/2611.32969 . Empirical: recall scales with state size. Low.
- Okpekpe and Orvieto 2025, Revisiting associative recall in modern recurrent models. https://arxiv.org/abs/2508.19029 (verify ID). Low.
- **Classical palimpsest theory (important and often forgotten):** Nadal, Toulouse, Changeux, Dehaene 1986; Parisi 1986, "A memory which forgets" (J. Phys. A); Amit and Fusi 1994; Fusi, Drew, Abbott 2005 (cascade synapses); Benna and Fusi 2016 (Nat. Neurosci., memory consolidation). These give capacity and forgetting curves for Hebbian memories with decay, which is exactly gated linear attention without the delta term. Our delta-rule, angle-dependent results generalize these. Also Hopfield capacity with the delta/pseudo-inverse rule (Gardner 1988; Personnaz et al. 1985) and Ramsauer et al. 2020, Hopfield Networks is All You Need https://arxiv.org/abs/2008.02217 .
- Irie, Csordas, Schmidhuber, Automating Continual Learning / Metalearning CL Algorithms (TMLR 2025). https://arxiv.org/abs/2312.00276 . Names "in-context catastrophic forgetting" in delta-rule self-referential FWPs; meta-learned fix tested on Split-MNIST. Empirical. Medium on the term and setting; no theory.

## D. Continual linear regression / Kaczmarz theory (the toolkit)
- Evron et al. COLT 2022. https://arxiv.org/abs/2205.09588 . Rank-1 tasks are exactly Kaczmarz. Two-task forgetting goes as cos^2 of the Friedrichs angle; T^2/k cyclic bounds; random-order bounds.
- Evron et al. 2025, Better Rates for Continual Linear Models (CL to SGD and back). https://arxiv.org/abs/2504.04579 . Dimension-independent rates.
- Are Greedy Task Orderings Better Than Random? (2025). https://arxiv.org/abs/2510.19941 .
- Swartworth et al. NeurIPS 2023, Nearly optimal bounds for cyclic forgetting. https://arxiv.org/abs/2307.02632 (verify ID).
- Goldfarb and Hand, AISTATS 2023. https://arxiv.org/abs/2207.06475 ; Goldfarb, Evron, Weinberger, Soudry, Hand, ICLR 2024, Joint effect of task similarity and overparameterization. https://arxiv.org/abs/2401.12617 . Forgetting is non-monotone in similarity: intermediate similarity is worst.
- Lin, Ju, Liang, Shroff, ICML 2023, Theory on Forgetting and Generalization of CL. https://arxiv.org/abs/2302.05836 .
- Disentangling and mitigating task similarity in CL (2024). https://arxiv.org/abs/2405.20236 .
- Lee et al. 2021, Continual learning in the teacher-student setup: impact of task similarity (ICML). Relevant to target-map similarity.
- **Finding: no paper applies this toolkit to the recurrent state of delta-rule layers** (no hits for Kaczmarz, alternating projections, Friedrichs/principal angles, or Evron combined with DeltaNet/GDN/TTT). KLA uses Kaczmarz only as a one-step projection and cites none of these.

## E. Consolidation of fast or contextual memory into slow weights (Paper 2)
- Lin et al. 2025, Continual Learning via Sparse Memory Finetuning (Meta FAIR). https://arxiv.org/abs/2510.15103 . Updates only memory-layer slots that are TF-IDF-overrepresented. Forgetting of NaturalQuestions after learning TriviaQA facts: 11% (sparse memory FT) vs 71% (LoRA) vs 89% (full FT). Follow-ups: https://arxiv.org/abs/2604.05248 (KL-based slot scoring), https://arxiv.org/abs/2605.03229 .
- Eyuboglu et al. 2025, Cartridges (self-study context distillation into a KV prefix). https://arxiv.org/abs/2506.06266 .
- Doc-to-LoRA (2026). https://arxiv.org/abs/2602.15902 . A hypernetwork maps a context to LoRA in one pass.
- Generative Adapter (Chen et al. 2024). https://arxiv.org/abs/2411.05877 . Memory Decoder (2025). https://arxiv.org/abs/2508.09874 . SEAL, Self-Adapting LMs (2025). https://arxiv.org/abs/2506.10943 . Context distillation (Snell et al. 2022). https://arxiv.org/abs/2209.15189 .
- Do Language Models Need Sleep? (Lee, McLeish, Goldstein, Fanti 2026). https://arxiv.org/abs/2605.26099 . Offline recurrence folds the evicted KV context into SSM fast weights (within a session, KV to fast weights, not fast to slow). Medium.
- vSFT: Learning to Verbally Tune Agents at Test Time (2026). https://arxiv.org/abs/2611.34440 . Frames D2L-style hypernetworks as a fast-to-slow pathway from KV to LoRA. Medium.
- Replay in the Silent Degrees of Freedom (2026). https://arxiv.org/abs/2609.31630 . Low (check).
- Neuroscience framing: Benna and Fusi 2016; McClelland et al. 1995 (complementary learning systems); Irie et al. 2025 review "Fast weight programming and linear transformers: from ML to neurobiology" (verify).
- **Finding:** no paper found that distills the *recurrent delta-rule state* S_T (rather than the KV cache or raw context) into sparse memory-layer slots across sessions. One informal blog post states this gap explicitly. The gap is moderately open, but D2L, Cartridges, sparse memory FT and the sleep paper are close on adjacent axes. Paper 2 is lower-novelty and higher-competition than Paper 1.

## F. Synthetic benchmarks
- MQAR (Zoology). https://arxiv.org/abs/2312.04927 . Standard; tests capacity, not overwrite.
- PI-LLM, Unable to Forget: Proactive Interference (Wang and Sun, ICML 2025 LCFM workshop). https://arxiv.org/abs/2506.08184 ; data at https://huggingface.co/datasets/giantfish-fly/pi-llm . Streams key-value updates and queries the latest value; accuracy decays log-linearly with the number of interfering updates. Good for real LMs and for testing GDN-based LMs.
- Overwrite and streaming MQAR variants: Naju diagnostic suite (T4 overwrite) https://arxiv.org/abs/2607.21000 ; Muir streaming MQAR with overwrites https://arxiv.org/abs/2611.08376 .
- RULER multi-key NIAH (Hsieh et al. 2024). https://arxiv.org/abs/2404.06654 .
- Gap: no benchmark varies **inter-segment key-subspace angle and target-map similarity** in a controlled way. A "multi-segment MQAR with controlled principal angles" is a novel and useful contribution in its own right.

---------------------------------------------------------------------------------------------------
## VERDICT

**Already done (do not claim):**
- "The delta rule / TTT / linear attention state is an online regression or online learner": Schlag 2021, DeltaNet, Longhorn, test-time regression, MIRAS, FALCON.
- "The delta rule is a Kaczmarz projection; normalize the step by ||k||^2": KLA 2026 (and implicitly Longhorn).
- "ICL in linear attention is continual learning, with forgetting tied to task alignment": ICCL theory (ICML 2026), Palimpsa, Irie's ACL.
- Recency-bias theory for SSMs; GLA theory on drifting regression.

**Still novel (as far as found):**
1. Closed-form, **multi-step / multi-segment** forgetting of the delta-rule and gated-delta-rule recurrent state, using continual-linear-regression theory (Evron/Goldfarb/Lin) with **key-subspace principal (Friedrichs) angles**, target-map similarity, d_k, beta, alpha and segment length as explicit variables. Nobody connects Evron-style CL theory to DeltaNet/GDN/TTT.
2. A **phase diagram for when the decay gate alpha helps vs. hurts** (similar vs. dissimilar segments, capacity regime), which is the delta-rule analogue of Goldfarb's non-monotone similarity effect. It also unifies palimpsest (Hebbian + decay) and Kaczmarz (delta) forgetting.
3. A gate derived from this theory, e.g. a similarity- or angle-aware alpha, or projection-based protection, that goes beyond KLA's normalization. Required baselines: GDN, KLA/Longhorn normalization, GDN-2, Palimpsa, MesaNet (optimal).
4. A controlled multi-segment AR benchmark with tunable subspace angles; validation on PI-LLM with small GDN LMs.

**Risks:** KLA and FALCON are very recent and close. A reviewer may say "this is Evron et al. applied to DeltaNet". Defend with (a) the decay gate plus finite beta (relaxed, damped Kaczmarz with shrinkage, which is not covered by Evron's projection-to-convergence setting), (b) learned, input-dependent keys and gates, (c) empirical confirmation in trained models, and (d) a gate that actually improves results.

**Recommended positioning:** "The delta-rule state is a continual learner *inside* a sequence. We import the theory of continual linear regression to predict in-context forgetting, and show that it explains and improves gating." Differentiate from ICCL-theory (trained LSA doing ICL, no erasure or decay), from KLA/Longhorn (single-step normalization, no cross-segment analysis), and from FALCON/MIRAS (design frameworks without forgetting-vs-similarity laws).

**Core related-work list:** Schlag'21; Irie'21; DeltaNet'24; Gated DeltaNet'25; Longhorn'24; Test-time regression'25; MIRAS'25; Titans/ATLAS'25; TTT'24; MesaNet'25; DeltaProduct'25; RWKV-7'25; Lattice'25; KLA'26; FALCON'26; GDN-2'26; KDA+'26; ICCL-theory'26; Palimpsa'26; Learning-to-Adapt'26; Gating-is-Weighting'25; SSM recency'25; Zoology'23; PI-LLM'25; Evron'22/'25; Goldfarb'23/'24; Lin'23; Swartworth'23; palimpsest classics (Nadal'86, Parisi'86, Amit-Fusi'94, Fusi'05, Benna-Fusi'16); Irie ACL'23/'25. For Paper 2 add sparse memory FT'25, Cartridges'25, D2L'26, Generative Adapter'24, Memory Decoder'25, SEAL'25, LM-Sleep'26, vSFT'26.
