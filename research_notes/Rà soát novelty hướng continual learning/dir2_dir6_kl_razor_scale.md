# Novelty review: Direction 2 (extending RL's Razor / SDFT) and Direction 6 (scale vs. forgetting via laziness)

Scope: prior work as of 14 Dec 2026. Method: web search, arXiv API abstracts (primary source), and the Semantic Scholar citation graph. On 14 Dec 2026, Semantic Scholar listed 255 papers citing RL's Razor (2509.04259), 9 citing Graldi et al. (2506.16884), 54 citing Kalajdzievski (2401.05605) and 49 citing Bethune et al. (2502.06042). Unless marked otherwise, the claims below come from arXiv abstracts. Bodies were not read unless stated. "[unverified]" marks claims seen only in snippets or secondary sources.

**Correction to the source report.** The earlier report cites "Bethune et al. 2025, arXiv 2512.22337". That pairing is wrong. 2512.22337 is Riemer, Miehling, Liu, Bouneffouf and Campbell, *The Effectiveness of Approximate Regularized Replay for Efficient SFT of LLMs* (26 Dec 2025). It proposes KL-to-initial plus approximate replay for LoRA SFT on Qwen and contains no scale law ([arXiv](https://arxiv.org/abs/2512.22337)). The Bethune et al. scaling-law paper is 2502.06042 ([arXiv](https://arxiv.org/abs/2502.06042)).

---

## Q1. Who has extended or challenged RL's Razor and SDFT (late 2025–2026), and has anyone tested KL-to-base on multi-turn agents, tool use or preference optimization?

### Takeaway
The area is very crowded: more than 250 citing papers, many of them directly on point. The literature now splits into three camps:
- **Support:** on-policy data mitigates forgetting (Chen et al.; Lai et al.; TMS; OPD studies).
- **Challenge:** SFT forgets little once hyperparameters are tuned for retention (Joshi/Srebro/Malach). Learning rate, not rollout policy, governs forgetting (Piskorz et al.). KL does not transfer as a predictor across optimizers (Jin, 2612.02912). On-policy self-distillation can forget more than GRPO (Wang et al.). RL still forgets in sequential post-training (Luo et al., "RL Forgets!").
- **Fixes:** many "KL-aware / on-policy SFT" variants.

Tool use appears only in method papers (TRSD, PG-SFT, SeTPO), not in a test of the KL law. **I found no paper that tests KL-to-base as a forgetting predictor for multi-turn agents. I also found none that does so for DPO/preference updates.** These are the remaining openings, and both are narrow.

### Cited Findings

**Anchor papers**
- **RL's Razor** (Shenfeld, Pari, Agrawal; arXiv 2509.04259, Sep 2025). Forward KL from the base model, measured on the new task, predicts forgetting. The paper attributes RL's lower forgetting to an implicit bias toward KL-minimal solutions. Its RL is GRPO with no KL penalty and no clipping. It reports R²≈0.96 (quadratic fit) on ParityMNIST, a toy setting. [arXiv](https://arxiv.org/pdf/2509.04259); [ICLR 2026 proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/618c95f4557c15b253fb0e6f548ea0c0-Paper-Conference.pdf). Venue is ambiguous: an ICLR 2026 proceedings PDF and a NeurIPS 2025 virtual page both exist ([NeurIPS page](https://neurips.cc/virtual/2025/123874)). The NeurIPS entry may be a workshop [unverified]. Sakana AI published an independent MNIST replication: SFT on the KL-minimal label distribution reaches the same Pareto frontier as RL ([GitHub](https://github.com/SakanaAI/rl-razor-mnist)).
- **SDFT** (Shenfeld, Damani, Hübotter, Agrawal; arXiv 2601.19897, 27 Jan 2026; ICML 2026, PMLR v306). A demonstration-conditioned copy of the model acts as teacher, and training minimizes reverse KL on the model's own (on-policy) samples. The paper reports higher new-task accuracy and less forgetting than SFT, including in sequential skill learning. [arXiv](https://arxiv.org/html/2601.19897); [PMLR](https://proceedings.mlr.press/v306/shenfeld26a.html)

**Supporting or replicating the on-policy story**
- **Retaining by Doing** (H. Chen, Razin, Narasimhan, D. Chen; arXiv 2510.18874, Oct 2025; ICML 2026).
  - RL forgets less than SFT on Llama and Qwen across instruction following, knowledge and arithmetic. The authors attribute this to mode-seeking on on-policy data, not to the KL penalty or advantage estimation.
  - "Iterative-SFT" (regenerating approximately on-policy data at the start of each epoch) closes much of the gap.
  - Caveat: with a uni-modal initial policy, SFT can be *more* robust than RL.
  - Its appendix reports only a **moderate pooled Pearson r=0.52** between KL and non-target drop. The relation breaks down when comparing Self-SFT and SFT.
  - [arXiv](https://arxiv.org/abs/2510.18874); [PMLR](https://proceedings.mlr.press/v306/chen26do.html)
- **RFT naturally mitigates forgetting** (Lai et al.; arXiv 2507.05386, Jul 2025). On Qwen2.5-VL-7B continual post-training, RFT preserves prior tasks while SFT forgets. The stability "is not primarily due to KL penalty or CoT". [arXiv](https://arxiv.org/abs/2507.05386)
- **TMS: Trajectory-Mixed Supervision** (Khan et al.; arXiv 2602.03073, Feb 2026). This is reward-free "on-policy SFT" built from the model's own past checkpoints. It shifts the accuracy-retention Pareto frontier toward RL, but "RL remains the gold standard for retention". Policy-Label Divergence predicts forgetting. **This directly covers "can on-policy SFT variants close the gap with RL".** [arXiv](https://arxiv.org/abs/2602.03073)
- **Finetuning with Sampling** (Karan, S. Chen, Du; arXiv 2610.02140, Oct 2026). MCMC turns off-policy traces into near-on-policy data. It reports that SFT "rival[s] prevailing posttraining techniques… forgetting less than strong on-policy baselines". [arXiv](https://arxiv.org/abs/2610.02140)
- **SPOT: Surgical Post-Training** (Lin, Han; arXiv 2603.01683, Mar 2026). It argues *against* Chen et al.: the KL-constrained reward formulation does matter for retention. Uses proximal on-policy distillation on Qwen3-8B. [arXiv](https://arxiv.org/abs/2603.01683)
- **Recovery, Transfer and Forgetting with OPD** (Adhikari, Strub, Hosking; arXiv 2612.13544, 8 Dec 2026). Across two model families, three domains, RL and SFT teachers, multi-teacher setups and different sizes, OPD students recover more than 95% of teacher expertise and show "no systematic forgetting". [arXiv](https://arxiv.org/abs/2612.13544)
- **Mechanistic origins** (Rojas Nunez et al.; arXiv 2605.28860, May 2026). On Qwen2.5-3B (science QA), RL preserves circuits better than SFT. A snippet says RL retained more *despite a larger output-space KL* than SFT [snippet-level, unverified in the body]. This would contradict KL as the sole predictor. [arXiv](https://arxiv.org/abs/2605.28860)
- **SFT Conflicts, RL Coexists** (Zhu et al.; arXiv 2608.03573, Aug 2026). RL updates are sparse and nearly orthogonal across tasks. SFT interference is "norm-limited" while RL interference is "variance-limited". [arXiv](https://arxiv.org/abs/2608.03573)

**Challenges to the KL / on-policy story (most important for reviewers)**
- **Tune for Retention, Not Just Gain: SFT Forgets Far Less than You Think** (Joshi, Srebro, Malach; arXiv 2611.34579, 25 Nov 2026). Lower learning rate and batch size give similar gains "with little to no forgetting". Vanilla SFT, selected jointly for gain and retention, is competitive with SDFT. SDFT is more robust to hyperparameters but also needs a retention-aware selection criterion. [arXiv](https://arxiv.org/abs/2611.34579)
- **On-Policy or Off-Policy? Distillation Dynamics** (Piskorz, Berthon, van der Schaar; arXiv 2609.35259, Sep 2026). The study varies rollout policy, KL direction and learning rate independently on Llama3 and Qwen2.5. Rollout policy "does not necessarily play a central role". **Learning rate governs forgetting and update sparsity.** [arXiv](https://arxiv.org/abs/2609.35259)
- **What Predicts Forgetting in LoRA Fine-Tuning Across Optimizers** (Zhiyong Jin; arXiv 2612.02912, 2 Dec 2026).
  - Tested on Llama-3.2 1B and 3B with GSM-style math.
  - KL and weight distance fit pooled runs in-sample but predict a **held-out optimizer no better than a constant (R²≤0.11)**. At equal KL, non-AdamW optimizers forget 20–80% more.
  - The predictor that transfers is a K-FAC Fisher-weighted update size on general text (R² 0.55–0.79).
  - Causal test: projecting out the general-text input subspace reduces forgetting ninefold.
  - **This directly attacks RL's Razor's "KL is the one consistent predictor" claim.** [arXiv](https://arxiv.org/abs/2612.02912)
- **Denser ≠ Better: Limits of On-Policy Self-Distillation for Continual Post-Training** (Wang et al.; arXiv 2607.01763, Jul 2026). In continual post-training, SDPO forgets more than GRPO and can collapse. "On-policy data alone is insufficient." [arXiv](https://arxiv.org/abs/2607.01763)
- **RL Forgets! Towards Continual Policy Optimization** (Luo et al.; arXiv 2607.04364, Jul 2026; multimodal reasoning). Standard RL still forgets severely in sequential post-training. Diagnosis: the KL is evaluated on *current-task* data, while forgetting comes from drift on *prior-task* distributions. Proposes CPO, a Fisher surrogate of a prior-task behavioural KL, tested at three model scales. [arXiv](https://arxiv.org/abs/2607.04364)
- **Disentangling Self-Distillation** (Zuin et al.; arXiv 2609.39494, Sep 2026). 1,200 runs on Qwen2.5-7B and Ministral-3B, varying rollout source × teacher coupling × KL direction. KL direction affects retention in only one of the two models. [arXiv](https://arxiv.org/abs/2609.39494)
- **No Universal Signal Predicts Sample-Level Regression** (Sheng, Lu; arXiv 2608.13607, Aug 2026). Output KL, token KL and representation drift are not universally predictive of per-sample regression across six model-update pairs. [arXiv](https://arxiv.org/abs/2608.13607)
- **Beyond Chance: Within-Task Forgetting in RLVR** (Xia et al.; arXiv 2612.11064, Dec 2026). A KL penalty toward the plateau weights reduces forgetting "but reduces further learning just as much". Forgetting scales with the variance of update noise. [arXiv](https://arxiv.org/abs/2612.11064)
- **Endogenous Forgetting in RL Post-Training** (Shen, Milani, Krishnamurthy, Ash; arXiv 2611.35529, Nov 2026). On-policy RL forgets its *own* earlier behaviours because the data distribution is non-stationary. Successful-trajectory replay helps. [arXiv](https://arxiv.org/abs/2611.35529)
- **Theory:** *A Quantitative Characterization of Forgetting in Post-Training* (Balasubramanian, Kasiviswanathan; arXiv 2603.12163, Mar 2026). In a two-mode mixture model, forward KL on new data drives the old mode's weight to 0, while reverse KL does not. Gives retention conditions for SDFT, TTT-Discover and OAPL. [arXiv](https://arxiv.org/abs/2603.12163)

**SDFT follow-ups (KL-aware / trust-region variants)**
- **TRSD: Trust-region constraint improves continual learning of SDFT** (Mao, W. Li, S. Li; arXiv 2612.08430, 4 Dec 2026). The teacher-student divergence in SDFT is heavy-tailed, and high-divergence teachers drive forgetting. Adds an f-divergence trust region. **Evaluated on tool use**, science QA and medical reasoning, including sequential adaptation. [arXiv](https://arxiv.org/abs/2612.08430)
- **iSDFT: Information-Proximal Self-Distillation** (arXiv 2609.24646) [abstract not read]. [arXiv](https://arxiv.org/pdf/2609.24646)
- **Privileged Context as Drift in OPSD** (arXiv 2610.07842, Oct 2026). Qwen2.5-7B, 9 privileged-context variants. Measures reverse KL from the base, retention and update geometry. The content of the privileged context changes KL far more than its source does. [arXiv](https://arxiv.org/abs/2610.07842)
- **OPDArena** (Xu et al., incl. Li Dong; arXiv 2610.25651, Oct 2026). Compares SFT, RLVR and OPD over five models. **Out-of-domain distribution change correlates with forgetting more consistently than in-domain change.** This partly contradicts RL's Razor, which measures KL on the new task (in-domain). [arXiv](https://arxiv.org/abs/2610.25651)
- **One Symptom, Three Levers** (arXiv 2608.25936, Aug 2026). Critical review of on-policy self-distillation; identifies collapse as the dominant failure mode. [arXiv](https://arxiv.org/abs/2608.25936)
- Others visible in the citation graph whose abstracts were not read: *Replay for LLM CL with Multi-Teacher OPD* (2611.02746); *Self-Distillation for SFT* (2610.25497); *Adaptive Supervised Anchoring for OPSD* (2608.07935); *Self-Privileged Fine-Tuning* (2611.04632); *InfoSFT* (2605.14967); *EAFT, entropy-adaptive FT* (2601.02151); *Stabilizing SFT via Explicit Distributional Control* (2605.04468); *Proximal/one-token-rollout SFT* (2509.26313). [Semantic Scholar citation graph of 2509.04259](https://api.semanticscholar.org/graph/v1/paper/arXiv:2509.04259/citations)

**Agents and tool use (closest)**
- **PG-SFT** (R. Li et al.; arXiv 2610.00949, Oct 2026). SFT on offline tool-agent trajectories hurts non-target capabilities. **A KL penalty or a limit on update magnitude "did not avoid this regression trend".** Proposes turn-level information-gain weighting. [arXiv](https://arxiv.org/abs/2610.00949)
- **SeTPO** (Gao et al.; arXiv 2610.18459, Oct 2026). Bidirectional-KL teacher-guided RL for tool use (BFCL v4, API-Bank) at three student scales. This is a method paper and does not test the forgetting law. [arXiv](https://arxiv.org/abs/2610.18459)
- **FireGate: Certified Policy Updates for Evolving Agents** (Hossen, Jannesari; arXiv 2611.11979, Nov 2026). Gates per-task LoRA updates with PAC bounds. Over RL streams of up to 5 tasks, gating changes 3.3% of held-out chat responses versus 91.8% without the gate. [arXiv](https://arxiv.org/abs/2611.11979)
- **Fudan multi-environment agent RL** (arXiv 2603.12011 [unverified ID/content, snippet only]). Reports that sequential agent RL gives "minimal upstream forgetting". [arXiv](https://arxiv.org/pdf/2603.12011)
- Other agent-CL items found only in the citation graph or snippets: *Continual GUI Agents* (2601.20732), *GUI-AC* (2606.10522), *TSRL* (2610.17726), *Connect the Dots: long-lifecycle agents via RL* (2606.20002), *Tree-Aware Posterior Distillation for Long-Horizon Agentic RL* (2610.23181). Abstracts not read.

**Preference / DPO**
- **CapTrack** (Thede, Winzeck, Akata, Schwarz; arXiv 2603.06610, Feb 2026). Models up to 80B. Instruction FT causes the strongest relative drift. **Preference optimization is "more conservative and can partially recover lost capabilities".** The abstract does not test a KL law. [arXiv](https://arxiv.org/abs/2603.06610)
- **Preference Tuning as Spectral Update Reorganization** (arXiv 2607.20438, 2026). Studies the spectral structure of RLHF/DPO LoRA updates; does not address forgetting or KL. [arXiv](https://arxiv.org/abs/2607.20438)
- I found no paper that tests RL's Razor's KL law under DPO, IPO, SimPO or other offline preference objectives. [search result summary](https://arxiv.org/pdf/2509.04259)

### Inferences
- "Does RL / on-policy forget less than SFT?" and "can on-policy SFT close the gap?" are **already done**, many times over: Chen et al., TMS, Finetuning-with-Sampling, SPOT, OPD studies, TRSD. A paper whose headline is a new KL-aware SFT variant would face at least 10 direct competitors.
- The *KL law itself* is now contested on three independent axes:
  1. Hyperparameters (learning rate and batch size explain most of the gap: Joshi et al.; Piskorz et al.).
  2. Optimizer transfer (KL fails out-of-sample: Jin).
  3. Where KL is measured (out-of-domain or prior-task KL beats new-task KL: OPDArena; Luo et al.).
- An ACL/EMNLP-viable angle is therefore **not** "extend RL's Razor". It is to **adjudicate between competing forgetting predictors** in the two settings where none has been tested:
  - (a) multi-turn, tool-using agents, where KL must be defined over trajectories with environment observations interleaved;
  - (b) offline preference updates (DPO family), where training data is off-policy but the objective is implicitly KL-anchored to a reference.

  The comparison should cover new-task forward KL, reverse KL, prior-task or OOD KL, Fisher-weighted update size (Jin), and parameter distance, under held-out-optimizer and held-out-learning-rate protocols.
- DPO is an interesting stress test. Its implicit reward is β·log(π/π_ref), so it is "KL-anchored" while still off-policy. If KL-to-base predicts forgetting for DPO but not for SFT at equal KL, that separates the "on-policy" explanation from the "KL-minimal" one. If both fail, that adds to the evidence against the law. This is a clean falsifiable design. It is my proposal, not found in the literature.

### Gaps
- I did not read the full bodies of PG-SFT, TRSD, OPDArena or Joshi et al. Their experiments could include multi-turn agents or DPO beyond what the abstracts say.
- Semantic Scholar coverage of NeurIPS 2026 and ICLR 2027 OpenReview submissions not on arXiv is unknown. Unpublished submissions could pre-empt (a) or (b).
- I could not confirm whether RL's Razor appeared at NeurIPS 2025 (main track or workshop) or only at ICLR 2026.
- I did not locate the Thinking Machines blog posts ("On-Policy Distillation", "LoRA Without Regret") in this session. Their claims, for example that OPD recovers instruction following after mid-training, are not verified here.

---

## Q2. Direction 2: verdict, remaining gap, reviewer questions, feasibility

### Takeaway
**Verdict: partially done, and crowded.**
- Already done:
  - RL vs SFT forgetting;
  - on-policy and KL-aware SFT variants that close the gap;
  - critiques of the KL law (learning-rate confound, optimizer transfer, which KL to measure).
- Remaining:
  - (i) a pre-registered, cross-protocol test of *which* drift metric predicts forgetting in **multi-turn tool-use agents**;
  - (ii) the same test for **offline preference optimization (DPO family) versus GRPO**, with learning rate and batch size controlled following the Joshi et al. protocol.

### Cited Findings
- The learning-rate and batch-size confound is now documented. Retention-aware tuning makes vanilla SFT competitive with SDFT ([Joshi et al. 2611.34579](https://arxiv.org/abs/2611.34579)). Learning rate, not rollout policy, governs forgetting in distillation ([Piskorz et al. 2609.35259](https://arxiv.org/abs/2609.35259)). A smaller learning rate substantially mitigates SFT degradation ([Lin et al. 2509.20758](https://arxiv.org/abs/2509.20758)).
- New-task KL fails as a predictor across optimizers (R²≤0.11). A Fisher-weighted update norm transfers ([Jin 2612.02912](https://arxiv.org/abs/2612.02912)).
- Pooled KL–forgetting correlation is only moderate (r=0.52) and breaks down for Self-SFT vs SFT ([Chen et al. 2510.18874](https://arxiv.org/abs/2510.18874)).
- KL penalties and update-magnitude limits did not prevent regression in agent-trace SFT ([PG-SFT 2610.00949](https://arxiv.org/abs/2610.00949)).
- OOD distribution change predicts forgetting better than in-domain change ([OPDArena 2610.25651](https://arxiv.org/abs/2610.25651)). The KL on current-task data is the wrong objective; KL on prior-task behaviour is the right one ([Luo et al. 2607.04364](https://arxiv.org/abs/2607.04364)).
- Preference optimization appears more conservative than instruction tuning in a multifaceted forgetting evaluation ([CapTrack 2603.06610](https://arxiv.org/abs/2603.06610)).

### Inferences: hard reviewer questions
1. **Hyperparameter confound.** Were learning rate, batch size, steps, LoRA rank and optimizer swept per method, with model selection under a *retention-aware* criterion? (This is the Joshi et al. critique.) Comparing RL and SFT at "best new-task accuracy" no longer passes review.
2. **Causal or correlational?** KL rises together with learning rate, steps and update norm. What intervention changes KL while holding the others fixed, or the reverse? Jin's held-out-optimizer protocol and subspace-projection intervention are now the bar. Mandatory: report leave-one-optimizer-out and leave-one-learning-rate-out R², not pooled R².
3. **Which KL?** Forward or reverse; token- or sequence-level; on new-task prompts, prior-task prompts, or a generic probe set; computed on the model's samples or on reference data. For agents: per turn, per trajectory, and whether observations are conditioned on. Each choice must be pre-specified to avoid a garden of forking paths.
4. **Measurement of forgetting.** What do "forgetting" metrics include? Benchmark accuracy drop, NLL on pretraining-like text, safety refusal rate, instruction following? Is the drop recoverable by cheap re-alignment ("spurious forgetting")? The fast behavioural suppression vs slow representational drift distinction ([Luo, Lee, Saxe, Sclocchi 2611.33302](https://arxiv.org/abs/2611.33302)) implies the answer can depend on *when* you measure.
5. **Multi-turn specifics.** In agent RL, rollouts include environment tokens. Is KL computed only on policy tokens? Does trajectory length confound sequence-level KL? Are tool-call format errors counted as forgetting or as task failure?
6. **DPO specifics.** DPO has an explicit β and a reference model. Is "KL-to-base" here just β? Mandatory baselines: DPO at several β values, IPO/SimPO (SimPO has no reference model, which makes a good contrast), online DPO and GRPO at matched reward gain.
7. **Falsification criterion.** State in advance what would refute the hypothesis. For example: "if at matched new-task KL, method A forgets ≥X points more than method B across ≥3 seeds, KL is not sufficient."
8. **Mandatory baselines** (list built from the papers cited above):
   - SFT with retention-tuned learning rate and batch size;
   - SFT + replay (approximately 1% pretraining data or self-generated replay);
   - SFT + KL-to-base penalty;
   - Iterative-SFT;
   - SDFT / TRSD;
   - GRPO with and without a KL term;
   - LoRA vs full fine-tuning.
9. **Seeds and variance.** RLVR has high update-noise variance ([Xia et al. 2612.11064](https://arxiv.org/abs/2612.11064)), so at least 3 seeds and confidence intervals are needed.

### Inferences: feasibility and venue
- Feasibility at 0.5–8B is high. The cited studies use Qwen3-0.6B, Llama-3.2-1B/3B, Qwen2.5-3B and Qwen2.5-7B. Multi-turn tool-use RL on 1.5–7B is routine with verl or OpenRLHF on ALFWorld, WebShop, BFCL or τ-bench-style environments. The cost is dominated by sweeps (methods × learning rates × seeds).
- ACL/EMNLP fit is moderate. A careful empirical "which predictor of forgetting holds for agents and preference tuning" paper with a public protocol fits the Findings or main track, especially framed around language agents. Mechanistic ML framing tends to land at ICLR/ICML instead. Risk: a NeurIPS 2026 / ICLR 2027 submission may already cover agents. Re-check arXiv just before starting.

### Gaps
- Not checked: whether τ-bench / BFCL agent-RL papers report general-capability retention alongside KL (they would be partial pre-emption).
- I found no source quantifying the cost of KL measurement for long trajectories.

---

## Q3. What is the latest on scaling laws of forgetting (fine-tuning / continual pre-training), and has anyone measured feature drift or laziness vs model size in LLM fine-tuning?

### Takeaway
The empirical picture on model size is genuinely mixed:
- Larger models forget more: BLOOMZ/mT0 1B→7B (2023).
- Larger models forget less: translation; "Mapping post-training forgetting at scale"; Bethune et al.'s law includes size [direction unverified].
- No consistent size dependence: CapTrack, up to 80B.

Kalajdzievski's law is about the number of *fine-tuned parameters* (LoRA rank) and update steps, **not base-model size**, so the "larger models forget more" framing in the earlier report misreads it. Graldi et al. provide the lazy/rich reconciliation, but only for MLPs/ResNets under controlled parameterization. **I found no LLM study that measures laziness or feature drift as a function of model size and links it to forgetting.** This direction appears open.

### Cited Findings
- **Kalajdzievski** (arXiv 2401.05605, Jan 2024). For LoRA fine-tuning (Llama-2-7B-chat), forgetting follows a shifted power law in the **number of parameters fine-tuned and the number of update steps**, with a strong inverse linear relation to fine-tuning performance. Early stopping and changing the number of fine-tuned parameters do not avoid it. [arXiv](https://arxiv.org/abs/2401.05605)
- **Bethune, Grangier, Busbridge, Gualdoni, Cuturi et al.** (Apple; arXiv 2502.06042, Feb 2025; ICML 2025 per the earlier report [venue not re-verified]). Scaling laws for overfitting and forgetting across target domains, data amounts and **model scales**. Injecting about 1% pretraining data prevents forgetting of the pretraining set. The direction of the size effect is not in the abstract [unverified; a secondary source describes a "multiplicative" law over size, tokens and injection fraction]. [arXiv](https://arxiv.org/abs/2502.06042); [search snippet](https://arxiv.org/pdf/2502.06042)
- **Graldi, Breccia, Lanzillotta, Hofmann, Noci** (arXiv 2506.16884, Jun 2025; ICML 2025).
  - Reconciles contradictory scale findings: width helps **only if it reduces feature learning (more lazy)**.
  - Under NTK parameterization width reduces forgetting. Under μP it does not [μP detail from the Pith summary, unverified].
  - DMFT theory of the rich regime. There is a lazy→rich transition modulated by task similarity, and an optimal feature-learning level that **transfers across scales**.
  - Vision-scale experiments, not LLMs [verify in the body].
  - [arXiv](https://arxiv.org/abs/2506.16884); [Pith summary](https://pith.science/paper/2506.16884)
  - Only 9 citers by Dec 2026, **none of them an LLM fine-tuning study** ([S2 citations](https://api.semanticscholar.org/graph/v1/paper/arXiv:2506.16884/citations)).
- **Earlier contradictory points:**
  - Larger models forget *more* at 1B→7B on BLOOMZ/mT0 continual instruction tuning ([Luo et al. 2308.08747](https://arxiv.org/pdf/2308.08747)).
  - Wide networks forget less ([Mirzadeh et al. 2110.11526](https://arxiv.org/pdf/2110.11526)).
  - Model size and online CL ([2407.00176](https://arxiv.org/pdf/2407.00176)).
- **Mapping Post-Training Forgetting in Language Models at Scale** (arXiv 2510.17776, Oct 2025). Forgetting effects "marginally decrease with increasing model scale". Effects are mixed at larger scales when RL/SFT is applied to instruction-tuned models [snippet-level]. [arXiv](https://arxiv.org/html/2510.17776v1)
- **CapTrack** (arXiv 2603.06610, 2026). Models up to 80B. Differences are driven by model family more than size [snippet-level; the abstract does not report a size trend]. [arXiv](https://arxiv.org/abs/2603.06610)
- **Conditions for CF in Multilingual Translation** (Liu, Niehues; arXiv 2510.19546, Oct 2025). The *relative* scale of model vs data is a primary determinant. Larger variants resist forgetting more. PEFT gives no clear advantage. [arXiv](https://arxiv.org/abs/2510.19546)
- **Overtrained LMs Are Harder to Fine-Tune** (Springer et al.; arXiv 2503.19206, Mar 2025). Longer pretraining increases parameter sensitivity, so fine-tuning degrades more ("catastrophic overtraining"; OLMo-1B at 3T vs 2.3T tokens). This adds a *tokens-per-parameter* axis that confounds pure size comparisons. [arXiv](https://arxiv.org/abs/2503.19206)
- **(How) Learning Rates Regulate Catastrophic Overtraining** (Rofin, Varre, Flammarion; arXiv 2604.13627, Apr 2026). Small learning rates keep SFT in a *lazy* regime and large ones in a *rich* regime. More feature drift means less base knowledge is preserved. Learning-rate decay in pretraining increases sharpness and so worsens forgetting. Snippet: CKA was too noisy, so they used mean principal angle [snippet-level]. **This is the closest LLM-side "laziness ↔ forgetting" paper, but it varies learning rate, not model size.** [arXiv](https://arxiv.org/abs/2604.13627)
- **Forgetting in LMs: Capacity, Optimization, Self-Generated Replay** (Marek, Cho, Qiu, Chunara, Izmailov et al.; arXiv 2605.26097, May 2026). Models pretrained close to capacity saturation cannot absorb new information without overwriting. Low learning rates reduce forgetting but need more steps. Self-generated replay nearly eliminates forgetting. This is a capacity explanation, a competitor to the laziness hypothesis. [arXiv](https://arxiv.org/abs/2605.26097)
- **Reusing Overtrained LMs Saturates Scaling** (Liew, Kato; arXiv 2510.06548, Oct 2025). In continual pretraining, the scaling exponent for second-stage tokens decreases logarithmically with first-stage tokens. [arXiv](https://arxiv.org/abs/2510.06548)
- **Two Timescales of Forgetting** (Luo, Lee, Saxe, Sclocchi; arXiv 2611.33302, Nov 2026). In SFT, behaviour is suppressed fast while representations drift slowly. Shown on a hierarchical grammar model plus a natural-language analogue, with no model-size sweep. [arXiv](https://arxiv.org/abs/2611.33302)
- **When Can First-Order Models of Fine-Tuning Bound Forgetting?** (Su, Zhang; arXiv 2609.32818, Sep 2026). LoRA-SGD on **0.6B–14B** models. A first-order (linearised, i.e. "lazy") response model predicts per-fact margin changes with r=0.974–0.998, yet fails to predict forgetting, "because forgetting requires parameter changes far outside the region in which the model was validated". **This is the most relevant size-spanning evidence. It suggests forgetting events are exactly the non-lazy excursions.** The abstract does not say whether the error shrinks with size. [arXiv](https://arxiv.org/abs/2609.32818)
- **Learning-rate-driven drift in LLMs:**
  - Lower learning rates and fewer trainable parameters prevent most MLLM forgetting ([Li et al. 2603.14493](https://arxiv.org/abs/2603.14493)).
  - Drift budget with direction as the free variable, Qwen3-8B/14B ([Yuan et al. 2609.13680](https://arxiv.org/abs/2609.13680)).
  - Representation-drift Spearman ρ=0.85 with forgetting on the learned tasks' own inputs, MoE model ([Wu 2610.14921](https://arxiv.org/abs/2610.14921)).
- **Warning:** *Mechanistic Analysis of CF in LLMs During Continual Fine-tuning* (arXiv 2601.18699, single author). The abstract claims analyses of "Claude Fable 5, GPT-5.5 High… Qwen 3.6-27B" via CKA and weight tracking, including closed-weight models whose weights cannot be inspected. Treat as **unreliable, do not cite**. [arXiv](https://arxiv.org/abs/2601.18699)

### Inferences
- The Direction 6 hypothesis ("larger LLMs forget less only when their fine-tuning updates are lazier") **has not been tested in LLMs** in anything I found. Graldi et al. supply the theory, Rofin et al. supply the learning-rate ↔ laziness ↔ forgetting link at fixed size, and Su & Zhang supply 0.6–14B evidence that forgetting lives outside the linear regime. Nobody has combined size × parameterization or learning-rate scaling × measured laziness × forgetting for pretrained LLMs.
- A big confound: in standard practice, larger models are fine-tuned with *smaller* learning rates (and μP-style or heuristic scaling). Apparent "larger models forget less" may simply be "larger models are fine-tuned more lazily by convention". That is the hypothesis itself, so the experiment must *decouple* size from effective laziness. Fix the per-size learning rate by a rule (constant, or 1/width, or μP-transferred) and measure laziness directly.
- Second confound: tokens-per-parameter during pretraining (overtraining), per Springer et al. and Marek et al. In Qwen2.5/Qwen3 and Llama-3 families the small models are far more overtrained than the large ones, so size and overtraining are collinear. Pythia (fixed 300B tokens across 70M–12B) or OLMo-2 checkpoints help decouple them.

### Gaps
- I did not read Bethune et al.'s body, so I cannot report the sign or exponent of the model-size term.
- I did not verify the experimental scale in Graldi et al.'s body (assumed MLP/ResNet on vision).
- The size coverage of "Mapping Post-Training Forgetting at Scale" (2510.17776) was not read beyond the snippet.
- I found no study of μP-parameterized LLM fine-tuning and forgetting. That absence is my negative finding from search, not a confirmed gap.

---

## Q4. Direction 6: verdict, remaining gap, reviewer questions, feasibility

### Takeaway
**Verdict: open (for LLMs), with strong theoretical scaffolding.** The precise gap: measure update laziness (feature or NTK drift) across model sizes in LLM fine-tuning, decoupled from learning rate and overtraining, and test whether laziness mediates the size–forgetting relation. Theory exists for toy networks (Graldi et al.) and learning-rate-only evidence exists at fixed LLM size (Rofin et al.).

### Cited Findings
- Theory and controlled evidence that width helps only via laziness: [Graldi et al. 2506.16884](https://arxiv.org/abs/2506.16884).
- In LLM SFT at fixed size, learning rate sets the lazy vs rich regime and feature drift tracks knowledge loss: [Rofin et al. 2604.13627](https://arxiv.org/abs/2604.13627).
- A linear (first-order) response model is accurate locally across 0.6B–14B but fails to predict forgetting, which occurs far outside the linear region: [Su & Zhang 2609.32818](https://arxiv.org/abs/2609.32818).
- Size effects in LLMs are contradictory or weak: [Luo et al. 2308.08747](https://arxiv.org/pdf/2308.08747) (more forgetting with size, 1–7B); [Liu & Niehues 2510.19546](https://arxiv.org/abs/2510.19546) (less forgetting with size); [2510.17776](https://arxiv.org/html/2510.17776v1) (marginal decrease); [CapTrack 2603.06610](https://arxiv.org/abs/2603.06610) (family > size).
- Competing explanations reviewers will raise:
  - capacity saturation ([Marek et al. 2605.26097](https://arxiv.org/abs/2605.26097));
  - overtraining sensitivity ([Springer et al. 2503.19206](https://arxiv.org/abs/2503.19206));
  - Fisher-weighted update size rather than drift magnitude ([Jin 2612.02912](https://arxiv.org/abs/2612.02912)).

### Inferences: hard reviewer questions
1. **Operationalising "laziness".** Candidate measures:
   - relative weight change ‖ΔW‖/‖W‖;
   - empirical-NTK change (too expensive beyond about 1B, so a sketched NTK is needed);
   - CKA or principal-angle drift of hidden states on a fixed probe set (Rofin et al. found CKA noisy);
   - linearisation gap: how well the first-order Taylor model predicts outputs after fine-tuning (Su & Zhang give a template).

   Reviewers will want at least two, shown to agree.
2. **Learning-rate confound.** The heart of the matter. Required: a full learning-rate sweep per size, results reported at matched new-task gain (iso-gain curves), and scaling rules (constant learning rate vs μP-transferred vs heuristic 1/√width). If "larger models forget less" disappears at matched laziness, the hypothesis is supported. If it persists, refuted.
3. **Mediation, not correlation.** Use a causal-mediation design. Example: within a size, push laziness up (lower learning rate, NTK-style output scaling, freezing) or down, and test whether forgetting follows laziness *independently* of size. Without that, it is just correlated covariates.
4. **Confounded model families.** Different sizes in Qwen and Llama have different pretraining tokens, data and distillation (small Qwen/Llama-3.2 models are distilled). Use Pythia (fixed data and tokens, 70M–12B) and/or OLMo-2 or SmolLM families with intermediate checkpoints. Report results for at least two families.
5. **LoRA vs full fine-tuning.** LoRA rank changes the effective width of the update (Kalajdzievski's axis). Is laziness defined on the adapter or on the full network function? Rank must be scaled consistently with size, and rsLoRA-style scaling matters.
6. **Forgetting metric and "spurious forgetting".** Separate behavioural suppression (fast, recoverable) from representational loss (slow), per [Luo et al. 2611.33302](https://arxiv.org/abs/2611.33302). Laziness may predict one but not the other.
7. **Task similarity.** Graldi et al. predict a similarity-modulated lazy→rich transition. A convincing LLM paper should vary new-task distance from pretraining, for example in-distribution QA vs code vs a new language vs synthetic facts.
8. **Falsification.** Pre-register: (i) at matched laziness, the size coefficient on forgetting is about 0; (ii) the size effect reverses under μP-style learning-rate transfer. Failure of (i) refutes the hypothesis.

### Inferences: feasibility and venue
- Feasibility at 0.5–8B is good for full fine-tuning up to about 3B and LoRA up to 8B. Pythia 160M–6.9B or Qwen2.5 0.5–7B with about 5 learning rates × 3 seeds × 3 tasks is roughly a few hundred short runs. Laziness metrics (weight norms, CKA on 1–2k probe tokens, linearisation gap) are cheap except the empirical NTK.
- ACL/EMNLP fit is weaker than Direction 2. The question is optimisation and scaling-theoretic, a natural fit for ICML/ICLR/NeurIPS or TMLR. To fit ACL/EMNLP, frame it around *practical guidance for practitioners choosing model size and learning rate for domain or language adaptation* (the multilingual-translation angle of Liu & Niehues is a precedent at ACL venues), and include linguistic tasks such as new-language adaptation.
- Scoop risk: moderate. The Graldi et al. group (ETH: Hofmann, Noci) or Flammarion's group (Rofin et al.) are natural candidates to extend to LLM size sweeps.

### Gaps
- I did not check OpenReview for ICLR 2027 submissions on "lazy fine-tuning LLM scale". A scoop there would not appear in the arXiv/S2 citation graph if not posted.
- I found no published measurement of NTK or feature drift vs LLM size during fine-tuning. This is a search-based negative result.
