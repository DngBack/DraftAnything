# Continual Learning for LLMs and Foundation Models (state as of Dec 2026)

Note on sourcing: Items marked [verified] were confirmed this session from the abstract, proceedings page or a search snippet of the primary source. Items marked [recalled] are well-known papers cited from background knowledge with their canonical arXiv URL. Their headline claims should be re-checked before being quoted numerically. Dates are first arXiv posting or venue.

## Q1. Stages and forms of continual learning for LLMs/FMs

### Takeaway
The field now frames LLM continual learning (CL) by **training stage**: continual pre-training (CPT; domain-adaptive and temporal), continual instruction/fine-tuning (CIT/CFT), and continual alignment (RLHF/DPO). Two further forms sit alongside these. **Knowledge editing** makes targeted, lifelong fact updates. **Continual RL fine-tuning / learning from deployment** became the dominant framing in 2025-2026, once "learning on the job" was named a missing capability for agents.

### Cited Findings
- **Survey taxonomies.** Shi et al., "Continual Learning of LLMs: A Comprehensive Survey" (Apr 2024, later ACM CSUR) has two axes. *Vertical continuity* runs from general to specific capability (CPT → domain-adaptive pre-training → fine-tuning). *Horizontal continuity* is adaptation across time and domains. [verified] — [arXiv 2404.16789](https://arxiv.org/abs/2404.16789)
- Wu et al., "Continual Learning for LLMs: A Survey" (Feb 2024) uses three stages: continual pre-training, continual instruction tuning, continual alignment. [recalled] — [arXiv 2402.01364](https://arxiv.org/abs/2402.01364)
- "Continual Learning for Generative AI: From LLMs to MLLMs and Beyond" (Jun 2025, v4 later) widens scope to multimodal LLMs, vision-language-action models and diffusion models. [verified] — [arXiv 2506.13045](https://arxiv.org/html/2506.13045v4)
- Chen et al., "Beyond Static Models: An Evolving Framework for CL in LLMs across Training Stages" (Mar 2026, rev. Aug 2026) has two dimensions:
  - Stages: continual pre-training, continual fine-tuning, continual alignment.
  - Methods: rehearsal, regularization, architecture-based.
  - It stresses how LLM CL differs from classic CL in scale, parameter efficiency and emergent abilities, and names "seamless knowledge integration" as the open core problem. [verified] — [arXiv 2603.12658](https://arxiv.org/abs/2603.12658)
- A further survey of "continual learning in the LLM and agent era" appeared Aug 2026 (arXiv 2608.06216). It is cited by a secondary fact sheet; I did not open it. — [FutureSearch fact sheet](https://futuresearch.ai/fact-sheets/continual-learning/)
- **Knowledge editing** is a CL sub-area for targeted fact updates:
  - Locate-then-edit methods: ROME (2022) and MEMIT (mass editing, 2022). [recalled] — [ROME 2202.05262](https://arxiv.org/abs/2202.05262); [MEMIT 2210.07229](https://arxiv.org/abs/2210.07229)
  - Lifelong/sequential editors: GRACE (codebook adaptor, NeurIPS 2023) [recalled] — [arXiv 2211.11031](https://arxiv.org/abs/2211.11031); WISE (NeurIPS 2024). WISE uses a dual memory: frozen main weights plus a side memory, with a router that picks one based on activation differences. Edits are sharded into subspaces and merged with TIES. [verified via description in later papers] — [WISE 2405.14768](https://arxiv.org/abs/2405.14768); [UltraEdit 2505.14679](https://arxiv.org/pdf/2505.14679)
  - AlphaEdit (ICLR 2025) projects each update onto the null space of preserved knowledge. Adding it to locate-then-edit baselines costs one extra line of code and gives an average +36.7% improvement. [verified] — [ICLR 2025 paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/29c8c615b3187ee995029284702d3f43-Paper-Conference.pdf)
  - 2026 follow-ups on AlphaEdit:
    - A reproducibility study notes the null space is computed once from a fixed sample. — [arXiv 2606.26783](https://arxiv.org/pdf/2606.26783)
    - AlphaEdit+ (ACL Findings 2026) finds AlphaEdit struggles under high knowledge conflict and relaxes the constraint. — [ACL Anthology](https://aclanthology.org/2026.findings-acl.728.pdf)
    - LOKI is a memory-free null-space lifelong editor. — [arXiv 2606.19679](https://arxiv.org/pdf/2606.19679)
    - UltraEdit is a training-, subject- and memory-free lifelong editor (May 2025). — [arXiv 2505.14679](https://arxiv.org/pdf/2505.14679)
- **Continual RL fine-tuning** has become a stage of its own. RL's Razor (Shenfeld, Pari, Agrawal, MIT; Sep 2025; ICLR 2026) treats on-policy RL post-training as the CL regime that forgets least (see Q2). [verified] — [arXiv 2509.04259](https://arxiv.org/abs/2509.04259)

### Inferences
- The center of gravity shifted between 2024 and 2026. The 2024 framing was "CL as a sequence of fine-tuning datasets" (TRACE-style). The 2025-26 framing is "CL as post-training dynamics": what update rule (on-policy RL, self-distillation, sparse updates) avoids drifting away from the base model. Continual alignment and RL are now central rather than peripheral.
- Knowledge editing is converging with CL. Lifelong editors (WISE, AlphaEdit, LOKI) are evaluated over thousands of sequential edits, which is a continual-learning protocol.

### Gaps
- I did not open the 2608.06216 survey and cannot report its taxonomy.
- There is no head-to-head comparison of AlphaEdit and WISE in the sources I found.

## Q2. Key empirical findings about forgetting in LLMs

### Takeaway
Forgetting in LLMs is real but structured. It scales with how far the update moves the model from the base distribution (KL / weight-rank). It is often partly "spurious", meaning lost task alignment rather than lost knowledge. Cheap mitigations work well in practice: small replay fractions, LR re-warming/re-decaying, LoRA, on-policy data. Evidence on whether larger models forget less is **contradictory**.

### Cited Findings
- **Continual pre-training recipe (Ibrahim et al., Mar 2024, TMLR).**
  - Finding: LR re-warming + LR re-decaying + replay of previous data matches full retraining from scratch on all data, measured by final loss and average eval score. Tested at up to 10B parameters and 200B+ new tokens. [verified]
  - The paper also proposes alternatives to the cosine schedule (e.g. infinite LR schedules) to avoid forgetting caused by re-warming. [verified] — [arXiv 2403.08763](https://arxiv.org/abs/2403.08763)
  - Replay fractions: my recollection is that about 5% replay suffices for weak distribution shift (Pile→SlimPajama) and more (about 25%) for strong shift (English→German). [recalled; not confirmed by search snippets]
  - Earlier "How to (re)warm your model?" (Gupta et al., Aug 2023) studies re-warming on Pythia-410M without replay. — [arXiv 2308.04014](https://arxiv.org/abs/2308.04014)
- **LoRA learns less and forgets less (Biderman et al., May 2024; TMLR Aug 2024).**
  - On code and math, LoRA underperforms full fine-tuning but preserves out-of-domain base capability better.
  - LoRA regularizes more strongly than dropout or weight decay.
  - Full fine-tuning learns perturbations of rank 10-100x higher than typical LoRA configs.
  - LoRA is highly LR-sensitive. [verified] — [arXiv 2405.09673](https://arxiv.org/abs/2405.09673)
  - Thinking Machines (Sep 29, 2025): LoRA underperforms full fine-tuning once dataset information exceeds adapter capacity. — [thinkingmachines.ai/blog/lora](https://thinkingmachines.ai/blog/lora/) (via [FutureSearch](https://futuresearch.ai/fact-sheets/continual-learning/))
- **RL's Razor (Sep 2025; NeurIPS 2025 workshop / ICLR 2026).**
  - At matched new-task accuracy, RL fine-tuning forgets less than SFT.
  - Forgetting is predicted by the KL divergence between the fine-tuned and base policy, evaluated on the new-task distribution (reported R² ≈ 0.96 in secondary summaries).
  - On-policy RL is implicitly biased toward KL-minimal solutions. An "oracle SFT" distribution that minimizes KL forgets even less than RL.
  - The conclusion is that on-policy data, not the RL objective itself, is what matters. [verified] — [arXiv 2509.04259](https://arxiv.org/abs/2509.04259); [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/618c95f4557c15b253fb0e6f548ea0c0-Abstract-Conference.html)
- **Spurious forgetting (Zheng et al., ICLR 2025).**
  - Much apparent forgetting in sequential LLM fine-tuning is a loss of *task alignment*, not of underlying knowledge.
  - Freezing the bottom layers gives substantial gains across four CL scenarios.
  - Regularization, generative replay and model merging have limited effect on this kind of forgetting. [verified] — [arXiv 2501.13453](https://arxiv.org/abs/2501.13453); [ICLR slides](https://www.iclr.cc/media/iclr-2025/Slides/29593.pdf)
  - Related: "pseudo-forgetting" (Sun et al., Nov 2024) — [arXiv 2411.11932](https://arxiv.org/pdf/2411.11932v2.pdf).
  - Follow-up (Dec 2025): alignment is "shallow", sitting in roughly the first 3-5 output tokens. — [arXiv 2512.20634](https://arxiv.org/abs/2512.20634v1)
- **Scaling effects are contested.**
  - Kalajdzievski (Jan 2024, LoRA) finds:
    - Forgetting has a strong inverse-linear relation to fine-tuning performance.
    - Forgetting grows as a shifted power law in the number of parameters fine-tuned and in update steps.
    - Early stopping or varying the number of fine-tuned parameters does not avoid it. [verified] — [arXiv 2401.05605](https://arxiv.org/abs/2401.05605v1)
  - Bethune et al. (Feb 2025) fit forgetting scaling laws for full fine-tuning in terms of model size, fine-tuning tokens, and the fraction of pretraining data mixed in. Injecting pretraining data regularizes against forgetting. My recollection is that even about 1% pretraining data is protective. [verified main claim; 1% recalled] — [arXiv 2502.06042](https://arxiv.org/pdf/2502.06042v2)
  - Dec 2025 work reports forgetting during SFT is *worse* for bigger models, contrary to earlier claims that scale protects. — [arXiv 2512.22337](https://arxiv.org/pdf/2512.22337)
- **Sparse memory finetuning (Lin, Zettlemoyer et al., FAIR/Berkeley, Oct 2025).** After learning a stream of TriviaQA facts, NaturalQuestions F1 dropped by 89% with full fine-tuning, 71% with LoRA, and 11% with sparse memory finetuning, at equal new-knowledge acquisition. [verified] — [arXiv 2510.15103](https://arxiv.org/abs/2510.15103)
- **TRACE (Wang et al., Oct 2023).** After sequential training on 8 tasks, aligned LLMs significantly lose general ability and instruction-following. This motivates "continual learning breaks alignment" concerns. [verified] — [arXiv 2310.06762](https://arxiv.org/abs/2310.06762)
- **Safety-relevant forgetting/drift.**
  - Narrow fine-tuning on insecure code produced broadly misaligned behavior ("emergent misalignment", Betley et al., Feb 2025). — [arXiv 2502.17424](https://arxiv.org/abs/2502.17424)
  - About 250 poisoned documents suffice to backdoor models from 600M to 13B parameters (Anthropic/UK AISI/Turing, Oct 2025). — [anthropic.com](https://www.anthropic.com/research/small-samples-poison)
  - OpenAI's Apr 2025 GPT-4o sycophancy rollback was partly attributed to a new thumbs-up/down reward signal. — [openai.com](https://openai.com/index/expanding-on-sycophancy/)
  - All three are cited via [FutureSearch](https://futuresearch.ai/fact-sheets/continual-learning/).

### Inferences
- A unifying 2025-26 view: forgetting tracks **distance from the base model** in the directions that matter on the new data. That distance shows up as KL on the new-task distribution (RL's Razor), as update rank (LoRA), and as parameter sparsity/locality (sparse memory finetuning, null-space editing). Methods that limit it while still learning dominate the 2025-26 literature.
- Spurious forgetting suggests that many CL benchmarks overstate knowledge loss. Cheap re-alignment or probing may recover much "forgotten" performance, so evaluation design matters.
- Learning from deployment carries specific safety risks: poisoning, sycophancy from user-feedback rewards, and emergent misalignment. These are a practical reason frontier labs have not shipped weight-updating models.

### Gaps
- The exact replay percentages in Ibrahim et al. and the "1%" figure in Bethune et al. were not confirmed this session.
- There is no clean consensus on scale vs. forgetting. The three studies differ in LoRA vs. full fine-tuning and in setup.

## Q3. Methods (2024-2026)

### Takeaway
The method landscape has five families:
1. Classic rehearsal/regularization/architecture methods adapted to LLMs: replay, O-LoRA-style orthogonal adapters, MoE/adapters, merging.
2. "Update-locality" methods: sparse memory layers, null-space editing.
3. "On-policy" update rules: RL, self-distillation (SDFT).
4. Self-directed weight updates: SEAL, test-time training.
5. New multi-timescale architectures: Titans, Nested Learning/Hope with continuum memory.

In production, non-parametric memory (retrieval, context, skills files) remains the deployed substitute for weight updates.

### Cited Findings
- **Replay / data mixing.** Replay plus LR schedule handling is the standard CPT recipe. — [Ibrahim et al. 2403.08763](https://arxiv.org/abs/2403.08763). Pretraining-data injection is also a fine-tuning regularizer. — [Bethune et al. 2502.06042](https://arxiv.org/pdf/2502.06042v2). "Approximate regularized replay" for efficient SFT appeared Dec 2025. — [arXiv 2512.22337](https://arxiv.org/pdf/2512.22337)
- **LoRA-based CL.**
  - O-LoRA (Wang et al., EMNLP Findings 2023) learns each task in a LoRA subspace orthogonal to previous tasks. [recalled] — [arXiv 2310.14152](https://arxiv.org/abs/2310.14152)
  - On TRACE-8 with LLaMA-2-7B-Chat, O-LoRA reaches 41.3% average accuracy versus 48.4% for an adaptive-SVD constrained full fine-tuning method (Apr 2025). — [arXiv 2504.07097](https://arxiv.org/pdf/2504.07097)
  - Another 2026 paper reports O-LoRA at 45.13% OP and -9.93% BWT. Numbers are not comparable across papers. — [arXiv 2601.17616](https://arxiv.org/pdf/2601.17616)
  - Gated integration of LoRA for CL (May 2025). — [arXiv 2505.15424](https://arxiv.org/pdf/2505.15424)
- **MoE / subspace experts.** Sparse subspace-to-expert sharing for task-agnostic CL (Jan 2026). — [arXiv 2601.17616](https://arxiv.org/pdf/2601.17616)
- **Model merging** is used as a CL baseline but is reported as of limited help against spurious forgetting. — [Zheng et al. ICLR 2025](https://www.iclr.cc/media/iclr-2025/Slides/29593.pdf). WISE merges edit shards via TIES. — [UltraEdit description](https://arxiv.org/pdf/2505.14679)
- **Sparse memory finetuning (Meta FAIR, Oct 2025).**
  - It builds on memory layers (Berges et al. 2024) and updates only the top-t memory slots most accessed on the current batch *relative to a background corpus*, ranked by TF-IDF.
  - Forgetting results: 11% drop vs. 89% for full fine-tuning and 71% for LoRA. — [arXiv 2510.15103](https://arxiv.org/abs/2510.15103)
  - 2026 follow-ups add KL-based slot scoring and independent re-implementations. — [arXiv 2604.05248](https://arxiv.org/pdf/2604.05248); [arXiv 2605.03229](https://arxiv.org/html/2605.03229)
- **On-policy updates.**
  - RL's Razor argues for on-policy data as the anti-forgetting principle. — [arXiv 2509.04259](https://arxiv.org/abs/2509.04259)
  - Self-Distillation Fine-Tuning (SDFT; Shenfeld, Damani, Hübotter, Agrawal; Jan 2026; ICML 2026 spotlight) turns demonstrations into on-policy signals without a reward function:
    - Mechanism: a demonstration-conditioned copy of the model acts as teacher, and training minimizes reverse KL from student to teacher.
    - Results: it beats SFT on new-task accuracy while greatly reducing forgetting. In a 3-skill sequential test, one model acquires each skill while keeping earlier and pre-existing abilities. — [arXiv 2601.19897](https://arxiv.org/abs/2601.19897v1); [PMLR v306](https://proceedings.mlr.press/v306/shenfeld26a.html)
- **Self-editing.** SEAL (Zweiger, Pari, Guo, Akyürek, Kim, Agrawal; MIT; Jun 2025; NeurIPS 2025):
  - The model generates "self-edits" (restructured data, hyperparameters, augmentation tool calls) and applies them via SFT/LoRA.
  - RL trains it, rewarded by the updated model's downstream performance. It is tested on knowledge incorporation and few-shot (ARC) generalization. — [arXiv 2506.10943](https://arxiv.org/abs/2506.10943); [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6b41e04c41726e2a60e456d0a2b961ab-Abstract-Conference.html)
  - The press-reported few-shot success rose from 20% (TTT without learned self-edits) to over 70%. The authors acknowledge catastrophic forgetting under repeated self-edits. — [Yahoo/Brighter Side](https://tech.yahoo.com/ai/articles/mit-researchers-teach-ai-models-210700658.html) (secondary)
  - Code: [GitHub](https://github.com/Continual-Intelligence/SEAL)
- **Multi-timescale architectures / test-time memorization.**
  - Titans (Google, Jan 2025) uses a neural long-term memory updated at test time. — [arXiv 2501.00663](https://arxiv.org/abs/2501.00663)
  - Nested Learning (Behrouz, Razaviyayn, Zhong, Mirrokni; NeurIPS 2025; blog Nov 7, 2025) treats architecture and optimizer as nested optimization problems ordered by update frequency.
  - Its **Continuum Memory System (CMS)** replaces the binary split (attention as short-term memory, FFN as long-term memory) with a spectrum of memory modules, each updated at its own frequency.
  - The proof-of-concept **Hope** is a self-modifying recurrent Titans variant with CMS blocks. Google reports lower perplexity and higher accuracy than Titans, Samba and Transformer baselines, and better needle-in-a-haystack results than Titans/TTT/Mamba2. These are Google's own claims. — [Google Research blog](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/)
- **Non-parametric memory as the deployed alternative** (no weight change):
  - ChatGPT Memory (2024; chat-history reference Apr 2025).
  - Claude memory (Sep/Oct 2025) and Agent Skills (Oct 16, 2025).
  - Gemini personal context (Aug 2025).
  - Anthropic's Nov 6, 2026 agent-memory post explicitly defines agent memory as excluding weight changes and describes offline "dreaming" that reflects on logs.
  - All via [FutureSearch fact sheet](https://futuresearch.ai/fact-sheets/continual-learning/); [Anthropic post](https://www.anthropic.com/research/components-of-agent-memory); [Claude memory](https://claude.com/blog/memory); [Agent Skills](https://www.anthropic.com/news/skills)
  - A LessWrong essay argues "prosaic continual learning" via ever-better memories/summaries may deliver learning-on-the-job without theoretical breakthroughs. — [LessWrong](https://www.lesswrong.com/posts/2HHymvHB8Hut5zZyG/prosaic-continual-learning)
- **Industry weight-update loops (non-frontier):**
  - Cursor Tab: online RL on more than 400M requests/day, with checkpoint rollout in 1.5-2 h (Sep 2025). — [cursor.com](https://cursor.com/blog/tab-rl)
  - Shopify Sidekick: daily loop that fine-tunes on accumulated production trajectories and distills to a smaller model (Aug 2026). — [shopify.engineering](https://shopify.engineering/sidekicks-continual-learning-loop)
  - S-LoRA serves 2,000 adapters on one A100-80GB, which makes per-user adapters technically feasible. — [arXiv 2311.03285](https://arxiv.org/abs/2311.03285)

### Inferences
- Methods are converging on a design principle: **constrain where and how far updates go**. The "where" is sparse slots, null spaces, orthogonal subspaces or bottom-layer freezing. The "how far" is KL on on-policy data or low rank. This replaces classic EWC-style regularization, which scales poorly to LLMs.
- The MIT Improbable AI lab line (RL's Razor → SEAL → SDFT) and the Google line (Titans → Nested Learning/Hope) are the two most visible 2025-26 research programs. Meta FAIR's sparse memory finetuning is a third.
- At the frontier, "continual learning" in production is currently context and memory engineering, not weight plasticity.

### Gaps
- No independent replication of Hope/CMS was found.
- Test-time training for LLMs beyond Titans/SEAL (e.g., TTT layers, ARC TTT) was not researched in depth here.

## Q4. Benchmarks, and how frontier labs/researchers frame CL as a missing capability

### Takeaway
LLM CL benchmarks fall into a few groups:
- Sequential task benchmarks: TRACE.
- Temporal knowledge-update benchmarks: TemporalWiki, CKL.
- Continual multimodal pre-training: TiC-CLIP.
- Knowledge-editing suites, plus streams of new facts (TriviaQA/NQ).

By 2025-26, frontier lab leaders openly call continual learning ("learning on the job") an unsolved capability. As of late Nov 2026, no frontier model updates its weights from live use.

### Cited Findings
- **TRACE** (Oct 2023): 8 datasets spanning domain-specific tasks, multilingual, code and math. It measures both task performance and degradation of general ability and instruction following in aligned LLMs. — [arXiv 2310.06762](https://arxiv.org/abs/2310.06762)
- **CKL** (Continual Knowledge Learning; Jang et al., ICLR 2022): retain time-invariant knowledge, update outdated knowledge, acquire new knowledge. [recalled] — [arXiv 2110.03215](https://arxiv.org/abs/2110.03215)
- **TemporalWiki** (Jang et al., EMNLP 2022): lifelong benchmark from consecutive Wikipedia/Wikidata snapshots. [recalled] — [arXiv 2204.14211](https://arxiv.org/abs/2204.14211)
- **TiC-CLIP** (Garg et al., Apple, ICLR 2024): time-continual CLIP training on timestamped web image-text data (TiC-DataComp). It reports that warm-start + replay rehearsal is far cheaper than retraining from scratch. [recalled; specific compute savings not verified] — [arXiv 2310.16226](https://arxiv.org/abs/2310.16226)
- **Lab and researcher statements** (dates as reported):
  - Sam Altman (Aug 7, 2025) said GPT-5 is "not a model that continuously learns as it's deployed." — [via AOL/Business Insider](https://www.aol.com/heres-why-sam-altman-says-180139182.html)
  - Demis Hassabis (Jan 29, 2026, Big Technology Podcast at Davos) said a technique that "actually changes the model over time" "has not been cracked yet… We are working very hard on it." — [bigtechnology.com](https://www.bigtechnology.com/p/google-deepmind-ceo-demis-hassabis-946)
  - Dario Amodei (Feb 13, 2026, Dwarkesh Podcast) said "we're working on that too" and that continual learning "might not be a barrier at all." — [dwarkesh.com](https://www.dwarkesh.com/p/dario-amodei-2)
  - Dwarkesh Patel (2025) argued continual learning is a "huge bottleneck" to model usefulness. — [Zvi summary](https://thezvi.substack.com/p/dwarkesh-patel-on-continual-learning)
  - Dwarkesh essays:
    - Dec 2025: labs will likely ship something called continual learning in 2026, but human-level CL may take 5-10 years. — [dwarkesh.com](https://www.dwarkesh.com/p/thoughts-on-ai-progress-dec-2025/comments)
    - "The next big breakthrough will be AIs learning on the job" (Jun 26, 2026) and "8 Predictions for the Era of Continual Learning" (Aug 7, 2026). — [dwarkesh.com](https://www.dwarkesh.com/p/era-of-continual-learning)
  - Andrej Karpathy (Oct 2025, Dwarkesh Podcast) called this the "decade of agents", not the year of agents, citing missing continual learning among other gaps. — [Zvi summary](https://thezvi.substack.com/p/on-dwarkesh-patels-podcast-with-andrej)
  - Ilya Sutskever (2025) pointed to human sample efficiency (learning to drive in about 10 hours) as evidence sample-efficient continual learning should be possible. — [LessWrong summary](https://www.lesswrong.com/posts/YEwzhjFzt3zKctg2F/dwarkesh-patel-on-continual-learning)
  - Sholto Douglas (Anthropic) reportedly predicted CL would be solved "in a satisfying way" in 2026. Shane Legg (GDM) reportedly said there are "no fundamental blockers". Both are **unverified** secondary reports. — [DEV Community](https://dev.to/max_quimby/scaling-hit-a-wall-three-labs-found-whats-next-3mdd)
- **Status as of Nov 25, 2026:**
  - No frontier chat/reasoning model updates its weights from live sessions.
  - No lab offers customer-specific weights updated continually from usage.
  - OpenAI is ending self-serve fine-tuning (no new jobs from Dec 15, 2026).
  - Thinking Machines' Tinker (Oct 2025) is LoRA-only.
  - None of the Anthropic RSP, GDM Frontier Safety Framework or OpenAI Preparedness Framework defines a re-evaluation trigger for continuously changing weights. — [FutureSearch fact sheet](https://futuresearch.ai/fact-sheets/continual-learning/); [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations); [Tinker](https://thinkingmachines.ai/tinker/)
- **Investment:** some CL startups reportedly raised over $150M in three months (2026). — [Flybridge](https://www.flybridge.com/ideas/the-bow/the-continual-learning-opportunity) (VC blog, secondary)

### Inferences
- There is a gap between research and deployment. Research has promising low-forgetting update rules (SDFT, sparse memory, null-space editing). Frontier deployment relies on context/memory and periodic retraining, held back by safety and evaluation concerns (poisoning, sycophancy, governance frameworks keyed to discrete model versions) as much as by algorithms.
- Benchmarks lag the agentic framing. TRACE/TemporalWiki/CKL measure task sequences or fact updates, not an agent improving from its own deployment trajectories. This looks like an open benchmark niche in 2026.

### Gaps
- The FutureSearch fact sheet is a secondary aggregator. Its late-2026 product claims (e.g., model names GPT-6.2 and Gemini 4, the OpenAI fine-tuning end date) were not independently verified here and should be checked against the linked primary pages.
- I found no 2025-26 benchmark specifically for continual learning of agents from deployment trajectories in this search pass.
- TiC-CLIP numbers and multimodal-specific forgetting findings (e.g., continual instruction tuning of MLLMs) were not researched in depth; the 2506.13045 survey is the entry point.
