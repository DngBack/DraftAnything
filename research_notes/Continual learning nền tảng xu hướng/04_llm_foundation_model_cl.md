# Continual Learning for LLMs and Foundation Models (focus 2024–2026)

Research date: 2026-12-12. Researcher: sub-agent 04. ~18 tool calls (searches + 1 fetch). Most findings come from arXiv and conference pages; industry discourse is mostly from primary podcast/blog pages plus secondary summaries, and is labeled as such.

Note on verification: items marked **[not re-verified this session]** are well-known papers whose arXiv IDs come from prior knowledge and were not opened during this research. The report writer should check them before quoting exact numbers.

---

## 1. Taxonomy: how CL is posed for LLMs (stages, problems, methods)

### Takeaway
For LLMs, CL is split by training stage: continual pre-training (CPT, for domain or temporal updates), continual instruction tuning / fine-tuning (CIT/CFT), continual alignment, and lifelong knowledge editing. Retrieval/memory (RAG, in-context memory) is an increasingly explicit "non-parametric" alternative. Surveys from 2026 describe a shift from parameter-centric CL toward system-level adaptation: memory, agents, and inference-time learning.

### Cited Findings
**Survey-level framing**
- Wu et al. 2024, "Continual Learning for Large Language Models: A Survey" (arXiv 2402.01364) is the early LLM-specific survey that organizes CL by stage: continual pre-training, continual instruction tuning, continual alignment — [arXiv 2402.01364](https://arxiv.org/pdf/2402.01364)
- Shi et al. 2024, "Continual Learning of Large Language Models: A Comprehensive Survey" (ACM Computing Surveys) uses "vertical" CL (general to specific domain) vs "horizontal" CL (across time/domains), covering CPT, domain-adaptive pre-training, and continual fine-tuning — [arXiv 2404.16789](https://arxiv.org/abs/2404.16789) **[not re-verified this session]**
- "Continual Learning for Generative AI: From LLMs to MLLMs and Beyond" (2025) extends the scope to multimodal LLMs and other generative models — [arXiv 2506.13045](https://arxiv.org/pdf/2506.13045)
- "Continual Learning in Large Language Models" (March 2026) is a broad survey of CL methods for LLMs and explicitly includes RL-based approaches to CL — [arXiv 2603.12658](https://arxiv.org/pdf/2603.12658v1)
- "Continual Learning in Transition" (Aug 2026) sorts the field along three axes, **When / How / Where** learning happens. It argues the field is moving from parameter-centric learning toward **system-level adaptation** — [arXiv 2608.06216](https://arxiv.org/abs/2608.06216)
- "LLM Evolution as an Industry-Scale Ecosystem: A Lifecycle Perspective on Continual Learning" treats industrial CL as a closed-loop update-and-release problem across versioned models. Its in-text date (Jan 2026) conflicts with its arXiv ID (2606.x), so check before citing — [arXiv 2606.24901](https://arxiv.org/pdf/2606.24901)
- Zheng et al. 2025 survey: the specific paper was not located this session (see Gaps).

**Continual pre-training (CPT)**
- Gupta et al. 2023, "Continual Pre-Training of Large Language Models: How to (re)warm your model?" studies learning-rate re-warming and re-decaying when pre-training continues on new data — [arXiv 2308.04014](https://arxiv.org/pdf/2308.04014)
- Ibrahim, Thérien et al. 2024, "Simple and Scalable Strategies to Continually Pre-train Large Language Models" (TMLR 2024). Combining **LR re-warming + LR re-decaying + replay of previous data** is enough to match fully re-training from scratch on all data, shown up to a **10B-parameter** LLM — [arXiv 2403.08763](https://arxiv.org/abs/2403.08763); [EleutherAI blog](https://www.eleuther.ai/papers-blog/simple-and-scalable-strategies-to-continually-pre-train-large-language-models). (The often-quoted "5% replay" figure was not verified this session.)

**Knowledge editing as CL ("lifelong editing")**
- WISE (Wang et al., NeurIPS 2024) names an "impossible triangle" in continual editing: **reliability, generalization, and locality** cannot all hold at once. Parameter editors (ROME, FT-EWC) have poor locality. GRACE's retrieval-style working memory generalizes poorly. WISE adds a side memory with a router, and puts sequential edits in distinct parameter subspaces that are later merged — [arXiv 2405.14768](https://arxiv.org/abs/2405.14768v3); [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/60960ad78868fce5c165295fbd895060-Abstract.html)
- The WISE slides report >70% edit success and 100% locality after 1,000 sequential edits (authors' own numbers) — [NeurIPS slides](https://neurips.cc/media/neurips-2024/Slides/94912.pdf)
- A later third-party comparison on MQuAKE/ZsRE finds that **MEMIT degrades severely under continual editing**, and that WISE and GRACE trade off rather than one dominating — [arXiv 2609.36748](https://arxiv.org/pdf/2609.36748). Follow-up: MEMOIR (2025), lifelong editing with minimal overwrite — [arXiv 2506.07899](https://arxiv.org/pdf/2506.07899)

**Non-parametric alternatives (memory / in-context / "continual inference")**
- "Continual Learning without Continual Training" (Narayanan, Majumdarr, Parbhoo; Oct 2026) meta-trains and then freezes a PFN-style model. New classes or domains are handled by adding exemplars to an in-context evidence set (Bayesian inference over latent concepts), with no gradient updates. The authors argue this avoids forgetting by construction — [arXiv 2610.10379](https://arxiv.org/abs/2610.10379)
- Just-In-Time RL (JitRL, ICLR 2026 workshop) does continual learning for LLM agents **without gradient updates**: a memory of past experiences adjusts outputs at test time. It reports SOTA among training-free methods on WebArena and Jericho — [ICLR 2026](https://iclr.cc/virtual/2026/10021226)

### Inferences
- The stage taxonomy (CPT / CIT / alignment / editing) is still the standard way to organize the field. The 2026 surveys add an axis on *where knowledge lives*: weights, adapters/memory layers, external memory, or context. That axis may be the more useful frame for the report.
- For CPT, the practical recipe (re-warm, re-decay, replay) is largely settled at ≤10B scale. Most of the research frontier has moved to post-training and deployment-time learning.

### Gaps
- The "Zheng et al. 2025" survey was not identified. It could be Junhao Zheng et al.'s "Towards Lifelong Learning of LLMs: A Survey" (ACM CSUR) or a related paper; not verified.
- No primary evidence was found on how frontier labs actually do temporal knowledge updates (CPT vs. retraining) for production models.

---

## 2. Forgetting in fine-tuning: LoRA, spurious forgetting, RL vs SFT, sparse memory, merging

### Takeaway
A consistent 2024–2026 finding: **how far the update moves the model's output distribution matters more than the parameter count changed**. LoRA forgets less mostly because it learns less. Much apparent forgetting is "spurious" (alignment lost, knowledge intact). On-policy methods (RL, self-distillation) forget much less than SFT at equal new-task accuracy, because they stay close in KL. Sparse memory-layer updates give a strong learning/forgetting trade-off for adding facts.

### Cited Findings
- **LoRA Learns Less and Forgets Less** (Biderman, Gonzalez Ortiz, ..., Frankle, Cunningham; TMLR 2024, ICLR 2025 poster). LoRA substantially underperforms full fine-tuning on code and math in standard low-rank settings, but better preserves out-of-domain base-model performance. Full fine-tuning learns perturbations of **10–100x higher rank** than typical LoRA configs — [ICLR 2025 poster](https://iclr.cc/virtual/2025/poster/31465); [arXiv 2405.09673](https://arxiv.org/abs/2405.09673) **[arXiv ID not re-verified]**
- **Spurious Forgetting in Continual Learning of Language Models** (Zheng, Cai, Qiu, Ma; ICLR 2025). Large performance drops in sequential fine-tuning often reflect **lost task alignment, not lost knowledge**. Freezing the bottom layers substantially improves results across four CL scenarios — [ICLR 2025](https://iclr.cc/virtual/2025/poster/29593); [arXiv 2501.13453](https://arxiv.org/abs/2501.13453?context=cs). Follow-up work describes it as intact internal representations with a disrupted mapping to the output layer — [arXiv 2512.20634](https://arxiv.org/html/2512.20634v1)
- **RL's Razor: Why Online RL Forgets Less** (Shenfeld, Pari, Agrawal, MIT; arXiv Sep 2025, NeurIPS 2025 workshop/poster, ICLR 2026). At matched new-task accuracy, RL forgets less than SFT. Forgetting tracks the **KL divergence between the fine-tuned and base policy, measured on the new task**. On-policy RL is implicitly biased toward KL-minimal solutions. An "oracle SFT" distribution chosen to minimize KL forgets even less than RL. Tested on LLMs and robotic foundation models — [arXiv 2509.04259](https://arxiv.org/abs/2509.04259); [ICLR 2026 proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/618c95f4557c15b253fb0e6f548ea0c0-Abstract-Conference.html)
  - A secondary source reports R² ≈ 0.96 between new-task KL and forgetting; treat this as secondhand until checked in the paper.
- **Self-Distillation Enables Continual Learning (SDFT)** (Shenfeld, Damani, Hübotter, Agrawal; arXiv 2601.19897, Jan 2026; ICML 2026 spotlight). A demonstration-conditioned copy of the model acts as its own teacher, turning demonstrations into **on-policy** training signal without a reward function. SDFT beats SFT on new-task accuracy with much less forgetting, and lets one model **accumulate multiple skills sequentially without regression** — [arXiv 2601.19897](https://arxiv.org/html/2601.19897); [PMLR v306](https://proceedings.mlr.press/v306/shenfeld26a.html); press: [VentureBeat](https://venturebeat.com/orchestration/mits-new-fine-tuning-method-lets-llms-learn-new-skills-without-losing-old)
- **Continual Learning via Sparse Memory Finetuning** (Jessy Lin et al., FAIR at Meta + UC Berkeley; arXiv 2510.15103, Oct 2025). Memory layers add a large key-value parametric memory. Each batch updates only the slots it uses heavily relative to a background corpus (TF-IDF-like). After training on a stream of TriviaQA facts, NaturalQuestions accuracy drops **89% with full FT, 71% with LoRA, 11% with sparse memory FT**, at the same level of new-fact learning — [arXiv 2510.15103](https://arxiv.org/pdf/2510.15103)
  - Follow-ups: "Improving Sparse Memory Finetuning" (Apr 2026) adds TF-IDF and KL-based slot scoring — [arXiv 2604.05248](https://arxiv.org/pdf/2604.05248). A controlled comparison on MedMCQA (2026) finds sparse memory FT **gains less on the target task than LoRA/full FT but forgets less**, i.e. a trade-off rather than a free win — [arXiv 2605.03229](https://arxiv.org/html/2605.03229)
- "Mitigating Forgetting in Low Rank Adaptation" (Dec 2025) is further evidence that LoRA does not remove forgetting — [arXiv 2512.17720](https://arxiv.org/pdf/2512.17720)

### Inferences
- These results converge on one "forgetting is distribution shift" story. RL's Razor (KL on new task), SDFT (on-policy self-distillation), and spurious forgetting (alignment disruption) all point toward keeping updates on-policy and close to the base model in KL. This is fairly well supported empirically, though mostly from one group (Agrawal lab, MIT) for the RL/SDFT side. Independent replication at frontier scale is not shown.
- Parameter-efficiency alone (LoRA) is not a CL solution. *Sparsity tied to input-specific memory* (memory layers) is the more promising parametric direction for adding facts, with the 2026 trade-off caveat.

### Gaps
- **Model merging / weight averaging for CL**: no 2024–2026 sources were gathered this session because of the tool budget. The report writer should note this as uncovered here (likely covered by another researcher, or flagged as a gap).
- No head-to-head study was found comparing RL, SDFT, and sparse memory FT on the same benchmark.

---

## 3. New architectures / paradigms: Nested Learning/HOPE, Titans, TTT, SEAL, agents, ICL-as-CL

### Takeaway
Google (Behrouz, Mirrokni et al.) reframes CL as an architecture/optimizer problem: memory modules update at several frequencies (Titans, then Nested Learning/HOPE, both NeurIPS 2025). MIT's SEAL has models write their own fine-tuning data. In agents, memory-based "learning without weight updates" is the most widely deployed form. All are promising, but evidence is still mostly the authors' own small-to-mid-scale experiments.

### Cited Findings
- **Titans: Learning to Memorize at Test Time** (Behrouz, Zhong, Mirrokni; arXiv Dec 2024 / 2501.00663; NeurIPS 2025). A neural long-term memory module learns to memorize context at test time. Attention acts as short-term memory, the neural memory as persistent storage. Reported to scale beyond **2M-token context** with better needle-in-haystack accuracy than baselines — [arXiv 2501.00663](https://arxiv.org/abs/2501.00663); [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/119639)
- **Nested Learning: The Illusion of Deep Learning Architectures** (Behrouz, Razaviyayn, Zhong, Mirrokni; NeurIPS 2025; Google blog 7 Nov 2025). A model is treated as a system of nested optimization problems, with components grouped by **update frequency**. "Continuum memory systems" are a spectrum of memory modules, each updating at its own rate. **HOPE** is a self-modifying Titans variant with unbounded, looped learning levels. The blog claims lower perplexity and higher accuracy than modern recurrent models and transformers on LM and commonsense reasoning, and strong long-context NIAH results — [Google Research blog](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning)
  - Status: proof of concept. Results come from Google's own paper/blog; no independent replication or product deployment was found.
- **SEAL: Self-Adapting Language Models** (Zweiger, Pari, Guo, Akyürek, Kim, Agrawal; MIT; arXiv 2506.10943; NeurIPS 2025). The model generates "self-edits" (its own fine-tuning data and update directives), applies them via SFT to make **persistent weight updates**, and uses RL with downstream performance as reward. Self-generated data beats GPT-4.1-generated synthetic data for knowledge incorporation. Old knowledge still fades as self-edits accumulate, so catastrophic forgetting is not solved — [arXiv 2506.10943](https://arxiv.org/abs/2506.10943); [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6b41e04c41726e2a60e456d0a2b961ab-Abstract-Conference.html); [MIT News](https://news.mit.edu/index%2Ephp/2025/teaching-large-language-models-to-absorb-new-knowledge-1112); [code](https://github.com/Continual-Intelligence/SEAL)
- **Agents / memory**: JitRL (training-free experiential memory for agents, ICLR 2026) — [ICLR](https://iclr.cc/virtual/2026/10021226). Letta launched a "learning-sdk" (Feb 2026) for agent memory and continual learning, per a secondary roundup — [Nuvastra roundup](https://www.nuvastra.com/ai-news/top-continual-learning-ai-startups-2026) (secondary source)
- **In-context learning as CL**: the frozen meta-learned "continual inference" approach (arXiv 2610.10379, above). Commentators argue that summarizing gained knowledge into context could count as continual learning even with fixed weights — [Zvi on Dwarkesh](https://thezvi.substack.com/p/dwarkesh-patel-on-continual-learning)

### Inferences
- Three lines of attack have emerged: (a) **architectural**: multi-timescale memory inside the network (Titans/HOPE, memory layers); (b) **algorithmic**: on-policy or self-generated updates that limit drift (RL's Razor, SDFT, SEAL); (c) **systems-level**: external memory and context management for agents. The 2026 surveys suggest (c) dominates in deployment, while (a) and (b) are the research frontier for "real" weight-level CL.
- Speculative: Nested Learning/HOPE is widely cited in popular discourse as a CL breakthrough, but the evidence base is narrow (one group, mostly language-modeling and long-context metrics rather than standard CL forgetting benchmarks).

### Gaps
- Test-time training (TTT layers, e.g. Sun et al.) was not separately researched this session.
- No standardized evaluation was found comparing Titans/HOPE against CL baselines (EWC, replay) on LLM CL benchmarks such as TRACE.

---

## 4. Industry / thought-leader discourse (2025–2026) and products

### Takeaway
Through 2025 continual learning became *the* commonly named missing capability for AGI. Dwarkesh Patel (June 2025 essay), Andrej Karpathy (Oct 2025), and Ilya Sutskever (Nov 2025) all said so publicly. In 2026, lab figures reportedly predicted it would be "solved this year," but **no frontier lab has publicly confirmed a production model that updates its weights from deployment experience** as of this research. Commercial activity is mostly startups and memory-based agent tooling.

### Cited Findings
- **Dwarkesh Patel**, "Why I don't think AGI is right around the corner" (2 Jun 2025), subtitled "Continual learning is a huge bottleneck." Current models can't learn on the job the way human employees do. He expects a "broken early version" of continual learning or test-time training before human-like learning — [Dwarkesh](https://www.dwarkesh.com/cp/165349588); summary/critique: [Zvi Mowshowitz](https://thezvi.substack.com/p/dwarkesh-patel-on-continual-learning). Follow-up "Thoughts on AI progress (Dec 2025)": either models soon learn on the job in a self-directed way, or AGI is not imminent. He expects AGI in the next decade or two — [archived copy](https://gwern.net/doc/www/www.dwarkesh.com/d63c790dcbcaaab52ce0153c295ab087693974a6.html); [EA Forum repost](https://forum.effectivealtruism.org/posts/9GvZunWywaJwLu432/dwarkesh-patel-s-thoughts-on-ai-progress-dec-2025)
- **Andrej Karpathy** on Dwarkesh (Oct 2025): "It's the decade of agents," not the year. Lack of **continual learning** is one of the main missing pieces ("you can't just tell them something and they'll remember it"), alongside multimodality and computer use. He estimates about a decade to fix these — [Dwarkesh: Andrej Karpathy](https://dwarkesh.com/p/andrej-karpathy); [Simon Willison notes](https://simonwillison.net/2025/Oct/18/agi-is-still-a-decade-away/)
- **Ilya Sutskever** on Dwarkesh (25 Nov 2025), "We're moving from the age of scaling to the age of research." His vision is a "superintelligent 15-year-old" that knows little at first but can learn any job: continual learning through deployment, rather than a model that knows everything up front. Gradual release even in a "straight shot" scenario. Superintelligence in **5–20 years**. He declined to give technical specifics — [Dwarkesh: Ilya Sutskever 2](https://www.dwarkesh.com/p/ilya-sutskever-2?open=false); [The Decoder](https://the-decoder.com/ilya-sutskever-says-a-new-learning-paradigm-is-necessary-and-is-already-chasing-it/); [Zvi commentary](https://thezvi.substack.com/p/on-dwarkesh-patels-second-interview)
- **Counter-view**: Zvi Mowshowitz argues that much of continual learning can be approximated with context and memory, and that little effort has gone there. He questions whether CL is distinct from sample efficiency — [Zvi on Karpathy](https://thezvi.substack.com/p/on-dwarkesh-patels-podcast-with-andrej)
- **2026 lab predictions (secondhand, unverified)**: Anthropic's Sholto Douglas reportedly predicted CL would be "solved in a satisfying way" in 2026 — [gu-log (secondary)](https://gu-log.vercel.app/en/posts/en-mp-6-20260203-sholto-continual-learning/). A blog attributes to Dario Amodei (Mar 2026) "Continual learning will be solved in 2026" and calls 2026 DeepMind's "year of continual learning," without primary links — [dudarik blog (secondary)](https://dudarik.com/en/blog/2026-is-breakthrough-year-for-reliable-ai-world-models-and-continual/). **Treat both as unverified.**
- **Deployment status**: the AI-2027 tracker rates iterative/continuous training as standard at frontier labs, but **daily online learning by frontier models as unverified** — [AI 2027 Tracker](https://ai2027-tracker.com/predictions/continuous-training/). An Aug 2026 rumor of a startup "cracking" CL is explicitly unverified — [source (low quality)](https://www.trumplandiareport.com/2026/08/24/rumor-continual-learning-in-ai-may-have-been-cracked/)
- **Startups / products (secondary roundup)**: Trajectory.ai (continual learning from user interactions via "Self-Distillation Policy Optimization"; Harvey reported as a customer), Letta, Applied Compute, Mem0, Prime Intellect. Bessemer Venture Partners named CL one of five AI-infrastructure frontiers for 2026 — [Nuvastra](https://www.nuvastra.com/ai-news/top-continual-learning-ai-startups-2026) (secondary; verify against company pages)

### Inferences
- The discourse shifted from "scaling is enough" to "CL is the bottleneck" during 2025, driven by Patel and amplified by Karpathy and Sutskever. By 2026 it became a common investment and lab-strategy theme.
- In deployed products, "continual learning" mostly means **memory features and periodic retraining**, not online weight updates. Claims of solved CL in 2026 should be presented as predictions, not results.

### Gaps
- No primary-source lab blog post or system card (OpenAI, Anthropic, Google DeepMind, Meta) announcing production weight-level continual learning was found. Lab memory features (e.g. ChatGPT/Claude memory) were not researched this session.
- Primary transcripts for the Amodei and Sholto Douglas quotes were not verified.

---

## 5. Benchmarks

### Takeaway
LLM CL benchmarks split into (a) temporal knowledge updating (TemporalWiki, CKL, StreamingQA) and (b) sequential task/instruction learning (TRACE and others). 2025 adds curriculum-style and agent benchmarks. Evaluation practice is unsettled: spurious-forgetting results show standard accuracy can overstate forgetting.

### Cited Findings
- **TRACE** (Wang et al. 2023): 8 diverse tasks (domain-specific, multilingual, code, math) for continual instruction tuning of aligned LLMs. It measures general-ability and instruction-following degradation — [arXiv 2310.06762](https://arxiv.org/abs/2310.06762) **[not re-verified this session]**
- **TemporalWiki** (Jang et al., EMNLP 2022): lifelong benchmark built from consecutive Wikipedia/Wikidata snapshots — [arXiv 2204.14211](https://arxiv.org/abs/2204.14211) **[not re-verified]**
- **CKL: Towards Continual Knowledge Learning of Language Models** (Jang et al., ICLR 2022): measures retaining time-invariant knowledge, updating outdated knowledge, and acquiring new knowledge — [arXiv 2110.03215](https://arxiv.org/abs/2110.03215) **[not re-verified]**
- **StreamingQA** (Liška et al., ICML 2022): QA over a stream of timestamped news — [arXiv 2205.11388](https://arxiv.org/abs/2205.11388) **[not re-verified]**
- **CurLL** (2025): a developmental, curriculum-based framework for evaluating CL in LMs — [arXiv 2510.13008](https://arxiv.org/pdf/2510.13008)
- Editing benchmarks used in lifelong-editing work: ZsRE, MQuAKE — [arXiv 2609.36748](https://arxiv.org/pdf/2609.36748)
- Agent benchmarks used for experiential CL: WebArena, Jericho (JitRL) — [ICLR 2026](https://iclr.cc/virtual/2026/10021226)
- Sparse memory FT measures learning on TriviaQA fact streams and forgetting on NaturalQuestions/held-out tasks, an ad-hoc but common protocol — [arXiv 2510.15103](https://arxiv.org/pdf/2510.15103)

### Inferences
- There is no single accepted benchmark for "LLM continual learning." Papers use ad-hoc pairs (learn task A, test retention on B). This makes cross-paper comparison (e.g. HOPE vs SDFT vs sparse memory) almost impossible. That is a frontier problem in itself.

### Gaps
- No 2026 standardized LLM-CL leaderboard was found.
- The broader 2024–2025 continual-instruction benchmarks (e.g. CITB, InsCL) were not verified this session.
