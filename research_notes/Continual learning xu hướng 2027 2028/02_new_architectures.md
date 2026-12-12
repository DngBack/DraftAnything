# New Neural Architectures & Learning Paradigms for Continual Learning / Continual Memory (2024–2026), with a 2027–2028 outlook

Scope note: these notes cover the architecture level, meaning models whose weights or memory change at test time or on several timescales. Research was done on 2026-12-12, using about 20 searches and fetches. arXiv IDs were checked through search results. Where only a search snippet or secondary source supports a claim, the bullet says so.

## 1. Test-time training (TTT) / test-time memorization: TTT layers, Titans, ATLAS, MIRAS, Nested Learning/HOPE, test-time regression, DeltaNet family

### Takeaway
This is the strongest and most coherent architecture line for continual memory. A theory now unifies it: linear attention, SSMs, DeltaNet and TTT are all "online regression or learning in the hidden state." Google (Behrouz et al.) and the Stanford/NVIDIA group (Yu Sun et al.) are publishing in quick succession. Adoption is uneven, though. The *simple* end of the family (Gated DeltaNet and its variants) is already in production hybrid LLMs. The *expressive* end (Titans, ATLAS, HOPE) still rests mostly on the authors' own results at small to medium scale. I found no independent peer-reviewed replication.

### Cited Findings
**Foundations / unification**
- Test-time regression (Ke Alexander Wang, Jiaxin Shi, Emily B. Fox): storing tokens in associative memory is equivalent to regression at test time. A layer is defined by three choices: regression weights, regressor function class, and test-time optimizer. Linear attention, gated variants, SSMs, online learners and softmax attention all fall out as special cases. arXiv Jan 2025, published in **JMLR vol. 27 (2026)**. — [JMLR](https://www.jmlr.org/papers/v27/25-0903.html); [arXiv 2501.12352](https://arxiv.org/abs/2501.12352)
- Fast-weight lineage: Irie & Gershman's primer on fast weight programmers and linear transformers was accepted to TMLR 2025, with v4 in Jan 2026. It frames these models as RNNs whose fast synaptic weights act as short-term memory, written by a slow "programmer" network. — [arXiv 2508.08435](https://arxiv.org/abs/2508.08435v3). Earlier origin: "Linear Transformers Are Secretly Fast Weight Programmers" — [arXiv 2102.11174](https://arxiv.org/pdf/2102.11174)

**TTT line (Yu Sun et al.)**
- "Learning to (Learn at Test Time): RNNs with Expressive Hidden States" (Sun et al., 2024). The hidden state is itself a model (linear or MLP) that is updated by self-supervised gradient steps on each token (TTT-Linear / TTT-MLP). — [arXiv 2407.04620](https://arxiv.org/abs/2407.04620) (venue not re-verified in this session)
- **End-to-End Test-Time Training for Long Context (TTT-E2E)** (Tandon, Dalal, Sun, Guestrin et al., arXiv 29 Dec 2025):
  - The authors explicitly treat long-context modeling as continual learning. The model is a standard Transformer with sliding-window attention that keeps learning at test time via next-token prediction, compressing context into its weights. Training-time meta-learning prepares the initialization.
  - For 3B models trained on 164B tokens, the authors report that it scales with context like full attention, while Mamba 2 and Gated DeltaNet do not.
  - Inference latency is constant in context length. NVIDIA's blog reports 2.7x faster than full attention at 128K and 35x at 2M on an H100.
  — [arXiv 2512.23675](https://arxiv.org/abs/2512.23675); [NVIDIA blog](https://developer.nvidia.com/blog/?p=111460)

**Google line (Ali Behrouz, Vahab Mirrokni et al.)**
- Titans (arXiv 2501.00663, Jan 2025): a neural long-term memory module whose weights update during inference based on "surprise." — [Medium summary](https://medium.com/@kumon/from-transformers-to-titans-a-look-at-the-miras-framework-72c18c6a44e9); [arXiv 2501.00663](https://arxiv.org/abs/2501.00663)
- MIRAS ("It's All Connected", arXiv 2504.13173): a unified design space for memory architecture, attentional bias (objective), retention gate and memory optimizer. — [arXiv 2504.13173](https://arxiv.org/abs/2504.13173)
- ATLAS (arXiv 2505.23735): memory optimized over a sliding window of context rather than token by token. On BABILong, the authors report results on par with Titans up to 1M tokens. At 10M, Titans degrades while ATLAS holds above 80% accuracy. These are the authors' own numbers. — [arXiv 2505.23735](https://arxiv.org/pdf/2505.23735)
- **Nested Learning: The Illusion of Deep Learning Architectures** (NeurIPS 2025; arXiv 2512.24695):
  - The paper treats a model as nested, multi-level optimization problems, each with its own update frequency.
  - **HOPE** is a self-modifying Titans variant combined with a **Continuum Memory System (CMS)**: MLP blocks that update at different frequencies.
  - Google reports lower perplexity and higher accuracy than Transformers and modern recurrent models on LM and reasoning benchmarks, plus better long-context results.
  — [arXiv 2512.24695](https://arxiv.org/pdf/2512.24695); [VentureBeat](https://venturebeat.com/ai/googles-nested-learning-paradigm-could-solve-ais-memory-and-continual)
- Commentary in 2026 still calls Nested Learning "early stage." I found no scaled-up HOPE or production model from Google. — [AI Papers Academy](https://aipapersacademy.com/nested-learning-hope/); [architectureforgrowth](https://architectureforgrowth.com/continual-learning-2026-smart-stuck/)
- A secondary blog claims Titans will be integrated into Gemini. I could not confirm this against Google materials, so treat it as hype. — [ktg.one blog](https://ktg.one/2025/12/28/the-end-of-llm-amnesia-what-googles-titans-means-for-you-in-2026/)

**Follow-ups, replications, adaptations (2025–2026)**
- TPTT: retrofits pretrained Transformers into Titans-style memory. — [arXiv 2506.17671](https://arxiv.org/pdf/2506.17671)
- Proteus (arXiv 2608.16844, 2026): "incremental memory activation." The authors say it reduces long-context degradation in Comba and Titans and improves Hope-Attention. This is a third-party build on HOPE. — [arXiv 2608.16844](https://arxiv.org/pdf/2608.16844)
- A HOPE/CMS-inspired agent memory for hallucination and prompt-injection mitigation. It is a loose approximation, not a replication, tested on a 310-prompt benchmark. — [arXiv 2605.29055](https://arxiv.org/html/2605.29055v1)
- Community PyTorch reproductions of Titans/MIRAS/NL exist on GitHub. They are not peer-reviewed and I did not verify their benchmark results. — [aryateja2106/neural-memory-reproduction](https://github.com/aryateja2106/neural-memory-reproduction); [jonlukewatts/titans-miras](https://github.com/jonlukewatts/titans-miras)
- **Memoir** (Jaber & Jaber, arXiv 2607.20792, Jul 2026) is a negative or neutral data point.
  - It compares a model that writes to its delta-rule fast memory while "pondering" against a read-only arm with matched compute.
  - At 240 steps (12 seeds), read-only scored higher on associative recall: 0.656 vs 0.520 (95% CI of the difference [0.043, 0.228]).
  - At 960 steps both arms saturate at 1.0.
  - The model is tiny (about 82k parameters) and the task is synthetic.
  — [arXiv 2607.20792](https://arxiv.org/abs/2607.20792)

**DeltaNet / Gated DeltaNet / linear attention as online learning**
- Gated DeltaNet (Yang, Kautz, Hatamizadeh; arXiv 2412.06464) combines the delta rule with a gating/decay term. — [arXiv 2412.06464](https://arxiv.org/pdf/2412.06464v3)
- Production adoption:
  - **Qwen3-Next** uses a 3:1 schedule (three Gated DeltaNet blocks, then one gated attention block; 36 linear and 12 softmax layers in 48).
  - **Qwen3.5** carries the same schedule into the main Qwen line.
  - **Kimi Linear** uses Kimi Delta Attention (KDA, with per-channel decay) and MLA in a 3:1 ratio (20 KDA + 7 MLA).
  — [Raschka, LLM Architecture Gallery: Hybrid Attention](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/)
- An NVIDIA NeurIPS 2026 slide deck reportedly lists Gated DeltaNet in Qwen3-Next/3.5/3.6/3.8 and KDA in "Kimi K3.1 Pro." This comes from a search snippet and was **not independently verified**. — [NeurIPS 2026 slides](https://neurips.cc/media/neurips-2026/Slides/148191_0v6yUfK.pdf)
- Gated DeltaNet-2 (NVIDIA) decouples the erase and write gates. The authors report it is the best variant they tested at 1.3B parameters and 100B tokens. — [search result summary via Raschka/NVIDIA](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention.md)
- Longhorn (Liu et al., 2024) derives SSMs as amortized online-learning solutions. — [arXiv 2407.14207](https://arxiv.org/abs/2407.14207) (not re-fetched this session)

### Inferences
- The field has converged on one abstraction: "the memory is a model trained online by a learned optimizer." Test-time regression, MIRAS and Nested Learning give it three overlapping vocabularies. Expect 2027 papers to present themselves as points in this design space (objective × optimizer × retention × update frequency) rather than as new primitives.
- Adoption runs from simple to complex. Delta-rule layers with gating are already a production default in hybrids (Qwen, Kimi). Deep-MLP memories and multi-frequency CMS (Titans/HOPE) are not, as far as I could verify. A likely 2027–2028 path: hybrids gain richer per-layer test-time optimizers (momentum, non-linear memory, chunked or windowed objectives like ATLAS), plus TTT-E2E-style "learn the context into weights" for long context.
- An important caveat: almost all of this is evaluated as *long-context* modeling within one sequence, which is memory that resets per episode. Persistent cross-session continual learning (weights that stay updated across deployments) is claimed in framing but barely benchmarked. TTT-E2E calls long context "continual learning," but resets per document.

### Gaps
- No independent peer-reviewed replication of Titans/ATLAS/HOPE headline numbers was found. No scale above about 1–3B was verified for HOPE.
- I could not confirm whether any Google production model uses Titans or HOPE.
- Citation counts were not retrieved.
- Venues for the TTT-layers and Longhorn papers were not re-verified.

## 2. Memory layers & sparse updates; MoE expansion; LoRA experts; modular/composable networks; merging

### Takeaway
Memory layers turned from a scaling trick (Meta, ICML 2025) into one of the most concrete architecture-level CL mechanisms: sparse memory finetuning (Oct 2025) shows much less forgetting than full FT or LoRA when learning new facts. A 2026 independent follow-up confirms the idea but finds a task-dependent tradeoff. MoE/LoRA-expert expansion is a busy, incremental area, with router forgetting now recognized as the key failure mode.

### Cited Findings
- **Memory Layers at Scale** (Berges, Oğuz, Haziza, Yih, Zettlemoyer, Ghosh; Meta FAIR; ICML 2025):
  - Uses a trainable product-key key-value lookup (building on Lample et al. 2019) that adds parameters without adding FLOPs.
  - Scaling was shown up to 128B memory parameters on 1T tokens.
  - Memory-augmented LMs beat dense models with more than 2x the compute, and beat compute- and parameter-matched MoE, with the largest gains on factual tasks.
  - Code is at facebookresearch/memory.
  — [arXiv 2412.09764](https://arxiv.org/abs/2412.09764); [PMLR v267](https://proceedings.mlr.press/v267/berges25a.html)
- **Continual Learning via Sparse Memory Finetuning** (arXiv 2510.15103, Oct 2025, building on Berges et al.):
  - It updates only memory slots that are highly activated by new knowledge relative to their usage on pretraining data (a TF-IDF-like ranking).
  - When learning new facts, NaturalQuestions F1 drops 89% with full FT and 71% with LoRA, but only 11% with sparse memory FT, at equal new-knowledge acquisition.
  — [arXiv 2510.15103](https://arxiv.org/abs/2510.15103); [HF papers](https://huggingface.co/papers/2510.15103)
- **Improving Sparse Memory Finetuning** (arXiv 2604.05248, Apr 2026) retrofits Qwen-2.5-0.5B with memory modules and adds KL-divergence-based slot selection. It finds a *task-dependent* stability–plasticity tradeoff, with retention helped most when adaptation signals are weak. — [arXiv 2604.05248](https://arxiv.org/abs/2604.05248)
- **LEGO: Expert Expansion for Continual Learning of MoE LMs** (ICML 2026) targets domain adaptation of MoE LMs after pretraining. It identifies new-domain gradients overwriting the *router* as the main failure mode. — [ICML 2026](https://icml.cc/virtual/2026/67405)
- LLaVA-CMoE (arXiv 2503.21227) uses probe experts to decide when and where to add experts, with no replay. — [arXiv 2503.21227](https://arxiv.org/html/2503.21227v2)
- GoD-MoE (AAAI) adds LoRA experts to attention only when frozen experts are insufficient. — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/40077/44038)
- CP-MoE (arXiv 2605.20247) argues that LoRA-MoE CL methods face an isolation-vs-transfer tradeoff. — [arXiv 2605.20247](https://arxiv.org/pdf/2605.20247)
- MoRAM (arXiv 2506.21035) uses incremental rank-1 associative-memory experts to address redundancy and routing ambiguity. — [arXiv 2506.21035](https://arxiv.org/pdf/2506.21035)
- Position paper "Modular Memory is the Key to Continual Learning Agents" (arXiv 2603.01761, Mar 2026) argues for combining in-weight and in-context learning through modular memory. — [arXiv 2603.01761](https://arxiv.org/html/2603.01761v1)

### Inferences
- Memory layers and sparse slot updates are the most "deployment-shaped" architectural CL mechanism: localized, auditable writes that fit a knowledge-update use case. Meta has both the scaling paper and the CL paper. If memory layers ship in a frontier open model, sparse-update CL is a strong 2027–2028 candidate. This is speculative; I found no confirmed production use.
- MoE expert expansion is incremental and crowded (many AAAI/ICML papers). Router protection is the convergent insight. Expect it to merge with memory-layer ideas, since both are sparse addressable parameters.

### Gaps
- No sources were gathered this session on model-merging pipelines for CL or mixture-of-LoRA-experts at frontier scale.
- Author list of 2510.15103 not verified here.

## 3. Fast weights & meta-learning revivals; hypernetworks

### Takeaway
Fast weights are back, but mostly *under other names*: linear attention, DeltaNet, TTT and Titans are all fast-weight programmers, and Nested Learning explicitly frames itself as meta-learning. Classic meta-continual learning (OML/ANML style) continues at small scale, notably in Irie's work on self-referential networks that learn their own CL algorithms.

### Cited Findings
- Automated Continual Learning (Irie et al., TMLR Feb 2025) trains self-referential sequence networks to meta-learn in-context CL rules. On replay-free Split-MNIST, the authors say the learned rules beat hand-crafted algorithms and popular meta-CL methods. Code is at IDSIA/automated-cl. — [arXiv 2312.00276](https://arxiv.org/abs/2312.00276)
- The Irie & Gershman primer (TMLR 2025, v4 Jan 2026) frames FWPs and linear Transformers as the bridge between neuroscience synaptic plasticity and modern sequence models. — [arXiv 2508.08435](https://arxiv.org/abs/2508.08435v3)
- Nested Learning cites fast weight programmers as "more recently referred to as linear Transformers" and builds on meta-learning as the basis for sequence-model design. — [arXiv 2512.24695](https://arxiv.org/pdf/2512.24695)
- TTT-E2E uses meta-learning at training time to learn an initialization that is good for test-time learning. This is effectively MAML-style outer/inner loops at 3B scale. — [arXiv 2512.23675](https://arxiv.org/abs/2512.23675)
- MambaCL meta-learns Mamba as a sequence-prediction continual learner. — [search result, arXiv listing](https://arxiv.org/html/2505.18604v1)

### Inferences
- The "meta-learn the learner" idea has moved from small benchmarks (Omniglot, Split-MNIST) into LLM pretraining via TTT-E2E and HOPE. For 2027–2028, the meta-continual-learning community will probably fold into the test-time-training community rather than stay a separate subfield.

### Gaps
- I did not find specific 2025–2026 hypernetwork-for-CL results at scale, or OML/ANML direct successors. Not searched in depth.

## 4. Biologically inspired / alternative substrates (Hebbian, predictive coding, forward-forward, spiking, CLS, sleep, liquid nets, Thousand Brains)

### Takeaway
This area is active but small-scale. I found no 2026 evidence of Hebbian, predictive-coding or spiking CL competing with gradient-trained Transformers on LLM-scale tasks. The ideas mainly influence mainstream work through framing: multi-timescale memory in HOPE/CMS (a complementary learning systems analogue) and fast weights as synaptic plasticity.

### Cited Findings
- A survey (Safa, 2024, later in *Neuromorphic Computing and Engineering*) argues that Hebbian and STDP-based sparse/predictive-coding networks enable CL with low compute overhead. — [arXiv 2407.17305](https://arxiv.org/html/2407.17305v2)
- PC-SNN, predictive-coding training of SNNs with local Hebbian updates, appeared in *Neurocomputing* vol. 683 (online Mar 2026). It was evaluated on small regression tasks. — [CityU record](https://scholars.cityu.edu.hk/en/publications/pc-snn-predictive-coding-based-local-hebbian-plasticity-learning-/); [arXiv 2211.15386](https://arxiv.org/abs/2211.15386)
- HLML-SNN (AAAI) combines Hebbian plasticity and meta-learning in SNNs for task-incremental learning. — [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/39942/43903)
- Thousand Brains Project / Monty (Numenta spin-out, now an independent non-profit partly funded by the Gates Foundation):
  - The white paper (Dec 2024) describes rapid, continual, Hebbian-like associative learning.
  - "Thousand-Brains Systems" (arXiv 2507.04494; a 2026 *Neural Computation* version is cited in the repo) evaluates 3D object recognition and pose estimation.
  - The repo calls it "not yet a production-ready platform."
  — [GitHub tbp.monty](https://github.com/thousandbrainsproject/tbp.monty); [arXiv 2412.18354](https://arxiv.org/abs/2412.18354); [arXiv 2507.04494](https://arxiv.org/pdf/2507.04494)
- HOPE's CMS (memory updating at multiple frequencies) is explicitly motivated by brain-like multi-timescale consolidation. — [VentureBeat](https://venturebeat.com/ai/googles-nested-learning-paradigm-could-solve-ais-memory-and-continual)

### Inferences
- In 2027–2028, bio-inspired CL will matter mainly for edge, neuromorphic and robotics niches, and as conceptual input (consolidation and multi-timescale plasticity) to mainstream test-time-memory architectures. I found no momentum signals for forward-forward or pure predictive coding at scale.

### Gaps
- No sources were gathered on forward-forward CL, sleep-like consolidation papers from 2025–2026, or Liquid AI (LFM) and continual learning. Search budget ran out, so these remain unverified.

## 5. Are SSMs / recurrent models better for continual learning?

### Takeaway
They are not inherently better. SSMs need their own CL methods because standard tools such as orthogonal projection don't transfer cleanly to the recurrent, non-linear-discretized structure. As *in-context* memorizers, fixed-state SSMs (Mamba 2, Gated DeltaNet) scale worse with context than full attention or TTT-E2E, according to the TTT-E2E authors. Their real role is as the fast-memory component inside hybrids.

### Cited Findings
- Mamba-CL (De Cheng et al., arXiv 2411.15469) argues that orthogonality-constraint CL methods "are inapplicable to the Mamba architecture" because of recurrence and non-linear discretization. It proposes null-space projection for SSM parameters and reports SOTA on four class-incremental benchmarks. — [arXiv 2411.15469](https://arxiv.org/abs/2411.15469)
- Inf-SSM (Lee & Mahmoodi) regularizes infinite-horizon state evolution for exemplar-free CL and reports reduced forgetting on ImageNet-R and Caltech-256. Mamba-FSCIL handles few-shot class-incremental learning with input-dependent parameters. — [arXiv 2407.06136](https://arxiv.org/html/2407.06136v3); [search listing 2412.00776](https://arxiv.org/abs/2412.00776)
- TTT-E2E reports that Mamba 2 and Gated DeltaNet do not keep improving with longer context the way full attention and TTT-E2E do (3B scale). — [arXiv 2512.23675](https://arxiv.org/abs/2512.23675)
- Production LLMs use linear/SSM-style layers in 3:1 hybrids with softmax attention rather than pure recurrent stacks. — [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/)

### Inferences
- "SSM vs. Transformer for CL" is becoming a false dichotomy. The 2027–2028 design will likely be hybrids in which the recurrent or fast-weight state is the within-session memory, with some separate mechanism (sparse memory slots, adapters, experts) for cross-session persistence.

### Gaps
- No 2026 SSM-specific CL papers were found. Searches returned 2024–2025 work.

## 6. Momentum signals and explicit forecasts for 2027–2028

### Takeaway
The momentum is clearly with (a) the test-time-training / test-time-memory family and (b) sparse, addressable memory updates. Evidence: Google's NeurIPS 2025 paper plus a blog push, the Stanford/NVIDIA TTT-E2E work, JMLR publication of the unifying theory, production adoption of delta-rule hybrids, Meta's memory-layer-to-CL pipeline, and a dedicated NeurIPS 2026 workshop. Independent forecasters treat continual learning as a key bottleneck, with timelines of 2028–2030 for meaningful progress. None forecasts that a specific architecture wins.

### Cited Findings
- The NeurIPS 2026 workshop "Towards Test-Time Continual Learning Agents" (TTCL 2026) calls itself the first workshop centered on the test-time × continual × agentic intersection. It includes a challenge and explicitly questions the train/inference and memory/learning boundaries. — [NeurIPS 2026 workshop](https://neurips.cc/virtual/2026/workshop/137567)
- The survey "Continual Learning in Transition" (Hou, …, Liyuan Wang, …, Tat-Seng Chua; arXiv 2608.06216, Aug 2026) argues the field is shifting from parameter-centric methods toward "system-level adaptation" (external memory, skill libraries, protocols). It organizes CL by How (off-policy, on-policy, beyond-gradient), When (pre-training, post-training, inference-time) and Where (internal parameters vs. external structure). Test-time training is named as extending CL into inference. — [arXiv 2608.06216](https://arxiv.org/abs/2608.06216)
- Karpathy (Dwarkesh podcast, Oct 2025) called continual learning a major AGI bottleneck and put AGI about a decade away. — [KuCoin news summary](https://kucoin.com/news/flash/andrej-karpathy-predicts-10-years-for-llms-to-achieve-continual-learning); [Zvi](https://thezvi.substack.com/p/on-dwarkesh-patels-podcast-with-andrej)
- Dwarkesh Patel expects "a broken early version of continual learning" before human-like learning (Jun 2025). In Dec 2025 he predicted significant lab progress on CL by 2030. — [LessWrong](https://www.lesswrong.com/posts/YEwzhjFzt3zKctg2F/dwarkesh-patel-on-continual-learning); [Dwarkesh Dec 2025 (gwern mirror)](https://gwern.net/doc/www/www.dwarkesh.com/d63c790dcbcaaab52ce0153c295ab087693974a6.html)
- Zvi Mowshowitz is skeptical that CL is a distinct bottleneck and argues that sample efficiency and how models are used matter more. — [Zvi](https://thezvi.substack.com/p/on-dwarkesh-patels-podcast-with-andrej)
- Hype marker: popular coverage claims Nested Learning "solves catastrophic forgetting." The paper's evidence is LM perplexity, reasoning and long-context results, not standard multi-task CL benchmarks at scale. — [QUE.com](https://que.com/google-nested-learning-solves-catastrophic-forgetting-in-ai-models/) vs [arXiv 2512.24695](https://arxiv.org/pdf/2512.24695)

### Inferences
Ranked by evidence-weighted momentum, for 2027–2028:
1. **Hybrid models with richer test-time-learned memory layers** (Gated DeltaNet/KDA, moving toward Titans/ATLAS-style optimizers and TTT-E2E). Highest momentum: production plus theory plus multiple labs (Google, NVIDIA, Stanford, Qwen, Moonshot).
2. **Sparse addressable memory (memory layers, slot finetuning, MoE expert expansion)** for persistent knowledge updates. Strong mechanistic evidence, early.
3. **Multi-timescale / nested optimization (HOPE/CMS)** as an organizing paradigm. High visibility, thin independent evidence. It could become the dominant *vocabulary* even if HOPE itself does not scale.
4. **System-level CL** (external memory, skills), per the Aug 2026 survey. Likely to coexist with and compete against architectural CL. This is covered by other notes.
5. Bio-inspired and neuromorphic: niche.

The main open risk is that architectural test-time memory keeps being evaluated within a single context window. Whether it delivers *persistent* cross-session learning without forgetting is the key question for 2027–2028, and I found no benchmark that settles it.

### Gaps
- No quantitative citation or momentum data was gathered (e.g., Semantic Scholar counts for Titans and TTT).
- No explicit lab roadmap (Google, Meta, OpenAI, Anthropic) on architectural CL was found.
- ICLR/ICML 2026 workshops on the topic were not found in one query; there may be ones I missed.
