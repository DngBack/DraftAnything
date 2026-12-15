# Novelty check of Direction 5 (spurious-forgetting audit) and Direction 9 (sparse/memory-layer updates beyond facts), as of 14 Dec 2026

Method: arXiv abstracts via the export API, Semantic Scholar citation graphs of 2501.13453 (Zheng et al.) and 2510.15103 (Lin et al.), web search, and direct inspection of Hugging Face `config.json` files. "[unverified]" means I cited it from memory or from a search snippet and did not reopen the primary source in this session. Most 2026 items are arXiv preprints whose venue I have not confirmed.

## Direction 5: How much of reported LLM-CL forgetting is spurious, i.e. recoverable by cheap re-alignment?

### Takeaway
**Verdict: partially done. The phenomenon is established, and the mechanism is being worked out quickly (Oct–Nov 2026). The systematic audit is still open: nobody has re-ranked SOTA LLM-CL methods on TRACE-style generative benchmarks after subtracting forgetting that cheap re-alignment recovers, as a function of recovery budget.** The window is narrowing. Three late-2026 preprints cover adjacent pieces. One does head-probe recoverability, but only for class-incremental classification. One does a mechanistic account, but only for facts. One does post-hoc repair, but as a method rather than an audit.

### Cited Findings
**Founding and directly overlapping work (closest first)**
- **Zheng et al., "Spurious Forgetting in Continual Learning of Language Models", ICLR 2025, arXiv 2501.13453 (Jan 2025).** Defines task performance as alignment plus knowledge. It uses a synthetic Biography setup as the main testbed. Four real-world scenarios follow, one of them TRACE (8 tasks) on LLaMA-3-8B-Instruct; the others are safety alignment on LLaMA-2-7B-Chat, knowledge editing on ZsRE, and Concept-1K on Pythia-410M. Recovery protocol: fine-tune on half of Task-0 data for one epoch and test on the other half. Recovery stays near 100% early in Task 1 and is still about 96% at the end, while Task-0 accuracy falls to about 10–20%. Ten refusal examples trained for 10 epochs restore safety from about 0% to about 99%. They locate "undoing" of alignment in the bottom layers and embeddings, and propose Freeze. They compared EWC, LAMOL, Task Vector, Gradient Projection and replay only on the synthetic setup. They did **not** re-report SOTA after separating alignment loss, and used only a single, fairly generous recovery budget. — [arXiv HTML](https://arxiv.org/html/2501.13453), [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/a774503daed55eb53c634847ae071ec7-Paper-Conference.pdf)
- **Weiwei Wang (single author), "Real Time Detection and Quantitative Analysis of Spurious Forgetting in Continual Learning", arXiv 2512.20634 (2 Dec 2025), venue unknown.** Claims alignment is shallow, holding over only the first "≈3–5" output tokens. Proposes a 0–1 alignment-depth metric, real-time detection, recovery prediction and "deep alignment" training. It reports 86.2–90.6% accuracy at identifying forgetting type on Qwen2.5 3B–32B and +3.3–7.1% robustness. The figures conflict across versions: the abstract gives 86.2–90.6%, while a search snippet of the HTML gives 91.2–96.3%. Treat this paper as weak evidence, but note that it **already claims the "fix the first few tokens" angle**. — [arXiv abs](https://arxiv.org/abs/2512.20634), [HTML](https://arxiv.org/html/2512.20634)
- **Kim, Lee, Kim, Choi, "Revisiting Continual Learning in Language Models: A Three-Interface Diagnosis of Stability and Plasticity", arXiv 2611.30151 (23 Nov 2026).** This is the closest to an audit. It compares three readouts: the trained head, a new probe on the frozen backbone, and a classifier-free diagnostic. The trained head often shows severe forgetting while the probe shows near-complete recoverability. "Just LM-Head Tuning" recovers 96–99% of the gap to joint training for replay and distillation methods, but only about three-quarters for plain sequential FT. It calls for "reporting where forgetting is measured, not only how much". **Limitation that leaves room:** class-incremental classification on encoder and decoder backbones, not generative instruction-tuning benchmarks like TRACE. — [arXiv 2611.30151](https://arxiv.org/abs/2611.30151)
- **Palit, Draye, Zucchet, Jin, Schölkopf, "When Forgetting is not Catastrophic: On the Mechanics of Spurious Forgetting", arXiv 2610.08718 (6 Oct 2026).** Fact recall collapses and then recovers on its own while training continues on new facts, before eroding for good. Mechanism: a shared common-direction shift hides old facts, and normalization later withdraws it, while fact-specific changes cause real erosion. Removing a single direction from each weight update restores old facts in a pretrained LM. This is mechanism on fact learning, not an audit of CL benchmarks or methods. — [arXiv 2610.08718](https://arxiv.org/abs/2610.08718)
- **Luo, Lee, Saxe, Sclocchi, "Two Timescales of Forgetting in Fine-tuning of Language Models: Fast Behavioral Suppression and Slow Representational Drift", arXiv 2611.33302 (24 Nov 2026).** Uses a controlled grammar (RHM) plus one natural-language setup. Generation of deleted rules changes fast while the representations stay intact; the representations are forgotten later through slow drift. **Implication: recoverability is time- and length-dependent, so an audit must report it along the training trajectory, not only at the end.** — [arXiv 2611.33302](https://arxiv.org/abs/2611.33302)
- **Tang et al., "HyperRepair: Recovering Forgotten General Capabilities of Fine-Tuned Language Models", arXiv 2610.41147 (30 Oct 2026).** A hypernetwork generates a repair side-net. It recovers 93.4% of the base model's general score while keeping 99.5% of domain score, across 2 families, 12 LoRA datasets and 15 benchmarks. This shows that general-capability forgetting is largely repairable post hoc, but it is a method rather than an audit of CL SOTA. — [arXiv 2610.41147](https://arxiv.org/abs/2610.41147)
- **Shi, Kou, Zhou, "InstructReplay", arXiv 2611.32918 (24 Nov 2026).** Fact fine-tuning lowers instruction-following, reasoning and coding by about 35 points on average, and the losses "track a collapse in answer length": responses at least halve. Replaying the model's own answers cuts the decline from 28.1 to 2.4 points. **This is a confound and a strong mandatory baseline: much "forgetting" is format and length drift.** — [arXiv 2611.32918](https://arxiv.org/abs/2611.32918)
- **Sun et al., "Talking to Yourself: Defying Forgetting in LLMs" (SA-SFT), arXiv 2602.20162 (Jan 2026).** Self-generated dialogues mixed into SFT give the best result in 40 of 50 scenarios. The theory attributes forgetting partly to "style-induced parameter drift". — [arXiv 2602.20162](https://arxiv.org/abs/2602.20162)
- **Han, Song, Park, "A Deafening Silence: Catastrophic Forgetting Lives in the Output Embeddings of Tokens the Data Never Speaks", arXiv 2610.09835 (7 Oct 2026).** Forgetting concentrates in output embeddings of tokens absent from the new corpus, across 160M–12B. Raising Adam epsilon on the output projection removes 39.4–67.9% of forgetting. **Counter-evidence for cheap post-hoc recovery:** "post-hoc editing of the drifted rows recovers under 5% of forgetting". — [arXiv 2610.09835](https://arxiv.org/abs/2610.09835)
- **O'Neill (Baseten), "Can a Language Model Learn Facts Continually in Its Weights?", arXiv 2607.11020 (Jul 2026), with a NeurIPS 2026 listing.** Facts can be "behaviourally forgotten without being erased". After 20 sequential writes, retention is 1% with repeated statements and 46% with varied examples. — [arXiv](https://arxiv.org/pdf/2607.11020), [NeurIPS listing](https://neurips.cc/virtual/2026/170538)
- **Kallel et al., "A Spectral Perspective on Catastrophic Forgetting", arXiv 2611.38717 (28 Nov 2026).** Undoing spectral-edge weight changes partly restores earlier tasks. — [arXiv 2611.38717](https://arxiv.org/abs/2611.38717)
- **Peng et al., "Stability Does Not Mirror Plasticity", arXiv 2611.23427 (17 Nov 2026).** Module-level reset-and-recovery experiments. — [arXiv 2611.23427](https://arxiv.org/abs/2611.23427)

**Older antecedents a reviewer will cite as "known"**
- **Kotha, Springer, Raghunathan, "Understanding Catastrophic Forgetting in Language Models via Implicit Inference", ICLR 2024, arXiv 2309.10105.** Fine-tuning shifts implicit task inference rather than erasing capability. "Conjugate prompting" (translating the prompt) recovers ICL ability, and also safety-suppressed behavior, across 5 models and 4 languages. **This is prompt-based recovery of forgotten capability, published in 2023.** — [arXiv 2309.10105](https://arxiv.org/abs/2309.10105)
- **SEFE, "Superficial and Essential Forgetting Eliminator for Multimodal Continual Instruction Tuning", ICML 2025, arXiv 2505.02486.** Splits forgetting into superficial (response format) and essential (knowledge), and explicitly contrasts this with Zheng's spurious forgetting, which assumes recoverability. — [arXiv 2505.02486](https://arxiv.org/pdf/2505.02486)
- **Luo et al. 2023, "An Empirical Study of Catastrophic Forgetting in LLMs During Continual Fine-tuning", arXiv 2308.08747.** A 2025 paper reports that fine-tuning hits instruction-following hard while knowledge loss is milder. — [search result listing](https://www.alphaxiv.org/abs/2308.08747) [snippet-level only]
- **"Unlearning Isn't Deletion", arXiv 2505.16831 (May 2025).** Shows the same recoverability debate in unlearning. A related paper notes that light-fine-tuning recovery "produc[es] a new model rather than probing the same" one, which is the key budget and confound objection. — [arXiv 2509.24675](https://arxiv.org/html/2509.24675)
- [unverified, from memory] Qi et al., "Safety Alignment Should Be Made More Than Just a Few Tokens Deep", ICLR 2025, arXiv 2406.05946.
- [unverified, from memory] Lin et al., URIAL / "The Unlocking Spell on Base LLMs", ICLR 2024, arXiv 2312.01552 (superficial alignment).
- [unverified, from memory] Davari et al., "Probing Representation Forgetting in Supervised and Unsupervised Continual Learning", CVPR 2022 (vision linear-probe recovery).
- [unverified, from memory] Jiang et al., function-vector analysis of forgetting, ICLR 2025; a search snippet says forgetting "primarily stems from biases in function activation rather than overwriting". — [ICLR 2025 proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/74fc5575632191d96881d8015f79dde3-Paper-Conference.pdf)

**TRACE ecosystem (benchmarks a re-audit would target)**
- TRACE: arXiv 2310.06762 (Oct 2023). It has 8 tasks with 5k train and 500 test each, and reports OP and BWT plus general, instruction-following and safety drift. — [arXiv](https://arxiv.org/abs/2310.06762), [2605.25525](https://arxiv.org/pdf/2605.25525)
- 2026 methods still reporting raw TRACE OP/BWT, which an audit could re-rank:
  - Attribution-Guided CL, 2605.05285 — [arXiv](https://arxiv.org/html/2605.05285v2)
  - On-Policy Replay, 2605.29495 — [arXiv](https://arxiv.org/pdf/2605.29495)
  - SAE-FD, 2605.25525 — [arXiv](https://arxiv.org/pdf/2605.25525)
  - Stability-monitoring analysis, 2606.27634 — [arXiv](https://arxiv.org/html/2606.27634v1)
- Survey "Continual Learning in Transition", arXiv 2608.06216 (Aug 2026), cites spurious forgetting. I could not read the body because the PDF did not extract. — [arXiv](https://arxiv.org/pdf/2608.06216)

### Inferences
- **What remains (the precise gap):**
  1. On generative TRACE-style sequences (and ideally a 2026 benchmark too), measure for each published method a **recoverability curve** R(b), where b is the recovery budget. The budget ladder runs from zero parameters (few-shot or format prompt, forced first-k tokens), to head-only or LN-only tuning, to k-example SFT.
  2. Report "knowledge-adjusted BWT" and check whether method rankings change.
  3. Do this along the trajectory, given the two-timescale finding.

  Kim et al. 2611.30151 did the head-probe version, but only for classification. Zheng did a single-budget retrain on one TRACE model. Wang 2512.20634 claims detection, not a re-ranking.
- **Main risk:** a reviewer says "this is Zheng + Kim et al. applied to TRACE". **Novelty must come from:**
  - the budget-dependent ranking flip, which is falsifiable: if rankings do not change, the result is still informative but less exciting;
  - controls that separate alignment from knowledge, namely a matched recovery applied to the never-trained-on-task base model (a "learning, not recovery" control) and a held-out-split recovery;
  - the format and length confound (InstructReplay, SEFE).
- **Hard reviewer questions:**
  - (i) Does recovery fine-tuning re-teach rather than recover? You need the base-model-plus-same-budget control and held-out recovery splits, as Zheng did. Otherwise "recoverable" is meaningless.
  - (ii) Recoverability is monotone in budget, so any fraction can be obtained. Report the whole curve and an area-under-curve, not one number.
  - (iii) Is the "first tokens" fix just exploiting TRACE's metric? Several TRACE tasks are scored by exact match or format, so forcing the format can inflate recovery without any knowledge.
  - (iv) Does the conclusion hold for safety and instruction-following, or only for task accuracy?
  - (v) Mandatory baselines:
    - replay and InstructReplay or self-generated replay;
    - Freeze (Zheng);
    - O-LoRA-type methods and model merging;
    - head-only tuning (JLT);
    - few-shot prompting of the forgotten task;
    - conjugate prompting.
  - (vi) Does it scale? Wang claims 3–32B, and Han et al. find model-size dependence.
  - (vii) Falsification: pre-register that if knowledge-adjusted BWT preserves the ranking (Kendall τ > 0.8), spurious forgetting is irrelevant for method comparison.
- **Feasibility and fit:** very feasible at 0.5–8B. TRACE is small (8×5k), and LoRA or full SFT on 7–8B over 8 tasks takes a few GPU-days per method. Recovery probes are cheap. It is a good fit for ACL/EMNLP as an evaluation and analysis paper. **Time pressure is high:** at least five closely related preprints appeared in Oct–Nov 2026, so a submission targeting ARR Feb 2027 is realistic. Waiting until mid-2027 risks being scooped.

### Gaps
- I did not read the full text of 2611.30151, 2610.08718 or 2512.20634. I cannot rule out that one of them contains a TRACE re-ranking in an appendix.
- I did not search OpenReview ICLR 2027 submissions directly. Anonymous submissions on this topic may exist.
- Citations of Zheng et al. came from Semantic Scholar, which may lag recent arXiv papers by weeks.

## Direction 9: Do sparse memory-layer updates (SMF) work beyond facts, for skills, reasoning and larger models?

### Takeaway
**Verdict: partially done, mostly open on the core question.** Every SMF paper so far is about facts or knowledge (Lin 1.3B; two student follow-ups on Qwen2.5-0.5B). Neighboring work tests sparse updates on skills (attention-head partitioning for RL, Oct 2026) and memory-table updates on multi-task chains (Hao Wu, Oct 2026). **Big change in 2026: open-weight models with native hashed N-gram "Engram" memory now exist** (DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Hy4-flash). The smallest is 35B-total / 3B-active MoE. **No official dense memory-layer model at ≤8B exists**, so an academic lab must either retrofit memory layers or work with a 35B-A3B MoE.

### Cited Findings
**SMF line**
- **Lin et al. (FAIR/Berkeley), "Continual Learning via Sparse Memory Finetuning", arXiv 2510.15103 (Oct 2025).**
  - Setup: a 1.3B model with layer 12 of 22 replaced by a memory lookup (1M slots, k=32, 4 heads, value dim 1024). It updates the top-t slots, ranked by TF-IDF against DCLM background batches.
  - Result: NaturalQuestions F1 drops 89% after full FT, 71% with LoRA and 11% with SMF.
  - Tasks: TriviaQA facts and SimpleQA document QA. **There is no skill or reasoning training; GSM8K appears only as held-out NLL.**
  - **Optimizer confound:** SMF used SGD while the baselines used AdamW, which the authors flag.
  - They call for larger models and more complex tasks. — [arXiv](https://arxiv.org/abs/2510.15103), [HTML](https://arxiv.org/html/2510.15103)
- **Goyal, Kanchi, Shah, Gupta, "Improving Sparse Memory Finetuning", arXiv 2604.05248 (6 Apr 2026), preprint.** Retrofits Qwen-2.5-0.5B with memory modules and adds KL-divergence ("surprise") slot selection, on consumer hardware. The abstract covers factual knowledge only. A search snippet claims full FT "exhibits limited learning and severe degradation on reasoning tasks such as GSM8K" while SMF does not [snippet-level, unverified]. — [arXiv](https://arxiv.org/abs/2604.05248)
- **Gupta, Shah, Goyal, Kanchi, "Sparse Memory Finetuning as a Low-Forgetting Alternative to LoRA and Full Finetuning", arXiv 2605.03229 (May 2026; v2 Jun 2026).** Qwen-2.5-0.5B-Instruct on MedMCQA: +2.5 pp, with WikiText PPL and TriviaQA within about 1 point of base. LoRA and full FT gain more but drift. KL vs TF-IDF selection trade off differently. Domain knowledge only, 0.5B only. — [arXiv](https://arxiv.org/abs/2605.03229)

**Memory-table and N-gram continual updates (the closest to "beyond facts")**
- **Hao Wu, "Representation Drift in Continual Learning: LoRA versus N-gram Memory", arXiv 2610.14921 (10 Oct 2026).**
  - Setup: a 48-layer MoE with a native pretrained N-gram memory, matching Qwen3.8-Flash-Next's config. It trains a **seven-task chain** under three regimes: updating only the N-gram table, a shared LoRA, and a merged LoRA per task.
  - Generic drift: table-only updates drift 26%/15% on math/code inputs, versus 64%/35% (merged LoRA) and 97%/39% (shared LoRA). Table drift does not accumulate over tasks.
  - **The cost:** "N-gram memory acquires new tasks more weakly and its stored tasks interfere with one another, losing as much old-task NLL as shared LoRA."
  - Also replicated on Llama-3-8B (ρ = 0.71).
  - This is the most direct prior evidence on non-fact tasks, and it is a weak-plasticity result. — [arXiv](https://arxiv.org/abs/2610.14921)
- **Hao Wu, "Delta N-gram: Forward-Only Continual Writing into a Language Model's Native N-gram Memory", arXiv 2610.31125 (22 Oct 2026).**
  - Uses a frozen table plus a sparse delta patch written by a 4.1M-parameter writer.
  - Results: 16/16 facts retained after a second write versus 2–4/16 for gradient writes. Over 35k writes on the seven-task chain, later-task accuracy changes by only −0.26/−0.52 pp versus −7.29 pp for gradient writes.
  - However, "Acquisition is negative", and "format rows read by every example grow to 4–12× their pretrained norm".
  - HF repo bound to Qwen3-0.6B. — [arXiv](https://arxiv.org/abs/2610.31125), [HF](https://huggingface.co/haowu11/Delta-Ngram)
- **Chu, Pai, Ma, "Nested Sparsity for Scalable Pretraining and Continual Learning" (Nestor), arXiv 2610.31818 (22 Oct 2026).** Sparse attention-side conditional computation nested with MoE. It adapts to new domains and longer contexts while forgetting less than MoE, persisting with scale. Code and checkpoints are released. This is continual *pretraining* (domains), not skills. — [arXiv](https://arxiv.org/abs/2610.31818)
- **Galliamov, Choenni, Titov, "Knowledge Offloading (KOFF)", arXiv 2605.29075 (May 2026).** 12–20% of capacity moves into LoRA or learned-KV memory modules in Llama/Qwen 3–14B. This is decomposition, not CL. — [arXiv](https://arxiv.org/abs/2605.29075)
- **Lngram, arXiv 2605.24869 (May 2026).** Latent-space N-gram memory that can be "added post hoc to pretrained models" for domain-knowledge injection. Code is public. — [arXiv](https://arxiv.org/abs/2605.24869)
- **NGM, arXiv 2605.16893 (May 2026).** Training-free N-gram memory on Qwen3 0.6–8B and Llama-3.2 1–3B. — [arXiv](https://arxiv.org/abs/2605.16893)
- **Survey "Towards In-Parameter Memory Augmentation for LLMs", arXiv 2610.08630 (Oct 2026).** Lists interference as an open direction. — [arXiv](https://arxiv.org/abs/2610.08630)

**Sparse updates on skills, not memory layers (a reviewer will cite these as overlapping)**
- **Shi, Yang, Wang, Zhu, Fazel, "Ranking and Partitioning of Attention Heads for Sparse and Continual RL Fine-tuning", arXiv 2610.21336 (Oct 2026).** Ranks heads by gradient norm and partitions them across tasks (math, instruction-following, code). It often matches dense baselines and head partitioning improves retention. **This already shows sparse continual updates working for skills, though via attention heads rather than memory slots.** — [arXiv](https://arxiv.org/abs/2610.21336)
- **Peng et al., arXiv 2611.23427 (Nov 2026).** Double dissociation: **MLPs are most plastic for declarative memorization, while QK and VO are most plastic for procedural tasks.** Updating MLPs while learning a new procedure retains less declarative memory. This is mechanistic grounds for predicting that FFN-replacing memory layers suit facts but **not** skills. — [arXiv](https://arxiv.org/abs/2611.23427)
- [unverified, from memory, not reopened] SIFT (Song et al., arXiv 2312.11875); LoTA / Lottery Ticket Adaptation (Panda et al., arXiv 2406.16797); S2FT (Yang et al., NeurIPS 2024, arXiv 2412.06289). These are sparse-FT baselines that target skills and multi-task interference.

**Availability of memory-layer models (checked 14 Dec 2026 via HF `config.json`)**
- **Meta "Memory Layers at Scale"** (Berges et al., ICML 2025 / PMLR v267, arXiv 2412.09764): up to 128B memory parameters, 1T tokens, comparisons up to 8B base. Training code is released (reportedly CC BY-NC). **I found no released pretrained memory-layer checkpoints**, and an HF search for "memory-layer" or "product-key" returned no such LLMs. — [arXiv](https://arxiv.org/abs/2412.09764), [PMLR](https://proceedings.mlr.press/v267/berges25a.html), [The Batch](https://www.deeplearning.ai/the-batch/meta-researchers-build-llama-style-models-that-recall-details-without-needing-more-computing-resources)
- **DeepSeek Engram**, "Conditional Memory via Scalable Lookup", arXiv 2601.07372 (Jan 2026): hashed N-gram embedding memory with O(1) lookup. The 27B Engram model beats an iso-parameter MoE. — [arXiv](https://arxiv.org/html/2601.07372v1), [GitHub](https://github.com/deepseek-ai/Engram)
- **Open-weight models with Engram/N-gram memory confirmed from config files:**
  - `deepseek-ai/DeepSeek-V4.1-Flash` (Oct 2026): `engram_layer_ids=[1,14]`, about 384M-row tables, 40 layers. — [HF config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/config.json)
  - `Qwen/Qwen3.8-Flash-Next` (Nov 2026): `ngram_size=3`, `ngram_vocab_size_base=20M`, 48 layers, 512 experts. — [HF config](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main/config.json)
  - `Qwen/Qwen4-35B-A3B` (8 Dec 2026): `ngram_size=3`, `ngram_vocab_size_base=10M`, 40 layers, 256 experts with 8 active. — [HF config](https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/config.json)
  - `tencent/Hy4-flash-base` (Dec 2026): `engram_layer_ids=[2,12,22,32]`. — [HF config](https://huggingface.co/tencent/Hy4-flash-base/resolve/main/config.json)
  - `Qwen/Qwen3.8-27B` (dense) has no N-gram fields in its config.
  - The only Qwen4 release is 35B-A3B. There is no official ≤8B model with native memory; the HF listing I checked showed only community hobby builds such as a 0.6B Engram GGUF.
- Hy-Memory (Tencent) is an agent-memory system, not an in-network memory layer. — [GitHub](https://github.com/Tencent-Hunyuan/Hy-Memory)

### Inferences
- **What remains (the precise gap):** no paper has trained **skills or reasoning** (math CoT, code, tool-use formats, instruction styles) into memory slots and compared against sparse-FT baselines (head partitioning, S2FT/LoTA, LoRA) at matched learning. Nor has anyone **scaled SMF beyond 1.3B**, or tested **SMF-style TF-IDF/KL slot selection on the new production Engram tables** (Qwen4-35B-A3B, DeepSeek-V4.1-Flash).
- **Strong prior evidence predicts a negative or nuanced answer.** Wu 2610.14921/2610.31125 finds weak acquisition and intra-memory interference. Peng 2611.23427 finds procedural skills live in attention, not MLPs. Engram keys are surface N-grams, so they cannot address abstract procedures. A well-controlled paper showing "memory-slot updates are a fact store, not a skill store, and here is the boundary" is a publishable analysis result. It is also falsifiable: SMF matching LoRA on GSM8K/code gains with less forgetting would refute it.
- **Hard reviewer questions:**
  - (i) Retrofit confound: a memory layer bolted onto Qwen-0.5B and briefly trained is not a pretrained memory model, so are you testing SMF or a bad retrofit?
  - (ii) Optimizer confound (SGD vs AdamW), inherited from Lin et al. Han 2610.09835 shows Adam's second moment matters for forgetting.
  - (iii) Matched learning: compare forgetting at equal target-task gain (Pareto curves), not at fixed steps. SMF learns less (+2.5 pp on MedMCQA vs larger LoRA gains), which trivially means less forgetting.
  - (iv) Do the "format rows" read by every example absorb the update? Wu finds format rows grow 4–12×, so skill "learning" might just be format learning, which links back to Direction 5.
  - (v) Mandatory baselines:
    - LoRA and full FT with replay;
    - head-ranking/partitioning (2610.21336);
    - S2FT, LoTA, SIFT;
    - InstructReplay or self-distillation;
    - the same memory with random slots (Lin's ablation);
    - KL vs TF-IDF selection.
  - (vi) Does the result transfer to MoE plus Engram at 35B-A3B?
- **Feasibility and fit:**
  - The retrofit route (Qwen 0.5–4B plus memory layer, with Meta's or Lngram's code) is feasible on 1–4 GPUs, but it carries confound (i).
  - The native route (Qwen4-35B-A3B) needs about 70 GB in bf16 for weights. The 10M-row N-gram table plus expert weights make full-model FT heavy, but **table-only updates are cheap** in gradients and optimizer state. One or two 80 GB GPUs are plausible for inference plus table updates [my estimate, not verified].
  - DeepSeek-V4.1-Flash and Qwen3.8-Flash-Next are larger and probably out of reach.
  - Fit: ACL/EMNLP is acceptable if framed around language skills (instruction formats, multilingual, tool-call grammar). Venue fit is weaker than for Direction 5, because it is more of an ML-architecture question, so ICLR/NeurIPS/CoLLAs fit better.
  - Scoop risk: moderate. Hao Wu is publishing rapidly on exactly the native-N-gram CL thread (two papers in Oct 2026), and the student group behind 2604.05248/2605.03229 is iterating on SMF.

### Gaps
- I did not confirm the parameter counts or licenses of the Engram-enabled models (Qwen4-35B-A3B, DeepSeek-V4.1-Flash, Hy4-flash), nor whether HF `transformers` supports fine-tuning their N-gram tables.
- I did not verify the 2604.05248 GSM8K claim against the PDF.
- I did not verify whether Meta released any memory-layer weights (for example, in the `facebookresearch/memory` repo). Searches found none.
- Hao Wu's "seven-task chain" composition (which tasks are skills vs facts) was not read in full.
