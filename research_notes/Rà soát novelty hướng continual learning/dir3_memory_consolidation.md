# Direction 3: When does consolidating memory into weights beat in-context learning? (novelty check, as of 2026-12-14)

Scope note: Sources marked **[opened]** were read at the arXiv abstract page (or Zenodo record) in this session. None of the full texts were read, so numbers come from abstracts. Sources marked **[recalled, not reopened]** are cited from memory with their arXiv IDs and should be re-checked before citing. One claim found only inside another paper's snippet ("Fallah et al. 2026") could not be traced, and it is listed under Gaps.

## Q1. What closest prior work exists, and is the direction novel?

### Takeaway
The direction is **partially done** and has become crowded fast in June–Nov 2026. At least six 2026 papers directly study when, what and how to consolidate agent experience into weights versus keeping it in context. One Apple paper (Nov 2026) runs the exact ICL vs weights vs both comparison on agent benchmarks with a 9B model. What remains open: a **controlled regime map** (horizon × context budget × drift × recurrence) under **matched compute and latency**, plus a **learned** (not heuristic) consolidation policy that includes **invalidating stale consolidated knowledge** under drift.

### Cited Findings

**A. Direct head-to-head comparisons: context vs weights for agents (closest)**
- **Mirtaheri, Armandpour, Alizadeh, Mirzadeh, Shojaee, Lotfi, Harrison, Farajtabar, "Where Should LLM Agents Adapt at Test Time? In Context, in Weights, or Both"** (arXiv 2611.19700, 15 Nov 2026, Apple authors). [opened]
  - Setup: Qwen3.5-9B on 109 tasks from SWE-bench Verified, AppWorld, ScienceWorld and BIRD-Critic-SQLite, with 5 task orders per environment. It compares 14 adaptation mechanisms (ICL policies, GRPO, SDPO self-distillation, and combinations) against a stateless baseline. Each task is evaluated before the agent adapts to it.
  - Findings: ICL gives the largest standalone gain (28.8% to 49.4% mean success). ICL plus GRPO is best (51.6%). GRPO helps under every ICL policy, while SDPO is mixed. ICL makes agents skip inspection and verification, and GRPO restores those behaviors.
  - What it does not cover: the abstract describes no compute or latency matching, no context-budget sweep, no drift regime and no learned policy for when to update.
  - Closeness: **very high**. It is the main paper to position against. — [arXiv 2611.19700](https://arxiv.org/abs/2611.19700)
- **Singh & Mittal, "When Should Experience Become Parameters? Selection, Not Volume, Governs Online Experience Consolidation in LLM"** (Zenodo 21175566, 3 Jul 2026, non-arXiv preprint, not peer reviewed). [opened]
  - Setup: Qwen3-8B, Llama-3.1-8B, Gemma-3-4B and Mistral-7B on AgentDojo, ALFWorld and ScienceWorld. Successful trajectories are written into weights via low-rank updates, with 5 seeds and bootstrap CIs.
  - Findings:
    - In-context retrieval helps the strongest model (+0.178 on Qwen/ALFWorld) but hurts the weakest (−0.030 on Mistral).
    - Parametric adaptation helps only in narrow regimes, and on Qwen/AgentDojo it hurts through in-domain interference.
    - A recurrence-gated write beats a novelty-gated write (+0.024).
    - Ungated writing gives about 3× more negative cross-domain transfer (−0.047 vs −0.017), so selection matters more than volume.
  - The gates are hand-designed, not learned.
  - Closeness: **very high**. It is the same title question at the same model scale. — [Zenodo 21175566](https://zenodo.org/records/21175566)
- **Han, "Memory Depth, Not Memory Access: Selective Parametric Consolidation for Long-Running Language Agents"** (arXiv 2606.26806, 25 Jun 2026, single author). [opened]
  - Method: EVAF, a surprise- and valence-gated LoRA consolidation mechanism.
  - Setup: GPT-2 and TinyLlama, plus Mistral-7B in controls, on the author's own "loop-drift" protocol (working context unloaded while the retrieval index stays intact) and on Memora event streams.
  - Findings: RAG wins shallow fact recall (0.956–0.973). EVAF wins goal persistence and post-unload recovery (0.812–0.904) with only 2–3 parametric writes per 200 events.
  - The author lists stale-memory invalidation as unresolved. Models are small and the protocol is self-designed. — [arXiv 2606.26806](https://arxiv.org/abs/2606.26806)
- **Fang et al. (Amazon), "Route to Remember: Adaptive Memory Selection for LLM Agents"** (arXiv 2611.05636, 3 Nov 2026, NeurIPS 2026 Workshop PALM). [opened]
  - Method: on-policy self-distillation (OPSD) trains a context-free student from the same model conditioned on the user's memory. A verify-then-regenerate router then sends each query to either weight memory or text memory.
  - Findings: on HaluMem, OPSD matches or beats full-context prompting and retrieval while reading fewer tokens per query. Per the search snippet, the paper also reports that naive weights-as-memory underperforms once context is removed.
  - Its design principle is to put recurring or shared knowledge in weights and keep recent or absent knowledge in text. The router is per query, so there is no learned policy for what to consolidate. — [arXiv 2611.05636](https://arxiv.org/abs/2611.05636)

**B. Methods that distill agent experience into weights (self-evolving / self-consolidating)**
- **Yu, Zhu, Xie, Shao, "Self-Consolidation for Self-Evolving Agents"** (arXiv 2602.01966, 2 Feb 2026). [opened] Contrastive reflection over successes and failures, plus distillation of textual experience into "compact learnable parameters." It motivates this by context-window exhaustion and retrieval noise. The abstract gives no benchmark names or trigger. — [arXiv 2602.01966](https://arxiv.org/abs/2602.01966)
- **Gao et al., "Experience Funnel: A State-Policy Alternating Loop for Self-Evolving Agents"** (arXiv 2609.08919, 8 Sep 2026). [opened] It alternates between a textual state and the parametric policy, consolidating only state-enabled behaviors that stay useful across state revisions ("transition-aware distillation"). It reports beating state-only and policy-internalization baselines. The selection criterion is a stability heuristic, not a learned trigger. — [arXiv 2609.08919](https://arxiv.org/abs/2609.08919)
- **"PEAM: Parametric Embodied Agent Memory through Contrastive Internalization of Experience in Minecraft"** (arXiv 2605.27762, 2026). [search snippet only] Per the snippet, it scores candidate experiences on cost, stability, redundancy and interference, and triggers consolidation from failure statistics rather than a hand-tuned schedule. This is the nearest thing to a principled "when" rule, but it is embodied and Minecraft-specific. — [arXiv 2605.27762](https://arxiv.org/pdf/2605.27762)
- **"Seed: Self-Evolving On-Policy Distillation for Agentic RL"** (arXiv 2607.14777, Jul 2026). [search snippet only] The policy extracts hindsight skills and internalizes them through on-policy distillation. It cites uncertainty-aware self-distillation as a filter for what to internalize. — [arXiv 2607.14777](https://arxiv.org/html/2607.14777v1)
- **Froger, Bettini, …, Scialom (Meta), "No Reset: Evaluating and Training Persistent Agents on Task Sequences"** (arXiv 2611.41417, 30 Nov 2026). [opened]
  - Setup: sequential GAIA2 and SWE-Bench Pro with up to 40 tasks per persistent session.
  - Findings: DeepSeek v4 Pro loses 5.9 points in sequence, and agents carry unverified assumptions forward. Sequential RL in weights narrows the gap; out of domain on SWE-Bench Pro, the remaining gap is 6.0 points vs 21.9 for single-task RL.
  - Relevance: it trains the skill of managing context, rather than consolidating content into weights. — [arXiv 2611.41417](https://arxiv.org/abs/2611.41417)
- **Test-time offline RL on goal-related experience** (arXiv 2507.18809, 2025). [snippet only] It explicitly says the question of *when* to fine-tune remains open and uses a fixed receding-horizon schedule. — [arXiv 2507.18809](https://arxiv.org/pdf/2507.18809)
- [recalled, not reopened] Related background for the parent report's list:
  - SEAL, self-adapting LMs that generate their own finetuning data (Zweiger et al., arXiv 2506.10943, 2025).
  - Sparse memory finetuning (Lin et al., arXiv 2510.15103, Oct 2025): fact learning with less forgetting.
  - Titans (arXiv 2501.00663) and Nested Learning/Hope (Google, NeurIPS 2025): architectural test-time memorization.
  - Context distillation (Snell et al., arXiv 2209.15189, 2022).

**C. Position and framing papers (which make the question "hot" but leave it unanswered)**
- **"Position: Modular Memory is the Key to Continual Learning Agents"** (arXiv 2603.01761, Mar 2026). [snippet only] It proposes a pipeline from working memory to long-term memory to gradual consolidation into parameters, with no experiments shown in the snippet. — [arXiv 2603.01761](https://arxiv.org/pdf/2603.01761)
- **Xu, Dai, Zhang, "Contextual Agentic Memory is a Memo, Not True Memory"** (arXiv 2604.27707, Apr 2026, v2 Aug 2026). [opened] It argues that retrieval is "lookup," not memory, and claims a generalization ceiling on compositionally novel tasks plus vulnerability to memory poisoning. Drawing on CLS theory, it says agents implement only the fast hippocampal half. No experiments are given in the abstract. — [arXiv 2604.27707](https://arxiv.org/abs/2604.27707)
- **Li et al. (28 authors), "Memory-Centric Continual Learning for AI Agents"** (arXiv 2610.29357, 21 Oct 2026). [opened] A taxonomy (substrates/assets/policies) with a two-loop lifecycle, an evaluation protocol (retention under interference, adaptation to change, transfer) and a memory-scaling framework across parametric and non-parametric memory. The abstract reports no experiments. — [arXiv 2610.29357](https://arxiv.org/abs/2610.29357)
- A 2026 agent-memory survey says most systems rely on explicit prompting or heuristic triggers for memory operations, per the search snippet. — [arXiv 2603.07670](https://arxiv.org/pdf/2603.07670)

**D. Knowledge injection: fine-tuning (FT) vs RAG (non-agent, fact-level)**
- **Ovadia et al. 2023**, "Fine-Tuning or Retrieval?" (arXiv 2312.05934): RAG beats unsupervised fine-tuning, and paraphrase diversity helps fine-tuning. — [arXiv 2312.05934](https://arxiv.org/pdf/2312.05934)
- **Yang et al., Jan 2026** (arXiv 2601.07054), on multi-hop QA over temporally novel knowledge with 7B models: continual pretraining gives small gains, SFT scores highest, and retrieval is still needed for compositional knowledge. — [arXiv 2601.07054](https://arxiv.org/abs/2601.07054v1)
- **Abonizio et al., Aug 2025** (arXiv 2508.06178), low-resource injection: plain next-token training on documents has limited effect, and RAG degrades control tasks more than parametric methods. — [arXiv 2508.06178](https://arxiv.org/html/2508.06178v1)
- **Back et al., "Understanding LoRA as Knowledge Memory"** (arXiv 2603.01097, ICML 2026 poster): LoRA memory is "rarely a standalone solution" but complements RAG and ICL, and it can fail catastrophically in some settings. — [ICML 2026](https://icml.cc/virtual/2026/poster/66786); [arXiv 2603.01097](https://arxiv.org/abs/2603.01097v1)
- **"How LoRA Remembers?"** (arXiv 2605.30260, May 2026): a power law linking loss to effective parameters and sequence length, and low loss does not imply memorization. — [arXiv 2605.30260](https://arxiv.org/abs/2605.30260)
- **RING, Retrieval-Internalized Generation for continual large-scale injection** (arXiv 2608.01630, 2026): in its table, RAG with a Qwen3-8B embedder beats full and LoRA tuning and KBLaM. — [arXiv 2608.01630](https://arxiv.org/pdf/2608.01630)

### Inferences
- **Novelty verdict: partially done.** The question "when does weights beat context for agents" is now explicitly posed and partly answered:
  - 2611.19700 finds ICL dominant, with weights only additive.
  - Singh & Mittal find FT useful only in narrow regimes, with selection mattering.
  - EVAF finds weights win on goal persistence once context is unloaded.
  - Route to Remember finds weights match text memory at lower token cost for recurring knowledge.
  - A paper whose headline is simply "we compare ICL vs FT vs memory on agent tasks" would be scooped.
- **Precise remaining gap:**
  1. No study sweeps **context budget × horizon length × drift rate × recurrence** systematically with **compute- and latency-matched accounting**, counting training FLOPs amortized over future queries against per-query prefill tokens. 2611.19700 does no budget matching per its abstract. Route to Remember reports only tokens per query.
  2. Every existing consolidation gate is **heuristic**: surprise/valence, recurrence vs novelty, stability across revisions, failure statistics. I found **no learned consolidation controller** trained with a reward such as future gain minus compute cost minus forgetting.
  3. **Drift and invalidation**: nobody tests what happens when consolidated knowledge goes stale. EVAF names it as unresolved, and none of the papers opened here studies unlearning or overwrite of consolidated agent experience. This connects to Direction 4 (revision) in the parent report.
  4. **Behavior vs facts split**: EVAF and Route to Remember hint that weights win for procedural or goal knowledge while RAG wins for facts. Nobody has tested this as a pre-registered hypothesis across agent benchmarks.
- The strongest defensible framing is an **empirical "regime map" plus a simple learned or bandit consolidation policy**, not "consolidation beats ICL." That claim is already contradicted at 9B by 2611.19700.

### Gaps
- "Fallah et al. (2026), weight updates outperform ICL on adversarial instruction following" is cited inside 2611.19700 per a search snippet. I could not locate it, so it is unverified.
- Full texts of 2611.19700, 2606.26806 and 2602.01966 were not read. Their compute accounting, exact trigger rules and benchmarks for 2602.01966 are unknown.
- PEAM (2605.27762), Seed (2607.14777) and Modular Memory (2603.01761) are known only from snippets.
- I did not check OpenReview for ICLR 2027 submissions (deadline around Sep–Oct 2026), which may hold more scoops. This is the most likely place for an unseen competitor.
- I did not find the ICLR 2026 "Lifelong Agents" workshop paper list or the NeurIPS 2026 CL workshop accepted-paper list.

## Q2. What benchmarks exist for agents learning from their own experience over time?

### Takeaway
Plenty of benchmarks exist. None reports results under explicit **context-budget and compute-matched** conditions with a weights-update arm as a first-class baseline. Most evaluate memory or ICL only, so a benchmark protocol (not a new environment) is the opening.

### Cited Findings
- **CL-Bench** (Asawa, Glaze, Orlanski, …, Sala, Zaharia, Gonzalez; arXiv 2606.05661, 4 Jun 2026). [opened]
  - Six domains: SWE, signal processing, outbreak forecasting, DB querying, strategic games and demand forecasting. Tasks share latent structure, and a gain metric separates learning from prior capability.
  - Finding: "naive ICL outperforms systems dedicated to memory management."
  - The abstract does not mention a fine-tuning arm. The claim that "fine-tuning loses" in the parent report should be checked in the full paper or attributed to Aljundi (Dagstuhl 25432) only. — [arXiv 2606.05661](https://arxiv.org/abs/2606.05661)
- **MemoryAgentBench**, "Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions" (arXiv 2507.05257, ICLR 2026). It covers four competencies: accurate retrieval, test-time learning, long-range understanding and selective forgetting. "Test-time learning" is defined as *without additional training*, so there is no weights arm. — [ICLR 2026 proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/file/fd1eff9dd295df50a41f2521942fa31d-Paper-Conference.pdf); [arXiv 2507.05257](https://arxiv.org/html/2507.05257v4)
- **Evo-Memory** (arXiv 2511.20857, Nov 2025): a streaming benchmark that unifies more than 10 memory modules (retrieval, workflow, hierarchical). It is non-parametric. — [arXiv 2511.20857](https://arxiv.org/html/2511.20857)
- **No Reset** (arXiv 2611.41417, Nov 2026): sequential GAIA2 and SWE-Bench Pro with up to 40 tasks per session. — [arXiv 2611.41417](https://arxiv.org/abs/2611.41417)
- **PATH-Bench**, "Path-Dependent Evaluation of Lifelong Agents" (arXiv 2608.01149, 2026). [title only] — [arXiv 2608.01149](https://arxiv.org/pdf/2608.01149)
- **ProActAgent**, "Ask Only When Needed" (arXiv 2604.20572, 2026). [snippet only] Its tables compare offline SFT and GRPO, online test-time RL, and memory systems (Mem0, MemoryBank), and it reports efficiency in rounds. This is one of the few benchmarks that includes weight-update baselines. — [arXiv 2604.20572](https://arxiv.org/pdf/2604.20572)
- [recalled, not reopened] Earlier benchmarks:
  - StreamBench (Wu et al., arXiv 2406.08747, NeurIPS 2024 D&B): online improvement from feedback streams.
  - LifelongAgentBench (arXiv 2505.11942, 2025): DB, OS and KG tasks in sequence. It found experience replay in context limited by context length.
  - HaluMem: memory hallucination benchmark, used by Route to Remember.
  - AgentDojo, ALFWorld, ScienceWorld and AppWorld: commonly reused environments.

### Inferences
- A paper can reuse existing environments (the 2611.19700 four-environment set, ALFWorld/ScienceWorld, CL-Bench domains). Its contribution would be the protocol axes: a context budget cap B, horizon T, drift schedule, recurrence rate, and FLOP/latency-matched accounting.
- CL-Bench's "gain" metric is a natural primary metric. Reusing it reduces reviewer suspicion.

### Gaps
- I did not verify whether CL-Bench includes any fine-tuning or TTT baseline in its full text.
- LifelongAgentBench and StreamBench findings are recalled, not re-verified.

## Q3. Are learned consolidation policies (when and what to write to weights) already published? What will reviewers ask? Is it feasible?

### Takeaway
I found **no learned consolidation-timing policy** for LLM agents. Existing gates are hand-designed: surprise/valence (EVAF), recurrence vs novelty (Singh & Mittal), cross-revision stability (Experience Funnel), failure statistics (PEAM), and a fixed receding horizon (2507.18809). That makes "learned when/what to consolidate" the most defensible novel piece. It is also the riskiest, because the reward is delayed and expensive, and a simple recurrence heuristic may match it.

### Cited Findings
- A search aimed at learned controllers returned only filters and heuristics. 2507.18809 explicitly says "it remains to decide when to fine-tune the policy" and uses a fixed schedule. — [arXiv 2507.18809](https://arxiv.org/pdf/2507.18809)
- Singh & Mittal's recurrence gate beats novelty, but the ungated arm roughly ties the recurrence gate in-domain. This suggests gating benefits may be small in-domain and appear mainly as reduced cross-domain interference. — [Zenodo 21175566](https://zenodo.org/records/21175566)
- EVAF uses matched random gates as a control to isolate selection from sparsity. This is a control reviewers will expect. — [arXiv 2606.26806](https://arxiv.org/abs/2606.26806)
- 2611.19700 shows ICL alone already captures most of the gain (28.8% to 49.4%), with weights adding about 2.2 points on top. The headroom for consolidation at 9B is small when context is unconstrained. — [arXiv 2611.19700](https://arxiv.org/abs/2611.19700)
- Route to Remember shows that a naive weights-as-memory recipe underperforms without context, and that the training recipe (OPSD vs naive SFT) matters. Any baseline must use a strong distillation recipe or it is a strawman. — [arXiv 2611.05636](https://arxiv.org/abs/2611.05636)

### Inferences

**Hard reviewer questions:**
1. **Fairness of comparison.** Are ICL and consolidation compared at equal total compute, meaning training FLOPs amortized over N future queries vs prefill cost of k retrieved tokens per query, and at equal wall-clock latency? Without an amortization curve showing a break-even N*, the result is uninterpretable.
2. **Is it moot with long context?** If 128k–1M context plus prompt caching is cheap, why consolidate? You must show either (a) a fixed small budget B where ICL saturates or degrades ("lost in the middle", the distraction CL-Bench reports), or (b) a regime where weights generalize compositionally and retrieval cannot. The "Memo" paper's claim is untested and is a target.
3. **Is it just "fine-tuning on in-domain data helps"?** You need held-out task families within each environment, and must report the CL-Bench gain metric, not raw success.
4. **Consolidation policy definition.**
   - Action: consolidate which buffer items, when, and at what LR or rank.
   - Reward: delayed future gain, minus compute cost, minus forgetting on probes.
   - How is it trained without leakage? A policy meta-trained on the same task stream is in-distribution, so you need cross-environment transfer of the policy.
   - The baselines are recurrence gate, random gate at matched write count, "always", "never", and periodic.
5. **Evaluation leakage.** Consolidated trajectories may contain the answers to later evaluation tasks if tasks recur. Use evaluate-before-adapt (as 2611.19700 does), deduplicate near-identical tasks, and keep held-out orders.
6. **Forgetting and safety drift.** General-capability probes (MMLU, ARC, as Singh & Mittal do) plus instruction-following and safety probes. This links to Direction 1.
7. **Staleness under drift.** When the environment changes, does consolidated knowledge hurt more than stale text memory, which is easy to delete? This could flip the conclusion, and it is the cleanest open sub-question.
8. **Falsification.** If, across all budgets B ≥ some small value and all horizons tested, ICL plus best retrieval matches or beats consolidation at equal amortized compute, the hypothesis is falsified. Pre-register this. A negative result framed as a regime map is still publishable at ACL/EMNLP (Findings at minimum).

**Feasibility (0.5–8B, academic compute):**
- Good. All close works use ≤9B: Qwen3.5-9B; Qwen3-8B/Llama-3.1-8B; TinyLlama/Mistral-7B.
- LoRA consolidation on a few hundred trajectories per stream is cheap.
- The cost driver is many streams × orders × seeds × budgets. ALFWorld, ScienceWorld and BIRD-SQLite are cheaper than SWE-bench.
- A learned policy via a contextual bandit over cheap features (recurrence count, surprise, success, buffer age) is feasible. Full RL over the consolidation decision is likely too costly.

**ACL/EMNLP fit:** Good as an analysis plus protocol paper. The 2026 competitors are on arXiv, Zenodo or workshops (PALM@NeurIPS 2026). The Apple 2611.19700 paper will likely land at ICLR or ICML 2027, so the submission must cite it and differentiate on budget, drift and learned policy.

**Suggested differentiated thesis:** "Consolidation wins only when (context budget is tight) ∧ (knowledge is recurrent or procedural) ∧ (drift is slow). A learned gate recovers most of the oracle gain. Under fast drift, consolidation is net harmful unless paired with invalidation." Each conjunct is testable.

### Gaps
- No verification that a learned consolidation controller is absent from ICLR 2027 OpenReview submissions or NeurIPS 2026 main-track papers. Run a targeted OpenReview search before committing.
- I found no quantitative published break-even (amortized FLOPs) analysis for agent experience consolidation. This is likely a gap in the literature, but it is unconfirmed.
- The claim from Aljundi (Dagstuhl 25432) that fine-tuning loses to naive ICL was not re-checked in this session.
