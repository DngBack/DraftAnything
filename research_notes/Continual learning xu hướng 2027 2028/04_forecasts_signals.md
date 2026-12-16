# Forward-looking signals and expert forecasts for continual learning (CL), 2027–2028

Research date: 2026-12-12. All dates are checked against the sources where possible. Speculation is labelled [SPECULATION]. Many expert quotes come from secondary summaries; this is flagged where it applies.

## 1. Roadmaps and position papers (2025–2026) and their research agendas

### Takeaway
Since 2025 the roadmap literature has settled on four points. First, retraining from scratch cannot be sustained. Second, memory (in-weight plus in-context plus external) is now the main design axis. Third, evaluation and benchmarks are the biggest gaps. Fourth, CL is moving away from "parameter-centric anti-forgetting" toward when, how and where learning happens (test-time, on-policy, and external memory or skills).

### Cited Findings
- Dagstuhl Seminar 25432, "Deep Continual Learning in the Foundation Model Era", ran Oct 19–24, 2025 with 23 researchers. The report is by Kanan, Mundt, Tuytelaars, van de Weijer and Hess, Dagstuhl Reports 15(10):119–134, DOI 10.4230/DagRep.15.10.119 — [Dagstuhl report](https://drops.dagstuhl.de/entities/document/10.4230/DagRep.15.10.119); [seminar page](https://www.dagstuhl.de/25432)
- Dagstuhl executive summary: "The prevailing training paradigm, which relies on retraining models from scratch as new data arrives, is unsustainable." It says CL is also relevant for value alignment and bias mitigation — [Dagstuhl HTML](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
- Dagstuhl main outcomes:
  - Memory: "Approaches that combine parametric learning with in-context learning are a promising path toward rapid adaptation", including periodically distilling in-context knowledge into weights.
  - Evaluation: efficient forgetting measurement is needed because "full-model evaluation is computationally prohibitive in iterative adaptation settings". The report proposes reduced evaluation protocols and inferring forgetting from parameter or representation changes.
  - Scale: systematic studies are needed on when scale reduces forgetting and when explicit CL is still needed.
  - Benchmarks: "Continual learning for foundation models requires new benchmarks that go beyond synthetic task sequences". Suggested domains are personalization, multi-agent interaction, self-improvement loops, and unlearning for privacy and safety, under realistic compute.
  - The report notes that "current benchmarks are often artificial and insufficient" and that evaluation can cost more than the fine-tuning itself.
  - Source: [Dagstuhl HTML](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
- Theory is not a working group or agenda item in the Dagstuhl report. Unlearning appears only in talks: Twardowski on concept-removal side effects, and Patil's CoPeP benchmark — [Dagstuhl HTML](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
- Bell et al., "The Future of Continual Learning in the Era of Foundation Models: Three Key Directions" (arXiv:2506.03320, June 2025). It names three directions: (1) continual pre-training to keep models current, (2) continual fine-tuning for specialization, and (3) continual compositionality, meaning modular combination of models. It argues that continual compositionality is "the rebirth of continual learning" and describes "an ecosystem of continually evolving and interacting models" — [arXiv](https://arxiv.org/abs/2506.03320)
- "Position: Modular Memory is the Key to Continual Learning Agents" (arXiv:2603.01761, Mar 2026). It argues for combining in-weight learning (IWL) and in-context learning (ICL) through modular memory to achieve continual adaptation at scale. It explicitly grew out of the Dagstuhl Oct 2025 discussions — [arXiv](https://arxiv.org/pdf/2603.01761); [HTML](https://arxiv.org/html/2603.01761v1)
- "Continual Learning in Transition" (arXiv:2608.06216, submitted Aug 6, 2026; Hou, Zhang, Feng, ... Chua; CASIA, NUS, Tsinghua, Alibaba). It proposes a When/How/Where framework. It names on-policy learning, test-time training, and external components (memory, skill libraries, interaction protocols) as the drivers that move CL beyond parameter-centric methods. It is survey/framework style; I saw only the abstract and summaries — [arXiv](https://arxiv.org/pdf/2608.06216); [alphaXiv](https://www.alphaxiv.org/abs/2608.06216)
- Related 2026 preprint: "To Retain or to Adapt? Generalizing Continual Learning" (arXiv:2607.05609). It appeared in search results; I did not read it — [arXiv](https://arxiv.org/pdf/2607.05609)
- Silver and Sutton, "Welcome to the Era of Experience" (2025). It argues that human data is a bottleneck and that agents must learn from their own ongoing interaction streams. A secondary summary says Sutton advocates moving from offline imitation-trained LLMs to online, lifelong RL systems — [The Decoder](https://the-decoder.com/the-next-leap-in-ai-depends-on-agents-that-learn-by-doing-not-just-by-reading-what-humans-wrote/); [NextBigFuture summary](https://www.nextbigfuture.com/2025/09/ai-legend-sutton-wrote-the-bitter-lesson-gives-his-suggestions-for-true-continual-learning.html)

### Inferences
- The agendas converge. The Dagstuhl report, the Modular Memory position paper and "CL in Transition" all treat memory architecture (weights, context, retrieval, consolidation) as the core 2026–2028 problem. Expect "memory consolidation / ICL-to-IWL distillation" to become a named subfield.
- Evaluation cost is an under-served problem that academics can actually work on. Cheap forgetting proxies and reduced evaluation protocols do not need frontier compute.
- [SPECULATION] Theory for CL in transformers and foundation models is conspicuously absent from these roadmaps. That makes it a gap-filling opportunity, not a crowded area.

### Gaps
- I did not find a specific ICML 2025/2026 position-track paper on CL beyond the Modular Memory paper. The venue of arXiv:2603.01761 is not confirmed.
- The promised Dagstuhl "perspectives paper on memory" may be the Modular Memory paper, but that link is not confirmed.

## 2. Upcoming venues, workshops, competitions and benchmarks

### Takeaway
Workshops in 2026 rebranded CL toward "test-time / continual agents", "continual world models" and "continual adaptation at scale". ARC-AGI-3 (Mar 2026) is the most visible benchmark that rewards learning efficiency during interaction. No CoLLAs 2027 call had been found as of Dec 2026.

### Cited Findings
- CoLLAs 2026 (5th Conference on Lifelong Learning Agents) was held Sep 14–18, 2026 in Bucharest. Abstract deadline was Apr 10 and paper deadline Apr 15, 2026; PCs were Martin Mundt and Eleni Triantafillou. Its scope explicitly includes unlearning, model editing, test-time adaptation, meta-learning, RL, "from simple models to LLMs". It has a non-archival track (deadline Jul 1, 2026) and a TMLR "CoLLAs certification" — [CFP](https://groups.google.com/g/continualai/c/uOOz1D9uE6c); [non-archival CFP](https://groups.google.com/g/rl-list/c/jpZctlzIBxI)
- No CoLLAs 2027 call was found as of 2026-12-12. Check lifelong-ml.cc — [search result context](https://groups.google.com/g/ml-news/c/fP11vk8F7Dc)
- NeurIPS 2026 workshop "Towards Test-Time Continual Learning Agents" (TTCL), Dec 13, 2026. Organizers: Zheyuan Zhang, Chuanyang Jin, Jacob Sansom, Zekun Wang, Jianwen Xie, Joyce Chai, Daniel Khashabi, Tianmin Shu. It aims to unify CL, test-time adaptation, LLM retrieval and fine-tuning, and embodied/agentic planning, with "rigorous long-horizon benchmarks" and "a hands-on challenge". Its theme includes "blurring boundaries between training and inference, and between memory and learning" — [NeurIPS](https://neurips.cc/virtual/2026/workshop/137567)
- NeurIPS 2026 workshop "Continual World Models", Dec 12, 2026 (Sydney location listed) — [NeurIPS](https://neurips.cc/virtual/2026/workshop/137499)
- NeurIPS 2026 accepted-workshop list includes "Continual Learning in the Era of Foundation Models and Embodied Agents" — [NeurIPS blog](https://blog.neurips.cc/?p=1686)
- ICML 2026 Workshop on "Continual Adaptation at Scale" — [CFP](https://groups.google.com/g/continualai/c/T-Evv1W7E1k)
- ICLR 2026 workshop on lifelong agents — [site](https://lifelongagent.github.io/)
- Earlier: NeurIPS 2025 workshop on continual foundation models (CCFM) — [site](https://sites.google.com/view/ccfm-neurips2025/schedule)
- ARC-AGI-3 launched Mar 25, 2026 with interactive, turn-based, language-free environments. Agents must explore, infer goals and build world models, and are scored on action efficiency against human baselines. Humans solved 100% of environments; frontier AI scored below 1% as of Mar 2026. Only 25 environments are public. The preview competition winner, StochasticGoose (Tufa Labs, RL + CNN), scored 12.58% — [ARC-AGI-3 paper arXiv:2603.24621](https://arxiv.org/abs/2603.24621); [DataCamp](https://datacamp.com/blog/arc-agi-3)

### Inferences
- Venue naming is shifting from "continual learning" to "test-time", "agents" and "world models". Expect 2027 workshops at ICLR, ICML and NeurIPS to keep this framing, and expect challenges with long-horizon agent benchmarks such as the TTCL challenge to become standard [SPECULATION, based on trajectory].
- ARC-AGI-3's efficiency-based scoring is a de facto benchmark for "learning during interaction". Progress on it during 2027 is a measurable signal to watch.

### Gaps
- The final ARC-AGI-3 leaderboard and ARC Prize 2026 results were not retrieved.
- Details of the TTCL challenge and benchmarks, and ICLR/ICML 2027 workshop acceptances, were not available.
- I found no dedicated new continual-LLM benchmark launch announced for 2027.

## 3. Expert forecasts and scenario treatments

### Takeaway
Since mid-2025, lab leaders and prominent commentators treat CL as the key missing piece for AGI. Timelines diverge sharply: Anthropic voices say it is "not as difficult as it seems" or will be solved in 2026, while Karpathy and Dwarkesh expect years. Crowd forecasts give low near-term odds of a "major breakthrough". AI 2027 assumed daily online weight updates by Jan 2027, but no lab has disclosed this.

### Cited Findings
- Dwarkesh Patel (June 2025 blog) called the lack of CL a "huge huge problem" and a bottleneck that won't be solved within the next few years — [Transformer](https://www.transformernews.ai/p/teaching-ai-to-continual-learning)
- Ilya Sutskever (Dwarkesh podcast, Nov 2025, "We're moving from the age of scaling to the age of research") argued that humans aren't AGIs but rely on continual learning, and envisions continually learning agents deployed to learn on the job. His framing is that research ideas, not compute, are now the constraint — [Dwarkesh](https://www.dwarkesh.com/p/ilya-sutskever-2); summary via [Transformer](https://www.transformernews.ai/p/teaching-ai-to-continual-learning)
- Andrej Karpathy (Dwarkesh, Oct 2025) put AGI about a decade away and said current models "have no continual learning". Separately he said the field is "three or four or five" big papers away from solving CL — [The Neuron](https://www.theneuron.ai/explainer-articles/andrej-karpathy-told-dwarkesh-that-agi-is-still-a-decade-away/); [Transformer](https://www.transformernews.ai/p/teaching-ai-to-continual-learning); [Zvi](https://thezvi.substack.com/p/on-dwarkesh-patels-podcast-with-andrej)
- Dario Amodei (Aug 2025) said CL "is another of those problems that is not as difficult as it seems" — [Transformer](https://www.transformernews.ai/p/teaching-ai-to-continual-learning)
- Sholto Douglas (Anthropic) predicted CL "gets solved in a satisfying way" in 2026 — [Transformer](https://www.transformernews.ai/p/teaching-ai-to-continual-learning)
- Nathan Lambert called CL "the ultimate algorithmic nerd snipe" and argued that scaling current systems could achieve it — [Transformer](https://www.transformernews.ai/p/teaching-ai-to-continual-learning)
- Skeptics of the Google Nested Learning/HOPE claims:
  - Bing Liu (UIC) said it is not a breakthrough and mostly forgets somewhat less.
  - Ali Behrouz (lead author) doubted his work is enough.
  - Chris Paxton noted HOPE (760M–1.3B params) is far from useful beyond toy tasks.
  - Source: [Transformer](https://www.transformernews.ai/p/teaching-ai-to-continual-learning)
- Yejin Choi (Davos 2026): post-deployment learning breaks the train/test separation, so earlier safety tests may no longer be valid. This is a safety and evaluation concern for CL — [Transformer](https://www.transformernews.ai/p/teaching-ai-to-continual-learning)
- Sutton and Silver's Era of Experience treats lifelong learning from experience streams as the next paradigm (see section 1). Dwarkesh's steelman of Sutton: LLMs can't learn on the job, so a new architecture will be needed — [search summary of Dwarkesh–Sutton episode](https://www.dwarkesh.com/p/richard-sutton.)
- LeCun reportedly left Meta to pursue world models with about $1bn. The source date and details are unverified because the TNW article returned 403 — [TNW (unverified)](https://thenextweb.com/news/richard-sutton-oak-lab-reinforcement-learning?type=AI)
- Crowd forecasts: the AI Digest timeline (aggregating Metaculus and Manifold medians) lists "Major breakthrough in LLM continual learning occurs" twice, at 19% and 78%, both labelled "by Dec". The years and resolution criteria are not shown, but they are probably different horizons — [AI Digest](https://theaidigest.org/timeline)
- AI 2027 scenario: Agent-2 (Jan 2027) uses "online learning" and is "never finished training". Its weights are updated daily on data generated by the previous day's version (synthetic data plus human demonstrations, continuous RL) — [ai-2027.com](https://ai-2027.com/); [AI 2027 tracker](https://ai2027-tracker.com/predictions/agent-2-online-learning/)
- The AI 2027 tracker says no frontier lab has disclosed daily weight updates or continuous online learning at scale, so this prediction is not yet testable — [tracker](https://ai2027-tracker.com/predictions/agent-2-online-learning/)
- MIT Technology Review (Dec 9, 2026): Kokotajlo says AI 2027 "feels roughly on track", and that automating AI research is "five months ahead of schedule". An independent tracker put progress at about 70% of predictions. Narayanan and Kapoor counter that models take a long time to "incorporate feedback and learn in the real world" — [MIT TR](https://www.technologyreview.com/2026/12/09/1151901/ai-2027-report-checked-if-on-track/amp/)

### Inferences
- The year 2026 was forecast by some Anthropic voices as the "CL solved" year. As of Dec 2026 I found no public evidence of a satisfying solution, and the AI 2027 tracker confirms no disclosed online weight updates. Expect the debate to carry into 2027 with the bar redefined, for example as "learning on the job" for agents measured by long-horizon or ARC-AGI-3-style efficiency [SPECULATION].
- The likely 2027–2028 near-term path, given the Dagstuhl, Modular Memory and Bell et al. agendas and industry practice, is hybrid: external memory, context management, and periodic consolidation into weights (LoRA/adapters), rather than truly continuous weight updates [SPECULATION].
- Safety and evaluation of continually updating models (Choi's point) is likely to become a policy and research topic as soon as any lab ships weight-updating deployments [SPECULATION].

### Gaps
- I could not verify Hassabis or LeCun 2026 direct quotes on CL.
- I found no Epoch AI analysis specific to CL.
- The exact Metaculus question IDs, horizons and resolution criteria were not retrieved.
- Altman statements on CL were not found in this pass.

## 4. Funding, startups, policy and compute

### Takeaway
Private capital now targets CL explicitly: Trajectory raised a $15M seed (May 2026), with competitors Thinking Machines Lab and Applied Compute. Public funding is mostly embedded in broader AI calls (Horizon Europe 2026–27 RAISE topic; DARPA ShELL legacy) rather than dedicated large CL programs.

### Cited Findings
- Trajectory (San Francisco) raised a $15M seed in May 2026, led by Conviction with Bessemer, Radical Ventures and BoxGroup. It is building a platform to continuously train agentic models from product-usage signals — [Dealroom](https://dealroom.co/news/129968-trajectory-raises-15m-in-seed-funding-for-continual-learning-platform/); [Pulse2](https://pulse2.com/trajectory-raises-15-million-to-build-a-platform-for-continual-learning/)
- A single source reports a later Trajectory Series A of $45M at a $300M valuation, led by Sequoia, and names Thinking Machines Lab and Applied Compute as competitors. This is unconfirmed, with only one secondary source — [Brief AI](https://www.briefia.fr/en/article/trajectory-raises-45m-for-continuous-learning-ai)
- Horizon Europe 2026–2027 work programme: about €14bn. It includes a RAISE pilot topic covering continual learning and robust generalization (opened Jan 15, deadline Apr 15, 2026). A related CL4 call mentions memory-augmented agents and lifelong learning. These come from aggregators; verify on the EU portal — [REA news](https://rea.ec.europa.eu/news/horizon-europe-2026-27-eu14-billion-better-research-careers-greener-stronger-eu-2025-12-12-0_lt); [EUACC call](https://www.euacc.ai/calls/HORIZON-CL4-2026-05-DIGITAL-EMERGING-02); [GrantedAI](https://grantedai.com/news/horizon-europe-14-billion-ai-climate-funding-cycle)
- DARPA's Shared-Experience Lifelong Learning (ShELL) is the successor to the L2M legacy. It targets edge agents that learn continually and share experience. The date is not confirmed — [Intelligence Community News](https://intelligencecommunitynews.com/darpa-launches-shell-program/)
- Compute: a secondary source citing Epoch reports that frontier training compute grows about 4.9x per year — [search result via LessWrong/EA analyses](https://www.lesswrong.com/posts/a82q6yd8zKpYk56cF/ai-forecasting-in-2026-what-11-analyses-say)

### Inferences
- The VC framing is "continual learning from product usage" for enterprise agents. That points to 2027–2028 commercial demand for continual post-training (RL from deployment signals), personalization, and safe update pipelines, including regression testing for forgetting [SPECULATION].
- Public funders bundle CL with robustness and agents. Grant proposals should frame CL as "robust generalization / lifelong agents" [SPECULATION].

### Gaps
- I found no NSF solicitation specific to CL in 2026.
- No details on a new DARPA CL program after ShELL.
- Funding amounts for Thinking Machines and Applied Compute that are specifically tied to CL were not found.
- I found no quantitative analysis of the cost of continual updates versus retraining.

## 5. Bibliometric trends 2020–2026

### Takeaway
I could not obtain reliable per-year counts. The arXiv API returned server errors during this session. Sources say growth has been "consistent", but I retrieved no numbers.

### Cited Findings
- A CV-focused CL survey shows a figure of steady growth in CL papers at top conferences over eight years, but I did not extract the numbers — [arXiv 2109.11369](https://arxiv.org/html/2109.11369v4)
- The Nature Index has a topic page "Continual learning in neural networks" with an annual publication-trend chart; I did not retrieve the numbers — [Nature Index](https://www.nature.com/nature-index/topics/l4/continual-learning-in-neural-networks)
- A Hugging Face dataset of CL papers exists and could be used for counting — [HF dataset](https://huggingface.co/datasets/fineset-io/continual-learning-papers)
- "Continual Learning: Applications and the Road Forward" (Verwimp et al., arXiv:2311.11908) analyzed 77 CL papers from ECCV'22, NeurIPS'22, CVPR'23 and ICML'23. It found most of them assume strict memory constraints but rarely compute constraints. This is a sample, not a trend — [arXiv](https://arxiv.org/abs/2311.11908)

### Inferences
- Qualitatively, the number of dedicated venues has grown: CoLLAs is in its 5th year, and NeurIPS 2026 had three or more CL-themed workshops. Together with the 2025–2026 mainstream attention (Transformer, Dwarkesh), this indicates rising volume [SPECULATION, not quantified].

### Gaps
- Per-year arXiv counts 2020–2026 are still missing. The report writer should not cite numbers. A rerun of the arXiv API query `abs:"continual learning"` by submittedDate, or Semantic Scholar or OpenAlex counts, would fill this gap.

## 6. Underexplored but promising topics flagged by sources

### Takeaway
The topics flagged most often are:
- cheap or efficient forgetting evaluation and realistic benchmarks;
- memory hierarchies and consolidation (ICL to IWL);
- the scale and stability question;
- unlearning combined with CL (privacy and safety);
- continual compositionality and model ecosystems;
- test-time and on-policy CL for agents;
- continual world models and embodied CL;
- safety evaluation of self-updating models.

Theory for transformers is notably missing from the roadmaps.

### Cited Findings
- Efficient forgetting measurement and reduced evaluation protocols; realistic benchmarks for personalization, multi-agent, self-improvement and unlearning — [Dagstuhl](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html)
- Memory open problems: long redundant contexts, deciding what matters, and unsupervised memory updates — [Dagstuhl](https://drops.dagstuhl.de/storage/04dagstuhl-reports/volume15/issue10/25432/html/DagRep.15.10.119/DagRep.15.10.119.html); modular IWL+ICL memory — [arXiv:2603.01761](https://arxiv.org/abs/2603.01761)
- Continual compositionality and model merging ecosystems — [Bell et al. 2025](https://arxiv.org/abs/2506.03320)
- On-policy learning, test-time training, skill libraries and interaction protocols — [CL in Transition](https://arxiv.org/pdf/2608.06216)
- Test-time CL agents (sample-efficient interaction, safe skill integration) — [NeurIPS TTCL 2026](https://neurips.cc/virtual/2026/workshop/137567); continual world models — [NeurIPS 2026](https://neurips.cc/virtual/2026/workshop/137499); embodied CL — [NeurIPS 2026 list](https://blog.neurips.cc/?p=1686)
- Academics' concern that the CL discourse is LLM-only, while robotics and other systems matter (Dohare) — [Transformer](https://www.transformernews.ai/p/teaching-ai-to-continual-learning)
- Safety tests are invalidated by post-deployment learning (Choi) — [Transformer](https://www.transformernews.ai/p/teaching-ai-to-continual-learning)
- Compute constraints are rarely modelled in CL papers — [Verwimp et al.](https://arxiv.org/abs/2311.11908)
- Learning-efficient exploration in novel environments (ARC-AGI-3) — [arXiv:2603.24621](https://arxiv.org/abs/2603.24621)

### Inferences
Candidate research topics for 2027–2028 [SPECULATION, synthesized]:
- (a) Forgetting-proxy metrics and "CL regression testing" for deployed LLM agents.
- (b) ICL-to-weights consolidation ("sleep" or distillation of memory) with formal analysis.
- (c) CL theory for transformers and LoRA: when does scale or pretraining remove forgetting?
- (d) Unified continual learning plus unlearning plus editing under privacy constraints.
- (e) Safety and alignment drift monitoring for self-updating models.
- (f) Continual RL from product or deployment signals (the Trajectory-style industry need).
- (g) On-device and edge CL with shared experience (the DARPA ShELL lineage).
- (h) Continual world models for embodied agents, and ARC-AGI-3-style efficiency benchmarks.

### Gaps
- I did not retrieve specific sources on on-device CL or science-application CL trends in 2026.
- No bibliometric evidence on which subtopics are growing fastest.
