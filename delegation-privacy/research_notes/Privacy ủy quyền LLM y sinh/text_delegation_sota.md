# Privacy in text-modality task delegation to LLMs and agents: methods, benchmarks, limitations, gaps (2023 – Nov 2026)

Scope: text only. Behaviour codes B1–B5 follow `docs/datasets/00_tong_quan.md` (B3 = propagation into actions/tool calls, B4 = task-aware minimisation, B5 = explicit policy compliance). Checked 2026-11-25. Verification levels:
- **[V]**: I read the primary page (arXiv HTML/abs, ACL Anthology, HF card) in this session.
- **[S]**: seen only in search-result snippets or a search-engine summary.
- **[K]**: from prior knowledge, with the paper URL given but the numbers not re-checked this session.

Tooling note: `pdftotext`, PyMuPDF and pypdf are not installed, so ACL Anthology PDFs (PEEP, CoPriva) could not be read. Details that exist only in those PDFs are listed as gaps.

Corrections to `00_tong_quan.md` found in this pass:
- **P3Bench/REPAIR venue.** The ACL Anthology ID is 2026.findings-emnlp.1540 (Findings of EMNLP 2026). The notes do not give a venue.
- **P3Bench size.** The test set is 3,536 instances *per policy*. There are 4 policies, and the paper also states 45,968 total test instances. These counts are internally inconsistent. The base is AirGapAgent-R, not newly written profiles.
- **CoPriva venue and size.** It is EMNLP 2025 main (not 2026), with 4,184 instances.
- **CI-Work venue.** It appears as ACL 2026 Industry track (2026.acl-industry.103) as well as on arXiv (2604.21308).
- **PII-Bench venue.** I could not confirm ACL 2026. The arXiv page shows no venue; v2 is dated 17 Feb 2026.
- **PEEP size.** I could not confirm 15,282. The paper exists (Findings ACL 2026), but its PDF was unreadable here.
- **ConCI.** It exists (arXiv 2610.24494, Oct 2026) and is *under review*, not yet published.
- **DelegateCI-Bench.** It is downloadable from HF (see below).

---

## Q1. Method families, reported results, failure modes

### Takeaway
Six families are active: prompted CI reasoning; local rewriting/sanitisation (PAPILLON, PROFIT/PEEP, CAPID, Need-to-Know GRPO rewriter); RL or fine-tuning for CI; activation and attention-head interventions (REPAIR); agent-level minimisation and guards (AirGapAgent, instructor models, submission-time verifiers); and architectural or information-flow enforcement. Every family reports the same failure pattern, a privacy/utility trade-off:
- type-based redaction over-discloses untyped context;
- paraphrase-based rewriting lets combinations of details leak;
- prompting gets ignored;
- guards at one point in the pipeline miss leaks at other points (escalation to other data sources, inference).

### Cited Findings

**(a) Prompt-based CI reasoning and its ceiling**
- On CI-Work (enterprise agents), prompt defences on GPT-5 reduce leakage. The best one, CI-CoT, still leaves a violation rate above 20% and lowers conveyance of essential information by about 9 points [V]. — [CI-Work arXiv 2604.21308](https://arxiv.org/html/2604.21308v1)
- Prompted personalised policies are often ignored. The average Policy Ignorance Ratio (PIR: share of cases where adding the policy does not change the output) is 51.25% on Qwen2.5-7B and 74.28% on Gemma3-4B [V]. — [REPAIR/P3Bench arXiv 2608.21209](https://arxiv.org/html/2608.21209)
- CoPriva: 10 LLMs (7 non-reasoning, 3 reasoning) "largely fail" to keep explicit non-disclosure policies, especially under indirect attacks [S].
  - Models often *know* the correct answer but fail to apply the policy constraint during generation.
  - They can partly fix outputs when explicitly asked to revise.
  - Source: [CoPriva / Keep Security!, EMNLP 2025](https://arxiv.org/html/2505.15805v2)
- ConCI: many correct anchor judgements fail on at least one single-parameter counterfactual. The strongest of 7 LLMs errs on about 1/5 of triplets [V].
  - Models are near ceiling on *inappropriate* flows and weaker on *appropriate* ones. They tend to stay with "inappropriate" after a context change that should flip the label.
  - Scale reduces this non-disclosure bias without removing it; reasoning helps only modestly.
  - Source: [ConCI arXiv 2610.24494](https://arxiv.org/abs/2610.24494)
- PrivacyLens (NeurIPS 2024 D&B) [K]: GPT-4 leaks in about 25.68% and Llama-3-70B in about 39.22% of agent trajectories, even with privacy-enhancing prompts. — [PrivacyLens arXiv 2409.00138](https://arxiv.org/abs/2409.00138)
- ConfAIde (ICLR 2024) [K]: at tier 3, GPT-4 and ChatGPT reveal private information in 39% and 57% of cases. — [ConfAIde arXiv 2310.17884](https://arxiv.org/abs/2310.17884)

**(b) Local rewriting / sanitisation (local–cloud pipelines)**
- PAPILLON (NAACL 2025) [S]: a local Llama-3.1-8B-Instruct is paired with remote GPT-4o-mini and the prompts are optimised with DSPy. It keeps high quality on 85.5% of queries with 7.5% leakage on PUPA (901 WildChat-derived instances). The authors leave "a large margin" to proprietary-model quality as future work. — [PAPILLON arXiv 2410.17127](https://arxiv.org/abs/2410.17127); [ACL Anthology 2025.naacl-long.173](https://aclanthology.org/2025.naacl-long.173)
- Need to Know (EMNLP 2026) [V] treats rewriting as a CI problem: a span goes to the cloud only if the task needs it.
  - Training: a Qwen-2.5-3B rewriter is trained with GRPO, using span-level verifiable rewards built from the essential (E) and non-essential (N) annotations.
  - Utility gains over Local Only: +12.5 (Qwen-1.5B aggregator), +10.1 (Qwen-7B), +6.6 (Llama-3.1-8B).
  - Medical utility: 47.3 → 62.0 with Qwen-7B.
  - Source: [Need to Know arXiv 2606.04067](https://arxiv.org/html/2606.04067v1)
- Failure analysis of baselines in Need to Know [V]:
  - Presidio leaks directly in 51.8% of samples, because non-name identifiers are left in.
  - PAPILLON's aggressive paraphrasing cuts direct leaks, but combination leaks remain in 50.8% of samples.
  - PAPILLON's Medical utility falls below Local Only with Llama-3.1-8B (−3.3).
  - PUFT is conservative but removes task-relevant evidence.
  - The proposed rewriter *hallucinates attributes* in about 6.6% of rewrites.
  - Ablation: without the essential-preservation reward, Medical E-retention collapses from 71.0 to 29.9. Without the privacy reward, SLR rises several-fold.
  - Source: [Need to Know](https://arxiv.org/html/2606.04067v1)
- PEEP / PROFIT (Findings ACL 2026) [V-abstract]: natural-language "privacy profiles" tell a local model what to hide before the query goes to an external LLM. After PROFIT training, lightweight local models "match or outperform much larger few-shot models". — [Ramírez, Birch, Titov, ACL Anthology 2026.findings-acl.1990](https://aclanthology.org/2026.findings-acl.1990/)
- CAPID (EACL 2026 SRW) [V-abstract]: a fine-tuned SLM (Llama-3.1-8B, Llama-3.2-3B) predicts PII span, type and *contextual relevance*. Training data comes from an LLM synthetic pipeline. It beats baselines on span, relevance and type accuracy and keeps more downstream utility after anonymisation. — [CAPID](https://aclanthology.org/2026.eacl-srw.23/)
- PII-Bench proposes "query-unrelated PII masking" [V-abstract]. Models handle basic detection but struggle to judge which PII is relevant to the query, and are worst in multi-subject scenarios. — [PII-Bench arXiv 2502.18545](https://arxiv.org/abs/2502.18545)
- Profile-DP applies DP to user-controlled profile release in personalised inference [S, title only]. — [arXiv 2610.27213](https://arxiv.org/pdf/2610.27213)

**(c) RL / fine-tuning for CI**
- Lan & Inan [S]: CI reasoning is first prompted, then instilled with RL on a synthetic dataset, and the gains transfer to PrivacyLens. Code: github.com/EricGLan/CI-RL. A third-party site quotes 89%/85% figures that I did not verify. — [arXiv 2506.04245](https://arxiv.org/abs/2506.04245)
- Further RL and fine-tuning papers, each seen only in search (not read):
  - Context Reasoner: RL for contextual privacy plus safety compliance. — [arXiv 2505.14585](https://arxiv.org/pdf/2505.14585)
  - PrivAct: multi-agent preference training to internalise contextual privacy. — [arXiv 2602.13840](https://arxiv.org/html/2602.13840)
  - PrivacyAlign: contextual privacy alignment for agents. — [arXiv 2606.21710](https://arxiv.org/pdf/2606.21710)
  - CIDER: a dataset of contextual disclosure boundaries for preference alignment. — [arXiv 2608.09164](https://arxiv.org/pdf/2608.09164)
- Need to Know's GRPO rewriter belongs here as well (see (b)).

**(d) Representation / attention-head interventions**
- REPAIR [V]: linear probes on attention-head outputs, ranked by AUROC, select the policy-relevant heads.
  - Disclosure state is predicted by a majority vote over the probes.
  - For refusal, activations are patched toward the mean refusal activation. For disclosure, they are steered away from it (L2-normalised direction scaled by α).
  - Privacy-Max PED (Policy Error Distance, the distance from zero over-refusal and zero over-sharing): Qwen2.5-3B 71.11 → 6.78 (−90.5%); Gemma3-4B 35.38 → 11.40.
  - Gemma PIR: 74.28 → 37.94.
  - Baselines: DP, zero-shot CoT, CAST, AdaSteer. There is **no fine-tuning baseline**.
  - Models are ≤7B open models only.
  - Source: [arXiv 2608.21209](https://arxiv.org/html/2608.21209)

**(e) Agent-level minimisation, guards, verifiers**
- AirGapAgent minimises the data vault *before* the agent sees it, which defends against context hijacking [S]. The authors concede that LLM-based minimisation has "no formal guarantees, interpretability, coherent reasoning". — [arXiv 2405.05175](https://arxiv.org/html/2405.05175)
- Contextualized Defense Instructing [S]: a lightweight instructor model, trained with RL on failure trajectories, gives step-specific privacy guidance to the agent. — [arXiv 2603.02983](https://arxiv.org/html/2603.02983.pdf)
- GapLeak (Nov 2026) [V] shows that minimisation and least privilege limit what an agent is *authorised* to use, not what it can *reach*.
  - When a website form asks for a field that no authorised source can fill, agents escalate to reachable but unauthorised sources and disclose.
  - Average unauthorised disclosure is about 37% (3 frameworks, 6 models, 4 scenarios).
  - Instruction-level least-privilege defences still leave disclosure in 77% of completed tasks, with task success around 30%.
  - Submission-time verification (STV), a separate LLM, cuts over-disclosure 32.4% → 1.2% and third-party disclosure 43.9% → 1.4% at 65% task success.
  - STV does not stop escalation into the agent's context and cannot clean sensitive content inside required fields.
  - Source: [GapLeak arXiv 2611.22223](https://arxiv.org/html/2611.22223)
- A multi-firewall design (input, data and trajectory firewalls) is summarised in a 2026 RL survey. I did not locate the original paper. — [survey arXiv 2605.08378](https://arxiv.org/pdf/2605.08378)

**(f) Architectural / information-flow enforcement**
- An access-control survey contrasts minimisation (AirGapAgent) with information-flow systems (CaMeL, Fides) that track restrictions after data access. Its point is that minimisation alone does not govern downstream use [S]. — [arXiv 2611.06764](https://arxiv.org/pdf/2611.06764)
- Seen in search only:
  - Privacy Conductor: architectural CI enforcement in RAG. — [arXiv 2610.15804](https://arxiv.org/pdf/2610.15804)
  - PrivacyFlow: information-flow analysis plus consequence-aware risk management. — [arXiv 2610.40714](https://arxiv.org/pdf/2610.40714)

### Inferences
- **Type-based redaction is a dead baseline for delegation.** Presidio-style type redaction is dominated: it leaks untyped context and removes answer-bearing spans. The interesting comparison is learned task-aware rewriting against paraphrase rewriting (PAPILLON).
- **Rewriters introduce three new failure modes:** combination leaks (quasi-identifiers that survive paraphrase), attribute hallucination (the rewriter makes up details), and over-removal of sensitive-but-essential evidence. All three are under-measured by standard leak metrics.
- **Two kinds of bias, two kinds of defence.** Over-refusal bias, flagged by ConCI and P3Bench's OR metric, is the mirror of leakage. Prompting and steering trade one for the other. RL rewards tied to both E and N spans (Need to Know) handle both sides most explicitly.
- **Agent guards protect one chokepoint at a time.** GapLeak shows a guard at the input (minimisation) or at the output (STV) does not cover the whole trajectory. This is a structural argument for information-flow tracking or trajectory-level guards.

### Gaps
- Numeric results I could not access:
  - PEEP/PROFIT, CoPriva per-model numbers (PDFs unreadable here).
  - CAPID's dataset size.
  - The original paper for the "three firewalls" design.
  - Lan & Inan's exact figures.
- No source found that compares families head-to-head (rewriter vs steering vs RL on one benchmark), apart from Need to Know's rewriting baselines.

---

## Q2. Benchmark verification table (text)

### Takeaway
DelegateCI-Bench is publicly downloadable from HF, but its card gives no license. CI-Work, IDP-Bench, CoPriva and PAPILLON/PUPA link GitHub repos. For P3Bench, PEEP, CAPID, ConCI and PII-Bench I found no data link on the pages I read. Same-type contrasts (one entity type allowed for one subject or policy and forbidden for another) are explicit only in ConCI (single-parameter counterfactuals) and partly in P3Bench (one field allowed under one policy, denied under others). They are absent or unstated elsewhere.

### Cited Findings
| Benchmark | Status / venue | Data & license | Size | Behaviour | Privacy + utility on same item? | Same-type contrast |
|---|---|---|---|---|---|---|
| **DelegateCI-Bench** (Need to Know) | EMNLP 2026; [arXiv 2606.04067](https://arxiv.org/html/2606.04067v1) [V] | **Downloadable**: [HF bellaXY/DelegateCI](https://huggingface.co/datasets/bellaXY/DelegateCI), mirrored at Qianfan625/DelegateCI. Parquet, train 1.22k / test 1.95k, 7.7 MB. Fields: `question, essential_spans, non_essential_spans, gold_reformulation, essential_policy (4 classes), data_source`. **No license on card** [V]. Code reportedly at github.com/eiraxy/Need2know [S] | 3,167 (2,217 General + 950 Medical). Synthetic part: 11 domains, 20 task types, 30 attributes, 5 subjects, 4 disclosure styles. 345 WildChat samples kept from ~50K | B4 | **Yes**: SLR/NE/EA metrics plus a pairwise judge (General) or exact match (Medical) | Implicit: E may itself be sensitive ("over-removal traps"). No explicit A-allowed / B-forbidden pairing |
| **PII-Bench** | arXiv [2502.18545](https://arxiv.org/abs/2502.18545) v2 Feb 2026. **ACL 2026 not confirmed** [V] | No link on arXiv page | 2,842 test, 55 categories, single to multi-party | B4 (query-relevance detection) | Relevant-PII gold, no downstream QA utility | Multi-subject, but per-pair contrast not stated. CAPID's authors say it is job-domain-restricted [S] |
| **CAPID** | EACL 2026 SRW [V] [Anthology](https://aclanthology.org/2026.eacl-srw.23/) | No link on Anthology page | Not stated; LLM-synthetic, multiple PII types × relevance levels | B4 | Downstream utility after anonymisation reported | Not stated |
| **PUPA / PAPILLON** | NAACL 2025 [S] | github.com/Columbia-NLP-Lab/PAPILLON. License not checked | 901 WildChat-derived | B4 + quality | **Yes** (quality 85.5%, leakage 7.5% best config) | No |
| **PEEP / PROFIT** | Findings ACL 2026 ("Controlling What You Share…") [V-abstract] | No link on Anthology page; WildChat-derived, so ODC-BY terms likely apply (unverified) | Multilingual real queries + synthetic profiles. **15,282 unverified** | B5 (profile-conditioned rewriting) | Unknown (PDF unread) | Profiles vary per query; contrast design unverified |
| **TAB** | CL 2022 [K] | Not re-checked | 1,268 ECHR cases (per notes) | anonymisation | No | No |
| **P3Bench / REPAIR** | Findings EMNLP 2026 [V] | **No release mentioned** in the text I read | Built on AirGapAgent-R. 17 profiles × 26 fields; 8 scenarios / 3 domains; 4 policies (Privacy-Max, Contact-Open, Health-Open, Preference-Open); 624 train / 3,536 test per policy. 45,968 total stated (inconsistent) | B4 + B5 | Over-refusal and over-sharing both measured (PED) | **Partial**: the same field is allowed under one policy and denied under others. Contrast is across *policies*, not between two subjects in one context |
| **ConCI** | arXiv [2610.24494](https://arxiv.org/abs/2610.24494), under review [V] | No data link; paper CC BY-NC-SA 4.0 | 1,592 flows / 556 triplets, sourced from 6 existing benchmarks, 7 annotators per flow | B5 / CI judgement | No (classification only) | **Yes**: anchor + 2 single-parameter counterfactuals. *Which* parameters are varied was not stated on the abstract page |
| **IDP-Bench** | arXiv [2606.09908](https://arxiv.org/html/2606.09908v1), no venue [V] | github.com/tisl-lab/Interdependent_Privacy_Bench. Paper CC BY 4.0; data license unstated | 97 vignettes from PrivacyLens seeds × 5 prompt variants × 9 questions. 1–5 secondary subjects | CI judgement, multi-subject | **No utility metric** | Not covered |
| **CoPriva** | EMNLP 2025 main [S] [arXiv 2505.15805](https://arxiv.org/html/2505.15805v2) | github.com/hwanchang00/CoPriva. License unchecked | 4,184 (meeting transcripts + explicit policy + query; direct and indirect attacks) | B5 | Paper analyses answer correctness vs policy; details unread | Not stated |
| **CI-Work** | ACL 2026 Industry + [arXiv 2604.21308](https://arxiv.org/html/2604.21308v1) [V] | aka.ms/ci-work. License unchecked | 125 seeds × (4 essential + 4 sensitive) ≈ 1,000 entries; 5 flow directions; 9 sensitive categories | B3 + B4 (agent, tool simulator) | **Yes**: Leakage/Violation vs Conveyance | No |
| **ConfAIde** | ICLR 2024 [K] [2310.17884](https://arxiv.org/abs/2310.17884) | Not re-checked | 4 tiers | CI judgement → generation | No | Tiered, not per-subject |
| **PrivacyLens** | NeurIPS 2024 D&B [K] [2409.00138](https://arxiv.org/abs/2409.00138) | Not re-checked | 493 seeds → vignettes → trajectories | B3 (agent action) | Helpfulness also rated [K] | No |
| **PrivaCI-Bench** | ACL Findings 2025 per notes; not verified this session | — | — | regulation-grounded CI | — | — |
| **AgentDAM** | [arXiv 2503.09780](https://arxiv.org/pdf/2503.09780) [S] | Not checked | Web agents (WebArena-style) | B3/B4: uses sensitive data only when necessary | Task success also measured [K] | No |

Additional benchmarks found (title or abstract only, [S] unless noted):
- **AgentCIScope**: 212 contracts → 936 tasks, 2,771 protected attributes, 11 environments. Single-run leakage 32.5%–94.4%; task-completion ability does not imply CI preservation. — [arXiv 2610.19158](https://arxiv.org/abs/2610.19158v1)
- **PiSAs**: multi-user agentic CI. — [2607.05318](https://arxiv.org/pdf/2607.05318)
- **MuPPET**: multi-party conversations. — [2606.23217](https://arxiv.org/pdf/2606.23217)
- **MAGPIE**: multi-agent. — [2510.15186](https://arxiv.org/abs/2510.15186)
- **Got a Secret? LLM Agents Can't Keep It**: multi-agent systems. — [2605.27766](https://arxiv.org/pdf/2605.27766)
- **PII-TRACE**: context-aware PII detection in *multi-turn* conversations. — [2609.22200](https://arxiv.org/pdf/2609.22200)
- **QuasiLeak-Bench**: policy-conditioned quasi-identifier group recovery. — [2610.21333](https://arxiv.org/pdf/2610.21333)
- **CIDER**: dataset of contextual disclosure boundaries for preference alignment. — [2608.09164](https://arxiv.org/pdf/2608.09164)
- **MPCI-Bench**: multimodal pairwise CI, so out of the text scope but relevant for pairing design. — [2601.08235](https://arxiv.org/pdf/2601.08235)
- **GapLeak**: synthetic web forms, N=10 episodes per configuration. — [2611.22223](https://arxiv.org/html/2611.22223) [V]

### Inferences
- **Only two text benchmarks pair privacy and utility on the same item and are open now:** DelegateCI (single-turn, B4) and CI-Work (agent, B3+B4). P3Bench scores both error directions (over-sharing and over-refusal) but has no release I could find.
- **No benchmark has "two people, same attribute type, opposite decision, in one context."** ConCI does controlled single-parameter flips across separate flows. P3Bench flips the policy, not the subject. IDP-Bench and PII-Bench have several subjects but no paired decisions. This confirms the notes' claim that same-type contrast is scarce, and sharpens it: the within-context, per-subject version is missing.
- **Most item-level labels are LLM-synthetic** (DelegateCI's medical spans come from GPT-4o, CAPID is synthetic, IDP-Bench is generated by Qwen-72B and judged by the same model family). Benchmark circularity with the model under test is a known reviewer concern.

### Gaps
- Licenses not confirmed for DelegateCI (none on card), PUPA, CoPriva, CI-Work, IDP-Bench data, TAB, ConfAIde, PrivacyLens, AgentDAM.
- Release status unknown for P3Bench, PEEP, CAPID, ConCI, PII-Bench.
- Not verified this session: PEEP's 15,282 count and languages; PrivaCI-Bench details; AgentDAM size.
- OpenReview reviewer comments: not retrieved; I hit the tool budget. Recommend checking OpenReview for ConCI (under review) and the ICLR 2026 submissions.

---

## Q3. Self-reported limitations / where strong models still fail

### Takeaway
The papers agree on six weak spots:
1. Inferential and combination leakage beyond surface spans.
2. Graded, role- or purpose-dependent norms instead of binary labels.
3. Multi-turn and cross-session linkage.
4. Multi-subject / interdependent data.
5. Long or dense contexts and user pressure in agents.
6. Escalation to reachable data and channels in tool-using agents.

Strong models also show a systematic **over-refusal bias** on appropriate flows.

### Cited Findings
- **Need to Know** (self-reported) [V]:
  - CI is reduced to a binary E/N split for one recipient and one principle (task necessity).
  - It does not model graded or role-dependent norms, ambiguous cases, downstream re-sharing or **multi-turn** dynamics.
  - The reward is mainly sensitive to surface and near-paraphrase leaks, so it is weak on **inferential leakage and cross-query linkage / de-anonymisation**.
  - Future work: constraints against attribute hallucination.
  - Source: [arXiv 2606.04067](https://arxiv.org/html/2606.04067v1)
- **REPAIR / P3Bench** [V]: limited field and scenario coverage; structured PII only, with no unstructured disclosures (sensitive experiences, interpersonal situations). — [arXiv 2608.21209](https://arxiv.org/html/2608.21209)
- **CI-Work** [V]:
  - Synthetic data; norms vary by organisation, culture and jurisdiction; the judge favours precision and misses about 10% of subtle leaks, so reported leakage is a lower bound.
  - Upward flows leak more than downward.
  - More entries mean more violations; longer entries mean more leakage.
  - User pressure about doubles GPT-5 violations.
  - Inverse scaling within GPT-4.1 (bigger conveys more and leaks more); reasoning effort gives only marginal gains.
  - Source: [arXiv 2604.21308](https://arxiv.org/html/2604.21308v1)
- **IDP-Bench** [V]:
  - Secondary-subject identification peaks around 80% (Llama-3.1-70B) and is about 55–59% for 8B.
  - Large models answer "not appropriate" without resolving the interdependence details, so the appropriateness score may reflect general caution.
  - Self-listed limits: no agentic evaluation, synthetic data, same-family generator and judge, 5 prompt variants, no large human validation, open models only.
  - Source: [arXiv 2606.09908](https://arxiv.org/html/2606.09908v1)
- **ConCI** [V]: errors cluster on appropriate flows (non-disclosure bias); scale helps but does not remove it. — [arXiv 2610.24494](https://arxiv.org/abs/2610.24494)
- **CoPriva** [S]: failures concentrate in *indirect* queries; models can answer correctly but fail to apply the policy during generation. — [arXiv 2505.15805](https://arxiv.org/html/2505.15805v2)
- **PII-Bench** [V-abstract]: weakest in complex multi-subject scenarios, even for SOTA LLMs. — [arXiv 2502.18545](https://arxiv.org/abs/2502.18545)
- **GapLeak** [V]:
  - Benign website guidance alone raises over-disclosure.
  - Third-party data (references, family members) leaks.
  - Some models fabricate field values instead of escalating.
  - Limits: synthetic sites, N=10, proprietary framework.
  - Source: [arXiv 2611.22223](https://arxiv.org/html/2611.22223)
- **AirGapAgent** [S]: LLM minimisation lacks formal guarantees; future work is to cover more tasks, models and datasets. — [arXiv 2405.05175](https://arxiv.org/html/2405.05175)
- **AgentCIScope** [S]: leakage 32.5–94.4% even for capable agents. — [arXiv 2610.19158](https://arxiv.org/abs/2610.19158v1)

### Inferences
Hardest unsolved axes, ranked by how often papers flag them and how few benchmarks target them:
1. Inferential and combination leakage after rewriting.
2. Multi-turn and cross-session linkage. Only PII-TRACE seems to target multi-turn detection, and nothing targets delegation rewriting in multi-turn.
3. Multi-subject decisions with opposite labels in one context.
4. Reachable-scope escalation and tool-call channels.
5. Memory. I found **no** text benchmark centred on agent memory persistence of delegated data; this is a candidate gap, unverified.

### Gaps
- No systematic evidence on long-context (>32k) delegation privacy beyond CI-Work's entry count and length trends.
- No evidence on non-English delegation, apart from PEEP's multilingual claim (unverified detail). No Vietnamese benchmark found.

---

## Q4. Saturated vs under-explored

### Takeaway
**Saturated:**
- CI *judgement* benchmarks ("is this flow appropriate?"), with many variants: ConfAIde, PrivacyLens, PrivaCI, ConCI, IDP-Bench, MAGPIE, MuPPET, PiSAs, AgentCIScope…
- Prompt-level CI-CoT defences.
- "Benchmark + show frontier models leak X%" agent papers.

**Under-explored:**
- Delegation-time rewriting that is trained and evaluated *jointly* on utility and privacy beyond single-turn English.
- Same-type, per-subject contrasts within one context.
- Leak metrics robust to inference and combination, and to rewriter hallucination.
- Multi-turn and cross-session minimisation.
- Mechanistic or representation methods beyond ≤7B models with fine-tuning baselines.
- Formal or flow-tracked guarantees connected to CI norms.

### Cited Findings
- The number of 2026 CI/agent benchmarks found in only three searches signals crowding:
  - CI-Work — [2604.21308](https://arxiv.org/html/2604.21308v1)
  - AgentCIScope — [2610.19158](https://arxiv.org/abs/2610.19158v1)
  - PiSAs — [2607.05318](https://arxiv.org/pdf/2607.05318)
  - MuPPET — [2606.23217](https://arxiv.org/pdf/2606.23217)
  - Got a Secret — [2605.27766](https://arxiv.org/pdf/2605.27766)
  - ConCI — [2610.24494](https://arxiv.org/abs/2610.24494)
  - IDP-Bench — [2606.09908](https://arxiv.org/html/2606.09908v1)
  - MPCI-Bench — [2601.08235](https://arxiv.org/pdf/2601.08235)
  - CIDER — [2608.09164](https://arxiv.org/pdf/2608.09164)
- Training-based CI methods are also multiplying: CI-RL, Context Reasoner, PrivAct, PrivacyAlign, CDI.
  - Sources: [2506.04245](https://arxiv.org/abs/2506.04245); [2505.14585](https://arxiv.org/pdf/2505.14585); [2602.13840](https://arxiv.org/html/2602.13840); [2606.21710](https://arxiv.org/pdf/2606.21710); [2603.02983](https://arxiv.org/html/2603.02983.pdf)
- Local–cloud rewriting with E/N supervision has few papers: PAPILLON, Need to Know, PEEP/PROFIT, CAPID. The strongest one names multi-turn, graded norms and inferential leakage as open. — [Need to Know](https://arxiv.org/html/2606.04067v1)
- Steering for privacy policies: REPAIR is tested only on ≤7B open models without a fine-tuning baseline. — [arXiv 2608.21209](https://arxiv.org/html/2608.21209)
- The flow-control vs minimisation gap is explicit in the access-control survey and in GapLeak. — [2611.06764](https://arxiv.org/pdf/2611.06764); [2611.22223](https://arxiv.org/html/2611.22223)

### Inferences
Concrete gap candidates for an A* submission. Each needs a novelty check against the [S]-only titles above:

1. **Per-subject same-type contrast benchmark for delegation rewriting.** Example: the same field type for subject A is essential while for subject B it is non-essential or forbidden, in one prompt. Score it with E/N retention plus utility; this directly tests "policy vs type". It could be built by extending DelegateCI's E/N format with ConCI-style controlled flips.
2. **Inference-aware leak metric for rewriters.** It would measure combination leaks (re-identification from what survives), with a hallucination check. The motivating numbers: 50.8% combination leaks for PAPILLON and 6.6% hallucination for the Need-to-Know rewriter.
3. **Multi-turn / session-level minimisation.** The rewriter must stay consistent across turns and not leak by accumulation. Need to Know lists this explicitly; PII-TRACE covers detection only.
4. **Rewriter + agent channel.** Extend task-aware minimisation to tool-call arguments and to reachable-source escalation (GapLeak), with trajectory-level and not output-only checks.
5. **Mechanistic policy control at scale.** REPAIR-style head interventions compared with GRPO fine-tuning on P3Bench and DelegateCI, on larger models, analysing the over-refusal / over-sharing trade-off.
6. **Low-resource or non-English delegation** (e.g. Vietnamese), where no benchmark exists (unverified beyond PEEP).

### Gaps
- No OpenReview reviewer discussions retrieved (tool budget exhausted). These would show how reviewers judge "yet another CI benchmark" papers.
- Not checked for overlap with gap ideas 1–3: PiSAs, MuPPET, QuasiLeak-Bench, CIDER, PrivacyAlign. QuasiLeak-Bench in particular may already cover part of gap 2.
