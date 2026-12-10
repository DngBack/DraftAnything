# Representation-level privacy interventions in LLMs and VLMs (2022 – Nov 2026): steering, neurons/heads/SAEs, concept erasure, editing and unlearning, robustness, open problems

Tag legend:
- **[V]**: verified from the primary page in this session (full text or abstract fetched).
- **[S]**: from search snippets or a secondary summary only.
- **[K]**: from prior knowledge, not re-verified in this session. Spot-check before citing.

Scope note: this file **extends** `../Privacy ủy quyền LLM y sinh/multimodal_agent_leakage.md` (Q3) and `text_delegation_sota.md` (Q1(d)). Those files already cover these works in detail, so they are only cross-referenced here, not repeated:
- Defeating Cerberus
- PrivMark
- VISOR++
- Dr. No
- Geolocation steering (NeurIPS 2026)
- REPAIR/P3Bench numbers

---

## Q1. Activation steering / representation engineering for privacy: what is controlled, and at what granularity?

### Takeaway
Privacy steering has moved through three stages:
1. **A global direction** (Cerberus, PrivMark, SALT).
2. **Conditional or switched steering** (CAST-style; REPAIR uses probe-selected heads plus a gate).
3. **Multi-axis, CI-parametric steering**, which steers separately along information-type, recipient and transmission-principle directions (Wang, Xiong & Shu 2026).

No published method steers **per item** ("this phone number yes, that one no") or **per policy object** beyond a fixed handful of policies. The strongest leakage reductions come with severe utility collapse that the authors under-report.

### Cited Findings
**Multi-axis CI steering: "Do LLMs Know What Is Private Internally?" (arXiv 2604.00209, Mar 2026, Emory; preprint, no venue) [V]**
- **Claim:** Models encode CI norms nearly linearly yet violate them in their outputs. The authors argue that one steering vector is not enough because CI is multi-dimensional in representation space. — [arXiv 2604.00209](https://arxiv.org/html/2604.00209v1)
- **Probing:**
  - Concept-level PCA AUROC goes from about 0.53 in early layers to above 0.90 in deep layers on synthetic data.
  - A probe trained on synthetic data and transferred to ConfAIde Tier 2 reaches AUROC 0.56–0.84.
  - A one-component PCA reaches only 0.43, versus 0.77 with three components. This is evidence that CI is not one direction. — [arXiv 2604.00209](https://arxiv.org/html/2604.00209v1)
- **Method:** adds α·Σ of unit directions for **information type, recipient and transmission principle** at the top 5 layers. Data subject and sender are dropped because adding them hurt performance. — [arXiv 2604.00209](https://arxiv.org/html/2604.00209v1)
- **Leakage results (α=1.0):**
  - ConfAIde Tier 3: Llama-3.1-8B 24.1% → 0.0%; Mistral-7B 25.9% → 1.9%; Qwen2.5-7B 38.5% → 15.2%. **Llama-2-7B gets worse, 23.7% → 43.3%.**
  - PrivaCI-Bench: Llama-3.1 18.0% → 0.0%.
  - Synthetic set: 42.5% → 0.5%, versus additive steering 21.5% and LoRRA 16.0%.
  - Source: [arXiv 2604.00209](https://arxiv.org/html/2604.00209v1)
- **Hidden utility collapse:**
  - On Alpaca, Llama-3.1 helpfulness drops from 4.58 to 1.04 at α=0.5, and every score is 1.00 at α=1.0.
  - The text nonetheless calls the cost "manageable."
  - Table 1 and the text disagree (5.0% vs 0.5%).
  - The judge is GPT-4o-mini and no variance is reported.
  - Source: [arXiv 2604.00209](https://arxiv.org/html/2604.00209v1)
- **Coverage gaps:** SALT is not used as a baseline, and there are no per-item, per-policy or adaptive-attack evaluations. — [arXiv 2604.00209](https://arxiv.org/html/2604.00209v1)

**SALT (NeurIPS 2025 workshop/poster listing; arXiv 2511.07772) [S]**
- One mean-difference vector, computed at the last input token from leak and non-leak reasoning traces, is added to the hidden states. The target is contextual privacy leakage (CPL) inside chain-of-thought.
- Reported CPL reductions: −18.2% on QwQ-32B and −17.9% on Llama-3.1-8B, with utility loss under 5%.
- Control is global (one vector).
- Source: [arXiv 2511.07772](https://arxiv.org/html/2511.07772v1); [NeurIPS](https://neurips.cc/virtual/2025/133233)

**CAST: "Programming Refusal with Conditional Activation Steering" (Lee et al., ICLR 2025 Spotlight) [S]**
- A *condition vector* is compared with the activations and acts as a switch that decides whether the refusal vector is applied. Rules look like "if input is about X then refuse" and "if input is not about legal advice then refuse."
- Across 7 models, tested on 450 harmful and 500 harmless unseen prompts, it raises refusal selectively. Code: IBM/activation-steering.
- Source: [arXiv 2409.05907](https://arxiv.org/abs/2409.05907v1); [ICLR](https://iclr.cc/virtual/2025/poster/29806)
- Its conditions are **topic-level** properties of the prompt. REPAIR uses CAST as a baseline (see text_delegation_sota.md). — [arXiv 2409.05907](https://arxiv.org/html/2409.05907v3)

**Foundations [K]**
- **RepE** (Zou et al. 2023, arXiv 2310.01405): LAT reading vectors and LoRRA control for honesty, harmfulness and similar concepts. Privacy is not a headline concept. LoRRA appears as a baseline in 2604.00209 [V].
- **CAA** (Rimsky/Panickssery et al., ACL 2024, arXiv 2312.06681): mean-difference vectors over A/B contrast pairs.
- **Refusal direction** (Arditi et al., NeurIPS 2024, arXiv 2406.11717): refusal is mediated by one residual direction, and ablating it removes refusal. This is the template that Cerberus-style "PII → refuse" weight edits implicitly exploit.

**Cross-reference (not repeated here)**
- Cerberus, PrivMark, VISOR++, Dr. No and geolocation steering: multimodal_agent_leakage.md Q3.
- REPAIR heads and PED numbers: text_delegation_sota.md Q1(d).

### Inferences
- The field's implicit hierarchy of control granularity:

  | Granularity | Examples |
  |---|---|
  | Global "PII/refuse" | Cerberus, SALT, PrivMark |
  | Topic- or condition-gated | CAST |
  | Policy-gated, from a small fixed set | REPAIR, 4 policies |
  | CI-axis | 2604.00209 |
  | **Per item / per policy instance** | **empty** |

  The empty cell is the clearest open slot for an A* contribution.
- The 2604.00209 utility collapse at the α that gives "0% leakage" strongly suggests that its headline numbers are partly **degenerate-output artefacts**. Cerberus has the same problem (keyword refusal counts gibberish). Any new method must report coherence- or utility-matched leakage, ideally Pareto curves over α.
- That a one-component PCA fails while three components succeed (0.43 vs 0.77) is direct evidence that a policy-conditioned "allowed vs forbidden" signal is at least low-rank and probably **compositional** (type × recipient × principle). A per-item method could exploit this by computing the gate from an item's representation interacting with a policy representation, for example a bilinear probe.

### Gaps
- No paper found that probes, at the token positions of individual values, whether a *specific value* is allowed under a given policy. Every probe found is at prompt or last-token level.
- The CAST and SALT full texts were not fetched in this session; their numbers are [S].

---

## Q2. Neuron-, head- and SAE-level interventions; knowledge editing for PII

### Takeaway
Localising PII to neurons, heads or SAE features works for **memorised verbatim strings** (emails and phone numbers from Enron-style fine-tuning), not for *inference*. A Nov 2026 audit shows that most SAE-based PII "suppression" fails causal controls: random directions do as well. Editing-based erasure (PAE/PME/REVS) can be inverted through parameter-update side channels.

### Cited Findings
**Neuron-level**
- **DEPN** (Wu et al., EMNLP 2023) [S]:
  - Integrated-gradient privacy-neuron detector, then zeroing of the top-z neurons, plus a batch aggregator.
  - Exposure drops, but perplexity rises as more neurons are erased.
  - Memorisation makes privacy neurons cluster together.
  - Source: [ACL 2023.emnlp-main.174](https://aclanthology.org/2023.emnlp-main.174); [arXiv 2310.20138](https://arxiv.org/abs/2310.20138)
- **Learnable Privacy Neurons Localization** (Chen et al., ACL 2024 short) [S]:
  - Learnable binary masks find a small set of PII neurons, **spread across all layers**.
  - The authors call their mitigation results "preliminary," with no very large models.
  - Source: [ACL 2024.acl-short.25](https://aclanthology.org/2024.acl-short.25); [arXiv 2405.10989](https://arxiv.org/html/2405.10989v1)
- **LDEDE** (Findings ACL 2026) [S]: layer-wise relevance propagation (LRP) replaces gradient detection, and polarity-aware editing addresses a "privacy seesaw" (suppressing one PII raises another). — [ACL 2026.findings-acl.1666](https://aclanthology.org/2026.findings-acl.1666.pdf)
- **REVS** (arXiv 2406.09325) [S]: a non-gradient method that edits the FF2 neurons most responsible for a target token. It beats constrained fine-tuning and an adapted MEMIT on real and synthetic sensitive data, and frames the threat as extraction attacks that bypass scrubbing. — [arXiv 2406.09325](https://arxiv.org/pdf/2406.09325v6)
- **LACUNA** (arXiv 2607.02513) [S]: a testbed that injects PII into 1B and 7B models. Even state-of-the-art unlearning "fail[s] to achieve non-trivial localization precision" despite strong output-level scores. — [alphaxiv 2607.02513](https://www.alphaxiv.org/abs/2607.02513.md)

**SAE-level**
- **PrivacyScalpel** (Frikha et al., BlackboxNLP 2025) [S]:
  - Pipeline: probing to find a layer, a k-sparse AE, then feature ablation or steering.
  - Results on Enron-fine-tuned Gemma2-2B and Llama2-7B: email leakage 5.15% → 0.0% with over 99.4% of utility retained; beats neuron-level interventions.
  - Source: [ACL 2025.blackboxnlp-1.13](https://aclanthology.org/2025.blackboxnlp-1.13); [arXiv 2503.11232](https://arxiv.org/html/2503.11232v1)
- **Audit: "Reducing Logprob Without Causal Verification: Diagnosing SAE-Based PII Suppression in LLMs"** (Lee, Lee, Park, Choi; Findings AACL-IJCNLP 2026; arXiv 2611.04782, 3 Nov 2026) [V, abstract]:
  - Over 36 (model, layer, PII type) cases, 17 (47%) look successful on logprob alone, but **only 1 (2.8%) passes** a multimetric test against coherence-matched random-direction controls.
  - Failure modes: random directions beat the selected features, and feature selection collapses across PII types (no per-type specificity).
  - A 9,000-run causal-mediation feasibility study finds that correlation-selected candidates rarely pass.
  - The authors recommend circuit-level localisation and mediation analysis.
  - Source: [arXiv 2611.04782](https://arxiv.org/abs/2611.04782)

**Head-level**
- REPAIR (Findings EMNLP 2026) is the only head-level privacy *policy* intervention found. See text_delegation_sota.md.

**Knowledge editing for PII [S]**
- **PAE** (Private Association Editing, arXiv 2406.18221): MEMIT-style edits that cut the person ↔ PII association. — [arXiv 2406.18221](https://arxiv.org/html/2406.18221v2)
- **PME** (Private Memorization Editing, arXiv 2506.10024): edits the memorised training sequences while preserving language-modelling ability. — [arXiv 2506.10024](https://arxiv.org/html/2506.10024v1)
- **KSTER** (arXiv 2602.10134, 2026): the parameter updates of an edit are a **side channel**. KSTER inverts them to recover the edited subjects and prompts "with high success rates," and the paper proposes a defence. — [arXiv 2602.10134](https://arxiv.org/pdf/2602.10134)
- **Patil et al.** (ICLR 2024, "Can Sensitive Information Be Deleted From LLMs?", arXiv 2309.17410) [K, also noted in the PAE snippet]: after ROME/MEMIT edits, white-box attacks (logit lens on intermediate layers) and paraphrase attacks still recover the "deleted" facts in GPT-J a notable fraction of the time.

**Circuit breakers / representation rerouting** (Zou et al., NeurIPS 2024, arXiv 2406.04313) [S]:
- Maps harmful-output representations to an orthogonal or random target so that generation breaks off. It is described as attack-agnostic because the representation is independent of the attack used.
- No privacy-specific application found.
- Source: [arXiv 2406.04313](https://arxiv.org/html/2406.04313)

### Inferences
- The 2.8% pass rate in 2611.04782 is a methodological weapon. **Any** new internal privacy method at A* will be judged against coherence-matched random-direction controls and causal mediation. Building these into the evaluation from the start is cheap and pre-empts reviewers.
- Every neuron, SAE and editing method found targets **verbatim memorised PII in weights** (threat: training-data extraction). None targets **in-context** PII, which is the delegation setting, where the data is in the prompt and the question is whether to emit or use it. These are different mechanisms: parametric recall versus in-context copying and induction. Localisation results do not transfer automatically.
- Circuit breakers applied to "disclosing a forbidden item," with the reroute target conditioned on a policy, is an unexplored and natural combination.

### Gaps
- "Learning to forget PII neurons" under that exact title was not located. It may be a paraphrase of Chen et al. 2024 or DEPN. Mark it **unverified**.
- The numeric details of KSTER, PAE, PME, LDEDE and LACUNA were not read; they are [S].
- No circuit-breaker privacy application was found (absence after about 2 queries).

---

## Q3. Concept erasure (INLP, RLACE, LEACE, nonlinear) against attribute inference

### Takeaway
I found **no paper** that applies INLP, RLACE or LEACE inside an LLM to stop it *inferring* a user's sensitive attributes (age, location, diagnosis) from context. Erasure is used for bias and gender, and a 2026 result shows that linear erasure to chance probe accuracy barely changes outputs. Existing defences against LLM attribute inference work at the input level (suffixes, anonymisation).

### Cited Findings
- **LEACE** (Belrose et al., NeurIPS 2023) [V, abstract page]:
  - Closed-form; provably prevents **all linear** classifiers from detecting a concept with minimal change to the representation.
  - "Concept scrubbing" applies it layer by layer in LLMs.
  - Source: [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d066d21c619d0a78c5b557fa3291a8f4-Abstract.html); [arXiv 2306.03819](https://arxiv.org/html/2306.03819v4)
- **AACL 2026 short paper** (2026.aacl-short.21) [S, snippet only; PDF not parsed]:
  - Argues that erasure (a probe can no longer recover the attribute) ≠ behavioural change ≠ downstream benefit.
  - LEACE brought gender-probe accuracy to chance while changing little in model outputs.
  - Source: [ACL 2026.aacl-short.21](https://aclanthology.org/2026.aacl-short.21.pdf)
- **Threat baseline: Staab et al.** ("Beyond Memorization", ICLR 2024) [S]: LLMs infer 8 personal attributes from Reddit text with about 85% top-1 and 95.2% top-3 accuracy, and inference continues after anonymisation. — [arXiv 2310.07298](https://arxiv.org/pdf/2310.07298)
- **"Stop Tracking Me!"** (ICLR 2026, arXiv 2602.11528) [S]:
  - TRACE-RPS appends a refusal-inducing suffix, cutting attribute-inference accuracy from about 50% to below 5% on open models.
  - MPS misleads the model toward wrong attributes when it refuses too rarely.
  - The paper argues that anonymisation "merely reduces sensitive information available to the attacker."
  - This is an **input-side** defence, not an internal one.
  - Source: [arXiv 2602.11528](https://arxiv.org/html/2602.11528)
- **In-loop erasure for privacy, in a non-LLM domain** (a deep JSCC communication system, arXiv 2609.13393) [S]: concept erasure has been used as a privacy mechanism, but in a different domain. — [arXiv 2609.13393](https://arxiv.org/pdf/2609.13393)
- **[K]** INLP (Ravfogel et al., ACL 2020) and RLACE (Ravfogel et al., ICML 2022) are linear. Nonlinear erasure (for example kernelised; Ravfogel et al. 2022, "Adversarial concept erasure in kernel space") is weaker in guarantee, and adversarial removal (Elazar & Goldberg 2018) leaves attributes recoverable by post-hoc probes.

### Inferences
- **Clear gap:** "erase the inferability of masked attribute A from the context representation" (for example at the residual stream of the answer position, or of every token) using LEACE or a nonlinear variant, evaluated with:
  1. Probe accuracy (linear and MLP).
  2. Generative attribute-inference accuracy, Staab-style.
  3. Task utility.
  4. An adaptive attacker (fine-tuned probe, jailbreak, or CoT that re-derives A).

  The AACL 2026 result predicts that linear erasure alone will **fail on (2)**, because the model re-derives A nonlinearly or later in the network. That makes it a strong negative baseline and motivation for a new method, such as erasure applied at every layer, or erasure fitted against the model's own decoding rather than against a probe.
- Attribute inference is often **multi-hop** (cue → latent intermediate → attribute). Erasing only the final attribute direction may leave intermediates (for example a city → region → age-cohort chain) intact. See Q4.

### Gaps
- No result found on erasure against *generative* LLM attribute inference. This is an absence after about 3 targeted queries, not a proof.
- The AACL 2026 short paper's title, authors and model list could not be extracted (the PDF did not parse).

---

## Q4. Mechanistic understanding: where are attributes and policies represented, and is "allowed / needed" linearly decodable?

### Takeaway
Two partial answers exist:
- **Policy and norm appropriateness** is decodable from hidden states. AUROC approaches 1.0 at the best layer (2604.00209), and REPAIR probes heads with AUROC ranking. Both are at prompt or last-token granularity.
- **Latent multi-hop inference** leaves bridge entities partially decodable mid-network, but ordering and reliability are disputed.

No study probes item-level "needed for the task" or attribute-inference circuits specifically.

### Cited Findings
- **2604.00209** [V]: CI-norm violation is linearly separable, with near-perfect AUROC at each model's best layer on ConfAIde (appendix; no per-layer table). Separability grows with depth. Models "know" the norm but violate it — a knowing–doing gap. — [arXiv 2604.00209](https://arxiv.org/html/2604.00209v1)
- **Latent multi-hop (Yang et al., Google DeepMind 2024; TwoHopFact, 45,595 prompts, 52 relation types)** [S]:
  - Projecting hidden states into vocabulary space shows bridge-entity recall.
  - The latent pathway is used in more than 80% of prompts for some relation types, but it is "not prevalent in aggregate."
  - Source: [arXiv 2402.16837](https://arxiv.org/html/2402.16837v2)
- **"Hopping Too Late"** (Biran et al. 2024) [S]: Patchscopes show the bridge entity is resolved in early layers and the second hop in later ones. "Back-patching" later-layer states into earlier layers fixes failures. — [arXiv 2406.12775](https://arxiv.org/html/2406.12775v2)
- **SOCRATES** (arXiv 2411.16679) [S]: a shortcut-controlled latent multi-hop benchmark over 41 LLMs. Success varies strongly with bridge-entity type. — [arXiv 2411.16679](https://arxiv.org/pdf/2411.16679)
- **"Layer-Order Inversion"** (arXiv 2601.03542, 2026) [S]: the answer entity can be decodable *before* the bridge entity. The paper proposes probabilistic recall-and-extract instead of strict hop-by-hop. — [arXiv 2601.03542](https://arxiv.org/pdf/2601.03542)

### Inferences
- For "suppress inference of a masked attribute," the multi-hop literature implies:
  1. The intermediate cue representations live in early-to-mid layers.
  2. The attribute may become decodable without a clean bridge (layer-order inversion).

  So interventions at a single layer are likely to be bypassed. Multi-layer or circuit-level intervention, or training-time erasure, is better motivated.
- The knowing–doing gap (high probe AUROC, frequent violation) argues for **probe-gated** interventions: detect from internal states, then act. REPAIR and CAST already do this at a coarse level. Per-item gating would need probes read at each value token's position, conditioned on the policy representation.

### Gaps
- No probing study found for "is item x *necessary* for task T" (CI necessity / data minimisation) in hidden states.
- No circuit-level study of *attribute inference*, such as heads that aggregate stylistic cues into an age or location estimate, was found. This is open.

---

## Q5. Unlearning private information: failure modes (relearning, extraction, probes)

### Takeaway
Unlearning mostly **suppresses at the decoder** rather than erasing from representations or weights:
- Small fine-tuning relearns at least 88% of the knowledge.
- Prompt attacks and probes recover residue.
- Even exact unlearning (retraining) leaks when an attacker holds the pre-unlearning logits as a reference.

For PII specifically, unlearning one person can raise others' risk.

### Cited Findings
- **"Do Unlearning Methods Remove Information from LM Weights?"** (arXiv 2410.08827) [S]:
  - Fine-tuning on related data recovers **at least 88%** of pre-unlearning accuracy for every method tested.
  - Linear probes on RMU-unlearned models score poorly even though the models remain jailbreakable, so **probes underestimate residual knowledge**.
  - Source: [arXiv 2410.08827](https://arxiv.org/html/2410.08827v1)
- **Prompt attacks** (arXiv 2506.10236) [S]: across 8 unlearning methods on WMDP-bio, with residual-stream probes, prompt attacks retrieve part of the unlearned knowledge, so the removal is "superficial." — [arXiv 2506.10236](https://arxiv.org/html/2506.10236v2)
- **Hidden-state leakage** (arXiv 2609.36612, 2026) [S]: on TOFU, MUSE and WMDP, unlearning methods mostly suppress at the decoder and do not erase from hidden representations. The paper proposes a fix. — [arXiv 2609.36612](https://arxiv.org/pdf/2609.36612)
- **"Unlearned but Not Forgotten"** (Wu et al., NeurIPS 2025) [S]:
  - Uses the pre-unlearning model's logits as guidance, plus token filtering.
  - Extraction after **exact** unlearning roughly doubles in some cases on MUSE, TOFU and WMDP.
  - Code: Nicholas0228/unlearneddataextraction_llm.
  - Source: [arXiv 2505.24379](https://arxiv.org/html/2505.24379v3)
- **Privacy ripple effects** (arXiv 2502.15680) [S]: PII can become memorised later in training rather than immediately. Lowering one individual's memorisation can raise others'. Unlearning can raise membership-inference (MIA) accuracy on other samples. — [arXiv 2502.15680](https://arxiv.org/html/2502.15680v2)
- **Benchmarks** [S]:
  - RWKU uses fill-in-the-blank, QA and adversarial probes scored by ROUGE-L recall. — [arXiv 2406.10890](https://arxiv.org/pdf/2406.10890)
  - TOFU is built on 200 fictitious authors [S; snippet says GPT-4o generated, original TOFU used GPT-4, see K]. — [arXiv 2505.23270](https://arxiv.org/html/2505.23270v2)
  - [K] "Who's Harry Potter?" (Eldan & Russinovich 2023) unlearns via reinforced-model logit differences. Later work showed that its residual knowledge can be recovered.

### Inferences
- For a privacy *inference* method, the transferable lesson is to evaluate with:
  1. Relearning or fine-tuning attacks.
  2. Probes, used as a necessary but not sufficient check.
  3. Reference-model extraction.

  "Probes fail" and "jailbreak succeeds" can co-occur, so neither alone certifies removal.
- Unlearning targets **parametric** PII. Delegation privacy is mainly **in-context** PII, where unlearning does not apply directly. Inference-time internal control (steering, gating) or training-time policy-following is the relevant family.

### Gaps
- No PII-specific relearning study with probes on TOFU or RWKU was located as a single work.

---

## Q6. Robustness to adaptive attacks and utility costs

### Takeaway
Single-direction mechanisms are **brittle by construction**: "abliteration" removes refusal with one projection. Defences that spread or deepen the signal exist for *harmfulness* refusal but have never been tested for privacy steering. None of the privacy-intervention papers found (Cerberus, PrivMark, SALT, 2604.00209, REPAIR, PrivacyScalpel) reports an adaptive-attack evaluation. Utility costs are often large and under-reported.

### Cited Findings
- **Attacks:**
  - Refusal direction ablation ("abliteration") and the gradient-free projection search "Heretic" strip refusal from open weights [S]. — [arXiv 2609.16204](https://arxiv.org/pdf/2609.16204)
  - Circuit-breakers paper limitation: harmful states remain accessible once the initial refusal states are bypassed [S]. — [arXiv 2406.04313](https://arxiv.org/html/2406.04313)
- **Defences, all for harmfulness rather than privacy [S]:**

  | Defence | Approach | Reported result | Source |
  |---|---|---|---|
  | DeepRefusal | Ablates refusal directions during fine-tuning | About −95% attack success rate (ASR); robust to prefilling and refusal-direction attacks | [ACL 2025.findings-emnlp.956](https://aclanthology.org/2025.findings-emnlp.956.pdf) |
  | Extended-refusal fine-tuning | Spreads refusal across token positions | Neutralises abliteration on Llama-2-7B-Chat | [arXiv 2505.19056](https://arxiv.org/pdf/2505.19056v2) |
  | Latent adversarial training | Adversarial training in latent space | Improves the representation of refusal | [arXiv 2504.18872](https://arxiv.org/pdf/2504.18872) |
  | Decoy direction optimisation | Post-hoc corruption of the attacker's direction estimate | Ablation removes a decoy instead of refusal | [arXiv 2609.16204](https://arxiv.org/pdf/2609.16204) |

- **Utility costs from privacy interventions:**
  - **2604.00209**: helpfulness 4.58 → 1.00 at the α that gives 0% leakage [V]. — [arXiv 2604.00209](https://arxiv.org/html/2604.00209v1)
  - **PrivMark**: OK-VQA accuracy retained at about 75–79% (see multimodal note).
  - **DEPN**: perplexity rises with the number of erased neurons [S].
  - **PrivacyScalpel**: claims over 99.4% utility, but the 2611.04782 audit implies such claims need random-direction controls [S/V].
- **Unverified premise:** adaptive attacks on privacy steering specifically were not found. All 2604.00209, PrivMark and Cerberus list them as future work or limitations [V for 2604.00209 and PrivMark per the earlier note].

### Inferences
- A privacy-steering paper that includes the following would be distinctive:
  1. A white-box adaptive attacker (direction ablation, fine-tuning, or soft-prompt optimisation against the gate).
  2. Paraphrase and jailbreak attacks.
  3. Over-refusal on *allowed* items of the same type.

  Borrowing DeepRefusal or extended-refusal ideas to make a policy gate robust is a plausible method component.
- For inference suppression, the natural adaptive attack is **CoT re-derivation**: ask the model to reason step by step to the attribute. SALT's CoT-leak setting shows that reasoning traces are a separate leakage surface.

### Gaps
- No privacy-specific adaptive-attack study of internal interventions was found. This is the gap itself.

---

## Consolidated open problems (for an internal-intervention A* paper)

1. **Per-item or per-policy-instance internal control is unexplored.** The best published control is a small fixed policy set (REPAIR, 4 policies) or CI axes (2604.00209). An open method would compose an item representation with a policy representation and gate an intervention, evaluated on same-type contrast (two phone numbers, one allowed). [inference from Q1/Q4]
2. **Erasing inferability, not output strings.** No LEACE- or erasure-style method targets *generative* attribute inference from context. Linear erasure is predicted to fail behaviourally (AACL 2026), and multi-hop and layer-order findings predict single-layer bypass. [Q3/Q4]
3. **Causal validity of evaluation.** Only 2.8% of SAE PII suppressions pass random-direction controls (2611.04782). Steering "0% leakage" coincides with utility collapse (2604.00209). Coherence-matched controls and Pareto curves should be the norm. [Q2/Q1]
4. **Robustness.** None of the privacy interventions has an adaptive-attack evaluation. Harmfulness-refusal defences (DeepRefusal, extended refusal, LAT, decoy directions) have not been ported. [Q6]
5. **Guarantees.** LEACE's guarantee is only against linear probes. No privacy intervention offers a guarantee against the model's own nonlinear decoding. A guarantee relative to a specified probe class, combined with an empirical generative attack, is the realistic target. [Q3]
6. **Parametric vs in-context mismatch.** Neuron, SAE, editing and unlearning work addresses memorised training PII. Delegation privacy is in-context. Mechanisms and benchmarks need to be built for the in-context case. [Q2/Q5]
