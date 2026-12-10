# Privacy of Intermediate Representations When Delegating to LLMs: Inversion Attacks and Representation-Level Defenses (2019 – Nov 2026)

Tags: [V] = I fetched the primary abstract or venue page in this session. [S] = I saw only a search-result summary, so exact numbers are unverified. [K] = a well-known paper cited from prior knowledge without opening its URL this session. Many 2026 arXiv IDs (26xx.xxxxx) were seen only in search listings, so check dates and venues before citing them. This note fills the gap left by `Privacy ủy quyền LLM y sinh/evaluation_attacks_theory.md` (Q3 Gaps), which did not cover split, HE or MPC inference.

## Q1. Inversion attacks: what can be recovered from embeddings, hidden states, logits and KV cache?

### Takeaway
Every exposed intermediate representation of an LLM has been shown to be invertible in practice, often close to verbatim: sentence embeddings, hidden states at any depth, logits and next-token distributions, and the KV cache. "Depth gives a false sense of privacy." Even hidden states with permuted dimensions (STIP/PermLLM/Centaur-style obfuscation) were inverted almost perfectly. For any approach that sends hidden states instead of text, the burden of proof is therefore on the defense.

### Cited Findings
**Sentence and text embeddings**
- Song & Raghunathan (CCS 2020), "Information Leakage in Embedding Models", is the foundational work. It covers embedding inversion (recovering input words), attribute inference and membership inference on sentence embeddings. — [arXiv 2004.00053](https://arxiv.org/abs/2004.00053) [K]
- Pan et al. (S&P 2020), "Privacy Risks of General-Purpose Language Models", shows that keywords and attributes can be inferred from BERT/GPT-2 embeddings. — [IEEE S&P 2020](https://doi.org/10.1109/SP40000.2020.00095) [K]
- GEIA (Li, Xu, Song; ACL Findings 2023) is a generative embedding inversion attack. It decodes whole sentences with a GPT-2 decoder conditioned on the embedding, rather than recovering a bag of words. — [arXiv 2305.03010](https://arxiv.org/abs/2305.03010) [K]
- Vec2Text (Morris et al., EMNLP 2023) inverts embeddings iteratively with correct-and-re-embed steps. It recovers about 92% of 32-token inputs exactly from GTR embeddings [K for the number]. On MIMIC clinical-note embeddings it recovers full patient names. Its own limitations section admits that the noise defense was tested only against inverters trained on un-noised embeddings, and it leaves adaptive attacks to future work. — [arXiv 2310.06816](https://arxiv.org/abs/2310.06816) [S]
- A Vec2Text reproduction and dense-retrieval threat study reports that training the attack needs only (text, embedding) pairs, not the encoder's parameters. — [arXiv 2402.12784](https://arxiv.org/html/2402.12784) [S]
- ALGEN (Chen, Xu, Bjerva; ACL 2025) is a few-shot inversion attack. It aligns the victim embedding space to the attacker's space and then generates text. It transfers across domains and languages, and the authors report that none of the defenses they examined are effective against it. — [arXiv 2502.11308](https://arxiv.org/abs/2502.11308) [S]

**Logits and output distributions**
- "Language Model Inversion" (Morris, Zhao, Chiu, Shmatikov, Rush; ICLR 2024) reconstructs hidden prompts from next-token probability vectors. This matters for delegation because what the server returns also leaks. — [arXiv 2311.13647](https://arxiv.org/abs/2311.13647) [K]

**Hidden states in split inference and split fine-tuning**
- Dong, Meng, Chen, Liu, Zhu, Li (USENIX Security 2025), "Depth Gives a False Sense of Privacy: LLM Internal States Inversion".
  - Attacks: four. Two are white-box optimization attacks (one for shallow and one for deep internal states), one is a black-box attack that relies on transferability from a source model to a derived model, and one is generation-based and treats inversion as translation.
  - Main result: a 4,112-token medical consulting prompt is recovered from a middle layer of Llama-3 with 86.88 token F1.
  - Scope: 6 LLMs, with medical-consulting and coding prompts.
  - Defenses: four practical defenses were evaluated, and none of them fully prevents inversion. The abstract notes that inputs with high semantic similarity can still be recovered even when the defense significantly sacrifices downstream quality. — [USENIX](https://www.usenix.org/conference/usenixsecurity25/presentation/dong-tian) [V]; [PDF](https://donnod.github.io/assets/papers/sec25_dong.pdf)
- BiSR (arXiv 2409.00960), "Unveiling the Vulnerability of Private Fine-Tuning in Split-Based Frameworks for LLMs: A Bidirectionally Enhanced Attack". It attacks both the forward activations and the backward gradients of split fine-tuning. It combines a learned inversion model with optimization-based refinement, and uses pretrained weights as a prior. The authors report that it still reconstructs data under three defenses. — [arXiv 2409.00960](https://arxiv.org/abs/2409.00960) [S]
- "Model Inversion in Split Learning for Personalized LLMs: New Insights from Information Bottleneck Theory" (arXiv 2501.05965). It uses mutual information to analyze how much information survives through transformer blocks. It proposes a two-stage decoder-based recovery attack and reports more than 60% improvement over prior state of the art for deep splits. — [arXiv 2501.05965](https://arxiv.org/abs/2501.05965) [S]
- Fan, Liu, Wang, Chen (accepted to ACM CCS'26), "What Does the Server See?" (arXiv 2605.23158).
  - Attack: ActInv, which matches activations. It gives high-fidelity reconstructions even under Gaussian noise injection and activation sparsification.
  - Finding: leakage is strongly layer-dependent. The paper defines a Perturbation Amplification Factor (PAF) that measures how resistant a layer is to reconstruction.
  - Defense: PriPert, which chooses perturbation directions to maximize reconstruction error. The abstract does not say whether it was tested against an adaptive attacker. — [arXiv 2605.23158](https://arxiv.org/abs/2605.23158) [V]
- PIDI (Gu et al., arXiv 2606.14210), "From Prompts to Responses". It reconstructs both the client's prompts and the model's responses in a Split-LLM setting, building on SIP (Chen et al. 2024). It also proposes a defense, ADMI. — [arXiv 2606.14210](https://arxiv.org/abs/2606.14210) [S]
- Gradient-based inversion of last-layer per-token hidden states in decoder-only LMs, scored by exact token recovery. — [arXiv 2607.00852](https://arxiv.org/pdf/2607.00852) [S]
- "What Gradients Add to Text Leakage in Split Language Models" (arXiv 2610.04128) measures leakage per token and per document. It calls BiSR the closest prior work. — [arXiv 2610.04128](https://arxiv.org/pdf/2610.04128) [S]
- Attribute inference from intermediate representations in distributed LLM inference (ACL Findings 2026). It infers sensitive attributes from intermediate representations alone, without full-model access or the auxiliary data that earlier attacks assumed. I could not extract the full text: the PDF was fetched but no text extractor was available, so I have no numbers. — [ACL Anthology 2026.findings-acl.1172](https://aclanthology.org/2026.findings-acl.1172.pdf) [S]

**Permuted or obfuscated hidden states**
- Thomas, Pal, Goldblum et al. (arXiv 2505.18332), "An Attack to Break Permutation-Based Private Third-Party Inference Schemes for LLMs". It recovers prompts from hidden states with near-perfect accuracy on Gemma-2 and Llama-3.1, across layers and across three permutation variants. It breaks the security premises of PermLLM, STIP and Centaur.
  - How it works: hidden states of different token sequences almost never collide. Sorting the values in each dimension undoes the shuffle, and the attacker then matches candidates token by token using the model's own likelihoods.
  - Defenses tested: 4- and 8-bit quantization does not stop the attack. The authors suggest that calibrated noise might help. — [arXiv 2505.18332](https://arxiv.org/html/2505.18332v1) [S]
- The follow-up "Hidden No More" (ICML 2025) reports that the attack remains effective against permutation and noise defenses. It proposes Cascade, which shards the prompt along the sequence dimension across nodes. — [ICML 2025 poster](https://icml.cc/virtual/2025/poster/45330) [S]

**KV cache**
- KV-cache timing side channels in multi-tenant serving. Per-token cache hits are detected with about 0.99 accuracy, which lets an attacker steal system prompts token by token. Numbers differ across versions: one reports about 234 queries per token at 92.3% accuracy, a later one about 112.7 queries per token at 89.0%. A "peeping neighbor" variant infers other users' requests. — [arXiv 2409.20002](https://arxiv.org/abs/2409.20002) [S]
- "I Know What You Asked" (NDSS) describes prompt leakage through KV-cache sharing. — [NDSS PDF](https://www.ndss-symposium.org/wp-content/uploads/6A-f1772-zhang.pdf) [S]
- OptiLeak uses reinforcement learning to cut attack cost by 12.48× in requests per token. — [arXiv 2602.20595](https://arxiv.org/html/2602.20595) [S]
- "Shadow in the Cache" (arXiv 2508.09442) attacks the KV cache directly with three methods: inversion, collision (a nearest-token search over cache entries) and injection. The direct inversion attack depends on MHA and on layer 0, so it is limited on modern deep LLMs. Collision attacks avoid that limit. — [arXiv 2508.09442](https://arxiv.org/pdf/2508.09442) [S]

### Inferences
- The threat model for "delegate hidden states instead of text" has to assume a learned, model-aware inverter. Because the server hosts the remaining layers, it knows or can approximate the weights, which is white-box or near white-box access. An argument from depth ("deep layers are abstract") is refuted by Dong et al. and by 2501.05965.
- Attacks have moved from recovering tokens to recovering attributes (ACL Findings 2026). Attribute recovery is the more relevant threat in biomedical settings: a diagnosis can be inferred even when the exact text is not.

### Gaps
- I found no systematic cross-paper benchmark of hidden-state inversion with a common model, layer and metric. Token F1, BLEU and exact match are mixed across papers.
- I did not obtain numbers for the ACL Findings 2026 attribute-inference paper, nor detailed results for PIDI or BiSR.

## Q2. Representation-level defenses: what exists, with what guarantees and costs?

### Takeaway
Defenses fall into six families:
1. Noise or DP on embeddings and hidden states (DP-Forward, SnD, PriPert).
2. Learned obfuscation, adversarial training or mutual-information training (TextObfuscator, Eguard, adversarial removal, MixGuard, ADMI).
3. Algebraic or symmetry obfuscation (permutation schemes, which are broken, and orthogonal equivariance with ConjFormer, which is new).
4. Concept and attribute erasure (INLP, LEACE, SPLICE).
5. Cryptographic inference (HE/MPC: tens of seconds to minutes per token at 7–8B).
6. TEEs.

Only DP-type methods carry formal guarantees, and those are local-DP guarantees whose ε is either large or costly in utility. Learned defenses are mostly evaluated against inverters fixed in advance. Algebraic obfuscation has a poor track record.

### Cited Findings
**DP and noise**
- DP-Forward (Du, Yue, Chow, Wang, Huang, Sun; CCS 2023).
  - Method: adds analytic matrix-Gaussian noise to the embedding matrices in the forward pass, giving local DP for both training and inference inputs.
  - Results: average success of embedding inversion falls by up to 88 percentage points and of sensitive-attribute inference by up to 41pp. DP-SGD fails against both attacks. Utility is up to 7.7pp better than DP-SGD at moderate ε, with 3× lower time and memory.
  - Setup: BERT on SST-2, IMDb and QQP, with authorship as the sensitive attribute. — [arXiv 2309.06746](https://arxiv.org/abs/2309.06746) [S]; [DBLP](https://dblp.uni-trier.de/rec/conf/ccs/DuYC0H023.html)
- Split-and-Denoise / SnD (Mai et al., ICML 2024).
  - Method: the client runs only the token-embedding layer, adds local-DP noise, and sends the result. A denoiser pretrained on public data with synthetic noise runs on the client and cleans the returned output embeddings. The LLM stays frozen.
  - Results: more than 10% average improvement over DP baselines at equal budget.
  - Motivation: the authors chose perturbation because HE is too costly for large transformers. — [arXiv 2310.09130](https://arxiv.org/abs/2310.09130); [PMLR v235](https://proceedings.mlr.press/v235/mai24a.html) [S]
- PriPert (CCS'26) uses activation perturbation with directions chosen per layer by the PAF. Plain Gaussian noise and sparsification are shown to be weak against ActInv. — [arXiv 2605.23158](https://arxiv.org/abs/2605.23158) [V]
- Concept-aware embedding privacy (arXiv 2602.07090) argues that isotropic DP noise across all dimensions degrades utility badly. It proposes noising only the dimensions tied to sensitive concepts, such as medical conditions. — [arXiv 2602.07090](https://arxiv.org/html/2602.07090) [S]
- TextCrafter (arXiv 2509.17302) reports that one-shot Gaussian noise is "soon filtered by adaptive attackers" and that isotropic local DP still hurts utility. It proposes a learned, geometry-aware perturbation, evaluated against Vec2Text. — [arXiv 2509.17302](https://arxiv.org/pdf/2509.17302v5) [S]

**Learned obfuscation, adversarial training and mutual information**
- Adversarial removal of demographic attributes from text representations is incomplete. A post-hoc probe recovers attributes that the training-time adversary appeared to have removed. (Elazar & Goldberg, EMNLP 2018; Coavoux et al., EMNLP 2018, "Privacy-preserving Neural Representations of Text".) — [arXiv 1808.06640](https://arxiv.org/abs/1808.06640); [arXiv 1808.09408](https://arxiv.org/abs/1808.09408) [K]
- TextObfuscator (ACL Findings 2023) perturbs clustered word representations so that each word is indistinguishable from functionally similar words. It adds no inference cost and evaluates task utility. I found no evidence that it has been evaluated against adaptive inverters. — [ACL Anthology 2023.findings-acl.337](https://aclanthology.org/2023.findings-acl.337) [S]
- Eguard (AAAI; arXiv 2411.05034) is a transformer projection network trained with text mutual-information optimization. It blocks more than 95% of token inversion and keeps more than 98% task consistency across 7 embedding models plus OpenAI embeddings. It claims robustness to adaptive attacks in the authors' own evaluation, and I did not find it tested against ALGEN. — [arXiv 2411.05034](https://arxiv.org/abs/2411.05034); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/40876) [S]
- MixGuard ("The Art of Mixology", arXiv 2606.16801) applies mixup-based obfuscation in split learning. It evaluates an adaptive attacker who knows the mechanism and trains an inverse model offline or online. — [arXiv 2606.16801](https://arxiv.org/pdf/2606.16801) [S]
- PrivDFS ("From Split to Share", arXiv 2508.04346) shares distributed features. It admits that protection weakens when the adversary has auxiliary data or can make repeated adaptive queries. — [arXiv 2508.04346](https://arxiv.org/html/2508.04346v1) [S]
- ADMI, proposed alongside the PIDI attack, is claimed to defend against PIDI and other inversion attacks. — [arXiv 2606.14210](https://arxiv.org/abs/2606.14210) [S]

**Algebraic and symmetry obfuscation**
- Permutation-based schemes (PermLLM, STIP, Centaur) were broken by Thomas et al., as described in Q1. Centaur's own analysis had argued that cracking the permutation is hard, and the attack refutes that analysis. — [arXiv 2505.18332](https://arxiv.org/html/2505.18332v1); [CENTAUR arXiv 2412.10652](https://arxiv.org/pdf/2412.10652); [PermLLM arXiv 2405.18744](https://arxiv.org/pdf/2405.18744) [S]
- ConjFormer (Yukhimchuk, Shulga, Kolar, Takáč; arXiv 2606.16461, June 2026).
  - Method: the client multiplies embeddings by a secret orthogonal matrix. The transformer is made exactly O(d)-equivariant through scalar RMSNorm and blockwise orthogonal conjugation of the weights, so the server can run in the rotated basis.
  - Results: on GPT-2 and Llama-3.2-1B fine-tuned on PubMed, top-10 token recovery falls from more than 35% to at most 1.3%, and perplexity rises by 0.4%.
  - Limits: it is evaluated against nearest-neighbor inversion only. The abstract reports no latency figures. — [arXiv 2606.16461](https://arxiv.org/abs/2606.16461) [V]

**Concept and attribute erasure**
- INLP (Ravfogel et al., ACL 2020) and LEACE (Belrose et al., NeurIPS 2023) are linear concept erasure methods. LEACE provably prevents every *linear* classifier from recovering the concept with minimal change to the representation. Neither gives guarantees against non-linear probes or generative inverters. — [arXiv 2004.07667](https://arxiv.org/abs/2004.07667); [arXiv 2306.03819](https://arxiv.org/abs/2306.03819) [K]
- SPLICE (arXiv 2506.10703) removes a concept while exactly preserving its covariance with a target label. It is the closest thing to "task-conditioned" erasure, but it is linear. — [arXiv 2506.10703](https://arxiv.org/abs/2506.10703v1) [S]

**Cryptographic and hardware baselines (for cost comparison)**
- PUMA (MPC): LLaMA-7B takes about 5 minutes per token for an 8-token prompt (about 200 s, about 1.8 GB of communication). BumbleBee needs more than 13 minutes for the same setting. — [arXiv 2307.12533](https://arxiv.org/abs/2307.12533) [S]
- HE (CKKS) and hybrid protocols at 7–8B:
  - About 33 s per output token for generation with Llama-2-7B on 8×RTX-4090, encrypting only the last 128 of up to 4096 tokens (CryptoLab preprint).
  - NEXUS: about 51.84 s per token for Llama-3-8B on 4×A100.
  - Pure FHE: about 134–295 s for Llama-3-8B on 8×B200 or 8×H100.
  - The hardware and settings differ, so these numbers are not directly comparable. — [arXiv 2601.18511](https://arxiv.org/html/2601.18511v1); [arXiv 2602.08798](https://arxiv.org/pdf/2602.08798v2) [S]
- TEEs (GPU confidential computing, such as H100 CC mode) are commonly described as having low overhead. I did not verify an overhead figure in this pass. Side channels are the known residual risk [K, unverified].

### Inferences
- Cost ordering (inference): perturbation and obfuscation are nearly free; TEEs are low overhead, unverified; HE and MPC are 10²–10⁴× slower. That ordering is why representation-level defenses are attractive for delegation, and it is also why they are weak: they give no cryptographic guarantee.
- Formal guarantees exist only for:
  - local DP on embeddings (DP-Forward, SnD), whose ε is per-token or per-embedding and hard to interpret at the semantic level;
  - linear guardedness (LEACE);
  - Fisher-information bounds on unbiased reconstruction error (ReFIL; FSInfo).

  None of these covers a non-linear generative inverter with priors on attribute leakage.

### Gaps
- I did not retrieve the exact ε values or models used in SnD, nor latency figures for ConjFormer, Eguard or TextObfuscator.
- "PrivInfer" could not be confirmed as a specific paper in this pass, so it is flagged as unverified.

## Q3. Evaluation against adaptive, learned or LLM-based inverters, and formal bounds

### Takeaway
The adaptive-evaluation record is poor. Defenses tested only against fixed inverters, including Vec2Text's own noise test, permutation schemes and Gaussian noise, fail once attackers adapt: they train on defended representations, use model likelihood priors or use few-shot alignment. A few 2025–26 papers (Eguard, MixGuard, TextCrafter) report adaptive tests, but all are self-evaluations. Formal bounds are limited to local DP, Fisher-information error bounds and mutual-information analyses, and none is tight for LLM-based inverters.

### Cited Findings
- Vec2Text's noise defense was evaluated only against inverters trained without noise. Adaptive attacks are explicitly left open. — [arXiv 2310.06816](https://arxiv.org/abs/2310.06816) [S]
- Gaussian noise is "soon filtered by adaptive attackers". — [TextCrafter arXiv 2509.17302](https://arxiv.org/pdf/2509.17302v5) [S]
- ActInv reconstructs inputs despite Gaussian noise and sparsification. — [arXiv 2605.23158](https://arxiv.org/abs/2605.23158) [V]
- None of Dong et al.'s four defenses fully prevents inversion. — [USENIX 2025](https://www.usenix.org/conference/usenixsecurity25/presentation/dong-tian) [V]
- BiSR still reconstructs data under three defenses. — [arXiv 2409.00960](https://arxiv.org/abs/2409.00960) [S]
- Permutation attacks survive quantization, and "Hidden No More" reports that they survive noise defenses too. — [arXiv 2505.18332](https://arxiv.org/html/2505.18332v1); [ICML 2025](https://icml.cc/virtual/2025/poster/45330) [S]
- ALGEN reports that none of the defenses it examined work. — [arXiv 2502.11308](https://arxiv.org/abs/2502.11308) [S]
- Self-reported adaptive robustness: Eguard [S]; MixGuard, with an offline and online adaptive inverse model [S]. PrivDFS admits it degrades under adaptive queries [S]. — links in Q2.
- Fisher information:
  - Maeng et al. (NeurIPS 2022) bound the reconstruction error of an *unbiased* attacker by Fisher information leakage and enforce a target level with ReFIL. The experiments are on images. — [arXiv 2209.10119](https://arxiv.org/abs/2209.10119) [S]
  - FSInfo (arXiv 2504.10016, rev. Nov 2025) is a training-free metric that gives average- and worst-case lower bounds on reconstruction error. It reportedly correlates with data-reconstruction-attack performance on image, tabular and text data. — [arXiv 2504.10016](https://arxiv.org/abs/2504.10016v2) [S]
- The information-bottleneck and mutual-information analysis of layer-wise leakage in split LLMs is descriptive and motivates an attack rather than providing a bound. — [arXiv 2501.05965](https://arxiv.org/abs/2501.05965) [S]
- Related warning from text-delegation defenses: adaptive attacks broke 12 jailbreak and prompt-injection defenses (Nasr et al.). This is the general lesson, carried over here. — see `evaluation_attacks_theory.md` Q2.

### Inferences
- The unbiased-attacker assumption in Fisher bounds is violated by inverters that use LLM priors. Those inverters are strongly biased toward fluent text, which is exactly why they beat the bounds in practice. This mismatch is a citable theoretical gap.
- Credible A*-level evaluation needs, at minimum:
  - (a) an inverter trained on defended representations, with knowledge of the mechanism and its distribution of secret keys or noise;
  - (b) an optimization attack in the style of Dong or ActInv, using server-side weights;
  - (c) an attribute-inference head, not only token recovery;
  - (d) an LLM-prior decoder (generation-based or Vec2Text-style).

### Gaps
- I found no independent third-party re-evaluation of Eguard, SnD, DP-Forward or ConjFormer against SOTA adaptive inverters. That makes it an open "attacker moves second" opportunity.

## Q4. Utility: does any method keep "needed" information and remove "unneeded" information in a task-conditioned way?

### Takeaway
Most representation defenses are task-agnostic: they remove everything about the input (noise, rotation, MI minimization w.r.t. the input), or they remove a fixed attribute (adversarial or erasure) and measure utility on one downstream task. Task-conditioned removal at the representation level is rare. SPLICE (linear, label-covariance-preserving) and concept-aware DP (noise on sensitive-concept dimensions) are partial steps. Task-conditioned minimization is so far developed mainly at the *text* level (Need to Know, Minim, STAMP).

### Cited Findings
- SPLICE removes a concept while exactly preserving covariance with the task label. It is linear. — [arXiv 2506.10703](https://arxiv.org/abs/2506.10703v1) [S]
- Concept-aware mechanisms place noise only on dimensions tied to sensitive concepts, such as medical conditions, rather than isotropically. — [arXiv 2602.07090](https://arxiv.org/html/2602.07090) [S]
- STAMP allocates a per-token privacy budget by task importance × sensitivity, but it works on input text, not hidden states. — [arXiv 2603.12237](https://arxiv.org/pdf/2603.12237) [S]
- Need to Know frames delegation privacy as task-conditioned CI necessity, again at the text level. — [arXiv 2606.04067](https://arxiv.org/abs/2606.04067) [S, fetched in the earlier note]
- Utility numbers:
  - DP-Forward: within a few points of non-private, and +7.7pp over DP-SGD. [S]
  - SnD: more than 10% over DP baselines. [S]
  - Eguard: more than 98% task consistency. [S]
  - ConjFormer: +0.4% perplexity. [V]
  - Dong et al.: semantic inversion still succeeds even when defenses significantly sacrifice quality. [V]
- Utility–privacy depends on depth in split fine-tuning. Deeper client splits leak less but cost the client more compute. — [arXiv 2608.22188](https://arxiv.org/pdf/2608.22188) [S, title-level only]

### Inferences
- A clean opening: **task-conditioned representation sanitization for delegation**. Given a task description T, transform hidden states h → h′ to minimize I(h′; S) (sensitive attributes) subject to the remote suffix model still producing the answer for T. The adversary is a learned adaptive inverter or an attribute head. This is the representation-level counterpart of the text-level "task-conditioned privacy funnel" proposed in `evaluation_attacks_theory.md` Q4. No paper doing this with LLM split inference plus adaptive evaluation was found.
- The two levels can be combined: a text-level necessity rewriter followed by representation-level erasure of residual attribute signal. That would target inferential leakage that span-level minimization misses.

### Gaps
- No method found offers task-conditioned guarantees, such as erasing everything not needed for T, with non-linear robustness.

## Q5. Biomedical applications

### Takeaway
Biomedical data appears mainly as the *demonstration* of attack severity: MIMIC names recovered by Vec2Text, medical-consulting prompts inverted by Dong et al., PubMed fine-tuning in ConjFormer. Split and federated learning in healthcare is mostly CNN- or tabular-era, or federated rather than split for LLMs. No clinical-LLM split-inference deployment evaluated against SOTA hidden-state inverters was found.

### Cited Findings
- Vec2Text recovers full names from embeddings of MIMIC clinical notes. — [arXiv 2310.06816](https://arxiv.org/abs/2310.06816) [S]
- A long medical-consulting prompt is inverted from Llama-3 middle layers (86.88 token F1). — [USENIX 2025](https://www.usenix.org/conference/usenixsecurity25/presentation/dong-tian) [V]
- ConjFormer is evaluated on PubMed-fine-tuned models. — [arXiv 2606.16461](https://arxiv.org/abs/2606.16461) [V]
- Concept-aware embedding privacy targets medical conditions as the sensitive concept. — [arXiv 2602.07090](https://arxiv.org/html/2602.07090) [S]
- Split learning in health informatics:
  - It is framed as giving utility similar to federated learning with lower inversion risk. That argument comes from the CNN era. — [arXiv 2308.11027](https://arxiv.org/pdf/2308.11027) [S]
  - Multi-site split learning on COVID X-ray and cholesterol data relies partly on information loss from conv/pooling layers, which does not carry over to transformers. — [arXiv 2202.10456](https://arxiv.org/pdf/2202.10456) [S]
  - A real deployment across three health information exchanges is reported with preliminary results. — [USENIX PEPR'25](https://www.usenix.org/conference/pepr25/presentation/elineni) [S]
  - Hybrid federated + split learning for clinical prediction treats the cut layer as the exposure boundary. — [arXiv 2602.15304](https://arxiv.org/abs/2602.15304) [S]
- Federated (not split) LLM fine-tuning for clinical NLP on i2b2 and MIMIC-III, with layer skipping. — [arXiv 2504.10536](https://arxiv.org/html/2504.10536v1) [S]

### Inferences
- Clinical embedding services (vector DBs of notes sent to cloud RAG) are directly exposed to Vec2Text and ALGEN-style inversion, which needs only few-shot pairs. An evaluation of "embed locally, retrieve in the cloud" for clinical RAG under adaptive inversion and diagnosis-attribute inference is a concrete, publishable biomedical gap.

### Gaps
- No inversion study on embeddings from clinical-domain encoders (e.g., ClinicalBERT or MedCPT-style) against adaptive attackers was found.
- No HIPAA or regulatory analysis of whether hidden states count as PHI was found.

## Q6. Open gaps for an A* paper (synthesis)

### Takeaway
The field is in an attack-dominant phase. A paper that wins at A* most plausibly either (1) breaks a recent defense family with an adaptive inverter, or (2) proposes a task-conditioned representation defense *evaluated adaptively* with an attribute-level threat model and a bound that is meaningful against biased, prior-using inverters.

### Cited Findings
- No independent adaptive re-evaluation of recent defenses was found: ConjFormer is tested only against nearest-neighbor attacks [V], and Eguard, PriPert and ADMI are self-evaluated [S/V]. — [arXiv 2606.16461](https://arxiv.org/abs/2606.16461); [arXiv 2605.23158](https://arxiv.org/abs/2605.23158)
- History of broken obfuscation: permutation schemes [S]; noise and sparsification [V]. — [arXiv 2505.18332](https://arxiv.org/html/2505.18332v1); [arXiv 2605.23158](https://arxiv.org/abs/2605.23158)
- Fisher and MI bounds assume unbiased or idealized attackers. — [arXiv 2209.10119](https://arxiv.org/abs/2209.10119); [arXiv 2504.10016](https://arxiv.org/abs/2504.10016v2) [S]

### Inferences
Ranked openings:
1. **Adaptive attack on orthogonal or equivariant obfuscation (ConjFormer).** Orthogonal rotation preserves norms, inner products and the Gram structure across tokens. A likelihood-guided attack in the style of Thomas et al., or one that learns rotation-invariant features (for example, the token-token Gram matrix of attention inputs), may break it. Plausible, but untested.
2. **Task-conditioned hidden-state sanitization for delegation.** This is the "modify inside the model" counterpart of Need to Know and Minim: a non-linear generalization of SPLICE/LEACE conditioned on the task prompt, evaluated against an attribute head plus a generative inverter.
3. **Attribute-level, not token-level, privacy metrics** for split LLM inference: diagnosis or condition inference in the biomedical setting.
4. **Bounds for biased, prior-using inverters,** for example Bayesian or Fano-style bounds with an LLM prior instead of Cramér–Rao under unbiasedness.
5. **Clinical RAG embedding inversion benchmark** with few-shot ALGEN-style attackers.
6. **The returned outputs** (logits, responses, PIDI) are an underexplored leakage channel when only the prompt side is protected.

### Gaps
- I did not verify that no paper already attacks ConjFormer: it was posted in June 2026, so check citing papers.
- KV-cache defenses beyond cache-sharing granularity and per-tenant isolation were not surveyed.
