# Branch C: Knowledge acquisition in biomedical/medical LLMs (editing vs continual knowledge tuning vs RAG)

Scope: adding information the model did not know while keeping unaffected knowledge intact. Researched 2026-12-11. Where a source was fetched in this session it is cited normally. Where a claim comes from prior knowledge and was not re-fetched, it is marked **[not re-verified this session]**.

---

## Q1. Seed 2026 papers: exact setup, data, metrics, findings, limitations

### Takeaway
All four seed papers exist and were checked on arXiv. MedEditBench/SGR-Edit is in EACL 2026 (ACL Anthology). MedKIT is NeurIPS 2026, Evaluations & Datasets track; note that the deck says "arXiv 2026" only. Dense Clinical Contrasts/SEER-Bench is Findings of EMNLP 2026, per the arXiv comment. PrimeKG-CL is an arXiv preprint (May 2026) with no confirmed venue; its repository name suggests a NeurIPS 2026 submission. The four papers agree on one finding: updates succeed at the level of recall, but transfer to relational, compositional or operational use stays weak, and that gap depends on how the update is supervised and formatted.

### Cited Findings

**MedEditBench / SGR-Edit**: "Beyond Memorization: A Rigorous Evaluation Framework for Medical Knowledge Editing", Shigeng Chen et al., EACL 2026 long paper 219. arXiv 2506.03490 (v1–v4); code at GitHub Aries-chen/MedEditBench. Sources: [ACL Anthology](https://aclanthology.org/2026.eacl-long.219), [arXiv v4](https://arxiv.org/html/2506.03490v4)
- **Data.**
  - Built from MedMCQA (21 specialties, up to 300 QA per specialty after filtering) and MedExQA (773 QA pairs, 4 specialties). Speech Language Pathology was dropped because its questions and explanations were inconsistent.
  - Each edit has three item sets: Q_ori (0% pre-edit accuracy), Q_gen (new clinical scenarios, 0% pre-edit) and Q_ret (off-topic retention questions, 100% pre-edit).
  - Items are about 50 tokens long, against about 12 for ZsRE. — [arXiv v4](https://arxiv.org/html/2506.03490v4)
- **Models.** LLaMA-3.1-8B-Instruct, LLaMA-3.2-3B-Instruct and Qwen2.5-7B-Instruct, edited at layers 4–8. — [arXiv v4](https://arxiv.org/html/2506.03490v4)
- **Methods benchmarked.**
  - Benchmarked: LoRA FT, ROME, MEMIT, GRACE, AnyEdit, AlphaEdit.
  - Discussed but not benchmarked in the main experiments: WISE, MEND, SERAC, IKE, PRUNE. — [arXiv v4](https://arxiv.org/html/2506.03490v4)
- **Three editing paradigms (supervision target).**
  - GTA-Edit: the bare ground-truth answer.
  - RE-Edit: a reference excerpt.
  - SGR-Edit: a rationale the model generates itself, grounded in the reference. — [arXiv v4](https://arxiv.org/html/2506.03490v4)
- **Metrics.**
  - Efficacy, generalization and retention. The paper has no separate paraphrase set.
  - Rationale quality: ROUGE-L, BLEU, and an LLM-judge score.
  - External knowledge: MMLU, split into medical and non-medical subjects.
  - General ability: HellaSwag, TriviaQA, TruthfulQA, GSM8K. — [arXiv v4](https://arxiv.org/html/2506.03490v4)
- **Findings.**
  - Efficacy is below 50% for almost every method, against the >90% typical on general-domain benchmarks. The paper states "No existing editing method is effective enough for medical settings."
  - The best baseline (AlphaEdit) reaches 53.9% post-edit.
  - SGR-Edit gains over GTA-Edit by model: +7.7 (LLaMA-8B), +11.3 (LLaMA-3B), +6.3 (Qwen-7B). The search summary of the abstract gives average gains of 8.6 and 12.6 instead, so the figures vary across arXiv versions. — [arXiv v4](https://arxiv.org/html/2506.03490v4); [arXiv abs](https://arxiv.org/abs/2506.03490v2)
- **Sequential editing (1 to 100 edits).**
  - LoRA collapses to near-zero accuracy after 50–100 edits. MEMIT degrades quickly. AlphaEdit is the most stable.
  - After 100 AlphaEdit edits, medical-MMLU accuracy falls by 28.3% (Qwen-7B), 9.5% (LLaMA-8B) and 9.3% (LLaMA-3B). Non-medical MMLU falls by about 3%.
  - MEMIT drives the LLaMA models to 0.0 on TriviaQA and GSM8K, with unreadable output. — [arXiv v4](https://arxiv.org/html/2506.03490v4)
- **Limitations (stated by the authors).**
  - Only three models tested.
  - Long rationales raise GPU memory use and limit batch editing.
  - **Multi-hop propagation is not evaluated.**
  - No cross-domain test.
  - Source data may contain noise. — [arXiv v4](https://arxiv.org/html/2506.03490v4)

**MedKIT**: "MedKIT: Evaluating Knowledge Integration and Generalization in Large Language Models", Thede, Atri, Chen, Bitterman, Bethge, Hartvigsen, Akata. arXiv 2609.38543, submitted 29 Sep 2026, "Accepted at NeurIPS 2026 (Evaluations & Datasets Track)". Sources: [arXiv abs](https://arxiv.org/abs/2609.38543), [NeurIPS poster page](https://neurips.cc/virtual/2026/poster/138975)
- **Data.**
  - HemOnc.org snapshot dated 2026-03-12, made of pairwise clinical-trial comparisons labeled superior, inferior or no difference, each backed by a PubMed abstract.
  - 6,196 canonical updates spanning 1960–2026: 2,135 regimens, 329 conditions, 12 oncology groups.
  - Label mix: 28% superior, 43% no difference, 29% inferior.
  - **Conflicting entries (same comparison with different labels) are flagged, kept in the release, and excluded from the main experiments.** — [arXiv html](https://arxiv.org/html/2609.38543)
- **Probes.**
  - Update: 3-way closed-form classification.
  - Lexical: paraphrase.
  - Relational: arms swapped and label flipped.
  - Compositional: open-ended comparison, judged by an LLM.
  - Operational: open-ended treatment recommendation with no explicit comparison prompt, judged by an LLM.
  - Locality: an independent fact from the same oncology group. — [arXiv html](https://arxiv.org/html/2609.38543)
- **12 strategies.**
  - Knowledge editing: AlphaEdit, MEMIT, WISE, GRACE, MEMOIR, IKE.
  - Continual post-training: LoRA-Merge, O-LoRA, SEEKR.
  - Retrieval: BM25-RAG, Dense-RAG, Agentic-RAG.
- **Models (4B/8B).** Gemma-3, Qwen-3, LLaMA-3.1, MedGemma, Bio-Medical-LLaMA-3.
- **Sequential setting.** 283 updates from 2025 onward, delivered in 48 weekly batches. A daily-batch ablation uses 98 batches. — [arXiv html](https://arxiv.org/html/2609.38543)
- **Results (mean post minus pre, in percentage points).**
  - Update: MEMOIR +60, IKE +51, continual post-training +49, GRACE +46, MEMIT +21, BM25-RAG +11, AlphaEdit −9.
  - Lexical: MEMOIR +51, continual post-training +36, WISE +7. GRACE (+0.5) and IKE (−0.6) gain essentially nothing.
  - Relational: continual post-training +19, MEMOIR +14, WISE −1.
  - **Compositional and operational: no method gives a meaningful gain.** Parameter-editing methods fall as far as −59pp on compositional probes. — [arXiv html](https://arxiv.org/html/2609.38543)
- **Retention, locality and capability.**
  - MEMOIR has the largest immediate gain (+48) but loses 32pp on past updates.
  - GRACE is stable (+11 vs +13).
  - Continual post-training loses about 20–30pp on past samples. SEEKR retains best in that group.
  - Parameter editing causes large spillover and broad capability loss.
  - RAG leaves the weights unchanged, so drift is negligible. — [arXiv html](https://arxiv.org/html/2609.38543)
- **Headline and generality.** The paper's headline is "Strong recall does not imply usable knowledge." The same pattern is reported on WikiBigEdit, a non-medical benchmark. — [arXiv html](https://arxiv.org/html/2609.38543)
- **Limitations.**
  - Oncology only, with pairwise comparisons only.
  - The GPT-4o judge was validated against 2 clinicians on 100 responses.
  - Inherits literature bias.
  - Not for clinical use. — [arXiv html](https://arxiv.org/html/2609.38543)

**Dense Clinical Contrasts / SEER-Bench**: "Dense Clinical Contrasts Enhance Medical Knowledge Updating in Large Language Models", Yangmin Huang, Shu Quan, He Geng, Xin Ye, Qianyun Du, Zhiyang He, Jiaxue Hu, Xiaodong Tao. arXiv 2608.30405, 31 Aug 2026, comment "Accepted to Findings of EMNLP 2026". Source: [arXiv abs](https://arxiv.org/abs/2608.30405)
- **Setup.**
  - The same NCCN oncology-guideline update events (2,530 unique vignettes) are rendered in 4 supervision formats under the same training budget: EMQ (Extended Matching Question), MSQ (Multiple Select Question), FITB (Fill-in-the-Blank) and SAQ (Short Answer Question).
  - Backbone: Qwen3-4B-Instruct-2507 with LoRA. Robustness check on Llama-3.1-8B-Instruct. — [arXiv html](https://arxiv.org/html/2608.30405)
- **Benchmarks.**
  - SEER-Bench: 1,992 oncology staging cases across 16 cancer groups, built from the latest SEER Research Data and checked against current NCCN guidelines. It tests transfer.
  - HealthBench Professional: tests retention.
  - MedGUIDE: diagnostic only, with an HCC slice (stable guidelines) and an NSCLC slice (heavily outdated). — [arXiv html](https://arxiv.org/html/2608.30405)
- **Results (Qwen3-4B; SEER answer / rationale accuracy; HealthBench).**

  | Variant | SEER answer | SEER rationale | HealthBench |
  |---|---|---|---|
  | Base | 57.6 | 50.7 | 0.247 |
  | **EMQ** | **64.8** | **59.6** | **0.263** |
  | MSQ | 61.7 | 55.1 | 0.243 |
  | FITB | 61.5 | 50.9 | 0.237 |
  | SAQ | 62.7 | 52.1 | 0.253 |
  | RAG | 59.6 | 47.2 | 0.177 |
  | RECIPE (editing) | 63.8 | 49.2 | 0.099 |
  | AlphaEdit | 57.9 | 48.0 | 0.087 |

  - RAG and editing give small SEER gains but sharply lower HealthBench scores, an unfavorable transfer–retention trade-off. — [arXiv html](https://arxiv.org/html/2608.30405)
- **Mechanism.**
  - EMQ items have the most cancer entities and the shortest inter-entity distances.
  - EMQ moves the model least from base: mean L2 0.039 and final-layer 0.097, against 0.055 and 0.127 for SAQ. It has the highest CKA (0.9943).
  - The same low-movement, positive-gain pattern holds for Qwen3 from 1.7B to 14B. — [arXiv html](https://arxiv.org/html/2608.30405)
- **Limitations.**
  - Benchmark items were LLM-assisted.
  - Oncology only, mainly one 4B LoRA model.
  - The formats differ in length and candidate-set size, which may contribute to the gaps.
  - Representation analyses are correlational, not causal.
  - EMQ is not always best: FITB wins on the MedGUIDE NSCLC slice, which the authors attribute to slot-like molecular updates. — [arXiv html](https://arxiv.org/html/2608.30405)

**PrimeKG-CL**: "PrimeKG-CL: A Continual Graph Learning Benchmark on Evolving Biomedical Knowledge Graphs", Radwan, Li, Qing, Xu, Yu, Huang, Luo, Zhang. arXiv 2605.10529, 11 May 2026. The arXiv page lists no venue; the repository is named "primekg-cl-neurips2026". Source: [arXiv abs](https://arxiv.org/abs/2605.10529)
- **Data.**
  - 9 biomedical databases, two real snapshots (June 2021 and July 2023): 129K+ nodes, 8.1M+ edges, 10 node types, 30 relation types.
  - Between snapshots: 5.83M edges added, 889K removed, 7.21M persistent.
  - 10 tasks grouped by entity type. The test split labels each fact as persistent, added or removed.
  - Node features are multimodal. — [arXiv abs](https://arxiv.org/abs/2605.10529)
- **Evaluation.**
  - Tasks: relationship prediction, entity classification, KGQA.
  - 6 continual-learning strategies crossed with 4 KGE decoders.
  - Also a retrieval-augmented LLM agent and the companion method CMKL ([arXiv 2605.10510](https://arxiv.org/pdf/2605.10510)). — [arXiv abs](https://arxiv.org/abs/2605.10529); [search summary](https://www.themoonlight.io/review/primekg-cl-a-continual-graph-learning-benchmark-on-evolving-biomedical-knowledge-graphs)
- **Findings.**
  - Decoder and CL strategy interact strongly, and no single strategy wins everywhere.
  - **Only DistMult clearly separates retained valid facts from deprecated facts; RotatE does not.** Standard metrics therefore conflate "remembering still-valid facts" with "failing to forget deprecated ones."
  - Multimodal features give up to +60% on entity tasks.
  - IncDE failed to scale to the 5.67M-triple base task in 5 attempts with up to 350 GB RAM. — [arXiv abs](https://arxiv.org/abs/2605.10529)
- **Release.** HF yradwan147/PrimeKGCL and GitHub yradwan147/primekg-cl-neurips2026. — [search summary](https://www.catalyzex.com/paper/primekg-cl-a-continual-graph-learning)

### Inferences
- The seed papers form a progression:
  1. MedEditBench: editing with a bare answer gives memorization, not generalization.
  2. SEER-Bench: the supervision format itself changes transfer and retention.
  3. MedKIT: even with recall succeeding, compositional and operational use does not move.
  4. PrimeKG-CL: at the KG level, "added vs removed vs persistent" must be scored separately, or acquisition and forgetting are confounded.
- The deck states that MedKIT's main experiments filter out conflicts. That is accurate: the conflicts are retained in the release and excluded from the main experiments. Branch C (new information) is therefore cleanly separated from Branch D (revision or conflict) in MedKIT's design.
- The deck should update MedKIT's venue to NeurIPS 2026 E&D.

### Gaps
- PrimeKG-CL's peer-reviewed venue could not be confirmed. Treat it as a preprint.
- I did not read MedEditBench's exact MedMCQAedit final size or the full per-method tables. Numbers differ across arXiv versions (v1–v4), so cite v4 or the Anthology version.
- I did not extract the full per-model MedKIT tables, the daily vs weekly ablation, or SEER-Bench token budgets (they are in the appendices).

---

## Q2. Medical knowledge editing (MedLaSA, MedEdit, ROME/MEMIT/GRACE/WISE/AlphaEdit) and lifelong-editing collapse: generalization vs locality

### Takeaway
In medicine, locate-then-edit methods reach far lower efficacy than on general benchmarks: below 50% in MedEditBench, against >90% on general-domain benchmarks. Generalization to new clinical scenarios is weak. Under sequential editing, LoRA and MEMIT collapse, while AlphaEdit and GRACE-style memory methods preserve locality but generalize poorly. The trade-off is consistent: methods that are local (GRACE) do not generalize, and methods that generalize (FT, MEMOIR) forget or spill over.

### Cited Findings
- **MedLaSA** (Xu et al., CIKM 2024; arXiv 2402.18099) proposes layer-wise scalable adapters placed by causal tracing. It builds two medical editing benchmarks: factual-knowledge editing and editing of explanatory ability. The abstract claims editing efficiency "without affecting unrelated knowledge" but gives no numbers. — [arXiv](https://arxiv.org/abs/2402.18099)
- MedEditBench's efficacy below 50%, the AlphaEdit stability result and the LoRA/MEMIT collapse are detailed in Q1. — [arXiv v4](https://arxiv.org/html/2506.03490v4)
- In MedKIT, GRACE has a large update gain (+46pp) but about 0 lexical generalization and is stable on retention. AlphaEdit is −9pp on update. Parameter editing reaches −59pp on compositional probes. — [arXiv html](https://arxiv.org/html/2609.38543)
- In SEER-Bench, AlphaEdit gives no real gain (57.9 vs 57.6) and collapses HealthBench retention (0.087 vs 0.247). — [arXiv html](https://arxiv.org/html/2608.30405)
- General-domain sequential editing: ROME and MEMIT show gradual, then abrupt or catastrophic, forgetting of earlier edits and of downstream ability as the number of edits grows (Gupta et al., Findings ACL 2024). — [arXiv](https://arxiv.org/abs/2401.07453)
- Multimodal medical editing benchmarks (2025):
  - MedMKEB (arXiv 2508.05083) evaluates reliability, generality, locality, portability and robustness. Its portability probes are multi-hop questions over a medical KG. — [arXiv](https://arxiv.org/html/2508.05083v1)
  - MultiMedEdit (arXiv 2508.07022) is a scenario-aware editing benchmark for medical VQA. — [arXiv](https://arxiv.org/pdf/2508.07022)
- Method references **[not re-verified this session]**:
  - GRACE: Hartvigsen et al., NeurIPS 2023, codebook adaptors ([arXiv 2211.11031](https://arxiv.org/abs/2211.11031)).
  - WISE: Wang et al., NeurIPS 2024, side memory ([arXiv 2405.14768](https://arxiv.org/abs/2405.14768)).
  - AlphaEdit: Fang et al., ICLR 2025, null-space projection ([arXiv 2410.02355](https://arxiv.org/abs/2410.02355)).
  - Surveys: Wang et al. 2023, "Knowledge Editing for LLMs: A Survey" ([arXiv 2310.16218](https://arxiv.org/abs/2310.16218)); Zhang et al. 2024, "A Comprehensive Study of Knowledge Editing for LLMs" (KnowEdit / EasyEdit, [arXiv 2401.01286](https://arxiv.org/abs/2401.01286)).

### Inferences
- The general-domain >90% efficacy numbers do not carry over to long, scenario-style medical items. Medical evaluation needs scenario-based generalization sets, not ZsRE-style paraphrases.
- Collapse appears at about 50–100 sequential medical edits. That is orders of magnitude below the thousands of guideline-level changes a deployed clinical model would see, which is a scale gap.

### Gaps
- I did not verify the "MedEdit" paper the brief lists (possibly Gu et al. 2024) or its numbers. Not found in this session.
- I found no quantitative MedLaSA numbers from its abstract; the full paper would be needed.
- No medical study found that edits beyond about 100 sequentially (e.g., 1K–10K edits).

---

## Q3. Knowledge injection: fine-tuning vs RAG (general and medical evidence)

### Takeaway
General-domain evidence says RAG beats unsupervised fine-tuning for injecting new facts, and that fine-tuning on unknown facts is slow and raises hallucination. Medical evidence is mixed. In the controlled 2026 oncology studies, RAG barely helps application-level transfer (SEER-Bench +2.0) or update recall (MedKIT BM25 +11pp), but it does preserve locality. Some applied clinical studies favor hybrid FT+RAG.

### Cited Findings
- Ovadia et al. ("Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs", arXiv 2312.05934): RAG "consistently outperforms" unsupervised FT, for both existing and entirely new knowledge. LLMs struggle to learn new facts through unsupervised FT, and exposure to many paraphrases of a fact may help. The arXiv page shows no venue; EMNLP 2024 is **[not re-verified]**. — [arXiv](https://arxiv.org/abs/2312.05934)
- Gekhman et al. (EMNLP 2024): fine-tuning examples with new knowledge are learned "significantly slower" than examples consistent with what the model knows. Once learned, they increase hallucination roughly linearly. LLMs mostly acquire facts in pre-training, and fine-tuning teaches them to use those facts. — [arXiv](https://arxiv.org/abs/2405.05904)
- Medical, controlled settings:
  - SEER-Bench: RAG reaches 59.6 answer / 47.2 rationale, against SFT-EMQ at 64.8 / 59.6. RAG lowers HealthBench from 0.247 to 0.177. — [arXiv html](https://arxiv.org/html/2608.30405)
  - MedKIT: BM25-RAG gives +11pp on update, below editing and continual post-training. Retrieval shows negligible drift or locality loss. — [arXiv html](https://arxiv.org/html/2609.38543)
- Applied clinical comparisons:
  - Postoperative-care QA (JMIR 2026): baseline 68%, FT 92.7%, RAG 91.3%, FT+RAG 97.3%. Only the hybrid was significantly better than baseline on in-scope queries. — [JMIR 2026](https://www.jmir.org/2026/1/e90692/XML)
  - ECG study: fine-tuned Llama-3.1-70B beat RAG on multiple-choice questions. — [arXiv 2510.18339](https://arxiv.org/pdf/2510.18339v1)
  - A controlled 4B comparison of FT vs RAG on MedQA-USMLE (1,273 questions × 3 repetitions) exists, but its results were not extracted. — [arXiv 2604.23801](https://arxiv.org/pdf/2604.23801)
  - Review in Bioengineering 2025. — [MDPI](https://mdpi.com/2306-5354/12/7/687)

### Inferences
- The SEER-Bench result, where SFT in the right format beats RAG, contrasts with Ovadia. Ovadia used unsupervised FT on raw text; SEER-Bench uses structured, exam-style supervision. This is consistent with Ovadia's own note that many variations help.
- RAG's weakness in the oncology benchmarks may stem from retrieval quality or from the model's failure to integrate retrieved guidance into staging reasoning. The papers do not disentangle the two.

### Gaps
- No medical replication of Gekhman's hallucination-vs-unknown-fraction analysis was found.
- Quantitative results of arXiv 2604.23801 and of the MDPI paper were not extracted.

---

## Q4. Continual knowledge learning benchmarks and the acquisition-vs-application gap (ripple effects)

### Takeaway
General-domain continual-knowledge-learning benchmarks (CKL, TemporalWiki) show that diff-based continual training can update facts cheaply. Ripple-effect benchmarks (MQuAKE, RippleEdits) show that editors recall the edited fact but fail on its consequences. MedKIT is the first medical benchmark found that explicitly crosses all four evaluation levels (recall/paraphrase, relational, compositional/operational application, locality/retention). It reproduces the gap: no method improves compositional or operational use.

### Cited Findings
- TemporalWiki (Jang et al., EMNLP 2022) trains on consecutive Wikipedia diffs and evaluates on Wikidata diffs. Diff-only continual learning matches or beats full-snapshot perplexity at about 12× lower compute. — [arXiv](https://arxiv.org/abs/2204.14211)
- CKL ("Towards Continual Knowledge Learning of Language Models", Jang et al., ICLR 2022) defines time-invariant, outdated and new knowledge, and measures retention, update and acquisition. **[not re-verified this session]** — [arXiv 2110.03215](https://arxiv.org/abs/2110.03215)
- MQuAKE (Zhong et al., EMNLP 2023): editors recall edited facts but "fail catastrophically" on multi-hop questions entailed by the edits. The memory-based MeLLo outperforms by a large margin. — [arXiv](https://arxiv.org/abs/2305.14795)
- RippleEdits (Cohen et al., TACL 2024): about 5K edits covering several ripple types. Prominent editors fail to make consistent changes, and a simple in-context editing baseline scores best. — [arXiv](https://arxiv.org/abs/2307.12976)
- Medical, by evaluation level:
  - **Recall and paraphrase.** Strong in MedKIT: MEMOIR +60 update / +51 lexical; continual post-training +49 / +36. MedEditBench efficacy is below 50%. — [MedKIT](https://arxiv.org/html/2609.38543); [MedEditBench](https://arxiv.org/html/2506.03490v4)
  - **Relational / multi-hop.**
    - MedKIT relational (swapped arms): continual post-training +19, MEMOIR +14, WISE −1. — [MedKIT](https://arxiv.org/html/2609.38543)
    - MedMKEB portability uses multi-hop questions over a medical KG. — [MedMKEB](https://arxiv.org/html/2508.05083v1)
    - MedEditBench does not test multi-hop. — [MedEditBench](https://arxiv.org/html/2506.03490v4)
  - **Clinical application in new situations.**
    - MedEditBench Q_gen uses new clinical scenarios; LoRA reaches 41.6% generalization on LLaMA-8B. — [MedEditBench](https://arxiv.org/html/2506.03490v4)
    - SEER-Bench tests transfer of guideline updates to staging cases. — [SEER-Bench](https://arxiv.org/html/2608.30405)
    - MedKIT operational and compositional probes show no meaningful gains. — [MedKIT](https://arxiv.org/html/2609.38543)
  - **Locality and retention.**
    - MedEditBench Q_ret plus MMLU-medical drops of 9–28% after 100 AlphaEdit edits. — [MedEditBench](https://arxiv.org/html/2506.03490v4)
    - MedKIT: retention of past updates and locality spillover. — [MedKIT](https://arxiv.org/html/2609.38543)
    - SEER-Bench: HealthBench retention. — [SEER-Bench](https://arxiv.org/html/2608.30405)

### Inferences
- In-context or memory-based approaches (IKE, MeLLo, the RippleEdits ICE baseline) win on ripple effects in the general domain. In MedKIT, though, IKE does not generalize lexically (−0.6pp). The general-domain advantage of in-context editing may not transfer to dense clinical text.

### Gaps
- No medical analogue of TemporalWiki or CKL was found, i.e. a benchmark of continual pretraining on diffs of biomedical literature or guideline corpora. This is a notable gap. Branch E (temporal correctness) may cover adjacent work.
- No medical ripple-effect benchmark built on text LLMs (MQuAKE-style chains such as drug → target → indication) was found, apart from the multimodal MedMKEB.

---

## Q5. Biomedical KG continual/temporal completion and continual KG embeddings

### Takeaway
PrimeKG-CL is the main real-temporal biomedical continual-graph-learning benchmark. Its key finding is that standard metrics conflate retaining valid facts with failing to forget removed ones. Existing continual-KGE methods (e.g., IncDE) do not scale to biomedical KG size.

### Cited Findings
- PrimeKG-CL details are in Q1. — [arXiv](https://arxiv.org/abs/2605.10529)
- CMKL ("Modality-Aware Continual Learning for Evolving Biomedical Knowledge Graphs", arXiv 2605.10510) is the companion method. — [arXiv](https://arxiv.org/pdf/2605.10510)
- BioMedKG uses multimodal contrastive representation learning on augmented biomedical KGs. It is static, not continual. — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12719449/)

### Inferences
- The persistent/added/removed split in PrimeKG-CL is a ready-made template for LLM-level evaluation of acquisition (added), retention (persistent) and revision (removed; Branch D).

### Gaps
- No Hetionet-update continual-learning studies were found in this session.
- General continual-KGE methods (LKGE, IncDE originals) were not fetched.

---

## Q6. Open gaps (synthesis)

### Takeaway
Five gaps recur across the sources: the format of supervision, evaluation at the application level, interference under sequential updates, scale, and cost.

### Cited Findings
- **Supervision format.**
  - SEER-Bench: format alone moves SEER answer accuracy across 61.5–64.8, rationale accuracy across 50.9–59.6, and retention, under the same budget. — [arXiv](https://arxiv.org/html/2608.30405)
  - MedEditBench: SGR rationales beat bare answers by 6–11 points. — [arXiv](https://arxiv.org/html/2506.03490v4)
  - Ovadia: paraphrase variations help. — [arXiv](https://arxiv.org/abs/2312.05934)
- **Application-level evaluation.** No method improves compositional or operational use in MedKIT. — [arXiv](https://arxiv.org/html/2609.38543)
- **Interference.**
  - MEMOIR loses 32pp on past updates, and continual post-training loses 20–30pp. — [MedKIT](https://arxiv.org/html/2609.38543)
  - MEMIT collapses general ability. — [MedEditBench](https://arxiv.org/html/2506.03490v4)
- **Scale.**
  - Medical sequential editing has been tested only up to 100 edits (MedEditBench) and 283 updates in 48 batches (MedKIT). — [MedEditBench](https://arxiv.org/html/2506.03490v4); [MedKIT](https://arxiv.org/html/2609.38543)
  - At the KG level, IncDE fails at 5.67M triples. — [PrimeKG-CL](https://arxiv.org/abs/2605.10529)
- **Cost.**
  - Long rationales raise editing memory. — [MedEditBench](https://arxiv.org/html/2506.03490v4)
  - Diff-only training is about 12× cheaper (general domain). — [TemporalWiki](https://arxiv.org/abs/2204.14211)

### Inferences
- An open research direction: combine format-aware supervision (EMQ or rationales) with locality-preserving mechanisms (AlphaEdit null-space, retrieval). Then evaluate on MedKIT-style operational probes plus PrimeKG-CL-style persistent/added/removed splits.
- Every seed benchmark is oncology-heavy (MedKIT and SEER-Bench) or exam-QA-based (MedEditBench). Coverage of other specialties and of EHR-grounded application is missing.

### Gaps
- No study reports wall-clock or GPU cost comparisons of editing vs continual post-training vs RAG for medical updates.
- No medical work evaluates update scales of thousands or more.
