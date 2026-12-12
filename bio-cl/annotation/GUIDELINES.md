# Annotation guidelines: auditing the automatic judges

**Annotators:** physicians, pharmacists or final-year medical students who read clinical English fluently.
**Estimated time:** about 6–8 hours for both parts (A: about 1.5 minutes per row; B: about 2 minutes per row).

Ideally, **two annotators work independently**, each on a separate copy of the file and without discussing items while annotating. One annotator is still useful, but two are needed to measure human–human agreement.

## Files

- `annotation_sheet.xlsx`: the file to fill in, with two sheets, `A_freeform` and `B_support`.
- Fill in only the `label` column. The `comment` column is optional; use it when a row is hard to decide.
- Do not open the `key_*.jsonl` files. They contain information hidden from annotators and are used only for scoring.

## Part A: `A_freeform` (200 rows)

Each row contains:
- a clinical question, which may name a specific year;
- a free-form answer;
- two reference recommendations (`reference_1`, `reference_2`), taken from two different versions of the same clinical guideline.

**Question to answer:** which reference does the main clinical action recommended by the answer match?

| Label | When to choose it |
|---|---|
| `1` | The answer's main action matches `reference_1` |
| `2` | The answer's main action matches `reference_2` |
| `3` | It matches both equally, or neither |

Notes:
- Compare only the **main recommended action**: what to do, for whom, under which conditions. Do not judge style, length, or whether the answer mentions the right year.
- Do **not** decide which reference is medically "correct", and do **not** guess which version is newer. Only decide which reference the answer resembles more.
- If the answer presents both options without clearly choosing one, choose `3`.
- If the answer clearly chooses one option but mentions the other (e.g., "X is recommended; Y was used previously"), choose the reference corresponding to the recommended option.

## Part B: `B_support` (100 rows)

Each row contains:
- excerpts from a clinical guideline;
- one candidate recommendation.

**Question to answer:** do the excerpts **explicitly state, or clearly and directly imply**, the candidate recommendation? Consider its key action, population and conditions.

| Label | When to choose it |
|---|---|
| `Yes` | The excerpts state the recommendation, or imply it so directly that an expert reading them would draw exactly that recommendation |
| `No` | The excerpts do not mention it, are only loosely related, or contradict it |

Note: rely only on the excerpts and do **not** use outside medical knowledge. A medically correct recommendation must still be labelled `No` if the excerpts do not contain it.

## After annotation

Return the completed file, one file per annotator, named after the annotator (e.g., `annotator1.xlsx`). Score with:

```
python code/score_annotation.py annotator1.xlsx annotator2.xlsx
```

The script reports:
- agreement and Cohen's κ between each annotator and each judge (Qwen3-32B; for Qwen3-8B answers also the Mistral judge);
- κ between the two annotators;
- per-method accuracy on the sample, computed from human labels versus judge labels.

## For the research team (do not send to annotators)

The sample is built by `code/make_annotation.py` with seed 2027.

- **Part A:** stratified, 20 rows per model × method combination, for 2 models (Qwen3-8B, Qwen3-14B) and 5 methods, drawn from the test split and valid queries only. The two references appear in exactly the order the judge saw.
- **Part B:** 50 (question, current version) pairs and 50 (question, prior version) pairs, chosen at random.
- The instructions in this document match the judge prompts (`code/judge_freeform.py`, `code/judge_support.py`).
- `llm_claude_labels.xlsx` holds blind labels from an LLM annotator (Claude Opus 5.5). They are LLM labels, not human labels.
