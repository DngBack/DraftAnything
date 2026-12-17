"""Build the anonymous supplementary archive. Run from bio-cl: python code/make_supplement.py

Included: code, testbed items, regulation and documentation texts (public domain / PSF licence),
per-item predictions and summaries. Excluded: PubMed Central excerpts (article licences vary), which
are replaced by PubMed identifiers and re-fetched by code/fetch_pmc.py and the build scripts.
"""
import json
import re
import shutil
import zipfile
from pathlib import Path

OUT = Path('neurips/supplement')
FORBIDDEN = re.compile('|'.join(['bach' + 'dx', 'Dng' + 'Back', 'huy' + 'pq', 'bach' + 'duong', 'g' + 'mail']), re.I)


def strip_med(rec):
    if rec.get('domain') in ('medicine',) or 'pmid_current' in rec and str(rec.get('pmid_current', '')).isdigit():
        ev = rec.get('evidence', {})
        rec = dict(rec, evidence={k: [dict(label=p.get('label'), year=p.get('year'), text='[PMC excerpt: re-fetch with code/fetch_pmc.py]')
                                      for p in v] for k, v in ev.items()})
    return rec


def copy_jsonl(src, dst, transform=None):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src) as fi, open(dst, 'w') as fo:
        for line in fi:
            r = json.loads(line)
            if transform:
                r = transform(r)
            fo.write(json.dumps(r) + '\n')


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    # code
    for p in Path('code').rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and 'paper' not in p.parts and p.suffix in ('.py', '.sh'):
            d = OUT / p
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, d)
    # testbed items (medicine evidence stripped)
    for name in ('asof_eval_v1', 'asof_eval_law', 'asof_eval_unchanged'):
        src = Path(f'data/asof/{name}.jsonl')
        if src.exists():
            copy_jsonl(src, OUT / f'data/asof/{name}.jsonl', strip_med)
    for name in ('med_verified', 'software_verified', 'law_verified'):
        src = Path(f'data/asof/{name}.jsonl')
        if src.exists():
            def keep(r):
                src_ = {k: v for k, v in r['source'].items() if k not in ('evidence_old', 'evidence_new', 'old_text', 'new_text')} \
                    if r['source'].get('domain') == 'medicine' else r['source']
                return dict(source=src_, item=r['item'], ok=r['ok'], verify=r.get('verify'))
            copy_jsonl(src, OUT / f'data/asof/{name}.jsonl', keep)
    # predictions and summaries (no document text)
    for pat in ('results/asof_v1/*.jsonl', 'results/asof_law/*.jsonl', 'results/asof_unch/*.jsonl', 'results/asof_ff/*_judged.jsonl',
                'results/diag/*.jsonl', 'results/train/*.jsonl', 'results/mech/*.json', 'results/*.md', 'results/*.json',
                'results/train/*/train_args.json'):
        for p in Path('.').glob(pat):
            d = OUT / p
            d.parent.mkdir(parents=True, exist_ok=True)
            if p.suffix == '.jsonl' and 'asof_ff' in p.parts:
                copy_jsonl(p, d)
            else:
                shutil.copy(p, d)
    (OUT / 'README.md').write_text(README)
    # anonymity check
    bad = [str(p) for p in OUT.rglob('*') if p.is_file() and FORBIDDEN.search(p.read_text(errors='ignore'))]
    if bad:
        raise SystemExit(f'identifying strings found in: {bad[:10]}')
    with zipfile.ZipFile('neurips/supplement.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*'):
            if p.is_file():
                z.write(p, p.relative_to(OUT))
    n = sum(1 for _ in OUT.rglob('*') if _.is_file())
    print(n, 'files;', round(Path('neurips/supplement.zip').stat().st_size / 1e6, 1), 'MB')


README = """# Supplementary material: as-of attribution

Code, the symmetric as-of testbed, and per-item predictions for the paper.

## Layout
- `code/`: all scripts. `code/make_neurips.sh` regenerates every table from the stored predictions.
- `data/asof/`: testbed items. `asof_eval_v1.jsonl` (medicine and software), `asof_eval_law.jsonl` (US federal regulations),
  `asof_eval_unchanged.jsonl` (unchanged-content control). `*_verified.jsonl` hold the generated items with verification scores.
- `results/`: per-item model outputs (option probabilities) and summaries for every experiment.

## Licences and excluded text
Regulation texts come from the eCFR point-in-time service (US federal government work, public domain). Documentation
texts come from the Python documentation (PSF licence). Excerpts of clinical guidelines from PubMed Central are not
redistributed because article licences vary; they are replaced by a placeholder and re-fetched by `code/fetch_pmc.py`
and `code/build_conditions.py` from the PubMed identifiers kept in the records. TempoMed-Bench (MIT) must be downloaded
separately.

## Reproduction
1. Medicine evidence: `python code/fetch_pubmed.py`, `python code/fetch_pmc.py`, `python code/build_conditions.py`.
2. Testbed: `code/asof/build_*_candidates.py`, `code/asof/generate_items.py`, `code/asof/verify_items.py`, `code/asof/build_asof_eval.py`.
3. Scoring: `code/asof/run_asof_eval.sh` (vLLM), diagnostics `code/run_diagnostics.sh`.
4. Mechanism: `code/mech_steer.py`, `code/mech_logitlens.py`, `code/mech_figure.py`.
5. Training: `code/train/build_swap_data.py`, `code/train/train_lora.py`, `code/train/train_analysis.py`.
6. Tables: `bash code/make_neurips.sh`.
"""

if __name__ == '__main__':
    main()
