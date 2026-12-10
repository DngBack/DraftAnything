"""Summarize matched content-first validation panels and apply the predeclared pilot gate."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.vietcompose.orthography import component_errors


def character_errors(reference, prediction):
    """Return per-reference-character edit alignment; insertions tracked separately."""
    n, m = len(reference), len(prediction)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0] = i
    for j in range(m+1): dp[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+(reference[i-1] != prediction[j-1]))
    errors = Counter(); insertions = 0; i, j = n, m
    while i or j:
        if i and j and dp[i][j] == dp[i-1][j-1]+(reference[i-1] != prediction[j-1]):
            if reference[i-1] != prediction[j-1]: errors[reference[i-1]] += 1
            i -= 1; j -= 1
        elif i and dp[i][j] == dp[i-1][j]+1:
            errors[reference[i-1]] += 1; i -= 1
        else:
            insertions += 1; j -= 1
    return errors, insertions


def summarize(data):
    totals = Counter(); per_char = Counter(); denominators = Counter(); insertions = 0
    groups = {k: {'reference_characters': 0, 'character_errors': 0} for k in ('single', 'word')}
    for record in data['predictions']:
        ref, pred = record['reference'], record['prediction']
        roles = component_errors(ref, pred); totals.update(roles)
        errors, inserted = character_errors(ref, pred)
        per_char.update(errors); denominators.update(ref); insertions += inserted
        group = groups['single' if len(ref) == 1 else 'word']
        group['reference_characters'] += len(ref); group['character_errors'] += roles['character_errors']
    return {'cer': data['guidance_ocr_cer'], 'cer_without_diacritics': data['guidance_ocr_cer_without_diacritics'],
            'exact': data['exact_transcript_rate'], 'groups': data['groups'], 'context_groups': groups,
            'component_errors': dict(totals), 'insertions': insertions,
            'per_character': {c: {'reference_count': n, 'substitutions_and_deletions': per_char[c],
                                  'error_rate_excluding_insertions': per_char[c]/n} for c,n in sorted(denominators.items())},
            'per_prompt': data['per_prompt']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=ROOT/'runs/content_first_261117/pilot')
    parser.add_argument('--output', type=Path, default=ROOT/'docs/acl_longtail/content_finetune_261117_assets')
    args = parser.parse_args()
    plan = json.loads((args.pilot/'plan.json').read_text())
    step = plan['steps_per_trial']
    records = {}
    for name in ('A_old_images', 'B_hat_images'):
        folder = args.pilot/name/'expanded'
        for p in sorted(folder.glob('benchmark_*.json')):
            if p.stem.removeprefix('benchmark_').isdigit():
                records[f'{name}:{int(p.stem.removeprefix("benchmark_"))}'] = summarize(json.loads(p.read_text()))
    a, b = records[f'A_old_images:{step}'], records[f'B_hat_images:{step}']
    source = records['A_old_images:0']
    checks = {'b_cer_better_than_a': b['cer'] < a['cer'],
              'b_cer_better_than_source': b['cer'] < source['cer'],
              'b_common_group_within_1pp': b['groups']['other']['cer'] <= source['groups']['other']['cer']+.01,
              'b_uppercase_better_than_a': b['groups']['uppercase']['cer'] < a['groups']['uppercase']['cer'],
              'b_uppercase_better_than_source': b['groups']['uppercase']['cer'] < source['groups']['uppercase']['cer']}
    args.output.mkdir(parents=True, exist_ok=True)
    report = {'records': records, 'gate_checks': checks, 'gate_passed': all(checks.values()),
              'note': 'One seed, frozen guidance OCR proxy; no independent or causal style-quality claim.'}
    (args.output/'pilot_comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    rows = []
    for name, record in records.items():
        for char, stats in record['per_character'].items():
            rows.append({'trial_step': name, 'character': char, **stats})
    with (args.output/'pilot_character_errors.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({'gate_checks': checks, 'gate_passed': report['gate_passed'],
                      'source': source['cer'], 'a': a['cer'], 'b': b['cer']}, indent=2))


if __name__ == '__main__':
    main()
