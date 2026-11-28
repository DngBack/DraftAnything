"""Verdict of the visual-archetype gate (docs/261126_plan_01, section 5.3, declared 26/11/2026 before results).

Primary: pair_ok on C1+C2, paired writer bootstrap of nfd - glyph, RAW weights at 100k.
  G1: diff >= 0.10 and CI95 lower bound > 0  -> explicit factorisation clearly beats the visual archetype.
  G2: otherwise                              -> Phase 4 (C3) is required.
Side condition (recorded, does not change G1/G2): control accuracy of nfd not more than 2 points below glyph.
EMA weights are reported as a robustness check. nfd_sum is descriptive.

    python scripts/check_gate_visual.py --dir runs/eval/gate_visual_100k
"""
import argparse
import json
from pathlib import Path

THRESHOLD, CONTROL_MARGIN = 0.10, 0.02


def load(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir', type=Path, required=True)
    a = ap.parse_args()
    out = {'criteria': {'primary': 'pair_ok C1+C2, nfd - glyph, raw, 100k', 'threshold': THRESHOLD,
                        'control_margin': CONTROL_MARGIN}}
    for w in ('raw', 'ema'):
        d = a.dir / w
        if not (d / 'compare_glyph_vs_nfd_pair_ok.json').exists():
            continue
        arms = {}
        for arm in ('char', 'glyph', 'nfdsum', 'nfd'):
            g = load(d / f'{arm}.json')['generated']
            arms[arm] = {'pair_ok_C1+C2': g['C1+C2'].get('pair_acc'), 'ok_C1+C2': g['C1+C2']['acc'],
                         'pair_ok_C1': g['C1_tone_on_new_base'].get('pair_acc'),
                         'pair_ok_C2': g['C2_stacked_pair_seen_on_other_base'].get('pair_acc'),
                         'pair_ok_C3': g['C3_stacked_pair_never_seen'].get('pair_acc'),
                         'control': g['control']['acc'], 'cer_all': g['word_cer_all'],
                         'n_pos_C1+C2': g['C1+C2']['n_pos'], 'n_writers': g['C1+C2']['n_writers']}
        cmp = load(d / 'compare_glyph_vs_nfd_pair_ok.json')['C1+C2']
        ctrl = load(d / 'compare_glyph_vs_nfd_ok.json').get('control', {})
        diff, ci = cmp['diff_B_minus_A'], cmp['ci95']
        verdict = 'G1' if diff >= THRESHOLD and ci[0] > 0 else 'G2'
        out[w] = {'arms': arms, 'nfd_minus_glyph_pair_ok_C1C2': diff, 'ci95': ci, 'verdict': verdict,
                  'control_nfd_minus_glyph': ctrl.get('diff_B_minus_A'), 'control_ci95': ctrl.get('ci95'),
                  'control_ok': ctrl.get('diff_B_minus_A', 0) >= -CONTROL_MARGIN,
                  'nfdsum_vs_nfd_pair_ok_C1C2': load(d / 'compare_nfdsum_vs_nfd_pair_ok.json')['C1+C2']}
    if 'raw' in out:
        v = out['raw']['verdict']
        out['decision'] = v
        out['action'] = ('G1: finish the paper on RQ1/RQ2/RQ4/RQ5 with the current architecture; Phase 4 optional'
                         if v == 'G1' else 'G2: Phase 4 (C3) required to show the benefit of explicit factorisation')
        if 'ema' in out and out['ema']['verdict'] != v:
            out['warning'] = 'raw and EMA verdicts differ: report both, re-check at the v2/v3 schedule before claiming'
    (a.dir / 'verdict.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
