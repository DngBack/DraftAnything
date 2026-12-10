"""Freeze train-derived glyph groups and diagnostic prompts before test access."""
import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata as ud

import h5py
from research.glyph_resolution.prepare import ARMS, vowels, sha, write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('files/vietnamese/manifest.json'))
    p.add_argument('--artifacts',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    m=json.loads(a.manifest.read_text());alphabet=m['alphabet']
    with h5py.File(m['source_train'],'r') as f:
        starts=f['lb_seek_idxs'][:];lengths=f['lb_lens'][:];labels=f['lbs'][:]
    counts={}
    for group in ('train','hat_ocr'):
        counter=Counter()
        for i in m['indices'][group]:
            text=ud.normalize('NFC',''.join(chr(int(c)) for c in labels[int(starts[i]):int(starts[i])+int(lengths[i])]))
            counter.update(text)
        counts[group]=dict(counter)
    frequency={c:('rare' if counts['train'].get(c,0)<=20 else 'medium' if counts['train'].get(c,0)<=1000 else 'common') for c in alphabet}
    structure={}
    for c in alphabet:
        marks=sum(ud.combining(p)!=0 for p in ud.normalize('NFD',c))
        structure[c]='stacked' if marks>=2 else 'one_mark' if marks else 'unmarked'
    v=vowels()
    prompts=[dict(sample_id=f'diagnostic_U+{ord(c):04X}',text=c,kind='isolated_character') for c in v]
    prompts += [dict(sample_id=f'diagnostic_group_{i//6:02d}',text=' '.join(v[i:i+6]),kind='controlled_sequence') for i in range(0,144,6)]
    protocol=dict(version=1,stage='pilot; confirmation budget pending development learning curves',
                  arms=list(ARMS),confirmation_seeds=[742,743,744],
                  source_manifest_sha256=sha(a.manifest),glyph_manifest_sha256=sha(a.artifacts/'manifest.json'),
                  hard_pairs=json.loads((a.artifacts/'fixed_hard_pairs.json').read_text()),
                  primary_metrics=['natural_test_tone_error_rate','natural_test_macro_f1_accented'],guardrail='natural_test_CER',
                  primary_comparisons=[['V16','V32'],['V32','V64'],['V64','V128'],['V128','V128_to_16']],
                  secondary_comparisons=[['U16','V16'],['V16','V128_to_16']],
                  inference='paired writer percentile intervals per seed; no significance claims from unadjusted multiple intervals; report seed means/SD separately',
                  frequency_thresholds=dict(rare_max=20,medium_max=1000,source='train image transcripts only; HAT OCR counts reported separately'),
                  train_counts=counts,frequency_groups=frequency,structure_groups=structure,
                  diagnostic_prompts=prompts,
                  evaluator='pilot uses frozen supervisor OCR proxy; independent OCR reliability and blinded human/style assessment pending',
                  test_access='No test images/transcripts read by this protocol exporter',
                  writer_limitation='Metadata writer IDs do not prove physical writer separation across namespaces',
                  confirmation_budget=None,
                  mechanism='Spacing interventions require verified mark masks/manual review; do not infer masks from connected components')
    write(a.output,protocol)


if __name__=='__main__':main()
