"""Audit an existing split and add a separate HAT real-image union, without moving heldout samples."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_vietnamese import scan
from data.vietnamese import load_manifest
from research.vietcompose.orthography import decompose_character


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT/'files/vietnamese/manifest.json')
    parser.add_argument('--output', type=Path, default=ROOT/'files/vietnamese_content_v1')
    parser.add_argument('--report-output', type=Path, default=ROOT/'docs/acl_longtail/content_finetune_261117_assets')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new version rather than overwrite an audited manifest')
    manifest = load_manifest(args.manifest)
    train, _, _ = scan(Path(manifest['source_train']))
    test, _, _ = scan(Path(manifest['source_test']), True)
    groups = {name: [test[i] if name == 'test' else train[i] for i in indices]
              for name, indices in manifest['indices'].items()}
    labels_by_hash = defaultdict(set)
    for row in train+test:
        labels_by_hash[row['hash']].add(row['text'])
    seen = set()
    for name in ('test', 'val', 'train', 'hat_ocr'):
        for row in groups[name]:
            if row['invalid'] or row['hash'] in seen or len(labels_by_hash[row['hash']]) != 1:
                raise ValueError('Existing retained split failed pixel/label audit: '+name)
            seen.add(row['hash'])
    if {r['writer'] for r in groups['train']} & {r['writer'] for r in groups['val']}:
        raise ValueError('Train/validation writer overlap')
    alphabet = set(manifest['alphabet'])
    if any(set(r['text'])-alphabet for rows in groups.values() for r in rows):
        raise ValueError('Unexpected charset change')
    source_hashes = {}
    expected = json.loads((ROOT/'repro/data_fingerprints.json').read_text())['source_files']
    for key, name in [('source_train', 'train.h5'), ('source_test', 'test.h5')]:
        with Path(manifest[key]).open('rb') as handle:
            source_hashes[name] = hashlib.file_digest(handle, 'sha256').hexdigest()
        if source_hashes[name] != expected[name]['sha256']:
            raise ValueError('Source content hash mismatch: '+name)
    child = {**manifest, 'version': 2,
             'parent_manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
             'parent_manifest': str(args.manifest.resolve()),
             'indices': {**manifest['indices'], 'gan_train': manifest['indices']['train']+manifest['indices']['hat_ocr']},
             'gan_data_policy': 'HAT real images only with frozen writer; explicit support policy required',
             'source_sha256': source_hashes}
    args.output.mkdir(parents=True)
    args.report_output.mkdir(parents=True, exist_ok=True)
    (args.output/'manifest.json').write_text(json.dumps(child, ensure_ascii=False), encoding='utf-8')
    counters = {}
    for name in ('train', 'hat_ocr'):
        rows = groups[name]
        counters[name] = {'occurrences': Counter(''.join(r['text'] for r in rows)),
                          'images': Counter(c for r in rows for c in set(r['text'])),
                          'single': Counter(r['text'] for r in rows if len(r['text']) == 1),
                          'transcripts': Counter(c for text in {r['text'] for r in rows} for c in set(text))}
    priority = set('ỄỠẮỰỸỵẴẪẵỡễ')
    result = []
    for char in manifest['alphabet']:
        old, added = counters['train'], counters['hat_ocr']
        factor = decompose_character(char)
        row = {'character': char, 'codepoint': f'U+{ord(char):04X}',
               'case': factor.case, 'shape': factor.shape, 'tone': factor.tone,
               'priority': char in priority,
               'newly_covered': old['images'][char] == 0 and added['images'][char] > 0,
               'old_below_20_images': old['images'][char] < 20,
               'old_below_100_images': old['images'][char] < 100}
        for metric in ('occurrences', 'images', 'single', 'transcripts'):
            row['old_'+metric] = old[metric][char]
            row['added_'+metric] = added[metric][char]
            if metric == 'transcripts':
                row['merged_'+metric] = sum(char in t for t in {r['text'] for r in groups['train']+groups['hat_ocr']})
            else:
                row['merged_'+metric] = old[metric][char]+added[metric][char]
        result.append(row)
    with (args.report_output/'character_coverage.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]))
        writer.writeheader(); writer.writerows(result)
    report = {'split_sizes': {k: len(v) for k, v in child['indices'].items()},
              'genuine_train_writers': len({r['writer'] for r in groups['train']}),
              'newly_covered': ''.join(r['character'] for r in result if r['newly_covered']),
              'characters_with_added_images': sum(r['added_images'] > 0 for r in result),
              'charset_size': len(manifest['alphabet']), 'source_sha256': source_hashes,
              'checks': {'retained_images_valid': True, 'no_exact_pixel_duplicates': True,
                         'no_retained_ambiguous_labels': True, 'train_val_writers_disjoint': True,
                         'original_splits_preserved': True},
              'caveats': ['Exact pixel audit does not establish absence of near duplicates or real writer overlap with test.',
                          'OCR warmup has already seen HAT; these are new GAN real images, not new OCR samples.'],
              'characters': result}
    (args.report_output/'coverage_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != 'characters'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
