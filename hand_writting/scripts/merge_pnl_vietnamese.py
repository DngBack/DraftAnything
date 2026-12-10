"""Append the PNL word-level handwriting release to the VATr-pp Vietnamese training data.

    python scripts/merge_pnl_vietnamese.py \
        --release /home/giaphk/hand_writing_data/releases/handwriting_word_v1.0 \
        --source /home/giaphk/SpiS-GAN/data/VNOnDB_ViHTGen_HAT2023 \
        --out /home/giaphk/SpiS-GAN/data/VNOnDB_ViHTGen_HAT2023_PNL_v1.0

Output (the source folder and the VATr-pp manifest are never modified):
    <out>/train.h5            source train.h5 + all PNL images appended at the end
    <out>/test.h5             byte copy of the source test.h5
    <out>/manifest.json       VATr-pp manifest (train_vietnamese.py --manifest); every PNL index
                              appended to 'train' -- no validation split, no held-out filtering;
                              'val', 'test', 'hat_ocr' unchanged. Child of the parent manifest
                              ('parent_manifest_sha256', accepted by --finetune-from)
    <out>/merge_report.json   hashes, checks, per-sample provenance (h5 index -> PNL id, flags)

Preprocessing = the convention used for every earlier merge into these HDF5 files
(SpiS-GAN scripts/merge_vnondb_vihtgen_hat2023.py): RGB -> grey (ITU-R 601 luma),
resize to height 32 keeping the aspect ratio (area averaging when shrinking, bicubic
when enlarging), uint8, white background, ink dark. Nothing else: the PNL crops are
already tight (ink bbox + 2 px) on near-white paper, so after resizing ink fills
~30 of 32 rows with a 1 px margin, as in VNOnDB.

Writer ids: one per PNL writer (NVxx, sorted), starting at max(wids of the source
train.h5) + 1. The source ids >= 295 are HAT2023 pseudo-writers (one per image), so
the PNL range is recorded in the manifest ('extra_writer_sources'). NOTE: VATr-pp
(data/vietnamese.py) hard-codes "wid >= 295 = HAT pseudo-writer", so these ids are
treated as HAT there until that check reads the manifest.
"""
import argparse
import hashlib
import json
import os
import shutil
import unicodedata as ud
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

VATR = Path(__file__).resolve().parents[1] / 'VATr-pp'
VN_TRAIN_SHA = '95d2aa9d849553f94ee99346f1faf7acb1c5f4a10ab73100d5f7c1d08faf99e8'   # VATr-pp repro/data_fingerprints.json
VN_TEST_SHA = '9814da1acc22bd0ddd21cfee9183bf49a7e62faaf7ea55057b42e883b1c37a28'

KEYS = ('imgs', 'img_seek_idxs', 'img_lens', 'lbs', 'lb_seek_idxs', 'lb_lens', 'wids')
H = 32


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def preprocess(path):
    with Image.open(path) as im:
        assert im.mode in ('RGB', 'L'), (path, im.mode)
        g = im.convert('L')
    w, h = g.size
    nw = max(1, round(w * H / h))
    g = g.resize((nw, H), Image.BOX if h > H else Image.BICUBIC)
    return np.asarray(g, dtype=np.uint8)


def check_release(release):
    """Every image listed in SHA256SUMS matches, and samples.jsonl == labels.tsv."""
    sums = {}
    for line in (release / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        sums[name.lstrip('*')] = digest
    rows = [json.loads(l) for l in (release / 'samples.jsonl').read_text(encoding='utf-8').splitlines() if l]
    tsv = dict(l.split('\t') for l in (release / 'labels.tsv').read_text(encoding='utf-8').splitlines() if l)
    assert len(rows) == len(tsv) == len({r['id'] for r in rows}), 'samples.jsonl / labels.tsv mismatch'
    for r in rows:
        assert tsv[r['image']] == r['transcription'], r['id']
        assert sha256(release / r['image']) == sums[r['image']], f'checksum mismatch: {r["image"]}'
    return rows


def merge(release, source, out, manifest_path):
    release, source, out = release.resolve(), source.resolve(), out.resolve()
    staging = out.with_name(out.name + '.partial')
    if out.exists() or staging.exists():
        raise FileExistsError(f'choose a fresh output folder (also remove {staging})')
    src_sha = {'train.h5': sha256(source / 'train.h5'), 'test.h5': sha256(source / 'test.h5')}
    assert src_sha == {'train.h5': VN_TRAIN_SHA, 'test.h5': VN_TEST_SHA}, 'source is not the fingerprinted VN data'
    man = json.loads(Path(manifest_path).read_text())
    alphabet = set(man['alphabet'])

    rows = check_release(release)
    for r in rows:
        t = r['transcription']
        assert t and t == ud.normalize('NFC', t) and set(t) <= alphabet, (r['id'], t)
    rows.sort(key=lambda r: r['id'])                     # deterministic h5 order
    arrays = [preprocess(release / r['image']) for r in rows]

    staging.mkdir(parents=True)
    try:
        shutil.copyfile(source / 'train.h5', staging / 'train.h5')
        shutil.copyfile(source / 'test.h5', staging / 'test.h5')
        with h5py.File(staging / 'train.h5', 'r+') as dst:
            assert set(dst) == set(KEYS) and dst['imgs'].shape[0] == H
            base_n = len(dst['wids'])
            first_writer = int(dst['wids'][:].max()) + 1
            names = sorted({r['writer_id'] for r in rows})
            writer_ids = {n: first_writer + k for k, n in enumerate(names)}
            widths = np.array([a.shape[1] for a in arrays], np.int64)
            lengths = np.array([len(r['transcription']) for r in rows], np.int64)
            img0, lb0 = dst['imgs'].shape[1], len(dst['lbs'])
            img1, lb1 = img0 + int(widths.sum()), lb0 + int(lengths.sum())
            assert max(img1, lb1) <= np.iinfo(np.int32).max
            new = {'img_lens': widths, 'img_seek_idxs': img0 + np.r_[0, np.cumsum(widths[:-1])],
                   'lb_lens': lengths, 'lb_seek_idxs': lb0 + np.r_[0, np.cumsum(lengths[:-1])],
                   'wids': np.array([writer_ids[r['writer_id']] for r in rows], np.int64)}
            for k, v in new.items():
                dst[k].resize((base_n + len(rows),))
                dst[k][base_n:] = v
            dst['imgs'].resize((H, img1))
            dst['imgs'][:, img0:] = np.concatenate(arrays, axis=1)
            dst['lbs'].resize((lb1,))
            dst['lbs'][lb0:] = [ord(c) for r in rows for c in r['transcription']]
        new_idx = list(range(base_n, base_n + len(rows)))

        # ---- validation: original prefix untouched, layout contiguous, appended data exact
        with h5py.File(source / 'train.h5', 'r') as src, h5py.File(staging / 'train.h5', 'r') as dst:
            n0 = src['imgs'].shape[1]
            for s in range(0, n0, 1 << 20):
                assert np.array_equal(src['imgs'][:, s:s + (1 << 20)], dst['imgs'][:, s:min(s + (1 << 20), n0)])
            for k in KEYS[1:]:
                assert src[k].dtype == dst[k].dtype and np.array_equal(src[k][:], dst[k][:len(src[k])]), k
            for p, size in (('img', dst['imgs'].shape[1]), ('lb', len(dst['lbs']))):
                s, l = dst[f'{p}_seek_idxs'][:], dst[f'{p}_lens'][:]
                assert s[0] == 0 and (l > 0).all() and np.array_equal(s[1:], s[:-1] + l[:-1])
                assert int(s[-1] + l[-1]) == size
            px, st, ln = dst['imgs'][:], dst['img_seek_idxs'][:], dst['img_lens'][:]
            lbs, ls, ll, wd = dst['lbs'][:], dst['lb_seek_idxs'][:], dst['lb_lens'][:], dst['wids'][:]
            for i, r, a in zip(new_idx, rows, arrays):
                assert np.array_equal(px[:, st[i]:st[i] + ln[i]], a)
                assert ''.join(map(chr, lbs[ls[i]:ls[i] + ll[i]])) == r['transcription']
                assert int(wd[i]) == writer_ids[r['writer_id']]
            old_writers = set(src['wids'][:].tolist())
            assert old_writers.isdisjoint(writer_ids.values())
        assert sha256(staging / 'test.h5') == VN_TEST_SHA
        assert {k: sha256(source / k) for k in src_sha} == src_sha     # source untouched

        out_sha = {'train.h5': sha256(staging / 'train.h5'), 'test.h5': VN_TEST_SHA}
        new_man = dict(man)
        new_man['indices'] = {k: list(v) for k, v in man['indices'].items()}
        assert set(new_idx).isdisjoint(set().union(*man["indices"].values()))
        new_man['indices']['train'] = man['indices']['train'] + new_idx
        new_man.update(
            source_train=str(out / 'train.h5'), source_test=str(out / 'test.h5'),
            # load_manifest checks size + mtime_ns; stat the staged files (os.rename keeps both)
            source_files={k: {'size': (staging / k).stat().st_size, 'mtime_ns': (staging / k).stat().st_mtime_ns}
                          for k in ('train.h5', 'test.h5')},
            source_sha256=out_sha,
            parent_manifest=str(Path(manifest_path).resolve()), parent_manifest_sha256=sha256(manifest_path),
            extra_writer_sources={'PNL': {
                'writers': [min(writer_ids.values()), max(writer_ids.values())],
                'writer_map': writer_ids,
                'indices': [new_idx[0], new_idx[-1]],
                'split': 'train (all samples; no validation split, no held-out filtering)',
                'release': str(release),
                'release_version': json.loads((release / 'metadata.json').read_text())['version'],
            }})
        (staging / 'manifest.json').write_text(json.dumps(new_man, ensure_ascii=False))
        report = {
            'source': str(source), 'source_sha256': src_sha, 'output_sha256': out_sha,
            'manifest_sha256': sha256(staging / 'manifest.json'),
            'release': str(release), 'release_sha256sums_sha256': sha256(release / 'SHA256SUMS'),
            'preprocess': 'RGB->L (PIL, ITU-R 601), resize to height 32 keeping aspect (BOX if shrinking else BICUBIC)',
            'original_samples': base_n, 'added_samples': len(rows), 'total_samples': base_n + len(rows),
            'writer_ids': writer_ids,
            'validation': {'release_checksums': True, 'original_prefix_all_arrays_equal': True,
                           'contiguous_seeks': True, 'appended_pixels_labels_writers_equal': True,
                           'new_writer_ids_disjoint': True, 'test_h5_unchanged': True,
                           'source_files_unchanged': True},
            'samples': [{'h5_index': i, 'id': r['id'], 'writer': r['writer_id'],
                         'writer_id': writer_ids[r['writer_id']], 'text': r['transcription'],
                         'item_type': r['item_type'], 'flags': r['flags'],
                         'src_size': [r['width'], r['height']], 'width32': int(a.shape[1])}
                        for i, r, a in zip(new_idx, rows, arrays)]}
        (staging / 'merge_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1))
        os.rename(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps({k: v for k, v in report.items() if k != 'samples'}, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--release', type=Path, required=True)
    ap.add_argument('--source', type=Path, default=Path('/home/giaphk/SpiS-GAN/data/VNOnDB_ViHTGen_HAT2023'))
    ap.add_argument('--out', type=Path, default=Path('/home/giaphk/SpiS-GAN/data/VNOnDB_ViHTGen_HAT2023_PNL_v1.0'))
    ap.add_argument('--manifest', type=Path, default=VATR / 'files/vietnamese/manifest.json')
    a = ap.parse_args()
    merge(a.release, a.source, a.out, a.manifest)


if __name__ == '__main__':
    main()
