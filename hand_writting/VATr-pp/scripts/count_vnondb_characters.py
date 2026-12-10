"""Count Vietnamese letters in original paragraph InkML using original file splits.

This measures paragraph transcripts, not the segmented word-image dataset.
"""
import argparse
import csv
import hashlib
import json
import unicodedata as ud
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

GROUPS = ['aàáảãạ', 'ăằắẳẵặ', 'âầấẩẫậ', 'b', 'c', 'd', 'đ',
          'eèéẻẽẹ', 'êềếểễệ', 'g', 'h', 'iìíỉĩị', 'k', 'l', 'm', 'n',
          'oòóỏõọ', 'ôồốổỗộ', 'ơờớởỡợ', 'p', 'q', 'r', 's', 't',
          'uùúủũụ', 'ưừứửữự', 'v', 'x', 'yỳýỷỹỵ']
LETTERS = ''.join(GROUPS)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    counts, summary, provenance, file_sets = {}, {}, {}, {}
    assert len(LETTERS) == len(set(LETTERS)) == 89
    for split in ['train', 'validation', 'test']:
        split_path = args.source / (split + '_set.txt')
        names = split_path.read_text(encoding='utf-8-sig').split()
        assert len(names) == len(set(names)), 'Duplicate split entries'
        file_sets[split] = set(names)
        count, outside, writers = Counter(), Counter(), set()
        paragraphs = 0
        hashes = {}
        for name in names:
            path = args.source / 'InkData' / name
            raw = path.read_bytes()
            hashes[name] = hashlib.sha256(raw).hexdigest()
            root = ET.fromstring(raw)
            for node in root.iter():
                node.tag = node.tag.rsplit('}', 1)[-1]
            writers.add(root.findtext('./annotationXML/Writer_ID'))
            for group in root.findall('./traceGroup'):
                text = group.findtext('./annotationXML/Tg_Truth')
                if text is None:
                    text = group.findtext('./annotationXML/Tag_Truth')
                if text is None:
                    raise ValueError('Missing transcript: ' + str(path))
                text = ud.normalize('NFC', ud.normalize('NFC', text).lower())
                count.update(c for c in text if c in LETTERS)
                outside.update(c for c in text if c not in LETTERS)
                paragraphs += 1
        counts[split] = count
        summary[split] = dict(files=len(names), writers=len(writers), paragraphs=paragraphs,
                              vietnamese_letter_tokens=count.total(), covered=sum(count[c] > 0 for c in LETTERS),
                              missing=[c for c in LETTERS if count[c] == 0],
                              rare_below_10={c: count[c] for c in LETTERS if 0 < count[c] < 10},
                              excluded_tokens=outside.total(), excluded_counts=dict(outside))
        provenance[split] = dict(split_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest(),
                                 inkml_sha256=hashes)
    assert not (file_sets['train'] & file_sets['validation'] or file_sets['train'] & file_sets['test'] or file_sets['test'] & file_sets['validation'])
    with (args.output/'characters.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['character', 'unicode', 'base', 'train_count', 'validation_count', 'test_count',
                    'total_count', 'train_pct', 'validation_pct', 'test_pct'])
        for c in LETTERS:
            nums = [counts[s][c] for s in counts]
            w.writerow([c, f'U+{ord(c):04X}', next(g[0] for g in GROUPS if c in g), *nums, sum(nums),
                        *[100*counts[s][c]/summary[s]['vietnamese_letter_tokens'] for s in counts]])
    payload = dict(scope='Original paragraph transcripts; not word-image split counts',
                   source=str(args.source), normalization='NFC -> lower -> NFC; accents retained',
                   alphabet=LETTERS, alphabet_size=89, splits=summary, provenance=provenance)
    (args.output/'summary.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# Phân bố ký tự VNOnDB theo ba split gốc', '',
             'Nguồn: transcript `Tg_Truth` trong InkML cấp đoạn văn, theo ba danh sách split gốc.',
             'Đây không phải thống kê trực tiếp trên 110.746 ảnh từ của VNOnDB-Word. Không dùng split chia lại của VATr++.',
             'Bản sao dữ liệu: https://github.com/phuduong24h/ocr-handwriting-system/tree/8916114558d2917c391d91ad5ad64e4a69972fbb/data/VNOnDB_Paragraph',
             'Chuẩn hóa NFC, gộp hoa/thường; giữ riêng các dấu thanh. Đếm 89 chữ: 29 chữ cái và 60 biến thể có dấu thanh. Loại số, khoảng trắng, dấu câu, f/j/w/z và ký tự ngoài bảng.',
             'Tỷ lệ trong CSV tính trên tổng lượt chữ tiếng Việt của từng split. Không loại trùng hay lọc CTC.', '',
             '| Split | File InkML | Đoạn | Writer ID | Lượt chữ tiếng Việt | Độ phủ |',
             '|---|---:|---:|---:|---:|---:|']
    for s, v in summary.items():
        lines.append(f"| {s} | {v['files']} | {v['paragraphs']} | {v['writers']} | {v['vietnamese_letter_tokens']:,} | {v['covered']}/89 |")
    lines += ['', 'Lưu ý: đây là ID trong bản sao, không tự gộp ID. Bản sao có 1.144 đoạn; công bố gốc nêu 1.146 đoạn, nên chưa xác minh được tính đầy đủ so với bản chính thức.', '',
              '| Ký tự | Train | Validation | Test | Tổng |', '|---|---:|---:|---:|---:|']
    for c in LETTERS:
        nums = [counts[s][c] for s in counts]
        lines.append('| ' + ' | '.join([c, *[f'{n:,}' for n in nums], f'{sum(nums):,}']) + ' |')
    lines += ['', '## Ký tự vắng mặt và hiếm', '']
    for s, v in summary.items():
        lines += [f"- {s}: thiếu {', '.join(v['missing']) or 'không có'}; xuất hiện 1–9 lần: {v['rare_below_10']}."]
    lines += ['', '## Tái lập', '', '```bash',
              f'python scripts/count_vnondb_characters.py --source {args.source} --output {args.output}', '```']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        values = np.array([[100*counts[s][c]/summary[s]['vietnamese_letter_tokens'] for c in LETTERS] for s in counts])
        fig, axes = plt.subplots(3, 1, figsize=(20, 10), sharex=True)
        for ax, (s, row) in zip(axes, zip(counts, values)):
            ax.bar(range(89), row, color='#247b95')
            ax.set_ylabel(s+' (%)')
            ax.grid(axis='y', alpha=.2)
        axes[-1].set_xticks(range(89), list(LETTERS), fontsize=9)
        fig.suptitle('VNOnDB paragraph transcripts: Vietnamese letters, case-insensitive')
        fig.tight_layout()
        fig.savefig(args.output/'distribution.png', dpi=180)
        plt.close(fig)
    except ImportError:
        pass
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
