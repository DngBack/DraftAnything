"""Uppercase Vietnamese proper-name benchmark (plan 261117_plan_03, section 7.1).

Covers all 67 uppercase accented glyphs. Scored with the frozen supervisor OCR: a development
proxy only, never used for checkpoint selection. Case confusions are not counted as diacritic
errors: diacritic metrics compare the reference with the upper-cased prediction.
"""
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from util.vietnamese_benchmark import FixedBenchmark

FONT = '/opt/conda/fonts/DejaVuSans.ttf'  # Liberation renders stacked marks poorly (Ể looks like Ế)

# (group, phrase). Proper names first; common words only for glyphs without a natural name.
BASE_CASES = [
    ('người', 'NGUYỄN ĐÌNH CHIỂU'), ('người', 'NGUYỄN THỊ DIỄM'), ('người', 'ĐỖ THỊ LIỄU'),
    ('người', 'NGUYỄN HỮU HIỂN'), ('người', 'VÕ VĂN KIỆT'), ('người', 'VŨ THỊ THỦY'),
    ('người', 'ĐẶNG THÙY TRÂM'), ('người', 'TRẦN HƯNG ĐẠO'), ('người', 'LÝ THƯỜNG KIỆT'),
    ('người', 'PHẠM HỒNG THÁI'), ('người', 'LÊ LỢI'), ('người', 'NGÔ QUYỀN'),
    ('người', 'PHAN BỘI CHÂU'), ('người', 'TÔ HIẾN THÀNH'), ('người', 'NGUYỄN TẤN DŨNG'),
    ('người', 'LÊ THỊ HẰNG'), ('người', 'LÊ VĂN LỰC'), ('người', 'Ỷ LAN'),
    ('người', 'MỴ CHÂU'), ('người', 'LỮ GIA'), ('người', 'PHÙ ĐỔNG'), ('người', 'HỒ THỊ HUYỀN'),
    ('người', 'HỒ CHÍ MINH'),
    ('địa danh', 'ĐÀ NẴNG'), ('địa danh', 'QUẢNG NGÃI'), ('địa danh', 'THỪA THIÊN HUẾ'),
    ('địa danh', 'CỬU LONG'), ('địa danh', 'VĨNH LONG'), ('địa danh', 'KỲ ANH'),
    ('địa danh', 'MỸ THO'), ('địa danh', 'HỎA LÒ'), ('địa danh', 'CẨM PHẢ'),
    ('địa danh', 'MÓNG CÁI'), ('địa danh', 'PHÚ QUỐC'), ('địa danh', 'BẮC NINH'),
    ('địa danh', 'THỚI LAI'), ('địa danh', 'LĂNG CÔ'), ('địa danh', 'ĐÈO CẢ'),
    ('địa danh', 'TRƯỜNG SA'), ('địa danh', 'BÌNH THUẬN'), ('địa danh', 'BỈM SƠN'),
    ('địa danh', 'BA BỂ'), ('địa danh', 'THỌ XUÂN'), ('địa danh', 'PHỤNG HIỆP'),
    ('địa danh', 'ỨNG HÒA'), ('địa danh', 'SÔNG BÉ'), ('địa danh', 'TUỔI TRẺ'),
    ('từ thường', 'THẲNG'), ('từ thường', 'VẼ'), ('từ thường', 'DẪN'),
    ('từ thường', 'VỠ'), ('từ thường', 'MẸ'), ('từ thường', 'SỞ'),
]

# Extra cases for Ể, Ổ, Ẵ, Ỹ, Ẩ, Ỷ (plan section 7.1).
EXTRA_CASES = [
    ('bổ sung Ể', 'BIỂN ĐÔNG'), ('bổ sung Ể', 'TIỂU LA'), ('bổ sung Ể', 'KIỂM LÂM'), ('bổ sung Ể', 'THỂ DỤC THỂ THAO'),
    ('bổ sung Ổ', 'CỔ LOA'), ('bổ sung Ổ', 'PHỔ YÊN'), ('bổ sung Ổ', 'THỔ CHU'), ('bổ sung Ổ', 'TỔ QUỐC'),
    ('bổ sung Ẵ', 'QUẢNG NAM ĐÀ NẴNG'), ('bổ sung Ẵ', 'NHẴN NHỤI'), ('bổ sung Ẵ', 'ẴM BỒNG'), ('bổ sung Ẵ', 'LẴNG NHẴNG'),
    ('bổ sung Ỹ', 'MỸ ĐÌNH'), ('bổ sung Ỹ', 'MỸ SƠN'), ('bổ sung Ỹ', 'LÊ THỊ MỸ DUYÊN'), ('bổ sung Ỹ', 'KỸ THUẬT'),
    ('bổ sung Ẩ', 'NGUYỄN THỊ CẨM TÚ'), ('bổ sung Ẩ', 'CẨM THỦY'), ('bổ sung Ẩ', 'CẨM GIÀNG'),
    ('bổ sung Ẩ', 'XUẤT NHẬP KHẨU'), ('bổ sung Ẩ', 'THẨM MỸ'),
    ('bổ sung Ỷ', 'NGUYÊN PHI Ỷ LAN'), ('bổ sung Ỷ', 'Ỷ LA'), ('bổ sung Ỷ', 'KỶ NIỆM'), ('bổ sung Ỷ', 'THẾ KỶ'),
    ('bổ sung Ỷ', 'TỶ GIÁ'), ('bổ sung Ỷ', 'KỶ LUẬT'),
]
CASES = BASE_CASES + EXTRA_CASES

TONES = set('̣̀́̉̃')
MODIFIERS = set('̛̂̆')
GROUPS = ('single_tone', 'y_i_tone', 'stacked', 'modifier')


def words():
    return sorted({w for _, phrase in CASES for w in phrase.split()})


def is_upper_accented(ch):
    return ch.isupper() and (unicodedata.normalize('NFD', ch) != ch or ch == 'Đ')


def char_group(ch):
    """single_tone: À/É/Ỏ…; y_i_tone: Ì/Ý/Ỹ…; stacked: Ắ/Ễ/Ỡ…; modifier: Â/Ă/Ơ/Ư/Đ; else None."""
    if not is_upper_accented(ch):
        return None
    if ch == 'Đ':
        return 'modifier'
    decomposed = unicodedata.normalize('NFD', ch)
    tone, modifier = any(m in TONES for m in decomposed[1:]), any(m in MODIFIERS for m in decomposed[1:])
    if tone and modifier:
        return 'stacked'
    if tone:
        return 'y_i_tone' if decomposed[0] in 'IY' else 'single_tone'
    return 'modifier'


def align_errors(ref, hyp):
    """(reference char, correct, aligned hypothesis char or '') from a Levenshtein backtrace."""
    n, m = len(ref), len(hyp)
    d = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1):
        d[i][0] = i
    for j in range(m+1):
        d[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(ref[i-1] != hyp[j-1]))
    i, j, out = n, m, []
    while i > 0:
        if j > 0 and d[i][j] == d[i-1][j-1]+(ref[i-1] != hyp[j-1]):
            out.append((ref[i-1], ref[i-1] == hyp[j-1], hyp[j-1])); i -= 1; j -= 1
        elif j > 0 and d[i][j] == d[i][j-1]+1:
            j -= 1
        else:
            out.append((ref[i-1], False, '')); i -= 1
    return out[::-1]


def score(predictions):
    """predictions: [{'writer', 'reference', 'prediction'}]. Diacritic metrics are case-insensitive."""
    from train_vietnamese import edit_distance, unaccent
    chars = sum(len(r['reference']) for r in predictions)
    per_char, confusions = defaultdict(Counter), defaultdict(Counter)
    for r in predictions:
        for ref_c, ok, hyp_c in align_errors(r['reference'], r['prediction'].upper()):
            per_char[ref_c]['n'] += 1
            per_char[ref_c]['correct'] += ok
            per_char[ref_c]['base_error'] += unaccent(ref_c) != unaccent(hyp_c)
            if not ok:
                confusions[ref_c][hyp_c or '∅'] += 1
    groups = {}
    for group in GROUPS:
        members = [c for c in per_char if char_group(c) == group]
        n = sum(per_char[c]['n'] for c in members)
        groups[group] = dict(chars=''.join(sorted(members)), samples=n,
                             accuracy=sum(per_char[c]['correct'] for c in members)/n if n else None,
                             macro_accuracy=float(np.mean([per_char[c]['correct']/per_char[c]['n'] for c in members])) if members else None)
    return dict(
        samples=len(predictions),
        cer=sum(edit_distance(r['reference'], r['prediction']) for r in predictions)/chars,
        cer_case_insensitive=sum(edit_distance(r['reference'], r['prediction'].upper()) for r in predictions)/chars,
        cer_without_diacritics=sum(edit_distance(unaccent(r['reference']), unaccent(r['prediction'].upper())) for r in predictions)
        / sum(len(unaccent(r['reference'])) for r in predictions),
        exact_case_insensitive=sum(r['reference'] == r['prediction'].upper() for r in predictions)/len(predictions),
        groups=groups,
        per_char={c: dict(samples=s['n'], accuracy=s['correct']/s['n'], base_letter_error=s['base_error']/s['n'],
                          group=char_group(c), top_confusions=confusions[c].most_common(3))
                  for c, s in sorted(per_char.items()) if is_upper_accented(c)})


class PhraseBenchmark(FixedBenchmark):
    """Generate each word across development writers and assemble phrase panels."""

    def __init__(self, manifest, num_examples, output, device, cases, panel_rows_per_page):
        self.cases = cases
        prompts = sorted({word for _, phrase in cases for word in phrase.split()})
        super().__init__(manifest, num_examples, output, device, expanded=True, prompts=prompts)
        self.style_batch = torch.cat(self.styles, 0)
        self.panel_writers = [w for w in self.writers if w < 106][:2] + [
            w for w in self.writers if 106 <= w < 295][:2
        ]
        self.rows_per_page = panel_rows_per_page

    @torch.no_grad()
    def _render(self, generator, ocr, converter, step):
        from train_vietnamese import decoded
        previous_mode = generator.training
        generator.eval()
        memory = generator.compute_style(self.style_batch)
        images, predictions = {}, []
        for word in self.prompts:
            query, _, _ = converter.encode([word])
            fake = generator.generate(memory, query.to(self.device).repeat(len(self.writers), 1))
            texts = decoded(ocr(fake), [16*len(word)]*len(self.writers), self.alphabet)
            for row, (writer, prediction) in enumerate(zip(self.writers, texts)):
                predictions.append({'writer': writer, 'reference': word, 'prediction': prediction})
                if writer in self.panel_writers:
                    images[writer, word] = fake[row, 0].clamp(-1, 1).cpu().numpy()
        metrics = dict(step=step, **self.score_predictions(predictions),
                       warning='Frozen supervisor OCR proxy; development diagnostic only, not used for checkpoint selection.',
                       predictions=predictions)
        self._save_panels(images, {(r['writer'], r['reference']): r['prediction'] for r in predictions}, step)
        (self.output/f'benchmark_{step:06d}.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
        summary = {k: metrics[k] for k in ('step', 'cer', 'cer_case_insensitive', 'cer_without_diacritics', 'exact_case_insensitive')}
        summary.update(self.score_summary(metrics))
        print(json.dumps({f'{self.label}_benchmark': summary}, ensure_ascii=False), flush=True)
        generator.train(previous_mode)
        return metrics

    def _save_panels(self, images, predictions, step):
        font, bold = ImageFont.truetype(FONT, 16), ImageFont.truetype(FONT, 18)
        label_w, cell_w, cell_h, scale = 300, 560, 104, 2
        pages = [self.cases[i:i+self.rows_per_page] for i in range(0, len(self.cases), self.rows_per_page)]
        for page_no, page in enumerate(pages, 1):
            panel = Image.new('RGB', (label_w+cell_w*len(self.panel_writers), 34+cell_h*len(page)), 'white')
            draw = ImageDraw.Draw(panel)
            for c, writer in enumerate(self.panel_writers):
                draw.text((label_w+c*cell_w+6, 8), f'writer {writer}', fill='black', font=bold)
            for r, (group, phrase) in enumerate(page):
                y = 34+r*cell_h
                draw.line([(0, y), (panel.width, y)], fill=(200, 200, 200))
                draw.text((6, y+10), phrase, fill='black', font=bold)
                draw.text((6, y+38), self.panel_label(group, phrase), fill=(90, 90, 90), font=font)
                for c, writer in enumerate(self.panel_writers):
                    parts = [Image.fromarray(((images[writer, w]+1)*127.5).astype('uint8')) for w in phrase.split()]
                    strip = Image.new('L', (sum(i.width for i in parts)+12*(len(parts)-1), 32), 255)
                    x = 0
                    for part in parts:
                        strip.paste(part, (x, 0)); x += part.width+12
                    strip = strip.resize((strip.width*scale, 32*scale), Image.Resampling.NEAREST)
                    if strip.width > cell_w-12:
                        strip = strip.resize((cell_w-12, 32*scale), Image.Resampling.BILINEAR)
                    x0 = label_w+c*cell_w+6
                    panel.paste(strip.convert('RGB'), (x0, y+6))
                    text = ' '.join(predictions[writer, w] for w in phrase.split())
                    ok = self.panel_match(phrase, text)
                    draw.text((x0, y+6+32*scale+4), 'OCR: '+text, fill=(0, 120, 0) if ok else (200, 0, 0), font=font)
            panel.save(self.output/f'panel_{step:06d}_{page_no:02d}.png')


class UppercaseBenchmark(PhraseBenchmark):
    label = 'uppercase'

    def __init__(self, manifest, num_examples, output, device, panel_rows_per_page=20):
        if set(''.join(words())) - set(manifest['alphabet']):
            raise ValueError('Uppercase benchmark has unsupported characters')
        missing = [c for c in manifest['alphabet'] if is_upper_accented(c) and not any(c in p for _, p in CASES)]
        if missing:
            raise ValueError(f'Uncovered uppercase glyphs: {missing}')
        super().__init__(manifest, num_examples, output, device, CASES, panel_rows_per_page)

    score_predictions = staticmethod(score)

    @staticmethod
    def score_summary(metrics):
        return {'group_accuracy': {g: v['accuracy'] for g, v in metrics['groups'].items()}}

    @staticmethod
    def panel_label(group, phrase):
        rare = ''.join(dict.fromkeys(c for c in phrase if is_upper_accented(c)))
        return f'[{group}] {rare}'

    @staticmethod
    def panel_match(phrase, prediction):
        return prediction.upper() == phrase
