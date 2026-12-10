"""More filled withdrawal-slip samples whose person names are written in Vietnamese UPPERCASE.

1. Screening: every candidate uppercase name token (family / middle / given name) is generated
   with the style selected for each form (run.json of the style-search run). A token is kept only
   if the benchmark OCR reads it exactly with every form's style and its CTC loss is low; tokens can
   also be rejected by hand after looking at screening/name_screening.png (--reject).
2. Samples: names are composed only from kept tokens; the other fields get new, consistent,
   fictitious content (amount in words generated from the figure, address/branch/issue place from
   the same province, valid dates). Rendering is identical to fill_blank_forms.py.

Usage:
  python scripts/fill_forms_uppercase_names.py --samples 3
"""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import unicodedata as ud

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fill_blank_forms as F  # noqa: E402

FAMILY = 'NGUYỄN TRẦN LÊ PHẠM HOÀNG HUỲNH PHAN VŨ VÕ ĐẶNG BÙI ĐỖ HỒ NGÔ DƯƠNG LÝ ĐINH ĐÀO TRỊNH MAI LƯƠNG LÂM CAO TÔ HÀ'
# gendered middle / given names so composed names sound natural
MIDDLE_M = 'VĂN HỮU ĐỨC MINH THANH QUỐC XUÂN HOÀI GIA BẢO TUẤN TRUNG ANH'
MIDDLE_F = 'THỊ NGỌC THU THANH XUÂN HOÀI KIM HỒNG MINH BẢO ANH'
GIVEN_M = ('AN ANH BÌNH CƯỜNG DŨNG DƯƠNG ĐỨC HẢI HIẾU HOÀNG HÙNG HUY KHÁNH LONG MINH NAM PHONG QUÂN '
           'QUANG SƠN TÂM THẮNG TRƯỜNG TÚ TUẤN VINH LỘC TRUNG')
GIVEN_F = 'ANH GIANG HÀ HƯƠNG LAN LINH MAI NGÂN NGỌC NHUNG PHƯƠNG THẢO TRANG YẾN HẰNG HOA TÂM'
MIDDLE = ' '.join(dict.fromkeys(f'{MIDDLE_M} {MIDDLE_F}'.split()))
GIVEN = ' '.join(dict.fromkeys(f'{GIVEN_M} {GIVEN_F}'.split()))

# province -> district -> wards/communes (administrative units before the 2025 merger)
PLACES = {
    'Hà Nội': {'Cầu Giấy': ['Yên Hòa', 'Dịch Vọng', 'Mai Dịch'], 'Đống Đa': ['Kim Liên', 'Láng Hạ'],
               'Ba Đình': ['Phúc Xá', 'Kim Mã']},
    'Hải Phòng': {'Kiến An': ['Lãm Hà', 'Đồng Hòa'], 'Hải An': ['Đằng Lâm', 'Cát Bi'], 'Lê Chân': ['An Biên', 'Dư Hàng']},
    'Đà Nẵng': {'Liên Chiểu': ['Hòa Khánh', 'Hòa Minh'], 'Sơn Trà': ['An Hải', 'Mân Thái'], 'Hải Châu': ['Thạch Thang']},
    'Nam Định': {'Mỹ Lộc': ['Mỹ Hưng', 'Mỹ Thắng'], 'Vụ Bản': ['Liên Minh', 'Đại An'], 'Nam Trực': ['Nam Giang', 'Nam Hồng']},
    'Thái Bình': {'Vũ Thư': ['Song Lãng', 'Tân Hòa'], 'Kiến Xương': ['Thanh Tân', 'Bình Minh'], 'Đông Hưng': ['Đông La']},
    'Nghệ An': {'Diễn Châu': ['Diễn Kỷ', 'Diễn Hồng'], 'Nghi Lộc': ['Nghi Phong'], 'Hưng Nguyên': ['Hưng Thịnh']},
}
DETAILS = ['Rút tiền chi tiêu cá nhân', 'Rút tiền đóng học phí', 'Rút tiền mua xe máy', 'Rút tiền sửa nhà',
           'Rút tiền gửi tiết kiệm', 'Rút tiền thanh toán hợp đồng', 'Rút tiền trả nợ', 'Rút tiền mua vật liệu']
DIGITS = 'không một hai ba bốn năm sáu bảy tám chín'.split()


def read_triple(n, first=False):
    """Vietnamese words for 0..999 (inside a larger number unless first)."""
    h, t, u = n // 100, n // 10 % 10, n % 10
    out = []
    if h or not first:
        out += [DIGITS[h], 'trăm']
    if t == 0 and u:
        if h or not first:
            out.append('linh')
        out.append(DIGITS[u])
    elif t == 1:
        out.append('mười')
        if u:
            out.append('lăm' if u == 5 else DIGITS[u])
    elif t > 1:
        out += [DIGITS[t], 'mươi']
        if u:
            out.append({1: 'mốt', 5: 'lăm', 4: 'tư'}.get(u, DIGITS[u]))
    return out


def amount_words(n):
    parts = []
    first = True
    for value, unit in [(n // 10**9, 'tỷ'), (n // 10**6 % 1000, 'triệu'), (n // 1000 % 1000, 'nghìn'), (n % 1000, '')]:
        if value:
            parts += read_triple(value, first) + ([unit] if unit else [])
            first = False
    text = ' '.join(parts)
    return text[0].upper() + text[1:]


def fmt_amount(n, sep):
    return f'{n:,}'.replace(',', sep)


def make_content(form, rng, names):
    family, groups = names

    def person():
        middle, given = groups[rng.choice([g for g in groups if groups[g][1]])]
        f = rng.choice(family)
        g = rng.choice([x for x in given if x != f] or given)
        mids = [x for x in middle if x not in (f, g)]
        return ' '.join([f] + ([rng.choice(mids)] if mids and rng.random() < 0.9 else []) + [g])
    holder = person()
    receiver = holder if rng.random() < 0.5 else person()
    province = rng.choice(list(PLACES))
    district = rng.choice(list(PLACES[province]))
    ward = rng.choice(PLACES[province][district])

    def other_address():
        d = rng.choice(list(PLACES[province]))
        return f'{rng.choice(PLACES[province][d])}, {d}, {province}'
    day = lambda y: f'{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{y}'  # noqa: E731
    # short amount wording so it fits one line: X triệu / X triệu Y trăm nghìn
    millions = rng.choice([2, 3, 5, 8, 10, 12, 15, 20, 25, 30, 45, 50, 60, 75, 120, 150, 200, 350])
    hundreds = rng.choice([0, 0, 0, 5]) if millions < 100 else 0
    amount = millions * 10**6 + hundreds * 10**5
    digits = lambda n: ''.join(str(rng.randint(0, 9)) for _ in range(n))  # noqa: E731
    c = dict(transaction_date=day(2025), account_name=holder, receiver_name=receiver,
             amount_words=amount_words(amount), details=rng.choice(DETAILS),
             issue_date=day(rng.randint(2016, 2023)), issue_place=province,
             address=f'{ward}, {district}, {province}', phone='09' + digits(8))
    if form == 'bidv':
        c.update(reference_no=digits(5), account_no='21' + digits(8), amount_digits=fmt_amount(amount, ' '),
                 exchange_currency='USD', exchange_rate=f'25.{rng.randint(1, 4)}00', identity_no='0' + digits(8))
    elif form == 'lpbank':
        c.update(reference_no=digits(7), account_no=digits(8), bank_branch=district, province_city=province,
                 bank_charge=rng.choice(['10.000', '20.000', '22.000']), amount_digits=fmt_amount(amount, '.'),
                 identity_no=f'0{digits(2)} {digits(3)} {digits(3)}')
    elif form == 'techcombank':
        c.update(reference_no=digits(7), account_no='19' + digits(9), bank_branch=district, province_city=province,
                 amount_digits=fmt_amount(amount, '.'), identity_no='1' + digits(8), nationality='Việt Nam')
    elif form == 'vietcombank':
        c.update(account_no=f'0{digits(3)} {digits(3)} {digits(6)}', bank_name='Vietcombank',
                 amount_digits=fmt_amount(amount, '.'), amount_words=amount_words(amount) + ' đồng',
                 identity_no=f'{digits(3)} {digits(3)} {digits(3)}',
                 receiver_address=other_address())
    return {k: ud.normalize('NFC', v) for k, v in c.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=F.DEFAULT_CKPT)
    p.add_argument('--ocr', type=Path, default=F.DEFAULT_OCR)
    p.add_argument('--style-run', type=Path, default=F.DATA / 'filled_forms_vatrpp_v2' / 'run.json',
                   help='run.json of fill_blank_forms.py --style-mode search (selected style per form)')
    p.add_argument('--output', type=Path, default=F.DATA / 'filled_forms_vatrpp_uppercase_names')
    p.add_argument('--samples', type=int, default=3, help='samples per form')
    p.add_argument('--max-ctc', type=float, default=0.3, help='max OCR CTC loss per char (any form) for a kept token')
    p.add_argument('--reject', default='', help='comma-separated tokens rejected after visual review')
    p.add_argument('--accept', default='', help='comma-separated tokens kept after visual review despite OCR')
    p.add_argument('--seed', type=int, default=2025)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    os.chdir(F.ROOT)
    torch.set_num_threads(4)
    start = time.time()
    out = args.output.resolve()
    for sub in ('fields', 'screening'):
        (out / sub).mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    manifest = F.load_manifest(Path(ckpt['config']['manifest']), verify_sources=False)
    cfg = F.model_args(manifest, args.device, not ckpt['config']['legacy_generator_layout'])
    cfg.correct_style_layout = not ckpt['config']['legacy_generator_layout']
    model = F.Generator(cfg).to(args.device).eval()
    model.load_state_dict(ckpt['model']['G'], strict=True)
    converter = F.strLabelConverter(ckpt['alphabet'])
    ocr = F.CRNN(F.model_args(manifest, args.device)).to(args.device).eval()
    ocr.load_state_dict(torch.load(args.ocr, map_location='cpu', weights_only=True))
    n_support = ckpt['config']['num_examples']
    style_run = json.loads(args.style_run.read_text())
    assert style_run.get('style_mode') == 'search', 'style run must come from --style-mode search'
    det = json.loads((F.DATA / 'detections' / 'detections.json').read_text())
    font = ImageFont.truetype('/opt/conda/fonts/DejaVuSans.ttf', 18)

    # ---- rebuild each form's selected style (same crops, same RNG seeds as the style search)
    forms = {}
    for im_info in det['images']:
        form = Path(im_info['image']).stem
        info = next(f for f in style_run['forms'] if f['form'] == form)
        scores = {x['set']: x for x in info['style_set_scores']}
        original = Image.open(F.DATA / im_info['image']).convert('RGB')
        blank = Image.open(F.DATA / 'blank_forms_viteraser' / f'{form}_blank.png').convert('RGB')
        regions = [r for r in im_info['regions'] if r['kind'] == 'handwritten_text']
        crops = F.style_crops_v2(original, blank, regions)
        memories = []
        with torch.inference_mode():
            for set_id in info['style_set_order']:
                v = scores[set_id]
                chosen = F.sample_support(crops, n_support, random.Random(style_run['seed'] + v['subset']))
                assert [c['region'] for c in chosen] == v['regions'], f'{form}: style set {set_id} not reproduced'
                sup = [F.stroke_adjust(F.to_support(c['image']), v['stroke']) for c in chosen]
                st = torch.stack([F.to_tensor(im)[0] for im in sup]).unsqueeze(0).to(args.device)
                memories.append(model.compute_style(st))
        fields = {}
        for r in regions:
            fields.setdefault(r['field'], []).append(r['bbox_xyxy'])
        forms[form] = dict(blank=blank, fields=fields, memories=memories, color=tuple(info['ink_rgb']),
                           style=[dict(set=s, subset=scores[s]['subset'], stroke=scores[s]['stroke'])
                                  for s in info['style_set_order']])

    def gen(form, text):
        best = None
        for k, memory in enumerate(forms[form]['memories']):
            fake = F.render_piece(model, memory, converter, text, args.device)
            cer, ctc, pred = F.ocr_score(ocr, converter, ckpt['alphabet'], fake, text)
            if best is None or (cer, ctc) < best[:2]:
                best = (cer, ctc, pred, k, fake)
            if cer == 0:
                break
        cer, ctc, pred, k, fake = best
        return F.piece_image(fake), dict(piece=text, ocr=pred, cer=round(cer, 3), ctc=round(ctc, 3), support_set=k)

    # ---- 1. screening of uppercase name tokens
    tokens = list(dict.fromkeys(ud.normalize('NFC', t) for t in f'{FAMILY} {MIDDLE} {GIVEN}'.split()))
    rejected = {ud.normalize('NFC', t) for t in args.reject.split(',') if t}
    accepted = {ud.normalize('NFC', t) for t in args.accept.split(',') if t}
    screening, images = [], {}
    with torch.inference_mode():
        for t in tokens:
            row = dict(token=t, forms={})
            for form in forms:
                im, log = gen(form, t)
                images[t, form] = im
                row['forms'][form] = dict(ocr=log['ocr'], cer=log['cer'], ctc=log['ctc'])
            row['ocr_pass'] = all(v['cer'] == 0 and v['ctc'] <= args.max_ctc for v in row['forms'].values())
            row['kept'] = (row['ocr_pass'] or t in accepted) and t not in rejected
            row['review'] = 'rejected' if t in rejected else ('accepted' if t in accepted else '')
            screening.append(row)
    cell, rows_per_page = 260, 30
    for page, offset in enumerate(range(0, len(screening), rows_per_page), 1):
        subset = screening[offset:offset + rows_per_page]
        sheet = Image.new('RGB', (190 + cell * len(forms), 40 + 72 * len(subset)), 'white')
        d = ImageDraw.Draw(sheet)
        for j, form in enumerate(forms):
            d.text((190 + j * cell, 10), form, fill='black', font=font)
        for i, row in enumerate(subset):
            y = 40 + i * 72
            status = {'rejected': 'loại (xem tay)', 'accepted': 'GIỮ (xem tay)'}.get(
                row['review'], 'GIỮ' if row['kept'] else 'loại OCR')
            d.text((6, y + 8), row['token'], fill='black', font=font)
            d.text((6, y + 32), status, fill=(0, 128, 0) if row['kept'] else (200, 0, 0), font=font)
            for j, form in enumerate(forms):
                im = images[row['token'], form]
                im = im.resize((im.width * 2, 64))
                im.thumbnail((cell - 10, 64))
                sheet.paste(im, (190 + j * cell, y))
                v = row['forms'][form]
                d.text((190 + j * cell + 2, y + 52), f"{v['ocr']}  ctc {v['ctc']}", fill=(90, 90, 90),
                       font=ImageFont.truetype('/opt/conda/fonts/DejaVuSans.ttf', 11))
            d.line((0, y + 70, sheet.width, y + 70), fill=(220, 220, 220))
        sheet.save(out / 'screening' / f'name_screening_{page:02d}.png')
    kept = {t for t in tokens if next(r for r in screening if r['token'] == t)['kept']}
    keep = lambda grp: [ud.normalize('NFC', t) for t in grp.split() if ud.normalize('NFC', t) in kept]  # noqa: E731
    family = keep(FAMILY)
    groups = {'nam': (keep(MIDDLE_M), keep(GIVEN_M)), 'nữ': (keep(MIDDLE_F), keep(GIVEN_F))}
    (out / 'screening' / 'name_screening.json').write_text(json.dumps(dict(
        max_ctc=args.max_ctc, rejected_by_hand=sorted(rejected), accepted_by_hand=sorted(accepted),
        kept_family=family, kept=dict((g, dict(middle=m, given=gv)) for g, (m, gv) in groups.items()),
        tokens=screening), ensure_ascii=False, indent=2))
    print('kept family:', ' '.join(family))
    for g, (m, gv) in groups.items():
        print(f'kept {g}: middle {" ".join(m)} | given {" ".join(gv)}')
    assert family and any(gv for _, gv in groups.values()), 'not enough kept name tokens'
    lists = (family, groups)

    # ---- 2. samples
    rng = random.Random(args.seed)
    meta = dict(checkpoint=str(args.checkpoint), checkpoint_step=ckpt['step'], style_run=str(args.style_run),
                seed=args.seed, samples=[])
    for form, fm in forms.items():
        for i in range(1, args.samples + 1):
            content = make_content(form, rng, lists)
            missing = set(fm['fields']) - set(content)
            assert not missing, f'{form}: no content for {missing}'
            prefix = f'{form}_{i:02d}'
            with torch.inference_mode():
                filled, records, word_log = F.render_fields(fm['blank'], fm['fields'], content,
                                                            lambda t: gen(form, t), fm['color'],
                                                            out / 'fields', prefix)
            filled.save(out / f'{prefix}_filled.png')
            bad = [x for x in word_log if x['cer'] > 0]
            meta['samples'].append(dict(form=form, sample=i, image=f'{prefix}_filled.png', style=fm['style'],
                                        content=content, lines=records, words=word_log))
            print(f"{prefix}: {content['account_name']} / {content['receiver_name']}; "
                  f"OCR-misread pieces {len(bad)}/{len(word_log)}: {[x['piece'] for x in bad]}", flush=True)
    meta['elapsed_seconds'] = round(time.time() - start, 2)
    (out / 'run.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(json.dumps(dict(output=str(out), seconds=meta['elapsed_seconds'])), flush=True)


if __name__ == '__main__':
    main()
