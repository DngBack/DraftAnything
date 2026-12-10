#!/usr/bin/env python3
"""Xoá chữ viết tay trên giấy rút tiền bằng ViTEraser để tái tạo form rỗng.

Pipeline cho mỗi ảnh:
  1. ViTEraser (https://github.com/shannanyinxiang/ViTEraser) chạy theo cửa sổ
     trượt (crop TILE px -> resize 512 -> model -> resize về), ghép bằng trọng số
     Hann  => ảnh `erased` (mô hình xoá MỌI chữ, kể cả chữ in).
  2. Mask mực viết tay = trong bbox detection (nới PAD px)
                          AND pixel có màu mực (đỏ/xanh, khác chữ in đen/xám)
                          AND mô hình thực sự thay đổi pixel đó.
     Mask được giãn nhẹ + làm mềm biên.
  3. Kết quả = original * (1 - mask) + erased * mask
     => chữ in, dòng kẻ, ô ngoài nét mực giữ nguyên từ ảnh gốc.

Chạy:
  python erase_handwriting.py \
      --viteraser_root /path/to/ViTEraser --weights /path/to/viteraser-base.pth \
      --src .. --det ../detections/detections.json --out .
"""
import argparse
import collections
import collections.abc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

# ViTEraser dùng `from collections import Iterable` (đã bị bỏ từ Python 3.10)
collections.Iterable = collections.abc.Iterable

# torch>=2 không cho clamp(cuda_tensor, max=cpu_tensor) như torch 1.8 (dùng trong Swin V2 attention)
_clamp = torch.clamp


def _compat_clamp(x, min=None, max=None, **kw):
    if isinstance(max, torch.Tensor) and max.dim() == 0:
        max = max.item()
    if isinstance(min, torch.Tensor) and min.dim() == 0:
        min = min.item()
    return _clamp(x, min=min, max=max, **kw)


torch.clamp = _compat_clamp

CONFIGS = {
    'tiny': dict(swin_enc_embed_dim=96, swin_enc_depths=[2, 2, 6, 2], swin_enc_num_heads=[3, 6, 12, 24],
                 swin_enc_window_size=16, swin_dec_depths=[2, 6, 2, 2, 2],
                 swin_dec_num_heads=[24, 12, 6, 3, 2], swin_dec_window_size=16),
    'small': dict(swin_enc_embed_dim=96, swin_enc_depths=[2, 2, 18, 2], swin_enc_num_heads=[3, 6, 12, 24],
                  swin_enc_window_size=16, swin_dec_depths=[2, 18, 2, 2, 2],
                  swin_dec_num_heads=[24, 12, 6, 3, 2], swin_dec_window_size=8),
    'base': dict(swin_enc_embed_dim=128, swin_enc_depths=[2, 2, 18, 2], swin_enc_num_heads=[4, 8, 16, 32],
                 swin_enc_window_size=8, swin_dec_depths=[2, 18, 2, 2, 2],
                 swin_dec_num_heads=[32, 16, 8, 4, 2], swin_dec_window_size=8),
}


def build_model(root, weights, size, device):
    sys.path.insert(0, str(root))
    from models.viteraser import build
    args = SimpleNamespace(
        dataset_file='texterase', eval=True, distributed=False, device=device,
        encoder='swinv2', decoder='swinv2', lr_encoder_ratio=0.1, segmim_finetune=False,
        pretrained_model='', load_pretrain_ignore_encoder=False,
        pretrained_encoder='', pretrained_decoder='', pretrained_vgg16='',
        swin_enc_drop_path_rate=0.0, swin_dec_drop_path_rate=0.0,
        swin_enc_pretrained_ws=8, swin_dec_pretrained_ws=8,
        swin_use_checkpoint=False, swin_enc_use_checkpoint=False, swin_dec_use_checkpoint=False,
        pred_mask=False, intermediate_erase=False, **CONFIGS[size])
    model, _ = build(args)
    ckpt = torch.load(weights, map_location='cpu', weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt['model'], strict=False)
    bad = [k for k in missing if 'relative_' not in k]
    if bad:
        raise RuntimeError(f'missing weights: {bad[:10]}')
    return model.eval()


@torch.no_grad()
def erase_full(model, rgb, tile, stride, device, batch=16):
    """Chạy ViTEraser theo cửa sổ trượt trên toàn ảnh, trả về ảnh float [0,1]."""
    h, w = rgb.shape[:2]
    pad_h, pad_w = max(0, tile - h), max(0, tile - w)
    img = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
    H, W = img.shape[:2]
    ys = list(range(0, H - tile + 1, stride)) + ([H - tile] if (H - tile) % stride else [])
    xs = list(range(0, W - tile + 1, stride)) + ([W - tile] if (W - tile) % stride else [])
    coords = [(y, x) for y in ys for x in xs]
    win = np.outer(np.hanning(tile + 2)[1:-1], np.hanning(tile + 2)[1:-1]).astype(np.float32)[..., None]
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W, 1), np.float32)
    src = img.astype(np.float32) / 255.0
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        crops = [cv2.resize(src[y:y + tile, x:x + tile], (512, 512), interpolation=cv2.INTER_CUBIC)
                 for y, x in chunk]
        t = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).to(device)
        out = model(t)[-1].clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
        for (y, x), o in zip(chunk, out):
            o = cv2.resize(o, (tile, tile), interpolation=cv2.INTER_AREA)
            acc[y:y + tile, x:x + tile] += o * win
            wsum[y:y + tile, x:x + tile] += win
    return (acc / np.maximum(wsum, 1e-6))[:h, :w]


def _k(w, h):
    return cv2.getStructuringElement(cv2.MORPH_RECT, (w, h))


def analyse(rgb):
    """Đặc trưng toàn ảnh: độ đậm so với nền giấy cục bộ, chroma (đã bù ám màu)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    paper = L > np.percentile(L, 60)
    a -= np.median(a[paper]); b -= np.median(b[paper])
    chroma = np.sqrt(a * a + b * b)
    bg = cv2.medianBlur(cv2.medianBlur(L.astype(np.uint8), 31), 31).astype(np.float32)
    darkness = bg - L                     # >0: tối hơn nền giấy quanh đó
    return darkness, chroma


def line_masks(dark, long_len, dotted):
    """Dòng kẻ trong mask điểm tối. Trả về (ngang liền, dọc liền, toàn bộ cấu trúc)."""
    d = dark.astype(np.uint8)
    sh = cv2.morphologyEx(d, cv2.MORPH_OPEN, _k(long_len, 1))
    sv = cv2.morphologyEx(d, cv2.MORPH_OPEN, _k(1, long_len))
    allm = sh | sv
    dots = np.zeros_like(d)
    if dotted:  # dòng chấm: nối các chấm rồi mới lọc theo độ dài, chỉ giữ chính các chấm
        h = cv2.morphologyEx(cv2.morphologyEx(d, cv2.MORPH_CLOSE, _k(7, 1)), cv2.MORPH_OPEN, _k(long_len, 1))
        dots = h & d & ~sh
        allm |= h & d
    allm = cv2.dilate(allm, _k(3, 3)) & cv2.dilate(d, _k(3, 3))   # thêm viền mềm 1px của nét kẻ
    return sh, sv, allm, dots


def printed_groups(dark_nolines, bbox, win, inside_thr, shrink):
    """Mực đen: gom điểm tối (đã bỏ dòng kẻ) thành cụm cỡ chữ/từ. Cụm là chữ viết tay của
    vùng này nếu >= inside_thr pixel nằm trong bbox VÀ tâm cụm nằm trong bbox thu hẹp
    `shrink` theo chiều dọc; ngược lại (nhãn in, chữ in hàng kề) -> chữ in.
    Trả về mask chữ in trong cửa sổ win."""
    X0, Y0, X1, Y1 = win
    x0, y0, x1, y1 = bbox
    dd = dark_nolines[Y0:Y1, X0:X1].astype(np.uint8)
    n, lab = cv2.connectedComponents(cv2.dilate(dd, _k(5, 3)), connectivity=8)
    labd = (lab * dd).ravel()
    inside = np.zeros_like(dd, bool)
    inside[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
    yy = np.repeat(np.arange(Y0, Y1), X1 - X0).astype(np.float64)
    tot = np.bincount(labd, minlength=n)
    ins = np.bincount(labd[inside.ravel()], minlength=n)
    cy = np.bincount(labd, weights=yy, minlength=n) / np.maximum(tot, 1)
    sy = shrink * (y1 - y0)
    is_ink = (ins / np.maximum(tot, 1) >= inside_thr) & (cy >= y0 + sy) & (cy <= y1 - sy)
    is_ink[0] = True
    return (~is_ink[lab]) & dd.astype(bool)


def small_blobs(mask, max_area):
    """Giữ các thành phần liên thông nhỏ (cỡ dấu chấm của dòng kẻ chấm)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    ok = (st[:, cv2.CC_STAT_AREA] <= max_area) & (st[:, cv2.CC_STAT_HEIGHT] <= 4) & (st[:, cv2.CC_STAT_WIDTH] <= 6)
    ok[0] = False
    return ok[lab]


def build_masks(rgb, erased, regions, a):
    """Trả về (alpha ghép ViTEraser, mask cấu trúc cần giữ, mask pixel kẻ cần nối lại, mask mực)."""
    h, w = rgb.shape[:2]
    darkness, chroma = analyse(rgb)
    diff = np.abs(rgb.astype(np.float32) / 255.0 - erased).max(-1) * 255
    dark = darkness > a.dark_thr
    colored = (chroma > a.chroma_thr) & (darkness > a.dark_thr * 0.5)
    nonink_dark = dark & (chroma < a.chroma_thr * 0.7)

    # cấu trúc toàn ảnh: cho vùng mực màu -> từ điểm tối không màu
    sh_c, sv_c, struct_c, _ = line_masks(nonink_dark, a.line_len, dotted=True)
    # dòng chấm thường mảnh & nhạt -> dò bằng ngưỡng độ tối thấp hơn
    faint = small_blobs(darkness > a.dark_thr * a.dot_dark_ratio, a.dot_max_area)   # chỉ thành phần cỡ dấu chấm
    _, _, _, dots_c = line_masks(faint & (chroma < a.chroma_thr * 0.7), a.line_len, dotted=True)
    struct_c |= dots_c
    # cho vùng mực đen -> từ mọi điểm tối, kernel dài hơn để không bắt nhầm nét chữ
    sh_k, sv_k, struct_k, _ = line_masks(dark, a.line_len_black, dotted=False)
    _, _, _, dots_k = line_masks(faint, a.line_len, dotted=True)
    struct_k |= dots_k
    # mảng tối đặc (thanh tiêu đề nền đen, logo, QR): cũng là cấu trúc
    solid_fill = cv2.dilate(cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, _k(9, 9)), _k(5, 5))
    struct_c |= solid_fill & ~colored.astype(np.uint8)
    struct_k |= solid_fill
    dark_nolines = dark & ~cv2.dilate(struct_k, _k(3, 3)).astype(bool)
    n_col = 0

    ink = np.zeros((h, w), np.uint8)
    keep = np.zeros((h, w), np.uint8)
    printed = np.zeros((h, w), np.uint8)
    repair = np.zeros((h, w), np.uint8)
    mode = np.zeros((h, w), np.uint8)    # 1: vùng mực màu, 2: vùng mực đen
    dots = np.zeros((h, w), np.uint8)    # chấm của dòng kẻ chấm (để vá lại sau)
    for r in regions:
        x0, y0, x1, y1 = r['bbox_xyxy']
        is_mark = r['kind'] == 'handwritten_mark'
        p = a.pad_mark if is_mark else a.pad
        X0, Y0, X1, Y1 = max(0, x0 - p), max(0, y0 - p), min(w, x1 + p), min(h, y1 + p)
        sl = (slice(Y0, Y1), slice(X0, X1))
        frac_col = (colored[sl] & dark[sl]).sum() / max(1, dark[sl].sum())
        is_col = frac_col > (0.2 if is_mark else 0.35)   # ô tick: viền đen chiếm nhiều pixel
        if is_col:                        # mực màu (đỏ / xanh)
            n_col += 1
            m = colored[sl].copy()
            if is_mark:                   # lõi nét tick rất đậm thường mất sắc độ
                m |= dark[sl] & cv2.dilate(colored[sl].astype(np.uint8), _k(3, 3)).astype(bool)
            st, sh, sv = struct_c[sl], sh_c[sl], sv_c[sl]
            # chữ in & kẻ không màu (kèm viền mềm 1px): luôn giữ
            prot = cv2.dilate(nonink_dark[sl].astype(np.uint8), _k(3, 3)).astype(bool) & ~m
            mode[sl] = 1
            dots[sl] |= dots_c[sl]
        else:                             # mực đen/xám: vùng tối mà ViTEraser đã xoá
            m = dark[sl] & ((diff[sl] > a.diff_thr) | is_mark)
            st, sh, sv = struct_k[sl], sh_k[sl], sv_k[sl]
            M = 40
            win = (max(0, x0 - M), max(0, y0 - M), min(w, x1 + M), min(h, y1 + M))
            pr = printed_groups(dark_nolines, (x0, y0, x1, y1), win, a.inside_thr, a.shrink)
            prot = pr[Y0 - win[1]:Y1 - win[1], X0 - win[0]:X1 - win[0]]
            mode[sl] = np.where(mode[sl] == 1, 1, 2)
            dots[sl] |= dots_k[sl]
        if is_mark:                       # viền ô tick: đoạn thẳng ngắn ngang/dọc
            dd = ((dark[sl] & ~colored[sl]) if is_col else dark[sl]).astype(np.uint8)
            n = max(7, int(0.45 * min(y1 - y0, x1 - x0)))
            eh = cv2.morphologyEx(dd, cv2.MORPH_OPEN, _k(n, 1))
            ev = cv2.morphologyEx(dd, cv2.MORPH_OPEN, _k(1, n))
            st, sh, sv = st | eh | ev, sh | eh, sv | ev
        m = m.astype(bool) & ~st.astype(bool) & ~prot.astype(bool)
        ink[sl] |= m.astype(np.uint8)
        keep[sl] |= st.astype(np.uint8)
        printed[sl] |= prot.astype(np.uint8)
        # nối dòng kẻ liền bị nét mực cắt: ngang chỉ đóng theo ngang, dọc chỉ theo dọc
        g = a.gap if not is_mark else 7
        sh8, sv8 = sh.astype(np.uint8), sv.astype(np.uint8)
        gap = (cv2.morphologyEx(sh8, cv2.MORPH_CLOSE, _k(g, 1)) & ~sh8) | \
              (cv2.morphologyEx(sv8, cv2.MORPH_CLOSE, _k(1, g)) & ~sv8)
        near_ink = cv2.dilate(m.astype(np.uint8), _k(5, 5)).astype(bool)
        repair[sl] |= (gap.astype(bool) & near_ink & ~prot.astype(bool)).astype(np.uint8)

    # lan mask mực theo liên thông 8 (đuôi chữ g/y/dấu thò ra ngoài bbox), tối đa a.grow px
    if n_col > len(regions) / 2:
        cand = colored
    else:
        cand = dark      # nối liền với nét đã xác nhận -> đủ tin cậy, kể cả phần ViTEraser bỏ sót
    d8 = dark.astype(np.uint8)
    short_lines = cv2.morphologyEx(d8, cv2.MORPH_OPEN, _k(a.short_line, 1)) | \
        cv2.morphologyEx(d8, cv2.MORPH_OPEN, _k(1, a.short_line))      # đầu kẻ, cạnh ô ngắn
    # chỉ được lan vào cụm "chữ in" nhỏ (đuôi chữ bị vùng kề coi là chữ in), không vào nhãn in thật
    pn, plab = cv2.connectedComponents(cv2.dilate(printed, _k(5, 3)))
    psize = np.bincount((plab * printed).ravel(), minlength=pn)
    big_printed = (psize[plab] >= a.small_grp) & printed.astype(bool)
    cand = (cand & ~keep.astype(bool) & ~solid_fill.astype(bool) & ~short_lines.astype(bool)
            & ~big_printed).astype(np.uint8)
    # được lan XUYÊN qua dòng kẻ mảnh (nét chữ cắt dòng kẻ), nhưng không xoá dòng kẻ
    thin_struct = keep & ~solid_fill
    near = cv2.dilate(ink, _k(2 * a.grow + 1, 2 * a.grow + 1))
    lim = near & (cand | thin_struct)
    grown = ink.copy()
    for _ in range(a.grow):
        nxt = cv2.dilate(grown, _k(3, 3)) & lim | grown
        if (nxt == grown).all():
            break
        grown = nxt
    ink = grown & (cand | ink)

    # chữ in chỉ được giữ nếu không có vùng nào (bbox của chính nó) nhận là mực
    keep |= printed & (1 - cv2.dilate(ink, _k(3, 3)))
    ink &= 1 - keep

    ink_d = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.dilate + 1,) * 2))
    # không lan ra ngoài bbox (đã pad)
    box = np.zeros((h, w), np.uint8)
    for r in regions:
        x0, y0, x1, y1 = r['bbox_xyxy']
        p = a.pad_mark if r['kind'] == 'handwritten_mark' else a.pad
        box[max(0, y0 - p):min(h, y1 + p), max(0, x0 - p):min(w, x1 + p)] = 1
    ink_d &= box | cv2.dilate(ink, _k(5, 5))
    alpha = cv2.GaussianBlur(ink_d.astype(np.float32), (5, 5), 1.0)
    alpha = np.maximum(alpha, ink.astype(np.float32))
    alpha[keep.astype(bool)] = 0
    return alpha, keep, repair, ink, mode, dots & (1 - ink)


def compose(rgb, erased, alpha, keep, repair, ink, mode, dots, a):
    res = rgb.astype(np.float32) / 255.0 * (1 - alpha[..., None]) + erased * alpha[..., None]
    res = (res * 255 + 0.5).clip(0, 255).astype(np.uint8)

    # dọn mực còn sót (VD dấu tick mô hình không xoá): pixel thuộc mask mực mà sau ghép
    # vẫn còn tối/màu -> inpaint cục bộ
    darkness2, chroma2 = analyse(res)
    # vùng mực màu: chỉ xét màu (không đụng viền chữ in đen); vùng mực đen: xét độ tối
    still = np.where(mode == 1, chroma2 > a.chroma_thr * 0.75, darkness2 > a.dark_thr * 0.55)
    resid = cv2.dilate(ink, _k(3, 3)).astype(bool) & ~keep.astype(bool) & still
    resid = cv2.dilate(resid.astype(np.uint8), _k(3, 3)) & ~keep
    if resid.any():
        res = cv2.inpaint(res, resid, 3, cv2.INPAINT_TELEA)

    # nối dòng kẻ: tô màu kẻ (trung vị pixel kẻ lân cận) vào khe
    if repair.any():
        k = keep.astype(bool)
        n, lab = cv2.connectedComponents(repair)
        for i in range(1, n):
            ys, xs = np.where(lab == i)
            y0, y1, x0, x1 = max(0, ys.min() - 6), ys.max() + 7, max(0, xs.min() - 6), xs.max() + 7
            near = k[y0:y1, x0:x1]
            if near.sum() >= 3:
                res[ys, xs] = np.median(res[y0:y1, x0:x1][near], axis=0)

    res, n_fill = repair_dotted(res, dots, cv2.dilate(ink, _k(5, 5)), keep, a)
    return res, resid, n_fill


def repair_dotted(res, dots, inkd, keep, a):
    """Vá dòng kẻ chấm bị mất chấm dưới nét mực: với mỗi dòng chấm, lấy 1 chu kỳ chấm sạch
    (không có mực) làm mẫu và lát lặp đúng pha vào các khe nằm dưới vùng mực đã xoá."""
    band = cv2.morphologyEx(cv2.morphologyEx(dots, cv2.MORPH_CLOSE, _k(a.dot_gap, 1)),
                            cv2.MORPH_OPEN, _k(a.line_len, 1))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(band, _k(1, 3)))
    other = cv2.dilate((keep.astype(bool) & ~cv2.dilate(band, _k(1, 5)).astype(bool)).astype(np.uint8),
                       _k(5, 1)).astype(bool)                    # chữ in / kẻ khác trên dải
    n_fill = 0
    for i in range(1, n):
        bx, by, bw, bh, _ = stats[i]
        if bh > 8:
            continue
        ya, yb, xa, xb = by, by + bh, bx, bx + bw
        D = dots[ya:yb, xa:xb].astype(bool)
        col = D.any(0)
        starts = np.where(col[1:] & ~col[:-1])[0] + 1
        if len(starts) < 4:
            continue
        period = int(np.clip(np.median(np.diff(starts)), 2, 12))
        clean = ~inkd[ya:yb, xa:xb].any(0) & ~other[ya:yb, xa:xb].any(0)
        # mẫu: đoạn dài 2 chu kỳ sạch, nhiều chấm nhất, bắt đầu tại 1 điểm đầu chấm
        best, t0 = -1, None
        for st in starts:
            if st + 2 * period <= bw and clean[st:st + 2 * period].all():
                sc = D[:, st:st + 2 * period].sum()
                if sc > best:
                    best, t0 = sc, st
        if t0 is None:
            continue
        phase = t0 % period
        tmpl_mask = D[:, t0:t0 + period]
        tmpl_pix = res[ya:yb, xa + t0:xa + t0 + period].copy()
        rows = np.arange(ya, yb)

        def dot_y(c0, c1):
            m = D[:, max(0, c0):min(bw, c1)]
            return (m.sum(1) * rows).sum() / m.sum() if m.sum() else None
        ty = dot_y(t0, t0 + period)
        # khe = cột không có chấm, dài > 1 chu kỳ, dưới vùng mực
        x = 0
        while x < bw:
            if col[x]:
                x += 1; continue
            g0 = x
            while x < bw and not col[x]:
                x += 1
            g1 = x
            if g1 - g0 <= period + 1 or inkd[ya:yb, xa + g0:xa + g1].any(0).mean() < 0.3:
                continue
            # vị trí dọc của dòng chấm quanh khe (ảnh chụp nghiêng): nội suy trái/phải
            yl, yr = dot_y(g0 - 40, g0), dot_y(g1, g1 + 40)
            yl = yr if yl is None else yl
            yr = yl if yr is None else yr
            for cx in range(g0, g1):
                if other[ya:yb, xa + cx].any():
                    continue
                j = (cx - phase) % period
                mk = tmpl_mask[:, j]
                if not mk.any():
                    continue
                t = (cx - g0) / max(1, g1 - g0)
                dy = 0 if yl is None else int(np.clip(round(yl * (1 - t) + yr * t - ty), -2, 2))
                for rr in np.where(mk)[0]:
                    yy = ya + rr + dy
                    if 0 <= yy < res.shape[0]:
                        res[yy, xa + cx] = tmpl_pix[rr, j]
                        n_fill += 1
    return res, n_fill


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--viteraser_root', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--size', default='base', choices=CONFIGS)
    ap.add_argument('--src', default='..')
    ap.add_argument('--det', default='../detections/detections.json')
    ap.add_argument('--out', default='.')
    ap.add_argument('--tile', type=int, default=256, help='cạnh cửa sổ (px ảnh gốc) đưa vào model 512')
    ap.add_argument('--stride', type=int, default=96)
    ap.add_argument('--pad', type=int, default=7, help='nới bbox chữ (nét vượt khung)')
    ap.add_argument('--pad_mark', type=int, default=6, help='nới bbox dấu tick')
    ap.add_argument('--dark_thr', type=float, default=28, help='độ tối tối thiểu so với nền giấy')
    ap.add_argument('--chroma_thr', type=float, default=12)
    ap.add_argument('--diff_thr', type=float, default=20)
    ap.add_argument('--line_len', type=int, default=31, help='độ dài tối thiểu dòng kẻ (vùng mực màu)')
    ap.add_argument('--line_len_black', type=int, default=55, help='độ dài tối thiểu dòng kẻ (vùng mực đen)')
    ap.add_argument('--gap', type=int, default=25, help='khe tối đa trên dòng kẻ liền được nối lại')
    ap.add_argument('--dilate', type=int, default=2)
    ap.add_argument('--short_line', type=int, default=15, help='đoạn thẳng ngang/dọc >= px này không được lan vào')
    ap.add_argument('--small_grp', type=int, default=150, help='cụm "chữ in" nhỏ hơn (px) vẫn được lan mực vào')
    ap.add_argument('--dot_dark_ratio', type=float, default=0.45, help='ngưỡng độ tối cho chấm = dark_thr * tỉ lệ')
    ap.add_argument('--dot_max_area', type=int, default=14, help='diện tích tối đa 1 dấu chấm (px)')
    ap.add_argument('--dot_gap', type=int, default=201, help='khe tối đa khi ghép các đoạn dòng chấm')
    ap.add_argument('--grow', type=int, default=20, help='lan mask mực theo nét liền ra ngoài bbox tối đa (px)')
    ap.add_argument('--shrink', type=float, default=0.2,
                    help='mực đen: tâm cụm phải nằm trong bbox thu hẹp tỉ lệ này theo chiều dọc')
    ap.add_argument('--inside_thr', type=float, default=0.5,
                    help='mực đen: cụm có tỉ lệ pixel trong bbox < ngưỡng -> chữ in, giữ lại')
    ap.add_argument('--debug', action='store_true')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(Path(args.viteraser_root).resolve(), args.weights, args.size, device)
    det = json.load(open(args.det))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if args.debug:
        (out / 'debug').mkdir(exist_ok=True)

    for item in det['images']:
        name = Path(item['image']).stem
        rgb = cv2.cvtColor(cv2.imread(str(Path(args.src) / item['image'])), cv2.COLOR_BGR2RGB)
        erased = erase_full(model, rgb, args.tile, args.stride, device)
        alpha, keep, repair, ink, mode, dots = build_masks(rgb, erased, item['regions'], args)
        res, resid, n_fill = compose(rgb, erased, alpha, keep, repair, ink, mode, dots, args)
        cv2.imwrite(str(out / f'{name}_blank.png'), cv2.cvtColor(res, cv2.COLOR_RGB2BGR))
        if args.debug:
            dbg = out / 'debug'
            cv2.imwrite(str(dbg / f'{name}_viteraser_full.png'),
                        cv2.cvtColor((erased * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            vis = np.zeros_like(rgb)
            vis[..., 0] = (alpha * 255).astype(np.uint8)      # đỏ: vùng lấy từ ViTEraser
            vis[..., 1] = keep * 255                          # xanh lá: cấu trúc giữ nguyên
            vis[..., 2] = np.maximum(resid, repair) * 255     # xanh dương: inpaint / nối kẻ
            cv2.imwrite(str(dbg / f'{name}_masks.png'), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        print(f'{name}: {len(item["regions"])} regions | ViTEraser px={int((alpha > 0.5).sum())} '
              f'| residual inpaint px={int(resid.sum())} | line repair px={int(repair.sum())} '
              f'| dotted repair px={n_fill}')


if __name__ == '__main__':
    main()
