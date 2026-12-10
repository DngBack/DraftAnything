#!/usr/bin/env python3
"""Bổ sung người viết mới (mặc định NV21–NV30) vào phan_cong.csv theo đúng cấu trúc của NV01–NV20.

Quy tắc (suy ra từ 20 phiếu gốc):
- Mỗi người 300 từ. Mỗi từ được gán một ký tự đích (64 ký tự) và luôn chứa ký tự đó.
  Quota mỗi ký tự cho nhóm mới = quota nhóm gốc × (số người mới / 20).
- Từ lấy từ nhãn train VNOnDB+ViHTGen (viết hoa nếu ký tự đích là chữ hoa) cùng các từ bổ sung
  đã có trong phiếu gốc. Từ mới phải là một âm tiết tiếng Việt hợp lệ, dài 2–7 ký tự, tối đa 1 dấu thanh.
  Vần phải hợp lệ; âm tiết tận cùng p/t/c/ch chỉ mang dấu sắc hoặc nặng (loại lỗi gõ như ĐƯƠC, NGHIÊP).
  Ưu tiên từ ít được dùng nhất trên toàn bộ phiếu, trong đó từ phổ biến trong train trước;
  không lặp trong một phiếu trừ khi ký tự quá hiếm.
- 37/38 ký tự đứng riêng mỗi người, ưu tiên ký tự đang có ít mẫu nhất.
- 20 họ tên viết hoa mỗi người, không trùng họ tên đã có, ghép từ họ/tên đệm/tên của phiếu gốc.
- Không chia đợt. Mỗi dòng CSV là một mục theo đúng thứ tự trên phiếu: `ma_muc` W001–W300 (từ viết hoa
  trước, viết thường sau), C01–C38 (ký tự đứng riêng), N01–N20 (họ tên); `phan` = upper/lower/single/name.

Ví dụ:
    python scripts/extend_handwriting_transcripts.py --start 21 --count 10
"""
from __future__ import annotations

import argparse
import collections
import csv
import random
import re
import shutil
import unicodedata
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "docs" / "261118_phieu_thu_mau_20_nguoi_viet"
DEFAULT_H5 = Path("/home/giaphk/SpiS-GAN/data/VNOnDB_ViHTGen_HAT2023/train.h5")
FIELDS = ["ma_nguoi_viet", "ma_muc", "loai", "phan", "stt", "ky_tu_dich", "nhan"]
MIN_TRAIN_FREQ = 5   # ưu tiên nhãn xuất hiện >= 5 lần trong train (tránh lỗi gán nhãn, âm tiết lạ)
MIN_TRAIN_FREQ_RARE = 2  # hạ ngưỡng cho ký tự hiếm khi pool chính có ít hơn RARE_REPEAT_OK từ
RARE_REPEAT_OK = 8   # ký tự có ít hơn số từ khác nhau này thì được lặp trong một phiếu

VOWELS = "AĂÂEÊIOÔƠUƯY"
TONES = {"̀", "́", "̃", "̉", "̣"}
SYLLABLE = re.compile(
    r"^(NGH|NG|NH|CH|GH|GI|KH|PH|QU|TH|TR|[BCDĐGHKLMNPRSTVX])?"
    rf"[{VOWELS}]+"
    r"(CH|NG|NH|[CMNPT])?$"
)


# Vần hợp lệ (đã bỏ dấu thanh), không gồm âm đầu.
RHYMES = set("""
A AI AO AU AY AC ACH AM AN ANG ANH AP AT ĂC ĂM ĂN ĂNG ĂP ĂT
ÂC ÂM ÂN ÂNG ÂP ÂT ÂU ÂY E EO EC EM EN ENG EP ET Ê ÊU ÊCH ÊM ÊN ÊNH ÊP ÊT
I IA IU ICH IM IN INH IP IT IÊC IÊM IÊN IÊNG IÊP IÊT IÊU
O OA OE OI OC OM ON ONG OP OT OAI OAY OAC OACH OAM OAN OANG OANH OAP OAT
OĂC OĂM OĂN OĂNG OĂT OEN OET OEO OONG OOC
Ô ÔI ÔC ÔM ÔN ÔNG ÔP ÔT Ơ ƠI ƠM ƠN ƠP ƠT
U UA UI UC UM UN UNG UP UT UÂN UÂNG UÂT UÂY UÊ UÊCH UÊNH UƠ UY UYA UYCH UYÊN UYÊT UYNH UYT UYU
UÔC UÔI UÔM UÔN UÔNG UÔT
Ư ƯA ƯI ƯU ƯC ƯM ƯN ƯNG ƯT ƯƠC ƯƠI ƯƠM ƯƠN ƯƠNG ƯƠP ƯƠT ƯƠU
Y YÊM YÊN YÊT YÊU
""".split())
# Sau âm đầu QU (chữ U thuộc âm đầu)
QU_RHYMES = set("""
A AC ACH AI AM AN ANG ANH AO AP AT AY ĂC ĂM ĂN ĂNG ĂT ÂN ÂNG ÂT ÂY
E EN EO ET Ê ÊCH ÊNH I Y YCH YNH YT YÊN YÊT Ơ ÔC
""".split())
ONSET = re.compile(r"^(NGH|NG|NH|CH|GH|GI|KH|PH|QU|TH|TR|[BCDĐGHKLMNPRSTVX])?")
STOP_CODA = ("CH", "C", "P", "T")
SAC_NANG = {"\u0301", "\u0323"}


def valid_spelling(word: str) -> bool:
    up = word.upper()
    plain = base_letters(up)
    onset = ONSET.match(plain).group(0)
    rhyme = plain[len(onset):]
    if onset == "GI" and (not rhyme or rhyme[0] not in VOWELS):
        rhyme = "I" + rhyme
    if rhyme not in (QU_RHYMES if onset == "QU" else RHYMES):
        return False
    if rhyme.endswith(STOP_CODA):
        tones = {ch for ch in unicodedata.normalize("NFD", up) if ch in TONES}
        if not tones or not tones <= SAC_NANG:
            return False
    return True


def base_letters(word: str) -> str:
    """Bỏ dấu thanh, giữ mũ/móc (Â, Ơ, Ư...)."""
    out = []
    for ch in unicodedata.normalize("NFD", word):
        if ch not in TONES:
            out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def tone_count(word: str) -> int:
    return sum(ch in TONES for ch in unicodedata.normalize("NFD", word))


def is_vn_syllable(word: str) -> bool:
    up = word.upper()
    return (2 <= len(up) <= 7 and up.isalpha() and tone_count(up) <= 1
            and bool(SYLLABLE.match(base_letters(up))) and valid_spelling(up))


def load_train_labels(h5_path: Path) -> collections.Counter:
    import h5py
    with h5py.File(h5_path, "r") as f:
        lbs, st, ln = f["lbs"][:], f["lb_seek_idxs"][:], f["lb_lens"][:]
    labels = (unicodedata.normalize("NFC", "".join(chr(int(c)) for c in lbs[int(a):int(a) + int(n)]))
              for a, n in zip(st, ln))
    return collections.Counter(labels)


def build_word_pools(train: collections.Counter, existing: list[dict], targets: list[str]):
    """pool[T] = {word: train_freq}. Ngưỡng tần suất áp dụng cho từng nhãn gốc trong train;
    ký tự hiếm (ít hơn RARE_REPEAT_OK từ đạt ngưỡng) được hạ ngưỡng. Từ của phiếu gốc luôn có trong pool."""
    def collect(min_freq: int) -> dict[str, dict[str, int]]:
        pools: dict[str, dict[str, int]] = {t: {} for t in targets}
        for lab, freq in train.items():
            if freq < min_freq or not is_vn_syllable(lab):
                continue
            up, low = lab.upper(), lab.lower()
            for t in targets:
                if t.isupper() or not t.isalpha():
                    if t in up:
                        pools[t][up] = pools[t].get(up, 0) + freq
                elif lab == low and t in low:
                    pools[t][low] = pools[t].get(low, 0) + freq
        return pools

    common, rare = collect(MIN_TRAIN_FREQ), collect(MIN_TRAIN_FREQ_RARE)
    pools = {t: (common[t] if len(common[t]) >= RARE_REPEAT_OK else rare[t]) for t in targets}
    for r in existing:
        if r["loai"] == "word" and r["ky_tu_dich"] in pools:
            pools[r["ky_tu_dich"]].setdefault(r["nhan"], MIN_TRAIN_FREQ)
    return pools


def spread(total: int, n: int, offset: int) -> list[int]:
    base, extra = divmod(total, n)
    return [base + (1 if (i - offset) % n < extra else 0) for i in range(n)]


def assign_targets(quota: dict[str, int], writers: list[str], per_writer: int, rng: random.Random):
    """Chia quota từng ký tự đều cho các người viết, mỗi người đúng per_writer từ."""
    n = len(writers)
    counts = {w: collections.Counter() for w in writers}
    offset = 0
    for t in sorted(quota):
        for i, k in enumerate(spread(quota[t], n, offset)):
            counts[writers[i]][t] += k
        offset += quota[t] % n
    # cân lại để mỗi người đúng per_writer
    for _ in range(10000):
        tot = {w: sum(c.values()) for w, c in counts.items()}
        hi = max(tot, key=tot.get)
        lo = min(tot, key=tot.get)
        if tot[hi] == per_writer and tot[lo] == per_writer:
            break
        movable = [t for t in counts[hi] if counts[hi][t] > counts[lo][t]]
        t = rng.choice(movable)
        counts[hi][t] -= 1
        counts[lo][t] += 1
    assert all(sum(c.values()) == per_writer for c in counts.values())
    return counts


def pick_words(target: str, k: int, pool: dict[str, int], usage: collections.Counter,
               used_here: set[str], rng: random.Random) -> list[str]:
    out = []
    allow_repeat = len(pool) < RARE_REPEAT_OK
    for _ in range(k):
        cands = [w for w in pool if allow_repeat or w not in used_here]
        if not cands:
            cands = list(pool)
        # ít dùng nhất trước; trong cùng mức ưu tiên từ phổ biến trong train
        cands.sort(key=lambda w: (usage[w], -pool[w], rng.random()))
        w = cands[0]
        out.append(w)
        usage[w] += 1
        used_here.add(w)
    return out


# ---------------------------------------------------------------- họ tên

def build_name_parts(names: list[str]):
    surnames = collections.Counter(n.split()[0] for n in names)
    middles = [tuple(n.split()[1:-1]) for n in names if len(n.split()) >= 3]
    givens = collections.Counter(n.split()[-1] for n in names)
    return surnames, middles, givens


def make_name(target: str, templates: list[str], surnames, middles, givens, taken: set[str],
              rng: random.Random) -> str:
    sur_list = list(surnames)
    giv_list = list(givens)
    for _ in range(5000):
        tpl = rng.choice(templates).split()
        pos = next(i for i, tok in enumerate(tpl) if target in tok)
        if pos == len(tpl) - 1:                       # ký tự đích ở tên
            parts = [rng.choice(sur_list), *rng.choice(middles), tpl[-1]]
        elif pos == 0:                                # ở họ
            parts = [tpl[0], *rng.choice(middles), rng.choice(giv_list)]
        else:                                         # ở tên đệm
            parts = [rng.choice(sur_list), *tpl[1:-1], rng.choice(giv_list)]
        if len(parts) > 4:
            continue
        name = " ".join(parts)
        if name not in taken and target in name and len(set(parts)) == len(parts):
            taken.add(name)
            return name
    raise RuntimeError(f"Không ghép được họ tên mới cho {target}")


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--h5", type=Path, default=DEFAULT_H5)
    ap.add_argument("--start", type=int, default=21)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--seed", type=int, default=261119)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    csv_path = args.dir / "phan_cong.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    base_writers = sorted({r["ma_nguoi_viet"] for r in rows})
    new_writers = [f"NV{i:02d}" for i in range(args.start, args.start + args.count)]
    if set(new_writers) & set(base_writers):
        raise SystemExit(f"Đã có người viết trùng mã: {sorted(set(new_writers) & set(base_writers))}")
    ratio = len(new_writers) / len(base_writers)

    words = [r for r in rows if r["loai"] == "word"]
    singles = [r for r in rows if r["loai"] == "single"]
    names = [r for r in rows if r["loai"] == "name"]
    per_writer_words = len(words) // len(base_writers)

    # ---- từ
    word_quota_base = collections.Counter(r["ky_tu_dich"] for r in words)
    quota = {t: round(c * ratio) for t, c in word_quota_base.items()}
    diff = per_writer_words * len(new_writers) - sum(quota.values())
    for t in sorted(quota, key=lambda t: -quota[t])[:abs(diff)]:
        quota[t] += 1 if diff > 0 else -1
    targets = sorted(quota)
    train = load_train_labels(args.h5)
    pools = build_word_pools(train, rows, targets)
    usage = collections.Counter(r["nhan"] for r in words)
    target_counts = assign_targets(quota, new_writers, per_writer_words, rng)

    # ---- ký tự đứng riêng
    single_usage = collections.Counter(r["ky_tu_dich"] for r in singles)
    single_chars = sorted(single_usage)
    per_writer_single = [37 if i < len(new_writers) // 2 else 38 for i in range(len(new_writers))]

    # ---- họ tên
    name_labels = [r["nhan"] for r in names]
    surnames, middles, givens = build_name_parts(name_labels)
    templates_by_t = collections.defaultdict(list)
    for r in names:
        templates_by_t[r["ky_tu_dich"]].append(r["nhan"])
    name_usage = collections.Counter(r["ky_tu_dich"] for r in names)
    taken = set(name_labels)
    names_per_writer = len(names) // len(base_writers)

    new_rows: list[dict] = []
    for wi, w in enumerate(new_writers):
        used_here: set[str] = set()
        items = []
        for t in targets:
            for lab in pick_words(t, target_counts[w][t], pools[t], usage, used_here, rng):
                items.append((t, lab))
        rng.shuffle(items)
        upper = [x for x in items if x[1] == x[1].upper()]
        lower = [x for x in items if x[1] != x[1].upper()]
        for i, (sec, (t, lab)) in enumerate([("upper", x) for x in upper] + [("lower", x) for x in lower], 1):
            new_rows.append(dict(zip(FIELDS, [w, f"W{i:03d}", "word", sec, i, t, lab])))

        # ký tự đứng riêng: ưu tiên ký tự ít mẫu nhất
        chars = sorted(single_chars, key=lambda c: (single_usage[c], rng.random()))[:per_writer_single[wi]]
        rng.shuffle(chars)
        for c in chars:
            single_usage[c] += 1
        for i, c in enumerate(chars, 1):
            new_rows.append(dict(zip(FIELDS, [w, f"C{i:02d}", "single", "single", i, c, c])))

        # họ tên: ký tự đích ít mẫu nhất, không lặp trong một phiếu
        name_targets = sorted(templates_by_t, key=lambda t: (name_usage[t], rng.random()))[:names_per_writer]
        rng.shuffle(name_targets)
        for i, t in enumerate(name_targets, 1):
            nm = make_name(t, templates_by_t[t], surnames, middles, givens, taken, rng)
            name_usage[t] += 1
            new_rows.append(dict(zip(FIELDS, [w, f"N{i:02d}", "name", "name", i, t, nm])))

    backup = args.dir / f"phan_cong_{base_writers[0]}_{base_writers[-1]}.csv"
    if not backup.exists():
        shutil.copy2(csv_path, backup)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
        wr.writerows(new_rows)

    nw = [r for r in new_rows if r["loai"] == "word"]
    print(f"Thêm {len(new_writers)} người ({new_writers[0]}–{new_writers[-1]}): {len(new_rows)} dòng, "
          f"{len(nw)} lượt từ, {len({r['nhan'] for r in nw})} nhãn từ khác nhau, "
          f"{len({r['nhan'] for r in nw} - {r['nhan'] for r in words})} nhãn chưa có ở phiếu gốc.")
    print(f"Bản gốc lưu tại {backup}")


if __name__ == "__main__":
    main()
