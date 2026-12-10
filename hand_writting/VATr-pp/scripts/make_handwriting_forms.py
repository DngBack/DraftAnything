#!/usr/bin/env python3
"""Sinh phiếu viết tay (PDF A4) tiết kiệm giấy từ phan_cong.csv.

- Không chia đợt: mỗi người chép toàn bộ 300 từ, 37 ký tự đứng riêng và 20 họ tên.
- Ô co giãn theo độ dài chữ, xếp nối tiếp như dòng chữ; các phần nối nhau, không ngắt trang.
- Phần trống cuối phiếu dùng làm ô viết lại. Hướng dẫn chi tiết in riêng một tờ dùng chung.
- Mỗi mục có mã duy nhất (W001.., C01.., N01..) in trong ô và ghi vào phan_cong_v2.csv
  cùng tọa độ vùng viết (mm, gốc góc trên-trái trang) để cắt ảnh tự động.

Ví dụ:
    python scripts/make_handwriting_forms.py --writers NV01
    python scripts/make_handwriting_forms.py            # cả 20 người
"""
from __future__ import annotations

import argparse
import csv
import io
from dataclasses import dataclass, field
from pathlib import Path

import qrcode
from reportlab.lib.colors import Color, black, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "docs" / "261118_phieu_thu_mau_20_nguoi_viet"

FONT_FILES = {
    # Liberation Sans hiển thị dấu chồng (Ở, Ẵ, Ỡ) cân hơn DejaVu
    "Prompt": ["/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"],
    "Head": ["/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"],
    "Body": ["/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"],
}

# ---------------------------------------------------------------- bố cục (đơn vị pt)
PAGE_W, PAGE_H = A4
MARGIN = 12 * mm
FID = 6 * mm                  # cạnh ô định vị ở 4 góc
HEADER_H = 22 * mm
FIRST_PAGE_EXTRA = 21 * mm    # hướng dẫn ngắn ở trang 1
FOOTER_H = 7 * mm
LEFT = MARGIN
RIGHT = PAGE_W - MARGIN
BOTTOM = MARGIN + FOOTER_H
CONTENT_W = RIGHT - LEFT

PROMPT_H = 7.5 * mm           # dải xám chứa mã mục và chữ mẫu
WRITE_H = 16.5 * mm           # khung trắng để viết
INSET = 0.6 * mm              # vùng cắt thu vào khỏi viền
CELL_H = PROMPT_H + WRITE_H
ROW_GAP = 1.8 * mm
COL_GAP = 1.5 * mm
SECTION_H = 6.5 * mm          # dải tiêu đề mỗi phần
SECTION_GAP = 1.5 * mm
CODE_W = 8.5 * mm             # chỗ cho mã mục trong dải xám
PROMPT_PT = 14

GREY_BG = Color(0.92, 0.92, 0.92)
GREY_TXT = Color(0.45, 0.45, 0.45)
LINE = Color(0.35, 0.35, 0.35)
ACCENT = Color(0.80, 0.15, 0.15)
DARK = Color(0.18, 0.18, 0.18)


@dataclass
class Item:
    writer: str
    code: str
    kind: str        # word | single | name
    section: str     # upper | lower | single | name
    seq: int
    target: str
    label: str


@dataclass
class SectionSpec:
    title: str
    note: str
    min_w: float              # bề rộng ô tối thiểu
    per_char: float           # bề rộng ước tính cho mỗi ký tự viết tay
    fixed_w: float | None = None
    color: Color = DARK


SECTIONS = {
    "upper": SectionSpec("TỪ VIẾT HOA", "Viết HOA, đúng từng dấu như chữ mẫu", 28 * mm, 7 * mm),
    "lower": SectionSpec("CHÚ Ý: CHUYỂN SANG VIẾT CHỮ THƯỜNG", "Viết chữ thường, không viết hoa",
                         28 * mm, 7 * mm, color=ACCENT),
    "single": SectionSpec("KÝ TỰ ĐỨNG RIÊNG", "Mỗi ô một ký tự, giữ nguyên hoa/thường và dấu",
                          25 * mm, 0, fixed_w=25 * mm),
    "name": SectionSpec("HỌ TÊN VIẾT HOA", "Viết HOA cả họ tên trên một dòng", 50 * mm, 5 * mm),
    "spare": SectionSpec("Ô VIẾT LẠI", "Chỉ dùng khi viết hỏng: gạch chéo ô hỏng, ghi mã mục vào ô nhỏ rồi viết lại",
                         44 * mm, 0, fixed_w=44 * mm),
}
SECTION_ORDER = ["upper", "lower", "single", "name"]
MIN_SPARE = 8


def register_fonts() -> None:
    for name, paths in FONT_FILES.items():
        for p in paths:
            if Path(p).exists():
                pdfmetrics.registerFont(TTFont(name, p))
                break
        else:
            raise SystemExit(f"Không tìm thấy font cho {name}: {paths}")


# ---------------------------------------------------------------- dữ liệu

def load_items(csv_path: Path) -> dict[str, list[Item]]:
    """Đọc phan_cong.csv (một dòng một mục, đã đúng thứ tự trên phiếu, không chia đợt)."""
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rank = {sec: i for i, sec in enumerate(["upper", "lower", "single", "name"])}
    out: dict[str, list[Item]] = {}
    for r in rows:
        out.setdefault(r["ma_nguoi_viet"], []).append(
            Item(r["ma_nguoi_viet"], r["ma_muc"], r["loai"], r["phan"], int(r["stt"]), r["ky_tu_dich"], r["nhan"]))
    for w in out:
        out[w].sort(key=lambda it: (rank[it.section], it.seq))
    return dict(sorted(out.items()))


# ---------------------------------------------------------------- dàn trang

@dataclass
class Cell:
    item: Item | None         # None = ô viết lại
    x: float
    y_top: float
    w: float


@dataclass
class Strip:
    key: str
    y_top: float


@dataclass
class Page:
    cells: list[Cell] = field(default_factory=list)
    strips: list[Strip] = field(default_factory=list)


def prompt_width(text: str) -> float:
    return pdfmetrics.stringWidth(text, "Prompt", PROMPT_PT)


def cell_width(sec: str, label: str) -> float:
    spec = SECTIONS[sec]
    if spec.fixed_w:
        return spec.fixed_w
    need_prompt = CODE_W + prompt_width(label) + 3 * mm
    need_hand = 8 * mm + spec.per_char * len(label)
    return min(CONTENT_W, max(spec.min_w, need_prompt, need_hand))


def pack_rows(widths: list[float]) -> list[list[int]]:
    rows, cur, used = [], [], 0.0
    for i, w in enumerate(widths):
        add = w + (COL_GAP if cur else 0)
        if cur and used + add > CONTENT_W:
            rows.append(cur)
            cur, used = [], 0.0
            add = w
        cur.append(i)
        used += add
    if cur:
        rows.append(cur)
    return rows


def justify(widths: list[float]) -> list[float]:
    """Giãn đều các ô cho kín dòng."""
    free = CONTENT_W - sum(widths) - COL_GAP * (len(widths) - 1)
    total = sum(widths)
    return [w + free * w / total for w in widths]


def layout(items: list[Item]) -> list[Page]:
    pages: list[Page] = []
    page = Page()
    pages.append(page)
    y = PAGE_H - MARGIN - HEADER_H - FIRST_PAGE_EXTRA

    def new_page():
        nonlocal page, y
        page = Page()
        pages.append(page)
        y = PAGE_H - MARGIN - HEADER_H

    def place_section(key: str, sec_items: list[Item | None], labels: list[str]):
        nonlocal y
        widths = [cell_width(key, lb) for lb in labels]
        rows = pack_rows(widths)
        # dải tiêu đề phải đi kèm ít nhất một hàng ô
        if y - SECTION_H - SECTION_GAP - CELL_H < BOTTOM:
            new_page()
        page.strips.append(Strip(key, y))
        y -= SECTION_H + SECTION_GAP
        for r_i, row in enumerate(rows):
            if y - CELL_H < BOTTOM:
                new_page()
            ws = [widths[i] for i in row]
            last = r_i == len(rows) - 1
            fixed = SECTIONS[key].fixed_w is not None
            if not last or (not fixed and len(row) > 1 and sum(ws) > 0.75 * CONTENT_W):
                ws = justify(ws)
            x = LEFT
            for i, w in zip(row, ws):
                page.cells.append(Cell(sec_items[i], x, y, w))
                x += w + COL_GAP
            y -= CELL_H + ROW_GAP
        y -= SECTION_GAP

    for key in SECTION_ORDER:
        sec_items = [it for it in items if it.section == key]
        if sec_items:
            place_section(key, sec_items, [it.label for it in sec_items])

    # ô viết lại: lấp phần trống trang cuối, tối thiểu MIN_SPARE ô
    per_row = int((CONTENT_W + COL_GAP) // (SECTIONS["spare"].fixed_w + COL_GAP))
    rows_left = int((y - SECTION_H - SECTION_GAP - BOTTOM + ROW_GAP) // (CELL_H + ROW_GAP))
    # Chỉ lấp phần trống trang cuối; hết chỗ mới mở trang mới cho MIN_SPARE ô.
    n_spare = rows_left * per_row if rows_left > 0 else MIN_SPARE
    n_spare = -(-n_spare // per_row) * per_row
    place_section("spare", [None] * n_spare, [""] * n_spare)
    return pages


# ---------------------------------------------------------------- vẽ

def qr_image(text: str) -> ImageReader:
    q = qrcode.QRCode(border=1, box_size=4, error_correction=qrcode.constants.ERROR_CORRECT_M)
    q.add_data(text)
    q.make(fit=True)
    buf = io.BytesIO()
    q.make_image(fill_color="black", back_color="white").save(buf, format="PNG")
    buf.seek(0)
    return ImageReader(buf)


def draw_frame(c: canvas.Canvas, writer: str, page_no: int, total: int, subtitle: str, qr_text: str) -> None:
    c.setFillColor(black)
    for x, y in [(MARGIN, PAGE_H - MARGIN - FID), (PAGE_W - MARGIN - FID, PAGE_H - MARGIN - FID),
                 (MARGIN, MARGIN), (PAGE_W - MARGIN - FID, MARGIN)]:
        c.rect(x, y, FID, FID, stroke=0, fill=1)

    top = PAGE_H - MARGIN
    left = MARGIN + FID + 4 * mm
    c.setFont("Head", 15)
    c.drawString(left, top - 6 * mm, f"PHIẾU VIẾT TAY · {writer}")
    c.setFont("Body", 9.5)
    c.setFillColor(GREY_TXT)
    c.drawString(left, top - 11.5 * mm, subtitle)

    qr_size = 17 * mm
    qx = PAGE_W - MARGIN - FID - 3 * mm - qr_size
    c.drawImage(qr_image(qr_text), qx, top - qr_size - 0.5 * mm, qr_size, qr_size)
    c.setFillColor(black)
    c.setFont("Head", 12)
    c.drawRightString(qx - 3 * mm, top - 6 * mm, f"Trang {page_no}/{total}")

    c.setFillColor(GREY_TXT)
    c.setFont("Body", 8)
    c.drawCentredString(PAGE_W / 2, MARGIN + 2 * mm,
                        "Viết trong khung trắng, không chạm viền. Viết hỏng: gạch chéo ô và viết lại ở mục “Ô viết lại”.")


def draw_intro(c: canvas.Canvas, n_items: int) -> None:
    y = PAGE_H - MARGIN - HEADER_H + 1 * mm
    lines = [
        f"• Phiếu gồm {n_items} ô. Chép chữ mẫu trên dải xám vào khung trắng bên dưới, bút bi/gel mực đậm.",
        "• Giữ nguyên chữ hoa/thường và từng dấu. Có từ lặp hoặc từ lạ là chủ ý, vẫn viết đúng như mẫu.",
        "• Không chạm viền ô. Có thể chia nhiều lần viết. Không gập phiếu; chụp/scan thấy rõ 4 ô đen ở góc.",
    ]
    c.setFillColor(black)
    c.setFont("Body", 9.5)
    for ln in lines:
        c.drawString(LEFT, y, ln)
        y -= 4.6 * mm
    c.setFont("Body", 10)
    c.drawString(LEFT, y - 1 * mm, "Ngày viết: ......................      Tay thuận:  □ Phải   □ Trái      "
                                   "Loại bút: ......................")


def draw_strip(c: canvas.Canvas, s: Strip) -> None:
    spec = SECTIONS[s.key]
    c.setFillColor(spec.color)
    c.rect(LEFT, s.y_top - SECTION_H, CONTENT_W, SECTION_H, stroke=0, fill=1)
    c.setFillColor(white)
    c.setFont("Head", 10.5)
    c.drawString(LEFT + 2.5 * mm, s.y_top - SECTION_H + 2 * mm, spec.title)
    c.setFont("Body", 9)
    c.drawRightString(RIGHT - 2.5 * mm, s.y_top - SECTION_H + 2 * mm, spec.note)


def draw_cell(c: canvas.Canvas, cell: Cell) -> tuple[float, float, float, float]:
    x, yt, w = cell.x, cell.y_top, cell.w
    c.setStrokeColor(LINE)
    c.setLineWidth(0.6)
    c.setFillColor(GREY_BG)
    c.rect(x, yt - PROMPT_H, w, PROMPT_H, stroke=0, fill=1)
    c.rect(x, yt - CELL_H, w, CELL_H, stroke=1, fill=0)
    c.line(x, yt - PROMPT_H, x + w, yt - PROMPT_H)
    c.setFillColor(GREY_TXT)
    if cell.item is None:
        c.setFont("Body", 7.5)
        c.drawString(x + 1.5 * mm, yt - 4.8 * mm, "Mã mục:")
        c.setFillColor(white)
        c.rect(x + 12 * mm, yt - PROMPT_H + 1.2 * mm, 15 * mm, PROMPT_H - 2.4 * mm, stroke=1, fill=1)
    else:
        c.setFont("Body", 6.5)
        c.drawString(x + 1.2 * mm, yt - 3.2 * mm, cell.item.code)
        c.setFillColor(black)
        c.setFont("Prompt", PROMPT_PT)
        c.drawString(x + CODE_W, yt - PROMPT_H + 2.3 * mm, cell.item.label)
    return x + INSET, yt - PROMPT_H - INSET, x + w - INSET, yt - CELL_H + INSET


SUBTITLE = {"upper": "Từ viết hoa", "lower": "Từ viết thường", "single": "Ký tự đứng riêng",
            "name": "Họ tên viết hoa", "spare": "Ô viết lại"}


def build_writer(writer: str, items: list[Item], out_pdf: Path) -> tuple[list[dict], int]:
    pages = layout(items)
    total = len(pages)
    c = canvas.Canvas(str(out_pdf), pagesize=A4)
    c.setTitle(f"Phiếu viết tay {writer}")
    records = []
    for page_no, page in enumerate(pages, 1):
        filled = [cl.item for cl in page.cells if cl.item]
        secs = []
        for cl in page.cells:
            k = cl.item.section if cl.item else "spare"
            if k not in secs:
                secs.append(k)
        subtitle = " · ".join(SUBTITLE[k] for k in secs)
        span = f"{filled[0].code}-{filled[-1].code}" if filled else "spare"
        draw_frame(c, writer, page_no, total, subtitle, f"{writer};p={page_no};{span}")
        if page_no == 1:
            draw_intro(c, len(items))
        for s in page.strips:
            draw_strip(c, s)
        for slot, cell in enumerate(page.cells, 1):
            x0, yt, x1, yb = draw_cell(c, cell)
            it = cell.item
            if it is None:
                continue
            records.append({
                "ma_nguoi_viet": writer, "ma_muc": it.code, "loai": it.kind, "phan": it.section,
                "stt": it.seq, "ky_tu_dich": it.target, "nhan": it.label,
                "trang": page_no, "o_tren_trang": slot,
                # tọa độ vùng viết, mm, gốc góc trên-trái trang
                "x0_mm": round(x0 / mm, 2), "y0_mm": round((PAGE_H - yt) / mm, 2),
                "x1_mm": round(x1 / mm, 2), "y1_mm": round((PAGE_H - yb) / mm, 2),
            })
        c.showPage()
    c.save()
    return records, total


def build_guide(out_pdf: Path, example: Item) -> None:
    """Tờ hướng dẫn chi tiết, in một bản dùng chung."""
    c = canvas.Canvas(str(out_pdf), pagesize=A4)
    c.setTitle("Hướng dẫn viết phiếu")
    y = PAGE_H - 25 * mm
    x = 22 * mm
    c.setFont("Head", 18)
    c.drawString(x, y, "HƯỚNG DẪN VIẾT PHIẾU")
    y -= 12 * mm
    lines = [
        "1. Dùng bút bi hoặc bút gel mực đen/xanh đậm. Không dùng bút chì, bút dạ.",
        "2. Mỗi ô có mã mục và chữ mẫu trên dải xám. Viết lại chữ đó vào khung trắng bên dưới.",
        "3. Giữ nguyên chữ hoa/chữ thường và từng dấu. Viết tự nhiên, cỡ chữ như thường ngày.",
        "4. Có từ lặp lại hoặc từ lạ, không có nghĩa: đó là chủ ý, vẫn viết đúng như mẫu.",
        "5. Viết gọn trong khung trắng, không chạm viền ô và dải xám.",
        "6. Khi gặp dải đỏ “CHUYỂN SANG VIẾT CHỮ THƯỜNG”: từ đó trở đi viết chữ thường.",
        "7. Viết hỏng: gạch chéo cả ô, rồi dùng mục “Ô viết lại” ở cuối phiếu,",
        "    ghi mã mục (vd. W123) vào ô nhỏ và viết lại từ đó.",
        "8. Có thể chia làm nhiều lần, nên viết xong trọn từng trang.",
        "9. Không gập phiếu. Khi chụp/scan cần thấy rõ 4 ô vuông đen ở góc trang.",
    ]
    c.setFont("Body", 12)
    for ln in lines:
        c.drawString(x, y, ln)
        y -= 8 * mm
    y -= 6 * mm
    c.setFont("Head", 13)
    c.drawString(x, y, "Ví dụ một ô")
    y -= 5 * mm
    w = 50 * mm
    draw_cell(c, Cell(example, x, y, w))
    c.setFillColor(Color(0.1, 0.25, 0.6))
    c.setFont("Body", 10)
    c.drawString(x + w + 5 * mm, y - 5 * mm, "← Mã mục và chữ mẫu (không viết vào đây)")
    c.drawString(x + w + 5 * mm, y - 16 * mm, "← Viết vào khung trắng này")
    c.showPage()
    c.save()


MD_SECTIONS = [
    ("upper", "Từ viết hoa", "từ"),
    ("lower", "Từ viết thường", "từ"),
    ("single", "Ký tự đứng riêng", "mục"),
    ("name", "Họ tên viết hoa", "mục"),
]


def write_transcript(writer: str, items: list[Item], md_dir: Path) -> None:
    """Bản Markdown (đọc trên máy) và TXT (chỉ nội dung) khớp mã mục với phiếu PDF."""
    md = [f"# Phiếu viết tay {writer}", "",
          "Chép theo thứ tự từ trái sang phải. Giữ nguyên chữ hoa, chữ thường và dấu. "
          f"Mã mục khớp với phiếu [PDF](phieu_pdf/{writer}.pdf). Tổng {len(items)} mục.", ""]
    txt = []
    for key, title, unit in MD_SECTIONS:
        sec = [it for it in items if it.section == key]
        if not sec:
            continue
        md += [f"## {title} ({len(sec)} {unit}) · {sec[0].code}–{sec[-1].code}", ""]
        if key == "name":
            md += [f"{it.code}. {it.label}  " for it in sec]
            txt.append("\n".join(it.label for it in sec))
        else:
            md.append(" ".join(it.label for it in sec))
            txt.append(" ".join(it.label for it in sec))
        md.append("")
    (md_dir / f"{writer}.md").write_text("\n".join(md), encoding="utf-8")
    (md_dir / "txt").mkdir(exist_ok=True)
    (md_dir / "txt" / f"{writer}.txt").write_text("\n\n".join(txt) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=DEFAULT_DIR / "phan_cong.csv")
    ap.add_argument("--out", type=Path, default=DEFAULT_DIR / "phieu_pdf")
    ap.add_argument("--md-dir", type=Path, default=DEFAULT_DIR,
                    help="Nơi ghi NVxx.md và txt/NVxx.txt; truyền '' để bỏ qua")
    ap.add_argument("--writers", nargs="*", help="Ví dụ NV01 NV02; mặc định là tất cả")
    args = ap.parse_args()

    register_fonts()
    data = load_items(args.csv)
    writers = args.writers or list(data)
    args.out.mkdir(parents=True, exist_ok=True)

    all_records = []
    for w in writers:
        recs, pages = build_writer(w, data[w], args.out / f"{w}.pdf")
        all_records += recs
        if str(args.md_dir):
            write_transcript(w, data[w], args.md_dir)
        print(f"{w}: {len(recs)} mục, {pages} trang -> {args.out / f'{w}.pdf'}")
    build_guide(args.out / "huong_dan.pdf", data[writers[0]][0])

    out_csv = args.out / ("phan_cong_v2.csv" if not args.writers else f"phan_cong_v2_{'_'.join(writers)}.csv")
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(all_records[0]))
        wr.writeheader()
        wr.writerows(all_records)
    print(f"CSV: {out_csv}")


if __name__ == "__main__":
    main()
