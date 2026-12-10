# PartScribe trên benchmark v2 (từ chưa thấy), so với VATr++

- Ngày: 25/11/2026. Kế thừa: [261125_report_02](261125_report_02_Benchmark_v2_tu_chua_thay_va_cham_mu.md).
- Kết quả: `runs/partscribe_benchmark_v2_261125/` (xem README trong thư mục).

## 1. Thiết lập

**Mô hình và cách sinh**
- PartScribe nfd v3 350k, trọng số EMA. Đây là bản chốt trong [final_v3_350k.json](../../PartScribe/docs/final_v3_350k.json), đã train cùng PNL của 14 người viết.
- Sinh 50 bước, w_content 3, w_style 1,5.

**Điều kiện giống VATr++**
- Cùng 185 mục, cùng người viết.
- Cùng ảnh style: 59/60 ảnh giữ nguyên. Một ảnh của người viết 41 phải thay vì chứa ký tự mà PartScribe giữ lại không train.
- Các từ của v2 cũng chưa từng xuất hiện với PartScribe, vì văn bản PartScribe dùng khi train là tập con của `train.h5`.
- Có **13 mục zero-shot** với PartScribe: chúng chứa ký tự bị giữ lại theo holdout protocol (`È É Ẻ Ẹ Ỷ Ễ Ỡ Ử Ẳ`).

**Chấm**
- Claude chấm mù, có ghi lại hoa/thường. Phép so sánh không phân biệt hoa/thường, giống như khi chấm VATr++.
- OCR đóng băng của VATr++ đọc cùng các ảnh làm tham chiếu.

## 2. Kết quả trên tập sạch (86 mục)

Claude chấm:

| | VATr++ bước 0 | VATr++ bước 100k | PartScribe |
|---|---:|---:|---:|
| Exact | 14,0% | 54,7% | **65,1%** |
| CER | 26,3% | 12,7% | **12,1%** |
| Ký tự hoa có dấu đúng | 18,6% | 58,8% | **68,6%** |

OCR VATr++ chấm:

| | VATr++ bước 0 | VATr++ bước 100k | PartScribe |
|---|---:|---:|---:|
| Exact | 37,2% | **61,6%** | 43,0% |
| Ký tự hoa có dấu đúng | 52,0% | **73,5%** | 65,7% |

**PartScribe − VATr++ 100k** (Claude chấm, ghép cặp):
- Exact **+10,5 điểm**, CI [−2,3; +23,3].
- CER −0,6 điểm, CI [−5,2; +4,2].
- Chưa có ý nghĩa thống kê.

Theo phần (Claude chấm, exact):

| | VATr++ 100k | PartScribe | Δ [95% CI] |
|---|---:|---:|---|
| Âm tiết giả (52) | 55,8% | 67,3% | +11,5 [−5,8; +28,8] |
| Từ thật (34) | 52,9% | 61,8% | +8,8 [−11,8; +29,4] |

Theo nhóm ký tự (Claude chấm), VATr++ 100k → PartScribe:

| Nhóm | VATr++ 100k | PartScribe |
|---|---:|---:|
| Một dấu thanh | 50% | **68%** |
| I/Y có dấu | 64% | 64% |
| Dấu chồng | 55% | **70%** |
| Dấu mũ/móc | 74% | 70% |

**Zero-shot với PartScribe** (8 mục sạch): 62,5%, bằng VATr++ 100k (vốn đã thấy ảnh thật của các ký tự này). Chỉ 8 mục nên không kết luận được.

## 3. Diễn giải

1. **PartScribe ít nhất ngang VATr++ sau PNL**, và nghiêng về tốt hơn ở dấu chồng và dấu thanh đơn. Tuy vậy, khoảng tin cậy còn chứa 0, nên chưa thể claim PartScribe tốt hơn.
2. **Hai bộ chấm đảo thứ hạng.** OCR của VATr++ cho VATr++ thắng (61,6% so với 43,0%), còn Claude cho PartScribe thắng. G của VATr++ được train để chiều chính OCR này. Vì vậy OCR nội bộ **không dùng được để so hai mô hình khác nhau**. Đây là bằng chứng trực tiếp cho C3 (protocol đánh giá).
3. **Lỗi riêng của PartScribe:**
   - Viết `i` thường có chấm trong từ IN HOA: 22/185 ảnh, ví dụ `PHATXiT`, `LÊNiNiT`. Nếu so có phân biệt hoa/thường, exact trên tập sạch giảm từ 65,1% xuống 64,0%.
   - Một số ảnh còn đường kẻ hoặc chấm nền giống ảnh scan, và nét nhỏ, mờ ở một vài người viết (155, 222). Các ảnh đó khó đọc.

## 4. Giới hạn

- **Không phải so sánh kiến trúc có kiểm soát.** Hai mô hình khác nhau về dữ liệu (PartScribe không dùng ảnh HAT, dùng PNL 14 người viết với trọng số 0,15), số bước train, và cách sinh (khuếch tán so với GAN).
- **Hai lượt chấm khác thời điểm.** PartScribe được chấm riêng sau VATr++, và Claude biết toàn bộ ảnh trong lượt này là của PartScribe. Không có xáo trộn chéo giữa hai mô hình, nên có thể có lệch người chấm.
- Mỗi mục 1 người viết, 1 seed. Tập sạch chỉ 86 mục.
- Claude là bộ chấm nhiễu trên dấu thanh (xem report_01).

## 5. Việc nên làm tiếp

- Chấm lại bằng một lượt **xáo trộn chung** ảnh của cả ba mô hình, lý tưởng là có người đọc tiếng Việt.
- Chạy thêm seed và người viết cho PartScribe, đủ để khoảng tin cậy của hiệu PartScribe − VATr++ không còn chứa 0.
- Sửa lỗi `i` thường trong từ IN HOA. Khả năng cao do PartScribe dùng chung token chữ cái giữa hoa và thường trong biểu diễn NFD.
