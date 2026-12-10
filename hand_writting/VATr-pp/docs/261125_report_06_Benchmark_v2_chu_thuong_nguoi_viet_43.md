# Benchmark v2 chữ thường, style cố định người viết 43

- Ngày: 25/11/2026. Bản chữ thường của [261125_report_05](261125_report_05_Benchmark_v2_style_co_dinh_nguoi_viet_43.md).
- Kết quả: `runs/benchmark_v2_lowercase_w43_261125/` (xem README trong thư mục).

## 1. Thiết lập

- **Mục:** 86 mục của tập sạch v2 (52 âm tiết giả, 34 từ thật), chuyển sang chữ thường. Phép kiểm tra "chưa thấy" vốn không phân biệt hoa/thường, nên các mục vẫn không xuất hiện trong văn bản train của cả hai mô hình.
- **Zero-shot với PartScribe:** 8 mục chứa ký tự bị giữ lại theo holdout (`è é ẻ ẹ ỷ ễ ỡ ử ẳ`). PartScribe chưa từng thấy ảnh thật của các ký tự này. VATr++ thì đã thấy.
- **Sinh:** cùng 4 mô hình, cùng 15 ảnh style của người viết 43, cùng thiết lập sinh như report 05.
- **Chấm:** 344 ảnh trộn chung, chấm mù trong một lượt.
- **Cách tính điểm:** điểm dấu và điểm nhóm được tính không phân biệt hoa/thường. Exact có phân biệt hoa/thường trùng với exact không phân biệt ở cả 4 mô hình: không mô hình nào viết lẫn chữ hoa.

## 2. Kết quả (Claude chấm)

| | VATr++ bước 0 | VATr++ 100k (PNL) | PartScribe v2 (trước PNL) | PartScribe v3 (sau PNL) |
|---|---:|---:|---:|---:|
| Exact, 86 mục | 70,9% | 66,3% | **77,9%** | **77,9%** |
| CER | 9,5% | 12,1% | 7,4% | **7,1%** |
| Ký tự có dấu đúng | 74,5% | 66,7% | **82,4%** | 79,4% |
| Exact theo OCR VATr++ | **59,3%** | 47,7% | 52,3% | 54,7% |

Chênh lệch exact, ghép cặp, kèm khoảng tin cậy 95%:

| So sánh | 86 mục | Âm tiết giả (52) | Từ thật (34) |
|---|---|---|---|
| VATr++: 100k − bước 0 (PNL) | −4,7 [−15,1; +5,8] | −1,9 | −8,8 |
| PartScribe: v3 − v2 (PNL) | 0,0 [−7,0; +7,0] | +3,8 | −5,9 |
| PartScribe v2 − VATr++ 100k | **+11,6** [+1,2; +22,1] | +9,6 | +14,7 |
| PartScribe v3 − VATr++ 100k | **+11,6** [+1,2; +22,1] | **+13,5** [+1,9; +25,0] | +8,8 |

Theo nhóm ký tự:

| Nhóm | VATr++ 0 | VATr++ 100k | PS v2 | PS v3 |
|---|---:|---:|---:|---:|
| Một dấu thanh | 71% | **79%** | 71% | 71% |
| i/y có dấu | 73% | 73% | 73% | 64% |
| Dấu chồng | 75% | 63% | **90%** | **90%** |
| Dấu mũ/móc | 78% | 57% | **87%** | 78% |

**Mục zero-shot với PartScribe** (8 mục): VATr++ 0 đúng 7/8, VATr++ 100k 6/8, PartScribe v2 6/8, v3 7/8. PartScribe viết đúng `troẻn`, `lẹu`, `phỷ`, `suễnh`, `hoẳng`, `phửu` dù chưa từng thấy ảnh thật của `ẻ ẹ ỷ ễ ẳ ử`. Các lỗi đều là đặt dấu lệch vị trí (`doéo` → `doeó`).

## 3. Diễn giải

1. **Chữ thường dễ hơn chữ hoa với VATr++ trước PNL** (70,9% so với 27,9% ở report 05). Khớp với chẩn đoán ở report 18/11: chữ thường có nhiều dữ liệu hơn, nên lỗi chữ hoa của VATr++ là do dữ liệu, không phải do kiến trúc.
2. **PNL làm VATr++ kém đi ở chữ thường** (−4,7 điểm, CI chứa 0), rõ nhất ở dấu mũ/móc (78% → 57%) và dấu chồng (75% → 63%). Report 24/11 đã thấy chữ thường bị suy giảm sau PNL bằng OCR. Lần này bộ chấm độc lập cho cùng hướng trên chữ chưa thấy. Đánh đổi chữ hoa/chữ thường của VATr++ là thật.
3. **PartScribe giữ được chữ thường qua PNL** (v3 − v2 = 0,0), và hơn VATr++ sau PNL 11,6 điểm, CI không chứa 0. Lợi thế lại nằm ở dấu chồng (90% so với 63%).
4. **Gộp hai report 05 và 06** (style cố định, chữ chưa thấy):
   - **VATr++:** PNL đổi +38 điểm chữ hoa lấy −5 điểm chữ thường.
   - **PartScribe:** đã đạt khoảng 78% cho cả chữ hoa lẫn chữ thường ngay trước PNL, và PNL không làm thay đổi.
5. **Zero-shot hoạt động ở mức từng ký tự.** PartScribe viết đúng phần lớn ký tự chưa từng có ảnh thật, khi chúng nằm trong âm tiết mới. Đây là bằng chứng trực tiếp cho biểu diễn tách thành phần. Tuy vậy, mẫu chỉ có 8 mục.
6. **OCR của VATr++ lại xếp VATr++ bước 0 đứng đầu**, trong khi Claude xếp nó thứ ba. Đây là lần thứ tư bộ chấm nội bộ cho thứ tự khác bộ chấm độc lập.

## 4. Giới hạn

- Một người viết, một seed, 86 mục. Zero-shot chỉ có 8 mục.
- Các mục được dựng để nhắm chữ **hoa** có dấu. Bản chữ thường chưa phủ đều các ký tự thường hiếm.
- Claude là bộ chấm nhiễu, nhất là với dấu hỏi/ngã và với nét viết liền của chữ thường (ví dụ `lươi`/`lưỡi`).
