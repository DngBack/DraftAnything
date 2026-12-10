# PartScribe trước và sau PNL trên benchmark v2

- Ngày: 25/11/2026. Kế thừa: [261125_report_02](261125_report_02_Benchmark_v2_tu_chua_thay_va_cham_mu.md), [261125_report_03](261125_report_03_PartScribe_tren_benchmark_v2.md).
- Kết quả: `runs/partscribe_v2_vs_v3_benchmark_v2_261125/` (xem README trong thư mục).

## 1. Thiết lập

**Hai checkpoint so sánh** (trọng số EMA, SHA-256 khớp với file chốt):
- **v2 300k:** bản chốt tốt nhất trước khi thêm PNL ([final_v2_300k.json](../../PartScribe/docs/final_v2_300k.json)). Không có dữ liệu PNL.
- **v3 350k:** khởi tạo từ v2 300k, train tiếp có PNL của 14 người viết (trọng số 0,15).

**Điều kiện sinh**
- Cùng 185 mục, cùng người viết, cùng ảnh style với VATr++.
- Cùng thiết lập sinh: 50 bước, w_content 3, w_style 1,5, seed 0.

**Chấm**
- Ảnh của cả hai checkpoint được **trộn chung và xáo trộn trong cùng một lượt chấm mù**. Vì vậy so sánh v2 với v3 không bị lệch người chấm giữa hai lượt.
- So sánh với VATr++ vẫn là giữa các lượt chấm khác nhau.

## 2. Kết quả trên tập sạch (86 mục), Claude chấm

| | VATr++ bước 0 | VATr++ 100k (PNL) | **PartScribe v2 (trước PNL)** | PartScribe v3 (sau PNL) |
|---|---:|---:|---:|---:|
| Exact | 14,0% | 54,7% | **73,3%** | 68,6% |
| CER | 26,3% | 12,7% | **8,9%** | 11,2% |
| Ký tự hoa có dấu đúng | 18,6% | 58,8% | **79,4%** | 70,6% |
| Exact theo OCR VATr++ | 37,2% | **61,6%** | 47,7% | 43,0% |

Chênh lệch exact, ghép cặp, kèm khoảng tin cậy 95%:

| So sánh | Tập sạch (86) | Âm tiết giả (52) | Từ thật (34) |
|---|---|---|---|
| v3 − v2 (tác dụng của PNL lên PartScribe) | **−4,7** [−12,8; +2,3] | −1,9 [−13,5; +9,6] | −8,8 [−17,6; 0,0] |
| v2 − VATr++ 100k | **+18,6** [+5,8; +31,4] | +19,2 [+1,9; +36,5] | +17,6 [0,0; +38,2] |
| v3 − VATr++ 100k | +14,0 [+1,2; +26,7] | +17,3 [0,0; +34,6] | +8,8 [−11,8; +29,4] |

Theo nhóm ký tự (Claude chấm), v2 → v3:

| Nhóm | v2 | v3 |
|---|---:|---:|
| Một dấu thanh | 64% | 68% |
| I/Y có dấu | **91%** | 64% |
| Dấu chồng | **80%** | 75% |
| Dấu mũ/móc | **91%** | 70% |

**Độ ổn định của người chấm.** Ảnh v3 ở lượt này giống hệt từng pixel lượt chấm trước. Claude đọc ra cùng kết quả cho 95,7% ảnh. Exact của v3 trên tập sạch là 65,1% ở lượt riêng và 68,6% ở lượt trộn, tức người chấm dao động khoảng ±3 điểm.

## 3. Diễn giải

1. **PartScribe đã sinh tốt chữ hoa có dấu chưa thấy ngay cả khi chưa có PNL.** v2 chỉ thấy ảnh thật của 42/66 chữ hoa có dấu ở mức gần 0, nhưng đọc đúng 73% âm tiết mới. Mức này cao hơn VATr++ sau PNL 18,6 điểm, và CI không chứa 0. Đây là bằng chứng mạnh cho lợi ích của biểu diễn tách thành phần (chữ gốc + dấu, NFD): dấu học từ chữ thường chuyển được sang chữ hoa.
2. **Thêm PNL không giúp PartScribe trên benchmark này, có xu hướng hơi kém đi.** Các con số:
   - v3 − v2 = −4,7 điểm, CI [−12,8; +2,3].
   - Riêng từ thật: −8,8 điểm.
   - Nhóm I/Y có dấu và dấu mũ/móc giảm rõ nhất.

   Điều này trái với VATr++, nơi PNL là can thiệp duy nhất có tác dụng (+40 điểm). Kết quả khớp với lý do chọn v3 khi chốt: v3 được chọn vì **độ giống người viết** của chữ hoa (HWD 0,828 → 0,685), không phải vì độ đúng nội dung.
3. **Diễn giải chung cho paper.** Với biểu diễn ký tự rời (VATr++ dùng glyph), dữ liệu thật nhắm mục tiêu là bắt buộc. Với biểu diễn tách thành phần, độ đúng nội dung đã có sẵn, và PNL chủ yếu cải thiện phong cách. Điều này củng cố C1 (lỗi gắn với cách biểu diễn cộng lượng dữ liệu) và C5 (PartScribe là phần xây dựng).
4. **OCR của VATr++ lại cho thứ hạng ngược.** Theo OCR, VATr++ 100k (61,6%) cao hơn mọi bản PartScribe (43–48%). Thêm một bằng chứng rằng OCR nội bộ không dùng được để so hai mô hình khác nhau.

## 4. Giới hạn

- **Claude đã xem ảnh v3 ở lượt trước** (cùng pixel), nên lượt này không hoàn toàn "mù" với v3. Độ trùng 95,7% cho thấy ảnh hưởng nhỏ, nhưng có thể làm điểm v3 nhích lên. Nếu có lệch thì lệch có lợi cho v3, nên kết luận "PNL không giúp PartScribe" không bị yếu đi.
- **v3 khác v2 không chỉ ở PNL:** thêm 50k bước train, seed khác, và hằng số LR. Đây không phải ablation chỉ đổi một yếu tố.
- Chỉ 1 người viết mỗi mục, 1 seed, tập sạch 86 mục. Claude là bộ chấm nhiễu trên dấu thanh.
- So sánh với VATr++ vẫn khác lượt chấm, khác dữ liệu train, khác kiểu mô hình.

## 5. Việc nên làm tiếp

- Chạy baseline `char` v2 300k (cùng kiến trúc PartScribe nhưng biểu diễn một token cho mỗi ký tự) trên cùng benchmark. Đây là ablation có kiểm soát cho claim "tách thành phần giúp tổng quát".
- Thêm người viết và seed để thu hẹp CI của v3 − v2.
- Người đọc tiếng Việt chấm lại một mẫu con, trộn ảnh của cả bốn mô hình trong cùng một lượt.
