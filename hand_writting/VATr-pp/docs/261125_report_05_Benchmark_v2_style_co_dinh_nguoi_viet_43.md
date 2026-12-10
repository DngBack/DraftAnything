# Benchmark v2 với một style cố định (người viết 43): VATr++ và PartScribe, trước và sau PNL

- Ngày: 25/11/2026. Kế thừa: [261125_report_02](261125_report_02_Benchmark_v2_tu_chua_thay_va_cham_mu.md) đến [261125_report_04](261125_report_04_PartScribe_truoc_va_sau_PNL_tren_benchmark_v2.md).
- Kết quả: `runs/benchmark_v2_single_style_w43_261125/` (xem README trong thư mục).

## 1. Vì sao dùng một style cố định

Ở các report 02–04, mỗi mục được sinh bằng một trong bốn người viết (41, 155, 63, 222). Người viết 155 và 222 thuộc ViHTGen: ảnh scan nền xám, có đường kẻ, nét mảnh. Ảnh sinh theo style của họ khó đọc với bất kỳ mô hình nào. Vì vậy độ khó của từng mục lẫn với chất lượng ảnh style.

Lần này cả 4 mô hình dùng **cùng 15 ảnh style của một người viết sạch**.

## 2. Chọn người viết

- Đo cả 30 người viết validation trên 15 ảnh style của họ, theo bốn tiêu chí: độ sáng nền, độ đồng đều của nền, tỉ lệ pixel xám (mờ, nhiễu) và độ đậm của nét.
- 11 người viết VNOnDB (id < 106) sạch hơn hẳn: nền khoảng 253/255, tỉ lệ pixel xám 7–9%. Người viết ViHTGen có tỉ lệ pixel xám 17–29% và nét nhạt.
- Trong top 10, mình xem bằng mắt rồi chọn **người viết 43**: chữ dễ đọc nhất, nét đều, dấu rõ, ít nét nối kiểu viết thường. Thứ hạng theo điểm số là 8/30. Các người viết đứng cao hơn (105, 58, 41) cũng sạch, nhưng viết liền, nhiều nét tắt hơn.
- Người viết 43 không có trong 4 người viết đã dùng ở các report 02–04.

## 3. Thiết lập

- Dùng 86 mục của tập sạch v2.
- 4 mô hình, dùng cùng thiết lập sinh như các report trước:
  - VATr++ bước 0 (trước PNL);
  - VATr++ 100k (sau PNL);
  - PartScribe v2 300k (trước PNL);
  - PartScribe v3 350k (sau PNL).
- 344 ảnh của cả 4 mô hình được **trộn chung và chấm mù trong một lượt**. Vì cả 4 mô hình được chấm cùng lượt, so sánh giữa chúng không bị lệch giữa các lượt chấm. Lượt này cũng sinh ảnh mới hoàn toàn, nên không có ảnh nào Claude đã xem trước.

## 4. Kết quả (Claude chấm)

| | VATr++ bước 0 | VATr++ 100k (PNL) | PartScribe v2 (trước PNL) | **PartScribe v3 (sau PNL)** |
|---|---:|---:|---:|---:|
| Exact, 86 mục | 27,9% | 66,3% | 77,9% | **81,4%** |
| CER | 22,2% | 8,9% | 7,4% | **6,8%** |
| Ký tự hoa có dấu đúng | 33,3% | 70,6% | 81,4% | **82,4%** |
| Exact theo OCR VATr++ | 32,6% | **59,3%** | 57,0% | 50,0% |

Chênh lệch exact, ghép cặp, kèm khoảng tin cậy 95%:

| So sánh | 86 mục | Âm tiết giả (52) | Từ thật (34) |
|---|---|---|---|
| VATr++: 100k − bước 0 (tác dụng PNL) | **+38,4** [+25,6; +50,0] | +36,5 | +41,2 |
| PartScribe: v3 − v2 (tác dụng PNL) | +3,5 [−3,5; +11,6] | +7,7 [−1,9; +17,3] | −2,9 [−14,7; +8,8] |
| PartScribe v2 − VATr++ 100k | +11,6 [0,0; +23,3] | **+21,2** [+7,7; +36,5] | −2,9 [−20,6; +14,7] |
| PartScribe v3 − VATr++ 100k | **+15,1** [+3,5; +26,7] | **+28,8** [+15,4; +42,3] | −5,9 [−23,5; +11,8] |

Theo nhóm ký tự:

| Nhóm | VATr++ 0 | VATr++ 100k | PS v2 | PS v3 |
|---|---:|---:|---:|---:|
| Một dấu thanh | 39% | 75% | 75% | 75% |
| I/Y có dấu | 9% | **73%** | 64% | 64% |
| Dấu chồng | 20% | 55% | 88% | **90%** |
| Dấu mũ/móc | 61% | **91%** | 87% | 87% |

## 5. Diễn giải

1. **Khi style sạch, mọi mô hình đều đạt điểm cao hơn**, nhưng thứ tự giữa các mô hình gần như giữ nguyên so với report 04. Riêng v2 và v3 của PartScribe đổi chỗ, chênh nhau trong phạm vi nhiễu.
2. **PNL rất quan trọng với VATr++** (+38 điểm, CI không chứa 0), nhưng **gần như không ảnh hưởng PartScribe** (+3,5, CI chứa 0). Report 04 cho −4,7 với 4 người viết trộn. Kết luận ổn định qua hai thiết lập: tác dụng của PNL lên độ đúng nội dung của PartScribe xấp xỉ 0.
3. **Lợi thế của PartScribe tập trung ở dấu chồng** (88–90% so với 55%) và ở âm tiết giả (+21 đến +29 điểm). Trên 34 từ thật, hai mô hình ngang nhau. Nhóm I/Y có dấu và dấu mũ/móc thì VATr++ sau PNL nhỉnh hơn.
4. **OCR của VATr++ vẫn xếp VATr++ 100k cao nhất**, trong khi Claude xếp nó thứ ba. Kết quả lặp lại qua ba lượt chấm: OCR nội bộ thiên vị mô hình được train theo nó.

## 6. Giới hạn

- Chỉ một người viết, một seed, 86 mục. Kết quả phản ánh style sạch, có thể cao hơn mức trung bình của mọi người viết.
- Người viết 43 thuộc VNOnDB (chữ viết online được render lại). Không đại diện cho ảnh scan.
- Claude là bộ chấm nhiễu trên dấu thanh (report_01). Trên tập này Claude cũng chưa phân biệt rõ dấu ngã và dấu hỏi ở một số ảnh.
- Một mục không hợp lệ lọt qua bộ lọc (`PHƯÒNG`, có `Ò` sau `Ư`).
- Hai mô hình khác nhau về dữ liệu, số bước train và kiểu mô hình.

## 7. Đề xuất protocol cho paper

Báo cáo hai thiết lập song song:
- **(a) Style cố định sạch:** đo năng lực nội dung khi style không gây nhiễu.
- **(b) Nhiều người viết, gồm cả ảnh scan:** đo độ bền theo style.

Chọn người viết cho (a) bằng tiêu chí định lượng đã nêu ở mục 2 và công bố cùng script, để người khác tái lập được.
