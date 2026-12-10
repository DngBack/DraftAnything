# Benchmark v2: từ chưa từng có trong dữ liệu train, chấm mù bằng Claude

- Ngày: 25/11/2026. Kế thừa: [261125_report_01](261125_report_01_Cham_mu_Claude_benchmark_IN_HOA.md).
- Code:
  - [claude_blind_grading_v2.py](../scripts/claude_blind_grading_v2.py): dựng benchmark và bộ ảnh mù.
  - [claude_blind_grading_v2_score.py](../scripts/claude_blind_grading_v2_score.py): chấm điểm.
  - [claude_blind_grading_v2_sheet.py](../scripts/claude_blind_grading_v2_sheet.py): lọc mục hợp lệ, chấm tập sạch, vẽ contact sheet.
- Dữ liệu: `runs/claude_blind_grading_v2_261125/`. Danh sách từ: `benchmark_v2_words.json`. Điểm: `scores.json` (toàn bộ) và `scores_clean.json` (tập sạch). Contact sheet: `contact_sheet/contact_01..08.png`.

## 1. Cách dựng

**Định nghĩa "chưa thấy".** Một từ được coi là chưa thấy khi không xuất hiện, không phân biệt hoa/thường, trong bất kỳ văn bản nào sau đây:

- toàn bộ nhãn `train.h5` (train gốc, HAT, PNL), tức mọi văn bản G được yêu cầu sinh khi train;
- `files/vietnamese/corpus.txt`;
- benchmark IN HOA cũ.

Tập "đã thấy" có 13.411 âm tiết.

**Hai phần của benchmark:**

- **R, từ thật chưa thấy (118 từ):** lấy từ danh sách công khai Viet74K. Chỉ còn 118 từ thỏa điều kiện, vì dữ liệu train đã phủ gần hết âm tiết tiếng Việt.
- **P, âm tiết giả (67 âm tiết):** ghép một phụ âm đầu với một vần lấy từ âm tiết đã thấy. Kết quả phải không có trong dữ liệu train lẫn từ điển. Mỗi âm tiết nhắm một trong 67 ký tự hoa có dấu.

**Sinh và chấm:**

- Mỗi mục được sinh bằng 1 người viết, xoay vòng giữa 41, 155, 63 và 222.
- Mỗi mục có 2 ảnh: checkpoint bước 0 (`component_176500`) và bước 100k (sau PNL). Tổng cộng 370 ảnh.
- Claude chấm mù theo đúng protocol của report_01. OCR nội bộ đọc cùng các ảnh này để so sánh.

## 2. Vấn đề chất lượng và tập sạch

- **Viet74K có mục lỗi chính tả hai dấu thanh**, ví dụ `CHƯỞÌ`, `LƯỠÍ`, `MÈỀM`. Ngoài ra 47/118 mục là từ mượn không dấu (`BUGI`, `ZERO`, `STREPTOMIXIN`).
- **Bộ sinh âm tiết giả đã lấy cả "vần" từ từ mượn** có trong dữ liệu, tạo ra những chuỗi như `NÁCBONÍCH`, `TÙÀ`, `THHÁP`.
- **Tập sạch** giữ lại các mục có tối đa một dấu thanh, dài tối đa 7 chữ và khớp mẫu cấu trúc âm tiết tiếng Việt. Còn **86/185 mục**: 52/67 âm tiết giả và 34/118 từ thật.
- Bộ lọc vẫn hơi lỏng: vài chuỗi như `NƠIẤY` lọt qua. Contact sheet đánh dấu rõ các mục bị loại.

## 3. Kết quả

Chênh lệch tính bằng bootstrap ghép cặp, kèm khoảng tin cậy 95%.

### 3.1. Tập sạch (khuyến nghị dùng)

| | n cặp | Exact Claude: bước 0 → 100k | Δ exact [95% CI] | Exact OCR proxy: bước 0 → 100k |
|---|---:|---|---|---|
| Tất cả | 86 | 14,0% → 54,7% | **+40,7** [+30,2; +52,3] | 37,2% → 61,6% |
| Âm tiết giả | 52 | 13,5% → 55,8% | **+42,3** [+28,8; +55,8] | 42,3% → 69,2% |
| Từ thật chưa thấy | 34 | 14,7% → 52,9% | **+38,2** [+20,6; +55,9] | 29,4% → 50,0% |

Độ đúng của ký tự hoa có dấu trên tập sạch:

| | Bước 0 | Bước 100k |
|---|---:|---:|
| Claude chấm | 18,6% | **58,8%** |
| OCR proxy chấm | 52,0% | 73,5% |

Theo nhóm ký tự (Claude chấm), bước 0 → 100k:

- Một dấu thanh: 21% → 50%.
- I/Y có dấu: 0% → 64%.
- Dấu chồng: 10% → 55%.
- Dấu mũ/móc: 39% → 74%.

### 3.2. Toàn bộ 185 mục (để tham khảo, có lẫn chuỗi không hợp lệ)

- Exact Claude: 33,0% → 58,4%, Δ **+25,4** [+18,9; +32,4].
- Riêng phần R: Δ +15,3. Phần lớn R là từ mượn không dấu, vốn đã dễ ngay từ đầu.

## 4. Diễn giải

1. **Cải thiện tổng quát sang chữ mới là thật và lớn.** Trên các âm tiết hợp lệ chưa từng xuất hiện ở bất kỳ đâu trong dữ liệu train, exact tăng khoảng +40 điểm, CI không chứa 0. Report 24/11 lo rằng mức tăng chủ yếu do mô hình nhớ từ. Benchmark này cho thấy PNL còn dạy được **cách vẽ ký tự hoa có dấu**, và kỹ năng đó chuyển được sang âm tiết mới.
2. **Vì sao phần "chưa thấy" ở report_01 chỉ tăng +15?** 29 từ chưa thấy ở đó phần lớn ngắn và ít dấu khó (`BA`, `LA`, `THO`), nên vốn đã đúng 71% ngay từ đầu. Khi các mục nhắm thẳng vào ký tự hoa có dấu, mức tăng lớn hơn hẳn.
3. **Mức tuyệt đối vẫn thấp.** Sau PNL, chỉ khoảng 55% âm tiết mới được đọc đúng cả từ. Dấu chồng và dấu thanh đơn vẫn chỉ quanh 50%. Benchmark cũ cho 80% chủ yếu vì trùng với dữ liệu train.
4. **OCR proxy lạc quan hơn Claude ở ký tự có dấu**, nhất là ở bước 0 (52% so với 19%). Có hai cách giải thích:
   - OCR khoan dung hơn trong hướng mà G được train để chiều theo.
   - Claude nhầm dấu thanh nhiều (hiệu chuẩn ở report_01: 57% ký tự có dấu đúng trên ảnh thật).

   Chưa tách được hai khả năng này nếu không có người đọc.

## 5. Giới hạn

- Tập sạch nhỏ: 86 cặp, mỗi mục chỉ một người viết.
- Âm tiết giả là chuỗi ít quen mắt. Người đọc thật có thể đọc kém hơn trên từ có nghĩa, hoặc ngược lại.
- Claude là bộ chấm nhiễu trên dấu thanh. Lần này Claude không biết trước danh sách từ, nên không có thiên lệch "biết đáp án" như report_01.
- Vẫn chưa có run đối chứng 100k bước không PNL.
- Bộ lọc tính hợp lệ là luật đơn giản, nên kiểm tra lại bằng mắt qua contact sheet.

## 6. Việc nên làm tiếp

- Dựng v3 từ một danh sách âm tiết tiếng Việt chuẩn thay cho Viet74K, rồi chỉ sinh âm tiết giả từ vần thuần Việt.
- Tăng lên 3–4 người viết cho mỗi mục.
- Cho người đọc tiếng Việt chấm cùng các sheet để hiệu chuẩn cả Claude và OCR.
