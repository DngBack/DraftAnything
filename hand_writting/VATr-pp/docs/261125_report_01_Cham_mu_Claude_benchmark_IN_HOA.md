# Chấm mù benchmark IN HOA bằng Claude (bộ chấm ngoài mô hình)

- Ngày: 25/11/2026. Kế thừa: [261124_report_01](261124_report_01_So_sanh_VATr_pp_SpiS_GAN_va_ket_qua_bo_sung_du_lieu.md) (mục 3.2, PNL).
- Mục đích: chấm lại kết quả PNL bằng một bộ chấm **không tham gia train**, thay cho OCR proxy.
- Code: [scripts/claude_blind_grading.py](../scripts/claude_blind_grading.py) (sinh bộ ảnh mù), [scripts/claude_blind_grading_score.py](../scripts/claude_blind_grading_score.py) (chấm). Dữ liệu: `runs/claude_blind_grading_261125/` (`sheets/`, `transcripts.tsv`, khóa, `scores.json`, `graded_rows.json`).

## 1. Protocol

- **Ảnh:** 144 từ của benchmark IN HOA × 2 checkpoint (bước 0 = `component_176500`, trước PNL; bước 100k = `checkpoint_100000`, sau PNL) × 2 writer validation (41, 155) = 576 ảnh. Thêm 64 ảnh viết tay thật của PNL (một từ, có chữ hoa có dấu) làm bài hiệu chuẩn bộ chấm.
- **Tái tạo đúng benchmark:** sinh lại bằng cùng ảnh style và cùng chuỗi query (G không có noise). OCR đọc ảnh tái tạo trùng với dự đoán đã lưu ở 285/288 (bước 0) và 287/288 (bước 100k); vài ca lệch do khác CPU/GPU.
- **Mù:** 640 ảnh được xáo trộn, mỗi ảnh chỉ mang mã 4 chữ số, xếp thành 32 sheet. Claude chép từng ảnh, rồi mới mở khóa. Không dùng writer 35/38/111/113 vì Claude đã xem panel của họ (có in đáp án) trước khi chấm.
- **Quy tắc chép:** chép đúng nét nhìn thấy, kể cả dấu; ký tự không đọc ra thì ghi `?` (tính là sai).
- **Đã thấy / chưa thấy:** "đã thấy" là từ xuất hiện nguyên văn trong transcript PNL (115/144 từ, khớp report 24/11).

## 2. Hiệu chuẩn: Claude đọc ảnh thật tốt đến đâu?

Trên 64 ảnh thật PNL: exact **48,4%**, CER 17,2%, CER bỏ dấu 7,2%, ký tự hoa có dấu đúng **57%**.

- Lỗi của Claude gần như toàn là **nhầm loại dấu thanh** ở ảnh cao 32 px: hỏi ↔ ngã ↔ sắc ↔ huyền (ví dụ `ĐỖI→ĐỎI`, `LŨ→LÚ`, `CHỈ→CHÍ`, `HUỲNH→HUỸNH`), hoặc không đọc ra (`?`).
- Thân chữ đọc tốt (CER bỏ dấu 7%).
- **Hệ quả:** Claude là bộ chấm có nhiễu đáng kể trên dấu thanh. Số tuyệt đối của Claude là **cận dưới**, chứa cả lỗi của người chấm. So sánh **tương đối** giữa hai checkpoint vẫn hợp lệ, vì cùng bộ chấm, cùng ảnh style, chấm mù và xáo trộn.
- Ảnh thật PNL không cùng từ với benchmark, nên không so trực tiếp exact của ảnh thật với ảnh sinh.

## 3. Kết quả

### 3.1. Tổng thể (cùng 288 ảnh mỗi checkpoint)

| | Claude bước 0 | Claude bước 100k | OCR proxy bước 0 | OCR proxy bước 100k |
|---|---:|---:|---:|---:|
| Exact | 51,0% | **79,9%** | 52,8% | 76,4% |
| CER | 14,5% | **5,9%** | 15,9% | 7,6% |
| CER bỏ dấu | 7,2% | 3,1% | 6,8% | 5,1% |
| Ký tự hoa có dấu đúng | 48,9% | **79,9%** | 56,9% | 83,2% |

Chênh lệch bước 100k − bước 0 theo Claude (bootstrap ghép cặp, 95% CI):

- Exact: **+28,8 điểm** [+21,9; +35,8].
- CER: **−8,6 điểm** [−10,7; −6,5].

Theo nhóm ký tự (Claude): một dấu thanh 42% → 82%; I/Y có dấu **11% → 89%**; dấu chồng 50% → 74%; dấu mũ/móc 73% → 86%.

### 3.2. Từ đã thấy và chưa thấy trong PNL

| | n cặp | Exact bước 0 → 100k | Δ exact [95% CI] | Δ CER [95% CI] |
|---|---:|---|---|---|
| Đã thấy (115 từ) | 230 | 46,1% → 78,3% | **+32,2** [+23,9; +40,0] | −9,5 [−11,9; −7,1] |
| Chưa thấy (29 từ) | 58 | 70,7% → 86,2% | **+15,5** [+3,4; +27,6] | −4,7 [−8,6; −1,0] |

### 3.3. Kiểu lỗi

- **Bước 0:** lỗi phổ biến nhất là **mất dấu, về chữ gốc**: `Ỷ→Y` (6), `Ỹ→Y` (4), `Ụ→U` (3), `Ẹ→E`, `Ỳ→Y`, `Ỵ→Y`. Trong lỗi ký tự có dấu: 72 lần sai loại dấu cùng thân chữ, 68 lần không đọc ra.
- **Bước 100k:** lỗi còn lại chủ yếu là nhầm giữa hỏi/ngã/sắc/huyền (`Ổ→Ố`, `Ủ→Ú`, `Ẵ→Ắ`, `Ù→Ũ`). Đây cũng chính là kiểu lỗi Claude mắc trên ảnh thật, nên phần lớn có thể là nhiễu của bộ chấm chứ không phải lỗi của G.

## 4. Kết luận

1. **Cải thiện sau PNL là thật, không phải do OCR proxy.** Bộ chấm độc lập cho cùng hướng và cùng độ lớn: exact +28,8 điểm, CI không chứa 0. Tổng thể, OCR proxy không thổi phồng kết quả trên benchmark này: số của hai bộ chấm gần nhau.
2. **Rò rỉ benchmark được xác nhận độc lập.** Từ đã thấy tăng +32 điểm, từ chưa thấy chỉ +15,5 điểm. Phần tổng quát hóa thật nhỏ hơn khoảng một nửa so với con số tổng, nhưng vẫn dương (CI [+3; +28], chỉ có 58 cặp nên rộng).
3. **OCR proxy và Claude khác nhau từng ảnh, giống nhau tổng thể.** Hai bộ chấm cho cùng kết quả trên từng ảnh chỉ 44% (bước 0) và 65% (bước 100k). OCR đánh giá thấp nhóm I/Y (68% so với 89% của Claude ở bước 100k) và đánh giá cao dấu chồng (83% so với 74%).
4. **Nhóm I/Y có dấu là cải thiện lớn nhất** (11% → 89%), khớp với nhận định trong report 24/11.

## 5. Giới hạn

- **Claude là bộ chấm nhiễu trên dấu thanh** (57% ký tự có dấu đúng trên ảnh thật). Kết quả này thay được OCR proxy về mặt *độc lập*, nhưng chưa thay được người đọc tiếng Việt.
- **Claude biết danh sách 144 từ** (đã đọc code benchmark trước khi chấm). Dù đã chép theo nét, Claude có thể vô thức "sửa" theo từ đã biết. Ảnh hưởng này như nhau cho hai checkpoint, nhưng có thể làm tăng số tuyệt đối.
- **Hiểu biết tiếng Việt của Claude** có thể giúp đoán ra từ có nghĩa từ nét mơ hồ, tương tự một người đọc bản ngữ.
- Chỉ 2 writer, 1 seed; nhóm chưa thấy chỉ 58 cặp.
- **Vẫn chưa có run đối chứng** cùng 100k bước không PNL. Phép chấm này xác nhận *có* cải thiện, nhưng chưa tách được phần do PNL và phần do train thêm.

## 6. Việc nên làm tiếp

1. Cho 1–2 người đọc tiếng Việt chấm mù một mẫu con (khoảng 150 ảnh, dùng đúng các sheet ở đây). Dùng kết quả để đo độ tin cậy của Claude và của OCR so với người.
2. Chạy đối chứng không PNL rồi chấm bằng cùng protocol.
3. Mở rộng tập từ chưa thấy (≥ 100 từ mới) để thu hẹp CI.
