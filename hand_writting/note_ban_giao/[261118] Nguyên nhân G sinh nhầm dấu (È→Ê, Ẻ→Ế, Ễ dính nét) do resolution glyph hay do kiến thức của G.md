# \[261118\] Nguyên nhân G sinh nhầm dấu (È→Ê, Ẻ→Ế, Ễ dính nét): do resolution glyph hay do kiến thức của G?

# Nguyên nhân G sinh nhầm dấu (È→Ê, Ẻ→Ế, Ễ dính nét): do resolution glyph hay do kiến thức của G?

- Ngày: 18/11/2026. Inference-only, không train, không sửa checkpoint.
- Kế thừa: [261117\_plan\_01](261117_plan_01_Ablation_do_phan_giai_glyph_tieng_Viet.md), [261117\_report\_02](261117_report_02_Thuc_thi_ablation_glyph_resolution.md), [261117\_plan\_03](261117_plan_03_Glyph_128_va_CNN_glyph_encoder.md), [261117\_report\_01 (HAT2023)](acl_longtail/261117_report_01_Ke_hoach_finetune_uu_tien_noi_dung_va_bo_sung_HAT2023.md), artifact [unifont\_high\_cosine\_generation](../../artifacts/unifont_high_cosine_generation/README.md).
- Checkpoint: `runs/weights_upload_261114/component_176500_generator.pth` (UniFont 16×16 + Linear, step 176.500), OCR supervisor `benchmark_ocr.pth`.
- Artifact của report này: [artifacts/glyph\_confusion\_diagnosis](../../artifacts/glyph_confusion_diagnosis/README.md).

## 1. Tóm tắt

1. **Nguyên nhân chính không phải resolution của glyph UniFont.** Lỗi chủ yếu đến từ kiến thức mà G học được, và kiến thức này bị giới hạn bởi dữ liệu và tín hiệu giám sát:
   - **Exposure dự báo lỗi tốt hơn hẳn cosine.** Exposure là số lần ký tự xuất hiện trong transcript train và HAT. Trên 120 cặp có cosine \> 0,9, AUROC dự báo lỗi của exposure là 0,92 (Spearman ρ = 0,76). Cosine bitmap chỉ đạt 0,58, và trong nhóm chữ hoa còn bằng 0,44, tức ngang ngẫu nhiên.
   - **Chữ hoa và chữ thường có cosine bitmap gần như bằng nhau nhưng độ chính xác khác hẳn.** Cosine trung bình: 0,928 (hoa) so với 0,926 (thường). Tỉ lệ đọc đúng ký tự trong từ: 49% (hoa) so với 90% (thường). Exposure trung vị: 197 (hoa) so với 1.629 (thường).
   - **Lỗi là thay sai loại dấu một cách gọn gàng, không phải dấu bị mờ.** Ví dụ: BÈ→BÊ, KẺ→KẾ, BÉ→BẾ. Khi sai, G thay ký tự bằng anh em cùng thân **phổ biến hơn** nhiều gấp khoảng 4 lần so với anh em hiếm hơn (360 so với 91 lượt ở chữ hoa). Đây là dấu hiệu điển hình của prior tần suất (long-tail), không phải của thiếu chi tiết đầu vào.
   - **Dữ liệu ảnh thật hầu như không có chữ hoa có dấu.** 42/66 chữ hoa có dấu có 0 ảnh trong tập train thật. Với chữ E hoa có dấu, ảnh thật duy nhất là Ề/Ể/Ệ (18 ảnh mỗi chữ), tức đều mang dấu mũ. Đây chính là lý do G gắn dấu mũ lên mọi E hoa có dấu.
   - **Input 16×16 đã đủ thông tin để phân biệt.** UniFont 16×16 có 207/207 bitmap khác nhau; È và Ê khác nhau 4 bit. Upsample nearest-repeat lên 32/64/128 không thêm thông tin nào: cosine giữ nguyên và rank giữ nguyên ở 109.
2. **Cosine cao mà G vẫn phân biệt được là hoàn toàn hợp lý. Ngưỡng 0,9 không có nghĩa là "gần như đồng nhất" trong không gian này.**
   - Các cặp khác thân chữ mà G phân biệt dễ dàng cũng có cosine embedding \> 0,9: e/o 0,916; E/F 0,928; C/G 0,914; h/b 0,916.
   - Cosine bị một thành phần chung rất lớn làm phồng lên. Vector trung bình chiếm khoảng 71% năng lượng của embedding.
   - Thông tin danh tính ký tự nằm ở **vector hiệu**, không nằm ở độ trùng tổng thể. Input là bảng tra tất định, không có nhiễu, nên mọi hiệu khác 0 về nguyên tắc đều tách được.
   - Decoder khuếch đại hiệu này. Cosine giảm từ khoảng 0,96 (embedding) xuống khoảng 0,78 (state cuối decoder), ngang mức cặp a/o (0,80).
3. **Phân biệt được không đồng nghĩa với vẽ đúng.** Ở chữ hoa, G vẫn tách È và Ê ở mức biểu diễn nội bộ, nhưng ánh xạ biểu diễn của È sang hình dạng sai, vì G chưa từng được dạy "È thật trông như thế nào".
4. **Triệu chứng "dấu bé, dính nét" ở dấu chồng của chữ hoa (Ễ, Ể) có một phần do resolution, nhưng là resolution của ảnh đầu ra, không phải của glyph đầu vào.** Ảnh đầu ra chỉ cao 32 px, 16 px mỗi ký tự, và feature map chỉ có 4 hàng. Đây là giả thuyết thứ cấp, chưa được đo trực tiếp.

## 2. Kiến trúc liên quan (đọc từ code)

| Bước | Code | Ý nghĩa cho câu hỏi |
| --- | --- | --- |
| Glyph → embedding | `models/unifont_module.py`: `Linear(256→512)` trên bitmap flatten | Embedding là ánh xạ affine `e = W·x + b` của bitmap |
| Embedding → decoder | `models/model.py::generate`: `query_pos = e (+ PE)`, `tgt = 0`; decoder pre-norm 3 lớp (`models/transformer.py`) | Danh tính ký tự **chỉ đi vào q/k của attention, không đi vào value**. Value là `LN(tgt)` (lớp 1 là hằng số) hoặc style memory. Ký tự được "vẽ" bằng cách chọn trọng số attention trên các patch của 15 ảnh style |
| Decoder → ảnh | `linear_q (512→4096)` → reshape `(512, 4, 2T)` → `FCNDecoder` ×8 | Mỗi ký tự có 2 cột × **4 hàng** feature, ảnh ra 16×32 px. Toàn bộ vùng dấu trên chữ hoa chỉ nằm trong khoảng 1 hàng feature |
| Tín hiệu nội dung | OCR supervisor bị đóng băng (`ocr_weight=4`); D không nhận transcript | **Chỉ OCR** phạt việc vẽ È thành Ê. Với D, chữ Ê viết tay là một ảnh "thật" hợp lệ |
| Dữ liệu ảnh thật | Checkpoint có `include_hat_real=None`, `hat_fraction=0.35` (HAT chỉ cung cấp transcript làm prompt) | Chữ hoa có dấu xuất hiện trong prompt nhưng gần như không có ảnh thật làm mẫu |

## 3. Thiết lập phân tích

- **Cặp phân tích:** 120 cặp có cosine bitmap \> 0,9 (giữ nguyên từ artifact cũ, mỗi cặp có 2 ngữ cảnh từ chỉ khác nhau ở một ký tự), cộng thêm 20 cặp người dùng nêu hoặc liên quan (È/É, Ẻ/Ế, Ễ/Ể, Ẽ/Ễ, ễ/ể…).
- **Style:** 8 writer validation (35, 38, 111, 113, 58, 86, 151, 233), seed 742, `eval`, `add_noise=False`.
- **Phép đo:**
  - Tĩnh: cosine bitmap, Hamming, cosine embedding (thô, bỏ bias, trừ trung bình), ‖Δe‖, rank ma trận glyph.
  - Trong G: cosine của state cuối decoder tại vị trí ký tự (`h_cos`), Jensen–Shannon divergence của cross-attention, chênh lệch pixel trong cột của ký tự.
  - Đầu ra: OCR supervisor đọc ký tự tại vị trí đích (căn bằng `difflib`). "Lỗi" = tỉ lệ đọc đúng trong ngữ cảnh từ \< 75%.
  - Dữ liệu: exposure = số lần xuất hiện trong transcript train thật + HAT. Đo thêm OCR trên ảnh thật validation và trên ảnh HAT.
- **Giới hạn quan trọng:** OCR là supervisor mà G được train để chiều theo, nên chỉ là proxy, không phải đánh giá độc lập (xem mục 8). Ký tự sinh đứng riêng có độ đúng thấp ở mọi nhóm (13–16%, khớp với [audit 166 ký tự](../runs/character_audit_261117/REPORT_VI.md)), nên phân tích dựa trên ngữ cảnh từ.

## 4. Kết quả

### 4.1. Cosine không dự báo được lỗi; exposure thì có

Kết quả trên 120 cặp có cosine \> 0,9 (56 cặp lỗi). AUROC được tính theo chiều dự báo lỗi; 0,5 là ngẫu nhiên.

| Đặc trưng | Spearman ρ với độ đúng | AUROC dự báo lỗi | Trong nhóm hoa | Trong nhóm thường |
| --- | --- | --- | --- | --- |
| Cosine bitmap 16×16 (cao → lỗi) | −0,23 | 0,58 | 0,44 | 0,63 |
| Hamming (số bit khác) | +0,04 | 0,52 | — | — |
| Cosine embedding sau Linear (cao → lỗi) | −0,25 | 0,63 | 0,49 | 0,58 |
| ‖Δe‖ (thấp → lỗi) | +0,22 | 0,62 | 0,50 | 0,56 |
| `h_cos` cuối decoder (cao → lỗi) | −0,23 | 0,61 | 0,61 | 0,64 |
| JS attention lớp cuối (thấp → lỗi) | +0,35 | 0,69 | 0,61 | 0,70 |
| **Exposure min(a, b) (thấp → lỗi)** | **+0,76** | **0,92** | **0,79** | **0,84** |

Chia theo khoảng giá trị:

| Cosine bitmap | Số cặp | Độ đúng |  | Exposure min | Số cặp | Độ đúng | Cosine TB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0,90–0,92 | 56 | 75,5% |  | \< 50 | 1 | 3,1% | 0,901 |
| 0,92–0,94 | 42 | 63,2% |  | 50–300 | 45 | 43,5% | 0,931 |
| 0,94–0,96 | 5 | 74,4% |  | 300–1.000 | 30 | 79,7% | 0,924 |
| \> 0,96 | 17 | 65,1% |  | ≥ 1.000 | 44 | 91,1% | 0,925 |

Cosine không cho xu hướng đơn điệu nào. Exposure thì tăng đều cùng độ đúng, trong khi cosine trung bình ở các khoảng exposure gần như không đổi.

Ví dụ đối chứng trực tiếp:

| Cặp | Cosine bitmap | Bit khác | Exposure min | Độ đúng trong từ |
| --- | --- | --- | --- | --- |
| a / ạ | 0,979 | 1 | 3.743 | 94% |
| ê / ệ | 0,981 | 1 | 3.219 | 97% |
| E / Ẹ | 0,980 | 1 | 195 | 66% (Ẹ→E) |
| È / Ẻ | 0,929 | 4 | 136 | **0%** (cả hai → Ê) |
| Ẻ / Ế | **0,849** (\< 0,9) | 9 | 136 | **0%** (Ẻ→Ê, Ế→Ề) |
| Ẽ / Ễ | 0,626 | 24 | 73 | 0% |
| ẫ / ẩ | 0,862 | 9 | 519 | 100% |

Cặp có cosine dưới 0,9 vẫn có thể hỏng hoàn toàn (Ẻ/Ế, Ẽ/Ễ). Cặp có cosine 0,98 với chỉ 1 bit khác vẫn đúng 94–97% nếu ký tự phổ biến.

### 4.2. Thí nghiệm tự nhiên: chữ hoa so với chữ thường

| Nhóm | Số cặp | Cosine bitmap TB | `h_cos` TB | Độ đúng trong từ | Cặp lỗi | Exposure min trung vị |
| --- | --- | --- | --- | --- | --- | --- |
| Hoa | 60 | 0,928 | 0,786 | **49,4%** | 48 | 197 |
| Thường | 60 | 0,926 | 0,763 | **90,0%** | 8 | 1.629 |

Hai nhóm giống nhau về độ giống bitmap và cả về mức tách biệt trong decoder, nhưng khác nhau 40 điểm phần trăm về độ đúng. Thứ khác biệt chính giữa hai nhóm là lượng dữ liệu.

### 4.3. Kiểu lỗi: G thay ký tự bằng anh em cùng thân phổ biến hơn

Đo trên 419 từ × 8 style, OCR đọc tại vị trí đích ([error\_types.json](../../artifacts/glyph_confusion_diagnosis/error_types.json)):

| Kết quả đọc | Hoa | Thường |
| --- | --- | --- |
| Đúng | 51,0% | 89,9% |
| Cùng thân, **anh em phổ biến hơn** | **21,5%** | 4,5% |
| Cùng thân, anh em hiếm hơn | 5,4% | 1,0% |
| Đúng chữ nhưng sai hoa/thường | 9,0% | — |
| Mất ký tự | 8,6% | 3,1% |
| Chữ khác | 4,4% | 1,5% |

Các phép thay thế thường gặp nhất: Ò→Ô (34), É→Ê (31), Ẹ→E (29), Ẻ→Ê (29), Ó→Ô (21), Ỏ→Ô (20), Ở→Ờ (20), È→Ê (19), È→Ề (14). Lỗi hội tụ về một "khuôn" phổ biến (Ê, Ô, E, O), đúng với triệu chứng người dùng mô tả.

Kiểm tra bằng mắt (writer 35, [ảnh](../../artifacts/glyph_confusion_diagnosis/user_cited_pairs_writer35.png); mỗi cột lần lượt là ký tự riêng a/b, từ 1 a/b, từ 2 a/b):

\[Ảnh: Các cặp người dùng nêu\]

- BÈ, KÈM được vẽ thành BÊ, KÊM. BÉ, KÉM có dấu mũ kèm dấu sắc, trông như BẾ.
- KẺ, THẺ trông như KẾ, THẾ: dấu hỏi bị thay bằng dấu mũ cộng một nét.
- Ở chữ thường (kẻ/kế, thẻ/thế, khiễng/khiểng) dấu được vẽ đúng loại.
- Nét của các dấu sai rất rõ ràng, không mờ. Đây không phải biểu hiện của việc thiếu chi tiết đầu vào.

### 4.4. Nguồn gốc của prior: dữ liệu ảnh thật và supervisor

**Ảnh train thật** (VNOnDB/ViHTGen; HAT không làm mẫu ảnh cho G/D trong checkpoint này):

| Ký tự | È | É | Ẻ | Ẽ | Ẹ | Ê | Ề | Ể | Ễ | Ệ | Ò | Ỏ | Õ | Ô |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ảnh train thật | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 18 | 0 | 18 | 0 | 0 | 0 | 118 |
| Transcript HAT (prompt/OCR) | 191 | 505 | 136 | 73 | 195 | 1.004 | 262 | 138 | 100 | 646 | 241 | 182 | 91 | 1.606 |

- 42/66 chữ hoa có dấu có 0 ảnh thật. Tổng số lượt chữ hoa có dấu trong ảnh train chỉ là 456.
- Với chữ E hoa, ảnh thật có dấu **chỉ gồm Ề/Ể/Ệ**, tức đều có dấu mũ. Với chữ O hoa, Ô (118) áp đảo.
- D học rằng "chữ hoa có gì đó phía trên" thì trông như có dấu mũ. Vì D không nhận transcript, D không phạt việc vẽ È thành Ê; chỉ OCR phạt.

**OCR supervisor** là nguồn duy nhất dạy G phân biệt các dấu này, và chính nó cũng nhầm đúng những cặp người dùng thấy:

| Ký tự | Recall của OCR trên ảnh HAT (dữ liệu train của chính OCR, nên là cận trên) | Nhầm sang |
| --- | --- | --- |
| ễ | 54,8% | ề (21/168) |
| Ễ | 65,2% | Ề (22/92) |
| Ể | 73,2% | Ế (15), Ề (9) |
| ẻ | 67,7% | é (22) |
| È | 74,0% | Ề (15) |
| Ỏ | 55,8% | O (25) |
| Ó | 60,2% | O (40) |

Trên ảnh thật validation, OCR chỉ đọc đúng ễ ở 16% trường hợp (n = 25). Không đo được chữ hoa có dấu trên validation vì validation không có mẫu nào. Gradient OCR với các cặp này vì thế yếu và mâu thuẫn: G có thể đạt loss OCR chấp nhận được dù dấu chưa đúng.

## 5. Trả lời câu hỏi 1: resolution hay kiến thức của G?

**Kết luận: chủ yếu là kiến thức của G, do dữ liệu ảnh thật và supervisor giới hạn. Resolution của glyph UniFont không phải nút thắt.** Có năm bằng chứng:

1. **Thông tin đã có sẵn ở 16×16.** 207/207 bitmap UniFont khác nhau. È/Ê khác 4 bit, Ẻ/Ế khác 9 bit. Linear nhận được khác biệt đó một cách tất định.
2. **Upsample nearest-repeat lên 32/64/128 không thêm thông tin.** Cosine ở bốn mức bằng nhau (đã kiểm tra trong [unifont\_vowel\_cosine\_similarity](../../artifacts/unifont_vowel_cosine_similarity/README.md)). Rank giữ nguyên 109. Linear trên ảnh lặp pixel tương đương Linear 16×16 với trọng số được cộng gộp. Vì vậy, nếu thí nghiệm "độ phân giải cao" được làm bằng cách phóng to UniFont, nó không thể kiểm định giả thuyết resolution.
3. **Kiểu lỗi không khớp với giả thuyết resolution.** Thiếu resolution sẽ gây mờ hoặc dính ngẫu nhiên giữa các cặp gần nhau về pixel. Thực tế là lỗi có hướng, luôn về anh em phổ biến, và xảy ra cả ở cặp có cosine \< 0,9 (Ẻ/Ế, Ẽ/Ễ).
4. **Cùng độ giống bitmap nhưng kết quả khác hẳn.** Chữ hoa và chữ thường có cosine bitmap như nhau nhưng độ đúng 49% so với 90%. Exposure giải thích được chênh lệch này; cosine thì không.
5. **Ablation resolution hiện có chưa kết luận được.** Pilot 1.500 bước ([pilot\_table.csv](../runs/glyph_resolution_pilot_1500_v1/pilot_table.csv)) reset projection cho mọi nhánh, và CER cuối còn 0,74–0,98 ở tất cả các nhánh. Đó là trạng thái chưa hồi phục, không phải bằng chứng ủng hộ hay bác bỏ resolution.

**Những gì resolution vẫn có thể ảnh hưởng:**

- *Resolution glyph với Linear chủ yếu thay đổi capacity, không phải độ chi tiết.* Rank ma trận glyph: U16 = 109, V16 = 80, V32 = 175, V64 = 182, V128 = 188 trên 207 ký tự ([rank\_by\_arm.json](../../artifacts/glyph_confusion_diagnosis/rank_by_arm.json)). Rank cao hơn cho phép Linear gán embedding độc lập cho nhiều ký tự hơn. Đó là thêm bậc tự do, không thêm dữ liệu. Ký tự không có ảnh thật vẫn không có gì để học.
- *Resolution đầu ra ảnh hưởng đến triệu chứng "dấu bé, dính nét".* Chữ hoa với hai tầng dấu (Ễ, Ể) phải nằm gọn trong ảnh cao 32 px, mà vùng dấu chỉ tương ứng khoảng 1 trong 4 hàng feature. Ảnh thật cũng bị resize về 16 px/ký tự × 32 px. Đây là giả thuyết hợp lý cho phần "dính nét", nhưng chưa được đo.

## 6. Trả lời câu hỏi 2: vì sao cosine cao mà vẫn sinh đúng, và 0,9 đã đủ cao chưa?

**Ngưỡng 0,9 không đủ để nói hai ký tự gần như đồng nhất, và cosine không phải thước đo phù hợp cho câu hỏi "mô hình có phân biệt được không".** Lý do theo từng tầng:

1. **Cosine của vector nhị phân chủ yếu đo phần thân chữ chung.** Với vector 0/1, `cos = |A∩B| / √(|A|·|B|)`. E có 24 pixel mực, È có 28 (E cộng 4 pixel dấu), nên cos = 24/√(24·28) = 0,926, bất kể 4 pixel đó nằm ở đâu hay là dấu gì. Cosine cao chỉ phản ánh rằng dấu nhỏ hơn thân chữ. Nó không cho biết phần khác biệt có tách được hay không.
2. **Input tất định thì hiệu khác 0 nào cũng tách được về nguyên tắc.** Mỗi ký tự luôn ánh xạ tới đúng một vector, không có nhiễu. Bài toán phân biệt phụ thuộc vào việc mạng có học khuếch đại hướng `Δx = x_a − x_b` hay không, không phụ thuộc vào góc giữa `x_a` và `x_b`. Cặp a/ạ chỉ khác 1 bit (cos 0,979) mà vẫn đúng 94%.
3. **Cosine embedding bị thành phần chung và bias làm phồng lên.**
   - Norm của embedding trung bình là 10,57, trong khi norm trung bình của mỗi embedding là 12,53. Khoảng 71% năng lượng là thành phần chung.
   - Trung vị cosine embedding của cặp *khác thân chữ* đã là 0,72.
   - Nhiều cặp khác thân chữ có cosine \> 0,9 nhưng G phân biệt dễ dàng: e/o 0,916, E/F 0,928, C/G 0,914, h/b 0,916, O/Q 0,905.
   - Trung vị của cặp *cùng thân khác dấu* là 0,91, tức 0,9 chính là mức "điển hình" của các cặp này.
   - Chi tiết: [calibration.json](../../artifacts/glyph_confusion_diagnosis/calibration.json).
4. **Linear làm embedding mang tính cộng gộp.** Ma trận glyph 207 × 256 chỉ có rank 109, và 91,8% glyph nằm trong span affine của các glyph còn lại. Ví dụ, bitmap của dấu huyền trên E và trên A trùng nhau, nên `e(È) = e(E) + e(À) − e(A)` đúng tuyệt đối. Embedding của È không thể chỉnh độc lập. Nó được xác định từ E, À và A. "Kiến thức riêng về È" vì thế phải nằm ở decoder.
5. **Decoder khuếch đại hiệu.**
   - Danh tính ký tự đi vào attention qua q/k, nên chênh lệch logit là `(W_q·Δe)·k/√d`. Chênh lệch này phụ thuộc vào hình chiếu của Δe lên các key của style memory, không phụ thuộc vào cosine. Softmax khuếch đại chênh lệch logit theo hàm mũ, còn LayerNorm loại bỏ phần chung.
   - Kết quả đo: cosine embedding TB khoảng 0,96, giảm xuống `h_cos` TB khoảng 0,78. Mức này ngang cặp a/o (0,80) và n/u (0,81).
6. **Tách được không đồng nghĩa với vẽ đúng.** `h_cos` của chữ hoa (0,79) xấp xỉ chữ thường (0,76), và trong nhóm hoa `h_cos` gần như không dự báo lỗi (AUROC 0,61). G vẫn nhận ra È khác Ê, nhưng chưa học được cách vẽ È.

**Thước đo nên dùng thay cosine bitmap:**

- Ở đầu vào: số bit khác hoặc ‖Δx‖, và cosine sau khi trừ trung bình.
- Trong mô hình: ‖Δh‖ ở decoder.
- Quyết định cuối cùng là đo ở đầu ra: ma trận nhầm lẫn theo ô (hoa/thường × dấu mũ/trăng × thanh), chấm bằng evaluator độc lập.

## 7. Đề xuất cải thiện (theo thứ tự ưu tiên)

### 7.1. Đánh vào dữ liệu và exposure (nguyên nhân chính)

1. **Đưa ảnh thật của chữ hoa có dấu vào G và D, với lấy mẫu có mục tiêu.** Pilot `--include-hat-real` ngày 17/11 không đạt gate sau 1.000 bước, nhưng chính report đó ghi exposure kỳ vọng của Ễ chỉ khoảng 2,7 lượt. Nên lấy mẫu HAT theo ô (hoa × dấu × thanh) thay vì lấy đều, sao cho mỗi ô E/O/A hoa có ≥ 200 lượt trong pilot. Đánh giá bằng ma trận nhầm lẫn của các ô này, không chỉ CER tổng.
2. **Mở rộng auxiliary tái tạo HAT** (`--hat-content-weight`, [261112\_report\_06](261112_report_06_Thu_nghiem_bo_sung_chu_E_mu_nga.md)) từ riêng `Ễ` sang toàn bộ họ È/É/Ẻ/Ẽ/Ẹ, Ò/Ó/Ỏ/Õ/Ọ, Ờ/Ở/Ỡ. Cách này cho G loss pixel trực tiếp, không phụ thuộc OCR.
3. **Prompt tối thiểu cặp (minimal pairs) trong text sampler.** Ví dụ: BÈ/BÊ, KẺ/KẾ, THẺ/THẾ được rút cùng batch. Mục tiêu là để OCR loss phạt đúng phép thay thế mà G đang mắc.

### 7.2. Đánh vào tín hiệu giám sát

4. **Nâng OCR supervisor trên các cặp dễ nhầm trước khi đóng băng lại.** Fine-tune OCR với HAT cân bằng theo ô và hard-negative (Ễ/Ề, Ể/Ế, ẻ/é, Ó/O). Đặt gate recall ≥ 85% cho từng ký tự của họ E/O hoa trên tập HAT giữ riêng. Supervisor yếu thì G không thể vượt qua nó.
5. **Loss margin theo cặp.** Với vị trí ký tự đích, thêm `max(0, m − (log p(target) − log p(sibling)))` lấy từ posterior của OCR, trong đó sibling là anh em cùng thân phổ biến hơn. Loss này phạt trực tiếp kiểu lỗi "về khuôn phổ biến" đã đo ở mục 4.3.
6. **D có điều kiện nhẹ cho vùng dấu.** Có thể dùng projection discriminator, hoặc một head phân loại dấu trên crop phía trên ký tự. Mục tiêu là để phía đối kháng cũng phạt È vẽ thành Ê; hiện tại chỉ OCR làm việc này.

### 7.3. Biểu diễn ký tự

7. **Embedding phân rã cộng vào UniFont:** `e = Linear(glyph) + E_base + E_case + E_mod(mũ/trăng/móc) + E_tone`. Các thành phần này tham số hóa đúng cấu trúc cộng gộp mà Linear đang phải tự suy ra. Nhờ đó dấu huyền học từ À (nhiều mẫu) chuyển trực tiếp sang È. Chi phí thấp, nhưng không thay được dữ liệu, nên phải đi kèm 7.1.
8. **CNN glyph encoder / glyph 128** ([261117\_plan\_03](261117_plan_03_Glyph_128_va_CNN_glyph_encoder.md)) vẫn đáng chạy để có kết luận sạch về H1/H2. Tuy nhiên, theo phân tích này, không nên kỳ vọng nó sửa được È→Ê khi exposure chưa đổi. Nên chạy sau, hoặc song song với, can thiệp dữ liệu, và so sánh ở mức exposure như nhau.

### 7.4. Resolution đầu ra (cho phần "dính nét")

9. **Tăng chiều cao ảnh đầu ra** (ví dụ 48 hoặc 64 px), hoặc thêm hàng feature cho vùng dấu (4→6 hàng), để dấu chồng của chữ hoa có chỗ. Đây là thay đổi lớn (D, OCR và dữ liệu cũng phải đổi). Chỉ nên làm sau khi 7.1–7.2 đã xử lý xong lỗi loại dấu và phần còn lại đúng là lỗi dính nét.

### 7.5. Thí nghiệm xác nhận nhân quả (đề nghị chạy trước khi đầu tư lớn)

- **E1 (dữ liệu):** từ checkpoint 176.500, chỉ thay sampler HAT-real có mục tiêu cho họ E/O hoa, giữ nguyên UniFont 16 + Linear. Kỳ vọng: tỉ lệ "về anh em phổ biến hơn" ở chữ hoa giảm rõ mà không đổi glyph.
- **E2 (đối chứng resolution):** cùng exposure như E1, so sánh U16 với V128 + CNN. Nếu E2 không cải thiện thêm so với E1, giả thuyết resolution glyph bị loại.
- **E3 (supervisor):** thay OCR đã fine-tune theo mục 7.2.4, giữ G. Đo xem G có tự sửa được È→Ê sau một số bước ngắn hay không.

## 8. Giới hạn

- Nhãn "đúng/sai" lấy từ OCR supervisor mà G được train để chiều theo. OCR có thể đọc đúng một chữ xấu, hoặc tự nhầm (mục 4.4). Kết quả đọc đã được đối chiếu bằng mắt trên writer 35 cho các cặp người dùng nêu, nhưng chưa có evaluator độc lập hay chấm người.
- Một checkpoint, 8 style, một seed. Exposure trùng với biến hoa/thường (chữ hoa luôn hiếm hơn). Exposure vẫn dự báo tốt *trong từng nhóm* (AUROC 0,79 và 0,84), nhưng tương quan không phải nhân quả. Thí nghiệm E1–E3 cần để xác nhận.
- Exposure đếm lượt ký tự trong transcript, không phải số lần thực sự được rút trong training.
- Giả thuyết về resolution đầu ra (mục 5) chưa được đo trực tiếp.

## 9. Tái lập

Chạy từ thư mục gốc repo, dùng cùng môi trường với các artifact glyph trước:

```bash
PYTHONPATH=/tmp/vatrpp-glyph-deps:VATr-pp /opt/conda/bin/python scripts/diagnose_glyph_confusion.py --output artifacts/glyph_confusion_diagnosis
PYTHONPATH=/tmp/vatrpp-glyph-deps:VATr-pp /opt/conda/bin/python scripts/diagnose_glyph_confusion_calibration.py
PYTHONPATH=/tmp/vatrpp-glyph-deps:VATr-pp /opt/conda/bin/python scripts/diagnose_glyph_confusion_errors.py

```

| File | Nội dung |
| --- | --- |
| `pairs.csv` | 140 cặp × mọi đặc trưng: tĩnh, decoder, OCR, exposure |
| `summary.json` | Thống kê tĩnh, tương quan, OCR trên ảnh thật validation, exposure mọi ký tự |
| `calibration.json` | Phân phối cosine cùng/khác thân chữ, quan hệ cộng gộp, OCR trên HAT, `h_cos` của cặp khác thân |
| `error_types.json` | Phân loại kiểu lỗi trên 419 từ × 8 style |
| `rank_by_arm.json` | Rank ma trận glyph theo từng nhánh resolution v4 |
| `strips/`, `user_cited_pairs_writer35.png` | Ảnh sinh dùng để kiểm tra bằng mắt |
