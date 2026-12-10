# \[261208\] Báo cáo hiện trạng nghiên cứu sinh chữ viết tay tiếng Việt

- **Ngày lập:** 08/12/2026. **Phạm vi:** công việc từ 15/10/2026 đến 30/11/2026.
- **Người đọc:** team nghiên cứu. Tài liệu này là phần hiện trạng: bài toán, khảo sát, dữ liệu, thực nghiệm, kết quả và hạn chế. Đề xuất hướng nghiên cứu sẽ nằm trong một tài liệu riêng. Mục 9 chỉ liệt kê các hướng ứng viên.
- **Nguồn:** 13 note trong `note_ban_giao/`, nhật ký Notion "Handwriting4KIE" (`note_notion.pdf`), cùng các report và kết quả trong `VATr-pp/docs/`, `PartScribe/docs/`, `release/`. Không có thí nghiệm nào được chạy lại để lập báo cáo này. Phụ lục C liệt kê nguồn của từng mục.
- **Quy ước:**
  - **\[proxy\]**: số do OCR nội bộ chấm (chính OCR giám sát mô hình, hoặc OCR do nhóm tự train) hoặc do Claude chấm mù.
  - **\[độc lập\]**: evaluator không tham gia huấn luyện mô hình được chấm.
  - Chưa có số nào do người chấm.
  - Mọi số của PartScribe đo trên tập val, trừ mục 5.3 đo trên tập test (mở một lần ngày 28/11).
  - Đường dẫn tính từ thư mục `hand_writting/`.

---

## TL;DR

1. **Bài toán.** Cho vài ảnh chữ viết tay của một người, sinh ảnh một từ hoặc câu bất kỳ theo đúng phong cách người đó (few-shot offline HTG). Mục đích ban đầu là sinh dữ liệu cho bài toán trích xuất thông tin (KIE) trên form viết tay. Với tiếng Việt, khó nhất là dấu: dấu chồng hai tầng, và chữ hoa có dấu gần như không có trong dữ liệu (42/66 chữ hoa có dấu có 0 ảnh train).
2. **Nút thắt là dữ liệu và tín hiệu giám sát, không phải cách biểu diễn glyph.** Trên VATr++, số lần một ký tự xuất hiện khi train (exposure) dự báo lỗi với AUROC 0,92. Độ giống bitmap glyph chỉ đạt 0,58. Lỗi có hướng rõ: ký tự hiếm bị thay bằng "anh em" cùng thân phổ biến hơn (È→Ê, Ẻ→Ế).
3. **Bộ dữ liệu tự thu PNL.** Đã thiết kế phiếu cho 30 người viết và thu được 19 phiếu, tức **7.600 ảnh, phủ 89/89 chữ hoa**. Thêm PNL vào VATr++ giảm CER chữ IN HOA từ 19,06% xuống 13,20% \[proxy\], nhưng chữ thường kém đi.
4. **Kiến trúc mới PartScribe** (DiT rectified flow trên latent VAE, nội dung biểu diễn bằng thành phần Unicode NFD) **sinh được ký tự chưa từng có ảnh khi train.** Trên tập test (mở một lần), `pair_ok` của nhóm ký tự giữ lại là 0,67–0,70. Cùng kiến trúc, glyph CNN đạt 0,51–0,54, VATr++ train lại cùng protocol đạt 0,08, embedding theo ký tự đạt 0,002. Cả 5 tiêu chí khai báo trước (T1–T5) đều đạt.
5. **Đã bàn giao:** gói inference độc lập gồm hai mô hình, VATr++ và PartScribe (`release/vatrpp_partscribe_best_261130/`); bản nháp paper; bộ dữ liệu PNL; toàn bộ code và report.
6. **Còn mở:** chưa có người chấm thật; ảnh chỉ cao 32 px; mới đánh giá trên một ngôn ngữ; chưa so trực tiếp với CONSTANT cùng protocol; chữ hoa giữ lại chưa được đo.

---

## 1. Bối cảnh và định nghĩa bài toán

### 1.1. Nhu cầu ban đầu (Handwriting4KIE)

Dự án bắt đầu ngày 15/10/2026 với mục tiêu ứng dụng: **sinh chữ viết tay tiếng Việt theo phong cách người viết để làm giàu dữ liệu cho parsing/KIE trên form viết tay.** Các loại form gồm giấy rút tiền, chứng từ, giấy khai sinh, tường trình tai nạn và hồ sơ bảo hiểm.

Phân tích lỗi ngày 22–23/10 trên form ngân hàng cho thấy mô hình KIE vẫn sai dù chữ viết rõ. Các lỗi tập trung vào số, chữ hoa và kiểu viết lạ. Dữ liệu tổng hợp được kỳ vọng sẽ phủ các trường hợp này.

Từ 30/10, trọng tâm chuyển sang nghiên cứu mô hình sinh. Lý do: mô hình sinh hiện có không viết đúng tiếng Việt có dấu, và phần lỗi này không giải quyết được bằng pipeline.

### 1.2. Bài toán kỹ thuật

**Few-shot offline Handwritten Text Generation:**

$$\hat{x} = G(X_w, c)$$

- $X_w$ là tập ảnh mẫu phong cách của người viết $w$, trong các thí nghiệm là 15 ảnh từ.
- $c$ là chuỗi văn bản cần sinh.
- $\hat{x}$ là ảnh sinh ra, không phải tọa độ nét bút.

Ảnh sinh cần đạt ba yêu cầu: (1) **đúng nội dung**, gồm cả dấu; (2) **đúng phong cách** người viết, kể cả người viết chưa thấy khi train; (3) **tự nhiên**.

### 1.3. Vì sao tiếng Việt khó

| Đặc điểm | Hệ quả |
| --- | --- |
| 12 nguyên âm × 6 thanh, cộng `đ`. Mỗi kiểu chữ (hoa hoặc thường) có 89 chữ, tổng cộng 178 | Bảng ký tự lớn gấp khoảng 3 lần tiếng Anh. Phân phối đuôi dài rất nặng |
| Dấu chồng hai tầng (`ễ ẩ ở ặ`…) | Vùng dấu chỉ chiếm vài pixel ở ảnh cao 32 px. Dấu dễ dính nét hoặc bị nhầm loại |
| Chữ hoa có dấu gần như không có trong dữ liệu viết tay công khai | Mô hình phải sinh ký tự mà nó chưa từng thấy ảnh thật, một dạng zero-shot thực tế. Đây cũng chính là trường hợp hay gặp trên form (họ tên, địa danh viết hoa) |
| Dữ liệu công khai chỉ cao 32 px | Mọi mô hình đều bị giới hạn ở độ phân giải này |

---

## 2. Khảo sát phương pháp

| Nhóm | Công trình | Biểu diễn nội dung | Biểu diễn style | Đã thử? | Ghi nhận với tiếng Việt |
| --- | --- | --- | --- | --- | --- |
| GAN, ký tự rời | **SpiS-GAN** | One-hot 210 lớp: `È` và `Ê` không chia sẻ trọng số | Một vector toàn cục 96 chiều | Có, 8 run, tới 362k bước | Không học được chữ hoa có dấu. Mục 4.1 |
| GAN, glyph | **VATr** (CVPR 2023), **VATr++** (TPAMI 2024) | Glyph Unifont 16×16 → Linear (visual archetype) | 15 ảnh → ResNet18 + Transformer → bộ nhớ patch; mỗi ký tự là một query cross-attention | Có, mô hình chính đến 250k bước | Viết tốt chữ thường. Chữ hoa có dấu thì sai theo exposure. Mục 4.2–4.4 |
| Diffusion, tiếng Việt | **CONSTANT** (WACV 2026, oral; nhóm tác giả tạo ra ViHTGen) | Diffusion latent, one-shot | Style encoder dùng VQ-VAE | Có: thử train (10/11), chấm checkpoint công khai (28/11) | Bắt chước style tốt. Không có thành phần phạt sai nội dung nên cùng input lúc đúng lúc sai. `pair_ok` 0,47 dù đã thấy các ký tự giữ lại khi train |
| Diffusion/AR few-shot | One-DM, DiffusionPen, Emuru, DiffBrush | Token ký tự | Nhiều kiểu | Đọc tài liệu | Chỉ kiểm tra từ ngoài từ điển, không kiểm tra ký tự giữ lại. Emuru chủ yếu tái dùng từ trùng khớp |
| DiT trộn latent | **InkSpire** (ICLR 2026) | Latent nội dung ghép với latent ảnh | Style, nội dung và nhiễu chung một latent | Đọc tóm tắt và review (không có toàn văn hay code) | Baseline mạnh nhất trên IAM (FID 7,92, HWD 0,62). Không kiểm tra thành phần chưa thấy |
| Online (quỹ đạo bút) | SDT, CASHG, **DiffInk** (ICLR 2026) | Embedding ký tự; CASHG có thêm ngữ cảnh bigram | Writer + glyph | Đọc kiến trúc DiffInk (17/11) | Đang phục vụ tiếng Trung, cần chuyển miền. Tạm gác |
| Font theo thành phần | LF-Font, MX-Font, MX-Font++ | Thành phần, có nhãn (MX-Font++) | Style cục bộ theo thành phần | Đọc tài liệu | Ý tưởng gần nhất về phương pháp, nhưng cho font cô lập, không phải chữ viết tay liền nét của người viết thật |
| Tiếng Việt khác | WriteViT, FW-GAN, GC-DDPM | — | — | Đọc tóm tắt | Nêu độ khó của dấu chồng. Không thấy kiểm tra tổ hợp giữ lại |

**Khoảng trống** (theo khảo sát đến 28/11, cần rà lại trước khi nộp paper): chưa có công trình HTG offline nào (1) giữ lại có kiểm soát toàn bộ ảnh của một số tổ hợp ký tự, trong khi mọi thành phần của chúng vẫn còn trong train; (2) đo độ đúng và độ giống writer của chính các tổ hợp đó. Đây là điểm PartScribe nhắm vào.

---

## 3. Dữ liệu

### 3.1. Dữ liệu công khai

| Nguồn | Số ảnh | Writer ID | Ghi chú |
| --- | ---: | --- | --- |
| VNOnDB | 66.955 | 106, thật | Nét online render ra ảnh, nền sạch |
| ViHTGen | 42.642 | 189, thật | Ảnh scan phiếu, có nền xám và đường kẻ |
| HAT2023 | 103.000 | Không có (mỗi ảnh một ID giả) | Phủ được 187 ký tự, có chữ hoa có dấu. Chỉ dùng được cho OCR và làm đích nội dung, không làm mẫu style |
| Test | 27.257 | 68 ID nội bộ | Giữ riêng |

- **Mọi ảnh đều cao 32 px.** Gần như toàn bộ là ảnh từ đơn: chỉ 123 ảnh ViHTGen có khoảng trắng.
- **Split theo writer** (seed 742): train 97.734 ảnh / 265 writer; val 11.786 ảnh / 30 writer.
- **Làm sạch:**
  - loại ảnh không đủ độ dài cho CTC;
  - loại 481 ảnh trùng pixel;
  - cách ly 53 mẫu trùng ảnh nhưng khác nhãn;
  - chuẩn hóa NFC.
- **Đã tìm thêm, không còn bộ tiếng Việt nào khác** dùng được (ngoài một bộ thư pháp).

*Nguồn:* [261111 Xử lý dữ liệu](<[261111] Xử lý dữ liệu.md>), Notion 17/11.

### 3.2. Độ phủ ký tự trong ảnh train có writer thật

| | Chữ thường | Chữ hoa | Tổng |
| --- | --- | --- | --- |
| Có ít nhất 1 ảnh | 88/89 | 47/89 | 135/178 |

- **42/66 chữ hoa có dấu có 0 ảnh**, thêm 11 chữ chỉ có 1–5 ảnh.
- Với chữ E hoa có dấu, ảnh thật duy nhất là `Ề Ể Ệ` (18 ảnh mỗi chữ), đều mang dấu mũ. Đây chính là lý do mô hình gắn dấu mũ lên mọi E hoa có dấu (mục 4.3).

*Nguồn:* [261118 Thống kê bộ dữ liệu](<[261118] Thống kê bộ dữ liệu chữ viết tay và kế hoạch bổ sung mẫu thật.md>). Bảng đầy đủ 178 ký tự nằm trong file này.

### 3.3. Bộ dữ liệu tự thu PNL (`handwriting_word_v1.0`)

**Thiết kế:**

- 64 ký tự đích, chia ba nhóm: 43 ký tự vắng mặt, 11 ký tự rất ít mẫu, 10 ký tự có ảnh nhưng mô hình vẫn sinh sai.
- Ngân sách 6.750 mẫu từ và ký tự đứng riêng, cộng 400 họ tên.
- Mỗi ký tự có cả mẫu đứng riêng lẫn mẫu trong từ, viết bởi ít nhất 8 người và trong ít nhất 8 từ khác nhau.
- Phiếu PDF A4 có mã QR và ô định vị để cắt ảnh và gán nhãn tự động.
- Mở rộng lên **30 người viết**, mỗi phiếu gồm 300 từ, 37–38 ký tự đứng riêng và 20 họ tên. Tổng phân công là 10.725 mẫu.

**Tiến độ (19/11):**

- **19/30 phiếu, 7.600 ảnh**, đạt 95% ngân sách theo ký tự đích.
- **89/89 chữ hoa**, mỗi tổ hợp nguyên âm và dấu thanh có khoảng 100–130 mẫu.
- 204 mẫu gắn cờ chất lượng.

**Tồn đọng:**

- 11 phiếu chưa thu.
- Chưa có nhóm ít nhất 4 người viết ngoài train để đánh giá.
- Nhóm đối chứng `Ả Á Â Ú À` bị lẫn mẫu qua họ tên.
- Nhãn `LÀNGƯỜI` sai.

*Nguồn:* [261119 Kế hoạch bổ sung mẫu thật](<[261119] Kế hoạch bổ sung mẫu thật cho chữ viết tay và kết quả sơ bộ.md>).

### 3.4. Dữ liệu phụ đã thử

| Dữ liệu | Cách dùng | Kết quả |
| --- | --- | --- |
| MathWriting | Lọc 11.180 mẫu số và ký hiệu toán; gán 45 writer giả bằng phân cụm đặc trưng nét | Fine-tune SpiS-GAN 125k bước, vẫn chưa sinh được ký tự toán |
| Chữ in / đánh máy | Bổ sung cho 17 chữ hoa hiếm, tỉ lệ 1:1 | Không cứu được `Õ Ỹ Ũ Ĩ Ý Ễ Ỳ`; CER chữ thường tăng từ 29% lên 59% |

---

## 4. Hành trình thực nghiệm

```
15/10 ─ GĐ0: SpiS-GAN, CONSTANT, pipeline KIE ─ 09/11
        09/11 ─ GĐ1: VATr++ tiếng Việt, 0 → 250k ─ 18/11
                17/11 ─ GĐ2: chẩn đoán lỗi dấu ─ 18/11
                18/11 ─ GĐ3: thu PNL, VATr++ + PNL ─ 24/11
                18/11 ─ GĐ4: PartScribe ──────────────── 30/11 (release)
                                      25/11 ─ GĐ5: brainstorm NFD đa ngôn ngữ
```

> **Hình minh hoạ lỗi (sinh lại ngày 08/12/2026).** Các hình trong mục 4 và 7 được sinh lại bằng inference trên đúng checkpoint của từng giai đoạn. Writer lấy từ tập val (không dùng test), seed cố định. Chữ "OCR" dưới ảnh là kết quả của OCR nội bộ \[proxy\]: xanh là đọc đúng, đỏ là đọc sai. Script, ảnh gốc và lệnh tái tạo ở `artifacts/report_failure_examples_261208/README.md`.

### 4.1. GĐ0 (15/10–09/11): SpiS-GAN, CONSTANT và pipeline Handwriting4KIE

**SpiS-GAN:**

- Fine-tune trên VNOnDB + ViHTGen (109.597 ảnh train), đã mở rộng alphabet, thêm sampling theo nhóm, MathWriting và HAT2023.
- Sau 100k bước, mô hình sinh đúng số và chữ thường có dấu (`Nội`, `cuộc`).
- Qua 8 run (tới 362k bước), chữ hoa có dấu vẫn hỏng. Ở bước 137k, bộ nhận dạng R đọc đúng **0/60** ảnh IN HOA, CER 57,29% \[proxy\].
- Thí nghiệm overfit (IoU 0,173 → 0,909 trên tập nhỏ) cho thấy G đủ năng lực vẽ. Vậy nút thắt nằm ở dữ liệu và tín hiệu huấn luyện.
- R train cùng G và đọc sai ngay trên ảnh thật, nên không dạy được G.

![SpiS-GAN run 7 (362k bước, chỉ dữ liệu viết tay), 3 style val của benchmark lúc train, noise seed 123556. Chữ hoa có dấu hỏng ở cả 3 style (NGUYỄN → NGUYẶN, HUỲNH → HUỆNH); chữ thường đọc đúng. Hai style s1174 và s62368 rất khác nhau nhưng cho ảnh gần như giống hệt: style gần như không tác động. OCR = LocalOCR của PartScribe [proxy].](figures_261208/fig01_spis_upper_style.png)

![Thí nghiệm overfit chữ in (11/11): chỉ cập nhật G trên 300 ảnh tên người render bằng font, rồi sinh với style viết tay. Hàng "sau" sinh lại từ G đã lưu và vector style/noise cố định; hàng "trước" là ảnh lưu của lần chạy đó (checkpoint nguồn 140k không còn). Chữ hoa có dấu vẽ được nhưng mang dáng chữ in, mất style viết tay; chữ thường bị vỡ (CER chữ thường theo R: 29% → 59%).](figures_261208/fig02_spis_printed.png)

**CONSTANT:** style tốt, nhưng nội dung không nhất quán. Kết luận ngày 10/11: không dùng làm mô hình chính.

![CONSTANT, checkpoint công khai ViHTGen (một ảnh style, 64 px thu về 32 px). Cùng writer, cùng ảnh style, chỉ đổi seed 0/1/2: nội dung đổi theo seed (mẹ → nẹ, bé → bc, trường → trờng). Ảnh sinh còn chép cả dòng kẻ chấm của trang ViHTGen. Trên 183 từ đánh giá có ở cả 3 seed, 109 từ đúng ở seed này nhưng sai ở seed khác; chỉ 20 từ đúng ở cả 3 seed [proxy].](figures_261208/fig03_constant_seeds.png)

**Pipeline Handwriting4KIE:**

- Module A phát hiện vùng chữ; module B sinh chữ từ text cộng style; module C xóa chữ cũ bằng ViTEraser rồi đè chữ sinh vào bbox.
- Đã sinh **11 form × 1.000 mẫu** và tập `parsing_v1` gồm 100 cặp ảnh–HTML.
- Từ 18/11, ở các chữ đơn giản, mẫu sinh đủ dùng cho training. Đã lên kế hoạch tích hợp vào luồng synthetic hiện có của nhóm.

**Kết luận GĐ0:** biểu diễn ký tự rời cộng style toàn cục không đủ cho tiếng Việt. Cần mô hình có biểu diễn ký tự tốt hơn, nên chuyển sang VATr++.

### 4.2. GĐ1 (09–18/11): VATr++ tiếng Việt

| Bước | Thiết lập | Kết quả |
| --- | --- | --- |
| Khởi tạo | G pretrained tiếng Anh (Hugging Face), nạp khớp 234/234 tham số; D, OCR và W khởi tạo mới | Panel 48 mẫu: CER 50,74% \[proxy\] |
| OCR warmup | 20k bước trên 200.267 mẫu | CER val 16,19% (bỏ dấu: 12,88%) |
| Fine-tune GAN 0 → 100k | Batch 8, 15 support, OCR đóng băng, OCR weight 4, `rare_fraction` 0,3 | Panel 48: tốt nhất **7,35% ở bước 98.500**. Checkpoint cuối 100k: 16,91%. Trọng số của mốc 98.500 không được lưu \[proxy\] |
| Ablation A/B/C (100k → 110k) | Giảm nửa LR của G; giảm nửa OCR weight | Nhánh đối chứng A tốt nhất (CER 13,16% trên panel 600) |
| Nối tiếp 110k → 200k → 250k | Giữ baseline; thử pilot HAT tái tạo `Ễ` và pilot feature/pixel loss | Không pilot nào thắng đối chứng. Chốt checkpoint **176.500: CER 12,69%, exact 65,0%** trên panel 600 \[proxy\] |

![Benchmark VATr++ 0–100k](../VATr-pp/docs/training_report_100k/benchmark_curve.png)

![Cùng 15 ảnh style (writer val 43 và 35, seed 742), ba checkpoint. G tiếng Anh gốc nhận query Unifont có dấu nhưng không vẽ dấu (Tiếng → ting, rất → rat, Hà → Ha). Sau fine-tune 100k và ở checkpoint 176.500, chữ thường có dấu đọc đúng. OCR = OCR giám sát của VATr++ [proxy].](figures_261208/fig04_vatr_english_vs_vn.png)

**Vấn đề còn lại sau GĐ1:**

- `Ỹ Ắ Ễ Ỡ Ự` đứng riêng: **0/30**.
- Chất lượng dao động giữa các checkpoint.
- Gradient bị clip ở 100% số mốc log.
- Nghi lỗi layout style trong code gốc (`view` không hoán vị trục support/channel). Chưa sửa.

*Nguồn:* [261111 Trainning VATr++](<[261111] Trainning VATr++.md>), [261112 Kết quả 100k](<[261112] Báo cáo kết quả fine-tuning VATr++ tiếng Việt — 100.000 steps.md>), [261113 Cải tiến đánh giá](<[261113] Báo cáo cải tiến đánh giá và tiến độ triển khai sau fine-tuning 100k.md>), `VATr-pp/docs/261114_report_01_…200k.md`.

### 4.3. GĐ2 (17–18/11): lỗi dấu do độ phân giải glyph hay do kiến thức của G?

**Giả thuyết ban đầu:** glyph Unifont 16×16 quá thô, làm dấu dính nhau. Đã lên kế hoạch ablation glyph 128×128 cộng CNN encoder (`GlyphCNN`, 2×2 + đối chứng).

**Phân tích** (inference-only trên checkpoint 176.500; 140 cặp ký tự; 8 writer):

| Đặc trưng | AUROC dự báo lỗi |
| --- | ---: |
| Cosine bitmap 16×16 | 0,58 (nhóm chữ hoa: 0,44) |
| Cosine embedding | 0,63 |
| **Exposure** (số lần ký tự có trong transcript train) | **0,92** |

| Nhóm | Cosine bitmap TB | Đọc đúng trong từ | Exposure trung vị |
| --- | ---: | ---: | ---: |
| Chữ hoa | 0,928 | **49%** | 197 |
| Chữ thường | 0,926 | **90%** | 1.629 |

**Kết luận:**

1. **16×16 đã đủ thông tin.** 207/207 bitmap khác nhau. Upsample không thêm thông tin, rank ma trận glyph giữ nguyên ở 109.
2. **Lỗi có hướng.** Ký tự sai bị thay bằng anh em phổ biến hơn gấp khoảng 4 lần so với anh em hiếm hơn (Ò→Ô, É→Ê, Ẹ→E). Đây là dấu hiệu của prior tần suất, không phải của thiếu chi tiết đầu vào.
3. **D không nhận transcript,** nên không phạt việc vẽ È thành Ê. Chỉ OCR phạt, mà OCR cũng nhầm đúng các cặp này (recall `ễ` 55%).
4. Hiện tượng "dính nét" ở dấu chồng có thể do **ảnh đầu ra** chỉ cao 32 px (4 hàng feature), không phải do glyph đầu vào. Giả thuyết này chưa đo.

→ **Ưu tiên dữ liệu:** thu ảnh thật cho chữ hoa có dấu (GĐ3). Đồng thời thiết kế kiến trúc chia sẻ tri thức theo thành phần (GĐ4).

![Các cặp lỗi, writer 35](../artifacts/glyph_confusion_diagnosis/user_cited_pairs_writer35.png)

![Chữ hoa có dấu đứng riêng, 3 writer val, checkpoint 176.500 (và baseline 175.500). È thành Ê ở cả 3 writer, Ẹ mất chấm dưới, dấu trên Ỹ và Ỉ mất, Ễ và Ự không thành chữ (OCR đọc rỗng). Trong từ: VẼ → VÊ/VẾ, KỸ → KY. Đây là lỗi có hướng về anh em phổ biến hơn, như phân tích ở trên. OCR = OCR giám sát của VATr++ [proxy].](figures_261208/fig05_vatr_upper_diacritics.png)

*Nguồn:* [261117 Glyph 128 và CNN](<[261117] Glyph 128×128 và CNN glyph encoder cho VATr++ tiếng Việt.md>), [261118 Nguyên nhân sinh nhầm dấu](<[261118] Nguyên nhân G sinh nhầm dấu (È→Ê, Ẻ→Ế, Ễ dính nét) do resolution glyph hay do kiến thức của G.md>).

### 4.4. GĐ3 (18–24/11): can thiệp dữ liệu trên VATr++

| Can thiệp | Kết quả \[proxy\] |
| --- | --- |
| Thêm HAT2023 làm ảnh thật cho GAN (pilot 1.000 bước) | Kém hơn đối chứng: CER 14,39% so với 12,92%. `Ễ Ỡ Ắ Ự Ỹ` đứng riêng vẫn 0/30 |
| **Thêm PNL** (100k bước; 50% ảnh thật và 50% văn bản sinh lấy từ PNL) | IN HOA: CER **19,06% → 13,20%**, exact 51,6% → 75,5%. Nhóm I/Y có dấu: 13,8% → 65,0%. `É Ó Õ Ẽ Ẻ Í Ỉ Ứ`: 0% → 90–100% |
| Cái giá | Chữ thường kém đi: CER panel cũ 12,69% → 21,58%. `Ỗ Ỹ Ỏ` vẫn 0–5%. **115/144 từ** của benchmark IN HOA trùng với dữ liệu PNL; trên 29 từ không trùng, mức cải thiện nhỏ hơn nhiều |

![Component 176.500 trước và sau khi thêm PNL 100k bước; cùng writer, cùng seed. Chữ hoa sạch hơn rõ (TRẦN, HUỲNH), nhưng chữ thường kém đi ở writer 131 và 234 (rất → tấ, mả → ná, Việt → việ). Trên cả 30 writer val, số writer viết đúng [proxy, OCR phân biệt hoa/thường]: Tiếng 26 → 11, Việt 30 → 11, rất 28 → 15, HUỲNH 0 → 11, TRẦN 19 → 30; riêng NGUYỄN giảm 30 → 13.](figures_261208/fig06_vatr_pnl_tradeoff.png)

**Kết luận GĐ3:** ảnh viết tay thật nhắm đúng ký tự thiếu là can thiệp đầu tiên cải thiện rõ chữ hoa. Chữ in và HAT không làm được điều đó. Nhưng trộn dữ liệu lệch phân phối thì gây quên chữ thường.

*Nguồn:* `VATr-pp/docs/261124_report_01_So_sanh_VATr_pp_SpiS_GAN_va_ket_qua_bo_sung_du_lieu.md`.

### 4.5. GĐ4 (18–30/11): PartScribe, kiến trúc mới

**Câu hỏi nghiên cứu:**

> Nếu nội dung được biểu diễn bằng **thành phần dùng chung** (chữ gốc + dấu biến đổi + dấu thanh), mô hình có sinh đúng, theo đúng phong cách writer, những ký tự **chưa từng có ảnh khi train** hay không, mà không làm kém ký tự đã thấy?

**Kiến trúc:**

```
text ─► NFD tokens (≤3 token/ký tự) ─► Context encoder ─┬─► WidthHead (bố cục ngang, không cần nhãn độ rộng)
support (15 ảnh) ─► Style: g (toàn cục, SupCon + chống mang nội dung) + M (bộ nhớ patch) ─┤
noise ─► DiT 8 block (AdaLN-zero theo g; cross-attn nội dung có bias căn cột; cross-attn M) ─► VAE f=4 ─► ảnh
         Rectified flow, Euler 50 bước, CFG tách riêng cho nội dung và style
```

**Protocol giữ lại v1** (khóa bằng SHA-256, chốt trước khi viết code mô hình): mọi ảnh và transcript chứa ký tự dưới đây bị loại khỏi train, kể cả dạng hoa. Mọi thành phần của chúng vẫn còn trong train qua ký tự khác.

| Nhóm | Ký tự | Ý nghĩa |
| --- | --- | --- |
| C1 | `è é ẻ ẹ ỷ` | Dấu thanh đã thấy, thân chữ mới |
| C2 | `ễ ỡ ử` | Cặp dấu chồng đã thấy ở thân khác |
| C3 | `ẳ` | Cặp dấu chồng chưa từng thấy |

**Metric `pair_ok`:** đọc đúng ký tự trên bản sinh có dấu, **và** không đọc ra ký tự đó trên bản sinh không dấu của cùng từ. Metric này được thiết kế vì OCR CRNN tự điền dấu từ ngữ cảnh: xóa chấm dưới trên ảnh thật mà OCR vẫn đọc ra `ẹ` ở 19/32 ảnh.

![Ảnh thật trong tập val chứa ẹ (8 ảnh đầu theo chỉ số, không chọn lọc), xóa dải 6 px dưới cùng như scripts/check_evaluator.py. CRNN vẫn đọc ra ẹ ở 19/32 ảnh; LocalOCR giảm còn 12/32 nhưng chưa về 0, nên vẫn cần pair_ok. Ở hàng 2–3, đỏ nghĩa là OCR vẫn đọc ra ẹ dù chấm đã bị xóa. Ảnh thứ hai còn sót chấm vì chấm nằm cao hơn dải xóa.](figures_261208/fig07_ocr_fill_in.png)

**Diễn biến chính:**

| Ngày | Sự kiện | Kết quả |
| --- | --- | --- |
| 18/11 | Stage 1: part tokenizer học không nhãn (slot attention + FSQ) | **NO-GO.** Probe trên ký tự giữ lại: slots 0,260, global 0,416, pixel 0,369. Chuyển sang token NFD và ghi đây là kết quả null |
| 18–19/11 | Sampler đuôi dài giống VATr++; LocalOCR; `pair_ok` | 100k: C1+C2 nfd 0,787 so với char 0,000 |
| 19–21/11 | v2: ghép nhiều từ trên cùng dòng kẻ; HAT làm đích chỉ có nội dung → 300k | Đã sửa vạch xám ở mép phải ảnh (FID 19,6 → 16,1) |
| 21/11 | v3: thêm PNL (15% slot) → **chốt nfd v3 350k** | Chữ hoa: HWD 0,828 → 0,685 |
| 26/11 | Cổng visual archetype (glyph CNN cùng backbone, khai báo trước) | **G1:** nfd − glyph +0,171 \[0,107..0,248\] |
| 27/11 | Train lại VATr++ theo protocol v1 | **S+:** `pair_ok` VATr++ 0,07 so với nfd 0,74 |
| 28/11 | Protocol v2 (bộ giữ lại khác: `òỏõọĩ` / `ẫởừ` / `ặ`) | **V+:** nfd − glyph +0,10, CI > 0 ở 3/3 seed |
| 28/11 | **Mở tập test một lần** | **T1–T5 đều đạt** (mục 5.3) |
| 30/11 | Gói release VATr++ 100k (có PNL) và PartScribe v3 350k | Inference độc lập, khớp từng pixel với code gốc |

![Stage 1 (18/11): slot tokenizer học không nhãn (runs/tok_slots_strict), trên glyph của 4 font thuộc tập test font. Mỗi ký tự: ảnh gốc và bản tô màu theo slot. Slot không bám ổn định vào một thành phần: dấu, dấu thanh và thân chữ đổi slot giữa các font, có font gần như cả ký tự nằm trong một slot. Vì vậy không dùng được làm token thành phần (NO-GO).](figures_261208/fig08_stage1_slots.png)

![Protocol v1: ẹ ẻ ỷ (C1), ễ ỡ ử (C2), ẳ (C3) không có trong ảnh train. Writer val 43 và 63; PartScribe 100k bước (EMA, seed 0); VATr++ train lại theo protocol 100k bước. VATr++ và PartScribe-char thay bằng ký tự anh em đã thấy (mẹ → me, tiễn → tiền, sửa → sữa/soài); glyph và nfd viết được phần lớn. OCR = LocalOCR [proxy], chấm chung cho cả hai mô hình.](figures_261208/fig09_heldout_chars.png)

![Trước bản sửa 19–21/11: cột latent ngoài độ rộng dự đoán bằng 0, và decoder VAE vẽ một vạch xám mờ dọc ở vài cột cuối (median khoảng 20/255). Hàng 2–3 phóng to 20 cột cuối, tăng tương phản ×3, trước và sau clean_right_edge. Sinh lại bằng nfd 100k: cùng latent, chỉ khác bước hậu xử lý.](figures_261208/fig10_edge_stripe.png)

![v2a (110k): khi ghép cụm nhiều từ để train, mỗi từ được chuẩn hóa chiều cao riêng. Kết quả là khi sinh, từ sau lệch dòng và to hơn từ trước (người dân, con đường). v3 350k ghép trên cùng dòng kẻ. Writer val 43/35/63, seed 0.](figures_261208/fig11_multiword_v2a.png)

*Nguồn:* `PartScribe/README.md`, `PartScribe/HANDOFF.md`, `PartScribe/docs/261122_report_01_…`, `PartScribe/docs/261126_plan_01_…` §5.4–5.11.

### 4.6. GĐ5 (25/11): brainstorm sinh chữ đa ngôn ngữ Latin qua NFD

**Ý tưởng:** học từ một vài ngôn ngữ nguồn, rồi ghép thành phần NFD để sinh ngôn ngữ đích không có dữ liệu.

**Phân tích độ phủ:**

- Chỉ dữ liệu Việt thì **không đủ**: mọi dấu trong dữ liệu Việt đều nằm trên nguyên âm, và 7 dấu của châu Âu không có trong tiếng Việt.
- Với nguồn Việt + Anh + Pháp + Đức, **phủ đủ** Tây Ban Nha, Bồ Đào Nha, Ý; phủ Thổ Nhĩ Kỳ trừ `ı İ`.
- Séc và Ba Lan cần dấu mới (caron, ogonek).

**Trạng thái:** chưa chạy thí nghiệm, mới có một lượt sinh thử định tính trên khoảng 25 câu. Rủi ro chính là cách đánh giá ngôn ngữ không có HTR, và chứng minh chữ sinh có ích hơn font viết tay.

![Sinh thử đa ngôn ngữ (định tính)](../artifacts/partscribe_multilingual/overview_exact.png)

*Nguồn:* [261125 Sinh chữ viết tay đa ngôn ngữ Latin](<[261125] Sinh chữ viết tay cho nhiều ngôn ngữ Latin từ dữ liệu của một vài ngôn ngữ, nhờ phân rã NFD.md>).

---

## 5. Kết quả tổng hợp

### 5.1. Ba mô hình đã đi sâu

| | SpiS-GAN | VATr++ | PartScribe (nfd v3 350k) |
| --- | --- | --- | --- |
| Biểu diễn ký tự | One-hot | Glyph Unifont → Linear | Token NFD (thành phần) |
| Sinh ảnh | GAN | GAN + Transformer | Rectified flow DiT trên latent VAE |
| Chữ thường đã thấy | Được | Tốt (CER 1,18–1,74% \[độc lập\]) | Tốt (CER 2,77% \[độc lập\]) |
| Giống ảnh thật / writer (FID / HWD) | Chưa đo | 38,5 / 1,61 | **16,5 / 0,87** |
| Chữ hoa có dấu | Hỏng (0/60) | Có PNL: CER IN HOA 13,2% \[proxy\], chữ thường kém đi | Writer PNL chưa thấy: CER 6,8%, HWD 0,685 |
| Ký tự chưa có ảnh khi train | Không | Không (`pair_ok` ≈ 0,07–0,08) | **Có (`pair_ok` 0,67–0,82)** |
| Tốc độ (14 từ, GPU) | — | 0,10 s | 1,31 s (chậm hơn khoảng 13 lần) |

### 5.2. Metric chuẩn trên ký tự đã thấy (val, 30 writer, 2.847 từ, cùng 15 ảnh support)

| Mô hình | FID ↓ | HWD ↓ | CER ↓ \[độc lập\] | Đúng cả từ |
| --- | ---: | ---: | ---: | ---: |
| VATr++ VN 175,5k | 38,13 | 1,713 | 1,74% | 94,6% |
| VATr++ VN 250k | 38,46 | 1,613 | **1,18%** | **96,4%** |
| PartScribe char v2 300k | 16,25 | 0,871 | 2,80% | 92,8% |
| **PartScribe nfd v3 350k** | 16,47 | **0,866** | 2,77% | 92,3% |
| *Ảnh thật* | *11,9* | | *8,80%* | *79,0%* |

- So với VATr++, PartScribe **giống ảnh thật và giống writer hơn nhiều**: FID giảm khoảng 58%, HWD giảm khoảng 46%.
- CER của VATr++ thấp hơn, nhưng còn thấp hơn cả ảnh thật: chữ "sạch quá mức".
- nfd ngang char trên ký tự đã thấy, tức khả năng tổ hợp không phải trả giá.

### 5.3. Ký tự giữ lại: tập test mở một lần (28/11)

Tiêu chí được khai báo trước khi mở test; sau khi xem số không đổi gì. Chỉ số là `pair_ok` C1+C2, trọng số raw, 3 sampling seed, CI bootstrap theo writer. Protocol v1 có 333 vị trí giữ lại trên 62 writer; protocol v2 có 1.363 vị trí trên 68 writer.

| # | Claim | Kết quả | Đạt |
| --- | --- | --- | --- |
| T1 | nfd > glyph CNN (cùng backbone, v1) | Training seed 0: 0,674 so với 0,535 (+0,13..+0,15). Training seed 1: 0,701 so với 0,512 (+0,15..+0,22). Mọi CI > 0 | ✅ |
| T2 | nfd > VATr++ (train lại theo protocol) | 0,083 so với khoảng 0,67: +0,57..+0,61, mọi CI > 0 | ✅ |
| T3 | Tổng quát sang bộ giữ lại khác (v2) | nfd − glyph +0,10..+0,16, mọi CI > 0 | ✅ |
| T4 | Ảnh sinh dạy được OCR đọc ký tự chưa thấy | Độ đúng trên ảnh test thật: nfd 0,485, font 0,008, glyph 0,468, VATr++ 0,080, ảnh thật (oracle) 0,751 | ✅ |
| T5 | Embedding theo ký tự không viết được | char 0,002 | ✅ |

- **Chỉ là xu hướng, chưa claim:**
  - token NFD tách rời so với cộng gộp: +0,04..+0,08, 2/3 CI chứa 0;
  - module căn chỉnh 2D theo thành phần (align2d): +0,06, 1/3 CI chứa 0.
- **Tham chiếu ngoài:** checkpoint công khai của CONSTANT đã thấy các ký tự giữ lại khi train mà vẫn chỉ đạt `pair_ok` 0,47.

![So sánh định tính](../PartScribe/paper/astar/figures/qual_v1.png)

### 5.4. Ứng dụng: ảnh sinh làm dữ liệu train OCR (RQ5)

Train CRNN trên ảnh thật đã loại ký tự giữ lại, cộng ảnh sinh hoặc ảnh font, rồi đo trên ảnh thật.

- nfd 0,51 (val) và 0,485 (test). Font gần 0. Oracle (có ảnh thật) 0,77.
- **Cái giá:** CER trên từ đã thấy tăng khoảng 1,3–1,8 điểm %. Fine-tune OCR chỉ trên ảnh thật giảm được một phần, còn +1,1 điểm.
- nfd và glyph khác nhau không ổn định ở downstream, nên chỉ claim "ảnh sinh theo thành phần dạy được OCR, còn font thì không".

![Downstream OCR](../PartScribe/paper/astar/figures/downstream.png)

### 5.5. Hình so sánh hai mô hình trong gói release (16 style)

![VATr++ và PartScribe trên họ tên](../release/vatrpp_partscribe_best_261130/examples/compare_name.png)

---

## 6. Phát hiện và bài học

1. **Exposure quan trọng hơn biểu diễn.** Ký tự sai khi ít được thấy, không phải khi glyph khó phân biệt. Tăng độ phân giải glyph hay đổi encoder không thể thay cho dữ liệu.
2. **Muốn tổng quát hóa zero-shot thì phải có cấu trúc tường minh.** Glyph ảnh (VATr++, GlyphCNN) chỉ cho thiên kiến hình học ngầm. Token NFD tường minh hơn hẳn: +0,13..+0,22 trên test. Thành phần học không nhãn (Stage 1) thì thất bại.
3. **Bộ chấm OCR có thể "nói dối" về dấu.** OCR tự điền dấu từ ngữ cảnh, nên CER/exact đánh giá quá cao độ đúng dấu. Cần metric cặp đối chứng (`pair_ok`), LocalOCR và cuối cùng là người chấm. Độ đồng thuận giữa Claude và `pair_ok` chỉ đạt κ = 0,17.
4. **Loại dữ liệu bổ sung quyết định kết quả.** Ảnh viết tay thật nhắm đúng ký tự thiếu thì có hiệu quả. Chữ in, HAT không có writer, hay chỉ sampling lại đều không có tác dụng.
5. **Lệch phân phối gây quên.** PNL làm VATr++ quên chữ thường. PartScribe giới hạn PNL ở 15% slot nên không gặp vấn đề này.
6. **Quy trình.** Khai báo trước tiêu chí và mở test một lần giúp kết quả đứng vững. Ngoài ra, cần lưu đủ checkpoint: đã mất trọng số VATr++ 98,5k và PartScribe v2 175k/200k. Job dài phải chạy độc lập với phiên làm việc.
7. **32 px là trần chung** của mọi mô hình với dữ liệu hiện có. Muốn lên 64 px thì phải render lại VNOnDB từ InkML.

---

## 7. Hạn chế và rủi ro còn mở

| Hạn chế | Ảnh hưởng | Cách xử lý dự kiến |
| --- | --- | --- |
| Chưa có người chấm thật | Reviewer sẽ nghi ngờ đánh giá. Đây là phản biện nguy hiểm nhất | Bộ chấm mù 549 ảnh đã sẵn (`PartScribe/runs/annot/kit_v1/`), cần ít nhất 1–3 người chấm |
| Chỉ đánh giá đầy đủ trên tiếng Việt; IAM tạm dừng | Reviewer hạng A/A* sẽ hỏi về khả năng tổng quát hóa | Chạy IAM, hoặc thêm một ngôn ngữ có dấu |
| Chữ hoa giữ lại chưa đo; chấm dưới `ẹ` hay mất; style chữ hoa ít đa dạng | Claim mới giới hạn ở chữ thường | Thêm protocol giữ lại cho chữ hoa (dữ liệu PNL) |
| Ảnh 32 px | Dấu chồng dễ dính; nhu cầu hiển thị lớn phải upscale | Render lại VNOnDB ở 64 px |
| CONSTANT chưa train lại theo protocol | So sánh với công trình tiếng Việt gần nhất chưa công bằng | Viết converter và train lại (nhiều ngày GPU) |
| Benchmark IN HOA của VATr++ trùng 115/144 từ với PNL | Mức cải thiện của VATr++ + PNL bị thổi phồng | Benchmark mới gồm từ không có trong PNL |
| PNL: 11/30 phiếu chưa thu, chưa có writer đánh giá ngoài train | Dữ liệu chưa đủ để công bố | Thu nốt; sinh 4 phiếu đánh giá riêng |
| GPU H200 dùng chung, đĩa gần đầy | Ràng buộc mọi kế hoạch | PartScribe: 100k bước khoảng 5–7 giờ, 300k khoảng 1 ngày. VATr++: 50k bước khoảng 4–6 giờ. Train lại VATr++ theo protocol khoảng 1 ngày |

![Chấm dưới ẹ ở PartScribe nfd v3 350k (mô hình chốt), 12 writer val × 6 từ, seed 0. Theo LocalOCR [proxy], 10/72 ảnh không đọc ra ẹ (bản nfd 100k: 20/72), tập trung ở lẹ và kẹo. Chấm thường chỉ là một vạch ngắn, vị trí lệch.](figures_261208/fig12_dot_below_v3.png)

![Tên riêng có chữ hoa đầu từ ở PartScribe nfd v3 350k, 8 writer val, seed 0. Quyền ra gần như cùng một kiểu nét đậm cho mọi writer; con đường thì theo style rõ hơn.](figures_261208/fig13_names_same_style.png)

---

## 8. Sản phẩm bàn giao

| Hạng mục | Vị trí | Ghi chú |
| --- | --- | --- |
| Gói inference (2 mô hình, 16 style mẫu, selftest) | `release/vatrpp_partscribe_best_261130/` (README, INTEGRATION) | Không cần repo gốc. SHA-256 cho mọi file |
| Code VATr++ tiếng Việt | `VATr-pp/` (REPRODUCE.md, WEIGHTS.md, `docs/README.md`) | Trainer, benchmark, chẩn đoán, phiếu thu |
| Code PartScribe | `PartScribe/` (README, GOAL, HANDOFF, lessons) | 31 unit test; protocol v1/v2 khóa SHA-256 |
| Paper | `PartScribe/paper/astar/main.tex` (bản nháp 5 trang, tiếng Anh, đã có kết quả test); `PartScribe/paper/PartScribe_technical_report.pdf` | Còn thiếu danh sách tác giả, người chấm và phần chữ hoa |
| Dữ liệu PNL | `handwriting_word_v1.0`: 7.600 ảnh, 19 writer; phiếu và phân công ở `VATr-pp/docs/261118_phieu_thu_mau_20_nguoi_viet/` | Chưa phát hành công khai |
| Report gốc | `note_ban_giao/`, `VATr-pp/docs/`, `PartScribe/docs/` | Xem Phụ lục C |

---

## 9. Đầu vào cho đề xuất hướng nghiên cứu (chưa chọn)

| | A. Hoàn thiện PartScribe → paper "compositional HTG" | B. Sinh chữ viết tay đa ngôn ngữ Latin qua NFD | C. Sinh dữ liệu cho OCR/KIE (ứng dụng) |
| --- | --- | --- | --- |
| Câu hỏi | Biểu diễn thành phần tường minh có cho phép sinh ký tự/tổ hợp chưa thấy, theo style writer, tốt hơn glyph và atomic không? | Học từ vài ngôn ngữ nguồn có sinh được ngôn ngữ đích chưa thấy không? Phép ghép đi xa tới đâu (T0–T5)? | Ảnh sinh có cải thiện OCR/KIE thật trên form tiếng Việt hơn font và hơn dữ liệu hiện có không? |
| Bằng chứng đã có | **Mạnh:** test T1–T5 đạt; protocol v1 và v2; 2 training seed; so với VATr++ cùng protocol | **Yếu:** phân tích độ phủ; sinh thử định tính khoảng 25 câu | **Trung bình:** RQ5 (0,485 so với font 0,008 trên test); pipeline 11 form × 1k; gói release |
| Còn thiếu | Người chấm thật; chữ hoa giữ lại; IAM hoặc ngôn ngữ thứ hai; CONSTANT theo protocol; module C3 (pilot chữ thường mới ra P0) | Toàn bộ thí nghiệm; dữ liệu RIMES/CVL; VNOnDB 64 px; HTR đa ngôn ngữ; bộ test thu mới | Đo end-to-end trên KIE thật; mức dòng/đoạn; 64 px; giảm cái giá CER +1,3 điểm trên từ đã thấy |
| Ước lượng | 3–6 tuần; vài ngày GPU (IAM, seed thêm, CONSTANT) \* | 3,5–4,5 tháng; 3–5 tuần GPU (theo plan 261125) | 4–8 tuần, tùy nguồn dữ liệu KIE có nhãn \* |
| Venue phù hợp (cần tra lại hạn nộp) | ICME 2027 (nộp 30/12/2026), IJCNN 2027 (31/01/2027), ICDAR 2027 | ICDAR main track hoặc WACV; mở rộng sang IJDAR / Pattern Recognition | Track ứng dụng hoặc báo cáo nội bộ |
| Rủi ro chính | Tính mới so với InkSpire, CONSTANT, GC-DDPM và font theo thành phần; "NFD là hiển nhiên" | Đánh giá ngôn ngữ không có HTR; chữ sinh không hơn font viết tay | 32 px và mức từ chưa khớp form thật; lợi ích có thể chỉ ở ký tự hiếm |

\* Ước lượng sơ bộ của người lập báo cáo, chưa có plan chi tiết.

**Việc chung cho cả ba hướng:**

- render lại VNOnDB ở 64 px;
- thu nốt 11 phiếu PNL và 4 phiếu đánh giá;
- có ít nhất một người chấm thật để kiểm chứng `pair_ok`.

---

## Phụ lục A. Thuật ngữ

| Thuật ngữ | Nghĩa |
| --- | --- |
| HTG | Handwritten Text Generation, sinh ảnh chữ viết tay |
| Support / style reference | 15 ảnh của người viết, dùng làm mẫu phong cách |
| Visual archetype | Ảnh glyph chuẩn (Unifont) dùng làm biểu diễn ký tự, theo VATr |
| NFD | Phân rã Unicode: `ễ` → `e` + dấu mũ + dấu ngã |
| `nfd` / `char` / `glyph` / `nfd_sum` | Các biến thể biểu diễn nội dung của PartScribe: token thành phần / một embedding mỗi ký tự / CNN trên ảnh glyph / thành phần cộng gộp thành một token |
| Exposure | Số lần ký tự xuất hiện trong transcript train |
| C1, C2, C3 | Nhóm ký tự giữ lại theo độ khó tổ hợp (mục 4.5) |
| `pair_ok` | Đọc đúng ký tự ở bản có dấu và không đọc ra nó ở bản không dấu của cùng từ |
| LocalOCR | OCR có vùng nhìn hẹp (29 px), giảm việc đoán dấu từ ngữ cảnh |
| FID / HWD | Khoảng cách phân phối với ảnh thật / khoảng cách đặc trưng chữ viết tay với chính writer đó (càng thấp càng giống) |
| CER / exact | Tỉ lệ lỗi ký tự / tỉ lệ từ đúng hoàn toàn |
| Raw / EMA | Trọng số thô / trọng số trung bình trượt |
| PNL | Bộ dữ liệu tự thu bằng phiếu (`handwriting_word_v1.0`) |
| G1, S+, V+, P0, R± | Kết luận của các cổng quyết định khai báo trước trong `PartScribe/docs/261126_plan_01` |

## Phụ lục B. Số liệu chi tiết

- Bảng 178 ký tự theo nguồn: [261118 Thống kê](<[261118] Thống kê bộ dữ liệu chữ viết tay và kế hoạch bổ sung mẫu thật.md>).
- Danh sách 64 ký tự đích và quota thu: [261119](<[261119] Kế hoạch bổ sung mẫu thật cho chữ viết tay và kết quả sơ bộ.md>).
- Benchmark VATr++ theo mốc: `VATr-pp/docs/training_report_100k/benchmark_metrics.csv`, `VATr-pp/docs/report_200k_assets/benchmark_150k_200k.csv`.
- `pair_ok` PartScribe theo mốc: `PartScribe/docs/261122_report_01_…` §5.1. Số liệu chốt: `PartScribe/docs/final_v3_350k.json`.
- Kết quả test: `PartScribe/docs/261126_plan_01_…` §5.11, `PartScribe/runs/eval/test_v1/`, `test_v2/`.

## Phụ lục C. Truy vết nguồn

| Mục | Nguồn |
| --- | --- |
| 1 | Notion 15/10–30/10, [261109 VATr và VATr++](<[261109] VATr và VATr++.md>) |
| 2 | 261109; [261118 Plan kiến trúc mới](<[261118] Plan Kiến trúc mới cho HTG, biểu diễn thành phần nét và trộn style hai tầng.md>); `PartScribe/docs/261118_report_04_…`; `VATr-pp/docs/Khảo sát sinh chữ viết tay cho ngôn ngữ dùng chữ Latin.md`; `PartScribe/docs/261126_plan_02_…` §4 |
| 3 | 261111 Xử lý dữ liệu; 261118 Thống kê; 261119 Kế hoạch bổ sung; Notion 20/10, 05/11 |
| 4.1 | Notion 15/10–10/11; `VATr-pp/docs/261124_report_01_…` §1–2; [261118 Đánh giá ứng dụng](<[261118] Đánh giá ứng dụng pp mới vào sinh chữ viết tay.md>) |
| 4.2 | 261111 Trainning; 261112 (hai note); 261113; `VATr-pp/docs/261114_report_01_…` |
| 4.3 | 261117; 261118 Nguyên nhân sinh nhầm dấu |
| 4.4 | `VATr-pp/docs/261124_report_01_…` §3 |
| 4.5, 5 | `PartScribe/README.md`, `HANDOFF.md`, `GOAL.md`; `PartScribe/docs/261122_report_01_…`, `261126_plan_01_…`, `261126_plan_02_…`; `release/vatrpp_partscribe_best_261130/README.md` |
| 4.6 | 261125 NFD đa ngôn ngữ |
| Hình minh hoạ lỗi (mục 4, 7) | `artifacts/report_failure_examples_261208/README.md`: script sinh lại, ảnh gốc, `meta.json` (checkpoint, writer, seed, OCR) |
