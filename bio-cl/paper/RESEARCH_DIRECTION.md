# Định hướng paper đột phá: mô hình trả lời bằng niềm tin, không bằng nguồn

Ngày 16/12/2026. Số liệu trong tài liệu này tái lập bằng `PYTHONPATH=code python code/deep_analysis.py` (ghi ra `results/DEEP_ANALYSIS.md`), cùng `results/VERSION_CONTROLS.md` và `results/NEGATIVE_CONTROLS.md`. Mọi phân tích ở đây là **post hoc và exploratory**: chúng là căn cứ để thiết kế nghiên cứu tiếp, chưa phải kết quả để công bố.

## 1. Kết luận ngắn

Bài ACL hiện tại là một nghiên cứu y khoa chắc chắn, nhưng chưa phải đột phá: hiện tượng gắn với một benchmark do GPT sinh, còn phương pháp là một biến thể của contrastive decoding.

Các phân tích sâu cho thấy một luận điểm rộng hơn nhiều, có thể làm thành paper lớn:

> **Khi được hỏi "nguồn X (phiên bản năm Y) nói gì", LLM trả lời bằng điều chúng tin là đúng hiện nay. Chúng chấp nhận evidence mới hơn niềm tin của mình nhưng kháng cự evidence cũ hơn, và gần như không dùng ngày tháng để xác định phạm vi câu trả lời, dù chúng suy ra được độ mới của văn bản từ nội dung.**

Luận điểm này có hai mặt, và cả hai đều quan trọng ngoài y khoa:
- **Lỗi quy gán (attribution).** RAG trích một nguồn cũ nhưng trả lời bằng nội dung mới. Các tác vụ kiểm toán, pháp lý "as of", tài liệu phần mềm theo phiên bản, hay khoa học bị thay thế đều chịu ảnh hưởng.
- **Benchmark "cập nhật tri thức" đánh giá quá cao việc dùng evidence.** Mô hình chọn đúng khuyến nghị mới ngay cả với guideline phát hành sau training cutoff, tức là chọn đúng mà không thể biết. Điểm "current accuracy" vì vậy lẫn niềm tin và độ hợp lý với việc dùng evidence thật.

Khuyến nghị: **giữ bài ACL** trong phạm vi y khoa, nộp ngày 4/1. Trong khoảng 5 tháng tiếp theo, xây **paper lớn** đa lĩnh vực, có cơ chế, có phương pháp huấn luyện và có testbed đối xứng, nhắm NeurIPS 2027 hoặc EMNLP 2027.

## 2. Bằng chứng hiện có (7 mô hình, component test, 544 cặp)

| # | Phát hiện | Số liệu | Độ chắc |
|---|---|---|---|
| F1 | Lặp đáp án mới cho cả hai năm (có cả hai phiên bản trong context) | New/New 59,9–66,5%; trả lời đúng cả cặp chỉ 4,0–17,3% | Chắc (đã có trong bài) |
| F2 | Ngày tháng gần như không được dùng | Đảo nhãn năm: −4,0 / −0,5 / −0,5 điểm; hệ số "tín hiệu năm" trong hồi quy logistic từ −0,09 đến −0,01 (3 mô hình, 2 họ) | Chắc, nhưng mới có 3 mô hình, 2 dùng FP8 |
| F3 | Ngay cả khi **chỉ** có evidence cũ, vẫn trả lời bằng khuyến nghị mới | 48–51% câu lịch sử (routing) | Chắc |
| F4 | Niềm tin closed-book dự đoán override | AUC 0,77–0,83 | Chắc (tương quan) |
| F5 | Niềm tin ưu tiên khuyến nghị mới **cả với guideline sau cutoff** | Closed-book chọn mới 69–84% ở nhóm năm 2025; options-only 66–76%, không giảm sau cutoff | Chắc về con số; diễn giải còn mở |
| F6 | Mô hình **suy được độ mới từ nội dung** | Đoán đúng văn bản nào mới hơn: 68–73% trên phương án GPT viết, 65–68% trên **đoạn guideline thật đã che năm**, và 78% cho revision năm 2025 (Qwen3-8B) | Khá chắc (2 mô hình Qwen); probe bị thiên lệch vị trí rất mạnh, đã khử bằng cách lấy trung bình hai thứ tự |
| F7 | **Bất đối xứng theo hướng thời gian** | Evidence mâu thuẫn với niềm tin: theo evidence mới 65–91%, theo evidence cũ 42–52% (answerable); gap +23 đến +41 điểm; sau khi khớp độ mạnh niềm tin vẫn còn +8 đến +23 điểm, cùng dấu ở 7/7 mô hình | **Gợi ý mạnh nhưng bị confound**: vignette do GPT viết cho đáp án mới |
| F8 | Tương phản với **đúng** phiên bản kia là cần thiết | Thay bằng guideline không liên quan: ngang CAD; RCD hơn +11,2 / +15,1 / +12,2 điểm | Chắc (3 mô hình) |
| F9 | Chỉnh trọng số đã chạm trần | Trừ thêm prior closed-book: dev chọn b = 0 ở 5/7 mô hình; query contrast thắng 4/7; AdaCAD ≈ routing; oracle route/RCD chỉ hơn 1–5 điểm | Chắc |
| F10 | Dự đoán lý thuyết "RCD triệt tiêu evidence chung" | Lợi ích theo tertile trùng lặp: 11,2 → 11,8 → 12,7 điểm, 5/7 mô hình | **Không được ủng hộ rõ** (có thể do đo trùng lặp quá thô) |

**Điều chưa giải thích được:** probe đoán độ mới chỉ dự đoán override ở mức yếu (AUC 0,59–0,64), trong khi niềm tin closed-book dự đoán mạnh hơn hẳn. Như vậy "progress prior" chỉ là một thành phần của niềm tin. Phần còn lại có thể là văn phong đáp án đúng do GPT viết, độ quen thuộc trong dữ liệu huấn luyện, hoặc vignette viết cho đáp án mới. Paper lớn phải tách được các nguồn này.

## 3. Luận điểm trung tâm và vì sao nó mới

**Belief-dominated attribution.** Có ba năng lực vốn hay bị gộp làm một:
1. *Cập nhật tri thức*: dùng evidence mới hơn niềm tin.
2. *Trung thành với context*: dùng evidence được cung cấp.
3. *Quy gán theo phạm vi nguồn (source-scoped attribution)*: trả lời điều một nguồn cụ thể nói, kể cả khi nguồn đó trái với niềm tin.

Dữ liệu của mình cho thấy năng lực 3 hỏng một cách có hệ thống, trong khi 1 và 2 trông có vẻ ổn. Lý do là các benchmark của 1 và 2 hầu như luôn có evidence trùng hướng với niềm tin "tiến bộ".

**Đặt cạnh tài liệu hiện có:**
- **Xie et al. (ICLR 2024)**: mô hình rất dễ tiếp nhận context mạch lạc, kể cả khi trái với trí nhớ. → Mình đưa ra giả thuyết điều này chỉ đúng *theo một chiều*: evidence cũ hơn niềm tin bị kháng cự (F7). Nếu xác nhận được trên testbed đối xứng, đây là một phát hiện trái với kết luận phổ biến.
- **Oh et al. (2026)**: ngày thu thập làm *đổi hướng* câu trả lời trong temporal QA trên Wikipedia. → Ngược với F2. Giả thuyết hòa giải là **cạnh tranh tín hiệu**: ngày chỉ có tác dụng khi nội dung không mang tín hiệu độ mới. Đây là một dự đoán định lượng, kiểm chứng được. **Phải đọc full text Oh et al. trước tiên.**
- **Prior et al. (2026)**: recency bias trong luật. → Cùng họ hiện tượng; mình bổ sung cơ chế (niềm tin, bất đối xứng, ngày bị bỏ qua) và phần đo đa lĩnh vực.
- **ChronoEvo, TempoMed, MedKIT**: đo việc "chấp nhận cập nhật". → F5 cho thấy loại đo này lẫn niềm tin và độ hợp lý; câu hỏi lịch sử ghép cặp là đối chứng cần thiết.

## 4. Một paper đột phá phải vượt qua những ngưỡng nào

1. **Tính tổng quát:** ít nhất 3 lĩnh vực ngoài y khoa (luật, phần mềm, khoa học hoặc chính sách) và ít nhất 10 mô hình, gồm cả mô hình frontier qua API.
2. **Thiết kế đối xứng:** câu hỏi và vignette trung lập với cả hai phiên bản, để F7 không còn bị confound bởi cách sinh câu hỏi.
3. **Kiểm định nhân quả:**
   - đảo ngày (đã có);
   - **đảo nội dung theo thời gian**: revision "thoái lui", trong đó bản mới quay về thực hành cũ;
   - **thao túng niềm tin**: fine-tune nhẹ hoặc few-shot để lật niềm tin, rồi đo bất đối xứng có lật theo không.
4. **Cơ chế:** chứng minh ngày được *biểu diễn* nhưng không được *dùng*, bằng linear probe và activation patching trên token năm. Với OLMo (dữ liệu huấn luyện mở), liên hệ override với **tần suất xuất hiện của từng phiên bản trong dữ liệu pretraining**. Đây là phép kiểm trực tiếp cho giả thuyết "quen thuộc", mà ít nhóm làm được.
5. **Phương pháp có cơ sở:** sửa được lỗi mà không làm giảm câu hiện hành và câu có khuyến nghị không đổi, và tổng quát sang lĩnh vực chưa thấy khi huấn luyện.
6. **Tài nguyên tái sử dụng được:** testbed ghép cặp đa lĩnh vực.

## 5. Chương trình nghiên cứu (5 work package)

### WP1. Testbed đối xứng, đa lĩnh vực ("as-of" attribution)
- Mỗi item gồm: hai phiên bản văn bản *thật* của cùng một nguồn; câu hỏi hiện hành và câu hỏi lịch sử ghép cặp; vignette trung lập (kiểm bằng cách hỏi closed-book trên câu hỏi trung lập: không được ưu tiên phiên bản nào quá mức).
- Các tập con: post-cutoff; revision thoái lui; khuyến nghị không đổi (đối chứng); đảo ngày; nhãn "Version X/Y" không có năm.
- Nguồn dữ liệu đề xuất:
  - *y khoa*: các chuỗi guideline TempoMed, nhưng viết lại câu hỏi trung lập;
  - *luật*: các lần sửa đổi điều luật hoặc quy định có lịch sử phiên bản công khai;
  - *phần mềm*: changelog và tài liệu API theo phiên bản (thay đổi hành vi hoặc deprecation);
  - *khoa học hoặc chính sách*: báo cáo định kỳ có số liệu thay đổi giữa các kỳ.
- Câu hỏi quyết định: **F7 có còn trên dữ liệu đối xứng không?** Nếu gap sau khi khớp độ mạnh niềm tin dưới 5 điểm ở đa số mô hình, bỏ luận điểm bất đối xứng và giữ luận điểm "belief dominance cộng ngày bị bỏ qua".

### WP2. Kiểm định hành vi và nhân quả
- Mô hình cạnh tranh tín hiệu: P(chọn nội dung mới) = σ(β_nội dung · tín hiệu độ mới + β_ngày · tín hiệu ngày + β_evidence · evidence + β_niềm tin · niềm tin). Ước lượng các hệ số theo mô hình và theo lĩnh vực.
- Thao túng niềm tin (LoRA nhẹ trên các fact không thuộc test, hoặc few-shot) để kiểm vai trò nhân quả của niềm tin đối với bất đối xứng.
- Revision thoái lui: mô hình đi theo "độ mới thật" hay "độ mới bề ngoài"?

### WP3. Cơ chế
- Linear probe năm được hỏi và năm của từng đoạn trên hidden states: thông tin ngày có được mã hóa không, và ở layer nào.
- Activation patching hoặc ablation token năm: thay năm có làm đổi câu trả lời không (giả thuyết: rất ít, khớp với F2).
- OLMo-2 cùng chỉ mục dữ liệu mở (ví dụ infini-gram): đếm tần suất cụm từ đặc trưng của khuyến nghị cũ và mới, rồi hồi quy override theo tần suất.

### WP4. Phương pháp
- **(a) Differential-evidence decoding:** trình bày RCD như ước lượng log L(E_t|y) − log L(E_o|y) dưới giả định product-of-experts, nhờ đó niềm tin p(y|q) bị triệt tiêu. Dự đoán "lợi ích tăng theo phần evidence chung" chưa được ủng hộ (F10), nên phải đo trùng lặp tốt hơn (embedding, hoặc khác biệt ở mức claim) trước khi dùng như một luận điểm.
- **(b) Huấn luyện quy gán phản thực tế (counterfactual source-swap tuning):** LoRA SFT hoặc DPO, trong đó đáp án đúng đi theo phiên bản được hỏi chứ không theo niềm tin, gồm các biến thể đảo ngày, đảo thứ tự và revision thoái lui tổng hợp. Huấn luyện trên lĩnh vực A, kiểm tra trên lĩnh vực B. Đây là ứng viên chính cho "phương pháp đột phá".
- **(c) Kiểm chứng gắn với phiên bản (H1 trong METHOD_DEVELOPMENT):** chấm điểm hỗ trợ evidence không có vignette, cho cả MCQ lẫn free-form.
- Baseline bắt buộc: routing, CAD, AdaCAD, RCD, prompting "trả lời theo nguồn", và RAG có lọc theo thời gian.

### WP5. Hệ quả cho đánh giá
- Định lượng mức thổi phồng của benchmark cập nhật tri thức: so sánh current accuracy với paired accuracy, và với hiệu năng trên tập post-cutoff hoặc tập revision thoái lui.
- Đề xuất một giao thức đánh giá chuẩn: câu hỏi ghép cặp, kèm đối chứng đảo ngày.

## 6. Quan hệ với bài ACL và rủi ro nộp trùng

- Bài ACL đã có F1–F4, F8 (và F2 ở mức y khoa). **Không đưa F5–F7 và probe đoán độ mới vào bài ACL**, để giữ phần mới cho paper lớn. Bài lớn sẽ khác về phạm vi (đa lĩnh vực), câu hỏi trung tâm (bất đối xứng, cơ chế) và phương pháp (huấn luyện).
- Theo chính sách ARR và các hội nghị, hai bài nộp đồng thời không được trùng đáng kể. Bài lớn phải dùng dữ liệu và kết quả mới, và trích dẫn bài ACL ở dạng ẩn danh nếu cần. **Kiểm tra chính sách cụ thể của venue trước khi nộp.**
- Rủi ro bị scoop: chủ đề temporal QA đang nóng (Oh, Prior, ChronoEvo đều ra năm 2026). Nên đưa preprint của bài ACL lên arXiv sớm nếu chính sách ẩn danh cho phép.

## 7. Lịch đề xuất

| Thời gian | Mốc | Tiêu chí đi tiếp |
|---|---|---|
| 17/12 – 4/1 | Hoàn thiện và nộp ACL; đọc full text Oh et al. và Prior et al. | – |
| 1/2027 | Pilot WP1: khoảng 100 revision y khoa với câu hỏi trung lập, cộng 1 lĩnh vực mới (phần mềm hoặc luật); đo lại F2, F7 | F7 (đã khớp niềm tin) ≥ 5 điểm ở đa số mô hình; nếu không đạt thì chuyển sang luận điểm belief dominance |
| 2/2027 | WP1 đủ 3 lĩnh vực; thêm 2–3 mô hình API; WP3 probe và patching trên 1–2 mô hình mở | Có ít nhất một bằng chứng cơ chế rõ ràng |
| 3/2027 | WP4b: huấn luyện source-swap, kiểm tra tổng quát chéo lĩnh vực | Tăng paired accuracy trên lĩnh vực chưa thấy mà không làm giảm câu hiện hành hay câu không đổi quá 2 điểm |
| 4/2027 | WP3 tần suất pretraining (OLMo); WP5; viết bài | – |
| 5/2027 | Nộp NeurIPS 2027 (hạn dự kiến đầu tháng 5, chưa công bố) hoặc ARR cho EMNLP 2027 | – |

## 8. Việc làm được ngay trên phần GPU hiện có (khoảng 15 GB mỗi card)

1. Chạy probe đoán độ mới và phân tích bất đối xứng trên OLMo-2-7B (FP8) để có họ mô hình thứ hai cho F6.
2. Pilot 30–50 câu hỏi trung lập tự viết (hoặc LLM sinh rồi người kiểm), đo F7 khi không còn bias của vignette.
3. Linear probe năm trên Qwen3-4B: bước đầu cho WP3, chạy được trong khoảng 15 GB.
4. Đọc full text Oh et al. (2610.32191) để biết họ thấy ngày có tác dụng trong điều kiện nào.

**Cần GPU lớn hoặc API:** mô hình frontier, huấn luyện LoRA ≥ 8B, chạy lại free-form.

## 9. Kịch bản thất bại và phương án lùi

- **F7 biến mất trên dữ liệu đối xứng:** paper vẫn có F2 (ngày bị bỏ qua) cộng F5 (thổi phồng benchmark) cộng WP4b. Đây là một bài đánh giá và phương pháp tốt, nhưng không còn là "phát hiện trái kết luận phổ biến".
- **Mô hình frontier không có hiện tượng:** chuyển trọng tâm sang mô hình mở và câu hỏi vì sao scale hoặc alignment sửa được, đồng thời phân tích dữ liệu huấn luyện.
- **Huấn luyện source-swap không tổng quát chéo lĩnh vực:** báo cáo như kết quả âm; giữ phương pháp ở mức decoding cộng verification.
