# Bio-CL hướng tới ACL 2027

Bản review ngày 16/12/2026 cho **long paper**, hướng **Clinical and Biomedical Applications**. Đề xuất gửi bài phân tích thực nghiệm về khả năng chọn đúng phiên bản. RCD là can thiệp để kiểm tra liệu bằng chứng từ bản đối lập có giúp mô hình trả lời cả hai câu hay không. Giữ cầu nối với NLP tổng quát qua temporal QA và knowledge conflict. Chưa có phép đo về sự đồng nhất giữa các mô hình để chọn special theme.

## Đánh giá nội bộ

Theo [review form ARR](https://aclrollingreview.org/reviewform), mình đánh giá bản hiện tại ở mức *borderline cho main*, có cơ sở cho Findings nếu củng cố độ tin cậy. Đây là nhận định phản biện nội bộ. ACL tự xem xét Findings cho các bài không được chọn vào main theo [CFP chính thức](https://2027.aclweb.org/calls/main/).

| Tiêu chí | Điểm thuyết phục | Điểm reviewer có thể bác |
|---|---|---|
| Soundness | 544 cặp cùng câu hỏi, evidence và lựa chọn, chỉ đổi năm. Tách theo 162 nhóm phiên bản ở tập cặp. | Bản mới luôn đứng cuối. Thay năm có thể không giữ cùng phạm vi áp dụng. Chọn đoạn bằng câu hỏi hiện tại và options. |
| Excitement | Mô hình có thể đạt 50% trung bình mà không trả lời đúng trọn cặp nào. Kết quả tách được việc chọn đáp án và tự sinh nội dung. | Recency bias từng được nghiên cứu ngoài y khoa. Công thức contrast đã quen thuộc. Cần chỉ ra vai trò riêng của bản đối lập. |
| Reproducibility | Có đầu ra từng câu, code ghép cặp và bootstrap. Phụ lục mô tả cách chia. | Có ba cách chia lịch sử, bảng gốc vẫn theo PMID. Dữ liệu bên thứ ba và ACL style nằm ngoài Git. Cần kiểm thử gói ẩn danh. |

**Điều thay đổi sau review.** Dùng xác suất trả lời đúng cả cặp làm kết quả mở bài. Trên 544 cặp, Both đạt 4,0–17,3%, CAD 27,4–42,1%, RCD 38,8–55,1%. Mức tăng RCD so với CAD theo từng mô hình là 7,9–16,9 điểm. Đây là phân tích hồi cứu, chọn tham số theo accuracy trung bình trên dev trước khi tính điểm cặp. Khoảng tin cậy của điểm cặp chưa hiệu chỉnh đa kiểm định. Các kiểm định Holm trước đây dành cho accuracy trung bình. Xem [bảng theo mô hình](../results/PAIRED_VERSIONS.md), [kiểm tra split](../results/EVALUATION_AUDIT_COMPONENT.md) và [code](../code/paired_versions.py).

Giữ free-form như kết quả giới hạn. Khi loại toàn bộ chuỗi guideline từng dùng chọn tham số free-form, còn 206 cặp thuộc 101 nhóm. Cả ba khoảng tin cậy cho chênh lệch RCD so với CAD đều chứa 0. Mẫu này khác mẫu MCQ. Không suy ra chênh lệch giữa hai định dạng chỉ từ việc một CI chứa 0. Nếu muốn so sánh trực tiếp, cần cùng item, cùng bằng chứng và ước lượng tương tác giữa phương pháp và định dạng.

## Prior work cần đối thoại trực tiếp

- [Prior et al., 2026](https://arxiv.org/abs/2605.23497) đã nghiên cứu lỗi chọn quy định mới khi câu hỏi lịch sử yêu cầu bản cũ. Điểm riêng ở đây là hai phiên bản y khoa cùng hiển thị, hai query ghép cặp và đối chứng chọn đáp án.
- [Oh et al., 2026](https://arxiv.org/abs/2610.32191) đã can thiệp ngày thu thập trên các bản Wikipedia. Cần phân biệt ngày thu thập, ngày ban hành và năm được hỏi. Việc đảo nhãn ngày tự nó khó tạo đóng góp mới.
- [Wallat et al., ACL Findings 2026](https://aclanthology.org/2026.findings-acl.103/) xét tri thức ổn định và thay đổi. Chỉ đánh giá trên revision có thể thưởng cho chiến lược luôn đổi đáp án.
- [DeCK, ACL 2025](https://aclanthology.org/2025.acl-long.841/) đối chiếu tri thức sửa trong context với tri thức tham số ban đầu. RCD dùng hai nguồn evidence tường minh, đảo vai trò khi đổi năm đích. Chỉ khẳng định hiệu quả trong cài đặt đã đo. Các nhận định này dựa trên tóm tắt công bố, cần đọc toàn văn khi chốt novelty.

## Ưu tiên cho kỳ tháng 1

| Giai đoạn nội bộ | Việc cần hoàn thành | Quyết định khi thiếu bằng chứng |
|---|---|---|
| 16–20/12 | Khóa protocol. Chạy 1.600 prompt đã chuẩn bị trên 200 cặp judge-supported cho Qwen3-8B và một họ khác. Đo cả original và swapped, mỗi bên có hai thứ tự. | Nếu đảo thứ tự làm mất hiệu ứng thì báo cáo tương tác thứ tự với phiên bản. Không quy nguyên nhân cho năm. |
| 16–23/12 | Rà soát câu hỏi lịch sử trên mẫu phân tầng đã chọn trước theo nhóm guideline. Đề xuất 60 cặp, cân bằng supported và phần còn lại. Ghi riêng lỗi mốc năm, population, điều kiện và evidence. Mời chuyên gia khi có thể. | Nếu chưa có người gán nhãn, giữ giới hạn LLM-only. Không dùng việc khớp giữa các judge để khẳng định đúng lâm sàng. |
| 20–26/12 | Ưu tiên đối chứng negative evidence không liên quan, khớp độ dài và năm. Giữ nguyên positive context, model, grid và budget. Thêm CAD được chọn positive context từ cùng grid nếu kịp. | Nếu đối chứng ngang RCD, thu hẹp kết luận về tính đặc thù của revision. |
| 26–29/12 | Đồng bộ bảng gốc và sensitivity theo component hoặc đánh dấu phân tích phụ. Đối chiếu current và historical riêng. Ghi rõ chi phí hai lượt suy luận. | VRAG hiện dùng nhãn variant để quyết định hướng truy xuất trong [add_vrag.py](../code/add_vrag.py). Chỉ báo cáo như điều kiện biết loại câu hỏi, hoặc bỏ nếu cần rút gọn. |
| 30/12–02/01 | Khóa số liệu, kiểm tra PDF và nguồn ẩn danh từ thư mục sạch, xác minh citations và khai báo AI. Kiểm tra hồ sơ và phân công review. | Đọc lại abstract và mọi bảng. Bỏ kết luận không tái tạo được. |
| 03/01 | Mốc nộp nội bộ, dành một ngày dự phòng. | Nếu lỗi thay năm khiến gold không bảo vệ được, hoãn nộp để sửa tập đánh giá. |

Bộ kiểm soát hiện đổi cả năm hiển thị trên evidence và mốc năm trong query để giữ nguyên nội dung đích. So sánh original và swapped đo tác động đồng thời của việc gán lại năm. Để đo riêng nhãn trên evidence, ghép lại các ô có cùng năm được hỏi và theo dõi lựa chọn theo **nội dung gốc**. Khi đổi thứ tự, giữ nguyên ánh xạ năm. Kiểm tra năm còn nằm trong văn bản. Đơn vị lấy mẫu là component. [Script tạo bộ kiểm soát](../code/build_version_controls.py) chưa tạo kết quả mô hình.

Tạm để pipeline trích xuất claim và verification, DPO, mở rộng model và sweep query contrast cho nghiên cứu tiếp theo. [Pilot](../results/QUERY_CONTRAST_DEV_PROBE.md) chỉ tăng ở 4/7 mô hình. [Ghi chú phương pháp](METHOD_DEVELOPMENT.md) giữ lại các giả thuyết để kiểm chứng.

## Mốc chính thức và hồ sơ nộp

Theo [ACL 2027 Main Conference](https://2027.aclweb.org/calls/main/) và [ARR CFP](https://aclrollingreview.org/cfp), kiểm tra ngày 16/12/2026. Hạn công bố tính theo 23:59 AoE (UTC−12).

| Sự kiện | Ngày 2027 |
|---|---|
| Nộp ARR muộn nhất cho ACL | 04/01, tức 18:59 ngày 05/01 giờ Việt Nam |
| Tất cả tác giả đăng ký review | 06/01 |
| Phản hồi tác giả | 14–18/02 |
| Có review và meta-review | 09/03 |
| Commitment tới ACL, thao tác riêng sau ARR | 15/03 |
| Thông báo kết quả | 07/05 |
| Camera-ready | 21/05 |

- Bài dài tối đa 8 trang nội dung. Đặt phần Limitations riêng sau kết luận và trước tài liệu tham khảo. Giữ phụ lục trong PDF, trình bày bằng chứng cốt lõi trong phần chính. Ẩn danh tác giả, file, URL và tài liệu bổ sung.
- Kiểm tra mọi OpenReview profile, ORCID và xung đột lợi ích. Để được bảo đảm review, kiểm tra có service contributor đủ điều kiện, xác nhận bài sẵn sàng, tối đa hai bài mỗi người và đăng ký trong 48 giờ sau hạn nộp. Thiếu contributor thì khả năng được review phụ thuộc cơ chế phân bổ của ARR.
- Hoàn tất Responsible NLP Checklist. Khai rõ AI hỗ trợ tìm tài liệu, đề xuất và viết code phân tích, sửa bản thảo, cùng phạm vi dùng LLM judge. Đối chiếu thực tế với các tác giả và bổ sung chi tiết theo chính sách ARR. Không ghi đã có tác giả hoặc bác sĩ xác nhận khi chưa thực hiện.
- Mẫu khai báo để nhóm tác giả kiểm tra trước khi dùng bằng tiếng Anh. “We used OpenAI Codex to help search the literature, develop and implement paired evaluation and robustness analyses, and draft and edit manuscript text. The methods section separately describes the language models used as evaluators.” Bổ sung cách nhóm đã kiểm tra tính chính xác sau khi thực hiện.
- Không nộp đồng thời ở hội nghị khác. Kiểm tra lại CFP trước ngày nộp vì thông tin vận hành có thể cập nhật.

---

## Lưu trữ kế hoạch ban đầu ngày 11/12/2026

Các giả thuyết và mục tiêu bên dưới ghi lại điểm xuất phát. Ưu tiên và mốc nộp hiện hành ở phía trên.

### Đích ban đầu EMNLP 2027

Ngày lập: 2026-12-11. Nguồn: báo cáo `reports/Tổng quan continual learning trong Bio.md` (gap G1, G2, G12).

### Tên làm việc

**Recognized but Not Revised: Why LLMs Keep Outdated Medical Recommendations Even When Given the Update**

### Luận điểm (một câu)

Khi guideline y khoa thay đổi, lỗi chính của LLM nằm ở *tích hợp* evidence mới (prior trong tham số lấn át context), không nằm ở *truy xuất*. Metric retention hiện tại che mất điều này vì nó trộn "quên có hại" với "bỏ đúng kiến thức lỗi thời".

### Ba đóng góp dự kiến

1. **Chẩn đoán (C1).** Phân rã lỗi theo các điều kiện evidence: closed-book, prior-only, current-only (oracle), prior+current (oracle có nhiễu), RAG thường, RAG latest-first. Phần chênh giữa oracle và 100% là lỗi tích hợp thuần.
2. **Cơ chế (C2).** Kiểm định giả thuyết: độ tin của mô hình vào đáp án cũ khi closed-book (parametric prior strength) dự đoán việc mô hình giữ đáp án cũ dù đã được đưa evidence mới. Phân tầng theo loại sửa đổi (thay thế, bổ sung, thu hẹp scope), theo năm và theo cỡ mô hình.
3. **Can thiệp (C3).**
   - (a) *Revision-Contrastive Decoding (RCD)*, không cần huấn luyện. Tương phản logit giữa context có bản guideline mới và context chỉ có bản cũ, để khuếch đại phần đã thay đổi. Biến thể này khác CAD (Shi et al. 2024), vốn tương phản với no-context.
   - (b) *Supersession preference tuning*: DPO trên cặp (mới, cũ) dựng từ các lineage guideline PubMed **không trùng** với lineage test.
   - (c) Baseline bắt buộc: prompt "ưu tiên evidence mới", CAD, RAG+DPO (RoD, ConflictMedQA), latest-first, mô hình khóa.

Đi kèm là **bộ metric nhận biết supersession** (G1): update accuracy, outdated-persistence rate, historical accuracy (câu hỏi "as of năm X"), abstention/selective accuracy, và locality (MedQA/MMLU-med) cho các can thiệp có huấn luyện.

### Dữ liệu

| Bộ | Vai trò | Trạng thái |
|---|---|---|
| TempoMed-Bench (721 MCQ, lineage guideline thật, MIT) | Test chính | Đã tải `data/raw/TempoMed-Bench` |
| DriftMed / ConflictMedQA (4.290 kịch bản, pseudo-outdated, Research Use Only) | Test phụ, so sánh với RoD | Đã tải `data/raw/DriftMed` |
| Abstract PubMed của PMID_current / PMID_prior | Evidence cho điều kiện oracle và RAG | Cần lấy qua E-utilities |
| Lineage guideline PubMed ngoài tập test | Train DPO cho C3b | Dựng bằng pipeline của TempoMed |
| ChronoEvo, MedKIT | Kiểm định ngoài | Chưa thấy bản phát hành; liên hệ tác giả |

### Mô hình

Mô hình mở, chạy được trên phần GPU còn trống: Qwen3-4B/8B/14B/32B, Llama-3.1-8B, cùng một mô hình y khoa (MedGemma hoặc tương đương). Nếu có ngân sách API thì thêm một mô hình đóng làm điểm tham chiếu.

### Thứ tự thực hiện

1. Lấy evidence, dựng 6 điều kiện, chạy C1 trên 3–4 mô hình. **Điểm quyết định:** nếu khoảng cách oracle so với 100% nhỏ (dưới khoảng 10 pp), luận điểm "lỗi tích hợp" yếu, phải chuyển trọng tâm sang retrieval/scope.
2. C2: hồi quy tỷ lệ giữ đáp án cũ theo độ tin closed-book, có đối chứng độ dài và năm.
3. C3a (RCD), so với CAD và các baseline prompt.
4. C3b (DPO), kèm locality.
5. Viết bài, phát hành code và dữ liệu.

### Rủi ro đã biết

- ChronoEvo đã báo cáo hiện tượng "nhận ra nhưng không áp dụng". Đóng góp phải nằm ở **phân rã lỗi có đối chứng, cơ chế và cách sửa**, không chỉ lặp lại hiện tượng.
- 721 câu là nhỏ, nên phải báo cáo bootstrap CI và đặt trước ngưỡng effect size.
- Abstract PubMed có thể không chứa đúng khuyến nghị được hỏi. Phải đo tỷ lệ "evidence đủ để trả lời" trên một mẫu kiểm tay.
- Không có gì đảm bảo bài được nhận hay được chọn oral. Quyết định thuộc về reviewer và AC.
