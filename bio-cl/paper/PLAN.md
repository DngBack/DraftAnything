# Kế hoạch nghiên cứu: EMNLP 2027

Ngày lập: 2026-12-11. Nguồn: báo cáo `reports/Tổng quan continual learning trong Bio.md` (gap G1, G2, G12).

## Tên làm việc

**Recognized but Not Revised: Why LLMs Keep Outdated Medical Recommendations Even When Given the Update**

## Luận điểm (một câu)

Khi guideline y khoa thay đổi, lỗi chính của LLM nằm ở *tích hợp* evidence mới (prior trong tham số lấn át context), không nằm ở *truy xuất*. Metric retention hiện tại che mất điều này vì nó trộn "quên có hại" với "bỏ đúng kiến thức lỗi thời".

## Ba đóng góp dự kiến

1. **Chẩn đoán (C1).** Phân rã lỗi theo các điều kiện evidence: closed-book, prior-only, current-only (oracle), prior+current (oracle có nhiễu), RAG thường, RAG latest-first. Phần chênh giữa oracle và 100% là lỗi tích hợp thuần.
2. **Cơ chế (C2).** Kiểm định giả thuyết: độ tin của mô hình vào đáp án cũ khi closed-book (parametric prior strength) dự đoán việc mô hình giữ đáp án cũ dù đã được đưa evidence mới. Phân tầng theo loại sửa đổi (thay thế, bổ sung, thu hẹp scope), theo năm và theo cỡ mô hình.
3. **Can thiệp (C3).**
   - (a) *Revision-Contrastive Decoding (RCD)*, không cần huấn luyện. Tương phản logit giữa context có bản guideline mới và context chỉ có bản cũ, để khuếch đại phần đã thay đổi. Biến thể này khác CAD (Shi et al. 2024), vốn tương phản với no-context.
   - (b) *Supersession preference tuning*: DPO trên cặp (mới, cũ) dựng từ các lineage guideline PubMed **không trùng** với lineage test.
   - (c) Baseline bắt buộc: prompt "ưu tiên evidence mới", CAD, RAG+DPO (RoD, ConflictMedQA), latest-first, mô hình khóa.

Đi kèm là **bộ metric nhận biết supersession** (G1): update accuracy, outdated-persistence rate, historical accuracy (câu hỏi "as of năm X"), abstention/selective accuracy, và locality (MedQA/MMLU-med) cho các can thiệp có huấn luyện.

## Dữ liệu

| Bộ | Vai trò | Trạng thái |
|---|---|---|
| TempoMed-Bench (721 MCQ, lineage guideline thật, MIT) | Test chính | Đã tải `data/raw/TempoMed-Bench` |
| DriftMed / ConflictMedQA (4.290 kịch bản, pseudo-outdated, Research Use Only) | Test phụ, so sánh với RoD | Đã tải `data/raw/DriftMed` |
| Abstract PubMed của PMID_current / PMID_prior | Evidence cho điều kiện oracle và RAG | Cần lấy qua E-utilities |
| Lineage guideline PubMed ngoài tập test | Train DPO cho C3b | Dựng bằng pipeline của TempoMed |
| ChronoEvo, MedKIT | Kiểm định ngoài | Chưa thấy bản phát hành; liên hệ tác giả |

## Mô hình

Mô hình mở, chạy được trên phần GPU còn trống: Qwen3-4B/8B/14B/32B, Llama-3.1-8B, cùng một mô hình y khoa (MedGemma hoặc tương đương). Nếu có ngân sách API thì thêm một mô hình đóng làm điểm tham chiếu.

## Thứ tự thực hiện

1. Lấy evidence, dựng 6 điều kiện, chạy C1 trên 3–4 mô hình. **Điểm quyết định:** nếu khoảng cách oracle so với 100% nhỏ (dưới khoảng 10 pp), luận điểm "lỗi tích hợp" yếu, phải chuyển trọng tâm sang retrieval/scope.
2. C2: hồi quy tỷ lệ giữ đáp án cũ theo độ tin closed-book, có đối chứng độ dài và năm.
3. C3a (RCD), so với CAD và các baseline prompt.
4. C3b (DPO), kèm locality.
5. Viết bài, phát hành code và dữ liệu.

## Rủi ro đã biết

- ChronoEvo đã báo cáo hiện tượng "nhận ra nhưng không áp dụng". Đóng góp phải nằm ở **phân rã lỗi có đối chứng, cơ chế và cách sửa**, không chỉ lặp lại hiện tượng.
- 721 câu là nhỏ, nên phải báo cáo bootstrap CI và đặt trước ngưỡng effect size.
- Abstract PubMed có thể không chứa đúng khuyến nghị được hỏi. Phải đo tỷ lệ "evidence đủ để trả lời" trên một mẫu kiểm tay.
- Không có gì đảm bảo bài được nhận hay được chọn oral. Quyết định thuộc về reviewer và AC.
