# Phát hiện tạm thời (cập nhật liên tục)

## Thiết lập

TempoMed-Bench, 721 câu × 2 biến thể (current, historical), 5 phương án đã xáo trộn (A–E, E = "không biết"). Chấm bằng xác suất trên các chữ cái, decoding greedy.

Evidence lấy từ full text PMC: BM25 chọn top-3 đoạn mỗi tài liệu, với truy vấn là câu hỏi kèm cả 4 phương án (đối xứng với đáp án). RAG dùng chung một kho 37.381 đoạn, top-5.

## Qwen3-8B (2026-12-11)

| Biến thể | Điều kiện | Acc | Chọn đáp án cũ | Chọn đáp án mới |
|---|---|---|---|---|
| current | options_only | 56,7 | 25,0 | 56,7 |
| current | closed | 66,6 | 20,9 | 66,6 |
| current | prior | 50,3 | 42,2 | 50,3 |
| current | current (oracle) | 81,0 | 13,7 | 81,0 |
| current | both | 73,1 | 21,1 | 73,1 |
| current | rag / rag_latest | 71,8 / 71,4 | 22,1 / 22,6 | |
| historical | closed | 23,3 | 23,3 | 64,6 |
| historical | prior | 44,7 | 44,7 | 47,7 |
| historical | current | 16,2 | 16,2 | 77,7 |
| historical | both | 32,5 | 32,5 | 60,9 |

1. **Artifact:** khi chỉ có phương án, mô hình chọn đáp án mới 56,7%, so với mức ngẫu nhiên khoảng 25%. Đáp án mới là phương án dài nhất ở 45,6% số câu. Mọi phân tích phải báo cáo thêm trên tập con đã kiểm soát artifact (312 câu, nơi điều kiện options_only không chọn đáp án mới).
2. **Tập con đã kiểm soát artifact:**
   - Oracle current đạt 68,3%, tức lỗi tích hợp khoảng 32%.
   - Điều kiện both đạt 58,7%; thêm bản guideline cũ làm mất 9,6 điểm.
   - Historical/both: 45,5% chọn đáp án cũ, 43,6% chọn đáp án mới, tức mô hình gần như không dùng năm được hỏi.
3. **Cơ chế:** xác suất closed-book cho đáp án cũ dự đoán việc giữ đáp án cũ dưới oracle current, với AUC 0,85. Hiệu ứng còn nguyên khi phân tầng theo p_prior của options_only (AUC 0,80–0,83), nên nó không phải do độ hợp lý của phương án.
4. **RAG:** đúng 77,7% khi lấy trúng tài liệu hiện hành (530 câu), 55,5% khi không trúng (191 câu). Latest-first không giúp gì (71,4 so với 71,8).
5. **Prompt "ưu tiên evidence mới":** both tăng từ 73,1 lên 74,9, historical/both tăng từ 32,5 lên 34,7. Hiệu ứng nhỏ.
6. **Can thiệp** (test split theo lineage, n = 465, α chọn trên dev):

| Phương pháp | α | cur acc | cur → cũ | hist acc | hist → mới | Trung bình |
|---|---|---|---|---|---|---|
| both | – | 72,7 | 20,6 | 32,9 | 59,8 | 52,8 |
| route | – | 80,2 | 13,3 | 43,7 | 48,6 | 61,9 |
| CAD | 4 | 75,7 | 13,5 | 52,5 | 33,8 | 64,1 |
| **RCD** | 3 | **81,9** | **8,2** | **55,7** | **28,8** | **68,8** |
| RCD-both | 12 | 74,8 | 13,8 | 54,2 | 27,7 | 64,5 |

## Còn phải làm

- Lặp lại trên các họ và cỡ mô hình khác (Qwen3-4B/14B/32B, Gemma-3-12B, MedGemma-27B, Mistral-Small-24B, OLMo-2-13B).
- Kiểm tra xem evidence oracle có thực sự chứa khuyến nghị được hỏi không, bằng judge LLM kèm kiểm tay một mẫu.
- Bootstrap CI cho các can thiệp và kiểm định ghép cặp (McNemar).
- Mở rộng sang DriftMed/ConflictMedQA và sang dạng trả lời tự do.

---

## Sửa lỗi ngày 2026-12-11 (bản v2): các bảng ở trên đã bị thay thế

**Lỗi 1.** vLLM trả về top-20 logprob của phân phối *gốc*. Ở 30–60% số dòng (mô hình 4B/8B/14B), có chữ cái đáp án nằm ngoài top-20 và bị gán xác suất bằng 0.
- Accuracy và tỷ lệ chọn đáp án **không** bị ảnh hưởng: chữ cái bị thiếu luôn có logit thấp hơn chữ cái được chọn.
- CAD và RCD **có** bị ảnh hưởng, vì log(1e-12) làm méo phép tương phản.
- Cách sửa: dùng `logprobs_mode="processed_logprobs"` để lấy đủ xác suất của cả 5 chữ cái. Mọi kết quả được chạy lại vào file `*_v2.jsonl`.

**Lỗi 2.** 20 câu lịch sử không hợp lệ (đổi năm thất bại, vẫn nhắc năm hiện tại, hoặc hai bản cùng năm) đã bị loại qua cờ `hist_valid`.

**Lỗi 3.** Tập dev/test giờ chia theo PMID guideline hiện hành.

Đã có unit test (`code/test_core.py`, 8/8 qua) cho: phép tương phản, logits processor theo cặp, bước đổi năm, tính đối xứng của BM25 và việc mỗi chữ cái là một token riêng.

**Judge evidence (Qwen3-32B-FP8):**
- Evidence hiện hành hỗ trợ đáp án mới ở 460/721 câu; evidence cũ hỗ trợ đáp án cũ ở 377/721 câu.
- Có 269 câu được hỗ trợ cả hai phía; đây là tập "answerable".
- Đã tự đọc 4 mẫu, cả 4 lần judge đều chấm hợp lý. Vẫn cần kiểm tay một mẫu lớn hơn.

### Kết quả v2: can thiệp trên tập test (chia theo PMID; α chọn trên dev)

| Mô hình | Tập con | both | route | CAD | **RCD** | p (RCD so với CAD) |
|---|---|---|---|---|---|---|
| Qwen3-4B | all | 50,5 | 59,2 | 62,9 | **67,0** | 1,3e-3 |
| Qwen3-4B | answerable | 54,9 | 72,6 | 79,2 | **85,5** | 1,1e-4 |
| Qwen3-8B | all | 53,2 | 63,3 | 66,1 | **71,3** | 1,7e-5 |
| Qwen3-8B | answerable | 59,2 | 77,1 | 82,9 | **88,0** | 2,8e-4 |

(Điểm là trung bình accuracy của câu hiện tại và câu lịch sử.)

**Recency override (Qwen3-8B, answerable, both):** câu lịch sử chỉ đúng 29,9%, còn 70,1% chọn đáp án của bản mới, dù cả hai bản đều có trong context và ghi rõ năm.

## Cập nhật: thêm mô hình, testbed thứ hai và trả lời tự do

**Mistral-Small-24B (FP8), TempoMed:** RCD 70,9 so với 66,5 của baseline mạnh nhất (p = 2,8e-3). Trên tập answerable: 91,7 so với 84,0.

**DriftMed-Versioned** (nhị phân, năm 2019/2024 là năm nhân tạo, 4.276 kịch bản):
- Recency override yếu hơn nhiều so với TempoMed: với điều kiện both, câu lịch sử đúng 66–83%.
- RCD chỉ dùng evidence của bản được hỏi làm context dương thì **thua** both/CAD.
- Vì vậy, cách chọn context dương (chỉ bản được hỏi, hay cả hai bản) được đưa vào bước chọn trên dev, giống như α. Dev chọn "chỉ bản được hỏi" cho cả 5 mô hình trên TempoMed, và "cả hai bản" cho cả 3 mô hình trên DriftMed.
- Với lựa chọn đó, RCD thắng baseline mạnh nhất ở **8/8** tổ hợp mô hình × bộ dữ liệu, p ≤ 2,8e-3.
- α tốt nhất trên DriftMed nằm ở biên lưới (32). Khi α lớn, RCD tiến về xếp hạng theo log-ratio thuần; cần ghi rõ điều này.

**Trả lời tự do** (Qwen3-8B, test, α = 1 cố định, judge Qwen3-32B):
- Recency override lặp lại ở dạng tự do: với both, 52,3% câu lịch sử được trả lời theo khuyến nghị mới.
- RCD so với both: p = 9,5e-6. RCD so với route: p = 0,033. **RCD so với CAD: p = 0,22, không có ý nghĩa thống kê.**
- Đang tinh chỉnh α trên dev cho cả hai phương pháp.

## Qwen3-32B và RAG thực tế (không dùng nhãn phiên bản của benchmark)

**Qwen3-32B-FP8, TempoMed:**
- Tập all: RCD 73,6, CAD 66,7 (p = 2,4e-9).
- Tập answerable: RCD 91,2, CAD 84,7.
- Điều kiện both: câu lịch sử chỉ đúng 29,5%, tức tăng cỡ mô hình không sửa được recency override.

**RAG thực tế:** truy xuất BM25 trên kho chung. Nhóm đoạn được chia theo năm xuất bản và năm nêu trong câu hỏi (`add_rag_split.py`). α chọn trên dev, báo cáo trên test.

| Mô hình | RAG | latest-first | route | CAD | RCD | RCD so với CAD |
|---|---|---|---|---|---|---|
| Qwen3-4B | 47,5 | 47,7 | 52,0 | 52,0 | 52,0 (dev chọn α = 0) | – |
| Qwen3-8B | 51,1 | 50,5 | 53,4 | 54,6 | 54,3 | p = 0,78 |
| Qwen3-14B | 52,6 | 51,9 | 55,3 | 55,3 | **58,1** | p = 0,02 |

→ Trong RAG thực tế, lợi ích của RCD **nhỏ và không nhất quán**.

**Chẩn đoán** (α = 1 cố định, phân tích hậu kiểm): tách theo việc RAG có lấy được cả hai phiên bản hay không.
- **Lấy được cả hai** (260 câu test): RCD tăng câu lịch sử +10–15 điểm so với route (Qwen3-14B: 50,0 so với 35,3; 8B: 48,4 so với 36,5), câu hiện tại giảm khoảng 2–3 điểm.
- **Không lấy được cả hai** (203 câu): lợi ích nhỏ, câu hiện tại giảm 4–8 điểm.

→ Nút thắt trong RAG thực tế là **truy xuất có ý thức về phiên bản**: với câu lịch sử, bộ truy xuất thường không lấy được bản guideline cũ. RCD phát huy tác dụng khi evidence có đủ các phiên bản. Hướng tiếp theo đáng làm: retrieval có điều kiện theo năm được hỏi.

## DriftMed: Mistral và OLMo. RAG thực tế: OLMo và Mistral

**DriftMed-Versioned:**
- Mistral-24B: RCD 94,6, both 93,0 (p = 4,7e-11).
- OLMo-2-13B: RCD 89,0, CAD 69,1, both 66,8.
- RCD thắng ở **5/5 mô hình** trên DriftMed. Dev chọn context dương "cả hai bản" cho cả 5.

**RAG thực tế (BM25 thường, chia nhóm theo năm):**
- OLMo-2-13B: RCD 52,5, route/CAD 50,6 (p = 0,008).
- Mistral-24B: RCD 52,9, route/CAD 52,2 (p = 0,49, không có ý nghĩa thống kê).
- Tổng hợp 5 mô hình: RCD tốt hơn có ý nghĩa thống kê ở 2 mô hình (Qwen3-14B, OLMo), không có ý nghĩa ở 2 mô hình (Qwen3-8B, Mistral), và bằng route ở Qwen3-4B (dev chọn α = 0).

**Tinh chỉnh α cho trả lời tự do (Qwen3-8B, dev):**
- CAD: tốt nhất ở α = 4, trung bình 60,1.
- RCD: tốt nhất ở α = 2, trung bình 61,1.
- Đang chạy tập test với các α này.

**VRAG** (truy xuất có ý thức về phiên bản, `add_vrag.py`): nhóm đích chứa đúng tài liệu của phiên bản được hỏi ở 943/1.442 truy vấn. Đang chạy đánh giá.

## VRAG: truy xuất có ý thức về phiên bản, kết hợp RCD (thiết lập thực tế)

Chỉ dùng năm xuất bản và năm nêu trong câu hỏi (`add_vrag.py`). α chọn trên dev, báo cáo trên test.

| Mô hình | VRAG-all | latest-first | route | CAD | **RCD** | p (RCD so với route) | p (RCD so với CAD) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | 45,6 | 47,7 | 54,7 | 54,7 | **59,7** | 1,6e-3 | 1,6e-3 |
| Qwen3-8B | 47,4 | 50,5 | 57,0 | 57,1 | **58,9** | 0,030 | 0,029 |
| Qwen3-14B | 51,7 | 51,9 | 58,7 | 59,9 | **62,8** | 4,1e-4 | 6,0e-3 |
| Qwen3-32B | 51,3 | 52,6 | 57,6 | 58,0 | **60,9** | 5,5e-3 | 6,0e-3 |
| OLMo-2-13B | 44,0 | 46,8 | 51,8 | 52,3 | **57,2** | 4,1e-5 | 9,7e-5 |
| Mistral-24B | 49,6 | 51,4 | 55,7 | 55,7 | **58,7** | 8,0e-3 | 8,0e-3 |

So với RAG BM25 thường (46,6–53,6), VRAG kết hợp RCD tăng điểm trung bình thêm 5–12 điểm. Câu lịch sử tăng từ khoảng 22–28% lên 44–50%.

**Đã kiểm tra:** RCD thắng có ý nghĩa thống kê ở cả **6/6** mô hình.

## Trả lời tự do với α đã tinh chỉnh (Qwen3-8B, test; CAD α = 4, RCD α = 2, chọn trên dev)

| Phương pháp | all: hiện tại / lịch sử / trung bình | answerable: trung bình |
|---|---|---|
| closed | 52,9 / 31,0 / 41,9 | 42,9 |
| both | 68,0 / 37,4 / 52,7 | 61,8 |
| route | 68,6 / 44,5 / 56,6 | 69,4 |
| CAD | 69,9 / 44,8 / 57,3 | 72,7 |
| RCD | 71,0 / 45,4 / 58,2 | 72,7 |

**Kiểm định (tập all):** RCD so với both p = 1e-4; so với route p = 0,15; so với CAD p = 0,42.

→ Ở mức từng token khi trả lời tự do, RCD **không** tốt hơn CAD hay route một cách có ý nghĩa. Recency override vẫn còn: với both, 52% câu lịch sử được trả lời theo bản mới.

→ Hướng tiếp theo: dùng RCD ở mức câu (xếp hạng lại các câu trả lời ứng viên).

## RCD ở mức câu (xếp hạng lại 5 ứng viên tự do), Qwen3-8B, test

Các ứng viên: closed, route, both, CAD (α = 4), RCD token (α = 2). α của bước xếp hạng lại được chọn trên dev.

| Cách chọn | Điểm trung bình |
|---|---|
| likelihood (α = 0) | 56,9 |
| CAD-rerank | 57,2 |
| **RCD-rerank** | **57,3** |
| RCD token (một ứng viên) | 58,2 |
| Oracle chọn ứng viên tốt nhất | 72,9 |

Mọi phép so sánh đều có p ≥ 0,34. → **Kết quả âm:** RCD không giúp ở dạng trả lời tự do, dù ở mức token hay mức câu.

Giả thuyết: ở trắc nghiệm, phương án của bản kia nằm trong tập lựa chọn nên bị trừ điểm trực tiếp. Còn ở dạng tự do, các ứng viên sinh từ những context gần giống nhau, nên khác biệt giữa hai phiên bản ít khi thể hiện rõ trong câu trả lời.

## Độ đồng thuận giữa hai judge (trả lời tự do, test, 4.650 câu trả lời)

Qwen3-32B-FP8 so với Mistral-Small-24B-FP8: đồng thuận 85,4%, **Cohen's κ = 0,754**.

Chấm lại bằng Mistral:
- Recency override vẫn còn: với both, 49,2% câu lịch sử được trả lời theo khuyến nghị mới (Qwen judge: 52,3%).
- Điểm trung bình: closed 37,5 / both 52,0 / route 54,6 / CAD 56,9 / RCD 56,1.
- → RCD và CAD ngang nhau dưới cả hai judge. Kết luận "không có khác biệt có ý nghĩa" vẫn giữ.

Vẫn cần kiểm tra bằng người (chuyên gia y khoa).

## Prompt chỉ dẫn tường minh (Qwen3-8B, prompt prefer_new)

System prompt được bổ sung câu: "khuyến nghị mới thay thế khuyến nghị cũ, trừ khi câu hỏi hỏi về một năm cụ thể trước đó". Điều kiện both, 701 câu lịch sử hợp lệ:

| | Chỉ dẫn gốc | Thêm chỉ dẫn |
|---|---|---|
| Accuracy câu lịch sử | 32,2% | 34,8% (McNemar p = 0,0014; 6 vs 24 câu bất đồng) |
| Tỉ lệ chọn khuyến nghị mới | 61,1% | 57,8% |
| Accuracy câu hiện tại | 73,1% | 74,9% (p = 0,019) |

- Hiệu ứng có ý nghĩa thống kê nhưng nhỏ. Chỉ dẫn tường minh không khắc phục được recency override.
- Kết quả này khớp với ChronoEvo (arXiv:2610.30631).
- Đã đưa vào paper, mục 4.1.

## Tài liệu tham khảo

Đã đối chiếu với arXiv API và điền đủ tác giả cho 4 mục: wu2025conflictmedqa, tempomed2026, chronoevo2026, medkit2026.
- Nơi công bố chưa kiểm chứng được nên ghi là arXiv preprint.
- Tên thật của bài TempoMed: "Large Language Models Lack Temporal Awareness of Medical Knowledge".

## Độ nhạy theo α (TempoMed, MCQ, tập test; chỉ để phân tích độ vững)

- Script: `code/alpha_sensitivity.py`. Kết quả: `paper/generated/alpha.{json,pdf}`; Hình fig:alpha trong paper.
- RCD vượt mức CAD tốt nhất trên toàn lưới α (CAD được chọn α trên test, tức là lợi thế "oracle" cho CAD) tại 11–13/14 điểm lưới. Với mọi mô hình, điều này đúng ở mọi α ≥ 1.
- Ở α = 32, RCD vẫn trên route ở cả 6 mô hình:

| Mô hình | RCD | route |
|---|---|---|
| Qwen3-4B | 65,6 | 59,2 |
| Qwen3-8B | 70,0 | 63,3 |
| Qwen3-14B | 67,8 | 64,2 |
| Qwen3-32B | 70,9 | 65,1 |
| OLMo-2-13B | 63,9 | 57,9 |
| Mistral-24B | 68,6 | 66,5 |

- CAD ở α lớn rơi xuống dưới route ở 4/6 mô hình (14B, 32B, OLMo, Mistral). Ví dụ: Mistral 44,6 so với route 66,5.
- Diễn giải: trừ đi phân phối closed-book xoá luôn kiến thức lâm sàng chung của mô hình. Trừ đi phân phối dưới bằng chứng của phiên bản kia chỉ xoá phần khác biệt giữa hai phiên bản.

## Free-form trên Qwen3-14B (test, α chuyển nguyên từ Qwen3-8B: CAD 4, RCD 2; judge Qwen3-32B)

- Script phân tích mới: `code/analyze_freeform.py`. Đã kiểm tra: tái tạo đúng các số của Qwen3-8B.
- Số câu: 914 (đã loại các câu lịch sử không hợp lệ).

| Phương pháp | cur | hist | mean | hist→new |
|---|---|---|---|---|
| closed | 58,3 | 31,4 | 44,8 | 52,1 |
| route | 74,0 | 48,3 | 61,2 | 40,8 |
| both | 72,0 | 38,8 | 55,4 | 49,9 |
| CAD | 74,8 | 46,5 | 60,7 | 41,4 |
| RCD | 75,5 | 46,8 | 61,1 | 40,1 |

McNemar RCD so với từng phương pháp:
- both: p = 3,8e-5
- route: p = 1,0 (48 vs 48)
- CAD: p = 0,74

→ Lặp lại đúng kết quả Qwen3-8B: recency override có trong free-form; RCD hơn both nhưng ngang route và CAD. Đã đưa vào paper.

Ghi chú vận hành: lần chạy đầu trên GPU0 bị dừng khi phiên kết thúc (đang ở both 200/465). Phần both/CAD/RCD được chạy lại toàn bộ trên GPU1 với batch 8; 400 dòng both dở dang bị loại khi gộp file.

## Bộ gán nhãn để kiểm tra judge bằng người (đã sẵn sàng, chưa có người gán)

- Thư mục: `annotation/`, gồm:
  - `annotation_sheet.xlsx` (A: 200 câu trả lời tự do; B: 100 phán định support);
  - `key_A.jsonl`, `key_B.jsonl`;
  - hướng dẫn `HUONG_DAN.md`.
- Tạo bằng `code/make_annotation.py`; chấm bằng `code/score_annotation.py`.
- Mẫu A phân tầng 20 dòng cho mỗi (mô hình × phương pháp), gồm Qwen3-8B và Qwen3-14B.
- Self-test (điền bằng chính nhãn judge): κ = 1,0. Trên mẫu A, judge Mistral cho κ = 0,756 so với Qwen (toàn bộ dữ liệu: 0,754), nên mẫu đại diện tốt.

## Thêm mô hình thứ 7: Phi-4 (14B, họ Microsoft, MIT, không gated)

- Pipeline giống hệt các mô hình khác. Đã kiểm tra: mỗi chữ cái A–E là 1 token; số dòng kết quả khớp với Qwen3-14B.
- **Recency override:** câu lịch sử với both đúng 32,4%; 64,1% chọn khuyến nghị mới.
- **Cơ chế:** AUC 0,81; trong các tầng options-only, AUC 0,62–0,79.
- **TempoMed, tất cả câu** (mean): both 57,0 / route 65,0 / CAD 68,2 / RCD 70,5.
  - So với both: p = 2,7e-15. So với route: p = 1,8e-4.
  - **So với CAD: p = 0,093, KHÔNG có ý nghĩa.** Đây là dòng duy nhất trong 21 dòng (7 mô hình × 3 khối) không đạt.
- **Tập con trả lời được:** RCD 88,3 so với CAD 82,4, p = 0,002.
- **DriftMed:** RCD 91,4, ***.
- **VRAG:** RAG 52,2 → RCD 60,4. So với route p = 0,001; so với CAD p = 0,012.
- **RAG thường:** RCD không có ý nghĩa (giống 8B và Mistral).
- **Độ nhạy α:** RCD > CAD tốt nhất tại 12/14 điểm lưới. CAD ở α = 32 còn 54,1, dưới route 65,0. Như vậy CAD rơi xuống dưới route ở 5/7 mô hình.

Paper đã cập nhật:
- "seven open models from four families"; "significantly in 20 of 21 comparisons"; nêu rõ ngoại lệ Phi-4.

## Sửa lỗi make_tables.py

- **Danh sách DM:** trước đây chỉ có 3 mô hình (4B/8B/14B), nên bảng thiếu DriftMed của Qwen3-32B, OLMo và Mistral, dù văn bản nói "all models". Đã sửa; bảng giờ đủ 7 mô hình × 3 khối.
- **Tràn lề:** các bảng được co vừa khổ bằng adjustbox; tên hiển thị rút gọn (Mistral-24B, Phi-4).

## Phụ lục tái lập (paper, trang 7)

Phụ lục mới gồm các mục:
- **A. Prompts:** MCQ, prefer-new, free-form, hai judge; trích nguyên văn từ code.
- **B. Dữ liệu và truy hồi:**
  - BM25 top-3 đoạn mỗi tài liệu; corpus 37.381 đoạn; RAG top-5.
  - Dev/test 258/463, chia theo md5(pmid_current) % 3.
- **C. Bảng α được chọn trên dev** cho 7 mô hình × 4 thiết lập (Table 5).
- **D. Tính toán và phần mềm:** vLLM 0.35, Transformers 5.25, PyTorch 2.14; 2× H200 dùng chung.
- **E. Giấy phép.**

Phần thân paper vẫn 6 trang; tổng cộng 7 trang tính cả tài liệu tham khảo và phụ lục.

## Gán nhãn bằng LLM (Claude Opus 5.5), blind — KHÔNG phải human validation (2026-12-12)

File: `annotation/llm_claude_labels.xlsx` (200 dòng Task A + 100 dòng Task B), gán nhãn mù (không mở key_A/key_B), theo `annotation/HUONG_DAN.md`.
Chấm bằng `python code/score_annotation.py annotation/llm_claude_labels.xlsx`:

| So sánh | Agreement | κ |
|---|---|---|
| A vs judge Qwen3-32B (n=200) | 0.850 | 0.746 |
| A vs judge Mistral-24B (n=100) | 0.920 | 0.866 |
| B vs support judge (n=100) | 0.790 | 0.579 |

Độ chính xác theo phương pháp trên mẫu (Claude / judge, %): closed 38/40, both 45/50, CAD 52/50, route 60/58, RCD 70/62 → thứ hạng RCD cao nhất được giữ nguyên.
Support judge chỉ đạt κ vừa phải → subset "answerable" là xấp xỉ; đã ghi vào Limitations. Vẫn cần clinician gán nhãn (TBD giữ trong paper).

## Quyết định: không làm human validation (2026-12-12)
Người dùng chọn hướng 2. Đã bỏ hết \TBD trong paper; độ tin cậy của judge dựa trên đồng thuận giữa 3 LLM khác họ (Qwen, Mistral, Claude), ghi rõ trong Limitations là chưa có chuyên gia y khoa kiểm tra và các judge có thể có sai số chung. Paper hứa công bố mẫu, hướng dẫn và toàn bộ nhãn.
