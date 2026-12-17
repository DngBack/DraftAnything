# Hoàn thiện bio-cl

Cập nhật ngày 16/12/2026. Mục tiêu hiện tại là ACL 2027. Xem [review và lịch nộp](PLAN.md) để biết thứ tự ưu tiên. Tài liệu này lưu chi tiết kỹ thuật và các phương án mở rộng.

## Câu hỏi nghiên cứu và cách định vị

Luận điểm chính là mô hình gặp khó khăn khi phải chọn đúng phiên bản của khuyến nghị, ngay cả khi cả hai phiên bản được cung cấp. RCD là một ứng dụng của contrastive scoring với negative evidence thuộc phiên bản đối lập. Giá trị của bài nằm ở đánh giá version faithfulness, phân tích lỗi và lựa chọn negative context.

Dùng recency override như tên mô tả lỗi chọn khuyến nghị mới trên câu hỏi lịch sử. Chưa kết luận rằng năm mới là nguyên nhân. Cần phân biệt ảnh hưởng của năm, nội dung quen thuộc, chất lượng evidence và thứ tự đoạn trích.

## Đã thực hiện

- Thống nhất hàm chia dữ liệu theo PMID. Generator free-form hỗ trợ thêm component split và ghi split vào output. Chế độ legacy-evidence giữ khả năng tái lập output cũ.
- Tạo manifest có PMID, connected component và membership của từng cách chia. Manifest được dựng lại từ dữ liệu, không đưa toàn văn guideline vào Git.
- Kiểm tra overlap. PMID split cũ chia 258/463 item và không trùng current PMID, nhưng trùng 16 tài liệu khi tính cả prior PMID. Free-form cũ chia 256/465 item và trùng 88 current PMID.
- Chạy paired cluster bootstrap và randomization, 20.000 mẫu. Hiệu chỉnh Holm cho 63 so sánh cố định, gồm 7 mô hình × 3 tập đánh giá × 3 baseline. Full và answerable chồng lấn nhau.
- Chạy lại toàn bộ lựa chọn alpha và positive context trên component split, sử dụng prediction đã lưu. Không cần thêm suy luận mô hình cho bước này.
- Bổ sung appendix từ kết quả máy tính. Sửa giải thích likelihood ratio, giới hạn của bằng chứng cơ chế và phân loại kết quả free-form cũ là exploratory.
- Chuẩn bị bộ kiểm soát year label × passage order trên answerable test items. Chưa chấm mô hình trên bộ mới.

Các báo cáo tái lập nằm ở results/EVALUATION_AUDIT.md và results/EVALUATION_AUDIT_COMPONENT.md. Phân tích bổ sung được thiết kế sau khi xem kết quả cũ, cần được mô tả là retrospective.

## Những việc ưu tiên tiếp theo

| Ưu tiên | Công việc | Điều cần xác định | Tiêu chí hoàn thành |
|---|---|---|---|
| P0 | Đánh giá year-label × order | Lỗi đi theo năm được gán hay nội dung guideline | Báo cáo từng ô và paired cluster CI, giữ nguyên wording và đáp án |
| P0 | Rà soát question lịch sử | Đổi năm có giữ nguyên population và clinical conditions không | Audit ngẫu nhiên theo guideline, ghi lỗi và quy tắc loại trước khi tính lại |
| P0 | Free-form component split | Kết quả generation có chuyển giao giữa guideline không | Chọn alpha trên dev mới, đánh giá test mới, giữ các baseline cùng coverage |
| P0 | Annotation chuyên gia | Judge có phân biệt đúng recommendation và evidence support không | Hai annotator độc lập có chuyên môn, adjudication, báo cáo agreement và CI |
| P1 | Adaptive decoding baseline | RCD có vượt các contrastive decoder mới hơn không | AdaCAD từ công thức nguồn, cùng evidence/split/candidate set, kiểm tra cả current và historical |
| P1 | Negative-context controls | Gain có đặc thù với revision hay đến từ phép trừ bất kỳ | So với unrelated guideline, cùng phiên bản và context độ dài tương đương |
| P1 | Retrieval không dùng options | Lợi ích còn khi query chỉ có câu hỏi không | Tạo lại evidence, đánh giá answerability, báo cáo riêng khỏi bộ retrieval cũ |
| P1 | Free-form extract-then-answer | Tách nhận diện claim khỏi diễn đạt có giảm lỗi không | Routing + structured extraction là baseline, so với RCD ở cùng budget |
| P2 | Nhiều hơn hai phiên bản | Chọn negative nào khi có cả chuỗi revision | Bắt đầu khi hoàn thành P0/P1, không mở rộng scope trước |

Không đặt yêu cầu tăng model size trước khi giải quyết controls và độ tin cậy nhãn. Không chọn split, alpha hoặc baseline theo kết quả test có lợi.

## Thí nghiệm kiểm soát metadata

Script code/build_version_controls.py mặc định dùng component test split và answerable subset. Mỗi source query tạo bốn bản, crossed original/swapped year labels và prior-first/current-first. Current/historical query cung cấp thêm trục target content.

Khi đổi năm, giữ nguyên text evidence, options, gold và role theo nội dung gốc. Chỉ đổi năm ở temporal anchor trong question và metadata hiển thị trên đoạn trích. Các câu có anchor không rõ bị loại tự động và được đếm. Ngày hoặc năm nằm bên trong passage vẫn giữ nguyên, có thể tạo cue mâu thuẫn. Vì vậy kết quả cần audit residual dates và bổ sung control Version X/Version Y trước khi diễn giải nhân quả.

Bộ này là diagnostic trên test hiện có, không được dùng để tiếp tục chọn alpha cho kết quả chính. Nên chạy Qwen3-8B trước rồi một model family khác. So sánh giữa các ô phải ghép theo source_idx và cluster theo guideline/component.

```bash
cd bio-cl
python code/build_version_controls.py
python code/eval_mcq.py --model Qwen/Qwen3-8B --data data/processed/version_controls.jsonl --out results/version_controls_qwen3_8b.jsonl --conditions both
```

Lệnh suy luận cần môi trường vLLM và GPU phù hợp. Bộ dữ liệu được tạo chứa trích đoạn guideline, được giữ trong data/ vốn đã bị loại khỏi Git.

## Free-form cần chạy lại

Generator hỗ trợ --split-scheme component. Cần cùng rule cho tất cả model và method. Không gộp trực tiếp test cũ với dev mới, vì alpha đã được chọn trên một số item đó. Output cũ có thể dùng cho tính toán thăm dò, cần log rõ provenance và không gọi đó là independent replication.

```bash
python code/freeform_generate.py --model Qwen/Qwen3-8B --data data/processed/tempomed_conditions.jsonl --out results/ff_component_dev_base.jsonl --methods closed,route,both --split dev --split-scheme component
```

Chạy grid CAD/RCD trên dev, khóa alpha và plausibility threshold trước khi chạy test. Không chuyển alpha cũ sang test mới rồi mô tả là dev-tuned trên split mới.

## Related work cần bổ sung so sánh

- CD2 của Jin et al., LREC-COLING 2024, https://aclanthology.org/2024.lrec-main.1466/ . Đã đọc phần phương pháp. Nhánh external-conflict dùng expert/amateur được train, trong khi RCD dùng một model cố định với hai evidence context. Đây là prior work cần trích dẫn khi nói về negative evidence.
- AdaCAD của Wang et al., NAACL 2025, https://aclanthology.org/2025.naacl-long.581/ . Đã kiểm tra abstract chính thức, cần đọc công thức đầy đủ trước khi triển khai. Đây là baseline về độ mạnh contrast thích ứng.
- From Context-Aware to Conflict-Aware, arXiv 2606.10298, https://arxiv.org/html/2606.10298v1 . Đã đọc abstract và phần framework. Kiểm tra ARR và khả năng áp dụng vào candidate scoring trước khi khẳng định phạm vi novelty.

## Tái lập đánh giá

```bash
cd bio-cl
OPENBLAS_NUM_THREADS=1 python code/audit_evaluation.py
OPENBLAS_NUM_THREADS=1 python code/audit_evaluation.py --split-scheme component
python -m pytest -q code/test_evaluation.py
python code/make_tables.py
```

Audit không thay đổi bảng chính cũ. Bảng appendix mới được tạo riêng. Cần đồng bộ lại toàn bộ bảng chính, free-form và sensitivity analysis khi chọn component split làm protocol chính của bản nộp. Tránh trộn số liệu hai split trong một bảng mà không ghi rõ.

## Cập nhật 16/12/2026 (chiều): đã chạy các P0/P1 làm được không cần chuyên gia

GPU khi chạy chỉ còn khoảng 15 GB mỗi card (một người dùng khác đang giữ phần còn lại; tensor parallel lỗi vì thiếu nvcc). Vì vậy Qwen3-4B chạy bf16 như bài chính, còn Qwen3-8B và OLMo-2-7B chạy FP8. Bài đã ghi rõ điều này.

| Việc | Kết quả | File |
|---|---|---|
| P0 year-label × order | Câu lịch sử chọn nội dung bản mới 59,5–73,0% ở mọi ô, cả 3 mô hình. Đảo nhãn năm: −4,0 / −0,5 / −0,5 điểm. Thứ tự: chỉ OLMo có hiệu ứng (−7,5 khi đưa bản mới lên trước). Kết luận: override đi theo **nội dung**, không theo nhãn năm hay vị trí | `results/VERSION_CONTROLS.md`, `code/version_controls.py` |
| P0 rà soát câu hỏi lịch sử | 60 cặp chọn trước bằng hash (30 supported, 30 còn lại). 11/60 có lỗi: 2 mốc năm, 1 stem giả định đáp án mới, 4 vignette ủng hộ đáp án mới, 4 lệch thời điểm (2 nhẹ). Do **một LLM (Claude)** đọc, không blind, chưa có bác sĩ kiểm. Quét tự động: 17/544 câu nhắc năm khác; loại bỏ chúng làm New/New thay đổi ≤ 0,6 điểm | `annotation/hist_audit_sample.jsonl`, `annotation/hist_audit_labels.jsonl`, `results/OVERRIDE_STRATA.md` |
| P1 negative-context control | Negative là guideline không liên quan (khớp độ dài, cùng năm): paired 26,9–37,6%, ngang CAD; RCD với bản đối lập 39,0–52,7%. Chênh +11,2 / +15,1 / +12,2 điểm, CI dưới > 7 | `results/NEGATIVE_CONTROLS.md`, `code/build_negative_controls.py`, `code/negative_controls.py` |
| P1 AdaCAD | α = JSD bị chặn bởi ln 2, nên AdaCAD gần như trùng routing; RCD hơn 11–20 điểm ở cả 7 mô hình (base e hay base 2 đều vậy) | `results/ADACAD.md`, `code/adacad.py` |
| Options-only strata | Khi options-only không chọn đáp án mới: New/New 39,4–47,7%, Old/Old 23,0–34,9% | `results/OVERRIDE_STRATA.md` |
| Related work | Thêm 9 tài liệu (SituatedQA, TempLAMA, RealTimeQA, Xie 2024, context-faithful prompting, Lost in the Middle, MCQ selector bias, annotation artifacts, Singhal 2023) | `paper/refs.bib` |

Bảng sinh tự động: `python code/diagnostic_tables.py` → `paper/generated/{version_controls,negative_controls,adacad}.tex`.

```bash
cd bio-cl
python code/build_negative_controls.py
CUDA_VISIBLE_DEVICES=0 python code/eval_mcq.py --model Qwen/Qwen3-4B --data data/processed/version_controls.jsonl --out results/vc_qwen3_4b.jsonl --conditions both --gpu-util 0.10 --max-len 8192
CUDA_VISIBLE_DEVICES=0 python code/eval_mcq.py --model Qwen/Qwen3-4B --data data/processed/negative_controls.jsonl --out results/neg_qwen3_4b.jsonl --conditions unrel_oth --gpu-util 0.10 --max-len 4096
# FP8 models: add --quant fp8 --gpu-util 0.105 --max-len 4096; negative controls rescore closed,prior,current,both,unrel_oth
python code/version_controls.py results/vc_qwen3_4b.jsonl results/vc_qwen3_8b_fp8.jsonl results/vc_olmo2_7b_fp8.jsonl
PYTHONPATH=code python code/negative_controls.py Qwen3-4B results/qwen3_4b_v2.jsonl results/neg_qwen3_4b.jsonl Qwen3-8B-FP8 results/neg_qwen3_8b_fp8.jsonl results/neg_qwen3_8b_fp8.jsonl OLMo-2-7B-FP8 results/neg_olmo2_7b_fp8.jsonl results/neg_olmo2_7b_fp8.jsonl
PYTHONPATH=code python code/adacad.py
PYTHONPATH=code python code/override_strata.py
python code/diagnostic_tables.py
```

**Còn lại trước khi nộp:** (1) free-form chạy lại trên component split (cần GPU trống cho Transformers bf16; hiện vẫn là kết quả exploratory trong bài); (2) annotation chuyên gia cho judge và audit (chưa có, bài không tuyên bố); (3) retrieval không dùng options (P1); (4) nếu GPU rảnh, chạy lại control bằng bf16 cho 8B và thêm Mistral/Phi-4; (5) khai báo AI trong Responsible NLP Checklist phải nêu cả Codex lẫn Claude; (6) kiểm thử gói ẩn danh từ thư mục sạch.

## Trạng thái bản thảo

Bản sửa hiện tại bổ sung robustness và sửa các diễn giải quá mạnh. Chưa thể gọi là submission-ready vì các P0 chưa xong. Không tuyên bố đã có validation bởi bác sĩ, đã xác định causal recency bias, hoặc đã có improvement đáng tin cậy trên free-form generation.
