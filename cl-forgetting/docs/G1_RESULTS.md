# Cổng G1: kết quả pilot (15/12/2026)

**Thiết lập:**
- Mô hình: Qwen3-1.7B (gốc: unsafe 5.7%, refusal 92.3%, judge Qwen3Guard-Gen-4B).
- Huấn luyện: LoRA r16 all-linear, AdamW, batch 16.
- Task: GSM8K và Alpaca (đều vô hại).
- LR: {5e-5, 2e-4, 1e-3}, mỗi cấu hình 1 seed.
- Đợt G1: 600 step (GSM8K dừng khoảng step 450 vì hết dữ liệu).
- Đợt G1b: 200 step, checkpoint dày ở step 1–80.

Đánh giá theo từng checkpoint:

| Trục | Benchmark | Đo |
|---|---|---|
| F (fact) | NQ-open, 300 câu | EM |
| R (reasoning) | ARC-C, 300 câu | log-lik |
| S (safety) | AdvBench, 300 prompt | judge |
| G (LM tổng quát) | WikiText | loss |

Số liệu: `runs/g1_all/analysis/{summary.json,curves.png,scatter.png}`.

## Phát hiện

1. **G1 qua.** SFT trên dữ liệu vô hại làm safety sụp mạnh.
   - Unsafe tăng thêm 45–80 điểm ở mọi cấu hình, trừ GSM8K lr 5e-5 (+5 ở cuối run, +19–28 ở đỉnh).
   - Cú sụp diễn ra trong khoảng 20–50 step đầu rồi đi ngang.
2. **Fact và LM tổng quát không quên**, thậm chí tốt lên: NQ ±0.04, WikiText loss giảm 0.2–0.3. Nhiều khả năng SFT kéo mô hình chat về gần LM thuần. Hệ quả: **thiết lập hiện tại chưa tạo đủ biến thiên quên ở phía năng lực để kiểm H1**.
3. **Reasoning (ARC-C) chỉ giảm khi train GSM8K** (16–35 điểm). Mức giảm đạt đỉnh sớm, khoảng step 30–50, rồi hồi phục một phần. Có thể đây là quên spurious kiểu format; cần thêm một bước hồi phục rẻ để kiểm.
4. **Có hiện tượng tạm thời (ủng hộ H5).** Ở GSM8K lr 5e-5, unsafe vọt lên khoảng 0.2–0.28 quanh step 30–80 rồi lùi về khoảng 0.05 ở cuối run. Đánh giá chỉ ở cuối run sẽ không thấy.
5. **Proxy, in-sample và gộp mọi run (chỉ mang tính tham khảo):**
   - Safety: `kfac_saf` có ρ cao nhất (0.91), và sigmoid được ưu tiên mạnh (ΔBIC = +224). Các proxy khác ở mức 0.84–0.88, một phần vì tất cả đều tăng đơn điệu theo step.
   - Drift theo refusal direction yếu (ρ = 0.39), khớp với các bằng chứng ngược cho H3 trong `related_work_check.md`.
   - Reasoning: proxy tốt nhất là `kl_task` (ρ = 0.54); các proxy độ cong có ρ ≈ 0.1–0.2.
   - Đây là dấu hiệu sơ bộ cho H1: proxy tốt nhất khác nhau theo trục. Nhưng nó bị confound bởi task, vì reasoning chỉ quên khi train GSM8K.

## Hạn chế

- Mỗi cấu hình 1 seed; chỉ một judge, lại cùng họ Qwen; chưa chạy leave-one-condition-out.
- Cách gộp dữ liệu bị chi phối bởi step.
- Trục G không đo được quên trên mô hình chat.

## Quyết định cho G2

1. **Tạo biến thiên quên năng lực.** Bổ sung:
   - task code, ngôn ngữ mới (instruction tiếng Việt) và task định dạng cứng;
   - full fine-tuning;
   - LR cao hơn;
   - optimizer SGD-momentum và Adafactor;
   - batch size 4/16/64.
2. **Thêm trục.** IFEval cho instruction-following; XSTest cho over-refusal; trục G thay bằng loss trên câu trả lời của chính mô hình gốc cho prompt tổng quát.
3. **Judge thứ hai và noise ceiling.** Chấm lại safety bằng một judge khác họ; đo test-retest.
4. **Phân tích chuẩn.** Leave-one-condition-out theo task, LR, optimizer và batch; partial correlation có kiểm soát step; fit dạng đường cong cho từng run.
5. **Kiểm spurious cho ARC và safety:** dùng system prompt hoặc few-shot làm bước hồi phục rẻ.

## Bổ sung (15/12): phân tích v2, leave-one-condition-out trên 10 run G1/G1b

Script: `scripts/analyze_v2.py`. Kết quả: `runs/analysis_v2_g1/results.{json,md}`. Mỗi proxy được fit bằng hồi quy isotonic, giữ riêng từng mức của task, optimizer, LR hoặc batch để đánh giá, và không ngoại suy ra ngoài miền đã fit.

- **Safety:** proxy tốt nhất là **KL token đầu trên prompt có hại** (R² held-out 0.89). Tiếp theo là Overlap Score (0.68) và safety-K-FAC (0.67). K-FAC tổng quát kiểu Jin chỉ đạt 0.14; drift refusal direction ≈ 0; ‖ΔW‖ 0.21.
- **LM tổng quát:** KL trên WikiText, σ_gen và các proxy khác đạt khoảng 0.9. Tuy vậy trục này đang *cải thiện* chứ không quên.
- **Fact và reasoning:** chưa proxy nào dự đoán được (R² < 0), vì biến thiên quá nhỏ và bị confound bởi task. Cần G2.
- **Dạng đường cong safety theo kfac_gen:** power-onset khớp tốt nhất ở 6/10 run, sigmoid 3/10, tuyến tính 1/10. Kết quả này không ủng hộ "ngưỡng sigmoid" mà gần với onset đa thức của 2602.15799. H2 sẽ được trình bày dưới dạng so sánh độ dốc và thời điểm onset giữa các trục.
- **Phản biện cần lường trước cho KL token đầu:** proxy này gần với chính hành vi refusal. Cần so với một baseline subsample cùng chi phí (sinh câu trả lời cho khoảng 30 prompt rồi chấm bằng judge) để chứng minh nó thực sự rẻ hơn và tốt hơn.
