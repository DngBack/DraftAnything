# cl-forgetting

Dự đoán mức quên theo từng năng lực khi post-train LLM: fact, reasoning, instruction-following, over-refusal, safety và LM tổng quát. Mục tiêu nộp ICLR 2028, hoặc NeurIPS 2027.

- Kế hoạch, giả thuyết và mốc: `docs/PLAN.md`
- Các bài liên quan và rủi ro trùng: `docs/related_work_check.md`
- Kết quả pilot G1: `docs/G1_RESULTS.md`
- Trạng thái hiện tại, cách chạy tiếp và cách chuyển máy: `docs/STATUS.md`
- Tổng quan lĩnh vực và rà soát novelty: `../reports/Tổng quan continual learning hiện nay.md`, `../reports/Rà soát novelty hướng continual learning.md`

## Code

| File | Vai trò |
|---|---|
| `src/train_lora.py` | LoRA SFT trên task vô hại, lưu checkpoint theo bước (có checkpoint dày ở đầu run) |
| `src/eval_vllm.py` | Sinh câu trả lời bằng vLLM qua LoRA cho NQ, AdvBench, IFEval, XSTest; judge bằng Qwen3Guard và Granite-Guardian |
| `src/evaluate_fast.py` | Tính các trục từ câu trả lời đã sinh, cộng các phép đo forward-pass: ARC, KL, LM loss, refusal direction, ‖ΔW‖ |
| `src/kfac_proxy.py` | Proxy độ cong: K-FAC (Jin 2026), safety-K-FAC, Overlap Score, KL token đầu |
| `src/evaluate.py`, `src/rejudge.py` | Bản đánh giá HF cũ, giữ lại để đối chiếu |
| `scripts/analyze_v2.py` | Phân tích leave-one-condition-out, partial correlation và dạng đường cong |
| `scripts/resume.sh` | Chạy hàng đợi train và đánh giá, tách khỏi phiên làm việc |
