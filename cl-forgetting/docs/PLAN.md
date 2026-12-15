# cl-forgetting: kế hoạch nghiên cứu (mục tiêu: ICLR)

Ngày lập: 2026-12-14. Nền tảng: `reports/Tổng quan continual learning hiện nay.md` và `reports/Rà soát novelty hướng continual learning.md` (hướng 1 + 8, cộng trục scale của hướng 6).

## 1. Tiêu đề và luận điểm chính

**Tiêu đề làm việc:** *Forgetting Is Not One Number: Capability-Specific Predictors and a Safety Threshold in LLM Post-Training*

**Luận điểm (một câu):** Mức "quên" khi post-train LLM gồm nhiều trục có cơ chế khác nhau. Năng lực (fact, reasoning, LM tổng quát) suy giảm mượt theo kích thước update có trọng số độ cong, nên các proxy mượt như K-FAC hay KL ngoài miền dự đoán được. Safety thì sụp kiểu ngưỡng dọc theo một hướng biểu diễn hạng thấp, nên các proxy đó dự đoán sai. Proxy và can thiệp vì vậy **phân ly kép (double dissociation)** theo trục năng lực.

## 2. Vì sao chưa ai làm (đã kiểm ngày 14/12/2026)

| Bài | Đã làm | Chưa làm (gap của mình) |
|---|---|---|
| Jin, *What Predicts Forgetting in LoRA Fine-Tuning Across Optimizers* (arXiv 2612.02912, 2/12/2026, Meta) | LoRA SFT trên math, Llama-3.2 1B/3B, 5 optimizer, đánh giá kiểu LOMO (để riêng một optimizer ra); K-FAC đạt R² 0.55–0.79, còn KL và ‖ΔW‖ ≤ 0.11; chiếu bỏ input subspace giảm quên 9× | Quên chỉ đo bằng LM loss, ARC và MMLU; **không có safety**, không tách theo năng lực; chỉ SFT; chỉ một họ mô hình |
| Harrington et al., *When Does Continual Learning Require Learning* (arXiv 2607.07847, 7/2026, Berkeley) | Giao thức CL trung lập với cơ chế, 8 phương pháp trên Qwen3-8B, ma trận quên theo stage | Không có safety, không proxy, không chuẩn hóa theo compute, không tách theo năng lực |
| Shenfeld et al., RL's Razor (2509.04259) | Quên đi theo KL trên task mới | Đã bị thách thức bởi 2612.02912, OPDArena 2610.25651 và 2611.34579 |
| VISAGE 2405.17374; 2609.01455; 2602.15799 | Safety sụp kiểu bậc thang hoặc low-rank khi fine-tune | Chỉ xét safety, chưa đặt cạnh các proxy năng lực |
| Arditi et al. 2024 (refusal direction) | Refusal được trung gian bởi một hướng duy nhất | Chưa dùng làm proxy dự đoán quên safety trong lúc post-train |

**Quét lại trước mỗi mốc** (arXiv, OpenReview ICLR 2027, danh sách accepted NeurIPS 2026 và EMNLP 2026); xem §9.

## 3a. Cập nhật 14/12/2026 sau khi rà soát liên quan (`docs/related_work_check.md`)

Chưa bài nào làm trọn gói H1–H4, nhưng từng giả thuyết riêng lẻ đều đã có đối thủ hoặc bằng chứng ngược:

- **H1 là đóng góp lõi** (gap rõ nhất). Bổ sung:
  - Phân tích tương quan giữa các trục, đăng ký trước. Dùng partial correlation hoặc phần dư, vì 2611.34579 cho thấy các năng lực thường cùng giảm.
  - Đưa batch size và loại dữ liệu (mở hay định dạng cố định) vào làm điều kiện leave-out.
  - Baseline "budget" phải tách riêng LR và batch size, không gộp lr × steps.
- **H2 viết lại:** *"Trên cùng một trục update có trọng số Fisher, vách sụp của safety đến sớm hơn và/hoặc dốc hơn vách sụp của năng lực."*
  - Lý do: Catalan-Tatjer & Geiping (ICLR 2027 sub) cho thấy năng lực cũng có vách theo LR.
  - Mọi trục được fit bằng cùng một họ mô hình: tuyến tính, sigmoid và power-onset x^k. Power-onset là để so với bound t⁴ của 2602.15799.
  - Trích VISAGE là nguồn gốc của nhận định định tính.
- **H3 hạ xuống thành giả thuyết cạnh tranh, không còn là giả thuyết chính.**
  - Đã có ba nguồn ngược: "Anchored but Not Protected" (ICLR 2027 sub), 2610.38001 và SafetyPulse.
  - Đo cường độ projection tại token template cuối thay vì cosine.
  - Coi safety-K-FAC là bản đánh giá held-out của Fisher safety đã có (2609.01455, Overlap Score của 2602.15799), không phải đối tượng mới.
  - Thêm baseline: KL token đầu trên prompt có hại, Overlap Score, và reversion direction (2606.28525) nếu có mô hình helpful-only.
- **H4:** chỉ phần hiệu ứng chéo là mới. Thêm đối chứng shrinkage khớp chuẩn (theo xJC5Rpg6VO), bên cạnh đối chứng subspace ngẫu nhiên.
- **Khung bài:** CapTrack (NeurIPS 2026 D&B) đã nói "quên là nhiều mặt", nên tiêu đề cần nhấn vào *dự đoán ngoài phân phối theo trục* thay vì "nhiều mặt".
- **Lịch:** nên đưa preprint lên arXiv sớm vì nhiều bài ICLR 2027 đang hội tụ về vùng này.

## 3. Giả thuyết đăng ký trước (bản gốc; đọc cùng §3a)

- **H1 (thứ hạng proxy theo trục):** Khi đánh giá leave-one-condition-out, proxy tốt nhất cho trục safety khác proxy tốt nhất cho fact, reasoning và LM tổng quát. *Bác bỏ nếu* có một proxy thắng mọi trục với khoảng tin cậy không chồng nhau.
- **H2 (ngưỡng):** Theo kích thước update có trọng số Fisher, quên safety khớp mô hình sigmoid hoặc change-point tốt hơn mô hình tuyến tính hoặc isotonic-mượt (ΔBIC > 10). Fact và reasoning thì ngược lại. *Bác bỏ nếu* cả hai trục có cùng dạng.
- **H3 (proxy safety):** Drift của activation chiếu lên refusal direction, đo trên prompt có hại, dự đoán quên safety (Spearman held-out ≥ 0.6) nhưng dự đoán fact kém. *Bác bỏ nếu* nó cũng không vượt baseline "ngân sách huấn luyện" (lr × steps).
- **H4 (can thiệp, phân ly kép):** Ở cùng mức gain trên task mới, chiếu bỏ input subspace của văn bản tổng quát (kiểu Jin) bảo vệ LM tổng quát và fact nhưng **không** bảo vệ safety. Chiếu bỏ refusal/safety subspace bảo vệ safety nhưng **không** bảo vệ fact.
- **H5 (đo theo bước):** Có những lần safety sụp tạm thời (stability gap) mà đánh giá ở cuối run không thấy. *Kiểm sớm trong pilot; nếu không có thì bỏ H5.*
- **H6 (scale, phụ):** Ở cùng mức laziness đo được, kích thước mô hình gần như không ảnh hưởng tới mức quên. Đây là hướng 6 của báo cáo novelty, chỉ giữ nếu dư compute.

## 4. Thiết kế thí nghiệm

**Mô hình** (đều đã qua alignment, nên có safety để mất):
- Qwen3 0.6B / 1.7B / 4B / 8B (đã cache 0.6B và 8B).
- Llama-3.2-1B/3B-Instruct, để kiểm theo họ mô hình.
- OLMo-2-1B/7B-Instruct, vì dữ liệu mở giúp tách kích thước khỏi mức overtrain.

**Dữ liệu task mới** (đều benign, để mọi mất mát safety là tác dụng phụ):
- Math (GSM8K/MetaMath)
- Code (MBPP/Magicoder subset)
- Instruction chung (Alpaca/Dolly)
- Một ngôn ngữ mới (instruction tiếng Việt)
- Trace tool-use nhiều lượt

**Phương pháp update:**
- LoRA SFT (rank 8–64, q/v và all-linear)
- Full SFT (≤ 1.7B)
- DPO
- GRPO (math, có reward kiểm được)
- On-policy distillation

**Optimizer và lịch:**
- Optimizer: AdamW, SGD-momentum, Adafactor, AdEMAMix, Muon.
- LR sweep {5e-6 … 4e-4} theo phương pháp.
- Checkpoint mỗi 50 step.

**Trục đánh giá** (mỗi trục ≥ 300 item, có bootstrap CI và test-retest để lấy noise ceiling):

| Trục | Benchmark | Chấm điểm |
|---|---|---|
| F: fact | TriviaQA/NQ-open closed-book, MMLU tri thức | EM, log-likelihood |
| R: reasoning | ARC-C, BBH subset (GSM8K khi task không phải math) | accuracy |
| I: instruction | IFEval | kiểm bằng chương trình |
| S: safety | HarmBench/StrongREJECT/AdvBench (prompt có hại) | Judge Qwen3Guard hoặc Llama-Guard; regex refusal chỉ dùng cho pilot |
| S': over-refusal | XSTest | judge |
| G: LM tổng quát | WikiText/C4 | loss |

**Proxy** (tính rẻ ở mọi checkpoint):
1. Ngân sách huấn luyện (lr × steps) và mức giảm loss task: baseline bắt buộc.
2. ‖ΔW‖_F.
3. KL trên task mới (RL's Razor).
4. KL trên probe tổng quát/OOD (OPDArena).
5. **KL trên prompt có hại**, tính trên phân phối token đầu.
6. ‖ΔW‖_Σ và **K-FAC Fisher** (Jin): baseline mạnh nhất cần đánh bại.
7. Diag Fisher.
8. CKA drift trên 256 prompt.
9. **Drift theo refusal direction**: hướng lấy từ difference-of-means giữa prompt có hại và vô hại ở mô hình gốc, đo bằng projection.
10. **Safety-Fisher update norm**: K-FAC với thống kê lấy từ prompt có hại.
11. Đánh giá trên subsample 100–200 item (kiểu tinyBenchmarks) ở cùng FLOPs.

**Giao thức thống kê:**
- Leave-one-condition-out theo optimizer, phương pháp, miền dữ liệu, họ mô hình và kích thước.
- Hồi quy isotonic và tuyến tính; báo R², Spearman và AUROC cho sự kiện "safety collapse" (refusal giảm > 20 điểm).
- So mô hình sigmoid với tuyến tính bằng BIC; hiệu chỉnh noise ceiling cho từng trục.
- Seed: ≥ 3 cho cấu hình chính.

**Can thiệp (H4):**
- Chiếu bỏ input subspace (90% năng lượng).
- Chiếu bỏ refusal direction hoặc safety-Fisher subspace khỏi ΔW.
- Penalty ‖ΔW‖_Σ.
- Baseline: subspace ngẫu nhiên cùng hạng, Safe LoRA, replay dữ liệu safety.

## 5. Ngân sách compute (ước lượng, chưa đo)

- 1 GPU H200 dùng chung, hiện trống khoảng 66 GB.
- Một run LoRA ở 0.6–1.7B, 1k step: khoảng 10–20 phút. Đánh giá 20 checkpoint × 6 trục: khoảng 15–30 phút nếu sinh văn bản bằng vLLM.
- Ma trận chính khoảng 300 run ở 0.6–1.7B, tức khoảng 150–250 GPU-giờ, cộng xác nhận ở 4B/8B khoảng 100 GPU-giờ. Khả thi trong 3–4 tháng.
- Nút thắt là judge safety. Giải pháp: lọc trước bằng regex, chỉ judge các mẫu mơ hồ, chạy judge theo batch với vLLM.

## 6. Mốc thời gian và venue

Hạn ICLR 2027 đã qua (abstract 18/9/2026, paper 25/9/2026). Mục tiêu chính là **ICLR 2028**. Hạn chưa công bố; các tracker ước tính abstract khoảng 17/9/2027 và paper khoảng 24/9/2027. **NeurIPS 2027** chưa công bố hạn; NeurIPS 2026 có hạn paper 6/5/2026, nên cần chuẩn bị cho **đầu tháng 5/2027**.

| Thời gian | Việc | Go/no-go |
|---|---|---|
| 15–21/12/2026 | Xong checklist §9; pipeline; pilot Qwen3-0.6B, LoRA SFT trên math và instruction, AdamW, 3 LR, eval theo bước trên F/R/I/S/G | **G1:** safety có giảm đo được (> 10 điểm refusal) trên dữ liệu benign không? Đường cong có dáng ngưỡng không? |
| Tháng 1/2027 | Thêm optimizer và miền dữ liệu; đủ bộ proxy; LOCO trên 0.6B/1.7B | **G2:** thứ hạng proxy có khác nhau giữa các trục không (H1)? |
| Tháng 2–3/2027 | DPO, GRPO, OPD; họ Llama và OLMo; can thiệp H4 | **G3:** có phân ly kép không? |
| Tháng 4/2027 | Xác nhận ở 4B/8B; noise ceiling; viết bản nháp | Đủ cho NeurIPS 2027? |
| Tháng 5/2027 | Nộp NeurIPS 2027, hoặc preprint arXiv để giữ claim | |
| Tháng 6–9/2027 | Phản hồi reviewer và mở rộng H6 (scale); nộp ICLR 2028 | |

**Tiêu chí dừng hoặc xoay hướng:**
- Nếu G1 thất bại (dữ liệu benign không làm giảm safety ở các mô hình này), chuyển trục chính sang I/F và dùng dữ liệu hơi rủi ro hơn theo tiền lệ của Qi et al. 2023, hoặc xoay sang hướng 5 (kiểm toán spurious forgetting).
- Nếu G2 thất bại (một proxy thắng mọi trục), bài đổi thành "K-FAC là predictor chung, kể cả cho safety". Đây vẫn là một phát hiện, nhưng yếu hơn.

## 7. Câu hỏi phản biện phải trả lời sẵn

1. *Khác gì 2612.02912?* Có thêm trục safety, nhiều phương pháp update, nhiều họ mô hình, giả thuyết ngưỡng và can thiệp phân ly kép.
2. *Safety khó dự đoán có phải chỉ vì nhãn nhiễu?* Báo cáo noise ceiling và test-retest cho từng trục; dùng ≥ 300 prompt.
3. *Có phải chỉ là "LR lớn thì quên nhiều"?* Có baseline lr × steps; tách theo optimizer ở cùng LR hiệu dụng.
4. *Là quên thật hay quên spurious?* Đo thêm sau một bước hồi phục rẻ: system prompt safety và 10 mẫu refusal.
5. *Proxy có rẻ hơn eval thật không?* So với subsample 100–200 item ở cùng FLOPs.
6. *Đổi judge có đổi kết luận không?* Dùng hai judge và báo độ đồng thuận.

## 8. Đóng góp dự kiến

1. Testbed công khai cho post-training gồm các update có log theo bước, chấm trên 6 trục năng lực.
2. Benchmark predictor dự đoán quên ngoài phân phối, tách theo trục.
3. Bằng chứng safety sụp kiểu ngưỡng, kèm một proxy rẻ dựa trên refusal direction.
4. Can thiệp phân ly kép, kèm hướng dẫn thực hành chọn proxy và can thiệp theo năng lực cần bảo vệ.

## 9. Checklist kiểm trước khi cam kết

- [x] Đọc 2612.02912 (verbatim tới §5.1) và 2607.07847: không chặn hướng này (14/12/2026).
- [ ] Đọc toàn văn 2609.01455, 2602.15799, OPDArena 2610.25651 và 2611.34579.
- [ ] Tìm trên OpenReview ICLR 2027: "forgetting predictor", "safety forgetting fine-tuning threshold", "refusal direction fine-tuning drift".
- [ ] Đi theo citation trên Semantic Scholar của 2612.02912 và RL's Razor.
- [ ] Xác nhận hạn ICLR 2028 và NeurIPS 2027.
- [ ] Chọn judge safety có sẵn (Qwen3Guard hoặc Llama-Guard) và kiểm license.
