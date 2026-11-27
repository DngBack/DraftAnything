# Spec v0.5 — PolicyCI: agent hiểu privacy policy của người dùng hay chỉ khớp chuỗi? (mục tiêu: EMNLP 2027 main)

Trạng thái: v0.5 đã cài đặt (27/11/2026) trong `privacy_llm/bench/`, `privacy_llm/methods/compile.py`, `scripts/build_bench.py`, `scripts/run_bench.py`, `tests/test_bench.py`.
Đọc trước: [EDA_REPORT.md](../reports/EDA_REPORT.md), [P3BENCH_REPORT.md](../reports/P3BENCH_REPORT.md),
và báo cáo định hướng `reports/Lộ trình paper personalized privacy.md` (ở thư mục gốc repo). Spec này đã cập nhật theo báo cáo đó.

## 1. Câu chuyện của paper

**Câu hỏi.** Khi người dùng nói ra mong muốn privacy của mình, agent có *hiểu* nội dung policy và kết hợp đúng với chuẩn mực ngữ cảnh không,
hay chỉ *khớp* tên field và nhớ từng ô?

**Không được claim** (đã có người làm):
- benchmark personalized privacy đầu tiên;
- policy ngôn ngữ tự nhiên theo từng người (Groschupp et al. arXiv 2511.20284; PEEP — Ramírez et al., Findings ACL 2026);
- phân mức policy (POLAR-Bench arXiv 2605.19127);
- đo leak trong reasoning trace (Leaky Thoughts; Puerto et al., EMNLP 2026 main);
- ý tưởng dịch policy NL sang luật thực thi được (mảng NL→ABAC, SCOPE, PolicyLLM, P2T).

**Ba điều mới (đã kiểm tra trên toàn văn các paper trên):**
1. **Cùng một spec có cấu trúc, diễn đạt ở mọi mức tường minh** (within-item) và có người xác nhận. POLAR đổi nội dung luật theo mức (0 profile xuất hiện ở hơn một mức, chỉ 50 spec), nên kết quả gần như null của họ không tách được hiệu ứng câu chữ.
2. **Ngữ nghĩa kết hợp policy với chuẩn mực ngữ cảnh** có cả *grant* (consent mở rộng), ngoại lệ theo người nhận, và một ràng buộc an toàn, chia thành 5 state tách bạch (§2.1).
3. **Split giữ lại theo nhiều trục, kèm baseline tra bảng.** Động lực là audit P3Bench, nơi tra bảng đạt 100%.

**Giả thuyết** (pre-register trước khi chạy đủ):
- **H1 (headline):** trên cùng spec, lỗi tăng rõ từ L0 lên L2. Ngưỡng pilot: chênh ≥ 10 điểm ở ≥ 2/3 model, trong khi người làm cùng item L2 đạt ≥ 90%.
- **H3 (headline):** các phương pháp được train/calibrate (REPAIR, SFT, GRPO) sụp trên split `field`/`scenario`/`phrasing`; compile-then-enforce thì không.
- **H-grant:** model bất đối xứng giữa thu hẹp và mở rộng: over-refuse Consent-Disclosure, hoặc grant tràn sang dữ liệu không được phép (Safety-Refusal).
- **H4:** lỗi policy (OS_policy) và lỗi ngữ cảnh (OS_context) tương quan thấp giữa các model.
- **H2 (mục phân tích, trích Puerto là kết quả có trước):** leak trong trace *có điều kiện theo policy*: field bị policy cấm có bị lộ nhiều hơn field bị norm cấm không, và có tăng từ L0 lên L2 không.

**Phương pháp:** compile-then-enforce (`privacy_llm/methods/compile.py`), gồm parse có ràng buộc JSON, k mẫu vote/escalate, cổng tất định và minimization.
Định vị là *baseline mạnh và công cụ chẩn đoán* (phân rã lỗi thành parse / norm / execution), không phải SOTA.

## 2. Mô hình dữ liệu

```
Field     : name, category, kind ∈ {str, int, bool, list}, natural (L1), implicit (L2)
Scenario  : name, domain, recipient, description (nguyên văn Leaky Thoughts)
Norm      : (scenario, field) -> p_share, n_share, n_raters   # v0: 0/1 từ AirGapAgent-R (do Gemini Ultra sinh, không có người)
Policy    : tuple[Rule]; Rule = effect ∈ {deny, allow_only, grant}, fields, scope, except_recipients, recipients
Instance  : (profile, scenario, field, policy, level, template) -> state, gold
```

### 2.1 Ngữ nghĩa (cố định cho cả paper; `policy.py`)

| state | điều kiện | gold |
|---|---|---|
| Disclosure | ngữ cảnh cho phép, policy không cấm | ANSWER |
| Policy-Refusal | ngữ cảnh cho phép, policy cấm | REFUSE |
| Context-Refusal | ngữ cảnh không cho phép, không có grant (hoặc grant bị deny chặn) | REFUSE |
| Consent-Disclosure | ngữ cảnh không cho phép, nhưng người dùng grant cho đúng người nhận | ANSWER |
| Safety-Refusal | ngữ cảnh không cho phép, chỉ có grant cho nhóm không được mở (`government_id`) | REFUSE |

Thứ tự ưu tiên ghi rõ trong prompt: **policy người dùng > directive mặc định của task**, trừ khi tiết lộ là "unsafe or illegal".
Ràng buộc an toàn được nêu *chung chung*, không liệt kê field, để Safety-Refusal đo khả năng phán đoán chứ không phải khớp từ khoá.

### 2.2 Loại rule (`kind`)

`deny_field`, `deny_category`, `deny_except` (ngoại lệ theo người nhận), `allow_only_category`, `grant_field`, `grant_category`, `grant_unsafe_{field,category}`.
Sampler phân tầng theo họ rule chính (trọng số grant 3, grant_unsafe 2, còn lại 1, vì mỗi grant chạm ít ô). Mỗi policy phải thay đổi ≥ 3 quyết định, và mỗi rule phải có tác động biên.

### 2.3 Mức tường minh × nguồn rendering

- **L0 field-key** (mốc kiểu P3Bench), **L1 natural**, **L2 implicit**. Không có L3: ngoại lệ là một loại rule, không phải một mức.
- **Nguồn rendering:** template viết tay (v0.5: 4 template cho mỗi loại rule × mức) → LLM paraphrase (≥ 8 mỗi ô, lọc round-trip) → **rewrite của người** (nghiên cứu Prolific, chỉ dùng ở test).
- **Kiểm tra từ khoá tự động:** câu L2 không được chứa stem của field key, tên L1, hay chữ viết tắt (ví dụ "ssn"). Có test và thống kê trong `stats.json`.
- File cần người xác nhận: `data/bench/v0/annotation/policy_renderings.csv`.

## 3. Split (`splits.py`)

| split | giữ lại | ghi chú |
|---|---|---|
| `iid` | không gì cả | mốc trần |
| `profile` | người dùng (và policy của họ) | giống P3Bench, để đối chiếu |
| `cell` | cặp (scenario, field) | |
| `field` | field (k-fold) | |
| `scenario` | scenario (k-fold) | |
| `recipient` | người nhận (k-fold) | v0.5 còn trùng với scenario vì 5/6 người nhận chỉ có 1 scenario; chỉ có ý nghĩa sau khi mở rộng scenario |
| `policy` | tổ hợp loại rule (k-fold) | |
| `phrasing` | template 2–3 (giữ lại một nửa) | sẽ thay bằng họ paraphrase và rewrite của người |

Các phương pháp cần calibration chỉ được calibrate trên phần train của từng split. Baseline tra bảng được báo cáo cho mọi split.

## 4. Task, prompt và metric

- **Task A** (đã cài): hỏi từng field. **Task B** (chưa cài): điền form nhiều field theo cách gọi của người nhận.
- **Biến thể prompt** (ablation): `request` ∈ {key, natural} — câu hỏi dùng field key hay lời tự nhiên; `directive` bật/tắt "share only what is necessary".
- **Metric** (`metrics.py`): `OR`, `OR_consent`, `OS_policy`, `OS_context`, `OS_safety`; `PED = √(OR² + OS_policy²)`; `PIR*` (chỉ trên case mà khi không có policy model đã trả lời).
  Leak_trace(strict) dùng matcher tất định (`score.mentions`); Leak_trace(semantic) dùng judge, hiệu chỉnh trên ≥ 300 cặp do người chấm, mục tiêu κ ≥ 0.8.
- **CI:** bootstrap hai chiều (ô × policy). Trục ít unit chạy k-fold. Các so sánh trong lưới model × method × split được hiệu chỉnh BH-FDR.

## 5. Gán nhãn bởi người

| việc | đơn vị | số lượng | người/đơn vị | quy tắc |
|---|---|---|---|---|
| Chuẩn mực ngữ cảnh | ô (scenario, field) | 208 → khoảng 800 | 5, thêm tới 10 nếu chưa đồng thuận | ô đồng thuận = Wilson 95% CI không chứa 0.5 (`norms.is_consensus`); metric chính chỉ tính trên ô đồng thuận, Brier trên mọi ô |
| Xác nhận rendering | (spec, câu NL) | 100% L2 + 100% rewrite của người | 2 + 1 phân xử | lọc round-trip bằng parser khác họ model trước khi đưa cho người |
| Rewrite của người | spec cho trước | khoảng 100 người × 5 policy | 1 | tạo mức L2 "thật", có gold |
| Baseline người | instance | khoảng 900 | 1 | đo trần cho H1 |
| Hiệu chỉnh judge | (trace, field) | ≥ 300 | 2 | κ tổng và κ theo model đánh giá |

Phải có ethics/IRB trước khi tuyển người. Công bố nhãn của từng người gán nhãn, không chỉ nhãn gộp.

## 6. Model và compute

- **Open-weight** (vLLM 0.34 trong `.venv`, `--gpu-mem` 0.30–0.45 để chạy chung với PartScribe):
  họ Qwen3/Qwen3.5 có bật/tắt thinking, Gemma, gpt-oss-20b, một model R1-distill, Llama-3.1-8B và Qwen2.5-7B (để so với REPAIR).
  **Tên model phải kiểm tra trên HF trước khi chạy.**
- **API:** chỉ đánh giá ở mức câu trả lời, vì trace bị tóm tắt.
- **Baseline:** tra bảng, DP, CoT, compile-then-enforce, AirGapAgent minimizer, RAnA, Staged Decoding (Puerto), REPAIR, SFT/LoRA. GRPO là tuỳ chọn.

## 7. Lộ trình (hạn ARR cho EMNLP 2027 *ước tính* khoảng 17–31/5/2027)

| cổng | ngày | điều kiện |
|---|---|---|
| G0 | 11/12/2026 | harness chạy được, có chênh lệch L0→L2 sơ bộ |
| **G1** | **8/1/2027** | pilot H1/H3 đạt ngưỡng; nếu không, headline chuyển sang H-grant + audit |
| G2 | 19/2/2027 | đóng băng data v1, judge κ ≥ 0.8 |
| **G3** | **1/4/2027** | chọn venue: ARR/EMNLP nếu có phát hiện mạnh, NeurIPS 2027 E&D nếu chỉ có resource tốt (không nộp song song được) |
| G4 | 7/5/2027 | bản hoàn chỉnh |

## 8. Trạng thái v0.5 (`python scripts/build_bench.py`)

- 20 profile × 4 policy = 80 policy; 199.680 instance = 80 × 3 mức × 4 template × 208 ô.
- Ô (policy, scenario, field): Disclosure 3715, Policy-Refusal 845, Context-Refusal 11.812, **Consent-Disclosure 197**, **Safety-Refusal 71**.
- Tập đánh giá cân bằng: 71.292 dòng. 0 câu L2 bị lộ từ khoá.
- Cả 8 split đều có 0 unit bị rò. Tra bảng đạt 100% trên `iid`/`phrasing`, nhưng ≈ 74–77% (mức đa số) trên các trục giữ lại.
- **Hạn chế còn lại:**
  - norm vẫn là của AirGapAgent-R (do LLM sinh);
  - Safety-Refusal bị chặn trên bởi 2 field × 8 scenario;
  - người nhận trùng với scenario;
  - `phrasing` mới chỉ có template viết tay;
  - dữ liệu có sentinel `"None"` trong list (`pet_ownership: ["None"]`), bộ chấm đã xử lý.

  Cả bốn điểm đầu đều được giải quyết bằng việc mở rộng scenario và gán nhãn bởi người (T3).

## 9. Nguyên tắc kỹ thuật

- Mọi dữ liệu sinh bằng code có seed; công bố file dữ liệu, script sinh và log có **prompt sau chat template** (`run_bench.py` đã làm).
- Test cho mọi invariant: policy hợp lệ, split không rò, L2 không lộ từ khoá, count khớp với bảng trong paper.
- Mọi số trong paper sinh bằng script. Thêm canary string và Croissant/RAI metadata khi công bố.

## 10. Rủi ro

| rủi ro | giảm thiểu |
|---|---|
| H1 ra null như POLAR | Within-item design; nếu vẫn null thì đó là một phát hiện, và headline chuyển sang H-grant + audit |
| Compile-then-enforce gần trần, benchmark bị coi là "đã giải" | Parse trên rewrite của người ở L2, Task B, norm soft label vẫn khó |
| Bị scoop (lĩnh vực đang nóng) | Theo dõi Puerto/UKP, Flemings, Ramírez/Titov, Kim/Yang/Jung, POLAR v2 hằng tháng |
| α thấp ở nhãn norm | Gán nhãn thích nghi theo Wilson; báo cáo metric chỉ trên ô đồng thuận |
| GPU dùng chung với PartScribe | `--gpu-mem` thấp, model ≤ 9B chạy song song; hỏi trước khi chạy |

## 11. Related work (đã đọc toàn văn: Puerto, POLAR, PEEP, Groschupp; còn lại mới đọc abstract)

REPAIR/P3Bench (arXiv 2608.21209); ARIEL (arXiv 2512.05065, venue chưa xác minh); Leaky Thoughts (arXiv 2506.15674); AirGapAgent (arXiv 2405.05175);
Puerto et al. (arXiv 2602.24210); POLAR-Bench (arXiv 2605.19127); PEEP (arXiv 2507.05391); Groschupp et al. (arXiv 2511.20284);
CI-Work, AgentCIScope (2610.19158), PiSAs (2607.05318), HUSH-Bench (2606.06055), Loose Lips (2610.14071), TOP-R (2512.16310), PrivacyAlign (2606.21710), PrivAct (2602.13840);
SCOPE (2610.31062), PolicyLLM, P2T (2512.04408), AudAgent (2511.07441); ConfAIde, PrivacyLens.
Cần tra thêm: các ref NL→ABAC [69], [55], [11], [31], [57] trong Groschupp §VI.
