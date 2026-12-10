# Spec v0.1 — LatentVault: excess leakage beyond the authorized output (mục tiêu: EMNLP 2027)

Ngày: 30/11/2026. Kế hoạch tổng: [LATENTVAULT_PLAN.md](LATENTVAULT_PLAN.md).
Code: `privacy_llm/latent/`, `scripts/lv_*`. Test: `tests/test_leakage.py`.
Spec này **pre-register** định nghĩa và ngưỡng gate. Mọi thay đổi sau khi đã có số liệu phải ghi vào §8 kèm lý do.

## 1. Câu chuyện paper (bản làm việc)

**Câu hỏi.** Các phương pháp private inference cho LLM (che span, paraphrase, dχ-privacy, activation steering như PrivacyRestore) cho cloud biết bao nhiêu về dữ liệu riêng tư, **ngoài phần mà chính output nhiệm vụ đã lộ**?
Khi client yếu hơn cloud, ta đánh đổi utility lấy excess leakage tốt đến đâu?

**Đóng góp dự kiến:**
1. **Đo lường.** Định nghĩa excess leakage có điều kiện theo output được phép, kèm bộ ước lượng kẹp: cận dưới bằng attacker, cận trên bằng entropy cho kênh rời rạc. Audit PrivacyRestore và các baseline text.
2. **Lý thuyết.** Mệnh đề no-free-lunch (§3): kênh có excess leakage = 0 mà vẫn đủ thông tin thì tương đương local solving. Từ đó suy ra vùng có giá trị.
3. **Phương pháp.** Mã rời rạc theo task với cận bit không phụ thuộc attacker, tuỳ chọn ε-LDP. So sánh trên frontier.
4. **Benchmark.** Task có A thô và có khoảng cách tri thức giữa client và cloud.

**Không claim:** khái niệm declassification hoặc delimited release; loss adversarial có điều kiện; tách latent public/private (xem PLAN §2.1).

## 2. Threat model (Setting P)

- **Client:** tin cậy, năng lực tính toán hạn chế, giữ S (span riêng tư) và X (phần công khai).
- **Cloud:** honest-but-curious hoặc bị chiếm quyền. Nó sở hữu LLM và sinh output Y, nên **luôn biết Y**.
- **Được phép:** A = g(X, S, T), tức nội dung nhiệm vụ mà Y phải chứa (đáp án, hoặc nhãn thô như mức khẩn cấp hay hệ cơ quan).
- **Quan sát của attacker:** O = (q̂, kênh Z̃ client gửi lên, mọi activation và KV phía cloud, Y).
- **Kerckhoffs:** attacker biết mọi tham số công khai hoặc phía cloud, gồm encoder, codebook, restoration vector, tập head, adapter. Nó không biết S và nguồn ngẫu nhiên của client.
- **Ngoài phạm vi:** client bị chiếm quyền; giấu cả A khỏi cloud (cần MPC hoặc split inference); kênh thời gian và độ dài.

## 3. Mệnh đề

Ký hiệu: C = (X, T, π), A = g(S, C) nhận hữu hạn giá trị, Z = E(S, C, U) với U ⟂ (S, C).

**Mệnh đề 1 (no free lunch).**
- Nếu I(S; Z | A, C) = 0 thì P(Z | S, C) = P(Z | A, C).
- Nếu thêm E tất định thì Z = e(A, C) h.c.c.
- Hệ quả: mọi quyết định cloud đưa ra từ (Z, C) đều đạt được bởi giao thức "client gửi A", với cùng utility và cùng leakage I(S; O | C) = I(A; O | C).
- Nếu C chỉ gồm (T, π), client tự đọc được A từ Z bằng cách tra |A| codeword.

*Chứng minh.*
- I(S; Z | A, C) = 0 ⇔ Z ⟂ S | (A, C).
- A là hàm của (S, C), nên P(Z | S, C) = P(Z | S, A, C) = P(Z | A, C).
- Nếu E tất định: H(Z | A, C) = I(S; Z | A, C) + H(Z | S, A, C) = 0. ∎

**Hệ quả (vùng có giá trị).** Một kênh latent chỉ có thể vượt local solver cùng ngân sách khi chấp nhận excess leakage dương. Điều đó có ích khi:
- (i) client không tính được g, do thiếu tri thức hoặc capacity; hoặc
- (ii) g thay đổi lúc suy luận.

**Mệnh đề 2 (cận bit cho kênh rời rạc).**
- Nếu Z ∈ {1..K} và tất định theo (S, C): I(S; Z | A, C) = H(Z | A, C) ≤ H(Z | A, T) ≤ log₂K.
- Với randomized response K-ary R(Z) có tham số ε:
  - R thoả ε-LDP theo từng bản ghi;
  - I(S; R | A, C) ≤ I(S; Z | A, C) (data processing qua S → Z → R khi biết (A, C)).

*Chứng minh.*
- Z tất định nên H(Z | S, A, C) = 0, do đó I = H(Z | A, C).
- Điều kiện hoá giảm entropy, nên H(Z | A, C) ≤ H(Z | A, T).
- Phần LDP là tính chất chuẩn của K-RR (Kairouz et al. 2016). ∎

**Ghi chú.**
- Bit là trung bình trên phân phối. 1 bit vẫn có thể là đúng một thuộc tính nhạy cảm, nên luôn báo cáo thêm leakage theo từng thuộc tính chỉ định (§4).
- Ước lượng plug-in Ĥ(Z | A, T) có sai số. Dùng hiệu chỉnh Miller–Madow và báo cáo cùng CI bootstrap.

## 4. Metric (cài trong `privacy_llm/latent/leakage.py`)

| Tên | Định nghĩa | Vai trò |
|---|---|---|
| recall@\|S\| | Lấy top-\|S_i\| loại span theo điểm attacker, tính tỉ lệ trúng span thật, trung bình trên các mẫu có \|S\| > 0 | Leakage dạng thao tác |
| micro-AUC | AUC trên mọi cặp (mẫu, loại) | Bổ trợ |
| ELA_acc | metric(D_latent) − metric(D_base) | Như đề xuất gốc |
| ELA_bits(j) | CE(D_base) − CE(D_latent), bit/mẫu | Cận dưới I(S_j; Z \| A, C) khi base là Bayes-tối ưu |
| Ĥ(Z \| A, T) | Plug-in, Miller–Madow | Cận trên (Mệnh đề 2) |
| A-only base | `CountPosterior`: p(loại \| A) đếm trên train | Base cho dữ liệu tổng hợp |

- **Base attacker luôn thấy (A, q̂).** Cloud thấy q̂ một cách hợp lệ.
- **Latent attacker** thấy thêm kênh quan sát.
- **Báo cáo:** max theo attacker trên mỗi kênh, bootstrap 1000 lần theo mẫu, 3 seed.
- **Bộ attacker:**
  - A1: probe có điều kiện;
  - A2: phân rã trên codebook công khai;
  - A3: inversion khi biết encoder;
  - A4: tự verbalize (Patchscopes);
  - A5: attacker trên output;
  - A6: attacker trên q̂.

## 5. Dữ liệu và task

- **Pri-DDXPlus / Pri-NLICE / Pri-SLJA** (`external/privacyrestore`, commit 099ee08): dùng cho audit. A gồm đáp án gốc, và với DDXPlus thêm A thô qua `privacy_llm/latent/ddxplus.py`:
  - `sys` = chương ICD-10;
  - `urg` = severity ≤ 2;
  - `sev` = severity 1–5.
- **D1 DDXPlus-coarse:** từ DDXPlus gốc (`data/raw/ddxplus`, figshare 20043374, 49 bệnh lý).
- **D2 Pri-MedQA:** xem PLAN §6 (C1–C3 kiểm ở tuần 5–6).

## 6. Ngưỡng gate (pre-registered)

| Gate | Điều kiện |
|---|---|
| G1 (audit) | Trên ≥ 2/3 cấu hình {NLICE (A gốc), SLJA (A gốc), DDXPlus (A = `sys` hoặc `urg`)}, attacker mạnh nhất trên meta vector *released* vượt base (A, q̂) ≥ 15 điểm recall@\|S\|. **Và** cấu hình `client_faithful` có MC1 thấp hơn `released` ≥ 10 điểm. |
| G2 (tách được) | LEACE trong từng lớp A giảm ELA ≥ 50%, trong khi MC1 giảm ≤ 2 điểm, trên ít nhất 1 dataset |
| G3 (benchmark D2) | C1: cloud(đủ) − local solver tốt nhất ≥ 15 điểm. C2: cloud(đủ) − cloud(q̂) ≥ 5 điểm. C3: AUC của attacker chỉ biết A ≤ 0.8 trên thuộc tính nhạy cảm. |

## 7. E1: tái lập PrivacyRestore bằng code của tác giả

Các bước, chạy bằng `bash scripts/lv_pr_pipeline.sh <ds>`:
1. `get_activations.py`
2. `bankConstruction.py`
3. `bankTopHeads.py`
4. `scripts/lv_pr_train.py`
5. `scripts/lv_pr_eval.py`

Môi trường: `.venv-pr` (Python 3.9, transformers 4.36.2, torch 2.8, baukit). Model: `NousResearch/Llama-2-7b-chat-hf`, mirror không gated, cùng trọng số với meta-llama. BERT: `google-bert/bert-base-uncased`.

**Điểm lệch so với script của tác giả** (bắt buộc ghi trong paper):

| # | Lệch | Lý do |
|---|---|---|
| D1 | Huấn luyện bằng mask theo từng bản ghi đã công bố (`restore_symptoms`), không che lại theo mức nhạy cảm GPT-4 (`sym2level` / `symptom_antecedent_data`) | File mức nhạy cảm không được công bố |
| D2 | Mỗi ví dụ một lần backward, rồi optimizer step sau mỗi `accum` ví dụ | Gradient bằng đúng tổng của code gốc; tiết kiệm bộ nhớ |
| D3 | Chọn checkpoint theo MC1 trên dev (đường đánh giá released) | Code gốc chọn theo ROUGE-L sinh văn bản trên 200 ví dụ tách từ train, rất chậm |
| D4 | Bật TF32 | Tốc độ |
| D5 | Bỏ `fschat` (chỉ dùng cho LLM-J) | Không build được; MC1/MC2 không phụ thuộc gói này |
| D6 | `evidences_list.pkl` tự sinh từ JSON (danh sách span đã sort) | Không unpickle file từ nguồn ngoài |
| D7 | Không chia 200 ví dụ train làm eval; dev là tập riêng | Chọn checkpoint bằng dev |
| D9 | Train 2 epoch thay vì 5, eval dev mỗi 1.000 ví dụ, chọn checkpoint tốt nhất theo dev MC1 | Đo được 3,1 giây/ví dụ trên GPU dùng chung, nên 5 epoch tốn khoảng 25 giờ cho riêng DDXPlus. Code gốc cũng có early stopping |
| D8 | Activation cho bank được lấy bằng `scripts/lv_pr_acts.py`: chạy theo batch, hook vào đầu vào `o_proj` (= `head_out` của tác giả), fp32, ghi ra đúng file `head_wise_med.npy`, `label_med.npy`, `index_med.json`. Script gốc vẫn chạy được qua stage `acts_orig`. | Script gốc copy activation của mọi lớp và MLP ra CPU cho từng prompt: khoảng 3,5 giờ trên GPU dùng chung |

**Phát hiện thêm khi đọc code (C7, cần xác nhận bằng E1).**
- Khi train, code dùng `forward_intervention_orpo_client`: hướng được chuẩn hoá toàn cục và cắt theo từng head, không nhiễu.
- Khi đánh giá (`test_mc.py`), code dùng `intervention_infer_mc_score`: hướng được chuẩn hoá theo từng head.
- Với Δ = r·‖u‖·mult·⟨u, r⟩, mỗi lát của một vector đã chuẩn hoá toàn cục có chuẩn khoảng 1/√K.
- Vì vậy độ lớn steering lúc đánh giá ước chừng gấp K ≈ 175 lần lúc train (nếu chuẩn các lát xấp xỉ đều nhau).
- Các cấu hình `released_nonoise` và `client_nonoise` của E1 đo trực tiếp hệ quả này.

**Các cấu hình đánh giá:** `full`, `none`, `released`, `released_nonoise`, `client_nonoise`, `client_faithful` (xem docstring của `scripts/lv_pr_eval.py`).

**Điều kiện tái lập đạt:** MC1 của `released` nằm trong ±3 điểm so với Table 1, tức Pri-DDXPlus 62.97, Pri-NLICE 62.23, Pri-SLJA 35.47.

## 8. Nhật ký thay đổi spec

- 30/11/2026 v0.1: bản đầu.
- 30/11/2026: thêm D8 và C7. Dữ liệu D1 (`scripts/lv_build_d1.py`) và D2 v0 (`scripts/lv_build_d2.py`, bộ gắn nhãn từ điển) đã dựng xong; xem PLAN §13.
