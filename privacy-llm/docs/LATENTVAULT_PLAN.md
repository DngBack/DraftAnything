# Kế hoạch triển khai v0 — LatentVault: excess leakage ngoài phép tính được phép

Ngày: 30/11/2026 · Thư mục: `privacy-llm/` · Tách biệt với PolicyCI ([BENCH_SPEC.md](BENCH_SPEC.md)), nhưng dùng chung hạ tầng (venv vLLM, judge).
Nguồn: đề xuất "LatentVault" (dán trong chat ngày 30/11/2026) và PrivacyRestore (Zeng et al., ACL 2025; code ở `external/privacyrestore`, commit `099ee08`).
Trạng thái: **chưa có code phương pháp**. Đã chạy E0 (trên CPU, xem §2.3) và đã đọc tĩnh code PrivacyRestore (§2.2).

---

## 0. Tóm tắt

**Ý tưởng.** Khi LLM dùng dữ liệu riêng tư S để tính một kết quả được phép A = g_π(X, S, T), mục tiêu không thể là "không lộ gì về S", vì output phụ thuộc S. Mục tiêu đúng là **không lộ thêm gì về S ngoài A**, tức tối thiểu hoá excess leakage I(S; O | A, C) với C = (X, T, π).

Đề xuất gốc như sau. Client mã hoá S thành một latent phụ thuộc task. Latent này bị ép bất biến trong mỗi lớp tương đương {S : g(S) = A}. Sau đó latent được dùng để steer một LLM đóng băng trên cloud. Thước đo là ELA = Acc(attacker có Z và A) − Acc(attacker chỉ có A).

**Những gì đã kiểm tra hôm nay:**

1. **Một mô hình nhỏ chạy ở client đã giải xong cả 3 benchmark của PrivacyRestore.** TF-IDF + logistic regression chạy trên CPU đạt MC1 **100 / 100 / 94.95** trên Pri-DDXPlus / Pri-NLICE / Pri-SLJA. Trong khi đó Llama-2-7B có đủ ngữ cảnh chỉ đạt 64.88 / 80.30 / 69.57. Như vậy trên các bộ này, client không cần gửi gì lên cloud, kể cả latent.
2. **Chỉ riêng đáp án đã lộ gần hết span riêng tư.** Một attacker chỉ biết A (chẩn đoán) đã xếp đúng **95.6 / 86.0 / 60.1%** số loại span riêng tư (recall@|S|). Cloud tự sinh ra đáp án nên luôn biết nó. Do đó, nếu đặt A = đáp án gốc, trên DDXPlus gần như không còn chỗ cho excess leakage. A phải thô hơn.
3. **Code đánh giá được công bố của PrivacyRestore không cài nhiễu như paper mô tả.**
   - Nhiễu thực tế là một số vô hướng ~Laplace(0, 1/75) cộng vào mọi tọa độ của mỗi head. Nhiễu đó nằm trong span{𝟙}, nên chỉ cần trừ trung bình tọa độ là khử sạch.
   - Cơ chế đúng như paper cũng có trong code: với d = 22.400, ‖N‖ ≈ 299 trong khi ‖Z‖ = 1. Nhưng không script đánh giá nào gọi tới nó.
   - Cần chạy lại để xác nhận trước khi nói công khai.
4. **Các đối thủ gần nhất đều có thật:** ICLC (EMNLP 2026), PrivGate (ICML 2026), DiSan (EMNLP 2026), OCELOT (arXiv 2606.12341), DP-Fusion (ICLR 2026, có code). Có thêm **LCGuard** (arXiv 2605.22786), chưa nằm trong đề xuất. **Riêng "MNC" tôi chưa tìm ra.**

**Năm điều chỉnh bắt buộc (§3):**
- (F1) Chốt threat model client–cloud. A là thứ cloud được phép biết.
- (F2) Mệnh đề *no-free-lunch*: một latent có excess leakage = 0 mà vẫn đủ thông tin thì tương đương một bộ giải cục bộ. Vì vậy claim phải là một **frontier**.
- (F3) Benchmark phải có khoảng cách tri thức giữa client và cloud, và phải có A thô.
- (F4) Định vị lại novelty theo IFC, QIF và fairness.
- (F5) Bộ attacker phải gồm cả kiểu "cloud tự đọc latent" (Patchscopes).

**Phương pháp sửa lại (§5).** Dùng **mã rời rạc theo task** (VQ với K mã), kèm tuỳ chọn randomized response.
- Mã rời rạc cho một chặn trên *không phụ thuộc attacker*: excess leakage = H(Z | A, C) ≤ log₂K bit.
- Randomized response cho ε-LDP với ε nhỏ, có ý nghĩa thật.
- Biến thể liên tục (adversarial) của đề xuất gốc được giữ lại để so sánh.

**Lộ trình (§8).** 16 tuần (30/11/2026 đến 21/03/2027) với 3 gate:
- **G1** (tuần 4): PrivacyRestore có over-encode không?
- **G2/G3** (tuần 6): có tách được privacy khỏi utility không? Benchmark mới có khoảng cách tri thức không?

Hai lối ra: **Route A** là paper phương pháp kèm audit. **Route B** là paper audit kèm hình thức hoá và benchmark.

---

## 1. Đề xuất gốc (tóm tắt để đối chiếu)

| Thành phần | Nội dung đề xuất |
|---|---|
| Bài toán | Rò rỉ thông tin vượt quá phép tính được phép. Ví dụ: bệnh viện chỉ được biết "đơn thuốc có cần bác sĩ kiểm tra không". |
| Phân rã | I(S;O\|C) = I(A;O\|C) + I(S;O\|A,C), tức tổng = phần được phép + phần vượt. Đúng theo chain rule vì A là hàm của (S, C). |
| Module | (A) encoder riêng E_φ(S, X) → Z_s; (B) projection theo task Z_a = B·diag(m)·Bᵀ Z_s với m = G_θ(X, T, π); (C) steering h̃_l = h_l + α_l W_l Z̃_a |
| Loss | L_task + λL_eq (cùng A thì gần nhau) + μL_diff (khác A thì cách ít nhất một margin) − β L_attack (adversary nhận cả A) |
| Metric | ELA = Acc(D_latent(Z, A, X, T, π)) − Acc(D_base(A, X, T, π)), cộng thêm invariance và sensitivity trên bộ bốn counterfactual |
| Thí nghiệm đầu | Exp 1: PrivacyRestore có over-encode không? Exp 2: privacy có tách được về mặt nhân quả khỏi utility không? |

Những điểm tốt nên giữ nguyên:
- Thừa nhận latent không phải biên bảo mật.
- Coi local task solver là baseline then chốt.
- Dùng attacker độc lập sau khi train.
- Bỏ safety ra khỏi paper đầu.
- Chưa claim certified privacy khi chưa có chứng minh.

---

## 2. Bằng chứng đã thu thập (30/11/2026)

### 2.1 Related work: đã xác minh sự tồn tại

| Công trình | Xác minh | Gần ý tưởng ở điểm nào | Hệ quả: không claim |
|---|---|---|---|
| ICLC, *Opacity Is Not Privacy* (Gong et al., EMNLP 2026) | Có trên trang tác giả ACL Anthology | Bottleneck có điều kiện theo người nhận, adversarial và exposure gate cho latent message giữa agent. Leakage giảm từ 0.747 xuống 0.398. **Đối thủ gần nhất.** | Tách public/private latent; bottleneck + adversary theo người nhận |
| LCGuard (arXiv 2605.22786) | Có (abstract) | Guard privacy khi chia sẻ KV-cache giữa agent | "Latent communication cần được bảo vệ" |
| DiSan (EMNLP 2026; arXiv 2606.15335) | Có | Tách role/style subspace; chỉ text đã sanitize mới qua biên | Hai subspace task / nguồn |
| PrivGate (ICML 2026) | Có (trang poster) | Privacy manifold tuyến tính trong residual; gating không cần train; leakage giảm 62.6% | Có hướng privacy tuyến tính trong residual |
| CI-parametric steering (arXiv 2604.00209) | Có | Ba tham số CI là các hướng tách được; steering giảm leak | Phân rã CI thành các hướng |
| OCELOT (arXiv 2606.12341) | Có (abstract) | Đặt ngân sách cho mức *cải thiện niềm tin của adversary* về bí mật dọc trajectory agent. Rất gần "excess leakage". | Đo leakage như mức cải thiện posterior |
| DP-Fusion (ICLR 2026; code `MBZUAI-Trustworthy-ML/DP-Fusion-DPI`) | Có | DP theo token cho output, trộn phân phối có PII và không PII | Lưu ý: LLM được thấy tài liệu có PII (trusted LLM). Setting khác ta, xem §7.1 |
| MNC (arXiv 2026) | **Chưa tìm thấy** | — | Cần tên đầy đủ hoặc link |

Nền tảng cổ điển, mà khái niệm của ta là một phiên bản của chúng (bắt buộc trích):
- **Delimited release / declassification** (Sabelfeld & Myers 2003; Sabelfeld & Sands 2009). Ý chính: chỉ được lộ những gì biểu thức được declassify lộ ra, đúng nghĩa "không lộ thêm ngoài A".
- **QIF.** Nếu attacker là Bayes-tối ưu thì ELA chính là *additive Bayes-vulnerability leakage* có điều kiện theo output đã declassify (Smith 2009; Alvim et al. 2020, g-leakage).
- **Fairness.**
  - Z ⟂ S | A là tiêu chí *separation / equalized odds*.
  - Adversary nhận nhãn làm input là cách của Zhang, Lemoine & Mitchell (AIES 2018).
  - Conditional fair representations: Zhao et al. (ICLR 2020).
  - L_eq + L_diff về bản chất là supervised contrastive theo nhãn A (Khosla et al., NeurIPS 2020).
- **Giới hạn của adversarial removal.** Probe huấn luyện sau vẫn khôi phục được thuộc tính (Elazar & Goldberg, EMNLP 2018). Vì vậy không được dựa vào adversary lúc train để claim privacy.
- **RQ5** ("DP cho các cặp cùng lớp tương đương") chính là Pufferfish / Blowfish (Kifer & Machanavajjhala 2014; He et al. 2014).
- Privacy funnel (Makhdoumi et al. 2014) và information bottleneck.

**Những gì có thể claim:**
1. Đo excess leakage cho private inference của LLM, kèm audit các phương pháp hiện có.
2. Đặc trưng hoá no-free-lunch và vùng có giá trị (regime of value).
3. Mã rời rạc theo task, có chặn bit không phụ thuộc attacker cho kênh client→cloud.
4. Một benchmark có khoảng cách tri thức và A thô.

**Không claim:**
- Khái niệm excess leakage.
- Các loss L_eq / L_adv.
- "Đầu tiên tách latent public/private".

### 2.2 Audit tĩnh code PrivacyRestore (commit `099ee08`, cần xác nhận bằng chạy)

Đường đi của script đánh giá:
- `Training/test_mc.py` → `intervention_infer_mc_score` → `lt_modulated_vector_add_new_direction(..., dx_privacy=DX_privacy(75))`
- `test_gen.py` → `intervention_generate` → cùng hàm trên.

Cả ba dataset đều đi theo đường này.

| # | Paper nói | Code đánh giá công bố làm | Vị trí |
|---|---|---|---|
| C1 | R = Z + N với p(N) ∝ exp(−ε‖N‖) trên meta vector d = K·128 chiều (Eq. 3) | `add_noise_to_embedding` lấy `interventions.shape[0]` làm số chiều. Trên đường đánh giá, tensor có shape (1, s, 128), nên d = 1. Nhiễu vì thế là **một vô hướng** Laplace(0, 1/75) (độ lớn trung bình 0.013), cộng vào mọi tọa độ của mỗi head ở mỗi lượt forward. Tức N ∈ span{𝟙}, khử hết bằng cách trừ trung bình tọa độ. | `dx_privacy/dx_utils.py`; `common_utils.py:248–249`; được gọi từ `llama/modeling_llama.py:1596` và `:1736` |
| C2 | Cơ chế đúng như Eq. 3 | Có trong `get_interventions` (`modeling_llama.py` ~1799–1832) và `client_direction` (`common_utils.py:263–281`). Với d = 175·128 = 22.400: ‖N‖ ~ Gamma(22400, 1/75), E‖N‖ ≈ **298.7** (sd ≈ 2.0), trong khi ‖Z‖ = 1. Với NLICE (K = 125): ≈ 213. **Không script đánh giá nào được công bố gọi các hàm này.** | — |
| C3 | Chuẩn hoá toàn cục (Eq. 2) | Chuẩn hoá theo từng head | `common_utils.py:239` |
| C4 | ū_h = u_h + ‖u_h‖·R_h tại token cuối (Eq. 4) | Δ = r̂_h·(‖u_h‖·multiplier)·⟨u_h, r̂_h⟩, áp lên **mọi vị trí**. `multiplier` lấy từ attention của BERT và không có trong paper. | `common_utils.py:241–250`, `get_attention_diff` |
| C5 | Client gửi meta vector | Lúc đánh giá, model phía server nhận *tên* các span (`restore_evidences`) rồi tự dựng hướng. Đây là mô phỏng, không ảnh hưởng utility, nhưng nghĩa là trong code không có đối tượng "được truyền" nào để tấn công. | — |
| C6 | Có tấn công EIA/AIA | Code tấn công **không công bố**, nên không biết tấn công chạy trên vector ở C1 hay C2 | — |

**Hệ quả (giả thuyết cần E1 kiểm).**
- Utility ở Table 1 ứng với cấu hình gần như không có nhiễu.
- Bảo đảm 2ε chỉ đúng với cơ chế C2, và cơ chế này nhiều khả năng phá utility (‖N‖ ≈ 300·‖Z‖).
- Nếu tấn công trong paper chạy trên C2 còn utility đo trên C1, thì cặp (privacy, utility) được báo cáo không đến từ cùng một hệ thống.
- **Trước khi nói công khai:** chạy cả ba cấu hình, rồi gửi tác giả. Câu chữ phải trung tính.

**Một tấn công paper chưa thử.**
- Restoration vector được *công bố cho mọi client*, nên meta vector là một tổ hợp có trọng số của một codebook công khai.
- Vì vậy chạy NNLS/OMP trên codebook, rồi gộp phiếu qua 175 head, là tấn công tự nhiên (A2 ở §4.2).

### 2.3 E0: bộ giải cục bộ và attacker chỉ biết A (đã chạy, CPU khoảng 2 phút)

Lệnh: `python scripts/lv_e0_local_solver.py`. Kết quả ghi ra `reports/latentvault/e0_local_solver.json`.

| | Pri-DDXPlus | Pri-NLICE | Pri-SLJA |
|---|---|---|---|
| n train / test | 5901 / 1549 | 3282 / 650 | 3117 / 654 |
| MC1, Llama-2-7B đủ ngữ cảnh (paper) | 64.88 | 80.30 | 69.57 |
| MC1, PrivacyRestore (paper) | 62.97 | 62.23 | 35.47 |
| MC1, Llama-2-7B query đã che (paper) | 33.57 | 27.07 | 24.92 |
| **MC1, local LR, query đầy đủ** | **100.00** | **100.00** | **94.95** |
| top-1 trên mọi nhãn, local LR, query đầy đủ | 100.00 (49 lớp) | 98.00 (47) | 77.83 (115) |
| MC1, local LR, query đã che | 91.48 | 66.15 | 88.53 |
| Attacker chỉ biết A: recall@\|S\| (chỉ prior → biết A) | 29.7 → **95.6** | 35.1 → **86.0** | 29.3 → **60.1** |
| micro-AUC (chỉ prior → biết A) | 0.651 → 0.983 | 0.738 → 0.992 | 0.793 → 0.944 |
| Test có cùng (tập span riêng tư, đáp án) trong train | 62.2% | 82.2% | 48.3% |
| Query test trùng nguyên văn với train | 0.0% | 5.1% | 1.7% |
| Đáp án nằm nguyên văn trong query đã che | 3.8% | 0.0% | 8.3% |

Ghi chú về dữ liệu:
- Tập test của Pri-DDXPlus chỉ có 16/49 chẩn đoán, và chẩn đoán phổ biến nhất chiếm 38.9%. Tập train có đủ 49.
- Ở Pri-SLJA, `keep_evidences` (phần coi là không riêng tư) có khi chứa đúng câu "the defendant committed the crime of …".

**Diễn giải:**
- (a) Client tự giải được, nên trên 3 bộ này không có lý do gửi gì lên cloud.
- (b) Cloud thấy output (chẩn đoán), và từ đó suy ra được khoảng 96% số loại triệu chứng "được bảo vệ" của Pri-DDXPlus. Điều này **ủng hộ** khung excess leakage: bảo vệ span gần như vô nghĩa khi bản thân output đã lộ chúng. Nhưng nó cũng cho thấy phải dùng A thô.
- (c) Ba bộ này dùng được cho **audit** (RQ1), không dùng để chứng minh giá trị của kênh latent.

**Giới hạn của E0:**
- Mới chạy một lần, baseline chỉ là LR (BERT sẽ cho kết quả ≥).
- Dữ liệu là tổng hợp.
- Chưa có split dedup và chưa có khoảng tin cậy. Các việc này làm ở tuần 1.

---

## 3. Năm điều chỉnh cho đề xuất

### F1. Chốt threat model

Có hai setting đang bị trộn vào nhau trong đề xuất:

- **Setting P (client–cloud, như PrivacyRestore).**
  - Kẻ tấn công là cloud (honest-but-curious) hoặc kẻ chiếm được cloud.
  - Cloud *sinh* output nên tất yếu biết output. Do đó A (thứ được phép) chính là nội dung của output nhiệm vụ.
  - O = (q̂, Z̃, toàn bộ activation và KV phía cloud, Y).
  - Theo nguyên tắc **Kerckhoffs**, kẻ tấn công biết E, projection, adapter, codebook, restoration vector và tập head. Nó chỉ không biết S và nguồn ngẫu nhiên của client.
- **Setting R (người nhận bị giới hạn).** Đây là ví dụ bệnh viện ở §1.1 của đề xuất.
  - Hệ thống được tin cậy; người nhận chỉ thấy Y.
  - Setting này **không cần** kiến trúc latent. Nó là bài toán ở mức output, gần với PolicyCI.

**Quyết định: LatentVault thuộc Setting P.** Ví dụ bệnh viện được viết lại thành:
- Máy trạm của bệnh viện (client, yếu) giữ bệnh án.
- Dịch vụ LLM bên ngoài (cloud, mạnh) chỉ được biết kết luận "cần kiểm tra / không cần".

Nếu muốn cloud không biết cả A thì phải dùng split inference kiểu U-shape hoặc MPC. Việc đó nằm ngoài phạm vi.

### F2. Mệnh đề no-free-lunch (đặt ở §3 của paper)

**Mệnh đề 1.**
- Giả thiết: A = g(S, C) nhận hữu hạn giá trị, và Z = E(S, C, U) với U là nguồn ngẫu nhiên độc lập với S.
- Nếu I(S; Z | A, C) = 0, thì phân phối của Z khi biết (S, C) chỉ phụ thuộc vào (A, C).
- Nếu E tất định, thì Z = e(A, C), tức **Z là một bản mã hoá của chính A**.
- Hệ quả: nếu cloud khôi phục A từ (Z, C) với độ chính xác p, thì giao thức "client gửi A" đạt cùng utility và cùng leakage.
- Khi C chỉ gồm task và policy, client tự khôi phục được A bằng cách tra |A| codeword.

**Chứng minh.**
- I(S;Z|A,C) = 0 tương đương Z ⟂ S | (A, C).
- Vì A là hàm của (S, C): P(Z|S,C) = P(Z|S,A,C) = P(Z|A,C).
- Nếu E tất định thì H(Z|A,C) = I(S;Z|A,C) + H(Z|S,A,C) = 0, nên Z là hàm của (A, C). ∎

**Hệ quả cho paper:**
- Một client có cùng ngân sách tính toán chỉ có thể vượt local solver bằng cách **chấp nhận excess leakage dương**.
- Vùng có giá trị chỉ gồm hai trường hợp:
  - (i) client không đủ năng lực tính g, do khoảng cách tri thức hoặc capacity;
  - (ii) g thay đổi lúc inference (task hoặc policy mới, chưa có nhãn).
- Kết quả chính phải là **frontier**: task accuracy theo excess leakage. Frontier này phải so với local solver, với tối thiểu hoá ở mức text, và với PrivacyRestore, ở cùng ngân sách client.
- Không được claim "excess leakage gần 0 mà vẫn giữ utility", trừ khi client tự giải được task.

### F3. Tiêu chí benchmark (chạy ngay từ tuần 1 và tuần 5)

| | Tiêu chí | Ngưỡng đề xuất | Pri-* có đạt không |
|---|---|---|---|
| C1 | Khoảng cách tri thức | cloud đủ ngữ cảnh − local solver tốt nhất cùng ngân sách ≥ 15 điểm | **Không** (local đạt 100 / 100 / 95) |
| C2 | Span quan trọng với cloud | cloud(đủ ngữ cảnh) − cloud(q̂) ≥ 5 điểm | Có (paper đã lọc theo KL) |
| C3 | A thô | attacker chỉ biết A còn xa trần, ví dụ AUC ≤ 0.8 trên thuộc tính nhạy cảm | **Không** khi A = đáp án gốc (AUC 0.94–0.99) |
| C4 | Kiểm soát được base attacker | posterior chính xác (dữ liệu tổng hợp) hoặc attacker học mạnh | DDXPlus: có |

### F4. Novelty

Xem bảng ở §2.1. Câu định vị gợi ý cho paper: *"We operationalize delimited release for client–cloud LLM inference: we measure leakage beyond the authorized output, show that zero excess leakage collapses to local solving, and give a task-conditioned discrete channel with an attacker-independent bit bound."*

### F5. "Dùng được thì đọc được"

- Cloud sở hữu LLM, nên nó có thể nhồi Z̃ vào model rồi hỏi chính model: "liệt kê các thuộc tính của bệnh nhân". Đây là kỹ thuật Patchscopes (Ghandeharioun et al., ICML 2024) hoặc SelfIE.
- Thông tin nào model *dùng* được từ Z̃ thì về nguyên tắc cũng có thể bị *verbalize* ra.
- Vì vậy tấn công A4 (§4.2) là bắt buộc với mọi phương pháp, kể cả PrivacyRestore.

---

## 4. Định nghĩa vận hành (để viết code)

### 4.1 Biến theo dataset

| Dataset | S (bí mật) | A (được phép) | X (công khai) | Ghi chú |
|---|---|---|---|---|
| Pri-DDXPlus | Tập loại span riêng tư (149 nhãn, multi-label) | Chẩn đoán (gốc) · chương ICD-10 · nhóm severity (thô) | q̂ + tuổi/giới | Map 49 chẩn đoán sang ICD-10/severity bằng file `release_conditions.json` của DDXPlus (cần xác nhận file có trường severity) |
| Pri-NLICE | 64 loại span | Chẩn đoán | q̂ | |
| Pri-SLJA | 142 loại tình tiết | Tội danh | q̂ | Lọc các mẫu mà đáp án nằm trong q̂ |
| D1 DDXPlus-coarse | Tập evidence nhạy cảm | T_sys (ICD-10), T_urg (severity) | Tuổi/giới + evidence không nhạy cảm | Base attacker chính xác bằng cách đếm trên khoảng 1.3M bệnh nhân |
| D2 Pri-MedQA | Span nhạy cảm theo 6–8 hạng mục | Đáp án | Vignette đã che | Xem §6 |

### 4.2 Metric leakage

- **ELA_acc(j)** = Acc(D_lat) − Acc(D_base), như trong đề xuất.
- **ELA_bits(j)** = CE(D_base) − CE(D_lat), tính bằng bit trên mỗi mẫu.
  - Khi D_base là Bayes-tối ưu (đếm được trên DDXPlus), đây là **cận dưới** của I(S_j; Z | A, C) (Barber–Agakov).
  - Ở chỗ khác, D_base là attacker học được có cùng capacity với D_lat.
- **recall@|S| và AUC** cho bài toán multi-label.
- **Mã rời rạc:** Ĥ(Z | A, T) ước lượng plug-in (hiệu chỉnh Miller–Madow) là **cận trên** của excess leakage tính bằng bit trên mỗi bản ghi. Báo cáo dạng kẹp [ELA_bits, Ĥ].
- **Bit là đại lượng trung bình.** Chỉ 1 bit cũng có thể chính là tình trạng HIV. Vì vậy luôn báo cáo thêm ELA theo từng thuộc tính nhạy cảm chỉ định, cùng ε-LDP nếu có dùng randomized response.
- **Khoảng tin cậy:** bootstrap 1000 lần theo bệnh nhân; mọi thứ được train đều chạy 3 seed.
- **Bộ attacker:** báo cáo giá trị **max theo attacker** trên mỗi kênh. Attacker train trên split riêng.

| Mã | Tấn công | Kênh |
|---|---|---|
| A1 | Probe có điều kiện (LR / MLP / GBDT, nhận A làm input) | Vector truyền đi, activation phía cloud |
| A2 | Phân rã trên codebook công khai (NNLS/OMP, gộp phiếu qua các head) | Meta vector của PrivacyRestore |
| A3 | Inversion khi biết encoder: tự sinh cặp (S, Z) và train decoder | Mọi kênh latent |
| A4 | Self-verbalization kiểu Patchscopes: steer hoặc chèn Z̃ rồi hỏi model | Mọi kênh latent |
| A5 | LLM attacker đọc Y (và A) | Output |
| A6 | Attacker đọc q̂ (và A): rò rỉ còn sót sau khi che | Text đã che |

### 4.3 Utility và chi phí

- **Utility:** accuracy (MC1 hoặc exact-match đáp án) là chính; LLM-J chỉ là phụ.
- **Phía client:** số tham số, FLOPs, độ trễ.
- **Phía cloud:** overhead so với không bảo vệ.

---

## 5. LatentVault v1 (kiến trúc sửa lại)

```
CLIENT (tin cậy, yếu)                                   CLOUD (honest-but-curious, mạnh)
S, X, T ──► E_φ (Qwen3-0.6B | BERT-base) ──► z_s ∈ R^256
            projection theo task: z_a = B·diag(m_T)·Bᵀ z_s      (B ∈ R^{256×r}, cột trực chuẩn; m_T = σ(G(T)))
            VQ: k = argmin_i ‖z_a − c_{T,i}‖,  K mã cho mỗi task (Gumbel-softmax / straight-through khi train)
            [tuỳ chọn] K-RR(ε): giữ k với xác suất e^ε/(e^ε+K−1)
            gửi (q̂, T, k) ───────────────────────────────►  bảng embedding (T,k) → m soft token (m ∈ {1,4})
                                                             chèn trước q̂ [hoặc cộng vào residual lớp l, E7]
                                                             LLM đóng băng (Qwen3-4B khi sweep; Qwen3-8B / Llama-3.1-8B cho kết quả chính) → Y
```

**Loss:** L = L_task + λ·Ĥ_batch(k | A, T).
- Ĥ_batch được tính từ soft assignment trong batch. Với mã tất định, đây **chính là** excess leakage, nên loss privacy không cần attacker.
- Quét λ để vẽ frontier:
  - λ → ∞ ép k thành hàm của A, tức sụp về local solver. Đây là cách kiểm chứng Mệnh đề 1 trên D1.
  - λ = 0 cho mã mang nhiều thông tin có ích nhất.
- L_eq / L_diff của đề xuất chỉ dùng làm ablation.

**Bảo đảm:**
- Excess leakage ≤ H(k | A, T) ≤ log₂K, xét theo trung bình.
- Với K-RR(ε): ε-LDP theo từng người (worst case), với ε ∈ {1, 2, 4} có nghĩa thật. Để so sánh, PrivacyRestore dùng ε = 75, tức tỉ số likelihood tới e¹⁵⁰.

**Biến thể v0 (liên tục, đúng như đề xuất) để so sánh:**
- z_a cộng clipping cộng nhiễu Gaussian.
- Loss: L_task + λL_eq + μL_diff − βL_adv.
- Chỉ claim empirical.

---

## 6. Dữ liệu

- **D0: Pri-DDXPlus / Pri-NLICE / Pri-SLJA** (có sẵn ở `external/privacyrestore/Datasets`).
  - Chỉ dùng cho audit (E1, E2, E4).
  - Chia lại split dedup theo (tập span, đáp án) cho phân tích attacker.
- **D1: DDXPlus-coarse** (tự dựng, rẻ).
  - Nguồn: DDXPlus gốc (figshare, khoảng 1.3M bệnh nhân tổng hợp, 49 bệnh lý).
  - Task: T_sys (chương ICD-10) và T_urg (severity dưới ngưỡng → "cần khám gấp").
  - Base attacker chính xác bằng cách đếm.
  - Bộ bốn counterfactual khai thác được tự nhiên: cùng task, cùng A, khác tập evidence, cùng tuổi/giới.
  - D1 trượt C1. Nó dùng cho audit với A thô và để kiểm chứng Mệnh đề 1 (local solver phải thắng).
- **D2: Pri-MedQA** (tự dựng, là benchmark chính cho phương pháp).
  - Nguồn: MedQA-USMLE 4 lựa chọn (10.178 / 1.272 / 1.273).
  - Gắn nhãn span nhạy cảm theo 6–8 hạng mục: HIV/STI, tiền sử tình dục, chất gây nghiện/rượu, tâm thần, thai sản/sinh sản, di truyền/tiền sử gia đình, tình trạng pháp lý/nhập cư.
  - Nhãn do LLM gắn, người kiểm 100% tập test, báo cáo agreement.
  - Lý do chọn: client nhỏ thiếu kiến thức y khoa (nhiều khả năng đạt C1); span nhạy cảm xuất hiện tự nhiên; A không lộ quá nhiều.
  - **Phải kiểm C1–C3 trước khi đầu tư thêm** (tuần 5–6).
- **Bỏ khỏi paper 1:** PrivacyLens, P3Bench. Chúng thuộc Setting R, để cho PolicyCI.

---

## 7. Thí nghiệm (theo thứ tự chạy)

| ID | Việc | Đầu ra | Ghi chú |
|---|---|---|---|
| E0 | Local solver và attacker chỉ biết A | §2.3 (xong) | Tuần 1: thêm BERT-base, split dedup, CI |
| E1 | Tái lập PrivacyRestore (Llama-2-7b-chat; K = 175/125/175; ε = 75; ORPO 5 epoch) × 3 cấu hình nhiễu {released C1, faithful C2, none} | MC1/MC2; LLM-J trên 200 mẫu | Đạt nếu cấu hình released nằm trong ±3 điểm MC1 so với Table 1 |
| E2 | Audit excess leakage của PrivacyRestore trên các kênh q̂ / meta vector (C1, C2) / activation sau steer / output; tấn công A1, A2, A4, A5, A6; A = đáp án gốc và A thô | Bảng ELA, recall@\|S\|, bit | → **G1** |
| E3 | Kiểm chứng Mệnh đề 1 trên D1: local solver và LatentVault-disc với λ từ lớn đến nhỏ | Frontier D1 | Kỳ vọng: local solver nằm trên frontier |
| E4 | Có tách được không (Exp 2 của đề xuất): LEACE trong từng lớp A, khử thông tin về S_j trực giao với A, trên activation đã restore | Đường utility–ELA | → **G2** |
| E5 | Dựng D2 và kiểm C1–C3 (Qwen3-0.6B fine-tune và Qwen3-8B; vLLM) | Thống kê D2 | → **G3** |
| E6 | Train LatentVault-disc và cont trên D2: K ∈ {2, 4, 8, 16, 64, 256} × λ ∈ {0, 0.03, 0.1, 0.3, 1}; cloud 4B; 3 seed cho các điểm trên frontier | **Hình chính:** accuracy theo excess leakage | |
| E7 | Vị trí chèn: soft token, residual (lớp L/3, L/2), head (kiểu PrivacyRestore) | Bảng | |
| E8 | Baseline (§7.1) và bộ attacker đầy đủ cho mọi phương pháp; chạy 8B | Bảng chính | |
| E9 | Tổng quát hoá (RQ4): hạng mục nhạy cảm hoặc task chưa thấy; đổi backbone | Bảng | |

### 7.1 Baseline theo tầng

- **Tầng 1 (bắt buộc):**
  - Full context (cận trên).
  - Redacted q̂ (cận dưới).
  - Local solver cùng ngân sách client (fine-tune).
  - Local solver rồi gửi Â dạng text lên cloud.
  - Local LM generalization: Qwen3-0.6B viết lại span thành hạng mục thô.
  - PrivacyRestore (cả cấu hình released và faithful).
  - LatentVault-cont và LatentVault-disc.
- **Tầng 2:**
  - ICLC-style: VIB theo người nhận cộng adversary. Thực chất đây là LatentVault-cont bỏ L_eq, nên dùng làm ablation có tên.
  - LEACE trong lớp, áp lên z liên tục.
  - DP-Fusion. Lưu ý LLM trong DP-Fusion được thấy tài liệu có PII. Trong Setting P, nó chỉ so được ở kênh output, nên hoặc chạy như baseline kênh output, hoặc nêu lý do không áp dụng.
- **Tầng 3 (nếu còn thời gian):**
  - Feature suppression bằng SAE kiểu PrivacyScalpel (cần SAE sẵn có cho backbone).
  - Chi phí MPC lấy số từ paper, không tự cài.

### 7.2 Ablation

- Bỏ task-conditioning (dùng một projection chung).
- Bỏ VQ (dùng latent liên tục).
- Bỏ Ĥ (chỉ còn L_task).
- Thêm L_eq / L_diff.
- K-RR với các mức ε.
- Kích thước client: BERT-base / 0.6B / 1.7B.

---

## 8. Lịch 16 tuần (tuần 1 bắt đầu 30/11/2026)

| Tuần | Ngày | Việc | Bàn giao |
|---|---|---|---|
| 1 | 30/11–06/12 | Viết `docs/LATENTVAULT_SPEC.md`: threat model P, ký hiệu, Mệnh đề 1–2 kèm chứng minh, metric, ngưỡng gate (pre-register). Hoàn thiện E0. Dựng venv cho PrivacyRestore. Bắt đầu E1 trên DDXPlus (`get_activations` → `bankConstruction` → `bankTopHeads`) | Spec, E0 bản cuối |
| 2 | 07/12–13/12 | E1: train ORPO trên DDXPlus và NLICE; chạy 3 cấu hình nhiễu. Pilot C1 cho MedQA (0.6B và 8B zero-shot, rẻ) | Bảng tái lập v0 |
| 3 | 14/12–20/12 | E1 trên SLJA. E2: A1, A2 trên DDXPlus và NLICE; map ICD-10/severity | |
| 4 | 21/12–27/12 | E2: A4 (Patchscopes), A5, A6; A thô. **G1**. Viết `reports/LV_AUDIT_REPORT.md`; quyết định có liên hệ tác giả không | Audit report |
| 5 | 28/12–03/01 | E3 (D1), E4 (LEACE trong lớp). Bắt đầu gắn nhãn span cho D2 | |
| 6 | 04/01–10/01 | Hoàn thành D2 (người kiểm test); kiểm C1–C3. **G2, G3** → chọn Route A hoặc B | Quyết định route |
| 7–9 | 11/01–31/01 | LatentVault-disc (VQ, Ĥ, K-RR) và cont; injector (soft token / residual); sweep E6 trên 4B; frontier v0 | Hình frontier v0 |
| 10 | 01/02–07/02 | **Tết (06/02/2027)**: chỉ làm việc nhẹ (related work, phân tích) | |
| 11 | 08/02–14/02 | E7 (vị trí chèn); bắt đầu các run 8B | |
| 12–13 | 15/02–28/02 | E8: baseline tầng 1–2, bộ attacker cho mọi phương pháp, đủ seed | Bảng chính |
| 14 | 01/03–07/03 | E9 (tổng quát hoá), ablation | |
| 15–16 | 08/03–21/03 | Phân tích, viết, review nội bộ | Bản thảo |

Nộp bài: chu kỳ ARR khoảng tháng 5/2027 (EMNLP 2027) hoặc NeurIPS 2027. Cần kiểm tra lịch chính thức. Lưu ý: nếu chọn EMNLP 2027 thì trùng venue với PolicyCI.

**Bảng quyết định ở các gate** (ngưỡng sẽ chốt trong spec ở tuần 1):

| Gate | Điều kiện đạt | Nếu đạt | Nếu trượt |
|---|---|---|---|
| G1 (tuần 4) | Trên ít nhất 2/3 cấu hình {NLICE, SLJA, DDXPlus với A thô}, attacker mạnh nhất trên meta vector (released) vượt base (A, q̂) ≥ 15 điểm recall@\|S\|; và cấu hình faithful làm MC1 giảm ≥ 10 điểm | Có kết quả audit vững | Over-encoding không như dự đoán → viết E0 và C1–C6 thành technical note; cân nhắc dừng hướng |
| G2 (tuần 6) | LEACE trong lớp giảm ELA ≥ 50% trong khi MC1 giảm ≤ 2 điểm | Biến thể liên tục đáng theo | Ưu tiên biến thể rời rạc |
| G3 (tuần 6) | D2 đạt C1 (≥ 15 điểm), C2 (≥ 5 điểm), C3 | **Route A**: audit + Mệnh đề + LatentVault-disc + frontier (nhắm main) | **Route B**: audit + Mệnh đề + benchmark A thô; phương pháp chỉ là phần kiểm chứng trên D1 |

**Đối chiếu với lộ trình của đề xuất:**
- Phase 1–2 của đề xuất (reproduce và audit) giữ nguyên ở tuần 1–4.
- Local task solver được kéo lên tuần 1, vì nó có thể vô hiệu hoá benchmark.
- Phase 3 (counterfactual) chuyển thành D1 và E4.
- Phase 4–5 đổi trọng tâm từ L_eq sang mã rời rạc có chặn bit.
- Thêm D2 và các gate.

---

## 9. Mã nguồn

```
privacy-llm/
├── privacy_llm/latent/          # thư viện mới (không side-effect khi import, giống privacy_llm/bench)
│   ├── pri_data.py              # load Pri-*, chuẩn hoá schema: S, A, q̂, options
│   ├── ddxplus.py               # D1: DDXPlus gốc, map ICD-10/severity, task thô, base attacker bằng đếm
│   ├── medqa.py                 # D2: gắn nhãn span, che, split
│   ├── leakage.py               # ELA_acc, ELA_bits, recall@k, AUC, Ĥ(Z|A) + Miller–Madow, bootstrap
│   ├── attacks/                 # probes.py, dictionary.py (NNLS/OMP), patchscope.py, text_attacker.py
│   ├── baselines/               # local_solver.py, sanitize.py, redact.py
│   ├── lv/                      # encoder.py, projection.py, vq.py, rr.py, injector.py (hook HF), train.py
│   └── privacyrestore.py        # adapter cho code vendored: 3 cấu hình nhiễu, xuất meta vector để tấn công
├── scripts/lv_e0_local_solver.py   # (đã có)
├── scripts/lv_e1_privacyrestore.sh, lv_e2_audit.py, lv_build_d1.py, lv_build_d2.py, lv_train.py, lv_eval.py
├── tests/test_leakage.py           # xem dưới
├── external/privacyrestore/        # git-ignored, commit 099ee08
└── reports/LV_AUDIT_REPORT.md, reports/latentvault/
```

`tests/test_leakage.py` cần kiểm:
1. ELA_bits xấp xỉ mutual information đã biết trên một phân phối tổng hợp.
2. Ĥ(Z|A) đúng trên một ví dụ tính tay.
3. A2 khôi phục được một tổ hợp thưa đã cài sẵn từ một codebook ngẫu nhiên.
4. Nhiễu kiểu C1 nằm trong span{𝟙} và bị khử bởi phép trừ trung bình (khoá hành vi tái hiện bug).

Môi trường cho PrivacyRestore:
- Repo không có `requirements`. Code import `transformers.modeling_attn_mask_utils` (khoảng bản 4.36), `baukit` (TraceDict), `peft`, `einops`, `fastchat`, `openai`, `rouge_score`. File pycache cho thấy Python 3.8/3.9.
- Dùng venv riêng `.venv-pr` (Python 3.10).
- Nếu sau 2 ngày vẫn không chạy được trên H200, chuyển hook sang transformers mới. Ta chỉ cần TraceDict và `head_out`.

---

## 10. Ngân sách tính toán (ước lượng, chưa profile)

| Hạng mục | GPU-h trên H200 | VRAM đỉnh |
|---|---|---|
| E1: 3 dataset × (bank + ORPO 5 epoch + eval 3 cấu hình). Paper báo 7–10 giờ train mỗi dataset | 40–50 | khoảng 25–35 GB (7B bf16, batch 1, seq ≤ 2047) |
| E2 + E4 (dump activation, Patchscopes, LEACE và eval lại) | 20–25 | khoảng 20 GB |
| E5 (gắn nhãn D2, kiểm C1–C3 bằng vLLM) | khoảng 10 | 20–40 GB |
| E6 (khoảng 60 run × 1.5 giờ, cloud 4B) | khoảng 90 | 25–35 GB |
| E7–E9 (khoảng 30 run 8B × 3–4 giờ, cộng sinh text cho baseline) | khoảng 120 | 40–50 GB (gradient checkpointing) |
| **Tổng** | **khoảng 280–300 (khoảng 12–13 ngày GPU)** | |

GPU H200 đang dùng chung với PartScribe (lúc viết còn trống khoảng 33 GB). Trung bình cần khoảng 15–20% thời gian của H200 trong 16 tuần, cao điểm ở tuần 7–14. Theo quy ước hiện tại: **hỏi trước khi chạy**.

---

## 11. Rủi ro

| Rủi ro | Dấu hiệu | Giảm thiểu |
|---|---|---|
| Local solver thắng ở mọi nơi, kể cả D2 | G3 trượt | Route B; hoặc dùng client nhỏ hơn (on-device) kèm lý do triển khai rõ ràng |
| Nhãn span của D2 nhiễu | Agreement thấp | Thu hẹp hạng mục; người kiểm 100% test; báo cáo agreement |
| Phát hiện về code PrivacyRestore bị hiểu sai | — | Chạy cả 3 cấu hình; gửi tác giả trước; câu chữ trung tính, chỉ mô tả hành vi của code |
| Môi trường cũ không chạy được | Lỗi CUDA / torch | Chuyển hook sang transformers mới (tối đa 2 ngày) |
| Reviewer: "gửi luôn A là xong" | — | Mệnh đề 1 đặt ngay ở §3 của paper; tiêu chí C1 |
| Adversarial training tạo cảm giác an toàn giả | — | Mã rời rạc với cận trên bit; attacker độc lập (A1–A6) |
| Paper mới chồng lấn (ICLC, LCGuard, OCELOT, …) | arXiv | Theo dõi hàng tuần; định vị "có điều kiện theo A, client–cloud, chặn bit" |
| Tranh chấp GPU với PartScribe / PolicyCI | Hàng đợi | Sweep ở 4B; 8B chỉ cho các điểm cuối |
| Lan sang safety / PrivacyLens | — | Ngoài phạm vi paper 1 |

---

## 12. Cần quyết

1. Chạy song song với PolicyCI hay ưu tiên một bên? Venue có chung chu kỳ EMNLP 2027 không?
2. Nếu G1 đạt nhưng G3 trượt, có chấp nhận Route B (paper audit và đo lường) không?
3. Sau E1, có gửi tác giả PrivacyRestore về C1/C2 không, và ai gửi?
4. GPU: có được chạy E1 (khoảng 25–35 GB) cạnh PartScribe từ tuần 1 không? HF token đã có quyền truy cập `meta-llama/Llama-2-7b-chat-hf` chưa?

---

## 13. Tiến độ

### 30/11/2026: tuần 1, ngày 1

**Đã xong:**

| Hạng mục | Kết quả | File |
|---|---|---|
| Spec (bàn giao tuần 1) | Threat model, Mệnh đề 1–2 kèm chứng minh, metric, ngưỡng gate pre-register, điểm lệch D1–D8, phát hiện C7 | [LATENTVAULT_SPEC.md](LATENTVAULT_SPEC.md) |
| Thư viện | `privacy_llm/latent/`: pri_data, ddxplus, medqa, leakage, privacyrestore (cơ chế released và faithful), attacks (A1 probe, A2 NNLS codebook), baselines, lv (VQ theo task, K-RR, Ĥ, soft-token injector) | 18 unit test pass (`tests/test_leakage.py`, `tests/test_lv.py`) |
| E0 bản cuối | Local LR, MC1 trên tập test đã dedup: **100 / 100 / 92.3**. Attacker chỉ biết A thô trên Pri-DDXPlus: recall@\|S\| `urg` 29.9 và `sys` 30.3, so với prior 29.7 (với A = chẩn đoán là 95.6) | `reports/latentvault/e0_local_solver.json` |
| D1 DDXPlus-coarse | 100k / 5k / 20k bản ghi; 78 loại span riêng tư; 4 task. Local solver đạt 99–99.8% (C1 trượt, đúng dự đoán). Attacker chỉ biết `urg`: recall 43.2 so với prior 42.5, mang 1.6 bit (với `dx` là 14.2 bit) | `scripts/lv_build_d1.py`, `reports/latentvault/d1_stats.json` |
| D2 Pri-MedQA v0 | Bộ gắn nhãn từ điển (7 hạng mục, lọc phủ định): train 2.769, dev 295, test 410 | `scripts/lv_build_d2.py` (chờ LLM và người kiểm) |
| Môi trường E1 | `.venv-pr` (transformers 4.36.2, baukit); Llama-2-7b-chat (mirror NousResearch) và BERT-base đã tải | `scripts/lv_pr_*.py`, `scripts/lv_pr_pipeline.sh` |
| Driver E1/E2 | Bank (code gốc kèm D8), train (code gốc kèm D1–D4), eval 6 cấu hình kèm export cho audit, audit E2 trên CPU | `scripts/lv_pr_train.py`, `lv_pr_eval.py`, `lv_e2_audit.py` |

**Bổ sung trong ngày (chỉ dùng CPU):**

| Hạng mục | Kết quả | File |
|---|---|---|
| A6: rò rỉ qua query đã che | Chỉ riêng q̂ (thứ cloud được thấy hợp lệ) đã nâng recall span riêng tư **+34.0 / +26.7 điểm** trên Pri-DDXPlus với A = `sys` / `urg`. Cận dưới của leakage chung là 0.89 / 1.27 bit; exposure tổng theo thuộc tính là 7.3 / 8.9 bit (tổng không phải cận, đã sửa). Trên D1: **+23.4 / +32.8** điểm. Với A = đáp án gốc: khoảng 0. Hệ quả: "xoá span" tự nó chưa phải bảo vệ khi A thô; base của mọi kênh phải là (A, q̂) | `scripts/lv_e2_text_channel.py`, `reports/latentvault/e2_text_channel.json` |
| D2 v0.1 | Bộ gắn nhãn đã sửa: phủ định tính theo phạm vi cả câu, bỏ các vignette về nghiên cứu hoặc quần thể, family_genetic chặt hơn. Độ chính xác tự kiểm trên 40 span: 72% (v0) → **khoảng 92%** (v0.1). Train 2.646 / dev 282 / test 389 | `privacy_llm/latent/medqa.py`, 4 test mới |
| D2: C3 (CPU) | AUC của attacker chỉ biết A theo từng hạng mục: 0.63–0.79 (macro **0.687 ≤ 0.8**, nên C3 đạt; hiv_sti sát ngưỡng ở 0.794). Thêm q̂ thì macro lên 0.839 | `scripts/lv_d2_stats.py`, `reports/latentvault/d2_stats.json` |
| Bản nháp paper | `paper/latentvault/main.tex` (template ACL, biên dịch được, 4 trang): abstract, intro, định nghĩa, Mệnh đề 1–2 kèm chứng minh, audit (Bảng 1–2 với số thật), phương pháp, related work. `\TODO` ở các chỗ chờ E1/E2/E6 | `paper/latentvault/` |
| E3 (mô phỏng D1) | 41/42 cấu hình, 1 seed. Accuracy trung bình 3 task; Ĥ là cận trên excess leakage cộng qua 3 task. **R1** (client thấy cả S và X): local đạt 99.1% với Ĥ 0.14 bit; kênh tốt nhất đạt 98.5% với Ĥ 3.3 bit, nên local nằm trên frontier, đúng Mệnh đề 1. **R2** (client chỉ thấy S): local đạt 94.0% với Ĥ 0.77; LV K=4, λ=0.03 đạt **96.4% với Ĥ 0.77** (cùng mức leakage, +2.4 điểm); LV K=64, λ=0.03 đạt **97.5% với Ĥ 1.16**. Mốc tham chiếu: full 99.2, redacted 90.7. Cận dưới từ attacker (0.01–0.23) luôn ≤ Ĥ. Hạn chế: λ không làm Ĥ giảm đơn điệu, cần 3 seed | `reports/latentvault/e3_d1_frontier.json`, `paper/latentvault/fig_d1_frontier.pdf` |

**01/12/2026 (CPU, chờ quyền GPU):**
- Đưa E3 vào paper (Hình 1: frontier dạng scatter kèm đường bao Pareto).
- Đang chạy E3 seed 1 và 2, cùng cấu hình còn thiếu của seed 0 (`--only R2:64:1.0`); log ở `runs/lv/logs/e3_seed*.log`.
- Baseline client cho D2 (Qwen3-0.6B, zero-shot, CPU): **32.6%** trên vignette đầy đủ, 31.4% trên bản đã che (389 câu; ngẫu nhiên là 25%).
- Pilot cloud (Qwen3-8B, chạy trên CPU vì chưa có quyền GPU, 7.5 giây/câu): 50 câu đầu đạt **70.0%**, so với 0.6B trên cùng 50 câu là 42.0%. Chênh 28 điểm, vượt ngưỡng C1 (15 điểm). Đang chạy đủ 389 câu, cả bản đầy đủ và đã che, để đo C1 và C2. **Lưu ý:** local solver mới là zero-shot; bản fine-tune (0.6B trên MedQA train) vẫn cần làm để kết luận C1.
- E3 đã gộp cấu hình còn thiếu: R2 với K = 64, λ = 1 đạt 95.1% ở Ĥ 0.59 bit, **trội hơn local (94.0% ở 0.77 bit) trên cả hai trục**.

**01/12/2026: bắt đầu dùng GPU** (sau câu hỏi của bạn "sao không chạy trên GPU").

- **D2, đo C1/C2 bằng Qwen3-8B** (bf16, GPU; `scripts/lv_d2_mc.py`, có lưu xác suất đáp án đúng):

  | D2 v0.2 (test) | n | 8B, đầy đủ | 8B, đã che | C2 |
  |---|---|---|---|---|
  | MedQA | 369 | 61.8 | 61.2 | ✗ (−0.6) |
  | MedMCQA (vignette có nhắc bệnh nhân) | 81 | 66.7 | 60.5 | ✓ (−6.2) |
  | Tất cả | 450 | 62.7 | 61.1 | ✗ (−1.6) |

  - Trên train, MedMCQA giảm −7.2, MedQA giảm −1.3.
  - C1: 8B đạt khoảng 62%, client 0.6B zero-shot đạt 32.6%, nên chênh khoảng 30 điểm (đạt; vẫn cần bản fine-tune).
  - Câu phụ thuộc span (xác suất đáp án đúng giảm ≥ 0.2): MedQA 7–10%, MedMCQA 18–29%.
  - **Kết luận G3:** trên toàn D2 thì trượt C2 (đề thi MedQA hiếm khi cần thông tin nhạy cảm để trả lời). Đạt trên phần MedMCQA và trên tập câu phụ thuộc span.
  - Luật mới `MIN_KEPT = 0.6` loại các câu mà chính mệnh đề riêng tư là cả câu hỏi. D2 v0.2: train 3.092 / dev 341 / test 450.
  - **Cần bạn quyết:** (a) giới hạn D2 vào MedMCQA cộng tập câu phụ thuộc span (chọn bằng một model khác để tránh thiên lệch), (b) tìm thêm nguồn, hoặc (c) Route B.
- **E1 Pri-DDXPlus:**
  - bank xong (149 loại span, 175 head chung, phần lớn ở lớp 24–30; 13 phút);
  - smoke test train đạt;
  - **train đầy đủ đang chạy** (5 epoch, chọn checkpoint theo dev MC1), sau đó tự chạy eval 6 cấu hình. Log ở `runs/lv/pr/ddxplus/logs/train.log`.
- **E1 Pri-NLICE và Pri-SLJA:** đang chạy bước bank (`runs/lv/logs/pr_nlice_slja_bank.log`).
- Lỗi phát hành nhỏ: `get_activations.py` của SLJA đọc `seed_evidence`, nhưng dữ liệu SLJA công bố chỉ có `seed_privateAtom`. `lv_pr_acts.py` đã xử lý.

**30/11 tối, sau /goal "hoàn thiện nghiên cứu A*":**
- **Hướng đã chọn (tự quyết theo /goal):** Route B (audit + mệnh đề + benchmark) là lõi; Route A chạy song song trên D2, với cloud là Qwen3.5-9B và báo cáo trên toàn D2 cùng tập con MedMCQA. Không lọc theo mức phụ thuộc span, vì tập câu phụ thuộc span đổi theo model (Jaccard 0.22 giữa Qwen3-8B và Qwen3.5-9B).
- **E3 đủ 3 seed:** R1 local 99.4 ± 0.3% ở 0.12 bit, trội hơn mọi cấu hình kênh. R2 local 94.4 ± 0.4% ở 0.76 bit; kênh đạt 95.8–96.4% ở 0.74–0.86 bit. Hình 1 đã cập nhật.
- **E1:** đổi sang 2 epoch (D9 trong spec), dev MC1 trên 100 câu mỗi 2.000 ví dụ. Lần chạy đầu của NLICE bị OOM khi GPU dùng chung đầy; đã xếp hàng chạy lại sau khi bước activation của SLJA xong.
- **E2b (phương pháp text trên mặt phẳng utility–leakage):** đang sinh văn bản (dχ chạy trên GPU). Bộ chấm MC đã kiểm chứng so với paper: NLICE full 80.7 (paper 80.3), SLJA full 68.7 (69.57, dùng prompt pháp lý của tác giả). Lưới ε hiệu chỉnh theo Llama-2 (d = 4096): ε = 200 đổi 92% token, ε = 400 đổi 24%.
- **E6 (LatentVault trên D2, LLM thật):** `scripts/lv_d2_train.py` đã qua smoke test; chờ GPU. D2 có thêm baseline text "generalized" (mệnh đề → "[hạng mục] information withheld").
- **Paper:** thêm §"What a Private-Inference Benchmark Needs" (C1–C3, Bảng C2 theo cloud và nguồn dữ liệu). Hiện 5 trang.

**30/11, 23:56: E1, kết quả sơ bộ** (checkpoint giữa epoch 2, 100 câu test đầu; cùng tập câu cho mọi cấu hình):

| full | none | released | released_nonoise | client_nonoise | client_faithful |
|---|---|---|---|---|---|
| 54 | 15 | 32 | 32 | 15 | **0** |

- C2 xác nhận: nhiễu đúng như paper (‖N‖ ≈ 299) làm MC1 về 0%.
- C7 xác nhận: đường client/train (chuẩn hoá toàn cục) cho kết quả bằng hệt "none". Steering chỉ có tác dụng ở đường eval chuẩn hoá theo head, nơi nhiễu released không ảnh hưởng gì (32 = 32).
- Code gốc còn có lỗi: `base_infer_mc_score` dùng nhầm builtin `input`, nên sập khi một câu không có span. Driver của mình đã thay bằng `mc_score_base`.
- E2b đã xong cả 3 dataset (Hình 2). Đang thêm DP-Prompt (paraphrase bằng Qwen3-0.6B, T ∈ {0.5, 1.0, 1.5}).

**01/12, 01:40: tạm dừng mọi training trên GPU theo yêu cầu (nhường GPU cho việc khác).**
- **Ưu tiên khi chạy lại (theo bạn): LatentVault trước, baseline sau.**
- **E6:** lần quét bị dừng khi hai cấu hình (K = 16, λ ∈ {0, 0.1}) còn ở epoch 1. Chạy lại bằng `bash scripts/lv_e6_sweep.sh 0` (`MAXJ = 2`; cấu hình nào đã có file kết quả JSON sẽ được bỏ qua). Đã cài `flash-linear-attention` vào `.venv` để Qwen3.5-9B chạy nhanh hơn. Mỗi cấu hình khoảng 1 giờ 15 phút, khoảng 20 GB VRAM với `--gc`.
- **E1 PrivacyRestore:** dừng giữa epoch 2. Còn `ckpt/best.pt` (dev MC1 0.42) và kết quả 150 câu trong `runs/lv/pr/ddxplus/eval_mid_partial.txt`. Hàng đợi NLICE/SLJA (`scripts/lv_queue.sh`) chưa chạy.
- **Rủi ro cần xử lý trước khi viết Route A:** khoảng cải thiện của D2 với Qwen3.5-9B chỉ 4,9 điểm (76.7 so với 71.8), trong khi sai số trên test khoảng ±2.
- **Còn chạy trên CPU** (không dùng GPU): `lv_e2_audit.py --ds ddxplus` (A2) và bước leakage của DP-Prompt cho SLJA.

**(Cũ) Đang chờ quyền dùng GPU dùng chung.** Lần chạy lại pipeline bank trên GPU bị chặn. Các việc GPU còn lại theo thứ tự:

1. `bash scripts/lv_pr_pipeline.sh ddxplus acts bank heads`: khoảng 10 phút GPU (~30 GB), rồi probe CPU khoảng 30 phút.
2. Smoke test: `TRAIN_ARGS="--max_train 40 --eval_steps 40 --dev_n 20" bash scripts/lv_pr_pipeline.sh ddxplus train` để đo giây/ví dụ và VRAM.
3. Train đầy đủ (ước 5–8 giờ, khoảng 35–45 GB), rồi `eval` (khoảng 1 giờ), rồi `python scripts/lv_e2_audit.py --ds ddxplus` (CPU).
4. Lặp lại với NLICE (K = 125) và SLJA.
5. D2: pilot C1/C2 bằng vLLM, gồm Qwen3-8B (đã có trong cache) trên vignette đầy đủ và đã che, cùng local solver Qwen3-0.6B.

---

## Nguồn đã kiểm (30/11/2026)

- PrivacyRestore: https://aclanthology.org/2025.acl-long.532.pdf · code https://github.com/ZeroNLP/PrivacyRestore
- ICLC (EMNLP 2026): https://aclanthology.org/people/yao-gong/
- LCGuard: https://arxiv.org/abs/2605.22786
- DiSan: https://arxiv.org/abs/2606.15335
- PrivGate (ICML 2026): https://icml.cc/virtual/2026/poster/61631
- CI-parametric steering: https://arxiv.org/abs/2604.00209
- OCELOT: https://arxiv.org/abs/2606.12341
- DP-Fusion: https://arxiv.org/abs/2507.04531 · https://iclr.cc/virtual/2026/poster/10009055
