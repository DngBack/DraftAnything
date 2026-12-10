# Báo cáo kỹ thuật: các hướng triển khai LatentVault và các hệ thống đối chiếu

Cập nhật 02/12/2026. Báo cáo này mô tả **chi tiết từng hướng đã triển khai**: kiến trúc, dữ liệu, siêu tham số, script, kết quả, và lý do thành công hay thất bại.
Phần tổng quan và lệnh chạy lại nằm ở [../docs/LATENTVAULT_WORKLOG.md](../docs/LATENTVAULT_WORKLOG.md). Phần audit PrivacyRestore nằm ở [LV_AUDIT_REPORT.md](LV_AUDIT_REPORT.md).

Mục lục:
- A. Khung chung: bài toán, các vai, thước đo
- B. Hướng 1: mô phỏng trên DDXPlus-coarse (MLP, CPU)
- C. Hướng 2: VQ + soft token trên Pri-MedQA (Qwen3.5-9B)
- D. Hướng 3: soft token trên Pri-DDXPlus (Llama-2), 5 biến thể
- E. Hướng 4: LatentVault-LoRA (mã dưới dạng token văn bản + LoRA)
- F. Hướng 5: Pri-DDXPlus "toàn riêng tư" (đang chạy)
- G. Các hệ thống đối chiếu đã triển khai (baseline)
- H. Tổng kết: điều gì đúng, điều gì sai, bài học

---

## A. Khung chung

**Các vai trong mọi hướng:**
- **Client** (tin cậy, yếu): có toàn bộ câu hỏi, gồm cả phần riêng tư S. Chỉ được gửi lên cloud (i) câu hỏi đã che q̂ và (ii) một **mã rời rạc** k ∈ {0..K−1}.
- **Cloud** (mạnh, không tin cậy): LLM sinh câu trả lời. Cloud được phép biết đáp án A.
- **Bảo đảm privacy của mã:** mã có K giá trị nên lộ thêm tối đa log₂K bit (Mệnh đề 2). Có thể thêm local DP bằng K-ary randomized response với tham số ε (`privacy_llm/latent/lv.py: kary_rr`).

**Thước đo, dùng chung cho mọi hướng:**
- **Utility:** accuracy của cloud. Trên Pri-* dùng **đúng MC1 của tác giả PrivacyRestore**: cộng log-prob của từng phương án nối sau prompt Llama-2, cài trong `privacy_llm/latent/cloud.py`. Bộ chấm này tái lập Table 1 gốc, lệch dưới 0,8 điểm.
- **Cận trên leakage:** Ĥ(k | A), tính bằng entropy plug-in có hiệu chỉnh Miller–Madow (`leakage.py: conditional_entropy_bits`).
- **Cận dưới leakage (attacker):** so attacker thấy (A, q̂, k) với attacker chỉ thấy (A, q̂).
  - Mỗi loại span là một logistic regression.
  - Báo cáo phần recall@|S| vượt thêm, và max theo loại span của mức giảm cross-entropy.
  - Tổng theo loại **không** phải cận; đây là lỗi đã sửa ngày 30/11.
- **Đối chứng bắt buộc:** cùng hệ thống, cùng cách tinh chỉnh, nhưng **không có mã** (K = 1). Mọi lợi ích phải được đo so với đối chứng này, không phải so với mức che zero-shot.

---

## B. Hướng 1: mô phỏng trên DDXPlus-coarse

**Mục đích:** kiểm chứng Mệnh đề 1 trong điều kiện kiểm soát, rẻ, chạy được trên CPU.

**Dữ liệu (D1, `scripts/lv_build_d1.py`):**
- DDXPlus gốc (1,3 triệu bệnh nhân), render bằng template và từ vựng span của Pri-DDXPlus.
- 78 loại span riêng tư; train 100k / dev 5k / test 20k.
- Ba task (A): chẩn đoán (49 lớp), hệ cơ quan (chương ICD-10, 12 lớp), mức khẩn cấp (severity ≤ 2, 2 lớp).

**Kiến trúc** (`scripts/lv_e3_d1_frontier.py`):
- **Client:** MLP(d_in → 128 → 64) → `TaskProjection(64, r = 16)` → `TaskVQ(K)`, dùng Gumbel straight-through khi train và argmax khi test.
- **Cloud:** MLP([public x ; embedding 32 chiều của (task, k)] → 256 → 128) → một head cho mỗi task.
- **Loss:** CE + λ·Ĥ_soft(k | A); λ warm-up tuyến tính trong nửa đầu số epoch.
- **Train:** Adam 2e-3, batch 512, 10 epoch. 40k mẫu train, 10k mẫu riêng cho attacker, 5k test.
- **Lưới quét:** K ∈ {2, 4, 16, 64} × λ ∈ {0; 0,03; 0,1; 0,3; 1}; 3 seed.

**Hai chế độ:**
- **R1:** client thấy cả S lẫn phần công khai X.
- **R2:** client chỉ thấy S; X là ngữ cảnh chỉ có ở cloud.

**Kết quả (3 seed, Hình 1 của paper):**

| | Local solver | Kênh LatentVault tốt nhất |
|---|---|---|
| R1 | **99,4 ± 0,3%**, 0,12 bit | thấp hơn ở mọi mức lộ |
| R2 | 94,4 ± 0,4%, 0,76 bit | **95,8–96,4%** ở 0,74–0,86 bit |

**Sự cố đã gặp:** khi chưa có warm-up cho λ, phạt entropy kéo mã về hằng số trước khi task loss kịp định hình mã.

**Kết luận:** đúng như Mệnh đề 1, kênh mã chỉ có ích khi client thiếu ngữ cảnh mà cloud có.

---

## C. Hướng 2: VQ + soft token trên Pri-MedQA (cloud Qwen3.5-9B)

**Dữ liệu (D2 Pri-MedQA, `scripts/lv_build_d2.py`, `privacy_llm/latent/medqa.py`):**
- Vignette MedQA-USMLE cộng câu hỏi bệnh nhân từ MedMCQA.
- Span nhạy cảm gắn bằng từ điển regex theo 7 hạng mục (HIV/STI, tình dục, chất gây nghiện, tâm thần, sinh sản, pháp lý/xã hội, tiền sử gia đình).
- Phạm vi phủ định tính theo cả câu. Bỏ các câu hỏi về nghiên cứu hoặc quần thể. Bỏ các câu mà sau khi che còn dưới 60% văn bản.
- Độ chính xác của nhãn tự kiểm khoảng 92% trên 40 span.
- Kích thước: train 3.092 / dev 341 / test 450.

**Kiến trúc** (`scripts/lv_d2_train.py`):
- **Client:** Qwen3-0.6B đóng băng, lấy trung bình hidden state lớp cuối trên toàn vignette (1.024 chiều). Đặc trưng được cache.
- **Kênh** (trainable): LayerNorm → Linear(1.024 → 256) → GELU → Linear(256 → 128) → `TaskProjection(r = 32)` → `TaskVQ(K)` (codebook theo khoảng cách) → `SoftTokenInjector`, sinh m = 4 soft token 4.096 chiều.
- **Cloud:** Qwen3.5-9B bf16, đóng băng. Prompt là câu hỏi trắc nghiệm A–D trên vignette đã che; soft token chèn ở đầu chuỗi. Loss là CE trên logit của 4 chữ cái.
- **Train:** AdamW 1e-3, wd 0,01, batch 4, 3 epoch, gradient checkpointing (`--gc`).
- **Tối ưu chạy:** cài `flash-linear-attention` để chạy nhanh phần linear attention của Qwen3.5.
- **Biến thể đã thử:** λ ∈ {0; 0,1}; phần thưởng đa dạng mã γ·H(k) với γ = 1; đối chứng K = 1.

**Kết quả (test, 450 câu):**

| | Accuracy | Số mã dùng |
|---|---|---|
| Cloud thấy vignette đã che, zero-shot | 71,8 | — |
| **Đối chứng soft prompt K = 1** | **74,9** | 1 |
| VQ K = 16, λ = 0 | 70,4 | 1 |
| VQ K = 16, λ = 0,1 | 72,7 | 1 |
| VQ K = 16, λ = 0, γ = 1 | 71,3 | 1 |
| Cloud thấy vignette đầy đủ, zero-shot | 76,7 | — |

**Vì sao thất bại:**
- **Codebook sụp về 1 mã** trong mọi biến thể.
- Đối chứng soft prompt đã lấp gần hết khoảng cách giữa "che" và "đầy đủ". Phần thực sự cần thông tin riêng tư chỉ khoảng 1,8 điểm, nhỏ hơn sai số đo (±2).
- Trên đề thi y khoa, thông tin nhạy cảm hiếm khi quyết định đáp án. Chỉ 7–10% câu MedQA bị ảnh hưởng khi che.

---

## D. Hướng 3: soft token trên Pri-DDXPlus (cloud Llama-2-7B-chat)

**Vì sao đổi benchmark:**
- Trên Pri-DDXPlus, khoảng cách zero-shot giữa "che" (33,1) và "đầy đủ" (65,1) là 32 điểm.
- Đây cũng là sân đấu trực tiếp với PrivacyRestore, và cho phép dùng đúng MC1 của tác giả.

**Khung chung** (`scripts/lv_pri_train.py`):
- **Client:** Qwen3-0.6B đóng băng, trung bình hidden state trên câu hỏi đầy đủ (max 512 token). Đặc trưng được cache.
- **Cloud:** Llama-2-7b-chat bf16, đóng băng, có gradient checkpointing. Soft token chèn **ngay sau token BOS**. `OptionScorer` chấm cả 4 phương án trong một batch (batch 4 câu × 4 phương án = 16 chuỗi). Loss là CE trên tổng log-prob của từng phương án.
- **Đánh giá:** 1.549 câu test. Accuracy khi bật K-RR với ε ∈ {4, 2, 1}. Attacker (A, q̂ [, k]) với A ∈ {chẩn đoán, hệ cơ quan, mức khẩn cấp}.

### D.1 Biến thể 3a: đầu phân loại K mã, mã học được (Gumbel-ST)
- **Kênh:** LayerNorm → Linear(1.024 → 512) → GELU → Linear(512 → K) → Gumbel-softmax (hard, τ = 1). Bảng nhúng K × (m·4.096), m = 4.
- **Loss:** CE + λ·Ĥ(k | A) − γ·H(k).
- **Train:** AdamW 1e-3, 2 epoch, batch 4.
- **Kết quả:** đối chứng K = 1 đạt **72,0**. K = 4 / 16 / 64 đạt 52,7 / 56,9 / 76,0, nhưng **cả ba đều chỉ dùng 1 mã khi test**.
- **Bài học:** mã học được qua argmax vẫn sụp. Phần lợi nhìn thấy đều đến từ soft prompt, không phải từ mã.
- **Phát hiện phụ:** chỉ soft prompt trên câu hỏi đã che đã đạt 72,0, vượt cả câu hỏi đầy đủ zero-shot (65,1). Mốc trên công bằng là soft prompt trên câu hỏi đầy đủ: **94,7**.

### D.2 Biến thể 3b: mã gán cố định bằng k-means (client không cần nhãn)
- Chạy k-means (sklearn, n_init = 4) trên đặc trưng client của tập train, gán mỗi câu một mã cố định. Cloud chỉ học bảng nhúng.
- **Ưu điểm:** không thể sụp; client **không cần nhãn và không cần biết task**.
- **Sự cố:** chỉ số do k-means trả về là int32, trong khi `one_hot` cần int64. Đã sửa.
- **Kết quả:** K = 16 đạt **57,0**. Mã đã được dùng thật (13 mã), Ĥ = 1,05 bit, lộ thêm +20,9 điểm recall với A = hệ cơ quan.
- **Vì sao thua:** overfit (train loss về 0), vì mỗi mã có prompt riêng mà chỉ được học trên khoảng 1/16 dữ liệu.

### D.3 Biến thể 3c: prompt chung cộng phần lệch theo mã
- soft = p₀ + Δ_k, trong đó p₀ là soft prompt dùng chung và Δ_k là phần lệch theo mã, **khởi tạo bằng 0**.
- Weight decay 0,1 trên Δ; **code dropout 0,3** (khi train, thỉnh thoảng bỏ Δ_k để p₀ học trên toàn bộ dữ liệu).
- **Ý tưởng:** trường hợp xấu nhất chỉ lùi về đúng đối chứng.
- **Kết quả seed 0:** K = 4 đạt **85,3**, K = 16 đạt 78,8, K = 64 đạt 78,8. K-RR ε = 4 trên K = 4 đạt 83,9.
- **Vấn đề:** chạy thêm seed 1 và 2 cho thấy dao động 53–79 ở **cả đối chứng lẫn LatentVault**. Con số 85,3 là một seed may mắn.

### D.4 Biến thể 3d: chọn checkpoint theo dev (giao thức v2)
- Dev 300 câu, lr 3e-4, 3 epoch. Lưu trạng thái tốt nhất trên dev rồi khôi phục trước khi chạy test.
- **Kết quả (3 seed):** đối chứng 78,2 ± 5,6; K = 4 đạt 76,6 ± 11,1 (chênh cặp **−1,7**, CI 95% [−2,9; −0,3]); K = 16 đạt 73,4 ± 3,8 (**−4,9**).
- **Bài học:** accuracy trên dev vẫn nhảy mạnh giữa các epoch (47 → 87 → 53).

### D.5 Biến thể 3e: tối ưu ổn định hơn (giao thức v3)
- Tích luỹ gradient 4 bước (batch hiệu dụng 16), cosine schedule với warm-up 5%, clip gradient 1,0, 4 epoch.
- **Kết quả (3 seed):** đối chứng 75,8 ± 6,7; K = 4 đạt 77,7 ± 7,0. Chênh theo seed: +15,6 / +2,2 / −11,9.
- **Bài học:** soft prompt trên Llama-2 với loss chấm theo từng phương án **bất ổn từ bản chất**. Nhiễu do train lớn hơn tác dụng của mã.

---

## E. Hướng 4: LatentVault-LoRA (mã dưới dạng token văn bản + LoRA)

**Động lực:** tinh chỉnh bằng LoRA ổn định hơn soft prompt rất nhiều, và mã ở dạng văn bản thì cloud đọc trực tiếp được.

**Kiến trúc** (`scripts/lv_pri_lora.py`):
- **Client:** như 3b, tức đặc trưng Qwen3-0.6B → **k-means cố định** với K mã, không cần nhãn.
- **Thông điệp gửi cloud:** chuỗi `"Patient profile code: C<k>. "` đặt trước câu hỏi đã che. Không có soft token.
- **Cloud:** Llama-2-7b-chat bf16, cộng **LoRA r = 8, α = 16, dropout 0,05** trên `q_proj`, `k_proj`, `v_proj`, `o_proj` (`peft` 0.22). Có gradient checkpointing và `enable_input_require_grads`.
- **Loss:** CE trên 4 điểm số MC (đúng cách chấm của tác giả).
- **Train:**
  - AdamW 2e-3 × 0,1, tức **lr 2e-4**, wd 0.
  - 2 epoch, batch 4 × tích luỹ 4 = 16.
  - Cosine với warm-up 5%, clip 1,0.
  - Kiểm tra dev (300 câu) hai lần mỗi epoch; khôi phục LoRA tốt nhất trên dev.
- **Đối chứng:** cùng mọi thứ, K = 1, không có chuỗi mã.
- **Tài nguyên:** khoảng 16–20 GB VRAM. Mỗi lần chạy 20–45 phút tuỳ mức tải GPU dùng chung.

**Kết quả (Pri-DDXPlus, 1.549 câu test, 3 seed):**

| Seed | Đối chứng LoRA | LatentVault-LoRA K = 4 | Chênh lệch |
|---|---|---|---|
| 0 | 88,3 | 90,3 | +2,0 |
| 1 | 91,9 | 90,1 | −1,8 |
| 2 | 93,9 | 94,1 | +0,2 |
| **Trung bình** | **91,4** | **91,5** | **+0,1** |

Thêm local DP trên mã: ε = 4 cho 89,9 / 90,2 / 93,8; ε = 1 cho 88,1 / 88,8 / 91,4. Leakage của K = 4 (seed 0): Ĥ(k | A) = 0,36 bit; lộ thêm +17,6 điểm recall với A = hệ cơ quan và +7,4 với A = khẩn cấp.

**Đánh giá:**
- Train **ổn định** (độ lệch giữa các seed chỉ vài điểm), nên lần đầu tiên kết luận đáng tin.
- Đối chứng LoRA trên câu hỏi đã che đã đạt **khoảng 91%**, sát mốc trên (khoảng 95%). Mã 2 bit **không thêm accuracy**.
- **Nguyên nhân:** trên Pri-DDXPlus, phần triệu chứng còn lại sau khi che đủ để một cloud đã tinh chỉnh suy ra chẩn đoán. Điều này khớp với audit: query đã che tự nó đã lộ nhiều thông tin.

---

## F. Hướng 5: Pri-DDXPlus "toàn riêng tư" (đang chạy)

**Thiết kế:** cùng cấu hình LatentVault-LoRA, chỉ thêm cờ `--redact_all`.
- Cloud chỉ thấy `"A <tuổi>-year-old <man|woman> presents with some symptoms. What is the likely diagnosis?"`.
- Toàn bộ triệu chứng và tiền sử là riêng tư, chỉ có client thấy.

**Mục đích:** tạo đúng điều kiện mà E3 và Mệnh đề 1 chỉ ra là nơi kênh mã có giá trị. Thông tin riêng tư quyết định đáp án và không suy ra được từ phần công khai.

**Đang chạy:** K ∈ {1, 4, 16, 64}, seed 0. Log ở `runs/lv/logs/lvall.log`; kết quả ở `reports/latentvault/lvlora_ddxplus_all_K*_s0.json`.

**Lưu ý về đo leakage:** attacker nền vẫn dùng câu hỏi đã che theo kiểu cũ, tức nhiều hơn những gì cloud thật sự thấy. Vì vậy con số "lộ thêm" là ước lượng thấp.

---

## G. Các hệ thống đối chiếu đã triển khai

| Hệ thống | Cài đặt | Script | Kết quả chính |
|---|---|---|---|
| **Local solver** | TF-IDF (1–2 gram) + logistic regression C = 10 trên client | `lv_e0_local_solver.py`, `baselines/local_solver.py` | MC1 100 / 100 / 92,3 trên Pri-* (test đã dedup) |
| **Attacker chỉ biết A** | p(span \| A) đếm trên train | `leakage.py: CountPosterior` | Chẩn đoán lộ 95,6% span của Pri-DDXPlus |
| **PrivacyRestore** (tái lập bằng code gốc) | `.venv-pr` (transformers 4.36, baukit). Bank: activation lấy bằng batch hook trên `o_proj` (D8) → probe 149 loại × 1.024 head → top-175 head chung. Train ORPO + LM loss, 2/5 epoch (D9), mask đã công bố (D1). Eval 6 cấu hình nhiễu | `lv_pr_pipeline.sh`, `lv_pr_acts.py`, `lv_pr_train.py`, `lv_pr_eval.py`, `lv_pr_common.py` | 150 câu: released 36,7, nhiễu như paper 2,0, đường train 16,7 |
| **Phân rã meta vector (A2)** | NNLS trên codebook công khai (theo từng head, sau khi trừ trung bình) | `lv_pr_export_cpu.py`, `lv_e2_audit.py`, `attacks/dictionary.py` | Khôi phục 100% tập span |
| **dχ-privacy** (toàn câu / chỉ span) | Nhiễu Laplace đa chiều trên embedding Llama-2 rồi lấy láng giềng gần nhất (trên GPU); ε ∈ {200, 300, 400, 600, 1000} | `lv_e2b_text_methods.py`, `dx_text.py` | Không ổn định hơn việc trộn ngẫu nhiên giữa gửi nguyên văn và gửi bản đã che |
| **DP-Prompt** (paraphrase) | Qwen3-0.6B paraphrase ở client, T ∈ {0,5; 1,0; 1,5}, không clip logit | `lv_e2b_text_methods.py --stage para` | MC1 61,8 / 59,8 / 40,5 trên Pri-DDXPlus |
| **Đối chứng soft prompt** | K = 1 trong `lv_pri_train.py` | | 72,0 (v1) đến 75,8 ± 6,7 (v3) |
| **Đối chứng LoRA** | K = 1 trong `lv_pri_lora.py` | | 91,4 (3 seed) |
| **Mốc trên** | Soft prompt trên câu hỏi đầy đủ | `lv_pri_train.py --cloud_text full` | 94,7 |

---

## H. Tổng kết

**Đúng và có số liệu vững:**
1. Lý thuyết: Mệnh đề 1 (no free lunch) và Mệnh đề 2 (cận bit). Mô phỏng 3 seed xác nhận Mệnh đề 1.
2. Audit PrivacyRestore:
   - benchmark giải được ở client;
   - đáp án lộ span;
   - meta vector giải mã được hoàn toàn;
   - nhiễu trong code khử được, còn nhiễu như paper làm hỏng mô hình;
   - các lỗi khác trong code phát hành.
3. **Phát hiện phương pháp luận:** chỉ tinh chỉnh trên câu hỏi đã che đã nâng accuracy từ 33% lên 72–91%. Mọi đánh giá private inference phải so với đối chứng đã tinh chỉnh.

**Chưa đạt:** LatentVault chưa cho lợi ích accuracy đo được trên LLM thật. Phiên bản LoRA (ổn định nhất) ngang đối chứng: 91,5 so với 91,4.

**Bài học triển khai:**
1. Luôn có đối chứng cùng cách tinh chỉnh, và luôn chạy ít nhất 3 seed trước khi tin một con số.
2. VQ hoặc mã học qua argmax dễ sụp khi tín hiệu yếu; k-means cố định giải quyết được.
3. Soft prompt trên Llama-2 với loss chấm theo từng phương án rất bất ổn; LoRA ổn định hơn nhiều.
4. Benchmark phải có thông tin riêng tư **không suy ra được** từ phần công khai. Hướng 5 đang kiểm tra chính điều này.
5. Trên GPU dùng chung: chỉ kill job theo PID, không dùng `pkill -f` (mẫu tìm kiếm khớp cả shell đang chạy lệnh). Mỗi lúc chỉ chạy 1 job khoảng 20 GB.
