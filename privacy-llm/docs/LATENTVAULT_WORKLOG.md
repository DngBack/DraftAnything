# LatentVault: nhật ký công việc và tổng hợp kết quả (30/11 – 02/12/2026)

Tài liệu này mô tả toàn bộ những gì đã làm trong hướng LatentVault: mục tiêu, code và dữ liệu đã xây, từng thí nghiệm kèm kết quả (gồm cả các lần thất bại), trạng thái hiện tại và cách chạy lại.
Tài liệu đi kèm:
- [LATENTVAULT_PLAN.md](LATENTVAULT_PLAN.md): kế hoạch ban đầu; §13 ghi tiến độ theo ngày.
- [LATENTVAULT_SPEC.md](LATENTVAULT_SPEC.md): định nghĩa, mệnh đề, metric, ngưỡng gate, các điểm lệch khi tái lập.
- [../reports/LV_AUDIT_REPORT.md](../reports/LV_AUDIT_REPORT.md): báo cáo audit PrivacyRestore.
- Bản nháp paper: `paper/latentvault/main.tex` (template ACL, 7 trang).

---

## 1. Bài toán và ý tưởng

**Bối cảnh (client–cloud).**
- Người dùng (client) có câu hỏi chứa thông tin riêng tư S, ví dụ triệu chứng nhạy cảm.
- LLM chạy trên cloud và cloud luôn thấy câu trả lời mà nó sinh ra.
- Thứ cloud được phép biết gọi là **A** (output được phép), ví dụ chẩn đoán, hoặc chỉ "mức khẩn cấp".

**Ý tưởng cốt lõi (excess leakage).** Không thể đòi cloud "không biết gì về S", vì câu trả lời phụ thuộc S. Chỉ có thể đòi cloud **không biết thêm gì ngoài A**:

> excess leakage = I(S; những gì cloud thấy | A)

**Lý thuyết đã chứng minh** (paper §3):
- **Mệnh đề 1 (no free lunch).** Một kênh không lộ gì thêm ngoài A mà vẫn đủ để tính A thì tương đương với việc client tự giải rồi gửi A. Hệ quả: một kênh latent chỉ có thể hơn việc tự giải ở client khi chấp nhận lộ thêm một phần.
- **Mệnh đề 2 (cận bit).** Mã rời rạc K giá trị lộ thêm tối đa log₂K bit, đúng với mọi attacker. Có thể cộng thêm local DP bằng randomized response.

**Phương pháp LatentVault.** Client gửi lên cloud một **mã rời rạc nhỏ** (vài bit) thay vì văn bản hay vector liên tục. Lượng lộ vì vậy có cận cứng.

---

## 2. Những gì đã xây dựng

### 2.1 Thư viện `privacy_llm/latent/`

| File | Nội dung |
|---|---|
| `pri_data.py` | Nạp 3 bộ dữ liệu của PrivacyRestore (Pri-DDXPlus / NLICE / SLJA) về chung một định dạng |
| `ddxplus.py` | Bảng bệnh DDXPlus (ICD-10, severity), các nhãn A thô (hệ cơ quan / mức khẩn cấp), dựng dữ liệu D1 |
| `medqa.py` | Bộ gắn nhãn span nhạy cảm cho MedQA/MedMCQA (7 hạng mục, lọc phủ định), che câu, tổng quát hoá |
| `leakage.py` | Metric: recall@\|S\|, AUC, bit, entropy có điều kiện (cận trên), cận dưới chung, bootstrap |
| `privacyrestore.py` | Mô phỏng cơ chế nhiễu của PrivacyRestore: bản code thật và bản như paper |
| `attacks/` | A1: probe có điều kiện; A2: phân rã trên codebook công khai (NNLS) |
| `baselines/` | Local solver (TF-IDF + LR) |
| `lv.py` | Thành phần của LatentVault: projection theo task, VQ, K-RR, entropy mềm, soft-token injector |
| `cloud.py` | Chấm MC1 đúng như tác giả PrivacyRestore (prompt Llama-2, cả prompt pháp lý cho SLJA) |
| `dx_text.py` | dχ-privacy theo token (Feyisetan 2020), có tìm láng giềng gần nhất trên GPU |

Unit test: `tests/test_leakage.py` và `tests/test_lv.py`. Lần chạy gần nhất: 66 test pass.

### 2.2 Dữ liệu đã dựng

| Tên | Nguồn | Kích thước | Dùng cho |
|---|---|---|---|
| D0 Pri-* | Repo PrivacyRestore (`external/privacyrestore`, commit 099ee08) | 5.901 / 3.282 / 3.117 train | Audit và so sánh trực tiếp |
| D1 DDXPlus-coarse | DDXPlus gốc (figshare, 1,3 triệu bệnh nhân) | 100k / 5k / 20k | Mô phỏng frontier (E3) |
| D2 Pri-MedQA | MedQA-USMLE + MedMCQA, gắn nhãn span tự động | 3.092 / 341 / 450 | Thử phương pháp với LLM (E6) |

### 2.3 Môi trường

| Venv | Thành phần | Dùng cho |
|---|---|---|
| `.venv` | vLLM 0.34, torch 2.14, transformers 5.22; đã thêm scikit-learn, flash-linear-attention, peft | Mọi thí nghiệm LLM mới |
| `.venv-pr` | Python 3.9, transformers 4.36, baukit | Chạy code gốc của PrivacyRestore |

Model đã tải: Llama-2-7b-chat (mirror NousResearch), Qwen3-0.6B, Qwen3-8B, Qwen3.5-9B, BERT-base.

---

## 3. Thí nghiệm và kết quả

### 3.1 Audit PrivacyRestore (ACL 2025)

**E0: benchmark giải được ngay ở client** (`scripts/lv_e0_local_solver.py`)

| MC1 (%) | Pri-DDXPlus | Pri-NLICE | Pri-SLJA |
|---|---|---|---|
| Llama-2-7B, đủ ngữ cảnh (paper) | 64,9 | 80,3 | 69,6 |
| Logistic regression ở client (test đã dedup) | **100** | **100** | **92,3** |

Ngoài ra, chỉ biết chẩn đoán A đã khôi phục được 95,6% loại span "được bảo vệ" của Pri-DDXPlus.

**A6: query đã che vẫn lộ** (`scripts/lv_e2_text_channel.py`). Khi A thô (hệ cơ quan / mức khẩn cấp), phần query còn lại lộ thêm **+27 đến +34 điểm** recall span. Cận dưới là 0,9–1,3 bit.

**Đọc code PrivacyRestore** (spec §7, các điểm C1–C7):
- Nhiễu thực tế trong script đánh giá chỉ là **một số vô hướng**, khử được bằng cách trừ trung bình.
- Cơ chế nhiễu như paper (‖N‖ ≈ 299 so với ‖Z‖ = 1) có trong code nhưng không được gọi.
- Đường train và đường đánh giá chuẩn hoá khác nhau.
- `base_infer_mc_score` có lỗi (dùng nhầm builtin `input`).
- Script lấy activation cho SLJA đọc sai tên trường (`seed_evidence` thay vì `seed_privateAtom`).

**E1: tái lập bằng code gốc** (`scripts/lv_pr_pipeline.sh`; 150 câu test; đã train 2/5 epoch)

| Cấu hình | MC1 |
|---|---|
| Đủ ngữ cảnh | 62,7 |
| Chỉ query đã che | 16,7 |
| Đúng code đánh giá của tác giả, có / không có nhiễu | 36,7 / 36,7 |
| Đường dùng khi train | 16,7 (không có tác dụng) |
| Nhiễu đúng như paper | **2,0** |

**E2 A2: phân rã meta vector trên codebook công khai** (`scripts/lv_e2_audit.py`)
- Khôi phục **100% tập span** của mọi câu test (AUC 1,00).
- So với (A thô, query đã che), lộ thêm **+35,7 / +40,9 / +43,4** điểm recall.

**E2b: các phương pháp text** (`scripts/lv_e2b_text_methods.py`, Hình 2 của paper)
- Bộ chấm của mình tái lập Table 1 của tác giả, lệch dưới 0,8 điểm.
- dχ-privacy không ổn định hơn việc tung đồng xu giữa gửi nguyên văn và gửi bản đã che.
- Local solver vượt mọi phương pháp text.
- Đã thêm DP-Prompt (paraphrase bằng Qwen3-0.6B, T ∈ {0,5; 1,0; 1,5}).

### 3.2 Mô phỏng phương pháp (E3, CPU, 3 seed; `scripts/lv_e3_d1_frontier.py`, Hình 1)

| Chế độ | Local solver | LatentVault tốt nhất ở cùng mức lộ |
|---|---|---|
| R1: client thấy cả S lẫn X | **99,4%**, 0,12 bit | thấp hơn local solver |
| R2: client chỉ thấy S | 94,4%, 0,76 bit | **95,8–96,4%**, 0,74–0,86 bit |

Kết quả khớp với Mệnh đề 1: kênh latent chỉ có ích khi client thiếu ngữ cảnh.

### 3.3 Phương pháp trên LLM thật: lịch sử các lần thử

Ghi đầy đủ cả thất bại, để tránh lặp lại.

| # | Thiết kế | Benchmark / cloud | Kết quả | Bài học |
|---|---|---|---|---|
| 1 | VQ theo khoảng cách + soft token | Pri-MedQA / Qwen3.5-9B | 70–73%, codebook sụp về 1 mã | Đối chứng soft prompt (74,9) đã lấp gần hết khoảng cách; thông tin riêng tư chỉ đáng khoảng 1,8 điểm |
| 2 | Thêm phần thưởng đa dạng mã | như trên | vẫn sụp (71,3) | Chống sụp bằng loss chưa đủ |
| 3 | Đầu phân loại K mã (Gumbel) | **Pri-DDXPlus / Llama-2** (khoảng cách thật 22,7 điểm) | 52–76%, vẫn sụp | Đổi benchmark là đúng hướng |
| 4 | **Mã k-means cố định** (client không cần nhãn) | như trên | Có dùng mã, nhưng overfit (57,0) | Mỗi mã có prompt riêng thì quá ít dữ liệu |
| 5 | **Soft prompt chung + phần lệch theo mã** | như trên | Seed 0: K = 4 đạt **85,3** so với đối chứng 72,0 | Kết quả một seed |
| 6 | Kiểm tra lại bằng 3 seed | như trên | Phương sai lớn (53–87) | Kết quả một seed không đáng tin |
| 7 | Chọn checkpoint theo dev, lr thấp hơn | như trên | K = 4: 76,6 ± 11 so với đối chứng 78,2 ± 6 | Train soft prompt bất ổn ở cả hai phía |
| 8 | Batch hiệu dụng 16, cosine, clip | như trên | +1,9 trung bình, nhưng theo seed +15,6 / +2,2 / −11,9 | Vẫn bất ổn |
| 9 | **LatentVault-LoRA**: mã dưới dạng token văn bản + LoRA | như trên | **3 seed: 91,5 so với đối chứng 91,4** (chênh theo seed +2,0 / −1,8 / +0,2). Với local DP: ε = 4 đạt 91,3; ε = 1 đạt 89,4 | Train ổn định; mã 2 bit **không tăng accuracy** |

**Các mốc quan trọng trên Pri-DDXPlus (Llama-2-7B, 1.549 câu test):**

| | MC1 |
|---|---|
| Câu hỏi đã che, zero-shot | 33,1 |
| PrivacyRestore (bản tái lập) | 36,7 |
| Câu hỏi đầy đủ, zero-shot | 65,1 |
| Soft prompt trên câu hỏi đã che (đối chứng) | 72–84, tuỳ seed |
| LoRA trên câu hỏi đã che (đối chứng) | khoảng 90 |
| Soft prompt trên câu hỏi đầy đủ (mốc trên) | 94,7 |

**Phát hiện phương pháp luận quan trọng:** chỉ riêng việc tinh chỉnh theo task (soft prompt hoặc LoRA) trên câu hỏi đã che đã nâng accuracy từ 33% lên 72–90%. Mọi phương pháp bảo vệ privacy phải được so với **đối chứng đã tinh chỉnh** như vậy. Nếu so với mức che zero-shot (như paper PrivacyRestore), ta gán nhầm lợi ích của việc tinh chỉnh cho cơ chế privacy.

---

## 4. Trạng thái hiện tại (02/12/2026, khoảng 02:00)

**Đã chắc chắn, đủ để viết:**
- Phần audit PrivacyRestore: E0, A6, C1–C7, E1, A2, E2b.
- Lý thuyết: Mệnh đề 1 và 2.
- Mô phỏng E3.
- Phát hiện về đối chứng đã tinh chỉnh.

**Chưa đạt:**
- LatentVault **chưa chứng minh được lợi thế về accuracy** trên LLM thật. Phiên bản LoRA cho kết quả ngang đối chứng.
- Đóng góp có thể bảo vệ được: **cùng accuracy với đối chứng, nhưng mọi thông tin riêng tư đi qua kênh đều bị chặn ở 2 bit và có local DP ε = 4** (accuracy gần như không đổi: 89,9 / 90,2).

**Kết quả cuối của LatentVault-LoRA (3 seed, theo yêu cầu dừng ở 3 seed):** 91,5 ± 2,3 so với đối chứng 91,4 ± 2,8. Chênh +0,1 nằm trong nhiễu. Kết luận: trên Pri-DDXPlus, khi cloud được tinh chỉnh, mã 2 bit **không mang lại lợi ích về accuracy**. Phương pháp chưa được chứng minh là có ích.

**Chưa làm:**
- LatentVault trên Pri-NLICE và Pri-SLJA.
- Tái lập PrivacyRestore trên NLICE và SLJA (bị OOM; SLJA cần khoảng 80 GB).
- Eval PrivacyRestore trên 600 câu.
- Người kiểm nhãn của Pri-MedQA.

**Paper** (`paper/latentvault/main.tex`) còn một `\TODO` ở bảng đối đầu: các dòng một seed cần thay bằng kết quả nhiều seed.

---

## 5. Cách chạy lại

Mọi lệnh chạy trong thư mục `privacy-llm/`. GPU là dùng chung: chỉ dừng job của mình theo PID, không dùng `pkill -f`.

```bash
# kiểm tra thư viện
python -m unittest discover -s tests -v

# audit (CPU)
python scripts/lv_e0_local_solver.py
python scripts/lv_e2_text_channel.py
python scripts/lv_pr_export_cpu.py --ds ddxplus --ckpt best && python scripts/lv_e2_audit.py --ds ddxplus --ckpt best

# dữ liệu
python scripts/lv_build_d1.py && python scripts/lv_d1_stats.py
python scripts/lv_build_d2.py && python scripts/lv_d2_stats.py

# mô phỏng frontier (CPU)
CUDA_VISIBLE_DEVICES= python scripts/lv_e3_d1_frontier.py --seed 0
python scripts/lv_e3_aggregate.py && python scripts/lv_plot_frontier.py

# PrivacyRestore bằng code gốc (GPU, .venv-pr)
bash scripts/lv_pr_pipeline.sh ddxplus acts bank heads train eval

# phương pháp text (GPU + CPU)
.venv/bin/python scripts/lv_e2b_text_methods.py --stage gen --ds ddxplus     # tương tự với para, utility; leakage chạy bằng python3

# LatentVault trên Pri-DDXPlus, phiên bản hiện tại (GPU khoảng 20 GB)
.venv/bin/python scripts/lv_pri_lora.py --ds ddxplus --K 1 --seed 0   # đối chứng
.venv/bin/python scripts/lv_pri_lora.py --ds ddxplus --K 4 --seed 0   # LatentVault-LoRA

# biên dịch paper
cd paper/latentvault && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Kết quả được ghi vào `reports/latentvault/*.json`:
- `e0_*`, `e2_*`, `e2b_*`, `e3_*`: audit và mô phỏng;
- `e6_*`: LatentVault trên Pri-MedQA;
- `lvpri*_*`: các phiên bản soft prompt trên Pri-DDXPlus;
- `lvlora_*`: phiên bản LoRA.

Các prefix `lvpri_`, `lvpri2_`, `lvpri3_` là các phiên bản giao thức trong mục 3.3. Chỉ `lvpri3_` và `lvlora_` dùng giao thức chọn checkpoint theo dev.
