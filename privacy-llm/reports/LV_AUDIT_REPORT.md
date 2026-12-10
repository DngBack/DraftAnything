# Audit PrivacyRestore và các benchmark của nó: excess leakage ngoài output được phép

Bản nháp ngày 30/11/2026. Phần đo bằng GPU (E1: tái lập, E2: tấn công meta vector) **chưa chạy**: đang chờ quyền dùng GPU dùng chung.
Định nghĩa và ngưỡng: [docs/LATENTVAULT_SPEC.md](../docs/LATENTVAULT_SPEC.md). Kế hoạch: [docs/LATENTVAULT_PLAN.md](../docs/LATENTVAULT_PLAN.md).

## Tóm tắt

1. **Benchmark giải được ngay trên client.** TF-IDF + logistic regression (CPU) đạt MC1 100 / 100 / 92.3% trên Pri-DDXPlus / Pri-NLICE / Pri-SLJA (tập test đã dedup). Llama-2-7B có đủ ngữ cảnh chỉ đạt 64.9 / 80.3 / 69.6.
2. **Đáp án lộ gần hết span được "bảo vệ".** Chỉ biết chẩn đoán đã khôi phục được 95.6% loại span riêng tư của Pri-DDXPlus (prior: 29.7%).
3. **Với A thô, chính query đã che làm lộ thêm.** q̂ nâng recall thêm 27–34 điểm (7–9 bit) ngoài A trên Pri-DDXPlus, và 23–33 điểm trên D1.
4. **Code công bố khác paper ở cơ chế nhiễu và đường steering** (C1–C7, đọc code, chờ E1 xác nhận).

## 1. Local solver (E0)

`python scripts/lv_e0_local_solver.py` → `reports/latentvault/e0_local_solver.json`. Khoảng tin cậy 95% bằng bootstrap.

| MC1 (%) | Pri-DDXPlus | Pri-NLICE | Pri-SLJA |
|---|---|---|---|
| Llama-2-7B, đủ ngữ cảnh (paper) | 64.88 | 80.30 | 69.57 |
| PrivacyRestore (paper) | 62.97 | 62.23 | 35.47 |
| Local LR, query đầy đủ | 100.0 [100, 100] | 100.0 [100, 100] | 94.95 [93.3, 96.6] |
| Local LR, test đã dedup (n) | 100.0 (586) | 100.0 (116) | 92.3 (338) |
| Local LR, top-1 trên mọi nhãn | 100.0 (49 lớp) | 98.0 (47) | 77.8 (115) |
| Local LR, query đã che | 91.5 | 66.2 | 88.5 |

"Dedup" là các mẫu test mà cặp (tập span riêng tư, đáp án) không có trong train. Mức trùng ở cấp template: 62 / 82 / 48%.
Ngoài ra, 3.8% (Pri-DDXPlus) và 8.3% (Pri-SLJA) query đã che vẫn chứa nguyên văn đáp án.

## 2. Bản thân đáp án lộ gì (attacker chỉ biết A)

Attacker xếp hạng loại span theo p(loại | A), đếm trên train. Metric là recall@|S|.

| | prior | A = đáp án | A = hệ cơ quan (ICD-10) | A = khẩn cấp (severity ≤ 2) |
|---|---|---|---|---|
| Pri-DDXPlus | 29.7 | **95.6** | 30.3 | 29.9 |
| Pri-NLICE | 35.1 | 86.0 | — | — |
| Pri-SLJA | 29.3 | 60.1 | — | — |

## 3. Query đã che lộ thêm gì ngoài A (A6)

`python scripts/lv_e2_text_channel.py`. Mỗi loại span một logistic regression; base là one-hot(A), còn text là one-hot(A) + TF-IDF(q̂).

| Dataset / A | A | A + q̂ | Phần vượt (recall) | Cận dưới (bit, max_j) | Exposure (bit, tổng) |
|---|---|---|---|---|---|
| Pri-DDXPlus / đáp án | 95.6 | 95.2 | −0.3 | 0.01 | −0.8 |
| Pri-DDXPlus / hệ cơ quan | 30.3 | 64.3 | **+34.0** | 0.89 | 7.3 |
| Pri-DDXPlus / khẩn cấp | 29.9 | 56.6 | **+26.7** | 1.27 | 8.9 |
| Pri-NLICE / đáp án | 85.6 | 84.8 | −0.8 | 0.01 | −0.1 |
| Pri-SLJA / đáp án | 59.6 | 63.6 | +4.0 | 0.27 | 0.7 |
| D1 / hệ cơ quan | 55.5 | 79.0 | +23.4 | 0.47 | 5.4 |
| D1 / khẩn cấp | 43.2 | 76.0 | +32.8 | 0.59 | 10.3 |

Cách đọc hai cột bit:
- *Cận dưới* là max theo từng loại span của mức giảm cross-entropy. Đây là cận dưới hợp lệ của I(S; q̂ | A), sai khác do ước lượng.
- *Exposure* là tổng theo loại. Nó **không** phải cận, vì một nhân tố chung bị đếm lại ở mọi thuộc tính. Bản đầu của báo cáo này đã gọi nhầm tổng là cận dưới; đã sửa ngày 30/11.

Ở D2 (Pri-MedQA v0.1), macro AUC của hạng mục nhạy cảm là 0.687 khi chỉ biết A, và 0.839 khi có thêm q̂.

## 4. Code và paper khác nhau ở đâu (đọc tĩnh commit 099ee08)

| # | Nội dung | Trạng thái |
|---|---|---|
| C1 | Đường đánh giá cộng **một vô hướng** Laplace(1/75) cho mỗi head (`shape[0]` = batch = 1), nằm trong span{𝟙} và khử được bằng cách trừ trung bình | Có test tái hiện (`tests/test_leakage.py`); chờ E1 |
| C2 | Cơ chế như paper (‖N‖ ≈ d/ε ≈ 299 so với ‖Z‖ = 1) có trong code nhưng không được gọi khi đánh giá | Chờ E1 (`client_faithful`) |
| C3 | Chuẩn hoá theo head thay vì toàn cục | Chờ E1 |
| C4 | Công thức steering khác Eq. 4: có hệ số chiếu ⟨u, r̂⟩, áp mọi vị trí, có `multiplier` | Chờ E1 |
| C5 | Lúc đánh giá, server nhận tên span (mô phỏng) | Ghi nhận |
| C6 | Code tấn công không công bố | Ghi nhận |
| C7 | Train dùng chuẩn hoá toàn cục, đánh giá dùng chuẩn hoá theo head; steering lúc đánh giá ước gấp khoảng K lần | Chờ E1 (`released_nonoise` vs `client_nonoise`) |

**Trước khi công bố bất kỳ điều gì về C1–C7:** chạy E1 với cả 6 cấu hình, gửi kết quả cho tác giả, và mô tả trung tính hành vi của code.

## 5. Còn thiếu (cần GPU)

- E1: tái lập MC1 (`bash scripts/lv_pr_pipeline.sh <ds>`), 6 cấu hình nhiễu.
- E2: tấn công A2 (NNLS trên codebook công khai) và A4 (Patchscopes) lên meta vector, vượt base (A, q̂). Rồi đánh giá gate G1.
