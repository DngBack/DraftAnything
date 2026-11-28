# Phase 1: audit tính hợp lệ của thực nghiệm (26/11/2026)

- Kế thừa: [261126_plan_01](261126_plan_01_PartScribe_v2_C3_va_ke_hoach_thuc_nghiem.md), mục 6, Phase 1.
- Mô hình được audit: bản chốt nfd / char v3 350k, VAE `vae_vn32`, evaluator LocalOCR. Mọi số liệu đều trên **val**; test chưa mở.
- Kết quả máy đọc: [audit/leakage_v1.json](audit/leakage_v1.json), [audit/vae_marks_v1.json](audit/vae_marks_v1.json),
  [audit/per_char_v3_350k.md](audit/per_char_v3_350k.md).

## Tóm tắt

| Việc | Trạng thái | Kết luận |
|---|---|---|
| 1.1 Leakage, supports | Xong | Không có rò rỉ nghiêm trọng. 1 ảnh train chứa `Ử` hoa (ghi nhận). Evaluator được **chọn checkpoint** trên chính 30 writer val |
| 1.2 VAE trên dấu hiếm | Xong | **VAE không phải nút thắt**: OCR trên ảnh tái tạo giảm ≤ 0,2 điểm ở mọi nhóm; giữ 94% pixel dấu. Điều kiện tiên quyết của C3 2D alignment thỏa |
| 1.3 Chấm tay `pair_ok` | **Bộ chấm sẵn sàng, chờ người chấm** | 549 ảnh mù (nfd / char / thật) tại `runs/annot/kit_v1/` |
| 1.4 Per-character, per-dataset | Xong | Chênh lệch lớn giữa VNOnDB và ViHTGen; `ẹ` có `pair_ok` 0,94 dù quan sát thấy chấm dưới thường bị mất → cần chấm tay |

## 1.1. Leakage và style supports (`scripts/audit_leakage.py`)

| Kiểm tra | Kết quả |
|---|---|
| Ký tự giữ lại (thường) trong VN train / HAT / PNL train | 0 / 0 / 0 |
| Ký tự giữ lại dạng **hoa** trong VN train | **1 ảnh**: `CỬ` (ViHTGen, writer 197, chỉ số 88003) |
| Dạng hoa trong HAT, PNL train | 0, 0 (đã lọc cả hai dạng) |
| Writer VN train ∩ val; PNL train ∩ PNL test; chỉ số train ∩ val | rỗng |
| Supports của `std_vn` (2.847 job), `std_pnl` (1.653 job) | không chứa ảnh đích, không cùng transcript, không khác writer, không chứa ký tự giữ lại |
| Pool support của `eval_holdout` | 11.603 ảnh val đã lọc, 0 ảnh có ký tự giữ lại |
| Evaluator OCR | train trên train đầy đủ + HAT, không bao giờ train trên val; **nhưng `best.pt` được chọn trên 30 writer val** |

Đánh giá:
- `CỬ`: protocol v1 chỉ đòi loại dạng thường trong VN train. Vì token NFD dùng chung giữa hoa và thường, ảnh này dạy đúng tổ hợp
  u + móc + hỏi. Ảnh hưởng nhỏ (1/96.374 ảnh, không sinh được dạng thường từ đó), nhưng phải ghi trong paper. Các run mới
  (glyph, nfd_sum) **giữ nguyên** dữ liệu này để so sánh công bằng với `_lt`; protocol v2 (Phase 2.4) phải lọc cả hai dạng.
- Evaluator chọn trên val: không có gradient tới generator, nhưng evaluator được tinh chỉnh trên đúng các writer dùng để chấm.
  Chặn trên từ ảnh thật hơi lạc quan. Nên ghi rõ, hoặc chọn evaluator trên một tập writer train giữ riêng.

## 1.2. VAE trên dấu hiếm (`scripts/audit_vae_marks.py`)

11.786 từ val đầy đủ (gồm ký tự giữ lại, mà VAE chưa thấy khi train). Tái tạo bằng mean của posterior, giống cách tạo đích cho generator.

| Nhóm ký tự | n | LocalOCR ảnh thật | ảnh tái tạo | Giảm |
|---|---:|---:|---:|---:|
| Không dấu | 28.020 | 0,910 | 0,908 | +0,002 |
| Dấu khác | 8.143 | 0,812 | 0,810 | +0,002 |
| **Dấu nặng** | 1.792 | 0,823 | 0,821 | +0,002 |
| Ký tự giữ lại | 183 | 0,656 | 0,661 | −0,005 |

Pixel mực (> 0,5) còn lại sau tái tạo:

| Nhóm từ | Dấu, chấm (thành phần nhỏ) | Thân chữ |
|---|---:|---:|
| Mọi từ | 94,1% | 98,0% |
| Từ có dấu nặng | 94,7% | 98,1% |
| Từ có ký tự giữ lại | 95,8% | 98,1% |

Kết luận: VAE giữ dấu gần như nguyên vẹn. **Việc mất chấm dưới ở ảnh sinh xảy ra trong generator**, không phải VAE. Component-level
2D alignment (C3, mục 3.2 của plan) không bị chặn bởi VAE.

## 1.4. Per-character, per-dataset (`scripts/per_char_report.py`)

Trên bản ghi `runs/eval/vn_v3_350000` (trọng số raw, seed lấy mẫu 0).

| Nhóm | n vị trí | writer | char `pair_ok` | nfd `pair_ok` [CI 95%] | Ảnh thật (OCR) |
|---|---:|---:|---:|---|---:|
| Mọi ký tự giữ lại, VNOnDB | 147 | 11 | 0,02 | **0,88** [0,82..0,92] | 0,71 |
| Mọi ký tự giữ lại, ViHTGen | 36 | 16 | 0,00 | **0,58** [0,41..0,74] | 0,44 |

Phát hiện:
1. **Mất cân bằng nguồn:** 80% vị trí giữ lại thuộc 11 writer VNOnDB. Với ViHTGen, `pair_ok` thấp hơn nhiều, và OCR đọc cả ảnh thật
   cũng kém (0,44). Phải báo cáo riêng theo nguồn; nếu không, con số chung bị VNOnDB chi phối.
2. **Ảnh sinh "dễ đọc" hơn ảnh thật:** với `ễ` (0,88 so với 0,44), `ử` (0,84 so với 0,48), nfd vượt xa ảnh thật. Ảnh sinh đều nét
   hơn chữ thật nên dễ đọc hơn; đó không phải bằng chứng là giống người viết hơn.
3. **`ẹ` có `pair_ok` 0,94 (ok 1,00)**, trong khi quan sát định tính (report 261122 mục 7.1) là chấm dưới thường bị mất. Hoặc
   LocalOCR vẫn suy ra `ẹ` từ dấu vết khác ngoài chấm, hoặc quan sát định tính sai. **Đây là lý do chính phải chấm tay (1.3).**
4. Nhóm đối chứng quá nhỏ để phân tích theo ký tự (chỉ 14 ký tự có n ≥ 10). Phân tích lỗi chấm dưới trên ký tự đã thấy cần tập riêng.

## Phát hiện phụ trong lúc audit

- **Seed lấy mẫu gây dao động khoảng 4 điểm:** chạy lại v3 350k với `--bs 24` (nhiễu khác) cho nfd `pair_ok` C1+C2 = 0,860,
  so với 0,823 đã báo cáo (`--bs 48`). Cần báo cáo trung bình nhiều seed lấy mẫu, và không coi chênh lệch < 5 điểm giữa các checkpoint là có ý nghĩa.
- **Không nhất quán về loại trọng số:** `final_v3_350k.json` ghi `weights: ema`, nhưng `pair_ok` của bản chốt được đo bằng trọng số
  **raw** (`runs/eval/vn_v3_350000/*.json`). Metric chuẩn (FID/HWD/CER) dùng EMA. Phải ghi rõ trong paper hoặc đo lại `pair_ok` bằng EMA.
- Kết quả 100k `vn_lt_local_100000` (19/11) được đo trước bản sửa vạch mép (21/11). Cổng visual archetype vì thế chấm lại cả bốn nhánh
  bằng code hiện tại.

## 1.3. Bộ chấm tay (`scripts/make_annotation_kit.py`, `scripts/analyze_annotation.py`)

- `eval_holdout.py` có thêm `--save-images` để lưu **đúng những ảnh đã được chấm điểm**.
- Bộ chấm `runs/annot/kit_v1/`: 549 ảnh (183 nfd + 183 char + 183 ảnh thật của cùng từ), xáo trộn, mù nhánh. Mỗi vị trí chọn:
  Đúng / Sai dấu / Thiếu dấu / Không đọc được.
- Mở `index.html` offline, lưu trong trình duyệt, xuất `annotations.csv`. `key.json` chứa nhánh và nhãn tự động; người chấm không được mở.
- Phân tích: độ đúng theo người (CI theo writer), độ đồng thuận và kappa của `pair_ok` và OCR-ok với người, tỉ lệ dương tính giả;
  với hai người chấm thì có thêm kappa giữa người chấm.
- Tự kiểm tra: một người chấm giả chép `pair_ok` cho đồng thuận 1,0 và độ đúng nfd 0,869 (bộ ảnh này, seed khác bản báo cáo).
- **Việc của người dùng:** cần ít nhất 1, tốt nhất 2 người chấm độc lập (ước khoảng 30–45 phút mỗi người).

## 1.3b. Kết quả lượt chấm thứ nhất: **Claude (mô hình thị giác), không phải người** (26/11)

Người dùng yêu cầu agent tự chấm. Đây là **nhãn của mô hình**, chỉ dùng làm kiểm tra sơ bộ và người chấm thứ ba; claim trong paper
vẫn cần ít nhất một người chấm thật. Cách làm: chỉ dùng `items.json` (từ + vị trí), **không mở `key.json` trước khi chấm xong**;
tờ 25 ảnh, phóng to các mục khó; quy ước: dấu nằm lệch nhưng vẫn gán được cho ký tự đích → Đúng; thân chữ sai (mẹ → "mỗ") → Không đọc được;
thiếu móc của ư/ơ → Thiếu dấu. File: `runs/annot/kit_v1/annotations_claude.csv`, `analysis_claude.json`.

| Nhánh | n | Claude: Đúng [CI 95% theo writer] | Nhãn tự động | Đồng thuận | kappa | Dương tính giả của nhãn tự động |
|---|---:|---|---:|---:|---:|---:|
| nfd | 183 | **0,83** [0,77..0,87] | `pair_ok` 0,87 | 0,79 | 0,17 | 14,5% |
| char | 183 | 0,02 [0,00..0,03] | `pair_ok` 0,01 | 0,98 | ≈ 0 | – |
| Ảnh thật | 183 | 0,66 [0,52..0,78] | OCR 0,66 | 0,68 | 0,28 | 24% |

Theo ký tự (nfd; Claude / `pair_ok`): `ẹ` 0,94 / 0,97 · `ễ` 1,00 / 0,88 · `ẻ` 0,94 / 0,69 · `é` 0,84 / 0,87 · `ử` 0,81 / 0,84 ·
`ẳ` 0,79 / 0,95 · `è` 0,64 / 0,86 · **`ỡ` 0,30 / 0,80** (n = 10) · `ỷ` 0,80 / 0,80.
Theo nguồn (nfd): VNOnDB 0,86 / 0,92; ViHTGen 0,69 / 0,67.

Đọc kết quả:
1. **Ở mức tổng, `pair_ok` khớp với đánh giá thị giác**: nfd 0,83 so với 0,87, char ≈ 0 ở cả hai. Kết luận chính (nfd ≫ char) đứng vững.
2. **Ở mức từng ảnh, `pair_ok` nhiễu**: kappa chỉ 0,17. Một phần do tỉ lệ đúng cao (nghịch lý prevalence), một phần do ảnh 32 px khó chấm.
   `pair_ok` lạc quan khoảng 4 điểm, tập trung ở `ỡ` (mô hình hay vẽ `ỗ`/`ở` hoặc mất móc), `ẳ`, `è`.
3. **`ẹ` ký tự giữ lại có chấm dưới thật** (0,94): nghi vấn ở mục 1.4 không đúng với `ẹ` giữ lại. Lỗi mất chấm dưới đã ghi nhận trước đây
   (report 261122 mục 7.1) cần kiểm lại trên ký tự **đã thấy** (ạ, ộ) và chữ hoa, không phải `ẹ`.
4. Ảnh thật chỉ đúng 0,66 theo Claude (ViHTGen 0,44): nhiều ảnh thật bị cắt mất dấu hoặc viết cẩu thả. Ảnh sinh nfd "rõ" hơn ảnh thật.
5. Giới hạn: một người chấm (mô hình), không có kappa giữa người chấm; quy ước về móc ư/ơ chặt, ảnh hưởng mạnh tới `ỡ`, `ử`.
