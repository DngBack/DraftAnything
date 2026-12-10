# Sinh chữ viết tay cho nhiều ngôn ngữ Latin từ dữ liệu của một vài ngôn ngữ, nhờ phân rã NFD

- Ngày: 25/11/2026. Loại: plan để brainstorm. **Chưa có thí nghiệm nào chạy theo hướng này**, ngoài một lượt sinh thử định tính (mục 2.2).
- Kế thừa:
  - [Khảo sát sinh chữ viết tay cho ngôn ngữ dùng chữ Latin](Khảo%20sát%20sinh%20chữ%20viết%20tay%20cho%20ngôn%20ngữ%20dùng%20chữ%20Latin.md), gọi tắt là "khảo sát";
  - [stage1_deviation.md](../../PartScribe/docs/stage1_deviation.md), [final_v3_350k.json](../../PartScribe/docs/final_v3_350k.json);
  - benchmark v2: [report_03](261125_report_03_PartScribe_tren_benchmark_v2.md), [report_04](261125_report_04_PartScribe_truoc_va_sau_PNL_tren_benchmark_v2.md).
- Số liệu mới trong tài liệu này: script [`artifacts/latin_nfd_plan/coverage_stats.py`](../../artifacts/latin_nfd_plan/coverage_stats.py), kết quả ở [`artifacts/latin_nfd_plan/coverage_stats.json`](../../artifacts/latin_nfd_plan/coverage_stats.json).
- **Quy ước:** mỗi mục có dòng *Nguồn* ghi đường dẫn tới report, run hoặc output được trích. Đường dẫn tính từ `hand_writting/`; liên kết trong file là đường dẫn tương đối từ `VATr-pp/docs/`.

---

## 0. Tóm tắt

**Ý tưởng.** Các ngôn ngữ dùng chữ Latin chia sẻ gần hết chữ cái gốc, và một phần dấu. Nếu nội dung được biểu diễn bằng token NFD (chữ gốc, dấu biến đổi, dấu thanh), mô hình học từ dữ liệu của một vài ngôn ngữ có thể **ghép** ra glyph của ngôn ngữ khác mà không cần ảnh viết tay của ngôn ngữ đó.

**Đóng góp chuyển từ kiến trúc sang bài toán và dữ liệu:**
1. Định nghĩa bài toán *sinh chữ viết tay chuyển ngôn ngữ theo thành phần* (cross-lingual compositional HTG);
2. Một benchmark và protocol giữ lại theo ngôn ngữ và theo tầng tổ hợp;
3. Một bộ test chữ viết tay thật nhỏ cho các ngôn ngữ chưa có dữ liệu (Ba Lan, Thổ Nhĩ Kỳ, Rumani...);
4. Phân tích cái gì chuyển được và cái gì không.

**Kết luận khả thi:** **khả thi nếu thu hẹp claim.**
- Phiên bản "chỉ học tiếng Việt, sinh được hầu hết ngôn ngữ Latin" **không đứng được**. Mọi dấu trong dữ liệu Việt chỉ nằm trên nguyên âm, và 7 dấu của châu Âu không có trong tiếng Việt (mục 3.1).
- Phiên bản đứng được là: **4 ngôn ngữ nguồn có dữ liệu thật mức từ** (Việt, Anh, Pháp, Đức) **phủ đủ thành phần** cho Tây Ban Nha, Bồ Đào Nha và Ý; phủ Thổ Nhĩ Kỳ trừ `ı İ`; phủ Rumani nếu viết `ş ţ` bằng cedilla. Séc và Ba Lan cần thêm dấu mới, và đây là phần nghiên cứu mở.

**Nút thắt lớn nhất không nằm ở mô hình** mà ở **đánh giá**: làm sao đo độ đọc được của chữ sinh cho ngôn ngữ không có bộ HTR, và ở **chuẩn hóa dữ liệu** giữa các bộ khác độ cao, khác cách thu (online hoặc scan).

**Đủ contribution để đăng chưa:** **hiện tại chưa**, vì chưa có kết quả thực nghiệm nào theo hướng này. Nếu làm đủ gói tối thiểu ở mục 8.1 thì đủ cho ICDAR hoặc WACV; hội nghị hàng đầu (CVPR, ICCV, NeurIPS main) khó, vì phương pháp gần như không mới. Hai phản biện nguy hiểm nhất: **đánh giá không thuyết phục** và **chữ sinh không chứng minh được là có ích hơn font viết tay** (mục 8.2).

**Venue:** nên nhắm hội nghị trước, phù hợp nhất là ICDAR (main track). Bản mở rộng đi IJDAR hoặc Pattern Recognition. Nếu bộ dữ liệu thu được đủ lớn, có thể cân nhắc NeurIPS Datasets and Benchmarks hoặc Scientific Data (mục 9).

---

## 1. Ý tưởng và câu hỏi nghiên cứu

PartScribe đã cho thấy **trong tiếng Việt**: token NFD cho phép sinh ký tự chưa từng có ảnh thật. Hướng mới mở rộng phép thử này từ "ký tự chưa thấy" sang "**ngôn ngữ chưa thấy**".

| Mã | Câu hỏi |
|---|---|
| RQ1 | Mô hình học từ một số ngôn ngữ nguồn có sinh đúng chữ của ngôn ngữ đích chưa thấy không, khi mọi thành phần NFD của ngôn ngữ đích đã có trong nguồn? |
| RQ2 | Phép ghép đi được bao xa: dấu cũ trên nguyên âm mới, dấu cũ trên **phụ âm** (ñ, ś, ğ), chữ hoa có dấu? |
| RQ3 | Với **dấu chưa từng thấy** (caron, ring, ogonek...), cần bao nhiêu mẫu thật để học, và một prior hình dạng từ font có thay được dữ liệu thật không? |
| RQ4 | Phong cách người viết có giữ được khi viết một ngôn ngữ mà người đó chưa từng viết không? |
| RQ5 | Đo lỗi dấu thế nào cho ngôn ngữ không có bộ nhận dạng chữ viết tay (HTR)? |

---

## 2. Bằng chứng hiện có

### 2.1. Trong tiếng Việt: ghép dấu hoạt động

Val, chỉ số `pair_ok` đo bằng LocalOCR.

*Nguồn:*
- số liệu: [`PartScribe/docs/final_v3_350k.json`](../../PartScribe/docs/final_v3_350k.json), khóa `heldout_pair_ok_val.v3_350k`;
- output chấm từng mẫu: [`PartScribe/runs/eval/vn_v3_350000/`](../../PartScribe/runs/eval/vn_v3_350000/) (`nfd.json`, `char.json`, `compare_pairs.json`, `*_records.jsonl`);
- checkpoint: `PartScribe/runs/gen_vn_nfd_v3/snap_350000.pt`, `PartScribe/runs/gen_vn_char_v3/snap_350000.pt` (EMA);
- bộ chấm: [`PartScribe/runs/eval_ocr_vn_local/best.pt`](../../PartScribe/runs/eval_ocr_vn_local/) (LocalOCR), script [`PartScribe/scripts/eval_holdout.py`](../../PartScribe/scripts/eval_holdout.py) với `--pairs`.

| Nhóm giữ lại | `char` | `nfd` |
|---|---|---|
| C1 + C2 | 0,006 | **0,823**, chênh CI 95% [+0,70; +0,88] |
| C3 (`ẳ`, cặp dấu chưa từng thấy) | | 0,842 (n nhỏ) |
| Đối chứng | 0,972 | 0,973 |

Đây là bằng chứng mạnh nhất cho RQ1. Nhưng mọi tổ hợp trong phép thử này đều là **dấu trên nguyên âm**, và nằm trong cùng một ngôn ngữ, cùng một miền dữ liệu.

### 2.2. Lượt sinh thử nhiều ngôn ngữ, định tính, chưa đo

Checkpoint v3 350k, 4 writer val.

*Nguồn:*
- ảnh sinh: [`artifacts/partscribe_multilingual/`](../../artifacts/partscribe_multilingual/) (`overview_exact.png`, mỗi ngôn ngữ một file `.png`), danh sách câu và cấu hình ở [`items.json`](../../artifacts/partscribe_multilingual/items.json);
- script: [`artifacts/partscribe_multilingual/gen_multilingual.py`](../../artifacts/partscribe_multilingual/gen_multilingual.py);
- checkpoint: `PartScribe/runs/gen_vn_nfd_v3/snap_350000.pt` (EMA).
- Từ đọc được ở nhiều câu: "Bonjour le monde", "Guten Morgen", "Così è la città".
- Có lỗi thay chữ: "Où **s**t", "Ca**ti**" (thay vì "Café"), "Hello **Vorla**".
- Dấu sắc của `é` bị lệch chỗ. Đây là ký tự giữ lại, tức trường hợp zero-shot.
- Đây chỉ là quan sát bằng mắt trên khoảng 25 câu, **không phải kết quả**.

### 2.3. Benchmark v2: từ chưa thấy trong tiếng Việt

*Nguồn:*
- report: [`VATr-pp/docs/261125_report_03_PartScribe_tren_benchmark_v2.md`](261125_report_03_PartScribe_tren_benchmark_v2.md), [`VATr-pp/docs/261125_report_04_PartScribe_truoc_va_sau_PNL_tren_benchmark_v2.md`](261125_report_04_PartScribe_truoc_va_sau_PNL_tren_benchmark_v2.md); cách dựng benchmark ở [`261125_report_02`](261125_report_02_Benchmark_v2_tu_chua_thay_va_cham_mu.md);
- output: [`VATr-pp/runs/partscribe_benchmark_v2_261125/`](../runs/partscribe_benchmark_v2_261125/), [`VATr-pp/runs/partscribe_v2_vs_v3_benchmark_v2_261125/`](../runs/partscribe_v2_vs_v3_benchmark_v2_261125/), danh sách từ ở [`VATr-pp/runs/claude_blind_grading_v2_261125/`](../runs/claude_blind_grading_v2_261125/).

Theo report_03 và report_04: exact khoảng 65–73% (Claude chấm mù, tập sạch 86 mục), hơn VATr++ 100k khoảng 14–19 điểm. Kết quả này cho biết mô hình đã tổng quát hóa được sang **từ** chưa thấy trong tiếng Việt, nhưng chưa nói gì về ngôn ngữ khác.

---

## 3. Phân tích độ phủ trên dữ liệu thật (số liệu mới)

**Cách đo** (`coverage_stats.py`):
- Đếm số ảnh có chứa từng glyph trong dữ liệu train thật của PartScribe v3: VNOnDB, ViHTGen, PNL (100.997 ảnh), cộng HAT2023 (98.421 ảnh, chỉ nội dung). Đã áp protocol giữ lại v1.
- Mỗi glyph của ngôn ngữ đích được xếp vào một nhóm, ngưỡng là **≥ 20 ảnh**:
  - **thấy nguyên**: chính glyph đó có trong dữ liệu;
  - **ghép, cùng lớp**: chưa thấy nguyên, nhưng chữ gốc và mọi dấu đều đã thấy, và dấu đã xuất hiện trên cùng lớp chữ (nguyên âm với nguyên âm, phụ âm với phụ âm);
  - **ghép, lớp mới**: như trên, nhưng dấu chỉ từng xuất hiện trên lớp kia, ví dụ dấu ngã trên phụ âm `n` trong `ñ`;
  - **thiếu**: chữ gốc hoặc một dấu chưa đủ 20 ảnh.
- Bảng chữ của từng ngôn ngữ lấy theo khảo sát (chữ chính, cả hoa và thường), gõ tay, chưa đối chiếu với file CLDR.

*Nguồn chung cho mục 3:*
- script và kết quả: [`artifacts/latin_nfd_plan/coverage_stats.py`](../../artifacts/latin_nfd_plan/coverage_stats.py), [`artifacts/latin_nfd_plan/coverage_stats.json`](../../artifacts/latin_nfd_plan/coverage_stats.json);
- dữ liệu đầu vào: `PartScribe/data/vn/train.h5` (VNOnDB + ViHTGen, split `train` và `hat_ocr`), [`PartScribe/data/pnl32.npz`](../../PartScribe/data/pnl32.json) (PNL, đóng gói bằng [`scripts/prepare_pnl.py`](../../PartScribe/scripts/prepare_pnl.py)), `PartScribe/data/iam64.npz` (IAM, [`scripts/prepare_iam.py`](../../PartScribe/scripts/prepare_iam.py));
- protocol giữ lại áp lúc nạp: [`PartScribe/docs/holdout_protocol_v1.json`](../../PartScribe/docs/holdout_protocol_v1.json).

### 3.1. Chỉ dùng dữ liệu Việt

| Ngôn ngữ | Glyph | Thấy nguyên | Ghép, cùng lớp | Ghép, lớp mới | Thiếu |
|---|---:|---:|---:|---:|---|
| Anh | 52 | 52 | 0 | 0 | 0 |
| Ý | 66 | 62 | 4 (`è é È É`) | 0 | **0** |
| Tây Ban Nha | 66 | 60 | 2 (`é É`) | 2 (`ñ Ñ`) | 2 (`ü Ü`) |
| Bồ Đào Nha | 78 | 72 | 2 (`é É`) | 0 | 4 (`ç ü` hoa và thường) |
| Rumani | 62 | 56 | 2 (`î Î`) | 0 | 4 (`ș ț` hoa và thường) |
| Pháp | 84 | 62 | 8 (`è é î û`, hoa và thường) | 0 | 14 (`ç ë ï ü ÿ æ œ`, hoa và thường) |
| Đức | 59 | 52 | 0 | 0 | 7 (`ä ö ü ß` và chữ hoa) |
| Thổ Nhĩ Kỳ | 58 | 46 | 0 | 2 (`ğ Ğ`) | 10 (`ç ö ü ş ı İ`, hoa và thường) |
| Ba Lan | 70 | 54 | 0 | 8 (`ć ń ś ź`, hoa và thường) | 8 (`ą ę ż ł`, hoa và thường) |
| Séc | 82 | 62 | 2 (`é É`) | 0 | 18 (caron, ring) |
| Việt | 178 | 160 | 18 (các ký tự giữ lại) | 0 | 0 |

*Nguồn:* `coverage_stats.json`, khóa `pools["VN (train+PNL+HAT)"].per_language`.

`è é` nằm trong nhóm "ghép" vì protocol v1 giữ chúng lại: với tiếng Việt chúng là zero-shot. Trong một hệ nhiều ngôn ngữ, chúng sẽ có dữ liệu thật từ tiếng Pháp.

**Mọi dấu trong dữ liệu Việt chỉ nằm trên nguyên âm.** Số ảnh theo từng dấu: mũ 59.121, sắc 42.440, móc 32.256, huyền 28.989, nặng 26.217, hỏi 15.033, ngã 7.847, trăng 6.720 (*nguồn:* `coverage_stats.json`, khóa `pools["VN (train+PNL+HAT)"].marks`). Vì vậy `ñ ć ń ś ź ğ` là phép ghép **khó hơn** mọi thứ PartScribe đã thử: dấu quen nhưng đặt trên phụ âm, mà phụ âm có thể có nét lên cao như `ś`.

### 3.2. Thêm dữ liệu Anh, Pháp, Đức

*Nguồn:* `coverage_stats.json`, khóa `alphabet_level_extension`.

Bước này tính theo bảng chữ, giả định RIMES và CVL/ScaDS có đủ glyph. Đây là giả định cần kiểm tra trên dữ liệu thật, nhất là với glyph hiếm như `ÿ`.

| Ngôn ngữ đích | Còn thiếu khi nguồn = Việt + Anh + Pháp + Đức |
|---|---|
| Tây Ban Nha, Bồ Đào Nha, Ý | **không thiếu** |
| Thổ Nhĩ Kỳ | `ı İ` (dotless i, dấu chấm trên) |
| Rumani | `ș ț` (comma below). Nếu văn bản dùng `ş ţ` (cedilla) thì không thiếu |
| Ba Lan | `ą ę ż ł` (ogonek, dấu chấm trên, `ł`) |
| Séc | 18 glyph: caron (`č ď ě ň ř š ť ž`) và ring (`ů`) |

Thêm Tây Ban Nha và Bồ Đào Nha vào nguồn **không phủ thêm dấu nào**. Vậy hai ngôn ngữ này nên làm **đích**, không làm nguồn.

### 3.3. Tần suất chữ cái hiếm

Chữ không có trong bảng chữ Việt chính thức chỉ xuất hiện qua từ mượn:

| | `j` | `J` | `w` | `W` | `z` | `Z` | `f` | `F` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Số ảnh, dữ liệu Việt | 46 | 91 | 119 | 135 | 156 | 140 | 274 | 340 |

*Nguồn:* `coverage_stats.json`, khóa `letter_image_counts`. Danh sách ký tự IAM giữ lại ở [`PartScribe/docs/holdout_protocol_v1.json`](../../PartScribe/docs/holdout_protocol_v1.json).

Để so sánh: chữ `n` có 67.474 ảnh. Tiếng Ý dùng `z` và `f` thường xuyên, nên "Việt–Ý tương đồng 100%" **đúng về dấu nhưng không đúng về tần suất**. IAM bổ sung `f w z` (ví dụ `f` lên 4.570 ảnh), nhưng protocol IAM giữ lại `j q J Y`, nên `j` vẫn chỉ có 46 ảnh.

### 3.4. Độ dài từ và chuỗi ký tự

| | Việt (train) | IAM (split VATr) |
|---|---|---|
| Độ dài trung bình của từ | 3,36 | 3,90 (tập test) |
| Tỉ lệ từ dài ≥ 8 chữ | **0,16%** | **0%** (split chỉ có từ ≤ 7 chữ) |

**Cả hai bộ nguồn gần như không có từ dài.** Trong khi đó tiếng Đức, Ý, Pháp có nhiều từ dài 8–15 chữ ("Buongiorno", "Entschuldigung", "aujourd'hui"). Đây có thể là nguồn lỗi lớn nhất khi chuyển ngôn ngữ, và nó **độc lập với dấu**.

*Nguồn:* `coverage_stats.json`, khóa `sequence_shift`.

Về cặp chữ liên tiếp: 99,7% cặp chữ (tính theo lượt xuất hiện) trong tập test IAM đã xuất hiện ít nhất một lần trong từ Việt, và 94,0% xuất hiện ≥ 20 lần. Các cặp chưa thấy chủ yếu là `yi ws gy sw rf`. Vậy chuỗi 2 chữ không phải vấn đề lớn với tiếng Anh. Với ngôn ngữ khác thì chưa đo, vì chưa có corpus.

### 3.5. Hiệu chỉnh nhận định ban đầu

- **"Việt và Ý tương đồng 100% sau phân rã":** đúng với dấu. Mọi glyph tiếng Ý đều ghép được, không thiếu thành phần nào. Nhưng có hai điều cần lưu ý: `f j w z` cực hiếm trong dữ liệu Việt (46–340 ảnh), và từ Ý dài hơn hẳn mọi từ Việt.
- **"Chỉ cần một ngôn ngữ nguồn":** không đủ cho phần lớn ngôn ngữ châu Âu, vì thiếu dấu hai chấm trên (diaeresis), cedilla và các dấu riêng. Cần nhiều ngôn ngữ nguồn bổ sung cho nhau về dấu (mục 3.2).

---

## 4. Phân tầng độ khó tổng quát hóa

Dùng làm trục chính cho cả benchmark lẫn bài báo:

| Tầng | Định nghĩa | Ví dụ, nguồn = Việt + Anh + Pháp + Đức | Kỳ vọng |
|---|---|---|---|
| T0 | Glyph thấy nguyên, **ngôn ngữ mới** (chuỗi chữ, độ dài từ mới) | từ Ý hoặc Tây Ban Nha không dấu | Bị độ dài từ chi phối |
| T1 | Dấu đã thấy, chữ gốc mới cùng lớp | `î û ì ò` (đã có ở Việt hoặc Pháp) | Cao. Đã có bằng chứng: C1 = 0,83 (`final_v3_350k.json`, `heldout_pair_ok_val.v3_350k.C1`) |
| T2 | Dấu đã thấy trên **lớp chữ mới** (phụ âm) | `ñ ć ń ś ź ğ` | **Chưa biết.** Đây là câu hỏi mới hay nhất |
| T3 | Chữ hoa có dấu chưa thấy | `Ñ Ś Ğ` | Đã có dữ liệu chữ hoa từ PNL; đo như C4 (`final_v3_350k.json`, `uppercase_C4_pnl_test`) |
| T4 | **Dấu chưa từng thấy** | caron, ring, ogonek, comma below, dấu chấm trên | Không thể từ token NFD thuần; cần prior hình dạng hoặc vài mẫu |
| T5 | Chữ không phân rã được | `ł ı ß æ œ ø` | Như T4, cộng thêm hình dạng chữ mới |

---

## 5. Thiết kế thí nghiệm

### 5.1. Dữ liệu nguồn và chuẩn hóa

| Ngôn ngữ | Bộ dữ liệu | Có writer ID | Mức | Việc phải làm |
|---|---|---|---|---|
| Việt | VNOnDB + ViHTGen (đang dùng) | có | từ | **Render lại VNOnDB từ InkML ở 64 px** (hiện chỉ có 32 px) |
| Anh | IAM (đang có, 64 px) | có | từ | Bỏ giới hạn ≤ 7 chữ nếu muốn có từ dài |
| Pháp | RIMES | có (khoảng 1.300 người viết) | từ | Tải, kiểm tra giấy phép, đóng gói |
| Đức | CVL (phần Đức), ScaDS.AI | có | từ | Như trên; CVL chỉ cho dùng phi thương mại |

**Ba việc chuẩn hóa bắt buộc:**
1. **Cùng độ cao.** Đề xuất 64 px cho tất cả. Muốn vậy, tiếng Việt phải render lại từ InkML.
2. **Cùng quy ước mực:** chuẩn hóa nền và độ đậm nét, như `ink_normalised` đã làm cho HAT.
3. **Gỡ gán ghép "ngôn ngữ = bộ dữ liệu = cách thu".** VNOnDB là nét online render ra, RIMES và IAM là ảnh scan. Nếu không xử lý, encoder style có thể học "đây là tiếng Pháp" từ đặc trưng scan, chứ không phải từ chữ. Cách kiểm tra: sinh chữ Pháp bằng style của người viết Việt và ngược lại, rồi đo HWD so với ảnh thật của chính người viết đó.

*Nguồn hiện trạng:* dữ liệu Việt 32 px ở `PartScribe/data/vn/` (HDF5 của VATr-pp); IAM 64 px ở `PartScribe/data/iam64.npz`; chuẩn hóa nền cho HAT ở hàm `ink_normalised` trong [`PartScribe/partscribe/datasets.py`](../../PartScribe/partscribe/datasets.py). Lý do tiếng Việt chỉ có 32 px: [`PartScribe/README.md`](../../PartScribe/README.md), mục "Ba quyết định cần biết".

### 5.2. Protocol

Mở rộng `holdout_protocol_v1` thành **protocol v2**, vẫn khóa bằng SHA-256 như cũ.

- **Giữ lại theo ngôn ngữ (leave-one-language-out):** ngôn ngữ đích không có ảnh nào trong train. Nếu ngôn ngữ đích có dữ liệu thật (như Pháp), dùng phần đó làm test.
- **Giữ lại theo tầng:** trong các ngôn ngữ nguồn, giữ lại một số tổ hợp để có test **có ảnh thật đối chiếu**.
  - T1 làm được ngay trên dữ liệu nguồn. Ví dụ giữ lại `ï` của tiếng Pháp: dấu hai chấm trên vẫn còn ở `ë ü` (Pháp) và `ä ö ü` (Đức).
  - **T2 không làm được trong 4 ngôn ngữ nguồn.** Trong Việt, Anh, Pháp, Đức, dấu trên phụ âm chỉ có `ç`, và cedilla chỉ đi với `c`; giữ lại `ç` thì mất hẳn cedilla, tức thành T4. Ảnh thật cho T2 phải lấy từ ngôn ngữ đích: `ñ` trong SPA-Sentences (Tây Ban Nha, mức câu, phải tự cắt từ) hoặc `ś ć ń ź` trong bộ thu mới (Ba Lan).
- **Khóa tiêu chí quyết định trước khi chạy**, như giai đoạn 1 đã làm với `stage1_probe_criteria.json`.
- **Tách val và test, mở test một lần.** Hiện mọi số của PartScribe đo trên val, và val cũng dùng để chọn checkpoint. Protocol v2 phải ghi rõ test chỉ mở một lần, sau khi đã chốt checkpoint và cấu hình sinh.

*Nguồn:* protocol v1 ở [`PartScribe/docs/holdout_protocol_v1.json`](../../PartScribe/docs/holdout_protocol_v1.json), mã kiểm tra SHA ở [`PartScribe/partscribe/holdout.py`](../../PartScribe/partscribe/holdout.py); tiêu chí khóa trước của giai đoạn 1 ở [`PartScribe/docs/stage1_probe_criteria.json`](../../PartScribe/docs/stage1_probe_criteria.json); việc chưa mở test ở `known_limitations` của [`PartScribe/docs/final_v3_350k.json`](../../PartScribe/docs/final_v3_350k.json).

### 5.3. Mô hình và baseline

| Biến thể | Mô tả | Mục đích |
|---|---|---|
| `char` | Mỗi ký tự một embedding | Mức sàn. Nhắc lại hạn chế đã biết: ký tự giữ lại có embedding ngẫu nhiên, nên cần thêm baseline công bằng hơn ở dòng dưới |
| `char-init` | Như `char`, nhưng embedding ký tự giữ lại được khởi tạo bằng embedding của chữ gốc | Baseline công bằng hơn cho câu hỏi "token NFD có thật sự cần không" |
| `nfd` | PartScribe hiện tại | Phương pháp chính |
| **VATr++** | Visual archetype từ glyph Unifont | Baseline ngoài, **đặc biệt quan trọng cho T4/T5**: nó sinh được mọi ký tự Unicode trên lý thuyết. Repo VATr-pp đã có mô hình tiếng Việt |
| `nfd + prior dấu` | Embedding của **dấu chưa thấy** được suy ra từ ảnh font của dấu đó, ví dụ một encoder nhỏ trên glyph dấu đứng riêng | Thử T4. Đây là cách dùng font khác với Part Tokenizer, vì chỉ áp cho dấu đơn lẻ, không đòi tự tách thành phần |
| **Một mô hình diffusion gần đây** (DiffusionPen, One-DM, hoặc CONSTANT nếu có code), train trên cùng dữ liệu nhiều ngôn ngữ | Baseline ngoài thứ hai | Reviewer sẽ hỏi so với mô hình sinh hiện đại, không chỉ VATr++ (mục 8.2, P4). Chọn ít nhất một; cần kiểm tra code và giấy phép |
| **Font viết tay** (render chữ bằng font viết tay có đủ dấu, có augmentation) | Baseline cho thí nghiệm HTR E8 | Không sinh theo người viết, nhưng là đối thủ thực tế nhất khi mục đích là tạo dữ liệu train (mục 8.2, P8) |

*Nguồn:*
- `char`, `nfd`: [`PartScribe/partscribe/content.py`](../../PartScribe/partscribe/content.py) (`ContentEncoder`), bảng ký tự và phân rã ở [`PartScribe/partscribe/charset.py`](../../PartScribe/partscribe/charset.py);
- VATr++ tiếng Việt: `VATr-pp/runs/component_continuation_250k_v1/last.pth` (250k) và `VATr-pp/runs/weights_upload_261114/baseline_175500.pth` (175,5k), là hai checkpoint đã dùng trong bảng metric chuẩn của [`PartScribe/README.md`](../../PartScribe/README.md); output metric ở `PartScribe/runs/std_vn/`;
- kết quả null của Part Tokenizer: [`PartScribe/runs/probes/verdict.txt`](../../PartScribe/runs/probes/verdict.txt), [`PartScribe/docs/stage1_deviation.md`](../../PartScribe/docs/stage1_deviation.md).

Không cần đổi kiến trúc generator. Chỉ cần mở rộng `charset.ALPHABET`, `MARKS` và `nfd_letter` cho bảng chữ mới, và thêm token cho `ł ı ß æ œ`.

### 5.4. Ma trận thí nghiệm chính

| # | Nguồn train | Đích đánh giá | Trả lời câu hỏi |
|---|---|---|---|
| E1 | Việt (mô hình hiện có) | Ý, Tây Ban Nha, Bồ Đào Nha, Rumani (chỉ glyph ghép được) | RQ1, RQ2 ở mức pilot |
| E2 | Việt + Anh | như E1 | Bổ sung `f w z` và chuỗi chữ tiếng Anh có giúp không |
| E3 | Việt + Anh + Pháp + Đức | Tây Ban Nha, Bồ Đào Nha, Ý, Rumani, Thổ Nhĩ Kỳ, Ba Lan (phần T2) | **Kết quả chính** |
| E4 | Bỏ lần lượt từng ngôn ngữ nguồn ở E3 (leave-one-language-out) | Pháp hoặc Đức làm đích, có test thật | RQ1, đối chiếu được với ảnh thật |
| E5 | E3 + k mẫu thật của một dấu mới, k ∈ {0, 10, 50, 200} | Séc (caron), Ba Lan (ogonek) | RQ3, đường cong hiệu quả dữ liệu |
| E6 | E3, `nfd + prior dấu` so với VATr++ | T4, T5 | RQ3, zero-shot |
| E7 | E3, đổi style giữa các bộ dữ liệu | mọi đích | RQ4 |
| **E8** | **Tăng cường dữ liệu cho HTR:** train HTR của ngôn ngữ đích trên (a) chữ sinh bởi `nfd`, (b) font viết tay, (c) chữ sinh bởi baseline, (d) kết hợp với ít ảnh thật nếu có | Test trên **ảnh thật** của ngôn ngữ đích: Pháp, Đức (leave-one-language-out), Tây Ban Nha, Bồ Đào Nha (mức dòng), bộ thu mới | Động cơ ứng dụng; trả lời "sao không dùng font" (mục 8.2, P7–P8) |
| **E9** | Phân tích quy ước viết tay của dấu: so ảnh thật và ảnh sinh của các dấu cùng mã Unicode nhưng khác cách viết (`ť ď` của Séc, comma below hay cedilla, dấu sắc Pháp so với dấu sắc Việt) | Ảnh thật nguồn và đích | Kiểm tra giả định "cùng token thì cùng hình" (mục 8.2, P9) |

Mỗi biến thể chạy `char`, `char-init` và `nfd`. Với tốc độ đo được (khoảng 5–7 giờ cho 100k bước trên H200 dùng chung; 300k bước khoảng 1 ngày; *nguồn:* trường `elapsed_s` trong `PartScribe/runs/gen_vn_nfd_v2/log.jsonl` (200k → 300k) và `PartScribe/runs/gen_vn_nfd_v3/log.jsonl` (300k → 400k)), E1–E4 với 3 biến thể khoảng **10–12 run, tức 2–3 tuần GPU**. Baseline diffusion ngoài và E8 (train nhiều HTR) cần thêm khoảng 1–2 tuần GPU.

### 5.5. Đánh giá

Đây là phần rủi ro nhất. Đề xuất dùng nhiều tầng, vì không tầng nào đủ một mình:

| Tầng | Công cụ | Đo gì | Hạn chế |
|---|---|---|---|
| A | HTR theo ngôn ngữ, train trên dữ liệu thật | CER, exact, độ đúng dấu | Chỉ có cho Việt, Anh, Pháp, Đức (có thể thêm Tây Ban Nha và Bồ Đào Nha ở mức dòng) |
| B | **HTR đa ngôn ngữ train trên ảnh tổng hợp** (render font viết tay có đủ dấu, cộng dữ liệu thật của nguồn) | Đọc được mọi ngôn ngữ đích | Nhận dạng tốt trên dữ liệu tổng hợp chưa chắc tốt trên chữ sinh. Phải kiểm chứng trên dữ liệu thật của Pháp và Đức |
| C | **Phép thử cặp `pair_ok` mở rộng**: sinh từ có dấu và không dấu, bộ nhận dạng phải phân biệt được (bản hiện tại: `PartScribe/scripts/eval_holdout.py --pairs`) | Riêng lỗi dấu, giảm việc OCR tự đoán dấu | Cần bộ nhận dạng biết dấu đích, tức tầng B |
| D | Chấm mù bằng Claude. **Chỉ dùng làm số phụ:** nhiều reviewer không chấp nhận LLM làm giám khảo chính, vì mô hình độc quyền không tái lập được (đã dùng ở [`261125_report_01_Cham_mu_Claude_benchmark_IN_HOA.md`](261125_report_01_Cham_mu_Claude_benchmark_IN_HOA.md) đến `261125_report_04`; script `VATr-pp/scripts/claude_blind_grading_v2.py`, `_score.py`, `_sheet.py`) | Exact và đúng dấu, theo ngôn ngữ | Phải đối chiếu với người chấm trên một tập con trước khi dùng làm số chính |
| E | **Người bản ngữ chấm**, quy mô nhỏ, ví dụ 3 người cho mỗi ngôn ngữ × 200 ảnh | Mức chuẩn; **dùng để kiểm chứng mọi metric tự động** | Tốn công; cần hướng dẫn chấm thống nhất; **báo cáo hệ số đồng thuận** (Krippendorff's α hoặc Fleiss' κ) |
| F | HWD, FID với ảnh thật của người viết (bản hiện tại: `PartScribe/scripts/eval_standard.py`) | Độ giống style | **Khi người viết chưa từng viết ngôn ngữ đích, HWD có thể đo nhầm khác biệt nội dung thành khác biệt style.** Cần người viết song ngữ để có đáp án (mục 6, điểm 3) |
| G | HTR train trên chữ sinh, test trên chữ thật (E8) | Chữ sinh có ích cho ứng dụng không | Đánh giá gián tiếp nhưng là thứ reviewer tin nhất |

**Quy tắc dùng metric:** một metric tự động (A, B, C, D) chỉ được dùng làm số chính sau khi đã chứng minh nó tương quan với người chấm (E) trên một tập con, và tương quan đó được báo cáo trong bài.

### 5.6. Pilot rẻ trước khi đầu tư (1–3 ngày)

Dùng mô hình v3 hiện có, không train thêm:
1. Lập danh sách từ thật của Ý, Tây Ban Nha, Bồ Đào Nha và Rumani **chỉ gồm glyph thuộc nhóm "thấy nguyên" hoặc "ghép"**, chia theo T0, T1, T2 và theo độ dài (≤ 7 chữ, 8–10, ≥ 11).
2. Sinh với 4 writer val, cấu hình mặc định.
3. Chấm mù (tầng D), kèm một nhóm đối chứng là từ Việt cùng độ dài.
4. **Tiêu chí đi tiếp, đề xuất, cần khóa trước khi chạy:**
   - T1: độ đúng dấu ≥ 70% mức của nhóm đối chứng Việt;
   - T0 với từ ≤ 7 chữ: exact không thấp hơn nhóm đối chứng quá 15 điểm;
   - Nếu T2 ≈ 0 thì giữ hướng này, nhưng đặt T2 làm phần "giới hạn" trong bài, không làm claim chính.

Pilot cũng trả lời ngay câu hỏi độ dài từ (mục 3.4). Nếu từ ≥ 8 chữ hỏng nặng, việc đầu tiên cần làm là bổ sung từ dài vào dữ liệu train, ví dụ bỏ giới hạn ≤ 7 chữ của IAM.

---

## 6. Đóng góp dự kiến cho bài báo

1. **Bài toán:** sinh chữ viết tay chuyển ngôn ngữ trong cùng hệ chữ Latin, theo thành phần. Theo khảo sát, chưa có bài đã được nhận nào coi dấu là thành phần tách được trong sinh chữ viết tay. Điều này cần kiểm tra lại kỹ trước khi viết (mục 7, rủi ro R5).
2. **Benchmark và protocol:** phân tầng T0–T5, giữ lại theo ngôn ngữ, khóa SHA, chuẩn hóa 4 bộ dữ liệu mức từ có writer ID về một định dạng chung.
3. **Dữ liệu:** một bộ test chữ viết tay **thật** nhỏ cho các ngôn ngữ chưa có dữ liệu mức từ: Ba Lan, Thổ Nhĩ Kỳ, Rumani, và có thể Séc, Ý. Ví dụ 20–30 người viết × 60–100 từ mỗi ngôn ngữ. **Nên có một nhóm người viết song ngữ**, viết cả tiếng mẹ đẻ lẫn một ngôn ngữ khác, để có đáp án cho đo style khi đổi ngôn ngữ (mục 5.5, tầng F). Ghi nhãn tiếng mẹ đẻ, có quy trình đồng thuận và giấy phép phát hành rõ ràng. Có thể dùng quy trình phiếu thu đã có ([`VATr-pp/docs/261118_phieu_thu_mau_20_nguoi_viet/`](261118_phieu_thu_mau_20_nguoi_viet/); kế hoạch thu ở [`261119_report_01`](261119_report_01_Phieu_thu_chu_viet_tay_ke_hoach_phan_cong_va_tien_do.md)). Đây là đóng góp khó sao chép nhất.
4. **Phân tích:** cái gì chuyển được (T1), cái gì là câu hỏi mở (T2, độ dài từ, miền dữ liệu), cái gì cần dữ liệu (T4, T5), kèm đường cong số mẫu cần cho dấu mới.
5. **Baseline:** `nfd` so với `char`, `char-init`, VATr++, một mô hình diffusion gần đây và font viết tay. Kết quả null của Part Tokenizer có thể đưa vào như một phân tích phụ.
6. **Ứng dụng:** chữ sinh giúp train HTR cho ngôn ngữ ít tài nguyên tốt hơn font viết tay (E8). Đây là phần biến bài từ "benchmark" thành "có ích".

---

## 7. Đánh giá khả thi

### 7.1. Theo từng khía cạnh

| Khía cạnh | Mức | Lý do |
|---|---|---|
| Mô hình | **Cao** | Không đổi kiến trúc, chỉ mở rộng bảng ký tự. Cơ chế ghép đã chứng minh trong tiếng Việt |
| Dữ liệu nguồn | **Trung bình** | Có đủ 4 bộ mức từ có writer ID, nhưng phải render lại VNOnDB ở 64 px, xin hoặc tải RIMES, CVL, ScaDS, và chuẩn hóa. Ước tính 1–2 tuần |
| Dữ liệu test thật cho ngôn ngữ đích | **Trung bình đến thấp** | Pháp và Đức có sẵn. Ba Lan, Thổ Nhĩ Kỳ, Rumani phải tự thu; người viết lý tưởng là người bản ngữ, và cần quy trình đồng thuận |
| Đánh giá | **Thấp đến trung bình, đây là rủi ro chính** | Không có HTR cho phần lớn ngôn ngữ đích; HTR tổng hợp chưa được kiểm chứng; chấm bằng người tốn công |
| Tính mới | **Trung bình** | Bài toán và protocol mới, theo khảo sát. Nhưng phân rã NFD là ý tưởng đơn giản, và đã quen thuộc trong nhận dạng chữ Việt. Giá trị nằm ở benchmark, dữ liệu và phân tích |
| Tài nguyên tính toán | **Cao** | 2–3 tuần GPU cho phần chính |
| Thời gian | **Khoảng 3–4 tháng** cho bản nộp hội nghị đầy đủ (mục 10) | |

### 7.2. Rủi ro và cách giảm

| Mã | Rủi ro | Cách giảm |
|---|---|---|
| R1 | Không đo được độ đọc của ngôn ngữ đích | Dùng nhiều tầng đánh giá (mục 5.5); kiểm chứng tầng B và D trên Pháp và Đức trước khi dùng cho đích không có dữ liệu |
| R2 | Mô hình học "ngôn ngữ = miền dữ liệu" (online hay scan) | Chuẩn hóa mực; đo E7; có thể thêm augmentation độ dày nét |
| R3 | Từ dài hỏng (dữ liệu nguồn gần như không có từ ≥ 8 chữ; mục 3.4) | Pilot đo theo độ dài; bổ sung từ dài; mở rộng ghép nhiều từ (`multiword`, ở `Batcher` trong `PartScribe/partscribe/datasets.py`) |
| R4 | `f j w z` hiếm trong dữ liệu Việt | Dữ liệu Anh, Pháp, Đức phủ phần này; theo dõi riêng trong đánh giá |
| R5 | Đã có hoặc sắp có bài làm điều tương tự (ví dụ nhóm CONSTANT, StylusAI) | **Tra cứu tài liệu kỹ trước khi đầu tư**: Google Scholar, mục lục ICDAR, WACV, ECCV 2025–2026. Khảo sát chỉ dựa trên khoảng 35 truy vấn web và đọc tóm tắt |
| R6 | T2 thất bại (dấu trên phụ âm) | Vẫn là kết quả có giá trị nếu trình bày như giới hạn đã đo; có thể giữ lại một tổ hợp trong ngôn ngữ nguồn làm bằng chứng |
| R7 | Giấy phép dữ liệu | IAM, CVL, HaCzech chỉ cho phi thương mại; hướng nghiên cứu học thuật thì được, nhưng phải ghi rõ khi phát hành benchmark |
| R8 | Người viết không phải bản ngữ viết dấu khác người bản ngữ | Ghi nhãn tiếng mẹ đẻ của người viết; ưu tiên người bản ngữ cho bộ test |
| R9 | Chữ sinh **không tốt hơn font viết tay** trong E8 | Đây là rủi ro làm sụp contribution ứng dụng. Chạy E8 sớm trên Pháp hoặc Đức (có ảnh thật) ngay sau P4; nếu thua font, chuyển trọng tâm sang benchmark và phân tích, bỏ claim ứng dụng |
| R10 | Giả định "cùng mã Unicode thì cùng hình viết tay" sai với một số dấu (`ť ď`, comma below và cedilla, dấu sắc Pháp) | Tự nêu trong bài và đo bằng E9, trước khi reviewer nêu |
| R11 | Vấn đề đạo đức: sinh chữ viết tay theo người viết có thể dùng để giả mạo | Viết mục đạo đức; không phát hành mô hình theo cách nhắm vào cá nhân cụ thể; đồng thuận của người viết trong bộ thu mới |

### 7.3. Kết luận khả thi

**Khả thi, với claim:** "Học từ một số ít ngôn ngữ nguồn có dữ liệu thật, cộng biểu diễn NFD, đủ để sinh đúng các ngôn ngữ Latin mà mọi thành phần đã có trong nguồn. Đây là một benchmark để đo giới hạn của khả năng này."

**Không khả thi, nếu claim là:** "Chỉ từ tiếng Việt sinh được hầu hết ngôn ngữ Latin." Số liệu ở mục 3.1 bác bỏ điều này với Đức, Pháp, Thổ Nhĩ Kỳ, Ba Lan và Séc.

---

## 8. Phản biện dự kiến và cách đỡ

Mục này tổng hợp những gì reviewer nhiều khả năng sẽ hỏi, để thiết kế thí nghiệm trả lời trước. Đánh giá này dựa trên kinh nghiệm chung về review bài HTG, chưa đối chiếu với review thật của venue nào.

### 8.1. Contribution có đủ không, và gói tối thiểu

| Thời điểm | Đánh giá |
|---|---|
| Hiện tại (ý tưởng, số liệu độ phủ, một lượt sinh thử định tính) | **Chưa đủ** cho bất kỳ venue nào |
| Có gói tối thiểu ở bảng dưới | **Đủ cho ICDAR hoặc WACV** |
| Gói tối thiểu + E5–E7, E9, bộ test thu mới, người chấm đầy đủ | **Đủ cho IJDAR hoặc Pattern Recognition** |
| Hội nghị hàng đầu (CVPR, ICCV, NeurIPS main) | **Khó:** phương pháp gần như không mới, phải dựa hoàn toàn vào benchmark và dữ liệu, mà quy mô dữ liệu dự kiến còn nhỏ |

Contribution xếp theo sức nặng: (1) dữ liệu thật cho ngôn ngữ chưa có dữ liệu; (2) benchmark có phân tầng T0–T5; (3) phát hiện thực nghiệm, kể cả kết quả âm (T2, T4, từ dài); (4) ứng dụng HTR (E8); (5) phương pháp token NFD, nhẹ nhất.

**Gói tối thiểu cho ICDAR hoặc WACV:**

| Thành phần | Mức | Mục liên quan |
|---|---|---|
| E1–E4, có leave-one-language-out cho Pháp và Đức | Bắt buộc | 5.4 |
| Baseline `char-init`, VATr++, và ít nhất một mô hình diffusion gần đây | Bắt buộc | 5.3 |
| Người chấm có hệ số đồng thuận; metric tự động được kiểm chứng với người chấm | Bắt buộc | 5.5 |
| Metric riêng cho lỗi dấu (`pair_ok` mở rộng) | Bắt buộc | 5.5, tầng C |
| Mở test một lần | Bắt buộc | 5.2 |
| E8: HTR train trên chữ sinh so với font viết tay | Rất nên có | 5.4 |
| Bộ test thu mới | Nên có cho hội nghị; bắt buộc cho tạp chí hoặc track dữ liệu | 6, điểm 3 |

### 8.2. Danh sách phản biện

| Mã | Nhóm | Reviewer có thể nói | Khả năng | Cách đỡ |
|---|---|---|---|---|
| P1 | Tính mới | "Phân rã NFD là hiển nhiên, chỉ là một dòng `unicodedata.normalize`; phân rã dấu đã quen trong nhận dạng chữ Việt. Đây là kỹ thuật, không phải nghiên cứu." | Rất cao | Không bán phương pháp. Bán câu hỏi "ghép thành phần đi được bao xa", và chứng minh câu trả lời không hiển nhiên: T1 thành công nhưng T2, T4, từ dài có thể thất bại. Một bài đo rõ ranh giới thất bại mạnh hơn bài chỉ có kết quả tốt |
| P2 | Tính mới | "VATr++, CONSTANT, StylusAI, DNA, DiffusionPen, One-DM đã làm điều tương tự." | Cao | Tra cứu tài liệu kỹ ở P0 (R5). Viết phần related work so sánh trực tiếp từng bài theo các trục: đa ngôn ngữ, tách dấu, zero-shot ngôn ngữ, benchmark |
| P3 | Baseline | "Baseline `char` là hình nộm: ký tự giữ lại có embedding ngẫu nhiên, nên đạt khoảng 0,01 là đương nhiên." | Cao | Thêm `char-init`; so với VATr++, vốn sinh được mọi ký tự Unicode qua Unifont và là đối thủ thật cho T4/T5 |
| P4 | Baseline | "Thiếu so sánh với mô hình sinh hiện đại trên cùng dữ liệu." | Cao | Thêm ít nhất một mô hình diffusion gần đây (mục 5.3); cần thêm GPU và công cài đặt |
| P5 | Đánh giá | "Đánh giá vòng tròn: OCR do chính nhóm train (CRNN từng tự điền dấu từ ngữ cảnh), HTR tổng hợp chưa kiểm chứng, chấm bằng LLM không tái lập được." | Rất cao, **nguy hiểm nhất** | Người bản ngữ chấm với hệ số đồng thuận; chỉ dùng metric tự động sau khi đã chứng minh tương quan với người chấm; Claude chỉ là số phụ (mục 5.5) |
| P6 | Đánh giá | "Đo style kiểu gì khi người viết chưa từng viết ngôn ngữ đó? HWD có thể đo nhầm nội dung thành style." | Trung bình | Người viết song ngữ trong bộ thu mới, để có đáp án (mục 6, điểm 3) |
| P7 | Động cơ | "Sinh chữ viết tay tiếng Ba Lan để làm gì?" | Cao | E8: tăng cường dữ liệu cho HTR ngôn ngữ ít tài nguyên, test trên chữ thật |
| P8 | Động cơ | "Sao không render bằng font viết tay cho xong? Đã có bộ tổng hợp kiểu OpenHand-Synth." | Cao, **nguy hiểm nhất** | E8 phải so trực tiếp với font viết tay. Nếu thua font, contribution ứng dụng sụp (R9) |
| P9 | Ngôn ngữ học | "Cùng mã Unicode không có nghĩa là viết tay giống nhau: `ť ď` của Séc thường viết như dấu nháy; Rumani dùng comma below còn Thổ Nhĩ Kỳ dùng cedilla, văn bản thật lẫn lộn; dấu sắc Pháp viết tay thường là vạch ngắn gần ngang; `ł ß ı` không phân rã được." | Cao với reviewer biết ngôn ngữ đó | Tự nêu trong bài; đo bằng E9; với dấu có quy ước riêng, cân nhắc token riêng thay vì dùng chung |
| P10 | Phạm vi | "Claim 'hầu hết ngôn ngữ Latin' là phóng đại." | Cao | Dùng đúng claim ở mục 7.3. Số liệu của chính plan: Séc thiếu 18 glyph, Ba Lan thiếu 8 ngay cả khi nguồn đủ Việt, Anh, Pháp, Đức (mục 3.2) |
| P11 | Gây nhiễu | "Ngôn ngữ trùng với bộ dữ liệu: tiếng Việt là nét online render ra ở 32 px, IAM và RIMES là ảnh scan. Mô hình học 'kiểu ảnh', không học 'ngôn ngữ'." | Cao | Chuẩn hóa về cùng độ cao và quy ước mực (mục 5.1); E7 để chứng minh tách được hai yếu tố |
| P12 | Dữ liệu | "Bộ test thu mới quá nhỏ, người viết không phải bản ngữ." | Trung bình | Ghi rõ quy mô và tiếng mẹ đẻ; ưu tiên người bản ngữ; nêu như giới hạn |
| P13 | Quy trình | "Số đo trên val, chọn checkpoint cũng trên val." | Trung bình | Mở test một lần (mục 5.2) |
| P14 | Tái lập | "Không tái lập được." | Trung bình | Công bố code, checkpoint, protocol khóa SHA; ghi rõ phần chấm bằng LLM không tái lập được và không dùng làm số chính |
| P15 | Thống kê | "Chênh lệch có ý nghĩa thống kê không?" | Trung bình | Giữ cách làm hiện tại của PartScribe: khoảng tin cậy bootstrap theo người viết |
| P16 | Đạo đức | "Sinh chữ viết tay theo người viết có thể dùng để giả mạo." | Gần như chắc chắn ở hội nghị lớn | Mục đạo đức, đồng thuận người viết, cách phát hành mô hình (R11) |

### 8.3. Nhận định chung

Rủi ro lớn nhất **không phải** "ý tưởng quá đơn giản": reviewer chấp nhận ý tưởng đơn giản nếu benchmark tốt và phân tích trung thực. Rủi ro lớn nhất là **P5 và P8 xảy ra cùng lúc**: đánh giá không thuyết phục, và không chứng minh được chữ sinh có ích hơn font. Nếu xử lý được hai điểm này, phần còn lại có thể đỡ bằng cách giới hạn claim và tự nêu hạn chế.

---

## 9. Venue

Tôi chưa kiểm tra lịch và thứ hạng hiện tại. **Hạn nộp, thứ hạng CORE hay Qualis cần tra lại trên trang chính thức** trước khi quyết định.

| Venue | Loại | Mức phù hợp | Cần gì để có cơ hội |
|---|---|---|---|
| **ICDAR** (main track) | Hội nghị | **Cao nhất.** Cộng đồng phân tích tài liệu và chữ viết tay; StylusAI (Đức) được nhận ở ICDAR 2024 | E1–E4, đánh giá tầng A, C, D có kiểm chứng; benchmark rõ ràng. ICDAR thường có journal track gắn với tạp chí, cần kiểm tra |
| WACV (Applications track) | Hội nghị | Cao. CONSTANT (tiếng Việt) là oral ở WACV 2026 | Kết quả mạnh hơn, so sánh trực tiếp với CONSTANT và VATr++ |
| BMVC | Hội nghị | Trung bình | Phần phân tích và benchmark đủ sâu |
| NeurIPS Datasets & Benchmarks | Hội nghị, track dữ liệu | Thấp đến trung bình, **chỉ khi** bộ dữ liệu thật đủ lớn | Dữ liệu nhiều ngôn ngữ, tài liệu dữ liệu đầy đủ, quy trình đồng thuận, host công khai |
| ICPR | Hội nghị | Trung bình | Tổ chức hai năm một lần, cần xem lần tiếp theo |
| **IJDAR** | Tạp chí | Cao, cho bản mở rộng | Bản đầy đủ: E1–E7 và người chấm |
| **Pattern Recognition** | Tạp chí | Cao, cho bản mở rộng | Như IJDAR, cộng phân tích sâu hơn |
| Pattern Recognition Letters | Tạp chí, bài ngắn | Trung bình | Phiên bản gọn của kết quả chính |
| Scientific Data / Data in Brief | Tạp chí dữ liệu | Chỉ khi bộ dữ liệu là đóng góp chính | Bộ dữ liệu phát hành công khai, mô tả đầy đủ |

**Hội nghị hay tạp chí:** nên **hội nghị trước**, ưu tiên ICDAR. Ba lý do:
1. Lĩnh vực sinh chữ viết tay đi nhanh, và đã có bài tiếng Việt ở WACV 2026. Cần công bố sớm để giữ vị trí.
2. Đóng góp dạng bài toán cộng benchmark hợp với hội nghị chuyên ngành, nơi cộng đồng sẽ dùng benchmark.
3. Bản mở rộng, có E5–E7 và người chấm, phù hợp tạp chí như IJDAR hoặc Pattern Recognition sau đó.

Chỉ chọn tạp chí trước nếu bộ dữ liệu thu được là đóng góp chính và cần mô tả dài.

---

## 10. Lộ trình đề xuất

| Giai đoạn | Thời lượng | Việc | Mốc go/no-go |
|---|---|---|---|
| P0 | 1 tuần | Tra cứu tài liệu kỹ (R5, phản biện P1–P2). Pilot E1 trên mô hình v3 (mục 5.6) | Khóa tiêu chí pilot trước khi chạy; nếu đã có bài làm điều này thì đổi hướng |
| P1 | 1–2 tuần | Render lại VNOnDB 64 px; tải và chuẩn hóa IAM, RIMES, CVL, ScaDS; mở rộng `charset` | Một dataloader chung, protocol v2 khóa SHA |
| P2 | 2 tuần, song song với P3 | Bộ nhận dạng: HTR theo ngôn ngữ (tầng A), HTR tổng hợp (tầng B); kiểm chứng tầng B trên Pháp và Đức thật | Tầng B có CER trên ảnh thật đủ thấp để dùng |
| P3 | 4–6 tuần, song song | Thu bộ test thật cho 3–5 ngôn ngữ đích | Mỗi ngôn ngữ ≥ 20 người viết |
| P4 | 3–4 tuần | E2–E4 với `char`, `char-init`, `nfd`; baseline VATr++ và một mô hình diffusion; **E8 sớm trên Pháp hoặc Đức** | Kết quả chính. **Nếu E8 thua font viết tay:** bỏ claim ứng dụng, chuyển trọng tâm sang benchmark (R9) |
| P5 | 2–3 tuần | E5–E7, E9; người bản ngữ chấm, kiểm chứng metric tự động với người chấm; mở test một lần | Phần cho bản tạp chí, hoặc một phần cho hội nghị nếu kịp |
| P6 | 2 tuần | Viết bài, gồm mục đạo đức (P16) và phần tự nêu hạn chế (P9, P10, P12) | |

Tổng cộng khoảng **3,5–4,5 tháng** cho bản hội nghị đầy đủ (tăng so với ước tính ban đầu vì thêm baseline diffusion, E8 và việc kiểm chứng metric). Nếu hạn nộp gần hơn, có thể nộp bản thu nhỏ: E1–E4, chỉ đích có dữ liệu thật (Pháp, Đức qua leave-one-language-out) cộng pilot, chưa có bộ test thu mới.

---

## 11. Câu hỏi cần quyết định

1. **Phạm vi ngôn ngữ đích:** chỉ các ngôn ngữ ghép được (Ý, Tây Ban Nha, Bồ Đào Nha, Rumani), hay cả Séc và Ba Lan (cần T4)?
2. **Có thu dữ liệu mới không?** Nếu có, đây là phần tốn thời gian nhất nhưng cũng là đóng góp khó sao chép nhất.
3. **Độ phân giải chung:** 64 px (phải render lại VNOnDB) hay giữ 32 px (mất chi tiết dấu ở tiếng Anh và Pháp)?
4. **Venue và hạn nộp mục tiêu**, để quyết định làm bản đầy đủ hay bản thu nhỏ.
5. **Có giữ VATr++ làm baseline chính** cho T4/T5 không? Đây là so sánh mà reviewer gần như chắc chắn sẽ hỏi.
6. **Chọn mô hình diffusion nào làm baseline ngoài** (DiffusionPen, One-DM, CONSTANT), tùy code và giấy phép có sẵn.
7. **Font viết tay nào làm baseline cho E8**, và có đủ font hỗ trợ dấu của các ngôn ngữ đích không.
8. **Có thu người viết song ngữ không**, để có đáp án đo style khi đổi ngôn ngữ (P6).

---

## Phụ lục: tái lập số liệu

```bash
cd hand_writting/PartScribe
python ../artifacts/latin_nfd_plan/coverage_stats.py ../artifacts/latin_nfd_plan/coverage_stats.json
```

- Ngưỡng "đã thấy" là 20 ảnh (`MIN_IMAGES`).
- Bảng chữ các ngôn ngữ nằm trong `LANGS` của script, gõ tay theo khảo sát, chưa đối chiếu CLDR.
- Mục 3.2 tính ở mức bảng chữ (giả định RIMES và CVL/ScaDS có đủ glyph), không dựa trên dữ liệu thật.
- Số liệu cặp chữ ở mục 3.4 chỉ so tiếng Anh (tập test IAM) với từ Việt.
