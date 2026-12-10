# VATr++ so với SpiS-GAN, và kết quả bổ sung dữ liệu cho nhóm ký tự lỗi

- Ngày: 24/11/2026. Chỉ tổng hợp từ code, `runs/`, `docs/` và slide *SpiS-GAN cải thiện sinh tên IN HOA tiếng Việt*. Không train hay chấm lại ảnh.
- Mọi số CER/exact dưới đây là **proxy**: do OCR nội bộ của từng mô hình chấm, không phải OCR độc lập hay người đọc. Không so trực tiếp số của VATr++ với số của SpiS-GAN, vì hai bên dùng bộ chấm và benchmark khác nhau.

## 1. Hai mô hình hoạt động khác nhau thế nào

Hai mô hình giống nhau ở phần khung: đều là GAN sinh ảnh từ cao 32 px, mỗi ký tự rộng cố định 16 px. Cả hai được giám sát bởi D (thật/giả), một bộ nhận dạng chữ (CTC) và W (người viết), cân bằng gradient giữa các loss.

Chúng khác nhau ở cách đưa **nội dung** và **style** vào generator:

| | SpiS-GAN (`/home/giaphk/SpiS-GAN`) | VATr++ (`VATr-pp/`) |
|---|---|---|
| Biểu diễn ký tự | **One-hot** 210 lớp. Mỗi ký tự có một khối trọng số riêng (`z ⊗ one-hot → Linear`). `È` và `Ê` không chia sẻ gì. | **Glyph Unifont 16×16 → Linear(256→512)** ("visual archetype"). Ký tự có hình giống nhau thì có vector gần nhau. |
| Biểu diễn style | StyleEncoder nén ảnh tham chiếu thành **một vector toàn cục** 96 chiều, cộng 32 chiều noise. Vector được chia nhỏ, đưa vào từng block qua conditional BN. | 15 ảnh style → ResNet18 → Transformer encoder → **bộ nhớ 90 patch**. Mỗi ký tự là một query, cross-attend để chọn và trộn các patch style. Không có noise: cùng style + cùng chữ cho ra cùng ảnh. |
| Thân generator | Kiểu BigGAN, block **StarSpiral**: conv biến dạng với offset xoắn ốc, gating phổ (FFT), phép nhân "star". | Decoder Transformer kiểu DETR, rồi FCN dựng ảnh từ lưới 4×2 feature cho mỗi ký tự. |
| Giám khảo và loss | Hai discriminator (BigGAN D và SP-D), R (CTC) **train cùng G**, W, info-loss khôi phục latent, FDL và Sobel. | Một D, random crop 64–128 px. OCR **warmup riêng rồi đóng băng**. W (có thể tắt). |

**Điểm khác chính:** SpiS-GAN coi mỗi ký tự là một lớp rời và style là một vector toàn cục. VATr++ coi ký tự là một hình glyph và lấy style theo từng vùng ảnh.

Trên lý thuyết, glyph giúp VATr++ "đoán" được ký tự hiếm từ ký tự gần giống. Thực tế đo được thì chưa như vậy ([261118_report_02](261118_report_02_Nguyen_nhan_nham_dau_chu_hoa_resolution_hay_kien_thuc_G.md)):

- Lỗi được dự báo bởi **exposure** (số lần ký tự xuất hiện khi train; AUROC 0,92), không phải bởi độ giống glyph (AUROC 0,58).
- G hay thay ký tự hiếm bằng "anh em" cùng thân phổ biến hơn: `È→Ê`, `Ẻ→Ế`.

Slide SpiS-GAN đi đến cùng kết luận: G đủ năng lực vẽ (overfit nhỏ đạt IoU 0,84), nút thắt nằm ở **dữ liệu và tín hiệu huấn luyện**. Cả hai mô hình cùng một vấn đề gốc: gần như không có ảnh viết tay thật của chữ hoa có dấu.

Thêm một khác biệt thực tế về bộ chấm:

- **SpiS-GAN:** R được train cùng G và đọc sai ngay trên ảnh thật (`Ẵ/Ễ/Ỳ/Ỹ` đúng 0/3), nên CTC không dạy được G vẽ đúng.
- **VATr++:** OCR đóng băng, ổn định hơn, nhưng vẫn là bộ chấm nội bộ.

## 2. Tình trạng SpiS-GAN trên nhóm lỗi (theo slide)

- **8 run fine-tune** (bước 0 → 362k), gồm thêm HAT2023, oversample chữ hoa, D:G = 1:1 và thêm ảnh chữ in cho 17 chữ hoa hiếm.
- **Kết quả đo:**
  - Ở bước 137k, R đọc đúng **0/60** ảnh IN HOA tiếng Việt, CER **57,29%**.
  - Chỉ **5%** ký tự hoa ngoài ASCII khớp đúng.
  - Benchmark `vn_upper_names` **chưa được chấm**.
- **Thêm ảnh chữ in:** chưa cứu được `Õ Ỹ Ũ Ĩ Ý Ễ Ỳ`; các chữ này vẫn thành khối nét méo. Overfit chữ in làm rõ thân chữ nhưng mất dấu và làm quên chữ thường (CER 29% → 59%).

Tóm lại, với SpiS-GAN **chưa có bằng chứng định lượng nào về cải thiện** sau khi bổ sung dữ liệu.

## 3. VATr++: kết quả trước và sau khi bổ sung dữ liệu

VATr++ có hai lần bổ sung dữ liệu, đều khởi tạo từ checkpoint `component_176500`.

### 3.1. Thêm HAT2023 làm ảnh thật cho GAN: không cải thiện

Nguồn: [261117_report_01](acl_longtail/261117_report_01_Ke_hoach_finetune_uu_tien_noi_dung_va_bo_sung_HAT2023.md).

- **Dữ liệu:** thêm 102.533 ảnh HAT; 44 ký tự lần đầu có ảnh thật cho GAN.
- **Thiết kế pilot A/B:** 1.000 bước mỗi nhánh. A dùng ảnh cũ, B thêm HAT.
- **Kết quả:** B kém hơn cả A và checkpoint nguồn.

| | CER tổng | Exact | CER IN HOA |
|---|---:|---:|---:|
| Nguồn | 12,69% | 65,0% | 47,27% |
| A (không HAT) | 12,92% | 63,7% | 46,36% |
| B (+HAT) | 14,39% | 60,7% | 46,97% |

- Năm ký tự đơn `Ễ Ỡ Ắ Ự Ỹ` vẫn **0/30** ở nhánh B.
- Nhánh B không đạt gate cải thiện đã đặt trước, nên không chạy dài.
- **Giới hạn:** pilot quá ngắn. Exposure của nhóm hiếm chỉ vài lượt (ví dụ `Ỹ` khoảng 0,36 lượt), và HAT không có ảnh chữ hoa hiếm đứng riêng.

### 3.2. Thêm dữ liệu viết tay tự thu (PNL): cải thiện rõ trên chữ IN HOA

Run: `runs/component176500_pnl_bs8_img50_query50_100000steps` (100.000 bước).

**Dữ liệu `handwriting_word_v1.0`:**

- **7.600 ảnh** của **19 người viết** mới, thu bằng phiếu.
- Nội dung: 713 ký tự đơn, 5.680 từ, 1.207 tên. Gần như toàn bộ là chữ IN HOA có dấu, mỗi ký tự hoa hiếm có khoảng 100–130 ảnh.

**Cách dùng khi train:**

- Writer head mở rộng từ 265 lên 284 lớp.
- **50%** ảnh thật trong mỗi batch lấy từ PNL (`--pnl-sample-fraction 0.5`).
- **50%** văn bản sinh lấy từ transcript PNL (`--pnl-query-fraction 0.5`).

**Kết quả trên benchmark IN HOA:** 144 từ × 30 người viết validation = 4.320 ảnh, chấm bằng OCR đóng băng. Bước 0 chính là checkpoint 176.500, tức trước khi có PNL.

| Chỉ số | Trước (bước 0) | Sau (bước 100k) |
|---|---:|---:|
| CER | 19,06% | **13,20%** |
| CER không phân biệt hoa/thường | 16,37% | **7,86%** |
| CER bỏ dấu | 7,35% | 5,30% |
| Exact (không phân biệt hoa/thường) | 51,6% | **75,5%** |

Độ chính xác theo nhóm ký tự:

| Nhóm ký tự | Trước | Sau |
|---|---:|---:|
| Một dấu thanh (`À Á Ẽ Ọ…`) | 41,3% | **78,6%** |
| I/Y có dấu (`Ì Ý Ỳ Ỹ…`) | 13,8% | **65,0%** |
| Dấu chồng (`Ấ Ễ Ở Ự…`) | 61,1% | **82,0%** |
| Dấu mũ/móc (`Â Ê Ơ Ư Đ…`) | 87,0% | **94,8%** |

**Ký tự được sửa rõ nhất:** độ chính xác từ 0–40% lên ≥ 90%. Lỗi cũ của các chữ này đúng là kiểu "anh em phổ biến hơn" đã nêu ở mục 1:

- `É Ó Õ Ẽ Ẻ Í Ỉ Ứ`: 0% → 90–100%. Lỗi cũ: `Ẽ→Ê`, `Õ→Ô`, `Ó→Ô`.
- `Ỳ`: 0% → 93%. `È`: 13% → 97%.
- `Ì Ớ Ề Ị Ở Ế Ú`: khoảng 30–40% → 100%.
- `Ê`: 53% → 99%.

**Ký tự vẫn lỗi hoặc tệ đi:**

- **Vẫn 0–5%:** `Ỗ` (→`Ẽ`), `Ỹ` (→`7`/`Ỳ`), `Ỏ` (→`O`).
- **Dưới 55%:** `Ẹ` 23%, `Ỷ` 29%, `Ỡ` 40%, `Ằ` 43%, `Ũ` 50%, `Ọ` 53%.
- **Tệ đi:**
  - `Ừ`: 23% → 0%, thành `Ư`.
  - `Ẫ`: 100% → 73%.
  - `Ố`: 100% → 80%.
  - `Ệ`, `Ư`: 99–100% → 87%.

**Cảnh báo về rò rỉ dữ liệu:** 115/144 từ của benchmark IN HOA xuất hiện nguyên văn trong dữ liệu PNL. Tách hai nhóm (CER và exact ở đây **có** phân biệt hoa/thường):

| Từ benchmark | CER trước → sau | Exact trước → sau |
|---|---|---|
| 115 từ có trong PNL | 20,09% → 13,71% | 43,3% → 61,0% |
| 29 từ không có trong PNL | 14,77% → 11,09% | 61,7% → 65,6% |

Nhóm chưa thấy vẫn cải thiện, nhưng ít hơn nhiều. Một phần mức tăng lớn là do G đã thấy chính các từ đó.

**Cái giá phải trả:** chữ thường và từ phổ biến bị suy giảm. Đo trên panel cũ (600 ảnh, 30 người viết):

- **Tổng thể:** CER 12,69% → **21,58%**, exact 65,0% → 48,3%.
- **Nhóm "other" (chữ thường/từ thường):** CER 4,42% → **14,64%**.
  - `Tiếng`: CER 4% → 29%.
  - `Việt`: 0% → 26%.
  - `rất`: 1% → 28%.
  - `NGUYỄN`: 1% → 9%.
- **Ký tự hoa đứng riêng `Ễ Ỡ Ắ Ự Ỹ`:** vẫn **0/30**.
  - Panel ký tự hiếm ở bước 100k: ký tự đứng riêng chỉ đúng **4,7%**; khi nằm trong từ thì đúng 47,9%.
- **Hệ quả:** bộ chọn `best.pth` theo panel cũ chọn **bước 500**, không phải bước 100k.

**Giả thuyết (chưa kiểm chứng):** khi cộng `hat_fraction` 0,35 với PNL 0,5, chỉ còn khoảng **15%** văn bản sinh đến từ corpus gốc. Hơn nữa, một nửa ảnh thật là PNL, chỉ từ 19 người viết. Phân phối huấn luyện lệch hẳn về chữ IN HOA, nên mô hình quên chữ thường.

Ảnh so sánh trực quan:

- Trước: `../runs/component176500_pnl_bs8_img50_query50_100000steps/train/uppercase/panel_000000_01.png`
- Sau: `../runs/component176500_pnl_bs8_img50_query50_100000steps/train/uppercase/panel_100000_01.png`
- Tên IN HOA ở checkpoint 176.500: `../runs/uppercase_names_vis_261117/`

## 4. Kết luận

1. **Kiến trúc khác nhau nhưng cùng một nút thắt.** Cả hai mô hình hỏng chữ hoa có dấu chủ yếu vì thiếu ảnh viết tay thật của các ký tự đó. Glyph của VATr++ không tự giải quyết được việc này.
2. **Loại dữ liệu bổ sung quyết định kết quả.** Ảnh chữ in (SpiS-GAN) và HAT trong pilot ngắn (VATr++) không cho cải thiện đo được. **Ảnh viết tay thật, nhắm đúng vào ký tự hoa hiếm** (PNL) là can thiệp đầu tiên làm giảm rõ lỗi chữ IN HOA:
   - CER: 19,1% → 13,2%.
   - Exact: 52% → 75%.
   - Nhóm I/Y có dấu: 14% → 65%.
3. **Kết quả chưa sạch, vì ba lý do:**
   - Benchmark trùng 80% từ với dữ liệu train.
   - Không có run đối chứng cùng 100k bước mà không có PNL.
   - Chữ thường suy giảm mạnh.
   - Ngoài ra, mọi số vẫn là OCR proxy.
4. **Việc nên làm tiếp:**
   - Tạo benchmark IN HOA gồm các từ **không có** trong PNL.
   - Chạy đối chứng cùng số bước, không có PNL.
   - Giảm `pnl_query_fraction` (ví dụ 0,15–0,25) để giữ chữ thường.
   - Bổ sung thêm ảnh đơn cho `Ỗ Ỹ Ỏ Ừ Ẹ`.
   - Chấm độc lập (người đọc hoặc OCR ngoài) cho cả hai mô hình.
