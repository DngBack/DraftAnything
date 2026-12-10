# Mô tả mô hình VATr / VATr++ (theo code hiện tại)

- Ngày: 20/11/2026.
- Phạm vi: **kiến trúc và thuật toán** của mô hình. Nhật ký train, kết quả và các thí nghiệm nằm ở các report khác (xem [README](README.md)).
- Nguồn: `VATr-pp/models/*.py`, `VATr-pp/train_vietnamese.py`, `VATr-pp/data/vietnamese.py`. Tham số mặc định lấy từ code; tham số của run chính lấy từ `repro/recipes.json`.
- Report cũ [261111_report_01](261111_report_01_Thuat_toan_va_trien_khai_VATr_pp_tieng_Viet.md) có cả nhật ký triển khai; file này chỉ mô tả mô hình.

---

## 0. Tóm tắt

VATr (*Visual Archetypes Transformer*, CVPR 2023) và VATr++ (2024) là **GAN sinh ảnh chữ viết tay few-shot**:

- **Đầu vào:** 15 ảnh từ của một người viết (style) + một chuỗi văn bản.
- **Đầu ra:** ảnh từ cao 32 px, viết chuỗi đó theo nét chữ người viết, **mỗi ký tự rộng đúng 16 px**.

Ý tưởng chính: mỗi ký tự được biểu diễn bằng **ảnh glyph Unifont 16×16** ("visual archetype") thay cho one-hot. Ký tự có hình giống nhau thì có vector giống nhau, nên về lý thuyết mô hình có thể viết ký tự hiếm nhờ ký tự gần giống.

Generator là **Transformer encoder–decoder kiểu DETR**:
- encoder đọc đặc trưng ảnh style → bộ nhớ style;
- mỗi ký tự là **một query** (embedding glyph) cross-attend vào bộ nhớ style;
- một decoder CNN dựng ảnh từ các query.

Huấn luyện bằng ba "giám khảo": **D** (thật/giả), **OCR** (đọc đúng chữ không, CTC), **W** (đúng người viết không).

```
 15 ảnh style ─► ResNet18 ─► Transformer encoder (3 lớp) ─► memory (90 token × 512)
                                                                   │ key / value
 text ─► glyph Unifont 16×16 ─► Linear(256→512) ─► query_pos ──► Transformer decoder (3 lớp)
                                                                   │ 1 vector 512 / ký tự
                                                     linear_q ─► lưới 512 × 4 × 2 / ký tự
                                                                   │
                                                     FCNDecoder (×8) ─► ảnh 32 × 16·L, tanh
                                                                   │
                                   ┌───────────────┬───────────────┴──────────────┐
                                   ▼               ▼                              ▼
                              D (hinge)      OCR (CTC)                 W (CE theo writer)
```

---

## 1. Generator – `models/model.py::Generator`

### 1.1. Bộ mã hóa style

1. Mỗi ảnh style: **32 × 192 px**, giá trị [−1, 1] (nền trắng = 1). Ảnh rộng hơn 192 bị nén ngang; ảnh hẹp hơn được đệm trắng (`data/vietnamese.py`).
2. **ResNet18** đổi `conv1` thành 1 kênh, bỏ `avgpool` và `fc`. Stride tổng 32 → mỗi ảnh cho feature **512 × 1 × 6**.
3. Gộp 15 ảnh → **90 token × 512** → **Transformer encoder** 3 lớp, 8 head, FFN 512, dropout 0,1, pre-norm. Không có positional encoding.
4. Kết quả `memory` = "bộ nhớ style": mỗi token ứng với một vùng ngang khoảng 32 px của một ảnh support.

> **Lưu ý về bố cục tensor (`correct_style_layout`).** Code gốc dùng `FEAT_ST.view(B, 512, 1, -1)` trên tensor `(B·N, 512·6)`. Lệnh này **không** gom đúng "512 kênh × 90 vị trí": nó cắt dãy số liên tục, nên mỗi "token" là một hỗn hợp kênh/vị trí/ảnh. Mô hình vẫn học được vì ResNet được train cùng. Run tiếng Việt giữ nguyên bố cục này (`--legacy-generator-layout`, mặc định) để nạp được checkpoint tiếng Anh. Cờ `--adapt-generator-layout` sửa bố cục và bật positional encoding cho query; đây là thử nghiệm, không phải bản chính.

### 1.2. Biểu diễn nội dung: visual archetype – `models/unifont_module.py`

- Bảng glyph: `files/vietnamese/unifont.pickle` (SHA ghi trong manifest). Mỗi ký tự là bitmap Unifont **16×16 = 256 số**, mực = 1. Chỉ số 0 là padding (glyph rỗng).
- Embedding ký tự = `Linear(256 → 512)` trên bitmap đã duỗi phẳng.
- Biến thể nghiên cứu (plan [261117_03](261117_plan_03_Glyph_128_va_CNN_glyph_encoder.md)): glyph 128×128 (`--glyph-canvas 128`) và encoder **GlyphCNN** (CoordConv + 4 ResBlockDown, GroupNorm) thay cho Linear (`--glyph-encoder cnn`).

### 1.3. Transformer decoder – content "hỏi" style

Decoder 3 lớp, 8 head, theo DETR (`models/transformer.py`):

- `tgt` (đầu vào) = **toàn số 0**; embedding glyph đi vào như **`query_pos`**.
- Self-attention: `q = k = tgt + query_pos`, `v = tgt`. Các ký tự trong từ nhìn nhau.
- Cross-attention: `q = tgt + query_pos`, `k = v = memory`. Mỗi ký tự lấy thông tin từ bộ nhớ style.
- Ký tự padding bị mask (`tgt_key_padding_mask = query == 0`).
- Mặc định **không có positional encoding cho thứ tự ký tự** (`query_position=False` ở chế độ legacy). Thứ tự chỉ được giữ ở bước dựng ảnh: query thứ i luôn được đặt vào cột 16i … 16i+15.

Hệ quả quan trọng (đã ghi trong [261118_report_02](261118_report_02_Nguyen_nhan_nham_dau_chu_hoa_resolution_hay_kien_thuc_G.md) và plan PartScribe):
- danh tính ký tự **chỉ đi vào q/k**, còn **value luôn đến từ patch style**;
- tức là ký tự được "vẽ" bằng cách *chọn và trộn* các mảnh style, không mang thông tin hình học riêng;
- và mỗi ký tự là **một nguyên tử**: `È` và `Ê` chỉ chia sẻ được gì đó qua độ giống của bitmap 16×16.

### 1.4. Dựng ảnh

1. Đầu ra lớp decoder cuối: `(B, L, 512)` – một vector cho mỗi ký tự.
2. `linear_q`: 512 → 4096, reshape thành `(B, 512, 4, 2L)`. **Mỗi ký tự trở thành một ô feature 4 hàng × 2 cột**.
3. **FCNDecoder:** 2 ResBlock (InstanceNorm), rồi 3 lần [upsample ×2 → conv 5×5, chia đôi kênh, InstanceNorm, ReLU], rồi conv 7×7 → 1 kênh, `tanh`.
4. Kết quả: ảnh **32 × 16L px**. Phần sau độ dài chữ bị ép về trắng khi train.

Hệ quả: chiều rộng **cố định 16 px/ký tự**. Mô hình không có cơ chế dự đoán độ rộng; `i` và `m` chiếm cùng một ô.

`add_noise` (thêm nhiễu Gauss vào vector ký tự) có trong code nhưng **tắt** ở mọi run tiếng Việt.

---

## 2. Ba mạng giám khảo

### 2.1. Discriminator D – `models/BigGAN_networks.py::Discriminator`

- Kiểu BigGAN/SN-GAN: các DBlock residual có **spectral norm**, AvgPool, cấu hình `arch[16]`, **global sum pooling**, rồi Linear → 1 điểm.
- **Random word crop** (VATr++): với xác suất 0,33, ảnh được cắt ngẫu nhiên một đoạn rộng 64–128 px trước khi chấm (`--crop-discriminator`, mặc định bật). D phải đánh giá chất lượng cục bộ, không chỉ hình dạng tổng thể.
- Loss **hinge**: `L_D = ReLU(1 − D(thật)) + ReLU(1 + D(giả))`, `L_G_adv = −D(giả)`.

### 2.2. OCR R – `models/OCR_network.py::CRNN`

- Tên là CRNN, nhưng ở bản này **không có LSTM** (`use_rnn = False`): 7 lớp conv, pooling giảm chiều cao 32 → 1, chiều rộng còn W/4 + 1, rồi Linear → phân phối ký tự. Loss **CTC**, blank = 0.
- Tiếng Việt: OCR được **warmup riêng** trên ảnh thật + HAT2023 (`--stage ocr`, 20k bước) trước khi train GAN. GAN không được bắt đầu nếu không có checkpoint OCR.
- Trong lúc train GAN:
  - bản gốc: OCR tiếp tục học trên ảnh **thật** ở pha `D_OCR`;
  - run chính tiếng Việt: **đóng băng OCR** (`--freeze-ocr`).

### 2.3. Writer classifier W – `BigGAN_networks.py::WDiscriminator`

- Cùng thân với D, đầu ra là logits trên các writer train, loss **cross-entropy**.
- Train trên ảnh thật (pha `D_W`). G bị phạt nếu ảnh giả không được nhận ra là của writer đã cho (pha `G_W`).
- HAT2023 không có writer nên **không bao giờ** giám sát W.

---

## 3. Vòng huấn luyện – `train_vietnamese.py`

### 3.1. Bốn pha mỗi bước

Thứ tự giống `train.py` gốc. **Văn bản sinh được rút lại ở mỗi pha.**

| Pha | Cập nhật | Loss |
|---|---|---|
| `G_OCR` | G | `−D(giả) + λ_ocr · CTC(OCR(giả), text)` |
| `D_OCR` | D (+ OCR nếu không đóng băng) | hinge D; CTC trên ảnh thật |
| `G_W` | G | `−D(giả) + λ_w · CE(W(giả), writer)` |
| `D_W` | D, W | hinge D; CE trên ảnh thật |

Văn bản để sinh **không phải transcript của ảnh thật**. Nó được rút từ corpus: 35% từ transcript HAT2023 (`--hat-fraction`), còn lại từ transcript train. Vì vậy G không có cặp (văn bản, ảnh đích) – chỉ có D, OCR và W làm tín hiệu.

### 3.2. Cân bằng gradient (VATr++)

Thay vì cộng loss với trọng số cố định, trọng số của loss phụ được chỉnh theo độ lớn gradient trên **ảnh giả**:

```
λ_eff = λ · 0,7 · std(∂L_adv/∂fake) / std(∂L_aux/∂fake)      (kẹp trong [1e-4, 1000])
```

Nhờ vậy OCR/W không lấn át D, và ngược lại. Bật mặc định (`--gradient-balance`).

### 3.3. Optimizer và tham số run chính

- Adam, β = (0, 0,999). Grad clipping trong `step_optimizer`.
- Tham số của run tiếng Việt chính (`continuation_250k` trong `repro/recipes.json`):
  - batch 8, 15 ảnh style;
  - lr G 2e-5; lr ResNet style 5e-6; lr D 1e-5; lr W 2e-5;
  - `ocr-weight 4`, `writer-weight 0,1`, OCR đóng băng;
  - sampler văn bản `component`, `rare-fraction 0,3`.
- Grad clipping theo norm, ngưỡng 5 (`step_optimizer`).
- Run tiếng Việt khởi tạo **G** từ checkpoint VATr++ tiếng Anh (Hugging Face, xem [261111_report_02](261111_report_02_Nhat_ky_training_tieng_Viet.md)). Khớp 234/234 tensor, kể cả `Linear(256→512)` của glyph; chỉ **bảng bitmap glyph** (buffer, không phải tham số) được thay bằng Unifont tiếng Việt. D, OCR và W không nạp từ bản tiếng Anh. Sau đó train tiếp qua nhiều đoạn tới 250k bước.

### 3.4. Lấy mẫu

- **Writer:** chọn nguồn (VNOnDB / ViHTGen) đều nhau, rồi writer đều nhau trong nguồn.
- **Style:** 15 ảnh khác của cùng writer.
- **Văn bản** (`CorpusSampler` / `ComponentCorpusSampler`): 30% lần rút là "rare draw", có trọng số theo độ hiếm của ký tự và của nhóm thành phần (thân chữ, dấu biến đổi, dấu thanh, cặp dấu, theo hoa/thường). Chi tiết: [261114_report_07](acl_longtail/261114_report_07_Giai_thich_chi_tiet_thuat_toan_bo_sung_va_y_tuong.md).

### 3.5. Loss tùy chọn (tắt ở run chính)

- `--hat-content-weight`: tự tái tạo một ảnh HAT chứa ký tự hiếm (mặc định `Ễ`), dùng chính ảnh đó làm style.
- `--paired-feature-weight`, `--paired-pixel-weight`: sinh lại đúng transcript của ảnh thật rồi so feature D / so pixel.
- `is_cycle` (trong `models/model.py`): style của ảnh giả phải khớp style ban đầu. Chỉ có ở lớp `VATr` gốc, không dùng trong `train_vietnamese.py`.

---

## 4. Sinh ảnh (inference)

1. Tính `memory` một lần từ 15 ảnh style.
2. Với mỗi từ: encode → glyph → decoder → FCN → ảnh 32 × 16L.
3. Không có lấy mẫu ngẫu nhiên khi `add_noise = False`: **cùng style + cùng văn bản → cùng ảnh**.
4. Trang/dòng được ghép bằng cách đặt các ảnh từ cạnh nhau với khoảng trắng cố định (`generate/`, `generate_vietnamese.py`).

---

## 5. VATr gốc và VATr++ khác nhau ở đâu (trong repo này)

| | `VATr/` (bản gốc) | `VATr-pp/` (dùng cho tiếng Việt) |
|---|---|---|
| Kiến trúc G | Như mục 1. Có thêm nhánh `mu/logvar` (`is_kld`), mặc định tắt | Như mục 1, đã bỏ nhánh KLD |
| Glyph | Unifont Latin | Unifont tiếng Việt; tùy chọn 128 px và GlyphCNN |
| D | Không crop | Random word crop 64–128 px |
| Cân bằng loss | Gradient balancing (α = 0,7) cho OCR và W | Giữ nguyên công thức, có thêm hệ số `--ocr-weight` / `--writer-weight` |
| Văn bản sinh | Corpus tiếng Anh | Corpus train + HAT, sampler long-tail |
| OCR | Train cùng GAN | Warmup riêng; run chính đóng băng |

---

## 6. Các giới hạn đã đo được và nguyên nhân trong kiến trúc

Các giới hạn này là lý do bắt đầu PartScribe ([plan_03](../../PartScribe/docs/261118_plan_03_Kien_truc_moi_bieu_dien_thanh_phan_va_tron_style.md)):

| Hiện tượng | Nguyên nhân trong kiến trúc |
|---|---|
| Chữ hoa có dấu hiếm bị vẽ thành anh em cùng thân (È → Ê) | Ký tự là nguyên tử `Linear(256→512)` trên bitmap; không chia sẻ tri thức "dấu" giữa chữ thường và chữ hoa |
| Ảnh mờ, dấu dính vào thân chữ | Ảnh 32 px; mỗi ký tự chỉ có lưới 4 × 2 trước FCN; GAN cộng với OCR có xu hướng hy sinh chi tiết nhỏ |
| Độ giống writer chưa thấy thấp | Style là một bộ nhớ patch phẳng, không có mục tiêu danh tính riêng cho style (W chỉ chấm ảnh giả) |
| Chữ hẹp/rộng trông như nhau | Độ rộng cố định 16 px/ký tự |

---

## 7. Bản đồ file

| File | Nội dung |
|---|---|
| `models/model.py` | `Generator`, `FCNDecoder`, lớp `VATr` (vòng train tiếng Anh, loss gốc) |
| `models/transformer.py`, `models/config.py` | Encoder/decoder DETR; 512 chiều, 8 head, 3 + 3 lớp |
| `models/unifont_module.py`, `models/glyph_encoders.py` | Visual archetype: Linear hoặc GlyphCNN |
| `models/BigGAN_networks.py`, `BigGAN_layers.py` | D, W (spectral norm, word crop) |
| `models/OCR_network.py` | OCR CTC, `strLabelConverter` |
| `train_vietnamese.py` | Vòng train tiếng Việt: pha `ocr` / `gan`, bốn pha, cân bằng gradient, benchmark |
| `data/vietnamese.py` | `PackedH5`, ảnh style 32 × 192, sampler theo nguồn/writer |
| `util/vietnamese_longtail.py` | `ComponentCorpusSampler` |
| `repro/recipes.json` | Lệnh chính xác của các run đã báo cáo |
