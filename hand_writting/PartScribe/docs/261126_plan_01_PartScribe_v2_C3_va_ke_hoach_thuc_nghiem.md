# Plan: PartScribe v2 — Contextual Component Composer (C3) và kế hoạch thực nghiệm

- Ngày: 26/11/2026. Trạng thái: **đề xuất**. Phase 1–2 đang triển khai; Phase 4 (C3) chưa triển khai, chưa kiểm chứng.
- Kế thừa: [261122_report_01](261122_report_01_Tong_hop_thuc_nghiem_PartScribe_tieng_Viet.md) (bản chốt nfd v3 350k),
  [report_04](261118_report_04_Tong_quan_tai_lieu_va_protocol_giu_lai_to_hop.md) (protocol, tiêu chí mục 2.5),
  [stage1_deviation](stage1_deviation.md).
- Tên làm việc: *Contextual Compositional Representation Learning for Handwriting Generation*.

## 1. Câu hỏi nghiên cứu

**Câu hỏi cũ:** *Can Unicode-factorised content tokens generate characters that have never appeared during training?*
Có giá trị nhưng kết quả khá dễ đoán: char không có đường nào biết `ễ` trông ra sao.

**Câu hỏi mới:**

> Can a handwriting generator learn reusable, writer-conditioned orthographic components and systematically recombine
> them into previously unseen characters while preserving their contextual geometry and handwriting style?

Khác biệt: không chỉ học ký tự gồm thành phần nào, mà còn học **thành phần tương tác với nhau như thế nào**.

## 2. Vấn đề PartScribe hiện tại chưa giải quyết

| Ký tự | Phân rã |
|---|---|
| á | a + sắc |
| ấ | a + mũ + sắc |
| ắ | a + trăng + sắc |
| ứ | u + móc + sắc |

Dấu sắc không phải vật thể bất biến để chép và đặt vào bất kỳ đâu. Vị trí, cỡ, góc của nó phụ thuộc chữ nền, dấu phụ đi kèm,
hoa/thường, độ nghiêng, độ đậm và thói quen viết dấu của người viết. NFD cho mô hình biết thành phần **tồn tại**; nó chưa
mô hình hóa trực tiếp **quan hệ hình học** giữa chúng.

Trong code hiện tại ([content.py](../partscribe/content.py), [dit.py](../partscribe/dit.py)):
- mọi token của một ký tự chung một vị trí (PE theo chỉ số ký tự) và chung một bias căn chỉnh ngang;
- không có thông tin dọc: dấu trên/dưới chỉ phân biệt nhờ embedding loại dấu;
- lỗi còn lại lớn nhất là **chấm dưới của `ẹ` bị mất** (report 261122 mục 7.1), không sửa được bằng `w_mark`.

## 3. Kiến trúc đề xuất: Contextual Component Composer (C3)

Không đổi DiT, VAE hay pipeline huấn luyện. Mở rộng content encoder để học biểu diễn thành phần phụ thuộc ngữ cảnh.

```
Target: Ễ ─► [base+case: e+upper] [modifier: circumflex] [tone: tilde]
              └──────────── Contextual Component Composer ────────────┐
                 component interaction (base ↔ modifier ↔ tone)        │
                 writer-conditioned component style (g)                │
                 relative component geometry  p_{i,k}                  │
                 contextualised component tokens                       │
              ─► PartScribe DiT (geometry-aware cross-attention) ─► VAE decoder
```

### 3.1. Component interaction

Hiện tại: `T_i = {e_b, e_m, e_t}` (base, modifier, tone), mỗi cái một embedding dùng chung.

Đề xuất:

```
ẽ_{i,k} = e_{i,k} + f_θ(e_{i,k}, T_i, h_i, g_w)
```

- `e_{i,k}`: biểu diễn nguyên thủy của thành phần; `T_i`: tập thành phần của ký tự; `h_i`: ngữ cảnh ký tự trong từ;
  `g_w`: style toàn cục của writer; `f_θ`: residual interaction module.
- Residual giữ tính chia sẻ của embedding thành phần, đồng thời cho thành phần thích nghi với ngữ cảnh.

**Rủi ro novelty:** context encoder Transformer hiện tại đã có self-attention trên mọi token, nên về lý thuyết đã học được
tương tác. Nếu `f_θ` không tạo cơ chế học mới hoặc cải thiện rõ, đóng góp yếu. Ablation bắt buộc: C3-interaction so với
tăng độ sâu context encoder cùng số tham số.

### 3.2. Component-level 2D spatial alignment

Hiện tại: WidthHead dự đoán độ rộng ký tự; bias Gaussian **chỉ theo chiều ngang**, chung cho mọi thành phần của ký tự.

Đề xuất: mỗi thành phần có vị trí riêng `p_{i,k} = (μ^x_{i,k}, μ^y_{i,k}, σ^x_{i,k}, σ^y_{i,k})`, với bias

```
B(q, i, k) = −(x_q − μ^x_{i,k})² / (2 (σ^x_{i,k})²) − (y_q − μ^y_{i,k})² / (2 (σ^y_{i,k})²)
```

- Token thành phần không chỉ mang loại dấu mà còn có spatial prior định hướng vị trí sinh.
- Liên hệ trực tiếp tới failure mode chấm dưới bị mất hoặc đặt sai chỗ.
- **Điều kiện tiên quyết:** alignment không khôi phục được thông tin mà VAE đã làm mất khi encode. Phải audit VAE trên dấu
  hiếm trước (Phase 1.2). Nếu VAE mất chấm dưới, sửa VAE trước.
- Câu hỏi mở: `μ^y` học không nhãn (qua gradient như width hiện nay) hay có prior từ glyph font (vị trí dấu trên glyph).

### 3.3. Component intervention consistency

Đưa ý tưởng counterfactual của `pair_ok` từ đánh giá vào huấn luyện. Ví dụ: với `ê`, can thiệp thêm dấu ngã thành `ễ`.
Mô hình phải học:
- vùng liên quan tới dấu thay đổi đúng theo can thiệp;
- vùng không liên quan giữ tương đối ổn định.

```
L_preserve     = ‖ (1 − M_k) ⊙ (Î⁺ − Î⁻) ‖₁
L_intervention = L_preserve + λ · L_component
```

- `M_k`: vùng được phép thay đổi khi sửa thành phần `k`.
- `L_preserve` một mình có lời giải tầm thường (không vẽ dấu) → bắt buộc đi kèm `L_component` kiểm tra thành phần xuất hiện đúng.
- Nguồn giám sát cho `M_k`: glyph prior, chú thích không gian yếu, hoặc dấu tách được đáng tin. **Không** giả định mọi dấu là
  một connected component độc lập (dấu móc dính thân chữ, chấm dưới dính chân chữ).
- Đây là hướng có tiềm năng nhất để tăng độ sâu, nhưng chưa thể khẳng định mới hoặc tốt hơn literature khi chưa đối chiếu
  kỹ và chưa có thực nghiệm.

## 4. Research questions

| RQ | Giả thuyết | Thí nghiệm kiểm chứng |
|---|---|---|
| RQ1 Character representation | Factorisation tường minh tốt hơn atomic và visual glyph trong một số thiết lập zero-shot | So sánh có kiểm soát trên cùng backbone (char / glyph / nfd_sum / nfd) |
| RQ2 Compositional generalisation | Tái tổ hợp được thành phần chưa từng đi cùng nhau | Nhiều cấu hình hold-out |
| RQ3 Style transfer | Style theo thành phần cải thiện dấu ở writer chưa thấy | Support chứa / không chứa thành phần |
| RQ4 Evaluation reliability | Metric OCR đánh giá sai một phần độ đúng thị giác | Xóa dấu, thay dấu, chấm tay |
| RQ5 Practical utility | Dữ liệu sinh cải thiện nhận dạng ký tự hiếm | OCR augmentation |

Rank B: RQ1, RQ2, RQ4 và một thí nghiệm RQ5, nếu kết quả đủ mạnh. Rank A/A*: đầu tư thêm RQ2, RQ3.

## 5. Cổng visual archetype (khai báo trước, 26/11/2026)

**Ghi trước khi có bất kỳ kết quả nào của hai nhánh mới.** Không sửa sau khi đã thấy số liệu val.

### 5.1. Hai nhánh mới trên cùng backbone

| Mode | Biểu diễn | Token/ký tự | Thông tin về ký tự giữ lại |
|---|---|---|---|
| `char` (đã có) | 1 embedding nguyên khối | 1 | không có |
| **`glyph`** (mới) | Visual archetype kiểu VATr: GlyphCNN (CoordConv, GroupNorm, giữ bố cục không gian, head flatten) trên glyph font 96×96 | 1 | **có**: thấy glyph font của chính ký tự (protocol cho phép, report_04 mục 2.3) |
| **`nfd_sum`** (mới) | NFD cộng gộp: letter + case + Σ(mark + role) | 1 | có, qua thành phần |
| `nfd` (đã có) | NFD tách token | ≤ 3 | có, qua thành phần |

- `glyph` dùng 32 font tham chiếu giống content table của `parts` (32 font train đầu tiên theo hoán vị seed 0, font test không bao giờ thấy).
  Khi train: chọn ngẫu nhiên font tham chiếu cho mỗi từ; khi sinh: font 0. Glyph được lưu trong checkpoint.
- Mọi thứ khác giữ nguyên: DiT, style, WidthHead, VAE, Batcher.

### 5.2. Recipe so sánh

Giống hệt run `gen_vn_{char,nfd}_lt` đã có: VN, long-tail `rare_fraction 0.3`, seed 0, không multiword/HAT/PNL,
**100k bước**, batch 16 × 4, LR 1e-4 warmup 5k.

Đánh giá: `eval_holdout.py run --raw --pairs --ocr runs/eval_ocr_vn_local/best.pt`, val, 50 bước, `w_content 3`, `w_style 1.5`.
Đối chứng là `runs/eval/vn_lt_local_100000/` đã có (nfd `pair_ok` C1+C2 = 0,762; char = 0,000). Thêm một lượt EMA cho cả bốn nhánh
để kiểm tra độ vững.

### 5.3. Tiêu chí

Chỉ số chính: `pair_ok` C1+C2, so sánh cặp `nfd − glyph`, CI 95% bootstrap theo writer (`eval_holdout.py compare --metric pair_ok`).

| Kết quả | Kết luận | Hành động |
|---|---|---|
| **G1:** `nfd − glyph ≥ 0,10` **và** CI 95% không chứa 0 | Factorisation tường minh vượt rõ visual archetype | Hoàn thiện paper RQ1/RQ2/RQ4/RQ5 trên kiến trúc hiện tại. Phase 4 là tùy chọn để nâng rank |
| **G2:** trường hợp còn lại | Visual archetype đạt tương đương hoặc tốt hơn | **Phase 4 bắt buộc**: phải có cơ chế mới để chứng minh lợi ích của factorisation |

Điều kiện phụ (ghi nhận, không đổi kết luận G1/G2): nhóm đối chứng (ký tự đã thấy) của nfd không kém glyph quá 2 điểm.
`nfd_sum` là mô tả: nếu `nfd_sum ≈ nfd`, việc tách token chưa được khai thác → động lực cho C3 (vị trí riêng từng thành phần).

Nếu glyph thắng ở 100k, kiểm lại tại cùng lịch v2/v3 (300k/350k) trước khi viết claim cuối.

### 5.4. Kết quả (26/11/2026, 11:27 UTC) — **G1**

`runs/eval/gate_visual_100k/verdict.json`; LocalOCR, val, 26 writer, 164 vị trí C1+C2; 1 training seed, 1 sampling seed.

| Nhánh | `pair_ok` C1+C2 raw | C1 | C2 | C3 | Đối chứng | CER | `pair_ok` C1+C2 EMA |
|---|---|---|---|---|---|---|---|
| char | 0,000 | 0,00 | 0,00 | 0,00 | 0,931 | 0,263 | 0,000 |
| glyph | 0,585 | 0,65 | 0,48 | 0,42 | 0,939 | 0,158 | 0,634 |
| nfd_sum | 0,616 | 0,67 | 0,53 | 0,42 | 0,933 | 0,150 | 0,689 |
| **nfd** | **0,756** | 0,76 | 0,76 | 0,68 | 0,955 | 0,138 | **0,787** |

- Chính (raw): nfd − glyph = **+0,171 [0,107..0,248]** → G1. EMA: +0,152 [0,097..0,229] → G1 (vững).
- Đối chứng: nfd − glyph +0,016 (raw), +0,014 (EMA) → nfd không kém trên ký tự đã thấy.
- Mô tả: nfd − nfd_sum = +0,140 [0,048..0,239] (raw); +0,098 [−0,010..0,217] (EMA, CI chứa 0).
  Tách token có lợi thêm so với cộng gộp, rõ nhất ở C2/C3 (dấu chồng); nfd_sum chỉ hơn glyph một chút.
- Giới hạn: 1 training seed; C3 chỉ 19 vị trí; `pair_ok` là nhãn tự động (chấm tay Claude: nfd 0,83, người thật chưa có).

**Độ vững theo sampling seed (0, 1, 2; `runs/eval/gate_visual_100k/seeds_summary.json`), `pair_ok` C1+C2 trung bình ± SD:**

| | char | glyph | nfd_sum | nfd | nfd − glyph theo seed [CI] | nfd − nfd_sum theo seed |
|---|---|---|---|---|---|---|
| raw | 0,002 | 0,602 ± 0,032 | 0,642 ± 0,019 | **0,738 ± 0,035** | +0,171 [0,11..0,25] · +0,116 [0,02..0,20] · +0,122 [0,02..0,21] | +0,14 · +0,04 (CI chứa 0) · +0,11 |
| EMA | 0,000 | 0,626 ± 0,045 | 0,677 ± 0,013 | **0,750 ± 0,040** | +0,152 [0,10..0,23] · +0,128 [0,04..0,22] · +0,091 [0,00..0,16] | +0,10 · +0,04 · +0,09 |

Raw: cả 3 seed đều đạt G1 (≥ 0,10, CI > 0). Seed 0 (seed khai báo) cho chênh lệch lớn nhất; trung bình 3 seed +0,136.
EMA seed 2 dưới ngưỡng (+0,091, CI chạm 0). → Viết claim bằng trung bình nhiều seed (~+0,13), không dùng +0,171.
nfd − nfd_sum dương ở mọi seed nhưng nhỏ và không ổn định (+0,04..+0,14) → chỉ là bằng chứng yếu cho lợi ích của token tách rời.

**Training seed 2 (seed 1, 27/11 04:44 UTC, `runs/eval/train_seed1_100k/`):** glyph 0,575 / nfd 0,762 (raw, TB 3 sampling seed);
nfd − glyph theo sampling seed: raw +0,256 [0,16..0,33] · +0,122 [0,01..0,23] · +0,183 [0,09..0,29]; EMA +0,207 · +0,262 · +0,201 (mọi CI > 0).
**Gộp 2 training seed × 3 sampling seed:** raw glyph 0,588 ± 0,031, nfd 0,750 ± 0,036 (**+0,162**); EMA 0,589 ± 0,050 vs 0,763 ± 0,034 (+0,174).
→ Claim C2 vững qua training seed: 12/12 so cặp có CI > 0 trừ EMA seed 2 của training seed 0 (CI chạm 0).

### 5.5. Phase 4.1 pilot: `nfd + align2d` (khai báo trước, 26/11/2026 ~13:10 UTC, trước khi train)

Cổng ra G1 nên Phase 4 là tùy chọn; người dùng yêu cầu triển khai tiếp. Code: `Config.align2d`, `dit.ComponentPlacement`
(mỗi token thành phần dự đoán μx lệch trong hộp ký tự, σx, μy, độ chính xác y từ đặc trưng token ngữ cảnh + `g`).
Lúc khởi tạo trùng prior 1D hiện tại (offset 0, σx như cũ) cộng một thành phần dọc gần như phẳng (precision e⁻⁴).

Recipe: y hệt `gen_vn_nfd_lt` (VN, rare 0,3, seed 0, 100k, không PNL/HAT/multiword) → `runs/gen_vn_nfda2d_lt`.
Đánh giá: `eval_holdout --pairs`, LocalOCR, val, raw (chính) và EMA, sampling seed 0, so cặp với `nfd` cùng code.

| Kết quả | Tiêu chí | Kết luận |
|---|---|---|
| **P+** | `pair_ok` C1+C2 a2d − nfd ≥ 0,05, CI 95% > 0 (raw) **hoặc** C2+C3 (dấu chồng) ≥ 0,10, CI > 0 | 2D placement có ích → mở rộng (seed, v3 recipe có chữ hoa) |
| **P0** | còn lại | Kết quả null; ghi nhận, không tinh chỉnh tới khi đạt |

Điều kiện phụ: đối chứng (ký tự đã thấy) không kém nfd quá 2 điểm. Ghi chú: seed lấy mẫu dao động ~4 điểm, nên chênh < 5 điểm
không được diễn giải. Chữ hoa (lỗi `É`/`Ẹ` ép dấu) không đo được trên recipe `_lt` (không có PNL) → nếu P+, chạy lại trên recipe v3.
Chẩn đoán kèm (mô tả): μy học được theo vai trò token (chữ / modifier / tone, chấm dưới riêng).

**Kết quả pilot 4.1 (26/11, 17:58 UTC) — P0 (null theo tiêu chí khai báo).**
Seed 0 (chính): `pair_ok` C1+C2 raw nfd 0,756 → a2d 0,787, **+0,030 [−0,039..0,115]**; C2+C3 +0,000 [−0,115..0,109];
EMA +0,024 [−0,049..0,089]. Đối chứng a2d − nfd −0,022 raw (vừa vượt biên 2 điểm), −0,016 EMA.
Mô tả thêm 3 sampling seed: raw a2d 0,785 ± 0,008 so với nfd 0,738 ± 0,035 (chênh theo seed +0,030 / +0,104 / +0,006);
EMA 0,787 ± 0,020 so với 0,750 ± 0,040. Dương ở mọi seed nhưng nhỏ, không ổn định, không đạt ngưỡng → **không claim cải thiện**.
Placement học được có nghĩa rõ (`docs/audit/placement_a2d_100k_ema.md`): μy thanh 0,4–0,7, ngã 1,2, mũ/trăng 1,9–2,6, râu 3,1,
chữ 5,0–5,7, chấm dưới 7,4; dấu trên của chữ hoa cao hơn chữ thường. → claim về **tính diễn giải**, không về độ đúng.
Giả thuyết còn lại (mới, cần khai báo riêng trước khi chạy): 2D placement có ích ở chữ hoa (dấu bị ép, `É`/`Ẹ`), cần recipe có PNL.

### 5.6. RQ5 downstream OCR (khai báo trước, 26/11/2026 ~17:40 UTC, trước khi chạy)

Câu hỏi: ảnh sinh của ký tự chưa thấy có dạy được một OCR **độc lập** đọc ký tự đó trên chữ viết tay thật không?

- OCR: CRNN train từ đầu 30k bước trên VN train (VNOnDB + ViHTGen, không HAT) **đã lọc** mọi ảnh chứa ký tự giữ lại
  (cả hoa/thường), cộng 20% mỗi batch là ảnh sinh. Đánh giá **checkpoint cuối** (không chọn trên val) trên 30 val writer (ảnh thật).
- Ảnh sinh: 10k ảnh / nguồn, **cùng danh sách từ** (1.979 từ chứa ký tự giữ lại, lấy từ transcript train, không từ val/test), style
  = writer train ngẫu nhiên. Nguồn: `none`, `font` (in, font train-split), `char`, `glyph`, `nfd` (các nhánh `_lt` 100k EMA),
  `nfda2d` (nếu có), `oracle` (train không lọc, cận trên).
- 3 seed OCR; báo cáo trung bình ± SD. Scripts: `make_synth.py`, `train_downstream_ocr.py`, `rq5_downstream.sh`.

Chỉ số chính: độ đúng ký tự giữ lại tại vị trí của nó (`heldout_char_acc`, 183 vị trí / 30 writer). Phụ: word acc, CER đối chứng.

| Kết quả | Tiêu chí (trung bình 3 seed) |
|---|---|
| **R+** | `nfd − none ≥ 0,20` **và** `nfd > font` với khoảng cách lớn hơn 2 SD, CER đối chứng không tăng quá 0,5 điểm |
| **R±** | `nfd − none ≥ 0,20` nhưng không hơn `font` rõ ràng → ảnh sinh giúp, nhưng không hơn baseline rẻ |
| **R0** | còn lại |

So sánh mô tả: nfd vs glyph vs char (char không thể sinh đúng ký tự chưa thấy → kỳ vọng ≈ none hoặc tệ hơn).
Giới hạn: n = 183 vị trí nhỏ; ghi rõ CI theo writer khi viết.

**Kết quả RQ5 (27/11, 02:20 UTC; 3 seed OCR; chấm v1 theo độ rộng, `runs/rq5/*/final.json`):**

| Nguồn | none | font | char | glyph | **nfd** | nfda2d | oracle |
|---|---|---|---|---|---|---|---|
| Ký tự giữ lại (TB ± SD) | 0,000 | 0,007 ± 0,007 | 0,029 ± 0,014 | 0,443 ± 0,039 | **0,510 ± 0,076** | 0,510 ± 0,056 | 0,774 ± 0,009 |
| Word acc (từ có ký tự giữ lại) | 0,000 | 0,005 | 0,024 | 0,381 | 0,432 | 0,450 | 0,698 |
| Sibling tại vị trí giữ lại | 0,577 | 0,608 | 0,619 | 0,341 | 0,324 | 0,271 | 0,122 |
| CER đối chứng | 0,0885 | 0,0916 | 0,1014 | 0,1055 | 0,1069 | 0,1031 | 0,0913 |

So cặp gộp 3 seed, bootstrap 27 writer: nfd − none **+0,510 [0,382..0,609]**; nfd − font **+0,503 [0,376..0,601]**;
nfd − glyph **+0,067 [0,023..0,105]**; glyph − char +0,413; nfda2d − nfd +0,000 [−0,040..0,048]; oracle − nfd +0,264.
Theo quy tắc §5.6: hai điều kiện chính đạt, nhưng CER đối chứng +1,8 điểm (> 0,5) → **không phải R+**; bảng §5.6 không có ô
cho trường hợp này → ghi là **R0 theo quy tắc**, kèm mô tả đầy đủ. RQ5b (§5.7, ảnh sinh cộng thêm) kiểm tra nguyên nhân.

### 5.7. RQ5b: ảnh sinh cộng thêm (khai báo trước, 27/11/2026 ~01:45 UTC, trước khi chạy)

Kết quả §5.6 (seed 0–1, chấm lại theo độ rộng): ký tự giữ lại none 0,000 → nfd 0,514, nhưng CER đối chứng tăng +1,8 điểm
(vượt điều kiện phụ 0,5 điểm) → theo quy tắc §5.6 **không đạt R+**. Giả thuyết: do ảnh sinh **thay** 20% ảnh thật trong batch.

Thí nghiệm mới: `--additive` (batch thật giữ đủ 96 ảnh, thêm `p_syn·96` ảnh sinh). p_syn = 0,2 cho font/glyph/nfd/nfda2d,
p_syn = 0,1 cho nfd; 3 seed OCR. `none` dùng lại run §5.6 (không có ảnh sinh nên hai chế độ như nhau).
So sánh: `scripts/rq5_compare.py` (gộp 3 seed, bootstrap theo writer).

| Kết quả | Tiêu chí (nfd additive p 0,2) |
|---|---|
| **R+** | nfd − none ≥ 0,20, CI 95% > 0; nfd − font ≥ 0,20, CI > 0; CER đối chứng tăng ≤ 0,5 điểm so với none |
| **R±** | hai điều kiện đầu đạt, CER đối chứng tăng > 0,5 điểm |
| **R0** | còn lại |

Mô tả: nfd vs glyph, nfda2d vs nfd (CI theo writer), p 0,1 vs 0,2.

**Kết quả RQ5b (27/11, 07:11 UTC; 3 seed OCR) — R± theo bảng §5.7.**

| Ảnh cộng thêm | none | font 20% | glyph 20% | nfd 20% | nfd 10% | nfda2d 20% |
|---|---|---|---|---|---|---|
| Ký tự giữ lại | 0,000 | 0,009 | 0,505 ± 0,030 | 0,452 ± 0,085 | 0,435 ± 0,020 | 0,415 ± 0,048 |
| CER đối chứng | 0,0885 | 0,0869 | 0,1056 | 0,1011 | 0,0993 | 0,0944 |

nfd − none +0,452 [0,349..0,541]; nfd − font +0,443 [0,342..0,528] → hai điều kiện chính đạt; CER đối chứng +1,26 điểm (> 0,5) → **R±**.
Giả thuyết "CER tăng vì ảnh sinh thay ảnh thật" **bị bác bỏ**: giữ đủ batch thật vẫn tăng CER (+0,6 đến +1,7 điểm với mọi nguồn chữ viết sinh;
font không tăng). Mô tả: nfd − glyph (cộng thêm) −0,053 [−0,112..0,013]; so với bản thay thế (+0,067 [0,023..0,105]) → **chênh nfd/glyph ở
downstream không ổn định theo cách trộn; không claim nfd > glyph cho RQ5**. Claim còn lại: ảnh sinh từ biểu diễn thành phần (glyph hoặc nfd)
dạy được OCR đọc ký tự chưa thấy (~0,45–0,51, khoảng 60–65% oracle); font in không (≤ 0,01); cái giá là CER từ đã thấy tăng ~1–1,7 điểm.

### 5.8. Protocol v2: bộ giữ lại thứ hai (khai báo trước, 27/11/2026 ~02:40 UTC, trước mọi train v2)

Mục đích: kiểm tra kết luận cổng (nfd > glyph > char) có tổng quát sang bộ ký tự khác không (claim C11).
`docs/holdout_protocol_v2.json` (SHA-256 `c6802246…8e18`), không trùng v1, cùng thiết kế và cùng quy tắc lọc như v1:

| Nhóm | v2 | Kiểm tra thành phần (train còn lại) |
|---|---|---|
| C1 thanh trên chữ nền mới | ò ỏ õ ọ ĩ | mỗi dấu thanh còn ≥ 3.507 ảnh |
| C2 cặp dấu chồng đã thấy ở chữ nền khác | ẫ ở ừ | cặp còn 494 / 278 / 2.161 ảnh |
| C3 cặp dấu chồng chưa từng thấy | ặ | cặp trăng+chấm dưới: **0** ảnh |

Lọc: train bỏ 4.777 ảnh (4,9%), val có 551 ảnh chứa ký tự giữ lại (30 writer) — gấp ~3 lần v1. Test v2 chưa mở.
Chọn ký tự: theo thiết kế v1 (dấu thanh của một chữ nền, giữ lại một thanh phổ biến — `ó` như `ẽ` ở v1; cặp chồng có/không có ở chữ nền khác),
ưu tiên ký tự có ≥ 10 ảnh val; quyết định trước khi xem bất kỳ kết quả v2 nào.

Recipe: y hệt `_lt` (100k, rare 0,3, seed 0) với `PARTSCRIBE_PROTOCOL=v2` → `runs/gen_vn_{nfd,glyph}_v2p`.
Đánh giá: `eval_holdout --pairs`, 3 sampling seed, raw (chính) + EMA.

| Kết quả | Tiêu chí (raw, `pair_ok` C1+C2, trung bình 3 sampling seed; so cặp từng seed) |
|---|---|
| **V+** (tổng quát) | nfd − glyph ≥ 0,05 ở trung bình, và CI 95% > 0 ở ít nhất 2/3 seed |
| **V0** | còn lại → claim C2 chỉ giới hạn ở bộ v1 |

**Kết quả (28/11, 05:59 UTC) — V+.** Raw `pair_ok` C1+C2: glyph 0,649 vs nfd 0,754; nfd − glyph +0,115 [0,044..0,168] /
+0,100 [0,029..0,152] / +0,098 [0,034..0,167] (TB +0,104, CI > 0 ở 3/3). EMA: 0,711 vs 0,813, +0,071 / +0,127 / +0,106 (CI > 0 ở 3/3).
C3 (`ặ`, 23 writer): nfd 0,82–0,85 vs glyph 0,50–0,54 (raw +0,29..+0,35; EMA +0,36..+0,47). C2+C3 raw +0,15..+0,18.
C1 raw +0,09..+0,11 (seed 0 CI chạm 0). Đối chứng 0,92–0,95 cả hai. Ảnh `runs/visual/protocol_v2_{nfd,glyph}_100k_ema.png`:
glyph hay mất chấm dưới của `ặ` (nặng→năng, mặt→mắt); cả hai hay mất chấm dưới của `ọ` (chọn→chon).
→ Claim C2 tổng quát sang bộ giữ lại thứ hai (1 training seed mỗi nhánh).

**§5.8b Training seed 2 cho v2 (khai báo trước, 28/11/2026 ~07:48 UTC, trước khi train).** Cùng recipe, `--seed 1`, nfd và glyph
chạy song song (GPU rảnh) → `runs/gen_vn_{nfd,glyph}_v2p_s1`, chấm như §5.8 → `runs/eval/protocol_v2_100k/tseed1/`.
Mục đích: độ vững theo training seed (v1 đã có 2 training seed). Báo cáo: áp lại tiêu chí V+ cho seed này và trung bình gộp
2 training × 3 sampling seed. Nếu seed này **không** đạt V+ thì claim C11 ghi là "đạt ở 1/2 training seed", không bỏ kết quả.

**Kết quả §5.8b (28/11, 14:18 UTC) — V+.** Raw: glyph 0,632 vs nfd 0,763; nfd − glyph +0,075 / +0,144 / +0,173 (TB +0,131, CI > 0 ở 3/3).
EMA: +0,192 / +0,150 / +0,109 (CI > 0 ở 3/3). Gộp 2 training × 3 sampling seed raw: +0,117. → C11 đạt ở 2/2 training seed.

### 5.9. VATr++ theo protocol v1 (khai báo trước, 27/11/2026 ~05:00 UTC, trước khi GAN train xong)

Model: `../VATr-pp/runs/protocol_v1_gan/last.pth` ở 100k bước (checkpoint cuối, **không** chọn theo val), train bằng
`manifest_protocol_v1.json` (mọi ảnh chứa ký tự giữ lại, cả hai dạng chữ, bị loại khỏi OCR warm-up và GAN).
Chấm: `eval_holdout --backend vatr --pairs`, cùng target/support/LocalOCR như PartScribe, 3 sampling seed (đổi bộ support).
So cặp với nfd và glyph `_lt` 100k raw (training seed 0) theo từng seed. Thêm VATr++ làm nguồn ảnh sinh cho RQ5 (thay thế 20%, 3 seed OCR).

| Kết quả | Tiêu chí (`pair_ok` C1+C2) |
|---|---|
| **S+** | nfd − VATr++ ≥ 0,05 trung bình 3 seed, CI 95% > 0 ở ≥ 2/3 seed |
| **S0** | còn lại (báo cáo như kết quả; không claim hơn VATr++ về ký tự giữ lại) |

Lưu ý công bằng: VATr++ khởi tạo từ trọng số tiếng Anh công khai và train 100k bước (khác ngân sách với PartScribe 100k từ đầu);
ghi rõ khi báo cáo.

**Kết quả (27/11, 20:15 UTC) — S+.** `pair_ok` C1+C2 VATr++ 0,055 / 0,079 / 0,073 (sampling seed 0/1/2), C3 0,00 ở mọi seed.
nfd − VATr++ **+0,701 / +0,610 / +0,695** (TB +0,669), CI 95% > 0 ở 3/3 seed (cận dưới thấp nhất 0,47); glyph − VATr++ +0,53 / +0,49 / +0,57.
Đối chứng (ký tự đã thấy) VATr++ 0,93 so với nfd 0,94 → mô hình khỏe, lỗi nằm ở ký tự giữ lại. Ảnh (`runs/visual/vatr_protocol_v1_samples.png`):
mất hoặc thay dấu chưa thấy (mẹ→me, tiễn→tiên). Lưu ý: VATr++ cũng dùng glyph Unifont, nên khoảng cách 0,60 (glyph của mình) vs 0,07 cho
thấy backbone/huấn luyện góp phần, không chỉ biểu diễn. Sự cố: lần chấm đầu lỗi do đường dẫn manifest tương đối trong checkpoint
(`vatr_backend.py` đã sửa, resolve theo `../VATr-pp`); không ảnh hưởng số.
RQ5 nguồn VATr++ (thay thế 20%, 3 seed OCR, 21:20 UTC): độ đúng ký tự giữ lại 0,060 / 0,049 / 0,077 (TB 0,062); nfd − VATr++ +0,45 [0,35..0,53],
glyph − VATr++ +0,38 [0,30..0,45], font − VATr++ −0,05 [−0,09..−0,01]. CER đối chứng 8,8% (gần real-only 8,8%).
Kiểm tra style (28/11, `scripts/vatr_style_diversity.py`, 10 writer val × 6 từ): độ lệch pixel giữa writer 0,077 (protocol 100k;
99k 0,076) so với 0,114 (VATr++ 250k gốc) → bản train lại yếu hơn về style (không sụp hoàn toàn); ghi trong paper.

### 5.10. RQ5 giảm cái giá trên từ đã thấy: fine-tune OCR real-only (khai báo trước, 27/11/2026 21:35 UTC, trước khi chạy)

Vấn đề (§5.6–5.7): ảnh sinh làm CER đối chứng tăng ~1,3 điểm (vượt ngưỡng 0,5 đã khai báo). Giả thuyết: khởi tạo từ OCR chỉ train
trên ảnh thật (`runs/rq5/none_s{seed}/last.pt`, 30k bước) rồi fine-tune ngắn với LR nhỏ thì học được ký tự giữ lại mà ít làm hỏng
ký tự đã thấy. **Một cấu hình duy nhất, không tinh chỉnh:** `--init none_s{seed}`, 5.000 bước, LR 1e-4 (OneCycle), thay thế 20%,
bs 96; nguồn nfd (`runs/synth/nfd.npz`) và font (đối chứng); 3 seed OCR (init cùng seed). Chấm checkpoint cuối, cùng code v1.

| Kết quả | Tiêu chí (TB 3 seed) |
|---|---|
| **M+** | nfd: độ đúng ký tự giữ lại ≥ 0,30 **và** CER đối chứng tăng ≤ 0,5 điểm so với `none` cùng seed |
| **M~** | độ đúng ≥ 0,30 nhưng CER tăng > 0,5 điểm (giảm được nhưng chưa đủ) |
| **M0** | độ đúng < 0,30 |

Font cùng cấu hình là đối chứng: nếu font cũng đạt ≥ 0,30 thì lợi ích không riêng của ảnh viết tay sinh ra.

**Kết quả (27/11, 21:43 UTC) — M~.** nfd: độ đúng ký tự giữ lại 0,366 / 0,481 / 0,251 (gộp 0,366 [0,24..0,49]), nhưng CER đối chứng
tăng +1,05 / +1,18 / +1,00 điểm so với `none` cùng seed (TB +1,08 > 0,5). Font: 0,009, CER +0,33 / +0,27 / +0,64.
nfd − font +0,36 [0,24..0,47]. → Fine-tune ngắn **không** giảm cái giá trên từ đã thấy (vẫn ~1 điểm, như train từ đầu) và học
ký tự giữ lại kém hơn train từ đầu (0,37 vs 0,51). Ghi nhận như kết quả; không tinh chỉnh thêm.

### 5.10b. CONSTANT — chỉ tham chiếu (người dùng chọn 28/11 ~08:00 UTC; ghi 28/11 ~09:00 UTC, trước khi chấm)

Checkpoint công khai ViHTGen (`external/CONSTANT/ckpt/ViHTGen/ckpt.pth`, WACV 2026), không train lại. **Không phải so sánh
theo protocol:** model đã thấy ký tự giữ lại và có thể đã thấy một phần 19 writer ViHTGen trong val. Chấm bằng
`eval_holdout --backend constant` (cùng target/writer/LocalOCR/`pair_ok`; 3 sampling seed; val v1), backend
`partscribe/constant_backend.py`: one-shot với ảnh support đầu tiên (32 px của mình, phóng lên 64 px — bất lợi cho CONSTANT),
CFG 6, DDIM 50 như config của họ. Báo cáo mô tả, **không có tiêu chí**, giống VATr++ 250k ngoài protocol. Ảnh thử
(`runs/visual/constant_public_val.png`): có đường kẻ chấm của giấy ViHTGen, chữ nhỏ trong khung 64 px.

**Kết quả (28/11, 08:22 UTC):** `pair_ok` C1+C2 0,445 / 0,537 / 0,439 (TB 0,474), C3 0,47 / 0,37 / 0,53, đối chứng 0,89 / 0,84 / 0,91,
word CER 0,19. So với nfd (chưa thấy ký tự) 0,738 và VATr++ 250k ngoài protocol 0,811. Chỉ tham chiếu (xem lưu ý trên).

### 5.11. Mở test một lần (Phase 3.4; người dùng đồng ý 28/11/2026 ~08:00 UTC; khai báo 28/11 ~08:40 UTC, trước khi mở)

**Thời điểm:** ngay sau khi §5.8b (v2 training seed 2) chấm xong trên val; script `scripts/test_open.sh` tự chờ.
**Quy tắc:** chạy đúng một lần với các checkpoint và cấu hình đã chốt dưới đây; sau khi xem số **không** đổi code, checkpoint,
guidance hay tiêu chí. Báo cáo mọi kết quả, kể cả không đạt. Nếu phát hiện lỗi pipeline sau khi mở: sửa, chạy lại toàn bộ,
báo cáo cả hai lần và nêu rõ.

**Cấu hình chốt (không chọn theo val):** 100k bước, `snap_100000.pt`; sampling 50 bước, `w_content` 3,0, `w_style` 1,5;
OCR chấm `runs/eval_ocr_vn_local/best.pt`; `--pairs`; 3 sampling seed; raw (chính) + EMA.
- Protocol v1 (`PARTSCRIBE_PROTOCOL=v1`): char, glyph, nfd_sum, nfd, nfd+align2d (training seed 0); glyph, nfd (training seed 1);
  VATr++ `../VATr-pp/runs/protocol_v1_gan/last.pth`.
- Protocol v2 (`PARTSCRIBE_PROTOCOL=v2`): nfd, glyph (training seed 0 và 1).
- RQ5: chấm lại `last.pt` của các run OCR đã train (none, font, char, glyph, nfd, nfda2d, vatr, oracle; thay thế 20%; 3 seed)
  trên ảnh thật của test (`--reeval --eval-split test` → `final_test.json`).
Đầu ra: `runs/eval/test_v1/`, `runs/eval/test_v2/`, `runs/rq5/*/final_test.json`.

**Tiêu chí (giống val; `pair_ok` C1+C2, raw, so cặp từng sampling seed, CI bootstrap theo writer):**

| # | Claim | Đạt nếu |
|---|---|---|
| T1 | C2: nfd > glyph (v1) | nfd − glyph ≥ 0,05 trung bình 3 seed, CI > 0 ở ≥ 2/3 seed — đánh giá riêng từng training seed |
| T2 | C10: nfd > VATr++ (v1) | nfd (training seed 0) − VATr++ ≥ 0,05 trung bình, CI > 0 ở ≥ 2/3 seed |
| T3 | C11: nfd > glyph (v2) | như T1, cho từng training seed v2 |
| T4 | C8: ảnh sinh dạy OCR | độ đúng ký tự giữ lại nfd − font: CI > 0 (gộp 3 seed OCR) |
| T5 | C1: atomic không viết được | mô tả (char `pair_ok` ≈ 0) |

Mô tả thêm (không có tiêu chí): nfd_sum, align2d, EMA, theo nhóm C1/C2/C3, đối chứng.
Nếu tập test có ít vị trí giữ lại (< 50 ở một nhóm), báo cáo nhóm đó là mô tả.

**Kết quả (mở 28/11/2026 14:19–16:43 UTC, chạy đúng một lần; không đổi gì sau khi xem):** v1 333 vị trí / 62 writer; v2 1.363 / 68.

| # | Kết quả (raw, C1+C2; NFD − X theo 3 sampling seed) | Kết luận |
|---|---|---|
| T1 | TS0: glyph 0,535 vs nfd 0,674, +0,149 / +0,132 / +0,136; TS1: 0,512 vs 0,701, +0,215 / +0,205 / +0,146; mọi CI > 0. EMA +0,17..+0,20. C3 TS0 +0,45 | ✅ |
| T2 | VATr++ 0,083: +0,593 / +0,613 / +0,570, mọi CI > 0 | ✅ |
| T3 | TS0: 0,662 vs 0,783, +0,113 / +0,103 / +0,146; TS1: 0,614 vs 0,767, +0,151 / +0,155 / +0,154; mọi CI > 0. EMA +0,08..+0,15 | ✅ |
| T4 | độ đúng ký tự giữ lại (test thật): nfd 0,485, font 0,008 (+0,48), glyph 0,468, nfda2d 0,506, vatr 0,080, char 0,028, none 0, oracle 0,751; control CER 0,093–0,107 | ✅ |
| T5 | char `pair_ok` 0,002 | ✅ |

Mô tả: nfd_sum → nfd +0,079 / +0,053 / +0,043 (2 CI chứa 0); align2d +0,063 / +0,056 / +0,066 (1 CI chứa 0) → chỉ là xu hướng.

## 6. Kế hoạch thực nghiệm theo ưu tiên

Hai nhánh hiện tại đã dùng chung một H200 khoảng bốn ngày. Không mở rộng số run thiếu kiểm soát.

**Phase 1 — Experimental validity**

| Việc | Ưu tiên | Cách làm |
|---|---|---|
| 1.1 Audit leakage và style supports | P0 | `scripts/audit_leakage.py`: mọi nguồn train (VN, HAT, PNL) không chứa ký tự giữ lại ở cả hai dạng hoa/thường; writer train/val/PNL-test rời nhau; support khi đánh giá không chứa transcript đích và không chứa ký tự giữ lại; evaluator OCR không train trên val |
| 1.2 Audit VAE trên dấu hiếm | P0 | `scripts/audit_vae_marks.py`: encode→decode ảnh val thật; LocalOCR đọc ảnh thật so với ảnh tái tạo, theo từng ký tự và loại dấu; độ giữ mực trên vùng dấu (thành phần liên thông nhỏ) |
| 1.3 Chấm tay `pair_ok` | P0 | `scripts/make_annotation_kit.py`: bộ ảnh mù (trộn nhánh, xáo thứ tự) + phiếu chấm; **cần người chấm** |
| 1.4 Per-character, per-dataset | P0 | `scripts/per_char_report.py` trên bản ghi đánh giá đã có (VNOnDB / ViHTGen / PNL) |

**Phase 2 — Core scientific evidence**

| Việc | Ưu tiên | Ghi chú |
|---|---|---|
| 2.1 Visual archetype cùng backbone | P0 | Mục 5. Cổng quyết định Phase 4 |
| 2.2 NFD additive baseline | P0 | `nfd_sum`, chạy cùng đợt với 2.1 |
| 2.3 Retrain VATr++ theo protocol | P0 | Khoảng 1 ngày GPU, trong `VATr-pp`; chạy sau khi 2.1/2.2 xong vì GPU còn ~27 GB |
| 2.4 Thêm cấu hình hold-out | P0 | Ví dụ: giữ lại theo dấu thanh × thân chữ khác; cần protocol v2 khai báo trước, không đụng v1 |
| 2.5 Long-tail tự nhiên, sample-efficiency | P1 | Đã có run tần suất tự nhiên 25k; thêm đường cong theo số ảnh/thành phần |

**Phase 3 — Application and final evaluation**

| Việc | Ưu tiên |
|---|---|
| 3.1 OCR augmentation downstream | P1 |
| 3.2 Inference efficiency (thời gian/ảnh, số lượt DiT mỗi bước do CFG tách) | P1 |
| 3.3 Nhiều training seed cho so sánh lõi | P1 |
| 3.4 Chốt cấu hình, mở sealed test một lần | P0, chỉ khi người dùng đồng ý |

**Phase 4 — Stronger methodological contribution** (chỉ sau cổng mục 5)

| Việc | Ưu tiên |
|---|---|
| 4.1 Component-level 2D spatial alignment | P2 |
| 4.2 Component intervention consistency | P2 |
| 4.3 Thêm một ngôn ngữ có dấu | P2 |

P0: bắt buộc. P1: tăng đáng kể sức thuyết phục. P2: mở rộng đóng góp phương pháp.

## 7. Nguyên tắc

- Không triển khai Phase 4 trước khi có kết quả cổng visual archetype. Quyết định dựa trên thực nghiệm, không theo cảm tính.
- Nếu nfd hiện tại vượt rõ visual glyph, có thể hoàn thiện một paper tốt mà không cần module phức tạp.
- Nếu visual glyph tương đương hoặc tốt hơn, cần cơ chế mới (C3) để chứng minh lợi ích của factorisation tường minh.
