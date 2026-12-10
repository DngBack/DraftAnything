# \[261117\] Glyph 128×128 và CNN glyph encoder cho VATr++ tiếng Việt

# Plan: Glyph 128×128 và CNN glyph encoder cho VATr++ tiếng Việt

- Ngày: 2026-11-17.
- Kế thừa: [261117\_plan\_01](261117_plan_01_Ablation_do_phan_giai_glyph_tieng_Viet.md) (ma trận resolution) và [261117\_report\_02](261117_report_02_Thuc_thi_ablation_glyph_resolution.md) (artifact glyph v4, protocol RNG/trace, evaluator).
- Mục tiêu: thử glyph 128×128 thay cho Unifont 16×16 và thay lớp `Linear` flatten bằng CNN encoder khai thác cấu trúc không gian của bitmap lớn. Tách được ba tác động: encoder, resolution và tương tác giữa hai yếu tố.

## 1. Động cơ và giả thuyết

Ở 16×16, dấu thanh và dấu mũ/dấu trăng dính vào thân chữ hoặc dính nhau. Audit v4 ghi nhận 15 nhóm bitmap trùng ở V16 và 20 nhóm ở V128→16, trong khi V32/V64/V128 không có nhóm trùng nào.

`Linear` trên vector flatten không có inductive bias không gian. Nó coi mỗi pixel là một feature độc lập, nên không chia sẻ được "dấu sắc ở góc trên phải" giữa á, ắ, ấ, é, ó…. Ở 128×128, lớp này có 8,39 triệu tham số cho chỉ khoảng 207 ảnh đầu vào. Vì vậy nó hoạt động gần như một bảng tra cứu và không tận dụng được chi tiết.

Giả thuyết:

- **H1 (encoder):** CNN chia sẻ trọng số theo không gian, nên học được thành phần dùng chung (thân chữ, dấu mũ, dấu trăng, dấu thanh). Ký tự hiếm sẽ hưởng lợi từ gradient của ký tự phổ biến có cùng thành phần.
- **H2 (tương tác):** lợi ích của 128×128 chỉ thể hiện rõ khi encoder có inductive bias không gian. Với `Linear`, tăng resolution chủ yếu tăng capacity.

## 2. Kiến trúc CNN đề xuất: `GlyphCNN`

### 2.1. Nguyên tắc thiết kế

- **Giữ layout không gian tới cuối.** Vị trí dấu (trên/dưới, trái/phải) là thông tin phân biệt: à/ạ, ờ/ợ, dấu hỏi trên dấu mũ của ẩ so với dấu ngã của ẫ. Global average pooling làm mất vị trí, nên không dùng làm head chính.
- **Không downsample ngay ở lớp đầu.** Khe hở giữa dấu thanh và dấu mũ ở 128×128 chỉ vài pixel. Stem dùng stride 1 để giữ khe trước khi giảm độ phân giải.
- **CoordConv:** ghép thêm hai kênh tọa độ x, y vào input để mạng biết vị trí tuyệt đối từ lớp đầu.
- **GroupNorm, không dùng BatchNorm.** "Batch" của encoder là các ký tự duy nhất trong minibatch, nên số lượng và thành phần thay đổi mỗi step. BN làm embedding của một ký tự phụ thuộc ký tự khác trong batch, và lệch giữa train/eval. GN tính theo từng mẫu nên tất định và cho phép tính embedding trên tập ký tự duy nhất (mục 3.2).
- **Nhỏ hơn Linear hiện tại:** khoảng 3,5 triệu tham số so với 8,39 triệu, để lợi ích (nếu có) không đến từ việc tăng capacity.

### 2.2. Cấu trúc (input `1×128×128`, ink=1/background=0, binary threshold 112 như v4)

| Khối | Phép toán | Output |
| --- | --- | --- |
| CoordConv | concat(glyph, x, y) | 3×128×128 |
| Stem | Conv3×3(3→32, s1) + GN + SiLU; Conv3×3(32→32, s1) + GN + SiLU | 32×128×128 |
| Stage 1 | ResBlockDown(32→64) | 64×64×64 |
| Stage 2 | ResBlockDown(64→128) | 128×32×32 |
| Stage 3 | ResBlockDown(128→256) | 256×16×16 |
| Stage 4 | ResBlockDown(256→256) | 256×8×8 |
| Head | Conv1×1(256→32) + GN + SiLU → flatten (2048) → Linear(2048→512) | 512 |

`ResBlockDown(Cin→Cout)`: Conv3×3(s2) → GN → SiLU → Conv3×3(s1) → GN, cộng shortcut Conv1×1(s2), rồi SiLU. Tham số ước lượng: stem ≈ 10k, stage 1–4 ≈ 2,45M, head ≈ 1,06M, tổng **≈ 3,5M**. Đo lại chính xác khi implement và ghi vào report.

Output 512 khớp `tn_dim_feedforward` mà `UnifontModule` đang trả cho decoder (`query_pos`). Không đặt LayerNorm ở cuối, vì norm embedding cần khớp thang của embedding pretrained (mục 4).

### 2.3. Biến thể để ablation (giai đoạn C, không thuộc ma trận chính)

- **Attention pooling:** thay head flatten bằng một learned query attend lên 64 token (8×8) có 2D positional embedding. Nhẹ hơn và vẫn giữ thông tin vị trí.
- **BlurPool** trước các stride-2 conv để giảm aliasing nét mảnh.
- **GlyphCNN-L:** gấp đôi số kênh, khoảng 12M tham số, để xem capacity của CNN có phải nút thắt không.

## 3. Thay đổi code

### 3.1. Danh sách file

| File | Thay đổi |
| --- | --- |
| `models/glyph_encoders.py` (mới) | `GlyphCNN`, `ResBlockDown`, hàm đếm tham số |
| `models/unifont_module.py` | Thêm `projection in {'linear','cnn'}`. Với `cnn`, giữ glyph dạng `(V, 1, H, W)` thay vì flatten và tính embedding qua `self.encoder`. Thay nhánh `cnn` cũ: nhánh này đang dùng `Identity`, lặp theo batch và không chạy được. Giữ nguyên key `query_embed.linear.*` của nhánh linear để checkpoint cũ load được |
| `models/model.py` | Truyền `projection=getattr(args,'glyph_encoder','linear')`. Sửa `_generate_page`: `symbols.reshape(-1,16,16)` sẽ lỗi ở 128, phải dùng kích thước native của glyph |
| `research/glyph_resolution/initialization.py` | Tổng quát `PROJECTION`: mọi key tham số dưới `query_embed.` được phép khác giữa nguồn và đích, các key còn lại vẫn load strict. Reset theo seed bằng cách khởi tạo lại module encoder trong `fork_rng`. `projection_stats` hỗ trợ cả hai loại encoder |
| `research/glyph_resolution/align.py` (mới) | Giai đoạn căn chỉnh embedding (mục 4) |
| `train_vietnamese.py` | Thêm `--glyph-encoder {linear,cnn}`, `--glyph-align-checkpoint`, `--glyph-encoder-lr-mult` (mặc định 1.0, cố định cho mọi nhánh). Ghi encoder type, số tham số và hash alignment vào config/resume check |
| `research/glyph_resolution/run.py`, `supervise.py`, `report.py` | Arm được định nghĩa bằng cặp (glyph set, encoder). Report thêm cột encoder và các metric alignment |
| `tests/test_glyph_resolution.py` | Bổ sung các test ở mục 3.3 |

### 3.2. Hiệu năng

- Không chạy CNN cho mỗi vị trí ký tự trong batch. Dùng `uniq, inv = QR.unique(return_inverse=True)`, rồi `emb = encoder(glyphs[uniq])[inv]`. Mỗi step chỉ cần vài chục ảnh 128×128. GN đảm bảo kết quả giống hệt khi tính trên toàn bảng.
- Khi eval/inference: cache bảng embedding cho toàn alphabet một lần, xóa cache khi gọi `train()` hoặc khi trọng số thay đổi.
- Cho phép bật bf16 autocast và `channels_last` cho encoder. Ghi rõ nếu bật, và bật đồng nhất cho mọi nhánh CNN.
- Cấu hình training hiện giới hạn `--gpu-memory-gb 12`. Activation của stem 32×128×128 cho khoảng 60 ký tự duy nhất ước khoảng vài trăm MB, nên vẫn nằm trong giới hạn. Đo thực tế ở B0.

### 3.3. Test

1. Shape, backward và dtype cho cả hai encoder. `unique`-gather cho kết quả bằng full-table gather (sai số ≤ 1e-6).
2. Cùng seed cho ra cùng trọng số và cùng embedding. Khác seed cho ra khác.
3. Transfer từ checkpoint linear sang target CNN: mọi key ngoài `query_embed.` load strict. Chỉ key encoder được phép thiếu.
4. `align.py` trên fixture nhỏ đạt gate alignment.
5. `_generate_page` chạy được với glyph 16 và 128.
6. Số tham số encoder được ghi vào `projection_stats`.

## 4. Khởi tạo công bằng: căn chỉnh embedding (Stage 0)

Decoder của checkpoint nguồn đã học trên không gian embedding của lớp chiếu U16. Encoder khởi tạo ngẫu nhiên (cả CNN và Linear mới) sẽ phá tính tương thích này. Khi đó so sánh chủ yếu đo tốc độ hồi phục, không đo chất lượng biểu diễn glyph.

Mục tiêu: mọi nhánh bắt đầu fine-tune với embedding mà decoder pretrained "hiểu được", để so sánh đo khả năng *cải thiện*.

1. **Teacher:** bảng embedding của checkpoint nguồn, `T[c] = W_src · u16[c] + b_src` cho toàn alphabet, kể cả index 0 (padding, cho ra `b_src`). Đây là đúng thứ decoder đang dùng.
2. **Student:** encoder của từng nhánh (Linear hoặc CNN) nhận glyph của nhánh đó (U16 lặp lên 128, V128, …). Huấn luyện full-batch trên khoảng 208 ký tự với loss `MSE(e, T) + λ·(1 − cos(e, T))`, λ = 1. Dùng Adam lr 1e-3 với cosine decay và số step cố định (ví dụ 3000), cùng seed và quy trình cho mọi nhánh. Không augmentation trong ma trận chính.
3. **Gate G0:** mean cosine ≥ 0,99, sai số tương đối của norm ≤ 5% cho mọi ký tự, và nearest-neighbor trong bảng student trùng teacher cho 100% ký tự. Sau đó chạy dev proxy ngay tại step 0 của GAN: CER phải nằm trong ±2 điểm % so với checkpoint nguồn (đo lại nguồn với U16 + Linear gốc). Nhánh không đạt G0 thì không được đưa vào so sánh.
4. Lưu checkpoint alignment, hash, đường loss và bảng sai số theo ký tự.

Lưu ý khi diễn giải: căn về teacher U16 nghĩa là điểm xuất phát mang hình học embedding của U16. Lợi ích của 128×128/CNN chỉ có thể xuất hiện trong quá trình fine-tune: khi gradient đi qua encoder, các ký tự chia sẻ thành phần sẽ được cập nhật cùng nhau. Đây là cơ chế H1 cần kiểm chứng. Phương án khởi tạo khác (không dùng teacher) nằm ở giai đoạn C.

## 5. Ma trận thí nghiệm

Thiết kế 2×2, cộng một đối chứng mất chi tiết. Mọi glyph đưa lên canvas 128×128 bằng nearest-repeat như plan\_01, nên trong cùng một encoder, kiến trúc và số tham số giống hệt nhau.

| Nhánh | Glyph (artifact v4) | Encoder | Tham số encoder |
| --- | --- | --- | --- |
| L-U16 | U16 ×8 | Linear 16384→512 | 8,39M |
| L-V128 | V128 | Linear 16384→512 | 8,39M |
| C-U16 | U16 ×8 | GlyphCNN | ≈3,5M |
| C-V128 | V128 | GlyphCNN | ≈3,5M |
| C-V128→16 | V128→16 ×8 | GlyphCNN | ≈3,5M |

So sánh chính (khóa trước khi chạy xác nhận):

- **Tác động encoder:** C-V128 so với L-V128, và C-U16 so với L-U16.
- **Tác động resolution khi dùng CNN:** C-V128 so với C-U16.
- **Tương tác (H2):** (C-V128 − C-U16) so với (L-V128 − L-U16).
- **Chi tiết hay font/rasterization:** C-V128 so với C-V128→16.

Nhánh mở rộng nếu pilot cho thấy CNN có lợi: C-V32, C-V64 (kiểm tra bão hòa), và C-V128 native không repeat (chính là C-V128, vì 128 đã là canvas).

## 6. Protocol huấn luyện

Giữ nguyên toàn bộ protocol của plan\_01/report\_02: cùng checkpoint nguồn `runs/continuation_200k_v1/best.pth` (step 175500), batch 8, 15 support, sampler legacy, OCR supervisor frozen, loss/LR của nguồn. Giữ cách cô lập RNG `SHA256(seed, outer_step, phase)`, trace minibatch/support/prompt và `report` kiểm tra fairness trước lượt dài. Seed 742/743/744.

Điểm mới:

- Mọi nhánh nạp encoder từ checkpoint alignment của chính nó thay vì reset ngẫu nhiên.
- LR của encoder bằng LR của G (`lr-mult = 1.0`) cho mọi nhánh. Chỉ đổi nếu pilot cho thấy cần, và khi đổi thì đổi đồng nhất rồi chạy lại pilot.
- Không đổi độ phân giải ảnh handwriting đầu ra, sampler hay loss. Không trộn VietCompose.

## 7. Đánh giá

Dùng lại `research/glyph_resolution/evaluate.py` và `protocol.json` đã khóa. Metric chính là tỷ lệ lỗi thanh trên natural test và macro F1 ký tự có dấu. CER tổng là metric bảo vệ. Đi kèm accuracy dấu chồng, confusion theo hard pairs, nhóm tần suất và paired writer bootstrap. Tiếp tục dùng 144 isolated glyph prompts và 24 controlled tone sequences cho chẩn đoán.

Bổ sung riêng cho encoder (rẻ, không cần GAN):

1. **Hình học embedding:** cosine giữa các hard pairs (ắ/ẵ, ẩ/ẫ, ở/ỡ…) và margin nearest-neighbor, đo tại alignment, step 0 và cuối fine-tune.
2. **Probe thành phần:** trên embedding đã đóng băng, train linear probe dự đoán ba nhãn (nguyên âm gốc, dấu nguyên âm ă/â/ơ/ư/ê/ô, thanh điệu) theo kiểu leave-one-character-out. Accuracy trên ký tự bị giữ lại đo xem encoder có biểu diễn cấu trúc kết hợp không, tức là kiểm tra trực tiếp H1.

### 7.1. Benchmark tên riêng viết in hoa (bổ sung)

Panel hiện tại chỉ có 20 prompt, trong đó mới có 4 ký tự hoa dấu chồng đứng riêng. Plan bổ sung một panel chữ in hoa phủ đủ **67/67 ký tự hoa có dấu** trong alphabet, ưu tiên tên người và địa danh thật.

**Baseline đã đo** bằng `component_176500` với script [visualize\_uppercase\_names.py](../scripts/visualize_uppercase_names.py). Output nằm ở `runs/uppercase_names_vis_261117/` (panel 4 writer, biểu đồ lỗi theo ký tự, `summary.json` thống kê trên 30 writer val). Chấm bằng OCR supervisor nên chỉ là proxy. Các lỗi dưới đây đã được kiểm tra trực tiếp trên ảnh sinh:

| Nhóm lỗi | Ví dụ | Lỗi OCR proxy |
| --- | --- | --- |
| Nguyên âm có một dấu thanh bị thêm dấu mũ | BÉ→BẾ, ĐÈO→ĐÊO, TRẺ→TRẾ, VẼ→VẾ, VÕ/LÒ→Ô | È, É, Ó, Õ, Ẻ, Ẽ, Ỏ: 100% |
| Mất dấu trên Y | LÝ, KỲ, MỸ, Ỷ được vẽ thành Y trơn | Ý, Ỳ, Ỷ, Ỹ 100%; Ỵ 93% |
| Dấu trên I thành chấm | BÌNH, BỈM | Í, Ỉ 100%; Ì 72% |
| Mất dấu nặng | MẸ→ME | Ẹ 80% |
| Ư có dấu bị nhầm thanh | Ứ, Ữ→Ử | 100% |
| Dấu chồng khá tốt | Ễ, Ẫ, Ẩ, Ẳ, Ẵ | 0–15% |

Kết quả này cho thấy nút thắt không chỉ nằm ở dấu chồng. Nhóm "một dấu thanh trên nguyên âm hoa" và nhóm Y/I phải được theo dõi riêng khi so sánh các nhánh glyph 128/CNN.

**Bộ case đã visualize** (53 cụm, 104 từ, danh sách đầy đủ trong `CASES` của script):

- **Tên người:** NGUYỄN ĐÌNH CHIỂU, NGUYỄN THỊ DIỄM, ĐỖ THỊ LIỄU, NGUYỄN HỮU HIỂN, VÕ VĂN KIỆT, VŨ THỊ THỦY, ĐẶNG THÙY TRÂM, TRẦN HƯNG ĐẠO, LÝ THƯỜNG KIỆT, PHẠM HỒNG THÁI, LÊ LỢI, NGÔ QUYỀN, PHAN BỘI CHÂU, TÔ HIẾN THÀNH, NGUYỄN TẤN DŨNG, LÊ THỊ HẰNG, LÊ VĂN LỰC, Ỷ LAN, MỴ CHÂU, LỮ GIA, PHÙ ĐỔNG, HỒ THỊ HUYỀN, HỒ CHÍ MINH.
- **Địa danh/tên riêng:** ĐÀ NẴNG, QUẢNG NGÃI, THỪA THIÊN HUẾ, CỬU LONG, VĨNH LONG, KỲ ANH, MỸ THO, HỎA LÒ, CẨM PHẢ, MÓNG CÁI, PHÚ QUỐC, BẮC NINH, THỚI LAI, LĂNG CÔ, ĐÈO CẢ, TRƯỜNG SA, BÌNH THUẬN, BỈM SƠN, BA BỂ, THỌ XUÂN, PHỤNG HIỆP, ỨNG HÒA, SÔNG BÉ, TUỔI TRẺ.
- **Từ thường viết in hoa** (cho ký tự không có tên riêng tự nhiên): THẲNG, VẼ, DẪN, VỠ, MẸ, SỞ.

**Case bổ sung cho Ể, Ổ, Ẵ, Ỹ, Ẩ, Ỷ** (chưa visualize; cần chạy lại baseline sau khi thêm):

| Ký tự | Train count | Case bổ sung |
| --- | --- | --- |
| Ể | 158 | BIỂN ĐÔNG, TIỂU LA, KIỂM LÂM, THỂ DỤC THỂ THAO |
| Ổ | 162 | CỔ LOA, PHỔ YÊN, THỔ CHU, TỔ QUỐC |
| Ẵ | 50 | QUẢNG NAM ĐÀ NẴNG, NHẴN NHỤI, ẴM BỒNG, LẴNG NHẴNG |
| Ỹ | 13 | MỸ ĐÌNH, MỸ SƠN, LÊ THỊ MỸ DUYÊN, KỸ THUẬT |
| Ẩ | 177 | NGUYỄN THỊ CẨM TÚ, CẨM THỦY, CẨM GIÀNG, XUẤT NHẬP KHẨU, THẨM MỸ (có thêm Ỹ) |
| Ỷ | 25 | NGUYÊN PHI Ỷ LAN, Ỷ LA, KỶ NIỆM, THẾ KỶ, TỶ GIÁ, KỶ LUẬT |

Ẵ gần như chỉ xuất hiện trong tên riêng "Nẵng", nên phần còn lại dùng từ thường. Các cụm như KIỂM LÂM, TỔ QUỐC, KỸ THUẬT, KỶ NIỆM, TỶ GIÁ, XUẤT NHẬP KHẨU là chữ in hoa thường gặp trên biển hiệu và khẩu hiệu.

**Cách tích hợp:**

- Tạo panel riêng, bật bằng cờ `--uppercase-benchmark`, lưu vào thư mục con `uppercase/` và dùng chung 30 writer val với panel mở rộng. Không thêm prompt vào `FixedBenchmark` hiện có: làm vậy sẽ đổi `benchmark_references.json`, khiến các run đang dùng `--expanded-benchmark` báo lỗi khi resume và mất khả năng so sánh với run cũ.
- Metric chấm theo ký tự bằng Levenshtein alignment. Báo cáo riêng lỗi dấu và lỗi thân chữ (sau khi bỏ dấu). **Không tính nhầm hoa/thường là lỗi dấu**: Ố, Ợ, Ự, Ộ hiện có toàn bộ lỗi là đọc thành chữ thường. Thêm nhóm metric "một dấu thanh trên nguyên âm hoa", "Y/I có dấu" và "dấu chồng hoa".
- Panel chỉ dùng cho development/chẩn đoán, không dùng để chọn checkpoint của ma trận chính. `best.pth` vẫn theo quy tắc đã khóa ở plan\_01.

## 8. Lộ trình

| Giai đoạn | Công việc | Điều kiện hoàn thành |
| --- | --- | --- |
| A | Implement `GlyphCNN`, sửa `UnifontModule`, `model.py`, `initialization.py`, CLI, test | Test mục 3.3 qua; đo số tham số, peak memory và throughput |
| A1 | Panel tên riêng in hoa (mục 7.1): thêm case bổ sung, cờ `--uppercase-benchmark`, metric theo nhóm dấu; chạy lại baseline `component_176500` | Phủ 67/67 ký tự hoa có dấu; references cố định; bảng baseline theo nhóm |
| A2 | `align.py`, chạy alignment cho 5 nhánh | Đạt gate G0 (gồm CER step 0 ±2 điểm % so với nguồn) |
| B0 | Fairness pilot 5 nhánh × 12 steps | `report` xác nhận trace/reference/shared weights giống nhau |
| B1 | Pilot 5 nhánh × 1 seed × 1500 steps, dev mỗi 250 | Có đường học. Chốt ngân sách xác nhận bằng dev, không xem test |
| B2 | Xác nhận 5 nhánh × 3 seed | 15 runs cùng ngân sách và quy tắc chọn checkpoint |
| B3 | Natural test, evaluator độc lập, đánh giá người ẩn nhánh | Bảng metric, paired comparison, kết luận H1/H2 |
| C | Attention pooling, augmentation glyph (shift ±3 px, scale 0,95–1,05, dilate/erode nét), font thứ hai, encoder-only warmup không dùng teacher, GlyphCNN-L | Củng cố hoặc bác bỏ cơ chế |

Ước lượng GPU: chỉ chốt sau khi đo throughput thực ở B1. B2 = 15 × (thời gian/step đo ở B1) × ngân sách chốt; alignment dự kiến vài phút mỗi nhánh.

## 9. Diễn giải kết quả

| Quan sát | Kết luận phù hợp |
| --- | --- |
| C-V128 \> L-V128 và C-U16 \> L-U16 với mức tương tự | CNN có ích bất kể resolution (H1). Resolution không phải yếu tố chính |
| C-V128 \> C-U16, nhưng L-V128 ≈ L-U16 | Ủng hộ H2: chi tiết 128 chỉ khai thác được bằng encoder có bias không gian |
| C-V128 ≈ C-V128→16 | Lợi ích đến từ font/rasterization vector, không phải chi tiết |
| Lợi ích tập trung ở dấu chồng, hard pairs và ký tự hiếm; probe thành phần tăng | Phù hợp cơ chế chia sẻ thành phần |
| Embedding phân biệt tốt hơn nhưng lỗi sinh dấu không đổi | Nút thắt nằm sau encoder: decoder, OCR supervision, hoặc ảnh đầu ra cao 32 px không đủ chỗ cho dấu chồng |
| Mọi nhánh như nhau sau alignment | Embedding không phải nút thắt trong ngân sách fine-tune này. Cần pretraining dài hơn hoặc training từ đầu để kết luận rộng hơn |

## 10. Rủi ro

- **Ghi nhớ thay vì khái quát:** chỉ có khoảng 207 ảnh glyph cố định, nên CNN vẫn có thể học như bảng tra. Probe leave-one-out và augmentation ở giai đoạn C dùng để kiểm tra điều này.
- **Teacher U16 kéo theo hình học của U16:** đã nêu ở mục 4. Đối chứng là biến thể encoder-only warmup ở giai đoạn C.
- **Ảnh đầu ra thấp:** generator xuất ảnh cao 32 px. Dù glyph đầu vào rõ, dấu chồng ở đầu ra vẫn bị giới hạn bởi số pixel. Ghi lại như giới hạn, không đổi trong plan này.
- **Evaluator proxy:** OCR supervisor chỉ dùng cho dev. Kết luận cuối cần evaluator độc lập và đánh giá người như plan\_01.

## 11. Artifact lưu cho mỗi run

Ngoài danh sách ở plan\_01 mục 11: encoder type và config kiến trúc, số tham số encoder/G, checkpoint và hash alignment, sai số alignment theo ký tự, CER step 0, cosine hard pairs và kết quả probe tại các mốc, cài đặt autocast/channels\_last.

Mẫu bảng cuối:

| Nhánh | Seed | Encoder params | Align cos | CER@0 | CER | Lỗi thanh | Macro F1 có dấu | Acc dấu chồng | Probe thành phần | GPU time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L-U16 / L-V128 / C-U16 / C-V128 / C-V128→16 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
