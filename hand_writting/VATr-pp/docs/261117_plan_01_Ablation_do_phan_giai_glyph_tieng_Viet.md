# Plan: Ablation độ phân giải glyph cho sinh chữ viết tay tiếng Việt

- Ngày: 2026-11-17.
- Trạng thái: đã triển khai A/B0; đang pilot B1 trong giới hạn 6 giờ GPU. B2/B3/C chưa hoàn tất. Xem [báo cáo thực thi](261117_report_02_Thuc_thi_ablation_glyph_resolution.md).
- Pipeline mục tiêu: native VATr++ hiện tại.
- Mục tiêu: đo mức đóng góp của độ phân giải biểu diễn glyph vào lỗi sinh dấu tiếng Việt, đồng thời kiểm soát font, rasterization, số tham số và khởi tạo.

## 1. Giả thuyết và phạm vi kết luận

Giả thuyết: bitmap Unifont 16×16 có thể làm mất chi tiết hoặc giảm khoảng cách giữa thân chữ, dấu phụ nguyên âm và dấu thanh. Biểu diễn này khiến mô hình khó học các ký tự có dấu, đặc biệt các dấu chồng như ắ, ẵ, ẩ, ẫ, ễ.

Ba câu hỏi cần kiểm chứng:

1. Bitmap thấp có làm mất thông tin phân biệt dấu hoặc khiến những cặp khác dấu gần giống nhau hơn không?
2. Chi tiết bổ sung ở resolution cao có giúp mô hình sinh đúng dấu hơn không?
3. Nếu có cải thiện, nguyên nhân là chi tiết dấu, hay do đổi font, antialiasing, capacity hoặc tối ưu hóa?

Không đặt mục tiêu xác nhận giả thuyết bằng mọi giá. Dữ liệu ít cho ký tự hiếm, encoder glyph, OCR supervision và độ phân giải ảnh đầu ra cũng có thể là nguyên nhân.

Các glyph chạm nhau chưa chắc mất khả năng phân biệt. Nếu bitmap vẫn khác nhau, mô hình có thể học chúng như mã ký tự. Khi đó giả thuyết phù hợp hơn là resolution thấp gây khó cho việc học và chia sẻ cấu trúc hình dạng.

## 2. Hiện trạng và artifact

- `models/unifont_module.py` flatten glyph và dùng `Linear` trong nhánh projection tuyến tính; kích thước đầu vào phụ thuộc bitmap trong pickle.
- Thay resolution sẽ đổi kích thước lớp chiếu nếu dùng trực tiếp bitmap native.
- Đã có glyph DejaVu Sans vector render trực tiếp ở 32×32, 64×64, 128×128; các contact sheet hiện hiển thị bitmap đúng kích thước gốc.
- Script: `../../scripts/render_highres_glyphs.py`.
- Artifact: `../../artifacts/highres_glyphs/`.
- Artifact hiện tại có 228 ký tự ASCII và tiếng Việt, grayscale antialiasing; đây là dữ liệu visualize, chưa phải pickle sẵn dùng cho mô hình.
- Cần bổ sung bản vector 16×16 và kiểm tra phủ đầy đủ alphabet thực tế của mô hình, kể cả space/punctuation. Không lấy bộ 228 ký tự visualize làm giả định về toàn bộ alphabet huấn luyện.

So sánh Unifont 16×16 với DejaVu Sans 64×64 đơn thuần không xác định được tác động riêng của resolution vì đồng thời thay font và rasterization.

## 3. Giai đoạn A: Audit glyph trước huấn luyện

### 3.1. Bộ ký tự

- 144 nguyên âm: 12 dạng `a, ă, â, e, ê, i, o, ô, ơ, u, ư, y` × 6 thanh × 2 kiểu hoa/thường.
- Bổ sung Đ/đ và mọi ký tự trong alphabet thực tế.
- Chuẩn hóa Unicode NFC và lưu ánh xạ codepoint ↔ bitmap.

### 3.2. Phép kiểm tra

- Glyph khác codepoint nhưng bitmap giống hệt nhau; missing glyph/tofu; glyph rỗng ngoài những ký tự được phép rỗng như space.
- Dấu hoặc nét bị cắt ở biên.
- Khoảng cách và hiện tượng chạm giữa dấu thanh, dấu mũ/dấu trăng và thân chữ.
- Xếp hạng các cặp khác dấu theo khoảng cách ảnh trên hệ tọa độ phân tích thống nhất; ghi rõ phương pháp và chuẩn hóa, không so khoảng cách pixel thô giữa các resolution khác nhau.
- Xem thủ công các cặp gần nhất, ví dụ ă/ắ, ẳ/ẵ, ẩ/ẫ, ở/ỡ.

Connected components chỉ là diagnostic: có thành phần chạm nhau không đồng nghĩa glyph không nhận biết được. Khoảng cách ảnh cũng không thay thế kết quả generation.

### 3.3. Deliverable

- Contact sheet native cho từng resolution, thêm các panel cặp dễ nhầm.
- Bảng audit theo codepoint, font, resolution, rasterization.
- Danh sách cặp khó được cố định trước khi xem kết quả test.

## 4. Giai đoạn B: Ma trận ablation chính

Dùng cùng một font vector cho mọi nhánh V, trước mắt DejaVu Sans. Với từng nhánh, xuất đủ alphabet dưới cùng định dạng và quy ước foreground/background của pipeline thực tế.

| Nhánh | Nguồn glyph | Câu hỏi |
|---|---|---|
| U16 | Unifont gốc 16×16 | Baseline biểu diễn hiện tại |
| V16 | Vector render trực tiếp 16×16 | Đổi font có giúp không? |
| V32 | Cùng vector render trực tiếp 32×32 | Lợi ích khi tăng resolution |
| V64 | Cùng vector render trực tiếp 64×64 | Lợi ích của chi tiết cao hơn |
| V128 | Cùng vector render trực tiếp 128×128 | Có tiếp tục cải thiện hay bão hòa? |
| V128→16 | Render 128×128 rồi giảm về 16×16 | Loại bỏ chi tiết có làm mất lợi ích không? |

So sánh chính:

- V16 → V32 → V64 → V128: tác động resolution trong cùng font.
- V128 so với V128→16: chi tiết được giữ lại so với bị loại bỏ trong cùng nguồn glyph.
- U16 so với V16: ảnh hưởng của font và cách tạo glyph ở cùng resolution.
- V16 so với V128→16: ảnh hưởng của render native thấp so với render cao rồi downsample.

V128→16 là đối chứng mất chi tiết, không phải nhánh render cao nguyên bản. Cố định và ghi rõ bộ lọc downsample, thứ tự threshold và các tham số; không thay chúng theo kết quả validation.

## 5. Kiểm soát capacity và rasterization

### 5.1. Vấn đề lớp Linear native

Nếu flatten trực tiếp, số trọng số của Linear có output 512 thay đổi như sau, chưa tính bias:

| Resolution | Input dimensions | Số trọng số |
|---|---:|---:|
| 16×16 | 256 | 131.072 |
| 32×32 | 1.024 | 524.288 |
| 64×64 | 4.096 | 2.097.152 |
| 128×128 | 16.384 | 8.388.608 |

Thí nghiệm như vậy đo đồng thời resolution và capacity, chỉ phù hợp cho đánh giá cấu hình thực dụng bổ sung.

### 5.2. Thiết kế chính có cùng kiến trúc và số tham số

Đưa mọi bitmap vào lưới 128×128 bằng nearest-neighbor trước cùng một lớp chiếu:

- U16, V16, V128→16: lặp pixel ×8.
- V32: lặp pixel ×4.
- V64: lặp pixel ×2.
- V128: giữ nguyên.

Tất cả có cùng kích thước input và số tham số trainable. Lặp pixel không tạo thông tin mới. Các nhánh vẫn khác số chiều thông tin độc lập; không diễn giải đây là phép kiểm soát hoàn hảo mọi khía cạnh tối ưu hóa.

Đây là bước chuẩn hóa đầu vào của thí nghiệm; contact sheet để xem glyph vẫn giữ native resolution. Ghi lại chi phí bộ nhớ và thời gian vì lớp chiếu chung có khoảng 8,39 triệu trọng số.

Kiểm tra thang giá trị input, quy ước ink/background và norm embedding khởi tạo. Chốt cùng quy tắc chuẩn hóa/khởi tạo cho mọi nhánh, không tinh chỉnh riêng sau khi xem test.

### 5.3. Quy tắc render

- Giữ cùng font, độ đậm, baseline và tỷ lệ glyph/canvas giữa các nhánh V.
- Dùng quy tắc font size/padding tỷ lệ nhất quán; ghi rõ sai số làm tròn do pixel grid.
- Không tự kéo giãn hoặc fit riêng từng ký tự làm mất tương quan kích thước giữa chữ thường, chữ hoa và dấu.
- Ma trận chính dùng bitmap nhị phân với cùng ngưỡng; kiểm tra lại toàn bộ glyph sau threshold.
- Ablation phụ: grayscale ở V16 và resolution triển vọng nhất.
- Nếu chọn grayscale cho ma trận chính, phải giới hạn kết luận chuỗi V trong chế độ grayscale; U16 và V16 vẫn có khác biệt rasterization.

## 6. Protocol huấn luyện

Giữ pipeline native VATr++; không đồng thời thêm VietCompose, đổi sampler, loss hoặc độ phân giải ảnh handwriting đầu ra.

Các yếu tố cố định:

- Train/dev/test, dữ liệu thật và mọi nguồn text/corpus.
- Thứ tự minibatch, prompt, style support và noise theo từng seed, khi pipeline cho phép.
- Optimizer, batch size, learning-rate schedule và số update.
- Loss và trọng số loss; OCR supervisor và các quyền truy cập dữ liệu.
- Tập tham số được train/freeze và lịch unfreeze.
- Tần suất đánh giá và quy tắc chọn checkpoint bằng development.
- Ít nhất 3 seed xác nhận; không dùng test để chọn resolution hoặc hyperparameter.

### 6.1. Khởi tạo công bằng

1. Nạp cùng checkpoint VATr++ cho những thành phần dùng chung.
2. Khởi tạo lại lớp chiếu glyph cho mọi nhánh, kể cả U16, cùng seed tương ứng.
3. Nếu cần giai đoạn thích nghi lớp chiếu, áp dụng cùng lịch và ngân sách cho mọi nhánh.
4. Fine-tune cùng tập tham số và ngân sách update.

Không cho U16 giữ lớp chiếu pretrained trong khi các nhánh khác phải học lớp chiếu mới. Có thể báo cáo checkpoint nguyên trạng như reference ngoài ma trận; không dùng reference này làm đối chứng duy nhất để suy luận nhân quả.

Protocol continuation đo khả năng cải thiện từ checkpoint hiện có. Muốn kết luận rộng hơn về representation cần xác nhận bằng training từ đầu hoặc pretraining có kiểm soát. Thay glyph chỉ tại inference chủ yếu đo distribution shift.

### 6.2. Ngân sách và checkpoint

- Pilot dùng cùng số update để đánh giá tính khả thi, norm embedding, loss và đường validation.
- Sau pilot, chốt ngân sách xác nhận dựa trên đường học development; không giả định 1.000 update đủ hội tụ.
- Báo cáo checkpoint cuối cùng ở ngân sách cố định và checkpoint chọn theo cùng quy tắc development.
- Lưu lịch sử đường học để phân biệt nhánh học chậm với nhánh không có lợi ích.

## 7. Bộ đánh giá và metric

### 7.1. Các tập đánh giá

- Natural test: từ/câu thực tế; writer tách khỏi train khi có bằng chứng dữ liệu cho phép. Namespace khác nhau không tự chứng minh writer vật lý khác nhau.
- Diagnostic prompts cố định: a à á ả ã ạ; ă ằ ắ ẳ ẵ ặ; các nguyên âm khác, cả hoa/thường. Dùng cùng support và writer cho các nhánh.
- Nhóm theo tần suất train: phổ biến/trung bình/hiếm, với ngưỡng chốt từ train.
- Nhóm theo cấu trúc: không dấu, một dấu, dấu chồng; thêm nhóm dễ nhầm từ audit.

Prompt ký tự hoặc chuỗi kiểm soát có thể dùng để chẩn đoán. Nếu tạo minimal pair dạng từ, cần kiểm tra tính hợp lệ tiếng Việt; không gọi mọi phép thay thanh là từ tự nhiên.

### 7.2. Metric

| Metric | Mục đích |
|---|---|
| CER toàn bộ | Chất lượng nội dung tổng thể |
| CER sau bỏ dấu | Thân chữ có cải thiện hoặc suy giảm không? |
| Lỗi thanh điệu | Mất/thừa/nhầm sắc, huyền, hỏi, ngã, nặng |
| Lỗi dạng nguyên âm | Nhầm a/ă/â, o/ô/ơ, u/ư |
| Macro F1 ký tự có dấu | Tránh ký tự phổ biến lấn át ký tự hiếm |
| Accuracy nhóm dấu chồng | Kiểm tra cơ chế giả thuyết |
| Confusion matrix | Xem các cặp khác dấu cụ thể |
| Chất lượng/style | Kiểm tra cải thiện nội dung có đánh đổi nét viết không |

Định nghĩa chính xác phép bỏ dấu, đặc biệt xử lý Đ/đ; dùng một quy tắc cho mọi nhánh. Alignment và metric thành phần phải tính insertion/deletion, không chỉ chấm thanh khi thân chữ đã đúng. Báo cáo mẫu số và số lượng mẫu/glyph của từng nhóm.

Chọn metric chính trước khi chạy xác nhận: tỷ lệ lỗi thanh trên tập natural test và macro F1 ký tự có dấu; CER tổng thể là metric bảo vệ. Diagnostic prompts dùng để giải thích cơ chế.

### 7.3. Evaluator và thống kê

- Ưu tiên OCR đánh giá độc lập với OCR dùng trong loss.
- Kiểm tra độ tin cậy OCR trên handwriting thật, đặc biệt nhóm hiếm/dấu chồng.
- Đánh giá người trên tập cố định, ẩn tên nhánh, trộn thứ tự, dùng cùng mẫu giữa các nhánh. Tách chép lại nội dung và đánh giá style/độ tự nhiên.
- Báo cáo mean và độ lệch chuẩn giữa các seed, cùng kết quả từng seed.
- Tính khoảng tin cậy của chênh lệch bằng paired bootstrap theo writer, giữ liên kết các mẫu chung. Biến thiên seed cần được báo cáo riêng hoặc đưa vào thiết kế bootstrap phân cấp rõ ràng.
- Với writer không xác định hoặc nhóm quá ít writer, công bố hạn chế; không bootstrap mỗi glyph như các quan sát độc lập.
- Xác định trước so sánh chính; nếu kiểm định nhiều cặp, ghi rõ cách xử lý multiple comparisons.

## 8. Giai đoạn C: Kiểm tra cơ chế dấu bị dính

Sau ma trận chính, thêm:

1. V16 sửa khoảng cách dấu: dịch dấu thanh khỏi dấu mũ/dấu trăng trong cùng canvas, tránh cắt hoặc làm mất nét.
2. V64 hoặc V128 giảm khoảng cách dấu: làm các thành phần gần nhau hơn trong khi giữ các yếu tố khác ổn định nhất có thể.

Các bản sửa phải được kiểm tra thủ công để không đổi ký tự. Lưu phép biến đổi và bitmap trước/sau. Nếu không tách được dấu đáng tin cậy, không coi phép can thiệp là đối chứng sạch.

V16 tách dấu tốt hơn và bản cao ép dấu kém đi sẽ hỗ trợ cơ chế khoảng cách giữa dấu. Chỉ thấy resolution cao thắng chưa đủ chứng minh cơ chế này.

Ablation phụ khác:

- Binary so với grayscale tại V16 và resolution tốt nhất.
- Xác nhận với một font vector thứ hai để đánh giá kết quả có phụ thuộc DejaVu Sans không.
- Native-size Linear để đo trade-off chất lượng/chi phí trong cấu hình triển khai, báo cáo rõ số tham số thay đổi.

## 9. Lộ trình thực hiện

| Giai đoạn | Công việc | Điều kiện hoàn thành |
|---|---|---|
| A | Render đủ alphabet, thêm V16 và bản binary; audit glyph | Không missing/tofu/cắt nét ngoài dự kiến; có manifest và panel audit |
| B0 | Tạo ma trận 6 nhánh, loader và checkpoint initialization chung | Xác nhận input shape, số tham số, scaling và cùng dữ liệu |
| B1 | Pilot 6 nhánh × 1 seed | Pipeline chạy ổn, có đường học và quyết định ngân sách bằng dev |
| B2 | Xác nhận 6 nhánh × 3 seed | 18 runs có ngân sách và quy tắc chọn checkpoint thống nhất |
| B3 | Đánh giá test theo protocol đã khóa | Bảng metric, paired comparison, confusion và đánh giá người |
| C | Can thiệp khoảng cách dấu, grayscale, font thứ hai | Củng cố hoặc bác bỏ giải thích cơ chế |

Nếu seed pilot được tính vào 18 runs xác nhận thì phải dùng đúng protocol đã chốt và không chọn seed theo kết quả; nếu protocol thay đổi, chạy lại. Chưa ước lượng thời gian GPU trước khi đo throughput của pilot.

## 10. Tiêu chí diễn giải kết quả

| Quan sát | Kết luận phù hợp |
|---|---|
| V16 hơn U16; V32–128 không hơn V16 | Font/rasterization có thể quan trọng hơn resolution |
| V32–128 hơn V16; giảm về 16 làm mất lợi ích | Ủng hộ vai trò của chi tiết glyph |
| Lợi ích tập trung ở dấu chồng và các cặp khó từ audit | Phù hợp với cơ chế giả thuyết |
| Chỉ Linear native lớn hơn cải thiện | Chưa tách được ảnh hưởng capacity |
| V32/V64 tốt như V128 | Có dấu hiệu bão hòa; ưu tiên cấu hình nhỏ hơn nếu CI và chi phí phù hợp |
| Resolution cao không giúp | Chưa có bằng chứng ủng hộ trong protocol; xem thêm encoder, dữ liệu và giới hạn đầu ra |
| Bitmap phân biệt tốt nhưng lỗi sinh dấu không đổi | Nút thắt có thể nằm sau biểu diễn glyph |

Bằng chứng mạnh: cùng font/kiến trúc, resolution cao giảm lỗi dấu qua nhiều seed; loại bỏ chi tiết làm mất lợi ích; can thiệp khoảng cách dấu tạo hiệu ứng đúng chiều. Kết luận nên là resolution glyph đóng góp vào lỗi dấu, không khẳng định là nguyên nhân duy nhất.

## 11. Artifact và khả năng tái lập

Lưu cho mỗi nhánh/run:

- Run ID, seed, commit, config, checkpoint nguồn và hash.
- Font nguồn/hash, phiên bản thư viện render, quy tắc font size/baseline/padding.
- Alphabet/codepoint order, normalization, bitmap hash, antialiasing/threshold/downsample.
- Data split, sampler, support/prompt manifest, OCR supervisor/evaluator và quyền truy cập dữ liệu.
- Số tham số trainable/tổng, input/embedding statistics, throughput, GPU memory và tổng update.
- Checkpoint selection, training curves, predictions theo sample ID, metric theo nhóm, panel và human annotations.

Mẫu bảng báo cáo cuối:

| Nhánh | Seed | CER | CER bỏ dấu | Lỗi thanh | Lỗi dạng nguyên âm | Macro F1 có dấu | Accuracy dấu chồng | Trainable params | GPU time |
|---|---|---|---|---|---|---|---|---|---|
| U16/V16/V32/V64/V128/V128→16 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

## 12. Tài liệu tham chiếu

- [Handwritten Text Generation From Visual Archetypes, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Pippi_Handwritten_Text_Generation_From_Visual_Archetypes_CVPR_2023_paper.html): cơ sở biểu diễn nội dung bằng glyph archetype.
- [VATr++: Choose Your Words Wisely for Handwritten Text Generation](https://arxiv.org/abs/2402.10798).
- [Long-tail README](../research/longtail/README.md): metric thành phần, protocol và các giới hạn của evaluator hiện có.
- [VietCompose README](../research/vietcompose/README.md): prototype khác kiến trúc, không trộn vào ablation resolution chính.
