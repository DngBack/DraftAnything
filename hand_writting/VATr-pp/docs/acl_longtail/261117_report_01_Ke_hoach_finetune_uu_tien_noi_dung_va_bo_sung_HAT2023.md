# Kế hoạch fine-tune ưu tiên nội dung và bổ sung HAT2023

Ngày lập: 17/11/2026.

Trạng thái: **đã triển khai, gộp dữ liệu, kiểm thử và hoàn thành pilot A/B 1.000 steps mỗi nhánh ngày 17/11/2026**. Nhánh thêm HAT chưa đạt gate cải thiện nên không chạy dài. Kết quả thực tế ở mục 9; các số dự kiến trong phần kế hoạch không thay thế kết quả đo.

## 1. Mục tiêu và phạm vi

Ưu tiên sinh đúng nội dung tiếng Việt, đặc biệt chữ hoa có dấu, dấu kép và ký tự hiếm. Chưa tối ưu khả năng bám phong cách người viết trong giai đoạn này.

Giữ kiến trúc native VATr++, OCR frozen và lịch huấn luyện chính. Tắt writer loss, đóng băng bộ nhận diện người viết W, bổ sung ảnh HAT2023 vào nguồn ảnh thật cho GAN. Không loại bỏ encoder phong cách hay đầu vào ảnh mẫu của Generator.

## 2. Đánh giá phương án tắt writer

Phương án phù hợp với mục tiêu ưu tiên nội dung. Trainer tiếng Việt hiện dùng `writer_weight`, không dùng trực tiếp cờ `no_writer_loss` của pipeline legacy. Chỉ đặt hệ số bằng 0 chưa đủ để ngừng mọi cập nhật của W.

Yêu cầu triển khai:

- Bỏ tính writer loss trên ảnh sinh và ảnh thật khi chế độ tắt writer được bật.
- Đặt W ở `eval()`, mọi parameter có `requires_grad=False`.
- Không gọi optimizer W; không để vòng lặp bật lại W ở pha `D_W`.
- Có thể giữ state W trong checkpoint để tương thích và truy xuất nguồn gốc, nhưng W không tham gia học.
- Ghi rõ chế độ này trong cấu hình và metadata checkpoint.

| Thành phần | Trong training mới |
|---|---|
| Generator G, gồm encoder phong cách | Tiếp tục cập nhật |
| Discriminator D | Tiếp tục cập nhật |
| OCR | Đóng băng trọng số, truyền gradient về G |
| Bộ nhận diện người viết W | Đóng băng, không tính loss và không cập nhật optimizer |
| Bitmap glyph Unifont | Dữ liệu cố định |

Giữ số lần cập nhật của lịch bốn pha:

| Pha | Loss và cập nhật sau thay đổi |
|---|---|
| `G_OCR` | Cập nhật G bằng adversarial loss + OCR CTC loss |
| `D_OCR` | Cập nhật D bằng hinge loss; OCR giữ nguyên |
| `G_W` | Cập nhật G chỉ bằng adversarial loss |
| `D_W` | Cập nhật D bằng hinge loss; bỏ cập nhật W |

Một outer step vẫn có hai lần cập nhật G và hai lần cập nhật D. Tên pha có thể giữ để đối chiếu lịch cũ, nhưng log phải thể hiện writer đã tắt.

## 3. Bổ sung ảnh HAT2023 vào training chính

Hiện HAT đã tham gia OCR warmup và kho transcript, nhưng ảnh HAT chưa thuộc nguồn ảnh thật cho D trong các run chính. Loader hiện cấm HAT trong chế độ style vì ID HAT là ID giả theo từng ảnh, không phải nhóm người viết đáng tin cậy.

### 3.1. Manifest và split

- Tạo manifest phiên bản mới, giữ nguyên manifest và artifact cũ.
- Gộp tập train VNOnDB/ViHTGen với phần HAT đã lọc; không lấy validation/test vào train.
- Giữ nguyên charset 207 ký tự và glyph để tương thích checkpoint nguồn, nếu audit không phát hiện nhu cầu thay đổi.
- Kiểm tra lại trùng ảnh giữa các split, nhãn Unicode NFC, hình học CTC và mẫu bị cách ly do nhãn mâu thuẫn.
- Ghi fingerprint và số lượng theo nguồn. Tổng ứng viên trước audit bổ sung là 97.734 + 102.533 = 200.267 ảnh; chưa coi đây là số chốt sau gộp.

### 3.2. Tách nguồn ảnh thật và ảnh mẫu phong cách

- Ảnh thật cho D lấy từ VNOnDB, ViHTGen và HAT; dùng cùng quy trình chuẩn hóa chiều cao/chiều rộng đang áp dụng cho GAN.
- Ảnh mẫu phong cách tiếp tục lấy từ các nhóm người viết thật VNOnDB/ViHTGen, mỗi mẫu 15 ảnh.
- Cho phép lấy ảnh mẫu có lặp để đủ 15 ảnh. Với nhóm có nhiều ảnh, ưu tiên ảnh khác target/khác transcript; nếu ít hơn 15 ứng viên thì lấy mẫu có hoàn lại.
- Bổ sung theo yêu cầu ngày 17/11: với HAT chỉ có một ảnh cho mỗi ID giả, cho phép lặp chính ảnh HAT đó 15 lần (`self-repeat`). Đây là self-reference từ một ảnh, không phải 15 ảnh độc lập và không chứng minh cùng người viết giữa các ID HAT. Transcript sinh vẫn được lấy từ corpus như pipeline hiện tại; không thêm loss tái tạo ảnh đích.
- Giữ tùy chọn `real-writer` để lấy support từ nhóm người viết thật nếu cần đối chứng sau này. Pilot đầu dùng `self-repeat` cho HAT; nhóm VNOnDB/ViHTGen tiếp tục dùng support cùng người viết, cho phép lặp.
- Không chuyển ID từng ảnh HAT thành writer class. Ngoại lệ dùng target làm support chỉ áp dụng cho HAT trong chế độ `self-repeat`; không đưa ảnh validation/test vào support train.
- Tách cấu hình tỷ lệ lấy ảnh HAT khỏi `hat_fraction`, vốn đang điều khiển tỷ lệ lấy transcript HAT.
- Trong pilot đầu, giữ sampler transcript hiện tại; ghi rõ phân phối lấy ảnh theo nguồn và tránh để HAT áp đảo chỉ vì số lượng ảnh.

### 3.3. Giới hạn của thay đổi

D hiện không nhận text. Bổ sung HAT giúp D nhìn thấy thêm hình dạng chữ hiếm, còn liên kết text yêu cầu với ảnh sinh vẫn chủ yếu do OCR giám sát. Đây không phải supervised reconstruction giữa ảnh HAT và ảnh sinh, không bảo đảm tự khắc phục mọi lỗi dấu.

Không bổ sung pixel loss, feature matching hoặc self-reconstruction trong thí nghiệm đầu để giữ phạm vi thay đổi đã thống nhất.

## 4. Thống kê ký tự trước và sau gộp

Hoàn thành báo cáo coverage trước khi chạy pilot. Xuất CSV đầy đủ cho 207 ký tự và Markdown tập trung vào nhóm hiếm/lỗi nhiều.

Mỗi ký tự cần có:

- Ký tự, codepoint, hoa/thường và nhóm dấu phụ/thanh điệu.
- Số lần xuất hiện trong nhãn và số ảnh chứa ký tự, đếm riêng hai đại lượng.
- Số transcript khác nhau và số ảnh có nhãn đúng một ký tự.
- Số mẫu train cũ, số mẫu HAT bổ sung, tổng sau gộp và mức tăng tuyệt đối.
- Đánh dấu nhóm từ 0 mẫu thành có mẫu, nhóm dưới 20 và dưới 100 mẫu; không tính tỷ lệ tăng hữu hạn khi số cũ bằng 0.
- Đối chiếu báo cáo lỗi đã có, ưu tiên `Ễ`, `Ỡ`, `Ắ`, `Ự`, nhóm hoa có dấu, dấu kép và các chữ thường hiếm như `ẵ`, `ỡ`, `ễ`.

Số liệu tham khảo từ audit có sẵn; đây chưa phải kết quả gộp mới:

| Ký tự | Ảnh train cũ chứa chữ | Ảnh HAT chứa chữ | Tổng dự kiến |
|---|---:|---:|---:|
| Ễ | 0 | 100 | 100 |
| Ỡ | 0 | 103 | 103 |
| Ẵ | 0 | 50 | 50 |
| Ê | 0 | 961 | 961 |
| ẵ | 14 | 51 | 65 |
| ỡ | 57 | 175 | 232 |
| ễ | 166 | 188 | 354 |

HAT trong audit chưa có ảnh đứng riêng `Ễ`, `Ỡ`, `Ẵ`. Vì vậy cần báo cáo riêng độ phủ ký tự trong từ và ký tự đơn, không coi hai dạng giám sát là tương đương. Chưa có số chốt cho toàn bộ nhóm ưu tiên cho đến khi chạy audit mới.

Nguồn: [audit ngữ cảnh](character_context_audit.json), [báo cáo dữ liệu](../../DATA_REPORT_VI.md).

## 5. Checkpoint khởi tạo và tương thích

- Đề xuất khởi tạo từ `component_176500.pth`, không mặc định lấy checkpoint cuối 250k vì báo cáo hiện có không cho thấy cải thiện so với nguồn.
- Tạo thư mục run mới; giữ nguyên checkpoint cha.
- Giữ charset và layout của checkpoint nguồn.
- Bổ sung đường chuyển checkpoint sang manifest mới một cách tường minh: `resume` hiện kiểm tra manifest hash nên không dùng nguyên trạng và không âm thầm bỏ kiểm tra.
- Ghi checkpoint cha, manifest cũ/mới, số bước nguồn/số bước fine-tune và chính sách khôi phục optimizer/RNG.
- Chọn một chính sách optimizer G/D nhất quán cho cả hai nhánh pilot; không nạp hoặc chạy optimizer W trong chế độ writer frozen.
- OCR tiếp tục frozen. Validation mới từ HAT, nếu bổ sung sau này, phải ghi rõ lịch sử OCR đã từng thấy HAT trong warmup; không gọi đó là đánh giá độc lập hoàn toàn.

Nguồn chọn checkpoint: [tổng hợp sau 250k](261115_report_01_Tong_hop_ket_qua_sau_250k.md).

## 6. Kiểm tra trước khi chạy pilot

- Chạy batch thử có cả nguồn cũ và HAT; kiểm tra kích thước, nhãn, support và giới hạn bộ nhớ.
- Xác nhận G và D có cập nhật trọng số theo đúng pha.
- Xác nhận toàn bộ state W và OCR giữ nguyên; W không có gradient hoặc bước optimizer.
- Xác nhận OCR CTC loss vẫn truyền gradient về G.
- Xác nhận lịch cập nhật G/D không đổi so với bảng bốn pha.
- Kiểm tra loader không lấy validation/test làm train hoặc ảnh mẫu; HAT self-repeat chỉ lặp đúng ảnh trong train, và tùy chọn real-writer không chứa target HAT.
- Kiểm tra checkpoint mới lưu/nạp được với chế độ writer frozen và provenance dữ liệu mới.

## 7. Pilot và tiêu chí đánh giá

Chạy hai nhánh từ cùng checkpoint, cùng seed, cùng ngân sách khoảng 1.000–3.000 outer steps:

| Nhánh | Writer | Nguồn ảnh thật GAN |
|---|---|---|
| A | Tắt và frozen | Train cũ VNOnDB/ViHTGen |
| B | Tắt và frozen | Train cũ + HAT |

Giữ các cấu hình còn lại giống nhau để đo đóng góp của ảnh HAT. Đối chiếu thêm checkpoint nguồn tại bước 0 để phát hiện suy giảm sau khi tắt writer.

Đánh giá CER, exact match và lỗi theo ký tự; tách chữ đơn/chữ trong từ, hoa/thường, lỗi thân chữ/dấu phụ/thanh điệu. Giữ panel chữ phổ biến để đo suy giảm, không chỉ tối ưu nhóm hiếm.

OCR supervisor chỉ là proxy; kiểm tra ảnh trực tiếp và dùng OCR độc lập nếu có. Giữ validation/test hiện có tách khỏi train; test dành cho đánh giá cuối, không chọn checkpoint bằng test.

Chỉ tiếp tục fine-tune dài khi nhánh B cho thấy cải thiện nội dung trên validation và không suy giảm đáng kể nhóm phổ biến. Chốt tiêu chí chọn checkpoint trước khi chạy pilot; chưa ấn định số bước dài hạn trong kế hoạch này.

## 8. Thứ tự triển khai và đầu ra

1. Triển khai chế độ writer frozen và kiểm tra cập nhật theo pha.
2. Tách nguồn ảnh thật/support, xây manifest gộp phiên bản mới và sampler theo nguồn.
3. Chạy audit, xuất CSV và báo cáo coverage trước/sau, tập trung nhóm hiếm và lỗi nhiều.
4. Bổ sung đường khởi tạo từ checkpoint cũ sang manifest mới; kiểm tra lưu/nạp.
5. Chạy smoke và pilot A/B; xuất bảng chỉ số và panel ảnh so sánh.
6. Dựa trên kết quả pilot để chọn cấu hình và ngân sách fine-tune dài.

Đầu ra cần bàn giao: mã thay đổi trainer/loader, manifest và fingerprint mới, báo cáo coverage + CSV, cấu hình tái lập, kết quả pilot và checkpoint có metadata nguồn đầy đủ.


## 9. Kết quả thực hiện ngày 17/11/2026

### 9.1. Quy tắc support đã chốt

Người dùng đã xác nhận: **lặp chính ảnh HAT 15 lần**. Đã triển khai `--hat-support self-repeat`. Không gán các ID giả HAT vào nhãn phân loại writer; mẫu HAT trả nhãn sentinel -1 và chỉ hợp lệ trong training GAN khi `--freeze-writer` được bật. Với người viết thật, loader vẫn ưu tiên ảnh khác target/khác transcript và lấy có hoàn lại khi thiếu 15 ảnh.

### 9.2. Dữ liệu đã gộp và audit thực tế

Đã tạo [manifest phiên bản 2](../../files/vietnamese_content_v1/manifest.json). Đây là phép gộp logic theo index vào cùng HDF5 nguồn, không nhân bản ảnh hay ghi đè manifest cũ. `train` gốc tiếp tục giữ vai trò nguồn support và corpus VNOnDB/ViHTGen; `gan_train` là union mới dùng khi bật `--include-hat-real`.

| Split | Số ảnh |
|---|---:|
| Train cũ VNOnDB/ViHTGen | 97.734 |
| HAT bổ sung vào nguồn ảnh thật GAN | 102.533 |
| GAN train sau gộp | 200.267 |
| Validation giữ nguyên | 11.786 |
| Test giữ nguyên | 27.256 |

Có 265 người viết thật cho support; charset giữ nguyên 207 ký tự. **187 ký tự có thêm ảnh**, trong đó **44 ký tự từ không có ảnh thật GAN thành có ảnh**. Đây là ảnh mới cho nhánh GAN; OCR warmup đã học HAT trước đó.

Trong nhóm mới có ảnh, 43 ký tự là chữ hoa và một chữ thường là `ỵ`. Số ký tự có dưới 20 ảnh giảm từ **69 xuống 5**, dưới 100 ảnh giảm từ **87 xuống 24**. Năm ký tự còn dưới 20 ảnh là `%`, `/`, `:`, `=`, `Ỹ`; riêng `Ỹ` có 13 ảnh. Đây là thống kê số ảnh chứa ký tự, không nhân lên theo số lần lặp support.

44 ký tự mới có ảnh thật GAN:

```text
ZÃÈÉÊÌÒÕÙÝŨẠẨẪẮẰẲẴẶẸẺẼẾỄỈỊỎỔỖỘỚỜỠỢỤỨỪỮỰỲỴỵỶỸ
```

Đã đọc lại toàn bộ ảnh/nhãn để kiểm tra hình học CTC, ảnh phẳng, Unicode, trùng pixel chính xác và nhãn mâu thuẫn. Các ảnh giữ lại không trùng pixel giữa train/HAT/validation/test, không có nhóm nhãn mâu thuẫn được giữ lại; người viết train/validation của nguồn thật không giao nhau. SHA-256 hai HDF5 khớp fingerprint lịch sử. Kiểm tra này không chứng minh hết ảnh gần trùng hoặc độc lập danh tính thực với test.

| Ký tự ưu tiên | Ảnh cũ chứa chữ | Ảnh bổ sung | Tổng sau gộp | Ảnh HAT nhãn một ký tự |
|---|---:|---:|---:|---:|
| Ễ | 0 | 100 | 100 | 0 |
| Ỡ | 0 | 103 | 103 | 0 |
| Ắ | 0 | 334 | 334 | 0 |
| Ự | 0 | 115 | 115 | 0 |
| Ỹ | 0 | 13 | 13 | 0 |
| ỵ | 0 | 66 | 66 | 0 |
| Ẵ | 0 | 50 | 50 | 0 |
| Ẫ | 0 | 101 | 101 | 0 |
| Ê | 0 | 961 | 961 | 4 |
| ẵ | 14 | 51 | 65 | 0 |
| ỡ | 57 | 175 | 232 | 1 |
| ễ | 166 | 188 | 354 | 0 |

Đặc biệt `Ễ`, `Ỡ`, `Ắ`, `Ự`, `Ỹ` đã có thêm ảnh trong từ nhưng vẫn chưa có ảnh HAT nhãn một ký tự tương ứng. Không diễn giải tăng coverage trong từ thành đã giải quyết lỗi chữ đơn. Bảng trên đếm **ảnh chứa ký tự**, không phải số lần xuất hiện ký tự.

Artifact đầy đủ: [CSV coverage 207 ký tự](content_finetune_261117_assets/character_coverage.csv), [audit và counts](content_finetune_261117_assets/coverage_audit.json).

Giới hạn exposure của pilot: với batch 8 × 1.000 steps, HAT image mass 0,35 và lấy đều trong HAT, số lượt rút ảnh HAT chứa `Ễ` kỳ vọng khoảng 2,73; `Ỡ` 2,81; `Ắ` 9,12; `Ự` 3,14; `Ỹ` 0,36. Đây là kỳ vọng theo sampler, không phải số quan sát. Hai pha D dùng lại batch thật, và việc lặp support 15 lần không tạo 15 ảnh độc lập. Pilot ngắn có thể chưa đủ exposure cho nhóm cực hiếm; kết quả không đủ để kết luận HAT nói chung không hữu ích.

### 9.3. Thay đổi mã đã triển khai

- `data/vietnamese.py`: nguồn GAN `gan_train`, HAT support self-repeat hoặc real-writer, giữ riêng pool người viết thật, sampler kiểm soát HAT image mass.
- `train_vietnamese.py`: cờ writer frozen, bỏ writer loss/optimizer, giữ lịch cập nhật G/D, strict fine-tune từ checkpoint cha sang manifest con đã audit, kiểm tra cấu hình khi resume và hash frozen state.
- `scripts/prepare_content_finetune.py`: audit nguồn, tạo manifest mới và coverage CSV/JSON.
- `scripts/run_content_finetune.py`: launcher pilot A/B, lưu lệnh chạy, code snapshot và trạng thái.
- `scripts/report_content_finetune.py`: tổng hợp benchmark, lỗi theo ký tự và thành phần, đánh giá gate đã khai báo.

### 9.4. Kiểm tra thực thi

Smoke 2 outer steps đã hoàn thành trên GPU, batch 2/support 15, có ảnh HAT thật (1/2 ảnh trong batch đầu, 2/2 ở batch sau). Kết quả kiểm chứng:

- Mỗi step: G cập nhật 2 lần, D cập nhật 2 lần, W/OCR cập nhật 0 lần.
- Optimizer chỉ có G/D.
- Hash toàn bộ state, gồm cả buffer, của W và OCR trước/sau giống nhau; không có gradient parameter cho hai mạng frozen.
- OCR CTC loss có gradient, gradient ảnh qua OCR khác 0; G/D có thay đổi state.
- Checkpoint mới lưu thành công và resume thêm một step tới local step 3 thành công với cấu hình frozen/HAT như cũ.

Bằng chứng: [smoke verification](content_finetune_261117_assets/smoke_update_verification.json), [resume verification](content_finetune_261117_assets/resume_update_verification.json), [đối chiếu trọng số checkpoint](content_finetune_261117_assets/smoke_checkpoint_comparison.json).

Các test tiếng Việt hiện có và test bổ sung cho HAT support/sampler: 10/10 pass. Test sampler pretrained: 3/3 pass. Bộ kiểm thử đầy đủ: **44/44 pass** trong 6,463 giây. Kiểm tra `git diff --check` không phát hiện lỗi khoảng trắng.

Python mặc định ban đầu thiếu OpenCV nên lượt kiểm thử đầu không import được trainer; đã chuyển sang runtime sẵn có `/home/giaphk/SpiS-GAN/.venv/bin/python`: Python 3.13.15, PyTorch 2.9.1+cu128, torchvision 0.24.1+cu128, phù hợp runtime gốc. Lỗi import đã được xử lý trước các lượt training thành công.

### 9.5. Pilot đã thực hiện

Hai nhánh cùng khởi tạo strict G/D/W/R từ `component_176500.pth`, reset Adam, seed 742 và local step 0. Không coi đây là resume liên tục optimizer/RNG của run cũ.

- A: writer frozen, ảnh thật GAN cũ.
- B: writer frozen, ảnh thật GAN gộp HAT; HAT image fraction 0,35 và self-repeat 15 support.
- Cả hai: batch 8/support 15, component transcript sampler, HAT transcript fraction 0,35, rare fraction 0,3, OCR frozen/weight 4, LR encoder/G/D = 5e-6/2e-5/1e-5, gradient balancing và crop D giữ nguyên.
- Ngân sách: 1.000 outer steps mỗi nhánh; benchmark và lưu checkpoint mỗi 250 steps. Không tự động tăng lên 250k.
- Baseline expanded 600 ảnh/30 writer của cả hai giống nhau: CER 12,6901%, exact 65,00%.
- Tiêu chí trước khi xem endpoint: B phải giảm CER so với cả A và nguồn, CER uppercase thấp hơn cả A và nguồn, CER nhóm other không tăng quá 1 điểm phần trăm so với nguồn. Đây là gate proxy để cân nhắc bước tiếp theo, không tự chứng minh chất lượng độc lập.

Lệnh thực hiện:

```bash
cd VATr-pp
/home/giaphk/SpiS-GAN/.venv/bin/python scripts/prepare_content_finetune.py
/home/giaphk/SpiS-GAN/.venv/bin/python scripts/run_content_finetune.py --execute
```

Lệnh prepare/launch từ chối ghi đè output đã tồn tại; khi tái lập phải dùng thư mục phiên bản mới qua `--output` và cập nhật `--manifest` tương ứng.

Hai nhánh đã hoàn thành, exit code 0. Kết quả, quyết định và checkpoint ở các mục dưới. Lệnh tổng hợp sau training: `/home/giaphk/SpiS-GAN/.venv/bin/python scripts/report_content_finetune.py`.

### 9.6. Kết quả pilot hoàn tất

Cùng panel validation cố định 600 ảnh / 30 người viết. CER thấp hơn và exact cao hơn là tốt hơn; đây là OCR supervisor proxy.

| Local step | CER A | CER B + HAT | Exact A | Exact B |
|---|---:|---:|---:|---:|
| 0 | 12.6901% | 12.6901% | 65.00% | 65.00% |
| 250 | 13.3918% | 15.5556% | 63.17% | 56.67% |
| 500 | 14.2105% | 14.9123% | 61.50% | 59.50% |
| 750 | 12.1637% | 13.5673% | 65.33% | 62.50% |
| 1000 | 12.9240% | 14.3860% | 63.67% | 60.67% |

| Endpoint | CER uppercase | CER nhóm other |
|---|---:|---:|
| Nguồn | 47.2727% | 4.4203% |
| A: ảnh cũ, writer frozen | 46.3636% | 4.9275% |
| B: thêm HAT, writer frozen | 46.9697% | 6.5942% |

| Prompt ưu tiên | Nguồn đúng /30 | A step 1.000 đúng /30 | B step 1.000 đúng /30 |
|---|---:|---:|---:|
| Tiếng | 24 | 21 | 18 |
| Việt | 30 | 29 | 23 |
| mã | 11 | 9 | 11 |
| mạ | 12 | 17 | 18 |
| NGUYỄN | 29 | 26 | 29 |
| Ễ | 0 | 0 | 0 |
| Ỡ | 0 | 1 | 0 |
| Ắ | 0 | 0 | 0 |
| Ự | 0 | 0 | 0 |
| Ỹ | 0 | 0 | 0 |

B vẫn 0/30 exact cho cả năm prompt đơn hiếm trên; A đạt 1/30 với `Ỡ`, bốn prompt còn lại vẫn 0/30. Đã xem trực tiếp panel B tại 250 và 1.000: từ thông dụng còn hình dạng chữ nhận ra được, nhưng nhóm ký tự đơn có dấu kép vẫn nhiều hình dạng sai/khó đọc. Đây là nhận xét trực quan sơ bộ, không phải chấm người đọc độc lập.

A có CER đơn mốc tốt nhất tại 750 (12,1637%), nhưng đây không phải endpoint hoặc bằng chứng cải thiện bền vững. `best.pth` của cả hai nhánh được rolling selector chọn tại step 1.000; rolling CER tương ứng A 13,0994%, B 14,2885%. `best.pth` chứa trọng số của một checkpoint, không phải trung bình trọng số. Numbered checkpoint 750 đã bị chính sách giữ một checkpoint gần nhất dọn; vẫn giữ JSON và panel benchmark trong run. Không cung cấp đường dẫn weights 750 như thể còn tồn tại.

### 9.7. Kết luận và quyết định

- **Triển khai đúng yêu cầu:** writer loss đã tắt, W frozen; OCR frozen vẫn giám sát G; HAT được dùng làm ảnh thật GAN với 15 support lặp chính ảnh. Giữ hai lần cập nhật G/D mỗi step.
- **Dữ liệu đã bổ sung:** 102.533 ảnh HAT, tăng GAN pool lên 200.267 ảnh; 187 ký tự có thêm ảnh, 44 ký tự mới có ảnh thật GAN.
- **Chưa có cải thiện từ nhánh B trong pilot:** endpoint CER B 14,3860%, kém nguồn khoảng 1,70 điểm phần trăm và kém A khoảng 1,46 điểm phần trăm; exact B 60,67% so với nguồn 65,00%.
- Gate đã khai báo **không đạt**: B không tốt hơn A/nguồn về CER tổng, nhóm other tăng quá 1 điểm phần trăm, uppercase chưa tốt hơn A. Uppercase B tốt hơn nguồn một ít nhưng không đủ đạt gate.
- **Không chạy continuation dài và không tự thay checkpoint khuyến nghị bằng B.** Giữ checkpoint nguồn làm tham chiếu. Đây là quyết định theo gate trong kế hoạch, không phải run bị lỗi hoặc training chưa hoàn tất.
- Một seed và ngân sách ngắn không đủ để kết luận HAT nói chung không hữu ích. Exposure ảnh hiếm còn thấp; nhiều glyph thiếu mẫu chữ đơn. D vẫn không nhận transcript và không có loss tái tạo cặp ảnh-text mới. Các yếu tố này là giới hạn/giả thuyết cần thí nghiệm tiếp, chưa được xác định là nguyên nhân duy nhất.

Hướng tiếp theo để lập thí nghiệm mới: ưu tiên lấy **ảnh thật** chứa nhóm hiếm (hiện rare sampler chỉ ưu tiên transcript), bổ sung giám sát chữ đơn và kiểm tra OCR đọc ảnh thật của các glyph đó. Chưa triển khai các thay đổi này trong pilot đã báo cáo; cần thiết kế đối chứng riêng để phân biệt tác dụng.

### 9.8. Kiểm chứng cuối run và artifact

Cả A/B chạy đủ 1.000 outer steps, exit code 0. Hash toàn bộ state W/OCR, gồm buffer, giữ nguyên từ đầu tới cuối ở cả hai nhánh. Optimizer chỉ có G/D; kiểm tra step đầu xác nhận G=2, D=2, W=0, OCR=0 lượt cập nhật. Thời gian từng nhánh khoảng 24,5–24,7 phút; hai nhánh chạy đồng thời trên NVIDIA H200. Không dùng test để chọn checkpoint.

| Artifact | Vị trí |
|---|---|
| Kết quả tổng hợp và gate | [pilot_comparison.json](content_finetune_261117_assets/pilot_comparison.json) |
| Lỗi từng ký tự theo checkpoint | [pilot_character_errors.csv](content_finetune_261117_assets/pilot_character_errors.csv) |
| Metadata nguồn, manifest và hash code thực thi | [execution_metadata.json](content_finetune_261117_assets/execution_metadata.json) |
| Lệnh chạy và tiêu chí khai báo trước | [pilot_plan.json](content_finetune_261117_assets/pilot_plan.json) |
| Trạng thái kết thúc hai nhánh | [pilot_status.json](content_finetune_261117_assets/pilot_status.json) |
| Hash W/OCR cuối A | [A verification](content_finetune_261117_assets/pilot/A_old_images/update_verification.json) |
| Hash W/OCR cuối B | [B verification](content_finetune_261117_assets/pilot/B_hat_images/update_verification.json) |
| Panel nguồn | [Ảnh nguồn](content_finetune_261117_assets/source_benchmark.png) |
| Panel A step 1.000 | [Ảnh A](content_finetune_261117_assets/pilot/A_old_images/benchmark_001000.png) |
| Panel B step 1.000 | [Ảnh B](content_finetune_261117_assets/pilot/B_hat_images/benchmark_001000.png) |
| Full checkpoint A cuối/best rolling | [A last.pth](../../runs/content_first_261117/pilot/A_old_images/last.pth), [A best.pth](../../runs/content_first_261117/pilot/A_old_images/best.pth) |
| Full checkpoint B cuối/best rolling | [B last.pth](../../runs/content_first_261117/pilot/B_hat_images/last.pth), [B best.pth](../../runs/content_first_261117/pilot/B_hat_images/best.pth) |

Các checkpoint mới dùng local step, không gọi step 1.000 là resume liên tục ở 177.500 vì Adam/RNG đã reset khi fine-tune. Config JSON kèm từng run ghi checksum checkpoint cha và policy khởi tạo; metadata trong docs có bản sao. Code thực thi được snapshot trong `runs/content_first_261117/pilot/code/`. Bản mã hiện tại bổ sung lưu lineage vào checkpoint khi resume và xử lý đúng sampler khi chỉ còn một nguồn thật; công thức của pilot hai nguồn không đổi.

Bộ test đầy đủ đã chạy 44/44 pass. Sau chỉnh trường hợp sampler một nguồn thật, nhóm test loader/OCR liên quan chạy lại **4/4 pass** trong 0,205 giây.
