# \[261118\] Thống kê bộ dữ liệu chữ viết tay và kế hoạch bổ sung mẫu thật

# Độ phủ ký tự tiếng Việt trong dữ liệu huấn luyện VATr++

Ngày thống kê 18/11/2026.

## Kết quả

| Tập | Số ảnh | Phủ chữ thường | Phủ chữ hoa | Phủ tổng | Vắng mặt | 1–5 ảnh | 6–9 ảnh |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VNOnDB | 58.661 | 88/89 | 40/89 | 128/178 | 50 | 6 | 1 |
| ViHTGen | 39.073 | 88/89 | 41/89 | 129/178 | 49 | 15 | 4 |
| Tập huấn luyện | 97.734 | 88/89 | 47/89 | 135/178 | 43 | 11 | 0 |

| Số ảnh chứa ký tự | Chữ thường | Chữ hoa |
| --- | --- | --- |
| 0 ảnh | `ỵ` | `Ã`, `Ạ`, `Ằ`, `Ắ`, `Ẳ`, `Ẵ`, `Ặ`, `Ẩ`, `Ẫ`, `È`, `É`, `Ẻ`, `Ẽ`, `Ẹ`, `Ê`, `Ế`, `Ễ`, `Ì`, `Ỉ`, `Ị`, `Ò`, `Ỏ`, `Õ`, `Ổ`, `Ỗ`, `Ộ`, `Ờ`, `Ớ`, `Ỡ`, `Ợ`, `Ù`, `Ũ`, `Ụ`, `Ừ`, `Ứ`, `Ữ`, `Ự`, `Ỳ`, `Ý`, `Ỷ`, `Ỹ`, `Ỵ` |
| 1–5 ảnh | Không có | `Ă` (1), `Í` (1), `Ĩ` (1), `Ó` (1), `Ọ` (1), `Ồ` (1), `Ố` (1), `Ử` (1), `Ậ` (2), `Ầ` (4), `Ư` (4) |
| 6–9 ảnh | Không có | Không có |

## Mẫu sinh từ checkpoint trước glyph CNN

[Contact sheet PDF cho nhóm vắng mặt, rất ít mẫu và mẫu sinh sai theo quan sát — 64 ký tự trên 10 trang](261118_contact_sheet_ky_tu_vang_mat_va_hiem_pre_CNN.pdf)

| Trang | Nhóm | Số ký tự |
| --- | --- | --- |
| 1–6 | Vắng mặt trong tập huấn luyện | 43 |
| 7–8 | Rất ít mẫu, có 1–5 ảnh huấn luyện | 11 |
| 9–10 | Có ảnh huấn luyện, mẫu sinh sai theo quan sát | 10 |

Nhóm ở trang 9–10 gồm `Q` (266 ảnh), `ẳ` (108 ảnh), `ỡ` (57 ảnh), `Ấ` (39 ảnh), `Ề` (18 ảnh), `Ể` (18 ảnh), `Ệ` (18 ảnh), `Ủ` (18 ảnh), `ẵ` (14 ảnh), `Ở` (10 ảnh). Nhóm này ghi nhận chất lượng mẫu sinh theo quan sát và giữ nguyên số liệu trong bảng độ phủ.

[Contact sheet PDF cho 114 ký tự còn lại — 342 ô ảnh trên 15 trang](261118_contact_sheet_ky_tu_con_lai_pre_CNN.pdf)

PDF thứ hai xếp các ký tự theo số ảnh huấn luyện chứa ký tự, giảm dần từ 34.887 đến 17 ảnh. Nếu bằng số ảnh, các ký tự giữ thứ tự trong bảng thống kê. Năm trường hợp được ghi nhận là sinh đúng dù có ít ảnh vẫn nằm trong PDF này, gồm `Ả` (42 ảnh), `Á` (66 ảnh), `Â` (36 ảnh), `Ú` (20 ảnh), `À` (17 ảnh).

Mỗi ký tự có một mẫu đứng riêng và hai mẫu trong từ. Hai từ của nhóm vắng mặt và nhóm rất ít mẫu được chọn thủ công. Với các ký tự còn lại, hai từ được chọn theo tần suất trong nhãn train VNOnDB và ViHTGen, rồi chuyển sang chữ hoa khi ký tự đích là chữ hoa. Các hàng có cùng văn bản đầu vào dùng lại cùng ảnh sinh.

Các ảnh được sinh từ `runs/weights_upload_261114/component_176500_generator.pth` (VATr++ component ở step 176.500, UniFont 16×16 + Linear). Checkpoint được chọn theo benchmark mở rộng trước glyph CNN, với CER 12,69% và Exact 65,00% theo OCR giám sát. [So sánh checkpoint trên benchmark](acl_longtail/261115_report_01_Tong_hop_ket_qua_sau_250k.md#k%E1%BA%BFt-qu%E1%BA%A3-%C4%91o).

Toàn bộ mẫu dùng cùng 15 ảnh tham chiếu phong cách của người viết VNOnDB số 35 trong split validation, chỉ dùng làm đầu vào inference. Số ảnh train trên PDF lấy từ bảng thống kê VNOnDB và ViHTGen. Nhãn trên mỗi ô là văn bản đầu vào. Ảnh bên dưới là kết quả sinh được giữ nguyên nét và dấu.

## Phạm vi và cách đếm

- Tập huấn luyện gồm 58.661 ảnh VNOnDB và 39.073 ảnh ViHTGen thuộc split `train` sau lọc của [manifest VATr++](../files/vietnamese/manifest.json). Phạm vi thống kê loại HAT2023, validation, test và các ảnh ngoài split `train`.
- Đọc nhãn từ `lbs`, `lb_seek_idxs` và `lb_lens`, chuẩn hóa Unicode NFC như [loader VATr++](../data/vietnamese.py). Mỗi ảnh đóng góp tối đa 1 mẫu cho mỗi ký tự có trong nhãn. Ví dụ, nhãn `Anna` đóng góp 1 mẫu cho `A`, 1 cho `n` và 1 cho `a`. Số liệu phản ánh nhãn ảnh và không tính số lượt sampler rút lại ảnh trong quá trình train.
- Mỗi kiểu chữ gồm 29 chữ cái và 60 biến thể có dấu thanh, tổng cộng 178 ký tự cho cả hai kiểu. 12 nguyên âm, kể cả `ă â ê ô ơ ư`, được xét ở sáu thanh ngang, huyền, sắc, hỏi, ngã và nặng. Loại chữ ngoài bảng chữ cái tiếng Việt, chữ số, khoảng trắng và dấu câu.
- Quy ước **rất ít mẫu** là 1–5 ảnh. Nhóm 6–9 ảnh được ghi thêm để đối chiếu các ký tự có dưới 10 mẫu.

### Kiểm tra nguồn

- SHA-256 của `train.h5` khớp [fingerprint đã lưu](../repro/data_fingerprints.json), giá trị `95d2aa9d849553f94ee99346f1faf7acb1c5f4a10ab73100d5f7c1d08faf99e8`.
- SHA-256 của manifest VATr++ là `adc3b3e62e392a75606ced98cf403c622bb2d3de80678d58999f669702a48de9`.
- Danh sách `train` có index duy nhất và không giao với validation. Tổng lượt ký tự của split `train` trước khi gộp ký tự lặp trong từng ảnh khớp [audit chuẩn bị dữ liệu](../files/vietnamese/audit.json).

## Kế hoạch bổ sung ảnh thật

**Mục tiêu thu 7.150 mẫu train mới, gồm 6.750 mẫu từ hoặc ký tự đứng riêng và 400 mẫu họ tên. Đợt 1 gồm 3.575 mẫu.** Đây là ngân sách thử nghiệm cho checkpoint component 176.500 và phạm vi train VNOnDB + ViHTGen. Đánh giá đợt 1 trước khi thu phần còn lại để điều chỉnh theo lỗi còn gặp.

Bảng này tính mẫu từ và ký tự đứng riêng. Quota họ tên nằm ở mục mẫu bổ sung.

| Nhóm | Ký tự | Ảnh mới mỗi ký tự | Đợt 1 mỗi ký tự | Ảnh mới tối đa |
| --- | --- | --- | --- | --- |
| Vắng mặt | 43 | 116 | 58 | 4.988 |
| Rất ít mẫu | 11 | 96–98 | 48–49 | 1.070 |
| Có ảnh huấn luyện, mẫu sinh sai theo quan sát | 10 | 62–86 | 31–43 | 692 |
| **Tổng** | **64** |  |  | **6.750** |

- Nhóm vắng mặt cần phủ cả dạng đứng riêng và trong từ từ đầu. Mỗi ký tự nhóm 1–5 ảnh hiện chỉ có mẫu từ 1–4 người viết. Tăng số người viết và thêm ngữ cảnh mới cho nhóm này.
- Với nhóm sinh sai, phân bổ theo ngữ cảnh thiếu. `Ở` có 10 ảnh đều đứng riêng, nên dành 82 ảnh mới cho từ. `ẳ` và `ỡ` có 108 và 57 ảnh, đều nằm trong từ, nên mỗi ký tự có 16 ảnh mới đứng riêng. `Q` có 266 ảnh, trong đó 8 ảnh đứng riêng, nên bổ sung 16 ảnh đứng riêng và 46 ảnh trong từ có cụm `QU`.
- Trên benchmark checkpoint 176.500, `NGUYỄN` được OCR giám sát đọc đúng 29/30 mẫu còn `Ễ` đứng riêng đạt 0/30. Cần đo riêng từng ngữ cảnh. Các quota trong bảng là mức đề xuất để đo hiệu quả thu ảnh. [Kết quả benchmark 176.500](acl_longtail/261115_report_01_Tong_hop_ket_qua_sau_250k.md#ch%E1%BB%AF-hi%E1%BA%BFm-ch%E1%BB%AF-hoa-v%C3%A0-d%E1%BA%A5u), [Bài báo VATr++](https://arxiv.org/abs/2402.10798).
- Giữ `Ả`, `Á`, `Â`, `Ú`, `À` trong tập đối chứng khi đánh giá, với quota bổ sung bằng 0 ở đợt đầu.

### Cách thu và đánh giá

- Một mẫu là một ảnh cắt từ một lượt viết thật. Phân công trên 20 người viết train và giữ mã người viết. Mỗi ký tự được phân bổ cho ít nhất 8 người trong đợt 1 tính trên cả hai dạng. Giữ đầy đủ khoảng trống phía trên và phía dưới để bảo toàn dấu. Với chữ hoa, viết cả từ bằng chữ hoa theo đúng nhãn trong bảng. Mỗi ảnh được phân vào một quota ký tự đích để tính ngân sách, dù ảnh có thể hỗ trợ các ký tự khác.
- Phân công từ theo từng ký tự và mã người viết trước khi thu. Mỗi người được giao ký tự đó viết một hoặc vài từ khác nhau. Ưu tiên giao một từ riêng cho mỗi người, sau đó mở rộng danh sách từ cho các ảnh còn lại. Hướng tới ít nhất 8 từ khác nhau cho mỗi ký tự ngay trong đợt 1 khi vốn từ cho phép. Với ký tự có ít từ tự nhiên, dùng các từ hợp lệ với nhiều người viết và ghi lại số từ khác nhau đã thu.
- Chọn từ có độ dài và chữ liền kề đa dạng. Thay đổi vị trí ký tự trong từ khi chính tả cho phép. Với `Q`, giữ cụm `QU` và thay đổi phần sau, chẳng hạn `QUÊ`, `QUA`, `QUẢ`, `QUÂN`, `QUEN`, `QUÝ`, `QUỐC`, `QUYẾT`. Với `Ở`, có thể phân công `MỞ`, `SỞ`, `THỞ`, `PHỞ`, `TRỞ`, `KHỞI`, `TRƯỞNG`, `BỞI` cho các người viết khác nhau.
- Đợt 1 lấy một nửa quota đứng riêng và một nửa quota trong từ. Quota trong từ được tăng theo tỷ lệ của kế hoạch trước, với điều chỉnh làm tròn để mỗi người có đúng 150 từ mỗi đợt. Ghi mã người viết và nhãn từ chính xác cho từng ảnh để kiểm tra số từ khác nhau, số người viết và mức lặp giữa người viết. Dùng ảnh bổ sung làm ảnh thật cho fine-tune và bảo đảm danh sách prompt huấn luyện lấy được cả ký tự đơn lẫn các từ mới.
- Giữ thêm một nhóm ít nhất 4 người viết ngoài train để đánh giá, ngoài ngân sách trong bảng. Chạy checkpoint gốc và checkpoint sau đợt 1 trên cùng bộ style tham chiếu giữ lại, với ký tự đơn và từ khác từ đã thu cho train. Chấm đúng ký tự, kiểu hoa/thường và dấu bằng người đọc. Dùng kết quả để dồn phần ngân sách còn lại vào các ký tự hoặc ngữ cảnh vẫn sai.

### Phiếu thu cho 20 người viết

[Thư mục phiếu NV01–NV20](261118_phieu_thu_mau_20_nguoi_viet/README.md). Mỗi phiếu có đúng 300 từ, chia thành một đoạn chữ in hoa và một đoạn chữ thường. Phần in đậm của cả hai đoạn là 150 từ dành cho đợt 1. Ký tự đứng riêng có hai mục A và B. Phần họ tên có 20 mẫu bổ sung mỗi người. [Bảng phân công và thứ tự gán nhãn](261118_phieu_thu_mau_20_nguoi_viet/phan_cong.csv).

| Kịch bản | Người viết train | Từ mỗi người | Ký tự riêng mỗi người | Họ tên mỗi người | Tổng mục mỗi người | Tổng mẫu |
| --- | --- | --- | --- | --- | --- | --- |
| Đợt 1 | 20 | 150 | 18–19 | 10 | 178–179 | 3.575 |
| Thu đủ | 20 | 300 | 37–38 | 20 | 357–358 | 7.150 |

Đợt 1 có **1.365 nhãn từ khác nhau**. Cả hai đợt có **1.593 nhãn từ khác nhau**, tính hoa và thường riêng. Với ký tự có vốn từ hẹp, một số từ được viết lại để đủ quota. Nhóm đánh giá tối thiểu 4 người được bố trí riêng ngoài 20 phiếu train.

### Mẫu bổ sung theo họ tên

Mỗi phiếu có thêm **20 họ tên viết hoa**, mỗi họ tên chép trên một dòng. Thu 10 tên đầu cùng đợt 1 và 10 tên còn lại khi thu đủ. Tổng cộng có **400 mẫu họ tên khác nhau**, gồm 200 mẫu mỗi đợt. Quota này bổ sung vào 6.750 mẫu từ và ký tự đứng riêng, đưa tổng dự kiến lên **7.150 mẫu**.

Tên được soạn bằng cách phối các thành tố tên tiếng Việt. Mỗi ký tự có 6–8 mẫu được phân công trực tiếp, với ký tự vắng mặt được ưu tiên. Danh sách phủ đủ **53 ký tự viết hoa vắng hoặc có 1–5 mẫu**, cùng 6 ký tự viết hoa có dấu được ghi nhận sinh sai là `Ấ`, `Ề`, `Ể`, `Ệ`, `Ủ`, `Ở`. Các thành tố ít gặp như `THẲNG`, `SẴN`, `BẺO` và `KỴ` được giữ để phủ các dấu khó. [Hồ sơ lưu trữ có tên Bẻo](https://www.luutru.gov.vn/hosodiB/?page=712&quequandd=), [Tư liệu về tên Kỵ](https://vienvanhoc.vass.gov.vn/tu-lieu/danh-muc-bai-nghien-cuu-ve-nguyen-du-tren-tap-chi-van-hoc-507996).

Lưu ảnh cả dòng tên cùng nhãn có khoảng trắng. Khi chuẩn bị dữ liệu, giữ ảnh dòng để đánh giá ngữ cảnh tên đầy đủ và có thể cắt thêm từng thành tố để huấn luyện kiểu ảnh từ. Bảng phân công ghi một ký tự đích mỗi tên. Tổng quota tính một mẫu cho mỗi dòng tên.

### Danh sách cần thu cho từng ký tự

Cột **Đang có** lần lượt là số ảnh có chứa ký tự / số ảnh ký tự đứng riêng / số ảnh từ. Ảnh từ ở đây có nhãn chỉ gồm chữ cái và dài từ hai ký tự trở lên. Cột **Ảnh trong từ** là quota chung cho mọi từ chứa ký tự đích. Cột **Ví dụ từ** dùng để gợi ý khi phân công và không có quota riêng.

Vắng mặt

| Ký tự | Đang có (tổng / riêng / từ) | Người viết hiện có | Đứng riêng | Ảnh trong từ | Ví dụ từ | Tổng ảnh mới |
| --- | --- | --- | --- | --- | --- | --- |
| `ỵ` | 0 / 0 / 0 | 0 | `ỵ` (12) | 104 | `kỵ`, `lỵ` | 116 |
| `Ã` | 0 / 0 / 0 | 0 | `Ã` (12) | 104 | `ĐÃ`, `MÃ` | 116 |
| `Ạ` | 0 / 0 / 0 | 0 | `Ạ` (12) | 104 | `BẠN`, `HẠT` | 116 |
| `Ằ` | 0 / 0 / 0 | 0 | `Ằ` (12) | 104 | `BẰNG`, `HẰNG` | 116 |
| `Ắ` | 0 / 0 / 0 | 0 | `Ắ` (12) | 104 | `MẮT`, `NẮNG` | 116 |
| `Ẳ` | 0 / 0 / 0 | 0 | `Ẳ` (12) | 104 | `THẲNG`, `CHẲNG` | 116 |
| `Ẵ` | 0 / 0 / 0 | 0 | `Ẵ` (12) | 104 | `SẴN`, `VẴNG` | 116 |
| `Ặ` | 0 / 0 / 0 | 0 | `Ặ` (12) | 104 | `MẶT`, `ĐẶC` | 116 |
| `Ẩ` | 0 / 0 / 0 | 0 | `Ẩ` (12) | 104 | `ẨM`, `CẨN` | 116 |
| `Ẫ` | 0 / 0 / 0 | 0 | `Ẫ` (12) | 104 | `MẪU`, `DẪN` | 116 |
| `È` | 0 / 0 / 0 | 0 | `È` (12) | 104 | `HÈ`, `BÈ` | 116 |
| `É` | 0 / 0 / 0 | 0 | `É` (12) | 104 | `BÉ`, `KÉO` | 116 |
| `Ẻ` | 0 / 0 / 0 | 0 | `Ẻ` (12) | 104 | `TRẺ`, `THẺ` | 116 |
| `Ẽ` | 0 / 0 / 0 | 0 | `Ẽ` (12) | 104 | `SẼ`, `VẼ` | 116 |
| `Ẹ` | 0 / 0 / 0 | 0 | `Ẹ` (12) | 104 | `MẸ`, `NHẸ` | 116 |
| `Ê` | 0 / 0 / 0 | 0 | `Ê` (12) | 104 | `ÊM`, `TÊN` | 116 |
| `Ế` | 0 / 0 / 0 | 0 | `Ế` (12) | 104 | `GHẾ`, `BẾP` | 116 |
| `Ễ` | 0 / 0 / 0 | 0 | `Ễ` (12) | 104 | `DỄ`, `NGUYỄN` | 116 |
| `Ì` | 0 / 0 / 0 | 0 | `Ì` (12) | 104 | `MÌ`, `TÌM` | 116 |
| `Ỉ` | 0 / 0 / 0 | 0 | `Ỉ` (12) | 104 | `CHỈ`, `NGHỈ` | 116 |
| `Ị` | 0 / 0 / 0 | 0 | `Ị` (12) | 104 | `VỊ`, `THỊ` | 116 |
| `Ò` | 0 / 0 / 0 | 0 | `Ò` (12) | 104 | `BÒ`, `TRÒ` | 116 |
| `Ỏ` | 0 / 0 / 0 | 0 | `Ỏ` (12) | 104 | `CỎ`, `NHỎ` | 116 |
| `Õ` | 0 / 0 / 0 | 0 | `Õ` (12) | 104 | `RÕ`, `NGÕ` | 116 |
| `Ổ` | 0 / 0 / 0 | 0 | `Ổ` (12) | 104 | `ỔI`, `CỔ` | 116 |
| `Ỗ` | 0 / 0 / 0 | 0 | `Ỗ` (12) | 104 | `GỖ`, `ĐỖ` | 116 |
| `Ộ` | 0 / 0 / 0 | 0 | `Ộ` (12) | 104 | `MỘT`, `NỘI` | 116 |
| `Ờ` | 0 / 0 / 0 | 0 | `Ờ` (12) | 104 | `CỜ`, `TRỜI` | 116 |
| `Ớ` | 0 / 0 / 0 | 0 | `Ớ` (12) | 104 | `ỚT`, `MỚI` | 116 |
| `Ỡ` | 0 / 0 / 0 | 0 | `Ỡ` (12) | 104 | `VỠ`, `ĐỠ` | 116 |
| `Ợ` | 0 / 0 / 0 | 0 | `Ợ` (12) | 104 | `CHỢ`, `VỢ` | 116 |
| `Ù` | 0 / 0 / 0 | 0 | `Ù` (12) | 104 | `DÙ`, `CÙNG` | 116 |
| `Ũ` | 0 / 0 / 0 | 0 | `Ũ` (12) | 104 | `MŨ`, `CŨ` | 116 |
| `Ụ` | 0 / 0 / 0 | 0 | `Ụ` (12) | 104 | `VỤ`, `CỤ` | 116 |
| `Ừ` | 0 / 0 / 0 | 0 | `Ừ` (12) | 104 | `TỪ`, `MỪNG` | 116 |
| `Ứ` | 0 / 0 / 0 | 0 | `Ứ` (12) | 104 | `CHỨ`, `ỨNG` | 116 |
| `Ữ` | 0 / 0 / 0 | 0 | `Ữ` (12) | 104 | `CHỮ`, `GIỮ` | 116 |
| `Ự` | 0 / 0 / 0 | 0 | `Ự` (12) | 104 | `TỰ`, `SỰ` | 116 |
| `Ỳ` | 0 / 0 / 0 | 0 | `Ỳ` (12) | 104 | `KỲ`, `TỲ` | 116 |
| `Ý` | 0 / 0 / 0 | 0 | `Ý` (12) | 104 | `HÝ`, `LÝ` | 116 |
| `Ỷ` | 0 / 0 / 0 | 0 | `Ỷ` (12) | 104 | `KỶ`, `TỶ` | 116 |
| `Ỹ` | 0 / 0 / 0 | 0 | `Ỹ` (12) | 104 | `MỸ`, `KỸ` | 116 |
| `Ỵ` | 0 / 0 / 0 | 0 | `Ỵ` (12) | 104 | `KỴ`, `LỴ` | 116 |

Rất ít mẫu

| Ký tự | Đang có (tổng / riêng / từ) | Người viết hiện có | Đứng riêng | Ảnh trong từ | Ví dụ từ | Tổng ảnh mới |
| --- | --- | --- | --- | --- | --- | --- |
| `Ă` | 1 / 0 / 1 | 1 | `Ă` (10) | 88 | `ĂN`, `CĂN` | 98 |
| `Í` | 1 / 0 / 0 | 1 | `Í` (10) | 88 | `BÍ`, `KÍNH` | 98 |
| `Ĩ` | 1 / 0 / 1 | 1 | `Ĩ` (10) | 88 | `MĨ`, `NGHĨ` | 98 |
| `Ó` | 1 / 0 / 1 | 1 | `Ó` (10) | 88 | `CÓ`, `GIÓ` | 98 |
| `Ọ` | 1 / 0 / 1 | 1 | `Ọ` (10) | 86 | `HỌ`, `HỌC` | 96 |
| `Ồ` | 1 / 1 / 0 | 1 | `Ồ` (10) | 86 | `HỒ`, `ĐỒ` | 96 |
| `Ố` | 1 / 0 / 1 | 1 | `Ố` (10) | 86 | `SỐ`, `TỐT` | 96 |
| `Ử` | 1 / 0 / 1 | 1 | `Ử` (10) | 86 | `CỬ`, `THỬ` | 96 |
| `Ậ` | 2 / 0 / 2 | 2 | `Ậ` (10) | 88 | `TẬP`, `NHẬT` | 98 |
| `Ầ` | 4 / 0 / 4 | 4 | `Ầ` (10) | 88 | `CẦU`, `ĐẦU` | 98 |
| `Ư` | 4 / 0 / 4 | 4 | `Ư` (10) | 88 | `TƯ`, `ƯU` | 98 |

Có ảnh huấn luyện, mẫu sinh sai theo quan sát

| Ký tự | Đang có (tổng / riêng / từ) | Người viết hiện có | Đứng riêng | Ảnh trong từ | Ví dụ từ | Tổng ảnh mới |
| --- | --- | --- | --- | --- | --- | --- |
| `Ở` | 10 / 10 / 0 | 9 | `Ở` (4) | 82 | `TRỞ`, `TRƯỞNG` | 86 |
| `ẵ` | 14 / 0 / 14 | 14 | `ẵ` (12) | 58 | `sẵn`, `lẵng` | 70 |
| `Ấ` | 39 / 0 / 39 | 21 | `Ấ` (12) | 58 | `CẤP`, `ĐẤT` | 70 |
| `Ề` | 18 / 0 / 18 | 18 | `Ề` (12) | 58 | `VỀ`, `ĐIỀU` | 70 |
| `Ể` | 18 / 0 / 18 | 18 | `Ể` (12) | 58 | `ĐỂ`, `BIỂN` | 70 |
| `Ệ` | 18 / 0 / 18 | 18 | `Ệ` (12) | 58 | `VIỆC`, `HIỆN` | 70 |
| `Ủ` | 18 / 0 / 18 | 18 | `Ủ` (12) | 58 | `CỦA`, `CHỦ` | 70 |
| `ẳ` | 108 / 0 / 108 | 73 | `ẳ` (16) | 46 | `hẳn`, `thẳng` | 62 |
| `ỡ` | 57 / 0 / 57 | 45 | `ỡ` (16) | 46 | `đỡ`, `tỡn` | 62 |
| `Q` | 266 / 8 / 258 | 136 | `Q` (16) | 46 | `QUÊ`, `QUYẾT` | 62 |

## Bảng đầy đủ 178 ký tự

Các ô số là số ảnh chứa ký tự. Cột Tập huấn luyện bằng tổng hai cột VNOnDB và ViHTGen.

### Chữ thường

| Ký tự | Unicode | VNOnDB | ViHTGen | Tập huấn luyện |
| --- | --- | --- | --- | --- |
| `a` | U+0061 | 5.241 | 3.776 | 9.017 |
| `à` | U+00E0 | 4.363 | 2.470 | 6.833 |
| `á` | U+00E1 | 2.517 | 2.103 | 4.620 |
| `ả` | U+1EA3 | 1.657 | 731 | 2.388 |
| `ã` | U+00E3 | 764 | 349 | 1.113 |
| `ạ` | U+1EA1 | 1.561 | 910 | 2.471 |
| `ă` | U+0103 | 574 | 346 | 920 |
| `ằ` | U+1EB1 | 141 | 83 | 224 |
| `ắ` | U+1EAF | 391 | 217 | 608 |
| `ẳ` | U+1EB3 | 95 | 13 | 108 |
| `ẵ` | U+1EB5 | 5 | 9 | 14 |
| `ặ` | U+1EB7 | 422 | 169 | 591 |
| `â` | U+00E2 | 1.371 | 845 | 2.216 |
| `ầ` | U+1EA7 | 755 | 274 | 1.029 |
| `ấ` | U+1EA5 | 1.307 | 719 | 2.026 |
| `ẩ` | U+1EA9 | 124 | 113 | 237 |
| `ẫ` | U+1EAB | 189 | 140 | 329 |
| `ậ` | U+1EAD | 948 | 510 | 1.458 |
| `b` | U+0062 | 2.739 | 1.035 | 3.774 |
| `c` | U+0063 | 10.211 | 6.941 | 17.152 |
| `d` | U+0064 | 1.190 | 788 | 1.978 |
| `đ` | U+0111 | 5.015 | 2.870 | 7.885 |
| `e` | U+0065 | 619 | 807 | 1.426 |
| `è` | U+00E8 | 104 | 18 | 122 |
| `é` | U+00E9 | 217 | 61 | 278 |
| `ẻ` | U+1EBB | 97 | 23 | 120 |
| `ẽ` | U+1EBD | 186 | 282 | 468 |
| `ẹ` | U+1EB9 | 134 | 67 | 201 |
| `ê` | U+00EA | 1.264 | 1.462 | 2.726 |
| `ề` | U+1EC1 | 1.016 | 457 | 1.473 |
| `ế` | U+1EBF | 1.802 | 1.296 | 3.098 |
| `ể` | U+1EC3 | 1.032 | 765 | 1.797 |
| `ễ` | U+1EC5 | 107 | 59 | 166 |
| `ệ` | U+1EC7 | 1.408 | 764 | 2.172 |
| `g` | U+0067 | 10.667 | 6.028 | 16.695 |
| `h` | U+0068 | 15.571 | 11.069 | 26.640 |
| `i` | U+0069 | 10.956 | 6.893 | 17.849 |
| `ì` | U+00EC | 1.170 | 780 | 1.950 |
| `í` | U+00ED | 626 | 434 | 1.060 |
| `ỉ` | U+1EC9 | 303 | 98 | 401 |
| `ĩ` | U+0129 | 228 | 83 | 311 |
| `ị` | U+1ECB | 940 | 459 | 1.399 |
| `k` | U+006B | 2.302 | 1.898 | 4.200 |
| `l` | U+006C | 3.205 | 2.082 | 5.287 |
| `m` | U+006D | 4.593 | 3.426 | 8.019 |
| `n` | U+006E | 21.465 | 13.422 | 34.887 |
| `o` | U+006F | 3.586 | 2.131 | 5.717 |
| `ò` | U+00F2 | 380 | 149 | 529 |
| `ó` | U+00F3 | 1.700 | 1.688 | 3.388 |
| `ỏ` | U+1ECF | 274 | 110 | 384 |
| `õ` | U+00F5 | 67 | 50 | 117 |
| `ọ` | U+1ECD | 470 | 604 | 1.074 |
| `ô` | U+00F4 | 2.167 | 1.571 | 3.738 |
| `ồ` | U+1ED3 | 526 | 200 | 726 |
| `ố` | U+1ED1 | 1.142 | 601 | 1.743 |
| `ổ` | U+1ED5 | 387 | 238 | 625 |
| `ỗ` | U+1ED7 | 193 | 135 | 328 |
| `ộ` | U+1ED9 | 1.495 | 591 | 2.086 |
| `ơ` | U+01A1 | 883 | 453 | 1.336 |
| `ờ` | U+1EDD | 1.437 | 724 | 2.161 |
| `ớ` | U+1EDB | 1.337 | 677 | 2.014 |
| `ở` | U+1EDF | 703 | 179 | 882 |
| `ỡ` | U+1EE1 | 39 | 18 | 57 |
| `ợ` | U+1EE3 | 879 | 414 | 1.293 |
| `p` | U+0070 | 2.213 | 1.443 | 3.656 |
| `q` | U+0071 | 896 | 548 | 1.444 |
| `r` | U+0072 | 3.161 | 1.707 | 4.868 |
| `s` | U+0073 | 1.647 | 1.012 | 2.659 |
| `t` | U+0074 | 10.984 | 6.152 | 17.136 |
| `u` | U+0075 | 5.079 | 4.068 | 9.147 |
| `ù` | U+00F9 | 398 | 157 | 555 |
| `ú` | U+00FA | 561 | 282 | 843 |
| `ủ` | U+1EE7 | 917 | 496 | 1.413 |
| `ũ` | U+0169 | 324 | 97 | 421 |
| `ụ` | U+1EE5 | 501 | 264 | 765 |
| `ư` | U+01B0 | 3.516 | 1.864 | 5.380 |
| `ừ` | U+1EEB | 429 | 132 | 561 |
| `ứ` | U+1EE9 | 575 | 621 | 1.196 |
| `ử` | U+1EED | 218 | 49 | 267 |
| `ữ` | U+1EEF | 500 | 259 | 759 |
| `ự` | U+1EF1 | 746 | 505 | 1.251 |
| `v` | U+0076 | 3.100 | 2.074 | 5.174 |
| `x` | U+0078 | 942 | 521 | 1.463 |
| `y` | U+0079 | 2.834 | 1.561 | 4.395 |
| `ỳ` | U+1EF3 | 40 | 39 | 79 |
| `ý` | U+00FD | 282 | 239 | 521 |
| `ỷ` | U+1EF7 | 22 | 19 | 41 |
| `ỹ` | U+1EF9 | 27 | 153 | 180 |
| `ỵ` | U+1EF5 | 0 | 0 | 0 |

### Chữ hoa

| Ký tự | Unicode | VNOnDB | ViHTGen | Tập huấn luyện |
| --- | --- | --- | --- | --- |
| `A` | U+0041 | 137 | 46 | 183 |
| `À` | U+00C0 | 16 | 1 | 17 |
| `Á` | U+00C1 | 66 | 0 | 66 |
| `Ả` | U+1EA2 | 34 | 8 | 42 |
| `Ã` | U+00C3 | 0 | 0 | 0 |
| `Ạ` | U+1EA0 | 0 | 0 | 0 |
| `Ă` | U+0102 | 0 | 1 | 1 |
| `Ằ` | U+1EB0 | 0 | 0 | 0 |
| `Ắ` | U+1EAE | 0 | 0 | 0 |
| `Ẳ` | U+1EB2 | 0 | 0 | 0 |
| `Ẵ` | U+1EB4 | 0 | 0 | 0 |
| `Ặ` | U+1EB6 | 0 | 0 | 0 |
| `Â` | U+00C2 | 30 | 6 | 36 |
| `Ầ` | U+1EA6 | 1 | 3 | 4 |
| `Ấ` | U+1EA4 | 38 | 1 | 39 |
| `Ẩ` | U+1EA8 | 0 | 0 | 0 |
| `Ẫ` | U+1EAA | 0 | 0 | 0 |
| `Ậ` | U+1EAC | 0 | 2 | 2 |
| `B` | U+0042 | 518 | 234 | 752 |
| `C` | U+0043 | 789 | 549 | 1.338 |
| `D` | U+0044 | 251 | 88 | 339 |
| `Đ` | U+0110 | 520 | 133 | 653 |
| `E` | U+0045 | 2 | 364 | 366 |
| `È` | U+00C8 | 0 | 0 | 0 |
| `É` | U+00C9 | 0 | 0 | 0 |
| `Ẻ` | U+1EBA | 0 | 0 | 0 |
| `Ẽ` | U+1EBC | 0 | 0 | 0 |
| `Ẹ` | U+1EB8 | 0 | 0 | 0 |
| `Ê` | U+00CA | 0 | 0 | 0 |
| `Ề` | U+1EC0 | 18 | 0 | 18 |
| `Ế` | U+1EBE | 0 | 0 | 0 |
| `Ể` | U+1EC2 | 18 | 0 | 18 |
| `Ễ` | U+1EC4 | 0 | 0 | 0 |
| `Ệ` | U+1EC6 | 18 | 0 | 18 |
| `G` | U+0047 | 170 | 92 | 262 |
| `H` | U+0048 | 604 | 349 | 953 |
| `I` | U+0049 | 80 | 125 | 205 |
| `Ì` | U+00CC | 0 | 0 | 0 |
| `Í` | U+00CD | 0 | 1 | 1 |
| `Ỉ` | U+1EC8 | 0 | 0 | 0 |
| `Ĩ` | U+0128 | 0 | 1 | 1 |
| `Ị` | U+1ECA | 0 | 0 | 0 |
| `K` | U+004B | 244 | 442 | 686 |
| `L` | U+004C | 280 | 438 | 718 |
| `M` | U+004D | 281 | 556 | 837 |
| `N` | U+004E | 1.030 | 501 | 1.531 |
| `O` | U+004F | 38 | 148 | 186 |
| `Ò` | U+00D2 | 0 | 0 | 0 |
| `Ó` | U+00D3 | 0 | 1 | 1 |
| `Ỏ` | U+1ECE | 0 | 0 | 0 |
| `Õ` | U+00D5 | 0 | 0 | 0 |
| `Ọ` | U+1ECC | 0 | 1 | 1 |
| `Ô` | U+00D4 | 78 | 40 | 118 |
| `Ồ` | U+1ED2 | 1 | 0 | 1 |
| `Ố` | U+1ED0 | 1 | 0 | 1 |
| `Ổ` | U+1ED4 | 0 | 0 | 0 |
| `Ỗ` | U+1ED6 | 0 | 0 | 0 |
| `Ộ` | U+1ED8 | 0 | 0 | 0 |
| `Ơ` | U+01A0 | 17 | 1 | 18 |
| `Ờ` | U+1EDC | 0 | 0 | 0 |
| `Ớ` | U+1EDA | 0 | 0 | 0 |
| `Ở` | U+1EDE | 9 | 1 | 10 |
| `Ỡ` | U+1EE0 | 0 | 0 | 0 |
| `Ợ` | U+1EE2 | 0 | 0 | 0 |
| `P` | U+0050 | 412 | 262 | 674 |
| `Q` | U+0051 | 150 | 116 | 266 |
| `R` | U+0052 | 27 | 10 | 37 |
| `S` | U+0053 | 350 | 71 | 421 |
| `T` | U+0054 | 1.335 | 608 | 1.943 |
| `U` | U+0055 | 95 | 24 | 119 |
| `Ù` | U+00D9 | 0 | 0 | 0 |
| `Ú` | U+00DA | 19 | 1 | 20 |
| `Ủ` | U+1EE6 | 17 | 1 | 18 |
| `Ũ` | U+0168 | 0 | 0 | 0 |
| `Ụ` | U+1EE4 | 0 | 0 | 0 |
| `Ư` | U+01AF | 3 | 1 | 4 |
| `Ừ` | U+1EEA | 0 | 0 | 0 |
| `Ứ` | U+1EE8 | 0 | 0 | 0 |
| `Ử` | U+1EEC | 0 | 1 | 1 |
| `Ữ` | U+1EEE | 0 | 0 | 0 |
| `Ự` | U+1EF0 | 0 | 0 | 0 |
| `V` | U+0056 | 548 | 381 | 929 |
| `X` | U+0058 | 126 | 61 | 187 |
| `Y` | U+0059 | 39 | 7 | 46 |
| `Ỳ` | U+1EF2 | 0 | 0 | 0 |
| `Ý` | U+00DD | 0 | 0 | 0 |
| `Ỷ` | U+1EF6 | 0 | 0 | 0 |
| `Ỹ` | U+1EF8 | 0 | 0 | 0 |
| `Ỵ` | U+1EF4 | 0 | 0 | 0 |
