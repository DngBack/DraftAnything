# \[261119\] Kế hoạch bổ sung mẫu thật cho chữ viết tay và kết quả sơ bộ

# Phiếu thu chữ viết tay tiếng Việt: kế hoạch, phân công 30 người viết và tiến độ thu

Ngày báo cáo 19/11/2026.

## Kết luận

- **Kế hoạch 18/11:** bổ sung ảnh viết tay thật cho 64 ký tự đích mà tập train đang thiếu hoặc mô hình sinh sai. Ngân sách là 6.750 mẫu từ và ký tự đứng riêng, cộng 400 mẫu họ tên, chia cho 20 người viết.
- **Trong ngày 19/11, phiếu thu được mở rộng lên 30 người viết.** Mỗi phiếu có 300 từ, 37–38 ký tự đứng riêng và 20 họ tên. Nếu thu đủ 30 phiếu sẽ có **10.725 mẫu mới**, tăng 11% so với 97.734 ảnh train hiện có. Số mẫu giao theo ký tự đích là 10.125, gấp 1,5 lần ngân sách.
- **Đã thu và xử lý 19/30 phiếu, được 7.600 ảnh từ trong tập chuẩn của 19 người viết.** 19 phiếu này đã đạt **95% ngân sách** của kế hoạch (6.413/6.750 mẫu theo ký tự đích). Cả 64 ký tự đích đều có mẫu đứng riêng, mẫu trong từ và đủ 19 người viết.
- **Đã có đủ 89/89 chữ hoa tiếng Việt.** Chữ thường mới có 24/89 ký tự. Điều này đúng thiết kế, vì kế hoạch chỉ nhắm 4 chữ thường là `ỵ`, `ẵ`, `ẳ`, `ỡ`.
- **Còn 11 phiếu chưa thu và 4 việc tồn đọng:** nhóm đối chứng bị lẫn mẫu, chưa có nhóm đánh giá ngoài train, nhãn `LÀNGƯỜI` bị sai, và 204 mẫu gắn cờ chất lượng.

## 1. Kế hoạch

[Kế hoạch bổ sung ảnh thật](261118_report_Do_phu_ky_tu_tieng_Viet_tap_huan_luyen.md#k%E1%BA%BF-ho%E1%BA%A1ch-b%E1%BB%95-sung-%E1%BA%A3nh-th%E1%BA%ADt) chọn 64 ký tự đích, chia làm ba nhóm theo số ảnh train hiện có:

| Nhóm | Ký tự | Ảnh mới mỗi ký tự | Ngân sách |
| --- | --- | --- | --- |
| Vắng mặt trong train | 43 | 116 | 4.988 |
| Rất ít mẫu (1–5 ảnh) | 11 | 96–98 | 1.070 |
| Có ảnh train nhưng mô hình sinh sai | 10 | 62–86 | 692 |
| **Tổng** | **64** |  | **6.750** |

Các yêu cầu chính của kế hoạch:

- Mỗi ký tự cần có cả mẫu đứng riêng lẫn mẫu trong từ, từ ít nhất 8 người viết và ít nhất 8 từ khác nhau khi vốn từ cho phép.
- Thêm 400 mẫu họ tên viết hoa để phủ các chữ hoa hiếm trong ngữ cảnh tên.
- Giữ `Ả Á Â Ú À` làm nhóm đối chứng, không giao quota.
- Bố trí riêng một nhóm ít nhất 4 người viết ngoài train để đánh giá.
- Đánh giá sau đợt 1 (3.575 mẫu) rồi mới phân bổ phần ngân sách còn lại.

## 2. Chuẩn bị phiếu cho 30 người viết

### 2.1 Định dạng phiếu

Phiếu Markdown cũ in từ thành một khối chữ liền, dùng chữ đậm để đánh dấu đợt 1. Định dạng này khó chép và khó gán nhãn sau khi scan. Phiếu mới là PDF A4 sinh từ [make\_handwriting\_](../scripts/make_handwriting_forms.py)[forms.py](http://forms.py) và không còn chia đợt.

- Mỗi mục nằm trong một ô riêng. Ô gồm dải xám chứa mã mục và chữ mẫu, bên dưới là khung trắng cao 16,5 mm để viết. Chữ mẫu dùng Liberation Sans 14 pt vì font này hiển thị dấu chồng (`Ở`, `Ẵ`, `Ỡ`) cân hơn DejaVu Sans.
- Bề rộng ô co giãn theo độ dài chữ, từ 25 mm đến hết bề ngang trang, và các ô được xếp nối tiếp nhau. Các phần từ viết hoa, từ viết thường, ký tự đứng riêng, họ tên và ô viết lại nối nhau, không ngắt trang. Phần chữ thường mở đầu bằng dải đỏ cảnh báo đổi kiểu chữ.
- Mỗi trang có bốn ô định vị ở góc và mã QR `NVxx;p=<trang>;<mã đầu>-<mã cuối>`. Tờ hướng dẫn chi tiết in riêng một bản dùng chung.
- Mỗi phiếu dài 9–10 trang, giảm từ 19 trang ở thiết kế lưới cố định. In hai mặt thì mỗi người cần 5 tờ.

Mã mục gồm `W001–W300` cho từ, `C01–C38` cho ký tự đứng riêng và `N01–N20` cho họ tên. Bảng [phan\_cong\_v2.csv](261118_phieu_thu_mau_20_nguoi_viet/phieu_pdf/phan_cong_v2.csv) ghi mã mục, trang, vị trí ô và tọa độ vùng viết (mm, gốc góc trên-trái trang) để cắt ảnh và gán nhãn tự động. [phan\_cong.csv](261118_phieu_thu_mau_20_nguoi_viet/phan_cong.csv) cũng đã bỏ cột đợt và dùng cùng mã mục, nên hai bảng nối với nhau qua cặp `ma_nguoi_viet`, `ma_muc`.

### 2.2 Bổ sung 10 người viết NV21–NV30

Không còn script sinh 20 phiếu gốc, nên quy tắc phân công được suy ra từ dữ liệu và cài đặt lại trong [extend\_handwriting\_](../scripts/extend_handwriting_transcripts.py)[transcripts.py](http://transcripts.py).

- **Từ:** quota mỗi ký tự đích bằng một nửa quota của NV01–NV20. Mỗi người có 300 từ.
- **Nguồn từ:** lấy từ nhãn train VNOnDB và ViHTGen, chuyển sang chữ hoa khi ký tự đích là chữ hoa. Từ phải là một âm tiết tiếng Việt có vần hợp lệ, dài 2–7 ký tự và có tối đa một dấu thanh. Âm tiết tận cùng bằng `p`, `t`, `c` hoặc `ch` chỉ được mang dấu sắc hoặc nặng.
- **Vì sao cần lọc chính tả:** nhãn train có lỗi gõ lặp lại nhiều lần, ví dụ `ĐƯƠC` (203 ảnh), `NGƯƠI` (132 ảnh), `NGHIÊP` (14 ảnh). Bộ lọc cũng loại nhãn dính từ như `LÀNGƯỜI`.
- **Ngưỡng tần suất:** nhãn phải xuất hiện ít nhất 5 lần trong train. Khi ký tự có dưới 8 từ đạt ngưỡng này thì hạ xuống 2 lần.
- **Thứ tự ưu tiên:** chọn từ ít được dùng nhất trên toàn bộ phiếu trước, trong đó từ phổ biến trong train đứng trước. Một từ chỉ lặp trong cùng một phiếu khi ký tự đích quá hiếm.
- **Ký tự đứng riêng:** mỗi người có 37 hoặc 38 ký tự, ưu tiên ký tự đang có ít mẫu đứng riêng nhất.
- **Họ tên:** mỗi người có 20 họ tên viết hoa, ghép từ họ, tên đệm và tên của phiếu gốc. Mỗi họ tên phải chứa ký tự đích và không trùng với họ tên đã có.

Bản 20 người có chia đợt cũ được lưu nguyên trong [luu\_tru\_ban\_20\_nguoi\_co\_chia\_dot/](261118_phieu_thu_mau_20_nguoi_viet/luu_tru_ban_20_nguoi_co_chia_dot/). [README thư mục phiếu](261118_phieu_thu_mau_20_nguoi_viet/README.md) đã được cập nhật cho 30 người.

| Nhóm | Người viết | Lượt từ | Ký tự đứng riêng | Họ tên | Tổng mục | Nhãn từ khác nhau |
| --- | --- | --- | --- | --- | --- | --- |
| NV01–NV20 | 20 | 6.000 | 750 | 400 | 7.150 | 1.593 |
| NV21–NV30 | 10 | 3.000 | 375 | 200 | 3.575 | 1.459 |
| **Tổng** | **30** | **9.000** | **1.125** | **600** | **10.725** | **2.121** |

NV21–NV30 có 528 nhãn từ chưa xuất hiện ở NV01–NV20.

## 3. Nội dung phân công trên 30 phiếu

Số liệu mục này là **số phân công trên phiếu**, tức là số mẫu sẽ có nếu mỗi người viết đủ phiếu.

| Loại mẫu | Mỗi người | Tổng 30 người |
| --- | --- | --- |
| Từ (một ảnh mỗi từ) | 300 | 9.000 |
| Ký tự đứng riêng | 37–38 | 1.125 |
| Họ tên (một ảnh mỗi dòng) | 20 | 600 |
| **Tổng** | **357–358** | **10.725** |

Nếu cắt từng thành tố trong họ tên, 600 dòng họ tên cho thêm 1.917 ảnh từ. Tổng số lượt ký tự viết trên 30 phiếu là 37.678, không tính khoảng trắng.

### 3.1 Cách đếm

Cách đếm giống [báo cáo độ phủ 261118](261118_report_Do_phu_ky_tu_tieng_Viet_tap_huan_luyen.md#ph%E1%BA%A1m-vi-v%C3%A0-c%C3%A1ch-%C4%91%E1%BA%BFm). Mỗi mục trên phiếu (một từ, một ký tự đứng riêng hoặc một dòng họ tên) là một mẫu. Mỗi mẫu đóng góp tối đa 1 lần cho mỗi ký tự có trong nhãn. Ví dụ, `HUỲNH THỊ KIM KỶ` đóng góp 1 mẫu cho `Ỳ`, 1 cho `Ị` và 1 cho `Ỷ`.

Các cột được đọc như sau:

- **Mẫu chứa ký tự:** tính mọi mục có ký tự đó, kể cả khi ký tự không phải ký tự đích của mục.
- **Người viết:** số mã người viết có ít nhất một mẫu chứa ký tự.
- **Từ khác nhau:** chỉ tính nhãn từ, không tính họ tên.
- **Sau khi thu:** bằng số ảnh train hiện có cộng số mẫu chứa ký tự trên 30 phiếu.

### 3.2 Từ và nhãn

| Độ dài từ | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lượt từ | 1.959 | 3.265 | 2.722 | 881 | 161 | 10 | 2 |

Trong 2.121 nhãn từ, 325 nhãn chỉ xuất hiện một lần, 528 nhãn xuất hiện hai lần, và nhãn lặp nhiều nhất xuất hiện 35 lần. Các nhãn lặp nhiều đều thuộc ký tự có vốn từ hẹp: `MỸ`, `KỸ`, `VỸ` (`Ỹ`), `KỴ`, `TỴ`, `LỴ` (`Ỵ`), `tỵ`, `lỵ`, `mỵ` (`ỵ`), `SỸ`, `QUỸ`, `LUỸ`. Trong một phiếu, một từ lặp tối đa 2 lần ở NV21–NV30. Phiếu gốc có trường hợp lặp 4 lần, ví dụ `tỵ` ở NV01.

### 3.3 Đối chiếu với kế hoạch

| Yêu cầu trong kế hoạch | Kết quả trên 30 phiếu | Đánh giá |
| --- | --- | --- |
| Phủ 64 ký tự đích, gồm 43 vắng mặt, 11 rất ít mẫu và 10 sinh sai | Cả 64 ký tự có mẫu đứng riêng (14–18) và mẫu trong từ (69–412) | Đạt |
| Ngân sách 6.750 mẫu từ và ký tự đứng riêng | 10.125 mẫu theo ký tự đích, gấp 1,5 lần vì có 30 người thay vì 20 | Vượt |
| Vắng mặt: 12 riêng + 104 trong từ mỗi ký tự | 17–18 riêng, 156–172 trong từ | Đạt, gấp 1,5 lần |
| Rất ít mẫu: 10 riêng + 86–88 trong từ | 17–18 riêng, 129–412 trong từ | Đạt |
| Sinh sai: quota riêng 4–16, trong từ 46–82 | 14–18 riêng, 69–214 trong từ | Đạt, lệch ở `Ở` (xem dưới) |
| Mỗi ký tự có ít nhất 8 người viết | Cả 64 ký tự có đủ 30 người viết, cả trong từ lẫn đứng riêng gộp lại | Đạt |
| Ít nhất 8 từ khác nhau mỗi ký tự khi vốn từ cho phép | 63/64 ký tự đạt; `Ỹ` có 6 từ, `ỵ` có 8, `Ằ` có 9 | Đạt, `Ỹ` hết vốn từ |
| `Q` giữ cụm `QU`, thay đổi phần sau | 214 mẫu trong từ, 55 từ khác nhau, đều bắt đầu bằng `QU` | Đạt |
| `Ở` ưu tiên ngữ cảnh trong từ (82 mẫu) | 125 mẫu trong từ, 25 từ khác nhau | Đạt |
| `ẳ`, `ỡ`, `Q` cần thêm 16 mẫu đứng riêng | 18, 17 và 18 mẫu | Đạt |
| Họ tên phủ 53 chữ hoa vắng hoặc có 1–5 mẫu, cùng 6 chữ hoa sinh sai | Cả 59 chữ hoa đều là ký tự đích của 10–11 họ tên | Đạt |
| Giữ `Ả Á Â Ú À` làm đối chứng, quota bằng 0 | Không có quota, nhưng xuất hiện ngoài ý muốn trong 19–72 mẫu | Lệch |
| Nhóm đánh giá ít nhất 4 người viết ngoài train | Chưa bố trí; cả 30 phiếu đều là phiếu train | Chưa có |

Bốn ký tự chữ thường đích `ỵ`, `ẵ`, `ẳ`, `ỡ` không có trong họ tên vì họ tên viết hoa. Bốn ký tự này đã đủ quota qua từ và ký tự đứng riêng.

### 3.4 Số mẫu và người viết của từng ký tự đích

Cả 64 ký tự đích đều được **30/30 người viết** viết.

| Nhóm | Ký tự | Mẫu chứa ký tự | Đứng riêng | Trong từ | Từ khác nhau |
| --- | --- | --- | --- | --- | --- |
| Vắng mặt | 43 | 173–314 | 17–18 | 156–172 | 6–109 |
| Rất ít mẫu | 11 | 157–492 | 17–18 | 129–412 | 13–138 |
| Sinh sai theo quan sát | 10 | 86–279 | 14–18 | 69–214 | 13–86 |

Bảng chi tiết 64 ký tự đích

**Vắng mặt**

| Ký tự | Train hiện có | Kế hoạch 261118 (riêng / từ) | Mẫu chứa ký tự | Đứng riêng | Trong từ | Họ tên | Người viết | Từ khác nhau | Sau khi thu |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ỵ` | 0 | 12 / 104 | **173** | 17 | 156 | 0 | 30 | 8 | 173 |
| `Ã` | 0 | 12 / 104 | **195** | 18 | 156 | 21 | 30 | 35 | 195 |
| `Ạ` | 0 | 12 / 104 | **234** | 18 | 160 | 56 | 30 | 89 | 234 |
| `Ằ` | 0 | 12 / 104 | **184** | 18 | 156 | 10 | 30 | 9 | 184 |
| `Ắ` | 0 | 12 / 104 | **198** | 17 | 156 | 25 | 30 | 58 | 198 |
| `Ẳ` | 0 | 12 / 104 | **185** | 18 | 156 | 11 | 30 | 35 | 185 |
| `Ẵ` | 0 | 12 / 104 | **184** | 18 | 156 | 10 | 30 | 22 | 184 |
| `Ặ` | 0 | 12 / 104 | **190** | 18 | 156 | 16 | 30 | 27 | 190 |
| `Ẩ` | 0 | 12 / 104 | **187** | 17 | 156 | 14 | 30 | 25 | 187 |
| `Ẫ` | 0 | 12 / 104 | **186** | 17 | 157 | 12 | 30 | 18 | 186 |
| `È` | 0 | 12 / 104 | **184** | 18 | 156 | 10 | 30 | 19 | 184 |
| `É` | 0 | 12 / 104 | **185** | 18 | 157 | 10 | 30 | 29 | 185 |
| `Ẻ` | 0 | 12 / 104 | **187** | 18 | 156 | 13 | 30 | 63 | 187 |
| `Ẽ` | 0 | 12 / 104 | **186** | 18 | 156 | 12 | 30 | 33 | 186 |
| `Ẹ` | 0 | 12 / 104 | **184** | 18 | 156 | 10 | 30 | 12 | 184 |
| `Ê` | 0 | 12 / 104 | **216** | 17 | 159 | 40 | 30 | 109 | 216 |
| `Ế` | 0 | 12 / 104 | **202** | 18 | 159 | 25 | 30 | 74 | 202 |
| `Ễ` | 0 | 12 / 104 | **188** | 17 | 156 | 15 | 30 | 11 | 188 |
| `Ì` | 0 | 12 / 104 | **202** | 17 | 156 | 29 | 30 | 35 | 202 |
| `Ỉ` | 0 | 12 / 104 | **184** | 17 | 156 | 11 | 30 | 11 | 184 |
| `Ị` | 0 | 12 / 104 | **314** | 18 | 156 | 140 | 30 | 26 | 314 |
| `Ò` | 0 | 12 / 104 | **185** | 17 | 156 | 12 | 30 | 31 | 185 |
| `Ỏ` | 0 | 12 / 104 | **186** | 17 | 156 | 13 | 30 | 19 | 186 |
| `Õ` | 0 | 12 / 104 | **192** | 18 | 156 | 18 | 30 | 42 | 192 |
| `Ổ` | 0 | 12 / 104 | **192** | 18 | 156 | 18 | 30 | 24 | 192 |
| `Ỗ` | 0 | 12 / 104 | **192** | 18 | 156 | 18 | 30 | 16 | 192 |
| `Ộ` | 0 | 12 / 104 | **187** | 18 | 156 | 13 | 30 | 47 | 187 |
| `Ờ` | 0 | 12 / 104 | **202** | 17 | 172 | 13 | 30 | 39 | 202 |
| `Ớ` | 0 | 12 / 104 | **199** | 17 | 171 | 11 | 30 | 39 | 199 |
| `Ỡ` | 0 | 12 / 104 | **185** | 18 | 156 | 11 | 30 | 16 | 185 |
| `Ợ` | 0 | 12 / 104 | **196** | 17 | 168 | 11 | 30 | 40 | 196 |
| `Ù` | 0 | 12 / 104 | **201** | 18 | 156 | 27 | 30 | 42 | 201 |
| `Ũ` | 0 | 12 / 104 | **200** | 18 | 156 | 26 | 30 | 13 | 200 |
| `Ụ` | 0 | 12 / 104 | **191** | 18 | 156 | 17 | 30 | 35 | 191 |
| `Ừ` | 0 | 12 / 104 | **183** | 17 | 156 | 10 | 30 | 15 | 183 |
| `Ứ` | 0 | 12 / 104 | **203** | 18 | 156 | 29 | 30 | 37 | 203 |
| `Ữ` | 0 | 12 / 104 | **201** | 18 | 156 | 27 | 30 | 15 | 201 |
| `Ự` | 0 | 12 / 104 | **185** | 17 | 156 | 12 | 30 | 20 | 185 |
| `Ỳ` | 0 | 12 / 104 | **196** | 18 | 156 | 22 | 30 | 12 | 196 |
| `Ý` | 0 | 12 / 104 | **188** | 18 | 157 | 13 | 30 | 26 | 188 |
| `Ỷ` | 0 | 12 / 104 | **184** | 17 | 156 | 11 | 30 | 13 | 184 |
| `Ỹ` | 0 | 12 / 104 | **194** | 18 | 156 | 20 | 30 | 6 | 194 |
| `Ỵ` | 0 | 12 / 104 | **183** | 17 | 156 | 10 | 30 | 16 | 183 |

**Rất ít mẫu**

| Ký tự | Train hiện có | Kế hoạch 261118 (riêng / từ) | Mẫu chứa ký tự | Đứng riêng | Trong từ | Họ tên | Người viết | Từ khác nhau | Sau khi thu |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Ă` | 1 | 10 / 88 | **205** | 18 | 132 | 55 | 30 | 45 | 206 |
| `Í` | 1 | 10 / 88 | **167** | 17 | 133 | 17 | 30 | 39 | 168 |
| `Ĩ` | 1 | 10 / 88 | **162** | 17 | 133 | 12 | 30 | 13 | 163 |
| `Ó` | 1 | 10 / 88 | **163** | 18 | 132 | 13 | 30 | 55 | 164 |
| `Ọ` | 1 | 10 / 86 | **207** | 18 | 129 | 60 | 30 | 36 | 208 |
| `Ồ` | 1 | 10 / 86 | **183** | 18 | 129 | 36 | 30 | 31 | 184 |
| `Ố` | 1 | 10 / 86 | **176** | 18 | 131 | 27 | 30 | 70 | 177 |
| `Ử` | 1 | 10 / 86 | **157** | 17 | 129 | 11 | 30 | 15 | 158 |
| `Ậ` | 2 | 10 / 88 | **182** | 18 | 135 | 29 | 30 | 63 | 184 |
| `Ầ` | 4 | 10 / 88 | **179** | 18 | 133 | 28 | 30 | 40 | 183 |
| `Ư` | 4 | 10 / 88 | **492** | 18 | 412 | 62 | 30 | 138 | 496 |

**Có ảnh huấn luyện, mẫu sinh sai theo quan sát**

| Ký tự | Train hiện có | Kế hoạch 261118 (riêng / từ) | Mẫu chứa ký tự | Đứng riêng | Trong từ | Họ tên | Người viết | Từ khác nhau | Sau khi thu |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Ở` | 10 | 4 / 82 | **150** | 14 | 125 | 11 | 30 | 25 | 160 |
| `ẵ` | 14 | 12 / 58 | **105** | 18 | 87 | 0 | 30 | 14 | 119 |
| `Ấ` | 39 | 12 / 58 | **137** | 17 | 91 | 29 | 30 | 66 | 176 |
| `Ề` | 18 | 12 / 58 | **115** | 17 | 88 | 10 | 30 | 43 | 133 |
| `Ể` | 18 | 12 / 58 | **116** | 18 | 87 | 11 | 30 | 23 | 134 |
| `Ệ` | 18 | 12 / 58 | **141** | 18 | 91 | 32 | 30 | 86 | 159 |
| `Ủ` | 18 | 12 / 58 | **117** | 18 | 87 | 12 | 30 | 23 | 135 |
| `ẳ` | 108 | 16 / 46 | **87** | 18 | 69 | 0 | 30 | 25 | 195 |
| `ỡ` | 57 | 16 / 46 | **86** | 17 | 69 | 0 | 30 | 13 | 143 |
| `Q` | 266 | 16 / 46 | **279** | 18 | 214 | 47 | 30 | 55 | 545 |

### 3.5 Các ký tự còn lại

**Chữ hoa ngoài nhóm đích.** Cả 25 chữ hoa còn lại đều xuất hiện trên phiếu, do là chữ liền kề trong từ hoặc trong họ tên. 19 chữ hoa không dấu có 135–3.775 mẫu và đủ 30 người viết. Các chữ hoa có dấu ít mẫu train nhất (`À`, `Á`, `Ả`, `Â`, `Ú`, `Ô`, `Ơ`) có 19–72 mẫu từ 13–28 người viết.

| Ký tự | Train hiện có | Mẫu chứa ký tự | Người viết | Sau khi thu |
| --- | --- | --- | --- | --- |
| `A` | 183 | 546 | 30 | 729 |
| `À` | 17 | 72 | 27 | 89 |
| `Á` | 66 | 19 | 13 | 85 |
| `Ả` | 42 | 37 | 22 | 79 |
| `Â` | 36 | 61 | 28 | 97 |
| `B` | 752 | 548 | 30 | 1.300 |
| `C` | 1.338 | 1.479 | 30 | 2.817 |
| `D` | 339 | 434 | 30 | 773 |
| `Đ` | 653 | 681 | 30 | 1.334 |
| `E` | 366 | 19 | 13 | 385 |
| `G` | 262 | 2.063 | 30 | 2.325 |
| `H` | 953 | 3.106 | 30 | 4.059 |
| `I` | 205 | 1.347 | 30 | 1.552 |
| `K` | 686 | 590 | 30 | 1.276 |
| `L` | 718 | 880 | 30 | 1.598 |
| `M` | 837 | 1.163 | 30 | 2.000 |
| `N` | 1.531 | 3.775 | 30 | 5.306 |
| `O` | 186 | 289 | 30 | 475 |
| `Ô` | 118 | 49 | 26 | 167 |
| `Ơ` | 18 | 66 | 27 | 84 |
| `P` | 674 | 475 | 30 | 1.149 |
| `R` | 37 | 554 | 30 | 591 |
| `S` | 421 | 272 | 30 | 693 |
| `T` | 1.943 | 2.222 | 30 | 4.165 |
| `U` | 119 | 1.301 | 30 | 1.420 |
| `Ú` | 20 | 19 | 15 | 39 |
| `V` | 929 | 555 | 30 | 1.484 |
| `X` | 187 | 135 | 30 | 322 |
| `Y` | 46 | 278 | 30 | 324 |

**Chữ thường ngoài nhóm đích.** Mỗi phiếu chỉ có 11–15 từ viết thường, đều được chọn cho bốn ký tự `ỵ`, `ẵ`, `ẳ`, `ỡ`. Vì vậy 60 chữ thường khác không có mẫu, gồm mọi nguyên âm thường còn lại (`a`, `ê`, `ơ`, `ỳ`, `ỷ`...). 21 phụ âm và nguyên âm thường có mẫu nhờ đi kèm trong từ. Đây không phải lỗ hổng so với kế hoạch: các chữ thường này đã có ít nhất 41 ảnh train (`ỷ` 41, `ỳ` 79, `õ` 117) và không thuộc nhóm cần thu.

Chữ thường có mẫu trên phiếu

| Ký tự | Train hiện có | Mẫu chứa ký tự | Người viết |
| --- | --- | --- | --- |
| `b` | 3.774 | 20 | 17 |
| `c` | 17.152 | 17 | 15 |
| `d` | 1.978 | 12 | 12 |
| `đ` | 7.885 | 25 | 18 |
| `g` | 16.695 | 116 | 30 |
| `h` | 26.640 | 85 | 29 |
| `i` | 17.849 | 6 | 6 |
| `k` | 4.200 | 41 | 22 |
| `l` | 5.287 | 56 | 21 |
| `m` | 8.019 | 42 | 24 |
| `n` | 34.887 | 166 | 30 |
| `o` | 5.717 | 9 | 7 |
| `p` | 3.656 | 5 | 5 |
| `q` | 1.444 | 1 | 1 |
| `r` | 4.868 | 22 | 15 |
| `s` | 2.659 | 17 | 17 |
| `t` | 17.136 | 84 | 29 |
| `u` | 9.147 | 41 | 10 |
| `ư` | 5.380 | 16 | 13 |
| `v` | 5.174 | 12 | 10 |
| `x` | 1.463 | 2 | 2 |

## 4. Kết quả thu 19/30 phiếu

Số liệu thực tế lấy từ [REPORT.md](http://REPORT.md) của bộ dữ liệu đã xử lý. Số theo ký tự đích được tính từ [phan\_cong.csv](261118_phieu_thu_mau_20_nguoi_viet/phan_cong.csv) cho 19 phiếu đã thu. Hai nguồn gần như khớp nhau: phần từ có 5.680 ảnh trên 5.700 mục được giao, phần ký tự đứng riêng đủ 713/713.

**Phiếu đã thu:** NV01, NV02, NV04, NV08–NV17, NV19, NV22, NV23, NV24, NV27, NV28.

**Phiếu còn thiếu:** NV03, NV05, NV06, NV07, NV18, NV20, NV21, NV25, NV26, NV29, NV30.

### 4.1 Số mẫu

| Hạng mục | Phân công 30 phiếu | Đã thu | Còn lại |
| --- | --- | --- | --- |
| Phiếu (người viết) | 30 | 19 | 11 |
| Từ (W) | 9.000 | 5.680 | khoảng 3.300 |
| Ký tự đứng riêng (C) | 1.125 | 713 | 412 |
| Dòng họ tên (N) | 600 | 380 dòng, cắt thành 1.207 ảnh từ | 220 dòng |
| **Ảnh trong tập chuẩn** |  | **7.600** |  |

Mỗi người viết có 394–405 ảnh. 20 mẫu viết khác transcript được tách ra nhóm riêng, không đưa vào tập chuẩn. 204 mẫu vẫn nằm trong tập chuẩn nhưng có cờ chất lượng: 136 mẫu viết đè và 68 mẫu dấu chưa chắc, trong đó 4 mẫu mang cả hai cờ.

### 4.2 Mức đạt so với ngân sách kế hoạch

Bảng chỉ tính mẫu từ và mẫu ký tự đứng riêng, theo phân công trên 19 phiếu đã thu.

| Nhóm | Ký tự | Ngân sách | 19 phiếu đã thu | Đạt | Khi đủ 30 phiếu |
| --- | --- | --- | --- | --- | --- |
| Vắng mặt | 43 | 4.988 | 4.727 | 95% | 7.465 |
| Rất ít mẫu | 11 | 1.070 | 1.033 | 97% | 1.635 |
| Mẫu sinh sai | 10 | 692 | 653 | 94% | 1.025 |
| **Tổng** | **64** | **6.750** | **6.413** | **95%** | **10.125** |

- Cả 64 ký tự đích có đủ 19 người viết. Mỗi ký tự có 54–178 mẫu chứa nó.
- Thấp nhất so với quota là `ỡ` (54/62), `Q` (55/62), `ẳ` (57/62) và `Ề` (63/70). Khi có thêm 11 phiếu, mọi ký tự đều vượt quota.
- 19 phiếu đã vượt ngân sách đợt 1 (3.575 mẫu) gần 1,8 lần, nên có thể đánh giá đợt 1 ngay mà không cần chờ đủ 30 phiếu.

### 4.3 Độ phủ thực tế

- **Chữ hoa: 89/89.** Mỗi tổ hợp nguyên âm và dấu thanh có khoảng 100–130 mẫu. Các chữ hoa ít mẫu là `Ú` (12), `Á` (13), `E` (14), `Ả` (30), `Ô` (33), `Â` (37), `Ơ` (39), `À` (45). Trong số này, `Ả Á Â Ú À` là nhóm đối chứng không có quota; `E`, `Ô`, `Ơ` đã có 18–366 ảnh train và không thuộc nhóm đích.
- **Chữ thường: 24/89.** Có 4 chữ thường đích (`ỵ` 109, `ẵ` 65, `ẳ` 57, `ỡ` 54), cùng các phụ âm và nguyên âm đi kèm trong từ. 65 chữ thường còn lại không có mẫu. Kế hoạch không nhắm các chữ này, vì chúng đã có ít nhất 41 ảnh train.
- **Từ vựng:** 2.048 từ khác nhau, trung bình 3,1 ký tự mỗi từ.

## 5. Vấn đề tồn đọng

1. **Nhóm đối chứng bị lẫn mẫu.** `Ả Á Â Ú À` không có quota, nhưng 19 phiếu đã thu có 12–45 mẫu chứa chúng, và khi đủ 30 phiếu sẽ là 19–72 mẫu. Đa số đến từ họ tên như `BẢO`, `THẢO`, `ÁNH`, `XUÂN`, `TÚ`, `THÀNH`. Cần đánh dấu và lọc các mẫu này khi đánh giá đối chứng. Với 11 phiếu chưa thu, có thể đổi các họ tên này sang thành tố khác.
2. **Chưa có nhóm đánh giá ngoài train.** Kế hoạch cần ít nhất 4 người viết, viết ký tự đơn và các từ khác với từ đã thu. Cách đúng yêu cầu là sinh thêm 4 phiếu đánh giá có danh sách từ riêng.
3. **Nhãn **`LÀNGƯỜI`** bị sai.** Mục NV01 `W222` đã loại khỏi tập chuẩn. NV02 đã thu; NV18 chưa thu nên cần sửa trước khi in, ví dụ thành `NGƯỜI` hoặc `LƯỜI`.
4. **Lệch nhỏ ở phân công.** `Ở` có 14 mẫu đứng riêng thay vì 4. `Ỹ` chỉ có 6 từ khác nhau vì vốn từ hợp lệ rất hẹp (`MỸ`, `KỸ`, `VỸ`, `SỸ`, `QUỸ`, `LUỸ`), nên cần đo riêng khi đánh giá ngữ cảnh.
5. **Chất lượng ảnh.** 204 mẫu gắn cờ có thể lọc theo `flags` khi cần dữ liệu sạch. Một số dấu viết sát mép trên của ô bị cắt mất vài pixel, hay gặp ở NV14 và NV23.

## 6. Việc tiếp theo

1. Sửa nhãn `LÀNGƯỜI` trong NV18, rồi thu nốt 11 phiếu còn lại.
2. Fine-tune thử bằng 7.600 mẫu hiện có. Chia train/val theo người viết, và lọc các mẫu chứa nhóm đối chứng khi đo hiệu quả.
3. Sinh 4 phiếu đánh giá có danh sách từ riêng. Chấm checkpoint gốc và checkpoint sau fine-tune trên cùng bộ style tham chiếu.
4. Dựa vào kết quả đánh giá để phân bổ 11 phiếu còn lại vào các ký tự hoặc ngữ cảnh vẫn sai.

## Tái lập

```
python scripts/extend_handwriting_transcripts.py --start 21 --count 10   # đã chạy, seed 261119
python scripts/make_handwriting_forms.py

```

Số liệu trong báo cáo được tính từ [phan\_cong\_v2.csv](261118_phieu_thu_mau_20_nguoi_viet/phieu_pdf/phan_cong_v2.csv). Cột train lấy từ [bảng đầy đủ 178 ký tự](261118_report_Do_phu_ky_tu_tieng_Viet_tap_huan_luyen.md#b%E1%BA%A3ng-%C4%91%E1%BA%A7y-%C4%91%E1%BB%A7-178-k%C3%BD-t%E1%BB%B1). Nhãn train dùng cho NV21–NV30 đọc từ `VNOnDB_ViHTGen_HAT2023/train.h5` theo cách chuẩn hóa NFC của [loader VATr++](../data/vietnamese.py).
