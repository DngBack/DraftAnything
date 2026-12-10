# Phiếu thu ảnh thật cho 30 người viết

Giao một phiếu NV01–NV30 cho mỗi người viết. Mỗi người chép toàn bộ phiếu, không chia đợt. Một phiếu gồm 300 từ (từ viết hoa trước, từ viết thường sau), 37–38 ký tự đứng riêng và 20 họ tên viết hoa.

| Nhóm | Người viết | Lượt từ | Ký tự đứng riêng | Họ tên | Tổng mục |
| --- | ---: | ---: | ---: | ---: | ---: |
| NV01–NV20 (gốc) | 20 | 6.000 | 750 | 400 | 7.150 |
| NV21–NV30 (bổ sung) | 10 | 3.000 | 375 | 200 | 3.575 |
| Tổng | 30 | 9.000 | 1.125 | 600 | 10.725 |

Toàn bộ 30 phiếu có 2.121 nhãn từ khác nhau và 600 họ tên không trùng nhau.

## In và phát phiếu

- [Phiếu PDF](phieu_pdf/) `NVxx.pdf`: mỗi phiếu 9–10 trang A4. In hai mặt thì mỗi người cần 5 tờ.
- [Tờ hướng dẫn](phieu_pdf/huong_dan.pdf): in một bản dùng chung.
- Mỗi ô có mã mục (W001–W300 cho từ, C01–C38 cho ký tự đứng riêng, N01–N20 cho họ tên), chữ mẫu trên dải xám và khung trắng để viết. Bốn ô vuông đen ở góc và mã QR (`NVxx;p=<trang>;<mã đầu>-<mã cuối>`) dùng để căn và nhận trang khi scan.

## Bảng dữ liệu

- [phan_cong.csv](phan_cong.csv): phân công cho cả 30 người, mỗi dòng là một mục theo đúng thứ tự trên phiếu. Các cột: `ma_nguoi_viet`, `ma_muc` (`W001–W300`, `C01–C38`, `N01–N20`), `loai` (word/single/name), `phan` (upper/lower/single/name), `stt`, `ky_tu_dich`, `nhan`. Không còn cột đợt.
- [phieu_pdf/phan_cong_v2.csv](phieu_pdf/phan_cong_v2.csv): mỗi dòng là một ô trên phiếu PDF, gồm `ma_muc`, `trang`, `o_tren_trang` và tọa độ vùng viết `x0_mm, y0_mm, x1_mm, y1_mm` (mm, gốc góc trên-trái trang A4), dùng để cắt ảnh và gán nhãn tự động. Khóa nối với `phan_cong.csv` là cặp `ma_nguoi_viet`, `ma_muc`.

Nhãn phân biệt chữ hoa và chữ thường. Các từ được chọn từ nhãn train VNOnDB và ViHTGen cùng các ví dụ bổ sung. Các ký tự có dưới 8 từ khác nhau (Ỳ, Ỵ, ỵ, Ỹ...) được lặp từ để đủ quota.

Với NV21–NV30, quota mỗi ký tự đích bằng một nửa quota của NV01–NV20. Mỗi từ phải là một âm tiết tiếng Việt viết đúng chính tả, xuất hiện ít nhất 5 lần trong train (hạ xuống 2 lần với ký tự hiếm). Ký tự đứng riêng được chọn để bù cho các ký tự đang thiếu mẫu. Họ tên được ghép mới từ họ, tên đệm và tên của phiếu gốc.

## Sinh lại

```
python scripts/extend_handwriting_transcripts.py --start 31 --count 10   # thêm người viết (tùy chọn)
python scripts/make_handwriting_forms.py                                  # PDF + phan_cong_v2.csv + NVxx.md + txt
```

Cần `reportlab`, `qrcode` và `h5py`. Bản 20 người có chia đợt cũ được lưu trong [luu_tru_ban_20_nguoi_co_chia_dot/](luu_tru_ban_20_nguoi_co_chia_dot/).

## Phiếu từng người

| | | | | |
| --- | --- | --- | --- | --- |
| [NV01](NV01.md) · [PDF](phieu_pdf/NV01.pdf) · [TXT](txt/NV01.txt) | [NV02](NV02.md) · [PDF](phieu_pdf/NV02.pdf) · [TXT](txt/NV02.txt) | [NV03](NV03.md) · [PDF](phieu_pdf/NV03.pdf) · [TXT](txt/NV03.txt) | [NV04](NV04.md) · [PDF](phieu_pdf/NV04.pdf) · [TXT](txt/NV04.txt) | [NV05](NV05.md) · [PDF](phieu_pdf/NV05.pdf) · [TXT](txt/NV05.txt) |
| [NV06](NV06.md) · [PDF](phieu_pdf/NV06.pdf) · [TXT](txt/NV06.txt) | [NV07](NV07.md) · [PDF](phieu_pdf/NV07.pdf) · [TXT](txt/NV07.txt) | [NV08](NV08.md) · [PDF](phieu_pdf/NV08.pdf) · [TXT](txt/NV08.txt) | [NV09](NV09.md) · [PDF](phieu_pdf/NV09.pdf) · [TXT](txt/NV09.txt) | [NV10](NV10.md) · [PDF](phieu_pdf/NV10.pdf) · [TXT](txt/NV10.txt) |
| [NV11](NV11.md) · [PDF](phieu_pdf/NV11.pdf) · [TXT](txt/NV11.txt) | [NV12](NV12.md) · [PDF](phieu_pdf/NV12.pdf) · [TXT](txt/NV12.txt) | [NV13](NV13.md) · [PDF](phieu_pdf/NV13.pdf) · [TXT](txt/NV13.txt) | [NV14](NV14.md) · [PDF](phieu_pdf/NV14.pdf) · [TXT](txt/NV14.txt) | [NV15](NV15.md) · [PDF](phieu_pdf/NV15.pdf) · [TXT](txt/NV15.txt) |
| [NV16](NV16.md) · [PDF](phieu_pdf/NV16.pdf) · [TXT](txt/NV16.txt) | [NV17](NV17.md) · [PDF](phieu_pdf/NV17.pdf) · [TXT](txt/NV17.txt) | [NV18](NV18.md) · [PDF](phieu_pdf/NV18.pdf) · [TXT](txt/NV18.txt) | [NV19](NV19.md) · [PDF](phieu_pdf/NV19.pdf) · [TXT](txt/NV19.txt) | [NV20](NV20.md) · [PDF](phieu_pdf/NV20.pdf) · [TXT](txt/NV20.txt) |
| [NV21](NV21.md) · [PDF](phieu_pdf/NV21.pdf) · [TXT](txt/NV21.txt) | [NV22](NV22.md) · [PDF](phieu_pdf/NV22.pdf) · [TXT](txt/NV22.txt) | [NV23](NV23.md) · [PDF](phieu_pdf/NV23.pdf) · [TXT](txt/NV23.txt) | [NV24](NV24.md) · [PDF](phieu_pdf/NV24.pdf) · [TXT](txt/NV24.txt) | [NV25](NV25.md) · [PDF](phieu_pdf/NV25.pdf) · [TXT](txt/NV25.txt) |
| [NV26](NV26.md) · [PDF](phieu_pdf/NV26.pdf) · [TXT](txt/NV26.txt) | [NV27](NV27.md) · [PDF](phieu_pdf/NV27.pdf) · [TXT](txt/NV27.txt) | [NV28](NV28.md) · [PDF](phieu_pdf/NV28.pdf) · [TXT](txt/NV28.txt) | [NV29](NV29.md) · [PDF](phieu_pdf/NV29.pdf) · [TXT](txt/NV29.txt) | [NV30](NV30.md) · [PDF](phieu_pdf/NV30.pdf) · [TXT](txt/NV30.txt) |
