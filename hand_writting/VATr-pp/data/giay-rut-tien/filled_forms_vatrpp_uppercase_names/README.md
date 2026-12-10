# Sample form rút tiền với tên người viết IN HOA có dấu

Mỗi form có 3 sample (`<form>_0N_filled.png`), tổng cộng 12. Tên chủ tài khoản và người lĩnh tiền viết in hoa. Các trường còn lại cũng là dữ liệu giả lập mới:
- Số tiền bằng chữ được sinh tự động từ số tiền bằng số.
- Phường/xã, quận/huyện, tỉnh, chi nhánh và nơi cấp khớp nhau theo đơn vị hành chính trước sáp nhập 2025.
- Ngày tháng hợp lệ.

## Chọn tên

Script sàng lọc từng họ, tên đệm và tên in hoa bằng style của cả 4 form. Kết quả nằm trong `screening/name_screening_*.png` và `screening/name_screening.json`.

1. **Tự động:** giữ từ mà OCR benchmark đọc đúng ở cả 4 form, với CTC ≤ 0,3.
2. **Xem bằng mắt:**
   - Loại `PHẠM HÀ BÙI ĐẶNG QUÂN QUANG TUẤN XUÂN VĂN`: mất dấu, chữ Q bị nhòe mực, hoặc lẫn chữ thường.
   - Nhận lại `HOÀNG TRƯỜNG DŨNG CƯỜNG HẰNG BÌNH THẮNG SƠN CAO`: nhìn đẹp nhưng OCR đọc sai dấu.
3. **Ghép tên theo giới tính** (tên đệm và tên nam / nữ).

Các từ được giữ:
- **Họ:** NGUYỄN TRẦN LÊ HOÀNG PHAN HỒ DƯƠNG ĐINH MAI LƯƠNG CAO
- **Đệm nam:** MINH THANH HOÀI GIA BẢO TRUNG ANH
- **Tên nam:** AN ANH BÌNH CƯỜNG DŨNG DƯƠNG HẢI HIẾU HOÀNG HÙNG HUY KHÁNH LONG MINH NAM PHONG SƠN THẮNG TRƯỜNG VINH TRUNG
- **Đệm nữ:** THU THANH HOÀI KIM HỒNG MINH BẢO ANH
- **Tên nữ:** ANH GIANG HƯƠNG LAN LINH MAI NGÂN NHUNG PHƯƠNG THẢO TRANG HẰNG HOA

Không dùng được: THỊ, HUỲNH, VŨ, VÕ, ĐỖ, NGÔ, LÝ, TRỊNH, QUỐC, ĐỨC, HỮU, NGỌC, TÚ, YẾN, LỘC…

## Style

Dùng style đã chọn cho từng form ở `../filled_forms_vatrpp_v2/run.json`: crop sạch từ chính form gốc, bộ crop và độ đậm nét được chọn theo OCR. LPBank và Vietcombank dùng nét mảnh; BIDV và Techcombank giữ độ đậm gốc.

Tái lập:

```bash
cd VATr-pp
/home/giaphk/SpiS-GAN/.venv/bin/python scripts/fill_forms_uppercase_names.py --samples 3 \
  --reject "PHẠM,HÀ,BÙI,ĐẶNG,QUÂN,QUANG,TUẤN,XUÂN,VĂN" \
  --accept "HOÀNG,TRƯỜNG,DŨNG,CƯỜNG,HẰNG,BÌNH,THẮNG,SƠN,CAO"
```

Đổi `--seed` để sinh bộ khác, `--samples N` để đổi số sample mỗi form.

Giới hạn còn lại: dấu `/` trong ngày tháng vẫn giống số `1`, dấu `,` dính liền chữ, và một số chữ thường như "trả nợ" bị lệch dòng.
