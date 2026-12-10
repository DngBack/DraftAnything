# Form rút tiền đã điền chữ viết tay sinh bởi VATr++

Mỗi form trống trong `../blank_forms_viteraser` có một mẫu đã điền.

## Kết quả

- `<form>_filled.png`: form đã điền, 1280×960, cùng kích thước ảnh gốc.
- `<form>_comparison.jpg`: ảnh gốc, form trống và form đã điền đặt cạnh nhau.
- `fields/`: ảnh grayscale 32 px của từng dòng sinh ra, trước khi scale và tô màu.
- `style_support/<form>_support.png`: 15 ảnh style (bộ support chính) cắt từ chữ viết tay trên form gốc.
- `run.json`: checkpoint và SHA-256, nội dung từng trường, bbox, scale, dòng kẻ dò được, kết quả OCR của từng từ.

## Cách sinh

1. **Checkpoint:** `runs/weights_upload_261114/component_176500_generator.pth`, step 176.500. Đây là checkpoint tốt nhất theo các report 15–17/11/2026: các bản 250k và pilot content-first không vượt bản này.
2. **Vị trí trường:** lấy từ bbox trong `../detections/detections.json`. Trường có nhiều bbox được chia từ theo từng dòng.
3. **Nội dung:** dữ liệu giả lập, khác dữ liệu trên form gốc, nằm trong `FORM_CONTENT` của script. Số tiền bằng số khớp với bằng chữ. Ngày, địa chỉ, nơi cấp và chi nhánh nhất quán với nhau.
4. **Style:** lấy nét viết tay trên chính form gốc. Mực được tách bằng hiệu giữa ảnh gốc và form trống, cách này dùng được cho mực hồng, xanh hay đen. Dòng kẻ bị loại bỏ, phần còn lại tách thành từng từ, rồi lấy mẫu 15 ảnh làm support.
5. **Sinh chữ:**
   - Mỗi từ được sinh riêng. Cuối mỗi token có thêm một dấu cách làm ký tự đệm, rồi cắt bỏ ô 16 px của ký tự đó. Nếu không có ký tự đệm, chữ cuối token bị méo, ví dụ `000` thành "aul".
   - Số được sinh theo nhóm phân cách: `3.` `500.` `000`, `08/` `10/` `2025`.
   - Mỗi mảnh được thử với 8 bộ support khác nhau của cùng người viết. Bản được chọn là bản mà `benchmark_ocr.pth` đọc khớp nhất.
6. **Căn chỉnh:** dòng kẻ (hoặc viền ô) được dò trên form trống. Baseline đo trên ảnh sinh được đặt sát dòng kẻ. Chiều cao chữ theo bbox, được giới hạn trong khoảng cách giữa hai dòng kẻ và theo mức trung vị của form. Chữ tự thu nhỏ nếu rộng hơn khung. Màu mực đo trên nét viết tay của form gốc.

Tái lập (khoảng 10 giây trên GPU):

```bash
cd VATr-pp
/home/giaphk/SpiS-GAN/.venv/bin/python scripts/fill_blank_forms.py --output data/giay-rut-tien/filled_forms_vatrpp
```

Tham số: `--candidates N` (đặt 1 để tắt rerank), `--seed`, `--checkpoint`.

## Giới hạn đã biết

- OCR rerank dùng chính OCR proxy của dự án nên chưa phải đánh giá độc lập. OCR này có thể chấm đúng cho những từ trông chưa đẹp.
- Model vẽ dấu `/` kém, nên ngày tháng dễ trông giống `08110/2025`. Dấu `,` dính liền chữ.
- Chữ hoa hiếm và cụm `Th` ở đầu từ hay sinh sai (ví dụ `Thị` thành `Phị`), nên nội dung mẫu đã tránh dùng `Thị` và `Quang`. Một số dấu thanh vẫn có thể lệch.
- Dấu tick ở các ô chọn (VND, phí trong/ngoài) chưa được điền vì đây không phải nội dung chữ.
- Form trống có sẵn vài vết xoá ViTEraser còn sót (chấm mờ). Script không xử lý các vết này.
