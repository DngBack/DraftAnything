# Handwriting detection và transcription

Đọc và gán nhãn trực tiếp bằng khả năng thị giác của assistant. Không chạy OCR, không gọi mô hình hay dịch vụ ngoài. Pillow chỉ dùng crop, vẽ khung và xuất ảnh.

- `detections.json`: toàn bộ vùng chữ và dấu tick, kích thước ảnh và SHA-256 nguồn.
- `annotations/*.json`: kết quả riêng từng ảnh.
- `transcriptions.csv`: bảng vùng chữ, tọa độ và bản đọc UTF-8.
- `crops/*.png`: crop nguyên bản theo khung, chưa tách nền/chữ in.
- `annotated/*.jpg`: ảnh có khung và số thứ tự; xanh lá = chữ đọc rõ, cam = cần kiểm tra, xanh dương = dấu tick.
- `index.html`: mở bằng trình duyệt để đối chiếu crop với transcription.
- `generate.py`: dữ liệu gán nhãn cố định và mã tái xuất; không phải detector tự động cho ảnh mới.

Tọa độ pixel trên ảnh gốc, gốc ở góc trên trái: `[left, top, right, bottom]`, cạnh phải/dưới exclusive. Khung theo dòng hoặc trường đơn; trường nhiều dòng có nhiều vùng chung tên `field`, theo thứ tự dòng. Giữ dấu tiếng Việt và các con số nhìn thấy, không suy diễn sửa dữ liệu theo nghiệp vụ. Các dấu phân cách ngày được chuẩn hóa thành `/`. Các dấu tick có `transcription: null` và `mark_value: checked`.

Đây là nhãn thị giác thủ công, không có confidence xác suất được hiệu chuẩn. `reading_certainty` chỉ là nhận xét của người đọc; `needs_review` và `note` chỉ ra các trường mơ hồ. Có thể còn sai sót chưa phát hiện. Nét chữ, dấu chấm dòng kẻ và chữ in đôi khi giao nhau; crop không phải mask chỉ chứa nét viết tay. Chữ mờ xuyên mặt sau và chữ in sẵn không được gán nhãn. Các trường số ngắn hoặc tiền bằng số không khớp tiền bằng chữ được giữ nguyên.

Tái xuất: `python generate.py --source /path/to/giay-rut-tien --output /path/to/detections`
