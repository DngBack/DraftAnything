# Delegation Privacy — quyền riêng tư khi ủy quyền cho LLM

Người dùng giao cho LLM (hoặc agent/VLM) một tác vụ kèm dữ liệu cá nhân: văn bản, screenshot, PDF, ảnh. Câu hỏi nghiên cứu: mô hình có **chỉ dùng và chỉ để lộ những gì tác vụ cần** không, và có tôn trọng policy theo từng dữ kiện/người hay không.

Giai đoạn đầu: **phân tích bộ dữ liệu** để biết benchmark nào đo hành vi nào, nhãn ở mức nào, có tải được không, và còn thiếu gì.

## Tài liệu

- [Tổng quan và phân tích bộ dữ liệu](docs/datasets/00_tong_quan.md): khung phân loại hành vi, bảng so sánh, khoảng trống, bộ dữ liệu đề xuất.
- [Danh mục máy đọc được](datasets/catalog.yaml): mỗi bộ một mục, có trường `verified` cho từng thông tin.
- [Checklist kiểm chứng](docs/datasets/01_kiem_chung.md): những gì còn phải xác nhận (link, license, gói tải).

## Trạng thái

| Giai đoạn | Trạng thái |
|---|---|
| A. Thu thập danh sách benchmark | Xong bản đầu (từ ghi chú literature review, chưa kiểm chứng từng nguồn) |
| B. Kiểm chứng paper/repo/license | Chưa làm, xem checklist |
| C. Tải và audit dữ liệu (thống kê, mẫu, định dạng nhãn) | Chưa làm |
| D. Chọn bộ chính và thiết kế metric | Có đề xuất sơ bộ trong tổng quan |

## Cấu trúc

- `docs/datasets/`: phân tích từng nhóm benchmark.
- `datasets/`: `catalog.yaml` và (sau này) script tải; dữ liệu thô đặt ở `$DP_DATA_ROOT`, không commit.
- `scripts/`: audit, chuyển đổi về schema chung.
- `results/`: thống kê audit.
