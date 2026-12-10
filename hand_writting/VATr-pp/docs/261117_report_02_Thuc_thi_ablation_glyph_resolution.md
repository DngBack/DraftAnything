# Thực thi ablation độ phân giải glyph tiếng Việt

Ngày 2026-11-17. Plan nguồn: [261117_plan_01](261117_plan_01_Ablation_do_phan_giai_glyph_tieng_Viet.md).

Đã triển khai phần A/B0 và đang thực thi B1. **Chưa hoàn tất B2/B3/C; chưa có kết luận resolution nào tốt hơn cho generation.** Người dùng đã chọn giới hạn tối đa sáu giờ GPU cho pilot tiếp theo. Supervisor dùng deadline bảo thủ **2026-11-17 15:37:52 UTC**, tính cả thời gian từ lượt GPU đầu và mọi overhead, không cộng thêm sáu giờ cho lượt mới.

## Artifact audit đã khóa

Bộ dùng: [glyph_resolution_v4](../../artifacts/glyph_resolution_v4/manifest.json), alphabet thực tế 207 codepoints, đủ 144 nguyên âm, Đ/đ, space/punctuation; NFC. Threshold chung 112/255, ink=1/background=0. LANCZOS grayscale 128→16 trước threshold. Không thay glyph theo validation/test.

| Nhánh | Native size | Rỗng ngoài space | Chạm biên | Nhóm bitmap trùng |
|---|---:|---:|---:|---:|
| U16 | 16 | 0 | 94 | 0 |
| V16 | 16 | 0 | 0 | 15 |
| V32 | 32 | 0 | 0 | 0 |
| V64 | 64 | 0 | 0 | 0 |
| V128 | 128 | 0 | 0 | 0 |
| V128_to_16 | 16 | 0 | 0 | 20 |

Các vector không chạm biên. U16 giữ nguyên nguồn: 94 glyph chạm biên là diagnostic, không tự kết luận bị cắt. Cmap vector không có missing/.notdef mapping; U16 không trùng các bitmap U+0000/U+FFFD/U+25A1 trong upstream (xem `fallback_check.json`). Audit không chứng minh mọi glyph đều hoàn hảo.

Native contact sheet/panel từng nhánh, CSV audit, thống kê components/gap, hash bitmap, 360 cặp khác thanh mỗi nhánh và danh sách hard pairs đều đã lưu. Khoảng cách là mean absolute difference sau nearest-repeat trên grid 128 thống nhất. Các bitmap trùng ở nhánh thấp là bằng chứng mất phân biệt biểu diễn; chưa suy ra ảnh hưởng generation.

## Native training và khởi tạo

- Cùng G/D/W/R nguồn: `runs/continuation_200k_v1/best.pth`, step thực tế **175500** (không suy step từ tên thư mục).
- Common canvas 128×128 bằng nearest-repeat, cùng Linear 16384→512: **8.389.120 tham số gồm bias**. Generator có **48.029.121** tham số trainable.
- Shared tensors load strict; chỉ reset projection cho mọi nhánh cùng seed 742. Fresh optimizer/RNG/local step zero. Không trộn VietCompose, đổi sampler/loss hay resolution ảnh đầu ra.
- Giữ batch size 8, 15 support, sampler legacy, frozen OCR supervisor và mọi loss/LR của checkpoint nguồn. Ghi config, code snapshot, source/glyph hashes, norms, throughput và CUDA memory.

## Lỗi protocol đã phát hiện và sửa

Pilot `glyph_resolution_pilot_v2` phát hiện prompt lệch từ step 4: giới hạn `random.randint` trong crop phụ thuộc bề rộng ảnh sinh, tiêu thụ RNG khác nhau. **Loại toàn bộ lượt này khỏi so sánh**, kể cả các nhánh đã chạy xong. `pilot_v1` là lần khởi động lỗi kỹ thuật, không có kết quả chất lượng dùng được.

Trong glyph ablation, seed được suy ra từ `(seed, outer_step, batch/phase)` trước batch và từng phase native. Sampling distribution/crop vẫn như cũ. Trace lưu minibatch indices, support tensor hash và prompt cả bốn phase. `report` kiểm tra trace/projection/reference/parameter count giống nhau trước khi supervisor cho chạy lượt dài. Cách này không yêu cầu cùng vị trí crop nếu biên ảnh sinh khác nhau.

Pilot fairness `runs/glyph_resolution_pilot_v3`: 6 nhánh × 12 outer steps, seed 742, development mỗi 4 steps. Chỉ kiểm tra engineering, không dùng để chọn resolution hay xác nhận hội tụ.

Sau khi fairness qua đủ sáu nhánh, supervisor chạy `runs/glyph_resolution_pilot_1500_v1`: 6 nhánh × 1500 outer steps, development mở rộng mỗi 250 steps, một seed. Deadline dừng nhánh đang chạy và bỏ các nhánh chưa chạy nếu hết ngân sách; giữ checkpoint đã lưu. OCR là supervisor proxy, không phải đánh giá độc lập. `best.pth` chọn current checkpoint theo rolling mean ba lần development; đồng thời báo checkpoint cuối cố định.

## Theo dõi và báo cáo tự động

- [Supervisor status](../runs/glyph_resolution_pilot_v3/supervisor_status.json): trạng thái, deadline và command lượt dài.
- [Fairness status](../runs/glyph_resolution_pilot_v3/status.json): tiến độ sáu nhánh kiểm tra.
- [Fairness report](../runs/glyph_resolution_pilot_v3/pilot_report.json): kiểm tra fairness và metric proxy.
- Sau lượt dài: `runs/glyph_resolution_pilot_1500_v1/status.json`, `pilot_report.json`, `pilot_table.csv`, `dev_curves.png`.
- Mỗi run có config, initialization statistics, training trace, metrics JSONL, benchmark predictions/panels, source hash, last/best checkpoints, frozen-state verification và GPU profile.

## Đánh giá và phần còn lại

`research/glyph_resolution/evaluate.py` hỗ trợ CER/bỏ dấu, lỗi thanh/dạng nguyên âm gồm insertion/deletion, macro F1 reference-supported ký tự có dấu, accuracy dấu chồng, confusion; nhóm theo tần suất train/cấu trúc và hard pairs; paired writer bootstrap với kiểm tra sample identity. Không xuất population CI với writer không xác định hoặc ít hơn hai writer. Định nghĩa mẫu số/coverage và giới hạn được ghi trong JSON kết quả.

`protocol.json` khóa train-derived frequency groups, hard pairs, 144 isolated glyph prompts + 24 controlled tone sequences, primary comparisons/metrics và ba seed dự kiến 742/743/744. **Ngân sách xác nhận vẫn để null** vì cần xem đường học pilot dài. Không đọc natural test để chọn ngân sách/resolution.

B2 cần ngân sách thống nhất dựa trên development rồi đủ 18 runs. B3 còn cần natural test generation, OCR evaluator độc lập đã kiểm tra reliability, thống kê mean/SD giữa seed và đánh giá người/style ẩn nhánh. C còn cần mask dấu đáng tin cậy và review thủ công; chưa tự dịch components để tránh đổi ký tự, chưa chạy grayscale/font thứ hai/native-size Linear. Supervisor không tự quảng bá checkpoint hoặc chuyển sang test.

## Kiểm tra và tái lập

- 5 tests glyph mới qua: repeat/shape/backward, fair reset/strict shared loading, inventory/invalid geometry, metric/paired bootstrap, cô lập RNG qua crop có bề rộng khác nhau.
- 10 tests nhóm `test_vietnamese*.py` và 3 tests pretrained-longtail qua.
- `compileall` và `git diff --check` qua.
- Hướng dẫn, lệnh và dependency bổ sung: [research/glyph_resolution/README.md](../research/glyph_resolution/README.md).

Không thay package toàn cục; dependency còn thiếu đặt riêng trong `/tmp/vatrpp-glyph-deps`. Thư mục này tạm thời và cần cài lại nếu môi trường reset. Không sửa/xóa các thay đổi có sẵn của người dùng.
