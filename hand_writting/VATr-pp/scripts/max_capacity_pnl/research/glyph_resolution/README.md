# Ablation độ phân giải glyph — native VATr++

Triển khai plan `docs/261117_plan_01_Ablation_do_phan_giai_glyph_tieng_Viet.md`.
Chạy các lệnh từ `hand_writting/VATr-pp`.

## Thiết kế đã triển khai

- Alphabet thực tế 207 codepoints, gồm space và punctuation; kiểm tra thêm đủ 144 nguyên âm và Đ/đ, NFC.
- Sáu nhánh U16, V16, V32, V64, V128, V128_to_16. Pickle lưu bitmap native, ink=1/background=0.
- Một tỷ lệ em/canvas và baseline cho toàn bộ các nhánh vector. Chọn layout có padding trên cả bốn grid để tính cả hinting ở 16px; metadata lưu sai số rounding.
- Threshold chung **112/255**. Lý do: ở 128/255, dấu chấm trong nhánh downsample có thể rỗng. Ngưỡng được chốt từ audit trước generation, không từ development/test.
- V128_to_16: grayscale render 128 → Pillow LANCZOS 16 → threshold. Các nhánh vector còn lại threshold sau raster native trực tiếp.
- Loader nearest-repeat lên 128×128; projection 16.384→512, tổng 8.389.120 tham số gồm bias. Generator 48.029.121 tham số trainable.
- Nạp strict mọi tensor shared từ cùng G/D/W/R checkpoint; chỉ reset hai tensor projection, cùng seed; fresh Adam và step zero cho mọi nhánh, kể cả U16.
- Manifest dữ liệu gốc không đổi; override glyph riêng có SHA256 và kiểm tra khi resume.
- Không đổi loss, sampler, support policy, kiến trúc generator hoặc resolution handwriting.

## RNG và tính công bằng

Một pilot kỹ thuật phát hiện `compute_word_width(fake)` làm giới hạn `random.randint` trong discriminator crop phụ thuộc ảnh sinh. Việc này tiêu thụ số lần RNG khác nhau và làm prompt/support các bước sau lệch dù cùng seed. Vì vậy không dùng pilot đó làm đối chứng.

Trong `--glyph-ablation`, seed được suy ra từ SHA256 của `(seed, outer_step, batch/phase)`. Reset Python/NumPy/Torch/CUDA trước batch và từng phase giữ cùng thứ tự dữ liệu, support và prompt; vẫn dùng crop native và cùng phân phối sampling. Trace lưu indices, hash tensor support và text của **cả bốn phase**. Không yêu cầu vị trí crop giống nhau khi biên chữ sinh khác nhau. Các chế độ không bật glyph ablation giữ RNG cũ.

`report` so sánh hash trace, projection, references, số tham số và hash checkpoint nguồn. Supervisor chỉ chạy lượt dài khi các kiểm tra đó đều qua.

## Artifact và lệnh

Bộ dùng cho thí nghiệm là `../artifacts/glyph_resolution_v4/`. Các v1–v3 là audit trung gian, không dùng huấn luyện kết luận.

```bash
python -m research.glyph_resolution.prepare \
  --output ../artifacts/glyph_resolution_new
python -m research.glyph_resolution.protocol \
  --artifacts ../artifacts/glyph_resolution_new \
  --output ../artifacts/glyph_resolution_new/protocol.json

PYTHONPATH=/tmp/vatrpp-glyph-deps:. python -m research.glyph_resolution.run \
  --artifacts ../artifacts/glyph_resolution_v4 \
  --output runs/my_glyph_pilot --steps 1500 --eval-every 250 \
  --expanded-benchmark --wall-budget-seconds 18000 --execute

python -m research.glyph_resolution.report --runs runs/my_glyph_pilot
```

Không có `--execute` chỉ tạo plan và snapshot code; không ghi đè output cũ. Sau dry run, dùng output mới để execute. Mọi nhánh chạy tuần tự, cap allocator 12 GiB; timeout dừng nhánh đang chạy, giữ checkpoint đã lưu và không chạy nhánh kế tiếp.

Môi trường thực tế: Python 3.13, Torch 2.14.0+cu130, H200. Các dependency thiếu được cài riêng ở `/tmp/vatrpp-glyph-deps`; đây là thư mục tạm. Xem `requirements-extra.txt` để cài lại; môi trường native còn cần các dependency có sẵn của VATr++. Run lưu phiên bản Torch/Python; render lưu NumPy/Pillow/FreeType/font hash. Không đổi package toàn cục.

## Đánh giá

```bash
python -m research.glyph_resolution.evaluate \
  --predictions arm_a.jsonl --compare arm_b.jsonl \
  --evaluator-id independent_ocr_or_human_id \
  --protocol ../artifacts/glyph_resolution_v4/protocol.json --output paired.json
```

Mỗi dòng: `sample_id, writer, reference, prediction`. Hai nhánh phải có cùng sample ID/reference/writer; không cho trùng ID. Writer không xác định hoặc chỉ một writer không được xuất population CI.

Metric dùng alignment Levenshtein đầy đủ, gồm insertion/deletion. CER bỏ dấu xóa toàn bộ dấu NFD và đổi Đ/đ→D/d. Mẫu số lỗi thanh/dạng nguyên âm là toàn bộ nguyên âm reference; insertion/deletion nguyên âm tính lỗi, các cặp aligned so role dù thân chữ khác. Macro F1 lấy các codepoint có dấu được reference hỗ trợ, gồm Đ/đ; F1 dùng cả reference và prediction count, có báo cáo predicted-only và coverage. Accuracy dấu chồng là exact character accuracy trên reference có cả shape và tone. Confusion lưu cả insertion/deletion. Đây là định nghĩa vận hành đã ghi rõ, không gọi lỗi role là chất lượng style.

Bootstrap paired theo writer, mỗi seed riêng; macro inventory cố định, bỏ draw thiếu reference class và báo valid draws. CI là mô tả; không tuyên bố significance từ nhiều CI chưa hiệu chỉnh. Kết quả OCR của pilot là supervisor proxy, không phải evaluator độc lập.

`protocol.json` khóa nhóm tần suất từ train (hiếm ≤20, trung bình ≤1000, phổ biến >1000), báo HAT exposure riêng; lưu 144 prompt ký tự và 24 chuỗi sáu thanh, hard pairs và các so sánh chính. Các prompt này là diagnostic, không gọi là từ tự nhiên.

## Trạng thái thực hiện và các điều kiện còn lại

- A: đã xuất glyph, native contact sheets/pair panels, audit CSV, hashes và hard pairs. Các vector không blank ngoài space, không chạm biên. U16 giữ nguyên 94 glyph chạm biên như nguồn; chạm biên không tự chứng minh cắt nét. Cmap font vector phủ inventory; audit không thay thế review thủ công toàn bộ dấu.
- B0: loader/capacity/reset và tests đã triển khai.
- B1: pilot kỹ thuật đầu bị loại vì RNG; pilot fairness sau đó và pilot dài được quản lý qua status/supervisor.
- B2: **chưa chạy 18 runs xác nhận**, ngân sách xác nhận chưa khóa. Không coi 12/100 steps là hội tụ, không chọn resolution theo test. Seed xác nhận dự kiến 742/743/744; pilot đổi protocol không được tính vào xác nhận.
- B3: evaluator transcription/paired bootstrap có sẵn; natural test generation, validation OCR độc lập, nhóm metric đầy đủ, bảng mean/SD 3 seed, và đánh giá người/style chưa hoàn tất.
- C: chưa sửa khoảng cách dấu vì cần mask/kiểm tra thủ công đảm bảo không đổi ký tự; grayscale/font thứ hai/native-size Linear chưa chạy. Không suy cơ chế dính dấu chỉ từ connected components hoặc thắng resolution.

Supervisor có deadline sáu giờ tính từ lúc bắt đầu pilot GPU ban đầu, gồm cả thời gian các lượt kỹ thuật thất bại. Sau pilot dài, chỉ tạo báo cáo; không tự chuyển sang xác nhận/test hoặc quảng bá checkpoint.

## Kiểm tra

```bash
PYTHONPATH=/tmp/vatrpp-glyph-deps:. python -m unittest discover -s tests -p test_glyph_resolution.py -v
```
