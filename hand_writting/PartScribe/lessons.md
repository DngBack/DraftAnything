# Lessons — bài học, kinh nghiệm, sai lầm

> Agent duy trì. Mỗi mục: ngày, chuyện gì xảy ra, bài học, cách áp dụng. Mới nhất ở cuối mỗi nhóm.

## Đánh giá và thống kê

- **18/11 — Khai báo tiêu chí trước khi xem kết quả.** Probe stage 1 có tiêu chí khóa sẵn
  (`docs/stage1_probe_criteria.json`), nên NO-GO của slot attention được ghi như kết quả null, không bị "tinh chỉnh tới khi đạt".
  → Mọi cổng quyết định mới (ví dụ visual archetype) phải ghi vào plan **trước** khi chạy đánh giá.
- **19/11 — OCR tự điền dấu từ ngữ cảnh.** CRNN BiLSTM vẫn đọc ra `ẹ` ở 19/32 ảnh thật đã xóa chấm dưới.
  → Không dùng độ đúng OCR thô cho dấu; dùng LocalOCR + `pair_ok` (cặp có dấu / không dấu cùng noise, cùng độ rộng).
  Chỉ số chính đã đổi từ P1 sang `pair_ok` sau khi phát hiện; phải ghi rõ đây là deviation khi viết paper.
- **21/11 — Lỗi giải mã làm sai mọi metric.** Vạch xám ở mép phải (latent 0 ≠ latent giấy trắng) làm FID 19,6 thay vì 16,1.
  → Nhìn ảnh sinh ở mức pixel (profile theo cột) trước khi tin một con số; mọi số dùng `decode_generated`.
- **26/11 — Tiêu chí khai báo ở report_04 mục 2.5 đòi so với cả VATr++ GlyphCNN và 3 training seed**, nhưng kết quả chốt
  mới có char và 1 training seed. → Trước khi viết claim, đối chiếu lại tiêu chí đã khai báo, liệt kê phần còn thiếu.

- **26/11 — Seed lấy mẫu dao động ~4 điểm `pair_ok`.** v3 350k: 0,823 (bs 48) so với 0,860 (bs 24, nhiễu khác).
  → Báo cáo trung bình nhiều seed lấy mẫu; không chọn checkpoint theo chênh lệch < 5 điểm.
- **26/11 — Số cũ không so được với code mới.** `vn_lt_local_100000` đo trước bản sửa mép → mọi phép so sánh mới phải chấm lại
  cả nhánh cũ bằng cùng code. Ghi rõ commit/ngày của code chấm cạnh mỗi bảng.
- **26/11 — Loại trọng số phải ghi nhất quán.** `pair_ok` bản chốt đo bằng raw, metric chuẩn bằng EMA, manifest ghi EMA.
- **26/11 — Con số gộp che chênh lệch nguồn.** 80% vị trí giữ lại thuộc VNOnDB (nfd 0,88); ViHTGen chỉ 0,58. Luôn tách theo nguồn.
- **26/11 — OCR "đúng" chưa chắc là đúng thị giác.** `ẹ` có `pair_ok` 0,94 dù quan sát thấy chấm dưới hay mất; ảnh sinh dễ đọc hơn
  ảnh thật (ễ 0,88 so với 0,44). → Chấm tay trước khi viết claim về dấu.
- **26/11 — Kiểm tra nút thắt trước khi thêm module.** Audit VAE cho thấy VAE giữ 94% pixel dấu và không làm giảm OCR → lỗi dấu
  nằm ở generator; C3 2D alignment không bị VAE chặn.
- **26/11 — Kiểm chứng nghi vấn trước khi sửa mô hình.** Nghi `ẹ` giữ lại bị OCR chấm sai; chấm thị giác cho thấy chấm dưới có thật
  (0,94). Lỗi nằm ở `ỡ` (0,30 so với `pair_ok` 0,80). → Chấm thị giác theo từng ký tự, không suy ra từ quan sát định tính rải rác.
- **26/11 — Ảnh so sánh nhánh ≠ ảnh chất lượng.** Mẫu `sample.py --raw` từ `_lt` 100k, `w_content` 3, phóng NEAREST trông
  xấu hơn hẳn showcase cũ; người dùng tưởng mô hình kém đi. v3 350k EMA qua `showcase.py` (`w_content` 4.5) vẫn đẹp, kể cả mẫu đầu,
  trên từ giữ lại (NGUYỄN 16/16, khẳng 16/16). → Khi cho xem ảnh, ghi rõ checkpoint/raw-EMA/w_content/chọn mẫu; xem chất lượng
  thì dùng bản chốt + EMA + `showcase.py`.
- **26/11 — Nhãn do Claude chấm không thay người chấm.** Dùng làm kiểm tra sơ bộ/người chấm thứ ba; ghi rõ nguồn nhãn trong mọi bảng.

- **26/11 — Seed khai báo cho chênh lệch lớn nhất.** Cổng: nfd − glyph +0,171 ở seed 0, nhưng +0,116/+0,122 ở seed 1/2
  (EMA seed 2 +0,091, dưới ngưỡng). → Báo cáo trung bình nhiều sampling seed; con số một seed dễ lạc quan.
- **26/11 — zsh không tách từ `set -- $p`.** Lệnh vòng lặp bash chạy trong shell zsh tạo tên file sai. → Bọc bằng `bash -c '...'`.

- **27/11 — Padding làm hỏng chấm OCR có BiLSTM.** RQ5 lần đầu: CER val 0,44–1,0 dù loss train ≈ 0; batch chấm 256 ảnh độ rộng
  lẫn lộn → CRNN (BiLSTM) đọc vùng đệm dài và sinh ký tự thừa. Chấm lại theo batch sắp xếp độ rộng: CER 0,09. Số cũ
  (`final_v0.json`) bỏ. → Khi một con số lệch xa mốc đã biết (evaluator CER 0,13), dừng lại kiểm tra pipeline trước khi diễn giải;
  chấm OCR luôn sắp theo độ rộng.

- **27/11 — Container restart lần 2 (~09:25 UTC):** mọi job (VATr++ GAN ở 66.800, các job chờ) bị giết, phát hiện lúc 18:06 → mất ~9 giờ GPU.
  Script resume được nên chỉ cần chạy lại. → Khi chờ lâu, đặt kiểm tra định kỳ ngắn hơn (≤ 2–3 giờ) thay vì một lần chờ đến khi xong;
  waiter chạy nền cũng chết theo restart nên không báo được.

## Huấn luyện

- **18/11 — EMA 0,9999 không warmup** giữ ~37% trọng số khởi tạo sau 10k bước, mẫu EMA ra nhiễu. → EMA có warmup;
  so sánh các nhánh cùng loại trọng số.
- **19/11 — Ghép từ phải cùng đường kẻ dòng.** Mỗi từ được chuẩn hóa chiều cao riêng; ghép thẳng làm lệch dòng → run v2a hỏng.
- **19/11 — Dữ liệu gần như không có dấu cách** (109/96k nhãn) → token dấu cách không được học nếu không ghép từ.
- **21/11 — Train lâu hơn không đơn điệu tốt hơn.** v3 400k tốt hơn ở chữ hoa nhưng kém ở ký tự giữ lại và CER.
  LR hằng số 1e-4 suốt 400k bước → dao động giữa các mốc. → Chọn checkpoint theo nhiều tiêu chí trên val, ghi lý do.

- **26/11 — Test với mô hình khởi tạo cổng 0:** gradient tới content bằng 0 ở bước đầu (gate_c = 0, lớp ra = 0) là đúng thiết kế;
  test gradient phải mở các cổng đó trước.

## Vận hành

- **21/11 — tmux chết theo phiên Claude Code.** → Khởi động tmux bằng `setsid`, job dài bằng `setsid nohup ... &`.
- **21/11 — Xóa nhầm checkpoint v2 175k/200k.** → Giữ các mốc quan trọng; duyệt danh sách trước khi xóa; checkpoint chốt chỉ đọc.
- **26/11 — Tài nguyên dùng chung.** GPU H200 còn ~27 GB trống (người khác chiếm phần còn lại, không thấy process);
  `/home` đầy 98% (84 GB trống), mỗi checkpoint generator ~0,8 GB. → Đo bộ nhớ bằng smoke run trước khi chạy song song;
  không lưu snapshot dày.
- **26/11 — Tài liệu cũ dễ gây nhầm.** README còn ghi "HAT không được dùng", "`M` từ 8 ảnh"; docstring `charset.py` nói
  model không thấy NFD. → Khi đổi hành vi, sửa docstring/README cùng commit.
- **26/11 — Hai run song song bị OOM** khi GPU còn ~27 GB (mỗi nhánh đỉnh ~13,5 GB, cộng phân mảnh). → Chạy tuần tự
  (`scripts/gate_visual.sh`), đặt `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Khi GPU rảnh: ~18–22k bước/giờ.
- **26/11 — Container restart giết mọi process**, kể cả job chạy bằng `setsid nohup` (máy chủ không reboot; mọi PID mới từ 02:19).
  Mất 3.200 bước glyph (checkpoint mỗi 5.000). → Script dài phải resume được (`--resume`, bỏ qua bước đã xong); đầu mỗi phiên kiểm tra job;
  không tin job "đang chạy" khi chưa kiểm tra process. Resume dùng lại seed 0 nên thứ tự batch không giống hệt lần chạy liền mạch.
- **27/11 — Checkpoint của repo khác lưu đường dẫn tương đối.** VATr++ ghi `manifest` tương đối với `../VATr-pp`; chấm từ PartScribe
  lỗi FileNotFound, script vẫn ghi file compare rỗng và báo "finished". → Backend ngoài phải resolve đường dẫn theo repo gốc; script
  chờ phải kiểm tra file kết quả có nội dung (`-s`), không chỉ tồn tại.
