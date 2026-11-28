# GOAL — PartScribe v2: Contextual Compositional Representation Learning for HTG

> File do agent duy trì. Chỉ đổi mục tiêu khi người dùng quyết định; ghi ngày và lý do.
> Kèm theo: [HANDOFF.md](HANDOFF.md) (trạng thái hiện tại), [lessons.md](lessons.md) (bài học).
> Plan chi tiết: [docs/261126_plan_01](docs/261126_plan_01_PartScribe_v2_C3_va_ke_hoach_thuc_nghiem.md).

## Mục tiêu tổng thể (từ 26/11/2026)

Nâng PartScribe từ "token NFD sinh được ký tự chưa thấy" lên câu hỏi nghiên cứu rộng hơn:

> Can a handwriting generator learn reusable, writer-conditioned orthographic components and systematically
> recombine them into previously unseen characters while preserving their contextual geometry and handwriting style?

Không chỉ học ký tự **gồm những gì**, mà còn học các thành phần **tương tác với nhau thế nào**: vị trí, cỡ, hình dạng của dấu
phụ thuộc vào chữ nền, dấu khác, hoa/thường và người viết.

Module đề xuất: **Contextual Component Composer (C3)**. Mở rộng content encoder, giữ DiT/VAE/pipeline:
1. Component interaction (residual, có điều kiện theo ngữ cảnh từ và `g`).
2. Component-level 2D spatial alignment (bias Gaussian 2D theo từng thành phần).
3. Component intervention consistency (loss preserve + component trong train).

**Đây là kiến trúc đề xuất, chưa triển khai và chưa kiểm chứng.** Phase 4 chỉ bắt đầu sau cổng visual archetype (xem dưới).

## Research questions

| RQ | Giả thuyết | Thí nghiệm |
|---|---|---|
| RQ1 Character representation | Factorisation tường minh tốt hơn atomic và visual glyph trong zero-shot | So sánh có kiểm soát trên cùng backbone |
| RQ2 Compositional generalisation | Tái tổ hợp được thành phần chưa từng đi cùng nhau | Nhiều cấu hình hold-out |
| RQ3 Style transfer | Style theo thành phần cải thiện dấu ở writer chưa thấy | Support có / không chứa thành phần |
| RQ4 Evaluation reliability | Metric OCR đánh giá sai một phần độ đúng thị giác | Xóa dấu, thay dấu, chấm tay |
| RQ5 Practical utility | Dữ liệu sinh cải thiện nhận dạng ký tự hiếm | OCR augmentation downstream |

Rank B: RQ1 + RQ2 + RQ4 + một thí nghiệm RQ5. Rank A/A*: đầu tư thêm RQ2, RQ3 (đóng góp phương pháp).

## Checklist (`[x]` xong · `[~]` đang làm · chi tiết trong HANDOFF.md)

**Phase 1 — Experimental validity (P0)**
- [x] 1.1 Audit data leakage và style supports
- [x] 1.2 Audit VAE reconstruction trên dấu hiếm
- [~] 1.3 Xác thực `pair_ok` bằng chấm tay — lượt Claude xong (nfd 0,83 vs `pair_ok` 0,87); **còn cần ≥ 1 người chấm thật**
- [x] 1.4 Kết quả per-character và per-dataset

**Phase 2 — Core scientific evidence**
- [x] 2.1 Visual archetype trên cùng DiT backbone (P0) — **cổng: G1** (nfd − glyph +0,171 [0,107..0,248] raw; EMA +0,152)
- [x] 2.2 NFD additive embedding baseline (P0) — nfd − nfd_sum +0,140 [0,048..0,239] raw; EMA +0,098 (CI chứa 0)
- [x] 2.3 Retrain VATr++ theo held-out protocol (P0) — 27/11: S+ (`pair_ok` 0,07 vs nfd 0,74, CI > 0 ở 3/3 seed)
- [x] 2.4 Thêm cấu hình held-out (P0) — 28/11: protocol v2 V+ (nfd − glyph +0,10, CI > 0 ở 3/3 seed)
- [ ] 2.5 Natural long-tail và sample-efficiency curves (P1)

**Phase 3 — Application and final evaluation**
- [ ] 3.1 Downstream OCR augmentation (P1)
- [ ] 3.2 Báo cáo inference efficiency (P1)
- [~] 3.3 Nhiều training seed cho so sánh lõi (P1) — 2 seed nfd/glyph xong: nfd − glyph +0,162 raw (gộp 6), mọi seed dương
- [ ] 3.4 Chốt cấu hình, mở sealed test set một lần (P0) — người dùng đồng ý 28/11; khai báo §5.11; chạy sau v2 seed 2

**Phase 4 — Stronger methodological contribution (P2)** — cổng 2.1 ra G1 (26/11): **tùy chọn**, để nâng rank
- [~] 4.1 Component-level 2D spatial alignment — pilot chữ thường: **P0** (+0,03 seed 0; TB 3 seed +0,047, không ổn định); placement diễn giải được. Còn: thử chữ hoa (PNL)
- [ ] 4.2 Component intervention consistency
- [ ] 4.3 Thêm một ngôn ngữ có dấu

## Cổng quyết định (khai báo trước 26/11/2026, trước mọi kết quả visual archetype)

Xem plan mục 5. Tóm tắt: nếu nfd hơn visual archetype ≥ 10 điểm `pair_ok` C1+C2, CI 95% không chứa 0 → hoàn thiện paper
không cần Phase 4. Ngược lại → Phase 4 bắt buộc để chứng minh lợi ích của factorisation tường minh.

## Ràng buộc bất biến

- Protocol v1 (SHA-256 khóa) không đổi; tập test VN **chưa mở**, chỉ mở khi người dùng quyết định.
- Không ghi đè checkpoint chốt: `gen_vn_{nfd,char}_v3/snap_350000.pt`, `gen_vn_{nfd,char}_v2/snap_300000.pt`,
  `gen_vn_{nfd,char}_lt/snap_100000.pt`.
- IAM tạm dừng cho tới khi người dùng yêu cầu.
- So sánh giữa các nhánh luôn cùng loại trọng số (raw/EMA), cùng số bước, cùng recipe dữ liệu.
- GPU H200 dùng chung (người khác chiếm ~117 GB / 143 GB); đĩa `/home` 98% đầy. Mọi job dài chạy bằng `setsid nohup`.
- Server không có quyền push GitHub; người dùng tự push. Commit chỉ khi được yêu cầu.
