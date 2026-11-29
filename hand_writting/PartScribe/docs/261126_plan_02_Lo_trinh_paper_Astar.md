# Lộ trình paper A* — bảng claim ↔ bằng chứng (26/11/2026)

Mục tiêu người dùng (26/11): hoàn thiện nghiên cứu, phân tích kết quả, có kết quả đủ tốt cho paper hạng A*.
File này liệt kê **claim dự kiến**, bằng chứng đã có, phần còn thiếu, và job đang chạy. Cập nhật mỗi khi có số mới.
Mọi số bên dưới: VN val (30 writer), protocol v1. Test đã mở 28/11 (plan_01 §5.11): T1–T5 đều đạt, kết luận giữ nguyên.

## 1. Câu chuyện của paper

> Handwriting generators treat characters as atoms or as rendered glyph images. For scripts with stacked diacritics
> (Vietnamese: 134 letters from 17 bases × 5 modifiers × 6 tones), most combinations are rare or missing in handwriting
> corpora. We show that an **explicit, contextual compositional representation** — Unicode-factorised component tokens
> with a learned **per-component 2D placement** — lets a diffusion generator write **characters it has never seen**, in
> the style of unseen writers, and that this synthetic data teaches an OCR to read those characters on real handwriting.
> We also show that the standard OCR-based evaluation over-credits diacritics, and propose a paired, local metric.

## 2. Claim ↔ bằng chứng

| # | Claim | Bằng chứng hiện có | Còn thiếu (ưu tiên) | Trạng thái |
|---|---|---|---|---|
| C1 | Atomic (char) không sinh được ký tự chưa thấy | `pair_ok` 0,00 ở mọi seed, mọi nhóm | — | ✅ |
| C2 | Factorisation tường minh > visual archetype (glyph) cùng backbone | 2 training seed × 3 sampling seed: raw +0,162 (nfd 0,750 vs glyph 0,588), EMA +0,174; 11/12 so cặp CI > 0, 1 chạm 0 | Protocol v2 (tổng quát) | ✅ |
| C3 | Lợi thế lớn nhất ở dấu chồng và ở nguồn khó (ViHTGen) | per-char: C2 0,71 vs 0,54; ViHTGen 0,69 vs 0,36 (EMA) | Kiểm định có CI theo nhóm, nhiều seed | 🟡 |
| C4 | Token tách rời > cộng gộp (nfd vs nfd_sum) | +0,04..+0,14 theo seed, không ổn định | Training seed; có thể chỉ là claim phụ | 🟠 yếu |
| C5 | 2D placement theo thành phần (C3 module) cải thiện thêm | Pilot chữ thường: **P0** (+0,03 seed 0; TB 3 seed +0,047 ± không ổn định) | Giả thuyết chữ hoa (PNL, `É`/`Ẹ` bị ép) — khai báo riêng, cần eval held-out chữ hoa; ưu tiên thấp hơn C2/C8/C10 | 🟠 null ở chữ thường |
| C6 | Placement học được có nghĩa (không giám sát vị trí) | μy theo vai trò (100k EMA, `docs/audit/placement_a2d_100k_ema.md`); **khớp vị trí dấu trong font train: Pearson 0,95, Spearman 0,63 (32 cặp ký tự–dấu, 1 dấu); trong từng dạng chữ Spearman 0,89 (thường) / 0,83 (hoa)** (`docs/audit/placement_vs_font_a2d_100k.json`) | Hình; so với ảnh viết tay thật (nếu có cách định vị dấu) | ✅ |
| C7 | OCR-based metric chấm sai dấu (RQ4) | OCR điền dấu từ ngữ cảnh (19/32 ảnh xóa chấm vẫn đọc `ẹ`); `MẸ` có chấm thật mà OCR đọc 0/16; chấm tay Claude vs `pair_ok` kappa 0,17 | **Người chấm thật** (chờ người dùng) | 🟡 |
| C8 | Ảnh sinh dạy OCR đọc ký tự chưa thấy (RQ5) | Thay thế: nfd 0,510, glyph 0,443, font 0,007, oracle 0,774. Cộng thêm: nfd 0,452, glyph 0,505, font 0,009. nfd − font ≈ +0,44..+0,50 (CI > 0) | nfd vs glyph không ổn định (+0,067 / −0,053) → không claim; CER đối chứng +1,3 điểm (R±) — nêu như cái giá | 🟡 claim thu hẹp |
| C9 | Hoạt động với writer chưa thấy, giữ style | FID/HWD bản v3 (report cũ) | Bảng style metric cho các nhánh cổng | 🟠 |
| C10 | So với SOTA HTG (VATr++) cùng protocol | VATr++ retrain protocol v1 (100k, không chọn ckpt): `pair_ok` C1+C2 0,069 (3 seed), C3 0,00; nfd − VATr++ +0,67, CI > 0 ở 3/3 seed (**S+**, plan_01 §5.9); đối chứng 0,93 | RQ5 nguồn VATr++: 0,062 (nfd +0,45, CI > 0); CONSTANT tham chiếu (checkpoint công khai, đã thấy ký tự): `pair_ok` 0,47 | ✅ |
| C11 | Tổng quát sang bộ giữ lại khác | Protocol v2 (òỏõọĩ / ẫởừ / ặ): nfd − glyph raw +0,104 (CI > 0 ở 3/3 seed), EMA +0,101; C3 `ặ` +0,29..+0,47 → **V+** (plan_01 §5.8) | Ngôn ngữ thứ hai (IAM/khác) — ngoài phạm vi hiện tại; training seed thứ 2 cho v2 | ✅ (trong tiếng Việt) |

## 3. Thứ tự GPU (một H200 dùng chung, ~1 job train generator mỗi lần)

1. ✅ Pilot align2d 100k → P0 (17:58 UTC 26/11).
2. ⏳ `train_seeds.sh`: nfd, glyph seed 1 (~9,5 giờ) — chạy song song với 3.
3. ⏳ `rq5_downstream.sh`: synth 5 nguồn (~1 giờ) + 21 lần train OCR (~25 phút mỗi lần) — nhẹ, chạy song song.
4. Nếu pilot P+: align2d seed 1 + align2d trên recipe v3 (chữ hoa PNL) để đo lỗi `É`/`Ẹ`.
5. VATr++ retrain theo protocol (C10) — cần người dùng đồng ý (1 ngày GPU).
6. Hold-out config v2 (C11).

## 4. Rủi ro cho A*

- **Công trình cạnh tranh trực tiếp trên tiếng Việt** (tìm 27/11): CONSTANT (WACV 2026, diffusion one-shot, tạo ra ViHTGen),
  WriteViT (arXiv 2505.13235), FW-GAN (arXiv 2508.21040). Reviewer sẽ hỏi so sánh. Họ không có protocol ký tự giữ lại → so trên
  ký tự đã thấy (FID/HWD/CER) nếu có code/checkpoint, hoặc chạy lại họ theo protocol. Cần kiểm tra code công khai.
  CONSTANT có code (theo arXiv 2603.07543: github.com/duylebkHCM/CONSTANT), báo HWD 0,83 trên ViHTGen (one-shot, protocol của họ;
  PartScribe v3: HWD 0,866 trên val 30 writer, 15-shot — **không so trực tiếp được**). Phương án: train lại CONSTANT theo protocol v1
  (cần GPU nhiều ngày) hoặc so trên ký tự đã thấy bằng checkpoint của họ nếu được công bố. Cần người dùng quyết định ngân sách GPU.
  Kiểm tra repo (27/11): có checkpoint ViHTGen công khai (Google Drive), config `constant_ViHTGen.yaml` (LDM, ảnh cao 64 px,
  one-shot, tách train/test theo writer của họ). **Rủi ro rò rỉ:** checkpoint của họ có thể đã thấy 19 writer ViHTGen trong val
  của mình và ký tự giữ lại → chỉ dùng làm tham chiếu (như VATr++ production). So sánh công bằng = train lại CONSTANT trên
  manifest protocol v1 (cần viết converter sang định dạng writers_dict/transcriptions của họ; nhiều ngày GPU).
- Font generation theo thành phần (DM-Font, LF-Font, MX-Font) đã dùng tính tổ hợp — khác biệt của mình: chữ viết tay theo writer,
  không nhãn vị trí, C3 (cặp chưa từng có), metric đếm dấu thật.

- Chênh lệch nfd vs glyph ~13 điểm trên 164 vị trí / 26 writer: đủ ý nghĩa nhưng mẫu nhỏ → cần training seed và RQ5 bổ trợ.
- Chỉ một ngôn ngữ thật sự được đánh giá đầy đủ; reviewer A* sẽ hỏi tổng quát hóa (C11).
- Nhãn chấm tay hiện là của Claude → phải có người chấm thật trước khi nộp.
- Test set đã mở một lần 28/11 (plan_01 §5.11); mọi tiêu chí đạt.
