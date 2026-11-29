# HANDOFF — trạng thái hiện tại

> Agent cập nhật ở cuối mỗi phiên. Mục tiêu: [GOAL.md](GOAL.md). Bài học: [lessons.md](lessons.md).
> Cập nhật lần cuối: **29/11/2026, ~11:50 UTC**.

## Trạng thái 29/11: test đã mở (28/11, một lần) — T1–T5 đều đạt

- Kết quả và bảng: plan_01 §5.11; paper `paper/astar/main.tex` §"Sealed test split" (Table tab:test), abstract và Limitations đã cập nhật, build bằng **xelatex** (không phải pdflatex).
- Không còn job GPU nào. **Không được mở test lần nữa** hay chọn cấu hình theo test.
- Còn chờ người dùng: danh sách tác giả; trích dẫn `partscribe_preprint` (ẩn danh); push.

## Đang chạy (cập nhật ~17:45 UTC 26/11) — mục tiêu người dùng: paper A* (lộ trình: docs/261126_plan_02)

| Job | Lệnh (chạy lại y hệt nếu chết; đều resume được) | Log / output | Dự kiến |
|---|---|---|---|
| RQ5 downstream (chờ pilot) | `setsid nohup bash scripts/rq5_downstream.sh >> runs/rq5_downstream.log 2>&1 < /dev/null &` | `runs/synth/`, `runs/rq5/<nguồn>_s<seed>/final.json` | ~1 giờ synth + 21 × ~25 phút OCR |
| RQ5 nguồn vatr (chấm `pair_ok` xong 20:13, plan §5.9) | `setsid nohup bash scripts/vatr_protocol_eval.sh >> runs/vatr_protocol_eval.log 2>&1 < /dev/null &` | `runs/eval/vatr_protocol_v1/`, `runs/rq5/vatr_s*` | sau VATr++ (~19:00 UTC) |
| Protocol v2 (XONG 28/11 05:59) | `setsid nohup bash scripts/protocol_v2.sh >> runs/protocol_v2.log 2>&1 < /dev/null &` | `runs/gen_vn_{nfd,glyph}_v2p`, `runs/eval/protocol_v2_100k/` | bắt đầu 20:04 UTC 27/11, xong ~07:00 UTC 28/11 |

**Đầu mỗi phiên:** `pgrep -af "vatr_protocol_eval|rq5_additive|train_seeds|protocol_v1_retrain|protocol_v2|train_generator|train_vietnamese|train_downstream"`.

## Đã xong (26/11)

- Tạo GOAL.md, lessons.md, HANDOFF.md; plan [261126_plan_01](docs/261126_plan_01_PartScribe_v2_C3_va_ke_hoach_thuc_nghiem.md)
  ghi lại C3 (3.1–3.3), RQ1–RQ5, checklist 16 việc, và **khai báo trước tiêu chí cổng visual archetype (mục 5)**.
- Code: content mode `glyph` (GlyphCNN trên glyph 32 font train, glyph lưu trong checkpoint) và `nfd_sum` (NFD cộng gộp, 1 token);
  `--save-images` cho `eval_holdout.py`; 3 test mới, **27/27 test đạt**.
- Phase 1 (report [261126_report_02](docs/261126_report_02_Phase1_audit_tinh_hop_le.md)):
  - 1.1 leakage: không có rò rỉ nghiêm trọng; 1 ảnh `CỬ` trong VN train; evaluator chọn checkpoint trên val writer.
  - 1.2 VAE: không phải nút thắt (OCR giảm ≤ 0,2 điểm; giữ 94% pixel dấu).
  - 1.4 per-char: VNOnDB 0,88 so với ViHTGen 0,58; `ẹ` 0,94 nghi OCR → cần chấm tay.
  - 1.3: bộ chấm mù `runs/annot/kit_v1/` (549 ảnh) + `scripts/analyze_annotation.py`.
- Sửa tài liệu cũ: README (HAT, 15 support), docstring `charset.py`, `train_generator.py`.

- 1.3 lượt chấm **Claude** (theo yêu cầu người dùng; không mở key trước khi chấm xong): nfd 0,83 [0,77..0,87] so với `pair_ok` 0,87;
  char 0,02; ảnh thật 0,66. Kappa với `pair_ok` 0,17. `ẹ` có chấm dưới thật (0,94); `pair_ok` lạc quan ở `ỡ` (0,30 so với 0,80).
  Chi tiết: report 261126_02 mục 1.3b; `runs/annot/kit_v1/annotations_claude.csv`.

- **Cổng visual archetype: G1 (chính thức, 11:27 UTC).** `pair_ok` C1+C2, 100k, 26 writer:
  raw char 0,000 · glyph 0,585 · nfd_sum 0,616 · **nfd 0,756**; EMA glyph 0,634 · nfd_sum 0,689 · nfd 0,787.
  nfd − glyph **+0,171 [0,107..0,248]** (raw), +0,152 [0,097..0,229] (EMA). Đối chứng nfd không kém (+0,016).
  nfd − nfd_sum +0,140 [0,048..0,239] raw, +0,098 [−0,010..0,217] EMA. Chi tiết: plan mục 5.4, `runs/eval/gate_visual_100k/`.
- Ảnh minh họa held-out (v3 350k EMA, `showcase.py`, w_content 4.5): `runs/visual/showcase_heldout_v3.png`
  (NGUYỄN 16/16, khẳng 16/16; `MẸ` có chấm dưới nhưng OCR đọc sai 0/16 → thêm bằng chứng RQ4).

- **Per-char cổng** (`docs/audit/per_char_gate_{raw,ema}.md`): glyph sụp ở ViHTGen (EMA 0,36 so với nfd 0,69; sibling 0,42);
  glyph thua nhiều nhất ở `ỡ` (0,30), `ễ`, `ẳ`; nfd_sum ngang nfd ở dấu chồng của VNOnDB, kém ở è/ẻ.
- **Phase 4.1 code:** `Config.align2d` + `dit.ComponentPlacement` (μx, σx, μy, precision y theo từng token, từ token ngữ cảnh + `g`;
  khởi tạo ≈ prior 1D cũ). Checkpoint cũ không đổi. 4 test mới, **31/31 test đạt**; smoke train 30 bước OK.

- **Độ vững cổng (3 sampling seed, plan 5.4):** raw nfd 0,738 ± 0,035, glyph 0,602 ± 0,032, nfd_sum 0,642 ± 0,019;
  nfd − glyph raw +0,171 / +0,116 / +0,122 (cả 3 đạt G1), EMA +0,152 / +0,128 / +0,091 (seed 2 dưới ngưỡng).
  Claim dùng trung bình ~+0,13. nfd − nfd_sum nhỏ, không ổn định.

- **Code mới (17:00–17:45):** `scripts/make_synth.py` (ảnh sinh/ảnh font cho từ chứa ký tự giữ lại, lexicon từ transcript train),
  `scripts/train_downstream_ocr.py` (CRNN train lọc + synth, chấm checkpoint cuối), `scripts/placement_report.py` (μy theo vai trò),
  `partscribe/vatr_backend.py` + `eval_holdout.py --backend vatr` (VATr++ chấm cùng target/support/OCR/`pair_ok`),
  `compare` có thêm nhóm `C2+C3`. VATr++: `../VATr-pp/files/vietnamese/manifest_protocol_v1.json` (train 96.373, hat 98.421 ảnh).
  Cài thêm gói `safetensors` (pip --user) cho VATr++.
- **Tham chiếu VATr++ production** (250k, KHÔNG theo protocol, đã thấy ký tự giữ lại): `pair_ok` C1+C2 0,811, C3 1,00
  (`runs/eval/vatr_reference/`). nfd zero-shot 0,74–0,79 → gần mức của mô hình đã thấy dữ liệu thật.
- **Chẩn đoán placement (bước 95k, raw):** μy (hàng latent, 0 = đỉnh, 8 = đáy): thanh ~0,6, ngã 1,3, mũ/trăng 2,5–3,0, chữ 5–6, chấm dưới 7,5;
  mũ chữ hoa cao hơn chữ thường. Thứ tự xếp dấu học được không cần nhãn vị trí.

- **Pilot 4.1 align2d: P0** (plan 01 §5.5 kết quả): seed 0 +0,030 [−0,04..0,12]; 3 seed raw 0,785 ± 0,008 vs nfd 0,738 ± 0,035;
  chênh theo seed +0,03/+0,10/+0,01 → không claim độ đúng; claim tính diễn giải (placement report 100k).

- **C6 định lượng:** μy học được (a2d 100k EMA) so với tâm dọc của dấu trong glyph font train: Pearson 0,95, Spearman 0,63
  (n = 32), trong chữ thường 0,89 / chữ hoa 0,83 → `docs/audit/placement_vs_font_a2d_100k.json`.

- **27/11 RQ5 (đang hoàn tất seed 2):** lỗi chấm do padding (CRNN BiLSTM) đã sửa và chấm lại (`--reeval`; số cũ ở `final_v0.json`).
  Độ đúng ký tự giữ lại trên ảnh val thật (seed 0–1): none 0,000 · font 0,007 · char 0,029 · glyph 0,459 · **nfd 0,514** · **nfda2d 0,541** ·
  oracle 0,768. CER đối chứng: none 0,089 → nfd 0,106 (+1,8 điểm, **vượt điều kiện phụ 0,5 điểm** của plan 01 §5.6).
- **Training seed 1, nfd:** `pair_ok` C1+C2 raw 0,762 (3 sampling seed) so với seed 0 0,738 → tái lập được. glyph seed 1 đang train (~05:00 UTC).

- **RQ5 chốt (3 seed, plan 01 §5.6):** nfd 0,510 ± 0,076; glyph 0,443; font 0,007; none 0; oracle 0,774. nfd − glyph +0,067 [0,023..0,105]
  (27 writer). CER đối chứng +1,8 điểm → R0 theo quy tắc. RQ5b (`scripts/rq5_additive.sh`, §5.7) đang chạy.
- Ảnh đẹp: `runs/visual/showcase_pretty_{1,2}.png` (v3 350k EMA, best-of-16), `runs/visual/rq5_synth_samples.png`.

- **Bản nháp paper A\*:** `paper/astar/main.tex` → `main.pdf` (5 trang, tiếng Anh). Hình mới: `paper/astar/make_figs_astar.py`
  (đọc kết quả, ghi `figures/numbers.json`). Chỗ còn thiếu đánh dấu đỏ `\todo{}`: VATr++ theo protocol, protocol v2, glyph seed 2,
  RQ5b, người chấm, test set, related work (compositional / font generation).
- **Protocol v2** (plan 01 §5.8, khai báo trước): `docs/holdout_protocol_v2.json` (C1 òỏõọĩ, C2 ẫởừ, C3 ặ; 551 vị trí val);
  chọn bằng `PARTSCRIBE_PROTOCOL=v2`; checkpoint ghi `meta.protocol`. Job `scripts/protocol_v2.sh` chờ VATr++ xong.

- **Training seed 1 xong (04:44):** glyph 0,575, nfd 0,762 (raw). Gộp 2 training × 3 sampling seed: nfd − glyph +0,162 raw, +0,174 EMA.
- **RQ5b seed 0 (sơ bộ):** cộng thêm ảnh vẫn tăng CER đối chứng (nfd 20%: 0,105; nfda2d: 0,094; none 0,0885) → nguyên nhân có lẽ
  là khác phân phối, không phải thay ảnh thật. Chờ 3 seed.

- **RQ5b xong (07:11): R±.** Cộng thêm ảnh: nfd 0,452, glyph 0,505, font 0,009; CER đối chứng vẫn +1,3 điểm → giả thuyết "thay ảnh thật"
  bị bác. nfd vs glyph downstream không ổn định → chỉ claim "ảnh sinh theo thành phần dạy được OCR, font thì không" (plan §5.7).

- **27/11 18:06:** phát hiện container restart (~09:25) đã giết mọi job; chạy lại `protocol_v1_retrain.sh` (resume GAN từ 66k),
  `vatr_protocol_eval.sh`, `protocol_v2.sh`. Dự kiến: VATr++ 100k ~20:40, chấm ~21:30, protocol v2 ~07:00 UTC 28/11.
- 27/11: mở lại quyền giaphk (home `r-x`, mọi thư mục con `rwX` + default ACL; không `.ssh`, credential). Nguyên nhân mất: home bị
  `chmod 700` → mask ACL về `---`.

## Chờ người dùng

1. **Ít nhất 1 người chấm thật** trên `runs/annot/kit_v1/index.html` (để có kappa người–người và người–Claude).
   Có thể publish thành trang web nếu người dùng muốn.
2. Quyết định có commit các thay đổi hay không (chưa commit; `paper/preprint/` cũng chưa commit từ trước).
3. Retrain VATr++ theo protocol (Phase 2.3): khoảng 1 ngày GPU trong `VATr-pp`; nên chạy sau cổng, vì GPU chỉ còn ~27 GB.

## Bước tiếp theo (agent)

Cổng ra G1 → ưu tiên hoàn thiện paper (Phase 2.3/2.4/3.x); Phase 4 tùy chọn (người dùng yêu cầu làm tiếp → pilot 4.1 đang chạy).
2. Khi pilot 4.1 xong: báo P+/P0 theo plan 5.5; vẽ μy theo vai trò token (chẩn đoán). Cân nhắc thêm 1–2 training seed (Phase 3.3).
3. Kiểm lỗi chấm dưới trên ký tự đã thấy (ạ, ộ, chữ hoa) và `ỡ` (lỗi chung mọi nhánh) — ứng viên cho C3 nếu làm Phase 4.
4. Protocol v2 cho Phase 2.4 (khai báo trước).
5. VATr++ retrain (2.3): GPU đã rảnh phía mình, chờ người dùng đồng ý.

## Ràng buộc nhắc lại

Test VN chưa mở. IAM tạm dừng. Không ghi đè checkpoint chốt. GPU dùng chung, đĩa còn ~80 GB (mỗi checkpoint ~0,9 GB).

## Cập nhật 27/11 20:20 UTC — VATr++ theo protocol: S+

- VATr++ retrain xong 100k (20:03). Chấm `pair_ok` C1+C2: 0,055 / 0,079 / 0,073 (3 sampling seed), C3 0,00; đối chứng 0,93.
  nfd − VATr++ +0,70 / +0,61 / +0,70, CI > 0 ở 3/3 → **S+** (plan_01 §5.9). Kết quả: `runs/eval/vatr_protocol_v1/seed*/`.
  Ảnh: `runs/visual/vatr_protocol_v1_samples.png` (mất/đổi dấu chưa thấy). Paper mục "Comparison with VATr++" đã điền.
- Sửa `vatr_backend.py`: manifest trong checkpoint là đường dẫn tương đối → resolve theo `../VATr-pp`.
- RQ5 nguồn VATr++ xong (21:20): 0,062 ký tự giữ lại; nfd − VATr++ +0,45 [0,35..0,53]. Hình downstream có thêm cột VATr++.
- Đang chạy: protocol v2 (train nfd từ 20:04, rồi glyph, rồi chấm; ~07:00 UTC 28/11).

## Cập nhật 28/11 01:30 UTC

- §5.10 (fine-tune OCR real-only + ảnh sinh, khai báo trước): **M~** — held-out 0,37 nhưng CER đối chứng vẫn +1,1 điểm; font +0,4.
  Paper đã thay `\todo` mitigation bằng kết quả này. Script: `scripts/rq5_finetune.sh`, `train_downstream_ocr.py --init`.
- Protocol v2 xong (05:59): **V+** — nfd − glyph raw +0,104 (CI > 0 ở 3/3), EMA +0,101; C3 `ặ` +0,29..+0,47. Paper mục v2 đã điền.
  Kết quả `runs/eval/protocol_v2_100k/`, checkpoint `runs/gen_vn_{nfd,glyph}_v2p/snap_100000.pt`. GPU hiện rảnh phía mình.
- Đang chạy (từ 07:50 UTC 28/11): `TSEED=1 bash scripts/protocol_v2_seed.sh` — training seed 2 cho v2, nfd + glyph song song
  (~16k bước/giờ mỗi nhánh) → train xong ~14:00, chấm xong ~15:00 UTC. Log `runs/protocol_v2_seed1.log`. Tiêu chí: plan_01 §5.8b.
- Paper (28/11 ~08:20): trích dẫn WriteViT/FW-GAN/CONSTANT/GC-DDPM (+ Ding 2023, Misra 2017, Lake 2018) đã kiểm tra trên arXiv và điền;
  related work thêm đoạn GC-DDPM (gần nhất với RQ5). Còn 8 `\todo`, đều cần người dùng: tác giả, preprint tự trích (ẩn danh?),
  người chấm, mở test, CONSTANT, chữ hoa.

## Quyết định người dùng 28/11 ~08:00 UTC

- **Mở test:** sau khi v2 seed 2 xong. Khai báo plan_01 §5.11; `scripts/test_open.sh` đang chờ (log `runs/test_open.log`),
  khóa bằng `PARTSCRIBE_OPEN_TEST=1` (`eval_holdout --split test`, `train_downstream_ocr --reeval --eval-split test`).
  Test v1: 333 vị trí giữ lại / 62 writer; v2: 1.363 vị trí / 68 writer. Ước tính chấm ~4–5 giờ sau 14:45 UTC.
- **Bỏ chấm tay:** paper ghi giới hạn (VLM κ 0,17; kết luận dựa trên so cặp, RQ5 và ảnh).
- **CONSTANT:** chỉ tham chiếu (checkpoint công khai, ký tự đã thấy, ghi rủi ro rò rỉ).
- **Chữ hoa:** không chạy, ghi giới hạn.
- Paper: thêm hình định tính `figures/qual_v1.png` (`scripts/qual_compare.py`); VATr++ retrain yếu hơn về style
  (`scripts/vatr_style_diversity.py`: 0,077 vs 0,114) — đã ghi trong paper.
- CONSTANT tham chiếu xong (08:22): `pair_ok` C1+C2 0,474 (3 seed), đối chứng 0,88 — checkpoint công khai đã thấy ký tự giữ lại,
  ảnh mẫu 32 px phóng lên 64 px. Code: `partscribe/constant_backend.py`, `eval_holdout --backend constant`, `scripts/constant_reference.sh`;
  repo + checkpoint ở `../external/CONSTANT` (ngoài git; cần `diffusers omegaconf loguru einops` pip --user). Kết quả `runs/eval/constant_reference/`.
- v2 training seed 2 xong (14:18): **V+** raw +0,131 (CI > 0 3/3), EMA +0,150; gộp 2×3 raw +0,117. Mở test bắt đầu 14:18.
