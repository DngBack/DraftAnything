# NeurIPS 2027: nhật ký tiến độ

Bản thảo: `neurips/main.tex`. Định hướng: `paper/RESEARCH_DIRECTION.md`. Mọi số liệu dưới đây được sinh từ script; nếu có khác biệt, file kết quả là chuẩn.

## 16/12/2026

### Đã xong (TempoMed, 8 mô hình, 5 họ, bf16 như bài gốc; `results/DIAG_SUMMARY.md`)

| Kết quả | Số liệu | Script |
|---|---|---|
| Câu lịch sử chọn nội dung mới (200 cặp answerable, 4 ô nhãn × thứ tự) | 64,1–69,6% | `code/diag_summary.py` |
| Đảo nhãn năm | −4,0 đến +5,0 điểm | idem |
| Đưa đoạn mới lên trước | −7,2 đến +2,8 điểm | idem |
| Probe đoán độ mới trên phương án (không ngày, không evidence) | 68,0–76,6% | `code/probe_progress_prior.py` |
| Probe trên đoạn guideline thật đã che năm | 57,5–78,9%; với revision 2025+: 64,8–84,8% | idem, `--source passages` |
| RCD với bản đối lập so với negative không liên quan (paired) | +7,6 đến +15,1 điểm, CI dương ở 7/7 mô hình | idem |
| Cơ chế (Qwen3-4B): AUC của hướng thời gian câu hỏi theo layer | khoảng 0,5–0,58 (L0–16), 0,95 (L20), 0,63 (L35) | `code/mech_steer.py` |
| Logit lens (Qwen3-4B) | Đáp án hình thành ở L24; tại đó câu lịch sử nghiêng về đáp án mới khoảng 70%, câu hiện hành khoảng 77% | `code/mech_logitlens.py` |

### Đang chạy
- Testbed đối xứng: sinh câu hỏi bằng gpt-oss-120b (medicine 714, software 692 candidate), verify bằng Qwen2.5-72B-AWQ; luật (eCFR) đang crawl (>167 candidate).
- Huấn luyện counterfactual source-swap: LoRA Qwen3-8B, cộng đối chứng không đảo nhãn với cùng số bước.
- Steering theo hướng thời gian (Qwen3-4B).

### Sự cố tài nguyên
- GPU0 bị một người dùng khác chiếm khoảng 101 GB (vLLM server) từ khoảng 11:00; các job lớn chuyển sang GPU1.
- Một số job nền bị dừng đột ngột; đã chạy lại bằng `setsid`.

### Mô hình đánh giá cho testbed (8 họ)
Qwen3 4B/8B/14B/32B, Qwen2.5-72B-AWQ, OLMo-2 7B/13B/32B, Mistral-Small-24B, Phi-4, Llama-3.1-8B, Llama-3.3-70B, Gemma-3-12B, Granite-3.3-8B. Không có mô hình API (không có khóa).

## 16/12/2026, chiều

### Testbed đối xứng v1 (409 y khoa + 108 phần mềm; `results/ASOF_V1.md`), 8 mô hình đã xong
- New/New > Old/Old ở 8/8 mô hình, cả hai lĩnh vực.
- Bất đối xứng sau khi khớp niềm tin dương ở 8/8 (y khoa +1,0 đến +20,1; phần mềm +2,5 đến +24,5); không đổi khi đảo ngày → đi theo hướng nội dung.
- Đảo ngày làm câu lịch sử chọn nội dung mới nhiều hơn ở 8/8 (ví dụ 29→54, 5→30): ngày được dùng như tín hiệu độ mới của nội dung, không như con trỏ tới nhãn của đoạn văn.
- RCD − CAD có ý nghĩa ở 8/8 mô hình (y khoa, +6,6 đến +17,8).

### Cơ chế (3 mô hình, 2 họ)
AUC hướng thời gian đạt đỉnh 0,94–0,95 ở 47–58% độ sâu, ngay trước layer hình thành đáp án (56–67%), rồi còn 0,63–0,72 ở đầu ra. Steering không sửa được (paired 8,1 → 10,8%).

### Huấn luyện source-swap (Qwen3-8B LoRA, 159 item TempoMed dev; `results/TRAIN_ANALYSIS.md`)
- TempoMed test paired: 11,9 → 52,8% (no-swap: 63,4%).
- Đảo ngày: no-swap sụp (câu lịch sử 89,0 → 66,2%), source-swap bất biến (88,0 / 90,0%).
- Chéo lĩnh vực (paired, nhãn gốc / đảo): AsOf-Med 25,9 / 7,9 → 59,5 / 59,5; AsOf-Code 78,7 / 52,8 → 96,3 / 95,4 (mô hình gốc ở đây là FP8; bản bf16 đang chạy).
- Cái giá: closed-book trên câu hiện hành 67,1 → 61,8%.

## 16/12/2026, 14:15

### Testbed v1, đủ 14 mô hình (7 họ)
- Y khoa: New/New > Old/Old 14/14; đảo ngày đẩy câu lịch sử sang nội dung mới 14/14 (+4 đến +25 điểm); RCD − CAD có ý nghĩa 14/14 (+6,6 đến +17,8).
- Phần mềm: New/New > Old/Old 11/14 (3 mô hình còn lại >90% đúng cả cặp); đảo ngày 14/14 (+6 đến +31); RCD − CAD có ý nghĩa 4/14.
- Bất đối xứng gộp (bootstrap chung theo nhóm): y khoa +9,3 [+2,8, +16,5]; phần mềm +14,7 [+7,6, +21,5]. Xét riêng từng mô hình, khoảng nửa có CI chứa 0.

### Sửa lập luận (đã sửa cả bài ACL)
Đảo nhãn giữ nguyên nội dung đúng, nên mô hình đọc ngày hoàn hảo cũng không đổi lựa chọn. Bất biến khi đảo nhãn chỉ chứng minh rằng ưu tiên nội dung mới không do nhãn hay vị trí gây ra. Bằng chứng cho "dùng ngày yếu" là hiệu ứng nhãn: TempoMed +6 đến +22 điểm; testbed khoảng 20 (y khoa) và 59 (phần mềm), so với khoảng 100 nếu đọc ngày đúng. Ngày được hỏi còn hoạt động như tín hiệu độ mới (+9 đến +12 điểm, độc lập với nhãn). Giả thuyết cạnh tranh tín hiệu không được ủng hộ rõ, nên chỉ để ở dạng giả thuyết (`results/cue_competition.json`).

### Related work (đã đọc toàn văn qua subagent)
Oh et al. 2026: nhãn ngày thu thập làm đổi đáp án mạnh (38–51 điểm EM; hư cấu khoảng 92–96), có mô hình API. Prior et al. 2026: lọc truy xuất theo ngày. Không bài nào làm paired metric, bất đối xứng, cơ chế, huấn luyện hay contrastive giữa các phiên bản.

### Huấn luyện, lặp lại trên Llama-3.1-8B
Source-swap: TempoMed paired 13,1 → 56,1% (+43,0 [+37,9, +48,6]); câu lịch sử khi đảo ngày 88,0 / 85,8% (bất biến). Bản no-swap của Llama và seed 1 của Qwen đang chạy.

### Audit chất lượng (do LLM, không phải chuyên gia)
Y khoa 8/10 tốt; phần mềm 6/10 tốt (3 nghiêng về bản mới, 1 có thể sai).

## 16/12/2026, 15:50: bản nháp hoàn chỉnh, không còn TBD

- `neurips/main.tex`: 18 trang (nội dung chính kết thúc ở trang 8, trong giới hạn 9), có phụ lục và NeurIPS Paper Checklist. Mọi bảng được sinh bằng `code/make_neurips.sh`.
- Luật (126 item, 14 mô hình): New/New > Old/Old 12/14 (chênh nhỏ); đảo ngày đẩy sang nội dung mới 13/14; **không có bất đối xứng** (gộp −0,9 [−7,0, +4,7]); RCD chỉ có ý nghĩa ở 1/14. Bài đã thu hẹp khẳng định: bất đối xứng chỉ có ở lĩnh vực mà nội dung tự lộ độ mới (y khoa, phần mềm).
- Đối chứng nội dung không đổi (400 item): source-swap 96,8% đúng cả cặp (gốc 98,2%), chọn nhầm đáp án nhiễu kiểu "phiên bản khác" 1,6% (gốc 1,2%) → không học mẹo.
- Trả lời tự do (Qwen3-8B, lineage test): gốc New/New 22,5 so với Old/Old 13,9; adapter tăng paired ở y khoa +9,5 [+4,2, +15,1] (source-swap); tỉ lệ "không khớp bản nào" tăng 28 → 35–39%.
- Seed 1 (Qwen3-8B): lặp lại sự phân ly (no-swap 87,5 → 69,5 khi đảo ngày; source-swap 87,2 / 85,5).
- Đã thêm phụ lục: prompt, split, sinh và verify, cơ chế, huấn luyện, compute.

### Còn mở trước khi nộp
1. Mô hình API đóng (cần key).
2. Kiểm định chuyên gia trên một mẫu testbed (cần người).
3. Đổi sang style NeurIPS 2027 khi được công bố; kiểm tra lại các con số trích từ bản tóm tắt bài Oh et al. trước khi trích dẫn chi tiết.
4. Phát hành code và dữ liệu ẩn danh.
- 16/12 16:20: tạm áp dụng phương án tên A (AsOfBench, CDS); đổi được nếu người dùng chọn B/C.
- 17:40: Llama seed 1 lặp lại (no-swap 86,2 → 63,5 khi đảo ngày; CDS 86,2 / 84,0). Đã đưa vào bài.
- 17/12: Qwen3-14B lặp lại (no-swap 91,8 → 71,5 khi đảo ngày; CDS 92,2 / 92,2; paired TempoMed 14,5 → 62,5). Đã đưa vào bài. Mọi job đã xong.
