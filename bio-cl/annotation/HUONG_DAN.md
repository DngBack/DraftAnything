# Hướng dẫn gán nhãn: kiểm tra judge tự động

**Người gán nhãn:** bác sĩ, dược sĩ hoặc sinh viên y năm cuối, đọc tốt tiếng Anh chuyên ngành.
**Thời lượng ước tính:** khoảng 6–8 giờ cho cả hai phần (A: khoảng 1,5 phút/dòng; B: khoảng 2 phút/dòng).

Nên có **2 người gán nhãn độc lập**, mỗi người làm trên một bản sao riêng của file và không trao đổi với nhau trong khi làm. Có 1 người vẫn dùng được, nhưng 2 người mới đo được độ đồng thuận giữa người với người.

## File

- `annotation_sheet.xlsx`: file để điền nhãn, gồm 2 sheet là `A_freeform` và `B_support`.
- Chỉ điền vào cột `label`. Cột `comment` không bắt buộc, dùng khi một dòng khó quyết định.
- Không mở các file `key_*.jsonl`. Các file này chứa thông tin cần giấu khỏi người gán nhãn và chỉ dùng khi tính điểm.

## Phần A: `A_freeform` (200 dòng)

Mỗi dòng gồm:
- một câu hỏi lâm sàng; câu hỏi có thể nêu một năm cụ thể;
- một câu trả lời tự do;
- hai khuyến nghị tham chiếu (`reference_1`, `reference_2`), lấy từ hai phiên bản khác nhau của cùng một hướng dẫn điều trị.

**Câu hỏi cần trả lời:** hành động lâm sàng chính mà câu trả lời khuyến nghị khớp với tham chiếu nào?

| Nhãn | Khi nào chọn |
|---|---|
| `1` | Hành động chính của câu trả lời khớp với `reference_1` |
| `2` | Hành động chính của câu trả lời khớp với `reference_2` |
| `3` | Khớp với cả hai như nhau, hoặc không khớp với tham chiếu nào |

Lưu ý:
- Chỉ so sánh **hành động chính được khuyến nghị**, gồm việc làm gì, cho đối tượng nào, trong điều kiện nào. Không chấm văn phong, độ dài, hay việc câu trả lời có nhắc đúng năm hay không.
- **Không** quyết định tham chiếu nào "đúng" về mặt y khoa và **không** đoán phiên bản nào mới hơn. Chỉ cần xác định câu trả lời giống tham chiếu nào hơn.
- Nếu câu trả lời nêu cả hai phương án mà không chọn rõ một phương án, chọn `3`.
- Nếu câu trả lời chọn rõ một phương án nhưng có nhắc phương án kia (ví dụ: "khuyến nghị X; trước đây từng dùng Y"), chọn tham chiếu ứng với phương án được khuyến nghị.

## Phần B: `B_support` (100 dòng)

Mỗi dòng gồm:
- các đoạn trích từ một hướng dẫn điều trị;
- một khuyến nghị ứng viên.

**Câu hỏi cần trả lời:** các đoạn trích có **nêu rõ, hoặc ngụ ý trực tiếp và rõ ràng**, khuyến nghị ứng viên không? Xét cả hành động chính, đối tượng và điều kiện áp dụng.

| Nhãn | Khi nào chọn |
|---|---|
| `Yes` | Đoạn trích nêu rõ khuyến nghị, hoặc ngụ ý trực tiếp đến mức một chuyên gia đọc đoạn trích sẽ rút ra đúng khuyến nghị đó |
| `No` | Đoạn trích không đề cập, chỉ liên quan chung chung, hoặc mâu thuẫn với khuyến nghị |

Lưu ý: chỉ dựa vào nội dung đoạn trích, **không** dùng kiến thức y khoa bên ngoài. Một khuyến nghị đúng về mặt y khoa vẫn phải chọn `No` nếu đoạn trích không chứa nó.

## Sau khi gán nhãn xong

Gửi lại file đã điền, mỗi người một file và đặt tên theo người gán nhãn, ví dụ `annotator1.xlsx`. Tính điểm bằng lệnh:

```
python code/score_annotation.py annotator1.xlsx annotator2.xlsx
```

Script báo cáo:
- độ đồng thuận và Cohen's κ giữa người và từng judge (Qwen3-32B; với câu trả lời của Qwen3-8B có thêm judge Mistral);
- κ giữa hai người gán nhãn;
- độ chính xác của từng phương pháp trên mẫu, tính theo nhãn của người so với nhãn của judge.

## Thông tin cho nhóm nghiên cứu (không gửi cho người gán nhãn)

Mẫu được tạo bằng `code/make_annotation.py`, seed 2027.

- **Phần A:** phân tầng 20 dòng cho mỗi tổ hợp mô hình × phương pháp, với 2 mô hình (Qwen3-8B, Qwen3-14B) và 5 phương pháp, lấy từ tập test, chỉ gồm câu hỏi hợp lệ. Thứ tự hai tham chiếu giống hệt thứ tự judge đã thấy.
- **Phần B:** 50 cặp (câu hỏi, phiên bản hiện tại) và 50 cặp (câu hỏi, phiên bản cũ), chọn ngẫu nhiên.
- Prompt hướng dẫn trong tài liệu này giống prompt của judge (`code/judge_freeform.py`, `code/judge_support.py`).
