# Phát triển phương pháp cho bio-cl

Ngày 16/12/2026. Theo [kế hoạch ACL 2027](PLAN.md), giữ RCD và ưu tiên phân tích câu hỏi ghép cặp. Các ý tưởng dưới đây là hướng mở rộng sau khi chốt thí nghiệm chính.

## Mục tiêu

Cải thiện version-faithful free-form generation, đặc biệt khả năng trả lời recommendation cụ thể đúng phiên bản, và tránh làm giảm chất lượng khi hai phiên bản không thay đổi recommendation liên quan. RCD hiện đã có bằng chứng tốt cho MCQ. Chỉ thay đổi hệ số contrast chưa đủ tạo đóng góp phương pháp mạnh.

## Pilot đã thực hiện

Đã thử bổ sung câu hỏi đối lập vào negative branch. Với query đích q_t, query cùng clinical scenario nhưng hỏi phiên bản kia q_o, positive context C+ và opposite-version evidence E_o, dùng

s(y) = (1 + a + b) log p(y | q_t, C+) - a log p(y | q_t, E_o) - b log p(y | q_o, C+).

b = 0 trả về RCD. a = 0 và C+ gồm cả hai evidence tạo baseline chỉ contrast theo question version. Query pair giữ nguyên options và clinical content. Không thêm nhãn reference vào input model.

Code ở code/probe_query_contrast.py. Đánh giá bằng 3-fold CV theo connected component, chỉ trong component dev set. 157 item có cả current và historical query hợp lệ được sử dụng. Test không được chấm trong pilot này. Alpha, beta và lựa chọn positive context được chọn trong train folds. Báo cáo đầy đủ ở results/QUERY_CONTRAST_DEV_PROBE.md và JSON tương ứng.

So với RCD, biến thể kết hợp tăng ở 4/7 model, hòa ở 1/7 và giảm ở 2/7. Grid lớn hơn cũng làm tăng rủi ro overfit. Không có bằng chứng thống kê để khẳng định cải thiện. Chưa xác minh đầy đủ novelty. Không thay RCD bằng biến thể này trong paper.

Giới hạn bản chất của question contrast là nếu mô hình không phản ứng với việc đổi năm thì hai phân bố gần giống nhau, tín hiệu contrast yếu. Vì vậy cách này có thể giúp một số mô hình đã có version sensitivity nhưng chưa chắc sửa được mô hình hoàn toàn bỏ qua năm.

## Chẩn đoán lỗi còn lại của RCD (16/12/2026, từ prediction đã lưu)

Component test, 544 cặp, RCD theo thiết lập trong bài.

| Quan sát | Số liệu (7 mô hình) | Hệ quả |
|---|---|---|
| Lỗi dồn vào câu lịch sử | Chỉ câu hiện hành sai: 6,2–9,9% số cặp; chỉ câu lịch sử sai: 25,6–37,3% | Phương pháp mới phải nhắm vào câu lịch sử |
| Câu lịch sử RCD sai vẫn chọn đáp án mới | 59–79% số câu sai | Lỗi chính vẫn là override, không phải distractor |
| Routing (chỉ đưa bản cũ) vẫn chọn đáp án mới | 48,2–50,9% câu lịch sử | Prior tham số lấn át evidence ngay cả khi evidence đúng phiên bản |
| Oracle chọn route hoặc RCD cho từng câu | Chỉ hơn RCD 1,3–4,8 điểm | Kết hợp các phương pháp hiện có không đủ |
| Trừ thêm prior closed-book, (1+a+b) log p_t − a log p_o − b log p_closed, chọn (a, b) trên dev | 5/7 mô hình dev chọn b = 0; thay đổi −0,6 đến +0,7 điểm | Tín hiệu prior đã nằm trong phép tương phản phiên bản |
| Mô hình gần như bỏ qua nhãn năm (year-label × order control) | Đảo nhãn năm chỉ đổi −4,0 / −0,5 / −0,5 điểm | Mô hình không dùng ngày, nên chỉnh decoding không dạy được nó dùng ngày |

**Kết luận:** các cách chỉnh trọng số trên p(y | q, E) (α, b, query contrast, AdaCAD) đã cạn. Để tăng sâu hơn cần tín hiệu mới: hoặc chấm điểm ít bị prior chi phối, hoặc thay đổi chính mô hình.

## Ba hướng có cơ sở, xếp theo thứ tự nên thử

**H1. Version-attributed verification (không huấn luyện; pilot được ngay trên 4B).**
- Thay vì hỏi "đáp án cho câu hỏi này là gì" (câu hỏi kích hoạt prior), hỏi riêng từng phương án: "đoạn trích này có nêu khuyến nghị y không?", và lấy p(Yes | E_t, y) − p(Yes | E_o, y).
- Giả thuyết: kiểm chứng (verification) không có vignette thì ít bị prior chi phối hơn sinh đáp án. Evidence-support judge hiện có đã cho thấy mô hình làm tốt việc này.
- Kết hợp: s(y) = RCD(y) + γ · [logit support(y | E_t) − logit support(y | E_o)], chọn γ trên dev.
- Chi phí: 5 phương án × 2 phiên bản × 1.442 query, chạy MCQ yes/no, khoảng 15 phút cho 4B.
- **Mở rộng tự nhiên sang free-form**: tách câu trả lời thành claim rồi kiểm chứng từng claim theo phiên bản, đúng với hướng claim-level ở dưới.
- Đối chiếu bắt buộc: support chỉ với E_t (không tương phản), và RCD.
- Tiêu chí giữ lại: tăng paired accuracy ≥ 3 điểm so với RCD ở ít nhất 5/7 mô hình trên dev CV; nếu không đạt thì dừng.

**H2. Huấn luyện trung thành với ngày bằng hoán đổi phiên bản phản thực tế (counterfactual version-swap tuning; đóng góp phương pháp lớn nhất).**
- Trực tiếp nhắm vào phát hiện mới: mô hình bỏ qua nhãn năm.
- Dữ liệu: lấy cặp evidence của các lineage **không có trong test** (component dev, cộng lineage mới dựng bằng pipeline TempoMed). Tạo các biến thể đảo nhãn năm hoặc đảo thứ tự, trong đó đáp án đúng đi theo năm được hỏi. Như vậy mô hình chỉ có thể đúng nếu đọc ngày.
- Huấn luyện: LoRA SFT hoặc DPO, với cặp (đáp án theo đúng năm, đáp án theo nội dung quen thuộc).
- Đánh giá: crossed control (đảo nhãn phải làm đảo lựa chọn), paired accuracy, locality (MedQA, câu hỏi khuyến nghị không đổi) và quên tri thức y khoa chung.
- Rủi ro: mô hình học shortcut "luôn chọn bản được gắn năm được hỏi" mà không hiểu nội dung. Cần thêm control với nhãn "Version X / Version Y" không có năm.
- Phải kiểm novelty so với Oh et al. 2026 (can thiệp collection date) và Prior et al. 2026.
- Chi phí: cần GPU (LoRA 4B–8B), vài giờ mỗi lần chạy. Hiện bị chặn vì GPU đang bị chiếm.

**H3. Claim-level cho free-form (đã mô tả bên dưới).** Nên làm sau H1, vì H1 cung cấp sẵn bộ kiểm chứng theo phiên bản.

**Không nên làm tiếp:** tìm thêm cách đặt trọng số cho α/β, adaptive α, hay kết hợp route với RCD. Dữ liệu ở trên cho thấy trần của nhóm này thấp.

**Lịch đề xuất:** H1 pilot trước 23/12. Nếu đạt tiêu chí, đưa vào bài ACL như một biến thể của RCD; nếu không, ghi thành kết quả âm trong phụ lục. H2 để cho bản EMNLP 2027 (ARR khoảng tháng 5) hoặc bài tiếp theo.

## Hướng ưu tiên về phương pháp

Xử lý sự thay đổi của recommendation ở mức claim trước khi sinh câu trả lời. Ví dụ một claim bao gồm population, action, condition, dose và interval. Mục tiêu là tạo đầu vào cho generation gồm đúng nội dung thay đổi và những điều kiện không đổi vẫn cần thiết.

1. Căn chỉnh các đoạn của hai phiên bản liên quan cùng clinical decision. Dùng question và retrieved passages, không dùng options hoặc reference answers.
2. Trích xuất hai recommendation dưới cùng schema. Mỗi slot phải có đoạn trích làm bằng chứng hoặc giá trị unknown. Giữ các thành phần unchanged, changed, added và removed.
3. Chọn recommendation của phiên bản được hỏi. Tạo answer plan ghi rõ action và các population/condition giới hạn, tránh trộn action cũ với dose hoặc interval mới.
4. Sinh câu trả lời từ answer plan và evidence đích. Có thể dùng RCD để giảm các candidate version-specific sai, nhưng phải ablate thành phần này.
5. Phân tích câu trả lời thành claim. Kiểm tra support của từng claim với evidence đích. Khi có claim không được support, sửa có giới hạn hoặc nêu thiếu evidence.

Đây là một hướng phương pháp cần kiểm chứng. Các bước extraction, alignment và verification đều có prior work rộng. Điểm cần chứng minh riêng là việc mô hình hóa sự thay đổi theo phiên bản giúp generation vượt extraction/routing thông thường và duy trì đúng các clinical conditions.

## Baseline bắt buộc để đánh giá ý tưởng

| Cấu hình | Câu hỏi được kiểm tra |
|---|---|
| Routing + generation | Mức cơ sở |
| Routing + structured extraction + generation | Lợi ích từ extraction đơn thuần |
| Both evidence + structured comparison + generation | Lợi ích từ prompt so sánh |
| RCD token-level | Lợi ích so với phương pháp hiện tại |
| RCD + reranking hiện có | Lợi ích có vượt selection đã thử không |
| Full method bỏ alignment | Alignment có cần thiết không |
| Full method bỏ verification | Verification có cần thiết không |
| Full method bỏ RCD | Contrast có đóng góp độc lập không |
| Routing + nhiều candidate ở cùng token budget | Loại trừ giải thích bằng số lượt gọi tăng |

Không dùng gold options để trích xuất hoặc chọn recommendation. Judge dùng gold chỉ trong evaluation độc lập. Judge đánh giá cuối không nên đồng nhất với verifier bên trong phương pháp.

## Metrics cần bổ sung

- Accuracy của action trên current và historical query, báo cáo riêng từng loại.
- Tỷ lệ câu trả lời chọn recommendation của phiên bản đối lập.
- Tỷ lệ câu trả lời trộn slot từ hai phiên bản.
- Support ở mức claim, gồm population và condition, không chỉ action.
- Tỷ lệ abstention và accuracy theo coverage, tránh tăng accuracy chỉ vì trả lời ít hơn.
- Chi phí token, latency và số lượt model invocation.
- Hiệu quả trên unchanged recommendations, không chỉ benchmark đã được chọn vì có revision.

## Thiết kế phát triển

Dùng component dev để phát triển schema và prompt. Khóa pipeline trước khi chấm test. Bắt đầu bằng một tập dev nhỏ đã kiểm tra evidence, sau đó thêm một model family khác. Dùng expert annotation trên sample để xác minh extraction và final answer. Nếu lỗi phát sinh từ evidence không đủ hoặc alignment sai, báo cáo theo từng stage.

Cần thêm tập unchanged controls, vì dữ liệu hiện tại chủ yếu có thay đổi. Không kết luận preservation trên facts unchanged chỉ dựa vào benchmark revision. Dùng control wording tương tự, cùng retriever và budget.

Kết quả quyết định là improvement free-form so với routing + extraction tại cùng compute, với cluster CI và kiểm tra bằng nhãn chuyên gia. Nếu không đạt, giữ RCD làm phương pháp chính và trình bày pipeline như phân tích giới hạn.

## Tài liệu liên quan đã xác minh

- AdaCAD, https://aclanthology.org/2025.naacl-long.581/ . Điều chỉnh contrast theo mức xung đột đã là prior work. Không dùng adaptive alpha làm tuyên bố novelty chính.
- CD2, https://aclanthology.org/2024.lrec-main.1466/ . Đã dùng contrast để xử lý conflicting evidence, cần phân biệt việc chọn branch theo guideline version.

Cần tiếp tục rà soát temporal reasoning, claim alignment, evidence-grounded generation và counterfactual question contrast trước khi chốt novelty của hướng mới.
