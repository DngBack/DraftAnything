# Rà soát novelty: Hướng 4 ("quên đúng" / knowledge revision) và Hướng 7 (continual unlearning cho LLM), tính đến 12/2026

Phạm vi: kiểm tra xem các preprint và bài hội nghị cuối 2025–2026 đã làm hai hướng 4 và 7 trong bảng "Cơ hội nghiên cứu cụ thể, bám nguồn" (reports/Tổng quan continual learning hiện nay.md) hay chưa.
Quy ước: **[đã mở]** nghĩa là đã đọc trang abs hoặc HTML trong phiên này. **[snippet]** nghĩa là chỉ thấy qua kết quả tìm kiếm. **[trí nhớ]** nghĩa là trích từ trí nhớ, chưa mở lại trong phiên, nên cần kiểm tra ID, venue và số liệu trước khi trích dẫn.
Đã khoảng 20 lượt search/fetch. Chưa quét OpenReview ICLR 2027 (đang review) và chưa đọc danh sách accepted đầy đủ của EMNLP 2026 hay NeurIPS 2026, nên có thể sót bài.

## Q1. Hướng 4: các công trình gần nhất và kết luận về novelty

### Takeaway
Hướng 4 **đã được làm một phần, và tiền đề của nó sai một phần**. Dòng CKL/TemporalWiki đã có từ 2022 các tập "updated/changed" riêng và metric FUAR, tức là tính đến việc thay tri thức lỗi thời chứ không chỉ phạt mọi thay đổi. Dòng knowledge editing (RippleEdits, MQuAKE, ConflictEdit, WikiBigEdit, ForgetBench) đo kỹ side effect và tình huống xung đột. Bài 2026 (FactProp, evolveQA, ViAdminShift, PARALLELEVENTS, Beyond Endpoint Scores) đang dồn dập vào đúng vùng này. Chỗ còn trống hẹp hơn nhiều: một giao thức **thống nhất across-method** (editing, CPT/LoRA, RAG/memory), dạng **dòng dài, xung đột cao**, chấm ba thứ cùng lúc. Thứ nhất là ghi đè đúng, kiểm bằng nhiều cách hỏi, không chỉ cloze. Thứ hai là giữ tri thức cũ dưới dạng *lịch sử* ("X từng là Y đến 2024"), thay vì xóa sạch. Thứ ba là phạt "cặn cũ" (stale residue) và side effect lên lân cận.

### Cited Findings
**Nền tảng (2021–2024): metric đã có khái niệm "update"**
- Theo một survey năm 2025, Jang et al. (CKL, ICLR 2022) và Kim et al. (2024) chia tri thức thế giới thành ba loại: time-invariant, outdated và new, ứng với ba yêu cầu retention, removal và acquisition. Đây là khung "quên đúng" đã có sẵn. — [Bring Your Own Knowledge survey, 2502.12598](https://arxiv.org/pdf/2502.12598) [snippet]
- CKL (Jang et al., 2110.03215, ICLR 2022) có các tập InvariantLAMA, UpdatedLAMA, NewLAMA và metric FUAR (tỉ lệ quên trên lượng cập nhật cộng thu nhận). — [CKL](https://arxiv.org/abs/2110.03215) [trí nhớ: tên tập và định nghĩa FUAR cần kiểm lại]
- TemporalWiki (Jang et al., EMNLP 2022, 2204.14211) tách dữ liệu Wikipedia/Wikidata giữa các snapshot thành phần Changed và Unchanged. — [TemporalWiki](https://arxiv.org/abs/2204.14211) [trí nhớ]
- Online Continual Knowledge Learning (2311.09632) đề xuất metric cho tốc độ thu nhận tri thức mới và mức giữ tri thức cũ, nhưng không có metric riêng cho việc loại bỏ tri thức lỗi thời. — [OCKL](https://arxiv.org/pdf/2311.09632) [snippet]
- Các benchmark cập nhật tri thức: StreamingQA (2205.11388), RealtimeQA (2207.13332), EvolvingQA (2311.08106), TiC-LM (2504.02107, ACL 2025). — [trí nhớ, chưa mở lại]
- RippleEdits (Cohen et al., TACL 2024, 2307.12976) và MQuAKE (Zhong et al., EMNLP 2023, 2305.14795) đo hệ quả logic và multi-hop sau khi sửa. — [trí nhớ]
- ConflictEdit ("Unveiling the Pitfalls of Knowledge Editing", ICLR 2024, 2310.02129) xây các cặp edit xung đột nhau và metric Conflict Score. Bài báo kết luận mọi phương pháp editing trước đó đều gặp vấn đề knowledge conflict. — [2310.02129](https://arxiv.org/pdf/2310.02129) [snippet]
- WikiBigEdit (2503.05683) là benchmark lifelong editing quy mô lớn, có pipeline tự động liên tục thêm các edit có thật từ Wikidata. — [WikiBigEdit](https://arxiv.org/pdf/2503.05683) [snippet]
- Lifelong editing: WISE (2405.14768, NeurIPS 2024) và UltraEdit (2505.14679). — [trí nhớ]

**AlphaEdit+ (động lực gốc của hướng 4)**
- AlphaEdit+ (Qing Liu, Jianhao Zhang, Ou Wu, Michael Ng, Yi Du; Findings ACL 2026, 2026.findings-acl.728) chỉ ra AlphaEdit gặp khó khi xung đột và bất nhất tri thức cao. Bài đề xuất ba thay đổi. Thứ nhất, nới null-space constraint bằng một ma trận nhiễu tối ưu. Thứ hai, trọng số conflict-aware cho các ràng buộc trước edit. Thứ ba, objective-oriented smoothing. Bài thắng AlphaEdit trên các bộ dữ liệu "khó" do chính tác giả xây và trên benchmark sẵn có. — [ACL Anthology](https://aclanthology.org/2026.findings-acl.728/) [snippet; PDF tải được nhưng không trích được text trong phiên. Chưa xác minh định nghĩa "high conflict" và metric]
- Nền: AlphaEdit (ICLR 2025, 2410.02355) chiếu perturbation lên null space của tri thức cần giữ. — [AlphaEdit](https://arxiv.org/html/2410.02355v4) [snippet]

**Công trình 2026 gần nhất**
- **ForgetBench** (Gu, Zhang, Wang, Wang; 2607.26455; v1 29/07/2026, v2 10/10/2026). Benchmark về động học quên của parametric memory khi continual knowledge editing. Có QA theo concept và theo scenario, dòng tri thức có thứ tự thời gian, "memory age" tính bằng số edit sau đó. Bài đo temporal decay, retention strength và cross-instance stability. Abstract **không** tách ghi đè đúng khỏi quên có hại; nó coi mất tri thức là thứ cần đo. — [ForgetBench](https://arxiv.org/abs/2607.26455) [đã mở abs]
- **Popular Knowledge Propagates More Errors in LLM Knowledge Updating** (Yuji Zhang, …, Dilek Hakkani-Tür, Kathleen McKeown, ChengXiang Zhai, Heng Ji; 2609.08067; 08/09/2026). Bài xây FACTPROP, một đồ thị fact Wikipedia. Họ fine-tune trên các fact và theo dõi những fact lân cận đổi từ đúng sang sai. Kết quả: entity càng phổ biến (degree cao) càng dễ bị hỏng và khi cập nhật thì lan lỗi rộng hơn. Họ đề xuất rehearsal PopAnchor. Bài đo đúng "side effect của cập nhật lên lân cận", nhưng không có metric thưởng cho ghi đè. — [2609.08067](https://arxiv.org/abs/2609.08067) [đã mở abs]
- **Beyond Endpoint Scores** (Heejin Choi; 2609.03900; 03/09/2026). Dòng Wikidata 24 tháng, so periodic hierarchy với cumulative replay trên Qwen2.5-1.5B và Llama-3.2-1B. Thứ hạng đảo theo rank LoRA (dẫn 5,0 điểm ở rank 8, thua 11,6 điểm ở rank 72). Bài khuyến nghị báo cáo quỹ đạo và frontier retention–stability–cost. Abstract không nói có metric riêng cho loại bỏ tri thức lỗi thời. — [2609.03900](https://arxiv.org/abs/2609.03900) [đã mở abs]
- **PARALLELEVENTS / SYNAPSE** (Zheng, Shao, Ritter, Xu; 2609.00184; NeurIPS 2026 main). Benchmark các quỹ đạo sự kiện tương lai hư cấu nhưng mạch lạc, để tránh contamination và tránh kiểu edit counterfactual mâu thuẫn tri thức sẵn có. SYNAPSE tăng QA accuracy thêm 14,23 điểm. Abstract chỉ nêu QA accuracy, không nói về phạt side effect. — [2609.00184](https://arxiv.org/abs/2609.00184) [đã mở abs]
- **evolveQA** (2510.19172) dùng corpus AWS, Azure và WHO có dấu thời gian, câu hỏi chỉnh theo knowledge cutoff của từng mô hình. Mô hình thường trả lời thông tin lỗi thời ở câu hỏi mở, dù vẫn chọn đúng đáp án hiện hành trong trắc nghiệm. Đây là bằng chứng của "cặn cũ" phụ thuộc định dạng hỏi. — [evolveQA](https://arxiv.org/html/2510.19172v1) [snippet]
- **When Facts Change** (Wallat et al., Findings ACL 2026, 2026.findings-acl.103) nghiên cứu xung đột giữa tri thức lưu sẵn và context mới hơn, dựa trên fact Wikipedia vừa thay đổi. — [ACL Anthology](https://aclanthology.org/2026.findings-acl.103.pdf) [snippet]
- **Reproducibility of DYNAMICQA vs MULAN** (2603.15892, 03/2026). Hai benchmark này cho kết luận ngược nhau về việc fact thời gian có dễ cập nhật hơn không. Bài kết luận rằng thiết kế dataset, metric và kích cỡ mô hình quyết định kết quả. Đây là cảnh báo trực tiếp về tính hợp lệ của metric. — [2603.15892](https://arxiv.org/abs/2603.15892) [snippet]
- **ViAdminShift** (Lam & Nguyen; 2611.03171; 02/11/2026). Benchmark tiếng Việt về đợt sáp nhập hành chính 01/07/2025 (63 xuống 34 tỉnh), gồm 7.995 item, có bảng chuyển đổi cũ sang mới và đơn vị không đổi làm đối chứng. Ít nhất 20/67 mô hình biết về cải cách nhưng phần lớn vẫn trả tỉnh cũ. Thêm một ngày tháng trần có thể khôi phục đáp án mới. Bài chỉ probing và RAG passage, không benchmark editing hay fine-tuning, và không đo ripple. — [2611.03171](https://arxiv.org/abs/2611.03171) [đã mở abs]
- **TRACK** (2601.15495, 01/2026) kiểm tra edit có lan vào suy luận nhiều bước khi có xung đột không, dùng xung đột từ tri thức thật thay vì counterfactual. — [TRACK](https://arxiv.org/pdf/2601.15495) [snippet]
- Trong không gian **agent memory (phi tham số)**:
  - STALE (Chao et al., 2605.06527, 05/2026): 400 tình huống xung đột ngầm, 1.200 truy vấn, ba chiều đánh giá là state resolution, premise resistance và implicit policy adaptation. — [STALE](https://arxiv.org/pdf/2605.06527) [snippet]
  - Supersede (2606.27472): trên subset knowledge-update của LongMemEval, độ chính xác giảm từ 92% xuống 77% khi dùng bounded memory. — [Supersede](https://arxiv.org/html/2606.27472v1) [snippet]
  - Memora/FAMA (2604.20006): metric phạt việc dựa vào memory đã bị thay thế. — [snippet gián tiếp, chưa mở]
  - Temporal validity trong RAG memory (2606.26511): RAG trả giá trị đã bị thay thế 15–40% số lần. — [2606.26511](https://arxiv.org/pdf/2606.26511) [snippet]

### Inferences
- **Kết luận: partially done.** Câu "metric CL cổ điển phạt mọi thay đổi" chỉ đúng với metric kiểu BWT trong CL tổng quát. Riêng nhánh continual knowledge learning thì đã có tập "updated" từ 2022, nên reviewer quen CKL sẽ bắt lỗi ngay nếu paper đóng khung như thể chưa ai làm. Phía agent memory (STALE, FAMA, Supersede) đã có metric "phạt dùng tri thức bị thay thế", nhưng chỉ cho memory phi tham số.
- **Gap còn lại, theo mức độ cụ thể giảm dần:**
  1. *Đánh giá thống nhất across-method dưới xung đột cao.* Hiện editing (CounterFact, WikiBigEdit, ForgetBench), CPT/LoRA (TemporalWiki, TiC-LM, Beyond Endpoint) và RAG/memory (STALE, evolveQA) dùng metric riêng, không so trực tiếp được. Chưa thấy benchmark nào chạy cả ba họ phương pháp trên **cùng một dòng cập nhật có thật** với cùng bộ metric.
  2. *Ghi đè ≠ xóa.* Chưa thấy metric nào đòi mô hình vừa trả đáp án mới cho câu hỏi hiện tại, vừa giữ đáp án cũ cho câu hỏi có mốc thời gian ("năm 2023 tỉnh của X là gì?"). Với ViAdminShift hay Wikidata có qualifier start/end time, đây là ground truth khách quan. Đây có lẽ là điểm novelty sạch nhất, nhưng **chưa kiểm hết**: CKL/TemporalWiki có thể đã có một phần, và các bài temporal QA như TempLAMA/Dhingra et al. 2022 [trí nhớ] làm time-conditioned QA.
  3. *Cặn cũ theo định dạng hỏi.* evolveQA cho thấy trắc nghiệm và câu hỏi mở cho kết quả khác nhau. Một metric "stale residue" đo qua paraphrase, multi-hop, câu hỏi mở và premise-laden sẽ là phần mở rộng có cơ sở.
  4. *Side effect có cấu trúc.* FactProp đã đo lan lỗi theo đồ thị, nên phần này **không còn mới** nếu làm riêng. Chỉ còn giá trị khi gộp vào metric tổng hợp.
- AlphaEdit+ đóng vai động lực nhưng tự nó đã xây "challenging datasets" có xung đột cao. Một benchmark mới phải chứng minh nó khác những bộ đó, tức là cần đọc kỹ PDF.

### Gaps
- Chưa trích được text PDF của AlphaEdit+: định nghĩa "high conflict", tên dataset và metric cụ thể vẫn chưa xác minh.
- Chưa mở Memora/FAMA (2604.20006) và full text ForgetBench, Beyond Endpoint, PARALLELEVENTS để biết họ có metric "overwrite" riêng không. Abstract không nói.
- Chưa kiểm định nghĩa chính xác FUAR và cách TemporalWiki chấm phần Changed.
- Chưa quét danh sách EMNLP 2026 accepted và OpenReview ICLR 2027. Khả năng có bài trùng ở hai nơi này là thật, vì vùng này đang rất nóng: ít nhất 6 bài liên quan chỉ trong 07–11/2026.

## Q2. Hướng 4: câu hỏi phản biện, khả thi, độ hợp với ACL/EMNLP

### Takeaway
Rủi ro lớn nhất là reviewer coi đây là "thêm một benchmark knowledge editing". Hai rủi ro kế tiếp là ground truth "lỗi thời" mơ hồ, và metric tổng hợp bị game (ví dụ trả lời "không biết", hoặc gắn date prefix). Khả thi ở quy mô 0,5–8B: editing và LoRA trên 1–8B là rẻ, như Beyond Endpoint chỉ dùng mô hình 1–1,5B. Hướng này hợp với ACL/EMNLP nếu là bài benchmark kèm phân tích.

### Cited Findings
- Kết luận về xung đột tri thức thời gian thay đổi theo thiết kế dataset, metric và kích cỡ mô hình (DYNAMICQA và MULAN ngược nhau). — [2603.15892](https://arxiv.org/abs/2603.15892) [snippet]
- Một tiền tố ngày tháng có thể khôi phục đáp án mới trong nhiều trường hợp. Đây là đường tắt mà metric phải kiểm soát. — [ViAdminShift](https://arxiv.org/abs/2611.03171) [đã mở abs]
- Thứ hạng phương pháp đảo theo thời điểm đánh giá và dung lượng LoRA. Endpoint score một điểm có thể sai. — [Beyond Endpoint Scores](https://arxiv.org/abs/2609.03900) [đã mở abs]
- Bộ dữ liệu counterfactual mâu thuẫn tri thức sẵn có và dễ bị contamination. Đó là lý do PARALLELEVENTS dùng sự kiện tương lai hư cấu. — [2609.00184](https://arxiv.org/abs/2609.00184) [đã mở abs]
- Kết quả "Knowledge Updating? No More Model Editing! Just Selective Contextual Reasoning" (2503.05212) cho rằng in-context/RAG có thể thắng editing. Đây là baseline bắt buộc. — [trí nhớ, chưa mở]

### Inferences
**Câu hỏi phản biện cứng (và hướng trả lời):**
1. *"Lỗi thời" có định nghĩa rõ không?* Chỉ rõ khi fact có hiệu lực theo thời gian và có nguồn chính thức, ví dụ Wikidata với qualifier start/end time, hoặc văn bản pháp quy như bảng chuyển đổi của ViAdminShift. Tri thức tranh cãi, khoa học đang tiến triển hay quan điểm thì không có ground truth. Cần giới hạn phạm vi bằng một taxonomy rõ: thay thế, hết hiệu lực, sửa sai, mâu thuẫn chưa phân xử.
2. *Ai quyết định ground truth?* Nếu là Wikidata thì có nhiễu và độ trễ. Cần đo agreement giữa người chú thích (ViAdminShift báo κ = 0,91 và 0,89) và báo cáo tỉ lệ nhãn sai.
3. *Vì sao là CL chứ không phải editing?* Phải có **dòng dài**, có học thêm kỹ năng hoặc dữ liệu chen giữa, và so cả CPT/LoRA, replay, RAG, editing. Nếu chỉ chạy ROME/MEMIT/AlphaEdit thì đó là một bài editing.
4. *Counterfactual hay thật?* CounterFact-style bị chê là phi thực tế. Fact thật thì contamination theo cutoff. Cần dùng thay đổi sau cutoff của mọi mô hình được đánh giá, hoặc dùng dòng hư cấu nhưng nhất quán như PARALLELEVENTS, và giải thích trade-off.
5. *Game metric.* Mô hình có thể từ chối hoặc hedge ("tùy thời điểm") để né phạt. Date prefix cũng có thể là đường tắt. Cần phạt abstention, chấm bằng câu hỏi mở và trắc nghiệm, có điều kiện có/không có tín hiệu thời gian, và báo các thành phần riêng thay vì chỉ một điểm gộp.
6. *Metric gộp có ổn định không?* Theo Beyond Endpoint, cần báo quỹ đạo theo bước và sweep dung lượng.
7. *Có khác ForgetBench, FactProp, AlphaEdit+ datasets không?* Phải có bảng so sánh tính năng rõ ràng.

**Baseline bắt buộc:** fine-tune hoặc LoRA thẳng; replay (cumulative, periodic); ít nhất một locate-then-edit (MEMIT hoặc AlphaEdit, AlphaEdit+ nếu có code); một lifelong editor (WISE hoặc UltraEdit); RAG hoặc in-context với tài liệu mới; oracle retrain hoặc "base + full current context".

**Khả thi:** dữ liệu Wikidata diff hoặc ViAdminShift có sẵn. Mô hình Qwen2.5/Llama-3.x 0,5–8B, có EasyEdit cho editing. Một GPU A100/H100 là đủ cho dòng khoảng 10³–10⁴ edit [ước lượng, chưa kiểm]. Hợp ACL/EMNLP Resources & Evaluation track. Có lợi thế nếu đa ngôn ngữ (ví dụ tiếng Việt qua ViAdminShift) vì ít người làm.

### Gaps
- Không tìm thấy bằng chứng trực tiếp về việc reviewer ACL 2026 đánh giá các bài benchmark knowledge-update ra sao.
- Chưa xác minh code AlphaEdit+ có công khai không.

## Q3. Hướng 7: các công trình gần nhất và kết luận về novelty

### Takeaway
Về **phương pháp**, continual unlearning cho LLM **đã đông**: O3 (ICLR 2025), ALKN (ICML 2025), FIT (2026, 300 request, 14B, có relearning và quantization attack), CURaTE (Findings ACL 2026), COP (10/2026), ICCU (AACL 2026), Forgetting-MarI. Về **benchmark**, multimodal đã có hai cái (ICU-Bench, MLUBench), còn text LLM chỉ có PCH, nhỏ và tổng hợp. **Kết luận: partially done.** Phần còn trống là đánh giá ở text LLM gộp ba thứ, mà chưa bài nào làm cùng lúc: (i) side effect tích lũy lên **khái niệm lân cận về ngữ nghĩa**, không phải retain set OOD; (ii) relearning/rebound **xuyên dòng**, tức là unlearn request k có làm request cũ hồi phục không, và relearning một request có kéo theo request khác không; (iii) dòng **xen kẽ học và xóa**, đúng chỗ nối với hướng 4.

### Cited Findings
**Phương pháp continual unlearning cho LLM**
- **FIT to Forget** (Xu, Du, Fang, Xiao, Huang, Hong, Ye, Hu; PolyU và Ant Group; 2601.21682; v1 01/2026, v2 07/05/2026; venue chưa rõ). Bài xây benchmark **PCH** (Personal, Copyright, Harmful; 600 mẫu tổng hợp, 200 mỗi loại), chạy tới **300 request** với điểm đo ở 60, 120, …, 300. Mô hình: Yi-6B, Llama-2-7B-chat, Llama-3-8B (cả Instruct) và Qwen3-14B. Metric: Forget Degree, Retain Utility, MMLU, CSQA, GSM8K. Tấn công khôi phục: relearning (dữ liệu mixed, retain-only hoặc unrelated, không cần forget set) và lượng tử hóa int4. Baseline: GA, GA+GD, GA+KL, NPO, NPO+KL, RLabel, PISCES, O3, ALKN. Phần lớn công trình trước đây chỉ dùng dưới 10 request. Unlearning liên tục làm forget và retain accuracy sụt nhanh, tích lũy từ khoảng 25 request. **Không có** test side effect lên khái niệm lân cận, vì retain set của PCH được xây cho OOD với dữ liệu pretraining. — [FIT v2](https://arxiv.org/html/2601.21682v2) [đã mở HTML, đọc 100k/151k ký tự]
- **O3** (Gao et al., ICLR 2025, "On Large Language Model Continual Unlearning"): orthogonal LoRA cộng phát hiện OOD lúc suy luận. — trích trong [FIT](https://arxiv.org/html/2601.21682v2) [arXiv ID 2407.10223 theo trí nhớ]
- **ALKN** (Wuerkaixi et al., ICML 2025, "Adaptive Localization of Knowledge Negation for Continual LLM Unlearning"). — trích trong FIT. Kết quả tìm kiếm cho một PDF ở [2611.02620](https://arxiv.org/pdf/2611.02620). **ID này lạ so với venue ICML 2025, cần kiểm.**
- **CURaTE** (Bae, Lee, Yang; 2604.14644; 16/04/2026; Findings ACL 2026). Không sửa trọng số: một sentence embedding phát hiện truy vấn khớp với forget request thì từ chối. Bài tuyên bố "near perfect knowledge preservation over any number of updates". — [CURaTE](https://arxiv.org/abs/2604.14644) [đã mở abs]
- **COP: Preserving Utility in Continual LLM Unlearning via Orthogonal Projections** (Belieni, Erthal, de Souza da Silva, Mesquita; 2610.40483; 29/10/2026). Chiếu gradient lên phần bù trực giao của các subspace activation từ forget set cũ, chạy trên TOFU và RWKU. Abstract không nhắc relearning hay side effect lân cận. — [2610.40483](https://arxiv.org/abs/2610.40483) [đã mở abs]
- **ICCU** (AACL 2026): gom các luật của các request liên tiếp vào một kho chung, không cập nhật tham số. — [2026.aacl-long.269](https://aclanthology.org/2026.aacl-long.269.pdf) [snippet]
- **Forgetting-MarI** (2511.11914): giao thức nhiều giai đoạn, chia forget set thành ba phần rời và unlearn tuần tự. Đây là dòng rất ngắn. — [2511.11914](https://arxiv.org/pdf/2511.11914) [snippet]

**Benchmark continual unlearning**
- **ICU-Bench** (2605.05938, 05/2026, MLLM): 100 forget task tuần tự, 9.500 ảnh tài liệu, 16.000 cặp QA về quyền riêng tư. Đo historical forgetting, forgetting rebound, retained utility và stability. Bài thấy side effect tích lũy lên tri thức không phải mục tiêu, và có phương pháp đạt forget accuracy thấp chỉ nhờ phá hỏng mô hình. — [ICU-Bench](https://arxiv.org/abs/2605.05938) [snippet]
- **MLUBench** (2606.12809, ICML 2026, PMLR v306): 127 entity, 9 lớp, lifelong unlearning cho MLLM. — [MLUBench](https://proceedings.mlr.press/v306/li26z.html) [snippet]
- MUSE (2407.06460) có trục đánh giá khả năng chịu nhiều request liên tiếp ("sustainability"). — [trí nhớ, cần kiểm]
- Benchmark single-shot: TOFU (2401.06121), WMDP (2403.03218), RWKU (2406.10890, có neighbor set), OpenUnlearning (2506.12618). — [trí nhớ]

**Relearning, side effect, độ tin cậy của đánh giá**
- **Distance Is Not Enough / FRAG** (Chen et al.; 2608.25429; v1 26/08/2026, v2 31/10/2026; EMNLP 2026 main). Khoảng cách trong weight space dự đoán kém độ bền trước relearning. Bài đề xuất FRAG (training-free, không cần chạy tấn công) và FRP. Abstract không nói có thiết lập tuần tự. — [2608.25429](https://arxiv.org/abs/2608.25429) [đã mở abs]
- Relearning-resilient unlearning qua Sharpness-Aware Minimization (Fan et al., 2502.05374, ICML 2025 [venue theo trí nhớ]): lấy dữ liệu relearning từ forget set hoặc từ dữ liệu không liên quan. — [2502.05374](https://arxiv.org/pdf/2502.05374) [snippet]
- **PrivUn** (2604.22076): ripple effect ẩn và "shallow forgetting" trong unlearning quyền riêng tư. Bài cho rằng TOFU, MUSE và WMDP chỉ kiểm attacker thụ động. — [PrivUn](https://arxiv.org/pdf/2604.22076) [snippet]
- **Forget Narrowly, Retain Broadly** (2607.09236): coi unlearning là bài toán generalization bất đối xứng. — [2607.09236](https://arxiv.org/pdf/2607.09236) [chỉ tiêu đề]
- Ripple effect của unlearning tri thức có hại (2407.02855): xóa một số instance có hại lan sang tri thức có hại xung quanh. — [2407.02855](https://arxiv.org/pdf/2407.02855) [snippet]
- Bằng chứng relearning và quantization phá unlearning: Hu et al. "Jogging the memory" (2406.13356), Deeb & Roger (2410.08827), Łucki et al. (2409.18025), Zhang et al. quantization (2410.16454). — [trí nhớ, chưa mở]
- Twardowski (Dagstuhl 25432) có nêu continual unlearning là bài toán mở. — nguồn trong báo cáo gốc [không mở lại]

### Inferences
- **Không nên làm "một phương pháp continual unlearning mới" ở mức 0,5–8B.** Đã có ít nhất 7 phương pháp (O3, ALKN, FIT, CURaTE, COP, ICCU, MarI). FIT đã đặt chuẩn 300 request kèm relearning và quantization. Một method paper mới sẽ phải thắng FIT, O3, ALKN và COP trên PCH, TOFU và MUSE, và vẫn chỉ là cải tiến từng bước.
- **Gap đánh giá có thật ở text LLM:**
  1. *Side effect lên lân cận ngữ nghĩa theo dòng.* PCH dùng retain set OOD, còn COP dùng TOFU/RWKU single-domain. ICU-Bench có đo nhưng ở multimodal. Một benchmark text với các vành lân cận theo mức độ (cùng entity khác thuộc tính, entity liên quan 1 hop, cùng loại, không liên quan) và đo theo từng bước của dòng thì chưa thấy.
  2. *Relearning xuyên request.* Chưa thấy bài nào hỏi: relearn một phần nhỏ của request j có làm hồi phục request i ≠ j không (rebound dây chuyền)? Request về sau có làm hồi phục request trước không? ICU-Bench có "forgetting rebound" nhưng cho MLLM.
  3. *Đánh giá phương pháp không sửa trọng số.* CURaTE và ICCU (dạng guardrail hoặc refusal) đạt "preservation" gần hoàn hảo theo định nghĩa. Benchmark cần một trục cho biết tri thức có còn trong trọng số không (probe, relearning, white-box), nếu không thì metric bị game.
  4. *Dòng xen kẽ học, cập nhật và xóa.* Đây là cầu nối với hướng 4 và có vẻ chưa ai làm. Cơ sở cho nhận định này: không thấy kết quả tìm kiếm nào; độ tin cậy trung bình.

### Gaps
- Chưa đọc 51k ký tự cuối của FIT. Có thể có phần phân tích side effect hoặc limitation.
- Chưa xác minh arXiv ID và venue của O3, ALKN, và venue của FIT.
- Chưa mở full PrivUn, Forget Narrowly hay COP. Một trong số đó có thể đã đo ripple theo dòng.
- Không tìm thấy benchmark nào tên kiểu "continual MUSE" hay "sequential TOFU" chuẩn hóa cho text LLM. Có thể vẫn tồn tại mà phiên này chưa tìm ra.

## Q4. Hướng 7: câu hỏi phản biện, khả thi, độ hợp với ACL/EMNLP

### Takeaway
Câu hỏi khó nhất là **tính hợp lệ của đánh giá**: "đã quên" nghĩa là gì khi relearning và quantization khôi phục được, và khi phương pháp refusal hay guardrail lách được metric. Bài nên là một bài **evaluation/analysis** với giao thức tấn công chuẩn, không phải bài method. Khả thi tốt ở 1–8B; FIT dùng 6–14B, PCH chỉ 600 mẫu. Hợp ACL/EMNLP (FRAG ở EMNLP 2026, CURaTE ở Findings ACL 2026), nhưng cạnh tranh cao.

### Cited Findings
- Có phương pháp đạt forget accuracy thấp chỉ nhờ làm hỏng mô hình, nên metric forget đơn lẻ bị game. — [ICU-Bench](https://arxiv.org/abs/2605.05938) [snippet]
- Khoảng cách trong weight space dự đoán kém độ bền trước relearning, vì cập nhật ngẫu nhiên hay phá hủy cũng làm giảm hiệu năng. — [FRAG, EMNLP 2026](https://arxiv.org/abs/2608.25429) [đã mở abs]
- Benchmark phổ biến (TOFU, MUSE, WMDP) chỉ kiểm attacker thụ động. — [PrivUn](https://arxiv.org/pdf/2604.22076) [snippet]
- Phương pháp kiểu refusal không đổi tham số tuyên bố giữ tri thức gần hoàn hảo. — [CURaTE](https://arxiv.org/abs/2604.14644) [đã mở abs]
- FIT loại O3 khỏi downstream eval vì cơ chế OOD động không khớp giao thức cố định. Điều này cho thấy so sánh giữa các họ phương pháp đã có vấn đề giao thức. — [FIT](https://arxiv.org/html/2601.21682v2) [đã mở]

### Inferences
**Câu hỏi phản biện cứng:**
1. *Ground truth "đã quên" là gì?* Chuẩn vàng là mô hình retrain không có dữ liệu đó (như TOFU, MUSE). Ở dòng 300 request thì retrain oracle cho mỗi bước rất đắt. Cần dùng dữ liệu tổng hợp được inject bằng fine-tune, để biết chắc oracle là "base trước khi inject". Đổi lại phải chấp nhận khoảng cách với tri thức pretraining thật.
2. *Relearning eval có hợp lệ không?* Relearning bằng chính forget set thì luôn khôi phục được, nên điểm đó vô nghĩa. Cần so với baseline "học từ đầu trên mô hình chưa từng biết": nếu tốc độ relearn bằng tốc độ học mới thì đã quên thật. Cũng cần chuẩn hóa ngân sách tấn công (số bước, learning rate, dữ liệu liên quan hay không liên quan).
3. *Vì sao là CL chứ không phải unlearning?* Phải thể hiện hiện tượng chỉ có ở dòng dài: tích lũy, rebound, tương tác giữa các request, xen kẽ với học mới. FIT đã cho thấy sụp từ khoảng 25 request, nên đóng góp phải vượt qua phát hiện đó.
4. *Side effect lên "khái niệm liên quan": ai định nghĩa liên quan?* Dùng đồ thị tri thức (như FACTPROP) hoặc embedding similarity. Cần phân biệt lân cận *nên* bị xóa theo (ví dụ suy diễn được ra dữ liệu bị xóa) với lân cận *phải* giữ. Ranh giới này chính là ripple effect và còn tranh cãi.
5. *Refusal hay guardrail có tính là unlearning không?* Cần hai bảng riêng (behavioral và weight-level), hoặc bắt buộc tấn công white-box.
6. *Synthetic hay thật?* PCH tổng hợp, TOFU tác giả hư cấu. Reviewer sẽ hỏi kết quả có chuyển sang tri thức thật (WMDP, nhân vật thật trong RWKU) không.

**Baseline bắt buộc:** GA, GA+GD, NPO(+KL), RMU (WMDP), SimNPO [trí nhớ]; O3; ALKN; FIT; COP; ít nhất một phương pháp không sửa trọng số (CURaTE hoặc ICCU); oracle retrain ở vài checkpoint; tấn công relearning, quantization int4, paraphrase/jailbreak.

**Khả thi:** gradient-based unlearning trên 1–8B với dòng 100–300 request, mỗi request vài chục mẫu, nằm trong tầm 1–4 GPU [ước lượng]. Benchmark khó vì cần oracle; dữ liệu inject tổng hợp giải quyết được phần này.

**Liên hệ hướng 4 (đề xuất hợp nhất):** một benchmark "vòng đời tri thức" text-only với dòng gồm ba loại thao tác: thêm, sửa (revision) và xóa (unlearning). Bộ metric chung gồm: tỉ lệ ghi đè đúng, giữ tri thức lịch sử, cặn cũ, rò rỉ của phần đã xóa dưới relearning và quantization, và side effect theo vành đồ thị. Đây là khung chưa thấy ai làm trong phiên này. Nhưng cần quét thêm ICLR 2027 OpenReview và EMNLP 2026 trước khi chốt.

### Gaps
- Chưa có số liệu về chi phí GPU thực tế của FIT hay COP để ước lượng ngân sách.
- Chưa xác minh SimNPO và RMU ID; chưa kiểm OpenUnlearning có hỗ trợ dòng tuần tự không.
- Chưa tìm thấy dữ liệu về tỉ lệ chấp nhận hay phản hồi reviewer cho các bài unlearning benchmark tại ACL/EMNLP 2026.
