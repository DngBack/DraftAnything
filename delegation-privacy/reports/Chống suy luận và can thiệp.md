# Che chữ chưa đủ: phải chặn được suy luận

**Che, xóa hay viết lại thông tin trước khi ủy quyền cho LLM/VLM/agent không còn được coi là bảo vệ khi đối thủ là một LLM. Mọi họ sanitization đều đã bị phá trong ít nhất một công bố.** Gỡ PII bằng Azure vẫn để 74% thông tin MedQA suy ra được. Che thực thể vẫn để agent có web search nhận diện 85,3% bản ghi. DP cấp từ bị LLM khôi phục 72–94%. Ẩn trạng thái trong mô hình (hidden state) ở lớp giữa bị đảo ngược tới 86,88 token F1 trên một prompt tư vấn y khoa dài 4.112 token. Phòng thủ tốt nhất hiện nay đặt một **đối thủ LLM vào vòng lặp** (Staab ICLR 2025, IncogniText, SEAL, AgentStealth, GRASP, AURA). Nhưng gần như tất cả được huấn luyện và đánh giá trước *cùng một kiểu* đối thủ cố định, không truy xuất, không học trên đầu ra của phòng thủ. Không phương pháp nào được chứng minh vững trước đối thủ thích nghi mà vẫn giữ utility lâm sàng. Ở phía can thiệp nội tại (steering, neuron, attention head, SAE, concept erasure, unlearning, sanitization hidden state), các phương pháp phân bố theo độ chi tiết điều khiển như sau:

| Độ chi tiết | Hiện trạng |
|---|---|
| Toàn cục | Có, nhiều phương pháp |
| Theo loại | Có |
| Theo một tập nhỏ policy cố định | REPAIR (4 policy); steering theo trục CI |
| **Theo từng mục trong ngữ cảnh** | **Trống** |

Lớp này còn bốn lỗi hợp lệ hệ thống:

1. Chỉ 1/36 (2,8%) can thiệp SAE "chặn PII" qua được đối chứng hướng ngẫu nhiên.
2. "0% rò rỉ" của steering CI đi kèm helpfulness sụp từ 4,58 xuống 1,00.
3. Unlearning bị học lại ≥88% chỉ bằng fine-tune nhỏ.
4. Không bài can thiệp privacy nào có tấn công thích nghi.

Một điểm cấu trúc quan trọng hơn mọi con số: trong ủy quyền tới API từ xa, *không ai sửa được nội tại của mô hình bên nhận*. Vì vậy can thiệp nội tại chỉ có nghĩa ở ba chỗ: (a) minimizer cục bộ, (b) agent tự host trước người nhận đầu ra, và (c) phần lớp đầu do client chạy trong split inference. Khuyến nghị cho chương trình MinNec-Med gồm ba điểm.

- **Đóng góp phương pháp chính:** một minimizer theo mục đích, *đóng dưới suy luận*. Nó được huấn luyện trước một **quần thể đối thủ được làm mới** (thang A0–A5, gồm inverter fine-tune trên chính đầu ra của nó và đối thủ liên kết quần thể), với mục tiêu lợi thế suy luận trên prior ≤ δ cho tập bí mật *phụ thuộc mục đích*.
- **Can thiệp nội tại có hai vai trò.** Thứ nhất, nó là công cụ đo: probe trên hidden state của mô hình proxy làm phần thưởng dày, rẻ, và được kiểm chứng chéo với đối thủ sinh. Thứ hai, nó là nhánh phương pháp thứ hai: cổng theo từng mục có điều kiện mục đích cho agent lâm sàng tự host, lấp ô "per-item" còn trống.
- Kế hoạch 14 tuần bên dưới có tiêu chí go/no-go định lượng ở mỗi mốc.

> **Quy ước độ tin cậy.**
> - **[V]** = người ghi chú đã đọc trang gốc (thường chỉ abstract) trong phiên 2026-11-25.
> - **[S]** = chỉ thấy qua snippet tìm kiếm; con số chưa kiểm.
> - **[K]** = kiến thức nền; URL được nêu nhưng không mở lại.
> - Nhận định đánh dấu *suy luận* là của người tổng hợp. Ngưỡng go/no-go là *đề xuất*, không phải số liệu từ nguồn.
> - Nhiều bài 2026 là preprint arXiv chưa bình duyệt.

## Mọi lớp che đều đã bị LLM suy ngược, và đối thủ mạnh nhất là đối thủ có truy xuất

Bức tranh tấn công 2024–2026 có một quy luật đơn giản. Độ mạnh của đối thủ phụ thuộc chủ yếu vào hai yếu tố: (i) **kiến thức nền hoặc khả năng truy xuất**, và (ii) **việc được thấy cặp (đã che, bản gốc)**. Mô hình lớn hơn hay prompt khéo hơn chỉ là yếu tố phụ. AgentDoxx tách web search thành một biến trong 822 bản phỏng vấn tổng hợp gắn với người thật. Kết quả theo từng điều kiện:

- **Không có search:** mô hình mở chỉ nhận diện được 15–28%.
- **Mục tiêu xuất hiện trong kết quả truy xuất:** tỷ lệ thành công vượt 88%.
- **Có che thực thể:** vẫn có ít nhất một đối thủ thành công trên 85,3% mẫu.
- **Có chỉ dẫn privacy:** chỉ dẫn "chặn việc gọi tên nhưng không chặn truy xuất". Có cấu hình đạt 0% gọi tên mà vẫn truy ra chủ thể ở tới 62% bản ghi.

Nguồn: [V] ([arXiv 2610.05586](https://arxiv.org/abs/2610.05586)). Yếu tố thứ hai thể hiện ở tấn công tái dựng văn bản DP của Pang và cộng sự (RAID 2025). Chỉ cần cho LLM xem vài cặp mẫu làm chỉ dẫn, đối thủ hộp đen đã khôi phục được **72,18% (LLaMA-2-70B) tới 94,01% (Claude-3.5 Sonnet)** văn bản đã qua DP cấp từ trên WikiMIA [V]. Mức ε = 12 chỉ thấy qua snippet [S] ([arXiv 2410.12443](https://arxiv.org/abs/2410.12443)). Hệ quả phương pháp luận là *suy luận*: **một phòng thủ chỉ được đánh giá trước LLM zero-shot không truy xuất là được đánh giá trước đối thủ yếu nhất có thể**.

Trong miền lâm sàng, bằng chứng đã đủ để bác bỏ giả định "sạch Safe Harbor là an toàn":

- *A False Sense of Privacy* cho thấy gỡ PII bằng Azure **"không bảo vệ 74% thông tin"** trên MedQA. Chi tiết vô hại như sinh hoạt xã hội thường ngày đủ để suy ra tuổi hay tiền sử dùng chất. Thêm DP thì giảm rủi ro nhưng "giảm utility đáng kể" [V] ([arXiv 2504.21035](https://arxiv.org/abs/2504.21035)).
- DIRI tái định danh **9%** ghi chú dù ClinicalBERT đã che hết PII có nhãn ([arXiv 2410.17035](https://arxiv.org/pdf/2410.17035)).
- Retrieval + infilling khôi phục **tới 80%** span đã khử định danh ([arXiv 2505.12859](https://arxiv.org/pdf/2505.12859v1)).
- Trên 222.949 ghi chú NYU Langone đã qua Philter, rủi ro tái định danh *duy nhất* tối đa chỉ 0,34%, nhưng độ chính xác suy thuộc tính "vượt xa ngẫu nhiên" [S, cần kiểm con số] ([arXiv 2602.08997](https://arxiv.org/pdf/2602.08997)).

Ở phía phát hiện, Palacios và cộng sự cho thấy LLM đã vượt hệ chuyên dụng: F1 tốt nhất 0,918 so với 0,779 của TiDE, recall cuối 0,981, và LLM còn tìm ra 227 span PHI mà bộ nhãn vàng bỏ sót [V] ([arXiv 2608.17051](https://arxiv.org/abs/2608.17051)). Ghép hai mảng lại cho một kết luận định vị *suy luận*: **bộ phát hiện không còn là nút cổ chai. Nút cổ chai là suy luận ngữ nghĩa từ chính phần thông tin được giữ lại hợp lệ.** Với bệnh hiếm, chính chẩn đoán là tựa định danh, mà tác vụ lại cần chẩn đoán.

Dòng suy luận thuộc tính kiểu Staab đã chuyển từ văn bản công khai sang chính kênh ủy quyền. *Beyond Memorization* (ICLR 2024) cho GPT-4 khoảng 85% top-1 trên 8 thuộc tính của PersonalReddit [K] ([arXiv 2310.07298](https://arxiv.org/abs/2310.07298)). InferPriv (10/2026) đặt bài toán gần với ủy quyền hơn: bên nhận *câu trả lời* của trợ lý cho một tác vụ thường ngày suy ra thuộc tính nhạy cảm của người dùng. Khi có system prompt privacy, ba mô hình frontier đạt rò rỉ trực tiếp gần 0 nhưng **vẫn còn 16,2–25,2% rò rỉ suy luận** [V] ([arXiv 2610.34640](https://arxiv.org/abs/2610.34640)). Như vậy đầu ra của mô hình được ủy quyền là một kênh rò rỉ riêng, độc lập với việc đầu vào đã được tối thiểu hóa hay chưa.

Khi pipeline gửi biểu diễn thay vì văn bản, gánh chứng minh đổi chiều hẳn sang phía phòng thủ:

| Kênh lộ | Tấn công | Kết quả |
|---|---|---|
| Embedding | Vec2Text | Khôi phục khoảng 92% đầu vào 32 token chính xác [K] và tên bệnh nhân đầy đủ từ embedding ghi chú MIMIC [S] ([arXiv 2310.06816](https://arxiv.org/abs/2310.06816)) |
| Embedding | ALGEN (ACL 2025) | Chỉ cần vài cặp mẫu, chuyển giao được qua miền và ngôn ngữ; không phòng thủ nào được khảo sát có hiệu quả [S] ([arXiv 2502.11308](https://arxiv.org/abs/2502.11308)) |
| Hidden state | Dong và cộng sự (USENIX Security 2025), "Depth Gives a False Sense of Privacy" | Đảo ngược prompt tư vấn y khoa 4.112 token từ lớp giữa Llama-3 với **86,88 token F1**; bốn phòng thủ thực tế đều không chặn hoàn toàn [V] ([USENIX](https://www.usenix.org/conference/usenixsecurity25/presentation/dong-tian)) |
| Activation có nhiễu | ActInv (CCS'26) | Tái dựng độ trung thực cao dù có nhiễu Gaussian và sparsification [V] ([arXiv 2605.23158](https://arxiv.org/abs/2605.23158)) |
| Hidden state bị hoán vị | Thomas và cộng sự | Phá PermLLM, STIP và Centaur với độ chính xác gần tuyệt đối, kể cả khi lượng tử hóa 4–8 bit [S] ([arXiv 2505.18332](https://arxiv.org/html/2505.18332v1)) |
| Logits | Language Model Inversion | Tái dựng prompt ẩn [K] ([arXiv 2311.13647](https://arxiv.org/abs/2311.13647)) |
| KV cache | Kênh kề thời gian | Phát hiện cache hit theo token với độ chính xác khoảng 0,99 [S] ([arXiv 2409.20002](https://arxiv.org/abs/2409.20002)) |

Có hai kênh thường bị quên nhưng liên quan trực tiếp đến can thiệp nội tại. Thứ nhất, *bản cập nhật tham số của một phép chỉnh sửa tri thức là kênh kề*: KSTER đảo ngược chúng để khôi phục chủ thể đã bị "xóa" [S] ([arXiv 2602.10134](https://arxiv.org/pdf/2602.10134)). Thứ hai, *mô hình trước unlearning là mô hình tham chiếu*: dùng logits của nó, lượng trích xuất sau cả unlearning chính xác (huấn luyện lại) tăng khoảng gấp đôi trong một số trường hợp [S] ([arXiv 2505.24379](https://arxiv.org/html/2505.24379v3)).

Ảnh y khoa lặp lại cùng mô thức với công cụ khác. HMM khôi phục chữ bị mosaic hay làm mờ từ 2016 [S] ([PDF](https://hovav.net/ucsd/dist/redaction.pdf)). CNN nhận diện khuôn mặt qua pixelation [K] ([arXiv 1609.00408](https://arxiv.org/abs/1609.00408)). Diffusion "đắp lại mặt" từ MRI đầu đã bị xóa mặt, với khoảng cách bề mặt tới mặt gốc nhỏ hơn có ý nghĩa so với mặt trung bình quần thể (p < 0,05) [S] ([arXiv 2501.18834](https://arxiv.org/abs/2501.18834v1)). Che một vùng không đồng nghĩa với xóa thông tin khi giải phẫu xung quanh tương quan với vùng bị che.

Bảng phân loại tấn công dưới đây gom các kênh trên theo *điều đối thủ cần có*, vì đó là trục quyết định một phòng thủ có được đánh giá nghiêm túc hay không.

| Họ tấn công | Đối thủ cần gì | Bằng chứng đại diện (con số) | Tag |
|---|---|---|---|
| Suy thuộc tính zero-shot từ văn bản đã che | Chỉ văn bản | Staab 2024 khoảng 85% top-1; InferPriv còn 16,2–25,2% rò rỉ suy luận | [K]/[V] |
| Tái định danh bằng tổ hợp tựa định danh | Văn bản + prior quần thể | False Sense: 74% thông tin không được bảo vệ; DIRI 9%; NYU 0,34% rủi ro duy nhất | [V]/[S] |
| Liên kết có truy xuất / agent | Web search, bảng phụ trợ | AgentDoxx: >88% khi mục tiêu được truy xuất; 85,3% dù che thực thể | [V] |
| Tái dựng span bị che (infilling) | Mô hình ngôn ngữ + kiến thức nền | Retrieval+infilling tới 80%; RedactBuster đoán loại thực thể 0,958 | [V-nền]/[S] |
| Đảo ngược DP văn bản | Cặp (DP, gốc) làm minh họa hoặc dữ liệu fine-tune | Pang: 72–94% với DP cấp từ | [V] |
| Đảo ngược biểu diễn | Truy cập trọng số hoặc cặp (văn bản, vector) | Dong 86,88 F1; ActInv; phá hoán vị; Vec2Text 92% | [V]/[S]/[K] |
| Kênh kề tham số / tham chiếu | Delta trọng số, mô hình trước unlearning | KSTER; trích xuất sau unlearning chính xác tăng khoảng ×2 | [S] |
| Tích lũy đa lượt (mosaic) | Nhiều lượt cùng phiên | Gần như chưa được đo trực tiếp; CAMP tự nhận "chưa được nghiên cứu" | [S] |
| Tái dựng ảnh bằng sinh | Mô hình diffusion/GAN | Đắp lại mặt từ MRI đã xóa mặt; inpainting | [S] |

Từ bảng này rút ra một **thang đối thủ** (*suy luận*, mỗi bậc ứng với một tấn công đã công bố). Thang này là xương sống của mọi đề xuất phía sau:

| Bậc | Đối thủ | Tấn công công bố tương ứng |
|---|---|---|
| A0 | Suy luận zero-shot | Staab |
| A1 | Few-shot với cặp đã che/gốc | Pang hộp đen |
| A2 | Inverter fine-tune trên chính đầu ra của phòng thủ | Pang hộp trắng, theo tinh thần "attacker moves second" |
| A3 | Liên kết có truy xuất với bảng quần thể hoặc lâm sàng phụ trợ | AgentDoxx, RAT-Bench |
| A4 | Tích lũy qua lượt | — |
| A5 | Probe hoặc inverter trên biểu diễn nội tại, khi pipeline lộ biểu diễn hoặc khi dùng mô hình proxy | Dong, ActInv |

Không bài phòng thủ nào báo cáo đủ năm bậc đầu. Các chỉ số thành công cũng không so được giữa các bài: "% thông tin không được bảo vệ", "% bản ghi bị nhận diện", "rủi ro duy nhất", "rủi ro quần thể" và "tỷ lệ tái dựng" đo những thứ khác nhau. Một bài lâm sàng nên báo cáo ít nhất một chỉ số cấp quần thể (k-map / uniqueness) và một chỉ số thành công của đối thủ cấp bản ghi.

## Phòng thủ chống suy luận thắng NER và DP, nhưng chỉ trước đối thủ của chính nó

Mô thức thống trị 2024–2026 là **đặt đối thủ LLM vào vòng lặp**, hoặc lúc suy luận hoặc làm tín hiệu huấn luyện.

- *Language Models are Advanced Anonymizers* (Staab, ICLR 2025) dùng suy luận của đối thủ để dẫn một anonymizer qua nhiều vòng, vượt Azure cả về privacy lẫn utility. Bài cũng báo cáo trường hợp đối thủ vẫn suy ra tự tin sau 5 vòng [S] ([arXiv 2402.13846](https://arxiv.org/abs/2402.13846)).
- IncogniText đẩy thuộc tính riêng tư về một *giá trị sai có chủ đích* để đối thủ bị lạc hướng thay vì chỉ bất định. Bài báo cáo giảm rò rỉ hơn 90% [S/K] ([arXiv 2407.02956](https://arxiv.org/pdf/2407.02956)).
- SEAL chưng cất quỹ đạo anonymizer–inferrer vào mô hình nhỏ [S] ([arXiv 2506.01420](https://arxiv.org/abs/2506.01420)). AgentStealth dùng online RL với chính phản hồi đối thủ của nó [S] ([arXiv 2506.22508](https://arxiv.org/pdf/2506.22508)).
- GRASP chạy GRPO trên Llama-3.1-8B, trong đó cùng một mô hình đóng ba vai anonymizer, đối thủ và giám khảo utility. Nó cho đánh đổi tốt hơn SFT+DPO và ngang hoặc hơn pipeline frontier với khoảng 1% chi phí, nhưng **abstract không có điểm privacy định lượng và không nói đối thủ đánh giá có thích nghi không** [V] ([arXiv 2608.06526](https://arxiv.org/abs/2608.06526)).
- AURA ("mask-reconstruct") là phòng thủ duy nhất được đánh giá trước **đối thủ tái định danh agent có web search**. Nó đạt số lần tái định danh thấp nhất trong các phương pháp không DP và +6,4 điểm utility ngữ cảnh. Tác giả tự nhận điểm số phản ánh tương tác với khả năng của đối thủ "chứ không phải một đảm bảo privacy độc lập mô hình" [V; câu trích S] ([arXiv 2605.30848](https://arxiv.org/abs/2605.30848)).

Điểm yếu chung là **đối thủ huấn luyện và đối thủ đánh giá bị ghép đôi** (*suy luận* từ ghi chú). SEAL, AgentStealth và GRASP huấn luyện với chính mình hoặc thầy, rồi đánh giá bằng inferrer LLM cùng kiểu: zero-shot, không truy xuất, không có cặp. Không bài nào được kiểm trước inverter fine-tune kiểu Pang trên chính đầu ra của nó, tức bậc A2. Đây là phép thử "attacker moves second" tự nhiên nhất. Bài USENIX Security '26 cùng tên đã cho thấy 12 phòng thủ jailbreak/prompt-injection báo ASR gần 0 bị vượt trên 90% khi tấn công thích nghi [S] ([arXiv 2510.09023](https://arxiv.org/abs/2510.09023)). Chuẩn mực đánh giá đó sẽ được áp lên mọi bài phòng thủ privacy ở venue A\*.

Các họ còn lại cho thấy một bức tranh đánh đổi rõ ràng.

**DP viết lại văn bản** có ε hình thức nhưng ε đó khó diễn giải. TeDA kiểm toán khả năng phân biệt bằng kiểm định giả thuyết và thấy các cơ chế có ε danh nghĩa tương tự "có thể ngụ ý mức phân biệt rất khác nhau" [V] ([arXiv 2603.22968](https://arxiv.org/abs/2603.22968)). Trong khi đó, DP cấp từ ở ε thường dùng vẫn bị tái dựng 72–94%.

**Surrogate kiểu "hiding in plain sight" (HIPS)** ngụy trang PHI sót giữa các giá trị giả cùng loại [K] ([JAMIA 2013](https://doi.org/10.1136/amiajnl-2012-001034)). Nhưng cách này có ba điểm yếu:

- Thay thế nhất quán thừa hưởng lỗ hổng "Single Occurrence Re-identification" [S] ([arXiv 2210.16125](https://arxiv.org/pdf/2210.16125)).
- Giá trị Faker thường *dễ phát hiện hơn* PHI thật, nên đối thủ tách được giả khỏi thật [S] ([arXiv 2608.03172](https://arxiv.org/html/2608.03172)).
- Pipeline GHMSCHRFT còn 21 span PHI sót giữa 1.039 surrogate [S] ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7556607)).

**Kiểu k-anonymity**: RAT-Bench chấm anonymizer bằng tái định danh cấp quần thể từ thuộc tính mà đối thủ LLM suy đúng. Ngay công cụ tốt nhất (Presidio, PII purifier của Anthropic) vẫn thất bại trên định danh gián tiếp [V] ([arXiv 2602.12806](https://arxiv.org/abs/2602.12806)). Ghi chú không tìm thấy bài nào *áp k-anonymity như ràng buộc* trong lúc LLM viết lại văn bản tự do.

**Minimax / lý thuyết thông tin**: Moatazedian và cộng sự (ITW 2025) cho privatizer tối đa hóa mất mát tối thiểu qua hai đối thủ có thông tin phụ tương quan, dưới ràng buộc méo cho một bên tái dựng được phép. Lời giải đóng chỉ có cho trường hợp Gauss và nhị phân. Với dữ liệu nhiều chiều, nó dựa vào huấn luyện luân phiên mà không có đảm bảo hội tụ tới tính vững [V] ([arXiv 2507.17942](https://arxiv.org/abs/2507.17942)).

| Họ phòng thủ | Đại diện | Đã kiểm trước | Đảm bảo | Điểm yếu đã biết |
|---|---|---|---|---|
| NER/scrub | Presidio, Philter, Azure | Đối thủ suy luận LLM | Không | 74% thông tin vẫn suy được; sót định danh gián tiếp |
| Đối thủ-trong-vòng-lặp (prompt) | Staab ICLR 2025, IncogniText, Adaptive prompt opt. | Inferrer LLM cùng kiểu (A0) | Không | Đối thủ vẫn suy ra sau 5 vòng; lạc hướng có thể làm sai nghĩa lâm sàng |
| Đối thủ-trong-vòng-lặp (huấn luyện) | SEAL, AgentStealth, GRASP, RUPTA | Tự đối thủ / frontier zero-shot | Không | Ghép đôi đối thủ huấn luyện–đánh giá; chưa có A2 |
| Mask-reconstruct có kiểm truy xuất | AURA | Agent web search (A3) | Tự nhận không có | Chỉ bản phỏng vấn; không lâm sàng |
| DP viết lại | DP-Prompt, DP-MLM, DP-BART | Chỉ số phân biệt; tái dựng | ε cục bộ | ε không diễn giải được; bị tái dựng 72–94%; mất utility |
| Surrogate (HIPS) | Carrell; Markov-chain | Người đọc thù địch (2020) | Không | Giả dễ phân biệt hơn thật; chưa thử với đối thủ LLM |
| Rủi ro quần thể | RAT-Bench (đánh giá) | Đối thủ suy thuộc tính + thống kê dân số | Không (đo, không ép) | Chưa có ràng buộc k trong lúc viết lại |
| Minimax / IB | Minimax filter, ITW 2025 | Đối thủ học được | Chỉ ở trường hợp Gauss/nhị phân | Không có bản cho văn bản LLM |
| Phòng thủ ảnh | Structure Disruption, HYDRO | Diffusion inpainting | Không | Chưa kiểm độc lập |

Ở tầng lý thuyết, giới hạn đã rõ từ trước kỷ nguyên LLM, nhưng hiếm bài LLM nào nhắc tới.

- Dwork và Naor chứng minh không cơ chế hữu ích nào thỏa được an toàn ngữ nghĩa kiểu Dalenius trước đối thủ có thông tin phụ tùy ý [K] ([JPC](https://doi.org/10.29012/jpc.v2i1.585)).
- Kifer và Machanavajjhala chỉ ra rằng bảo vệ khỏi suy luận đòi hỏi giả định về quá trình sinh dữ liệu, và DP không chặn suy luận về thuộc tính tương quan [K] ([SIGMOD 2011](https://doi.org/10.1145/1989323.1989345)).
- Pufferfish cho khuôn khổ hình thức chính xác cho câu hỏi "bảo vệ thuộc tính bị che S chứ không phải bản ghi", qua ba thành phần: tập bí mật, cặp phân biệt và kịch bản tiến hóa dữ liệu [K] ([TODS 2014](https://doi.org/10.1145/2514689)).
- Maximal leakage chặn lợi thế nhân của *mọi* đối thủ đoán *mọi* hàm của bí mật [K] ([arXiv 1807.07878](https://arxiv.org/abs/1807.07878)).

Hệ quả cho y sinh (*suy luận*): khi chính câu trả lời Y tương quan với S (một chẩn đoán ngụ ý giới tính hoặc tuổi), **privacy hoàn hảo cho S không tương thích với utility đầy đủ cho Y**. Vì vậy mục tiêu phải là rò rỉ *có chặn*, tức lợi thế đối thủ ≤ δ so với prior quần thể, chứ không phải rò rỉ bằng 0. Ghi chú không tìm thấy bài nào ghép cận Pufferfish/maximal-leakage theo một prior tường minh với đánh giá tấn công thích nghi cho văn bản LLM.

## Can thiệp nội tại có đủ ba nấc thô nhưng ô "theo từng mục" vẫn trống

Trước khi xếp phương pháp, cần đặt đúng mô hình đe dọa, vì đây là chỗ nhiều đề xuất "sửa bên trong mô hình cho privacy" hiểu sai bài toán ủy quyền (*suy luận*). Ủy quyền y sinh có ít nhất ba loại đối thủ, và mỗi loại chỉ bị chặn ở một vị trí can thiệp khác nhau.

**T1 – máy chủ từ xa trung thực-nhưng-tò mò.** Đây là LLM API nhận truy vấn đã tối thiểu hóa. Không ai can thiệp được nội tại của nó, nên chỉ còn hai cách phòng thủ:
- Xử lý *phía đầu vào*: viết lại văn bản. Can thiệp nội tại chỉ vào được qua *minimizer cục bộ*.
- Split inference, nơi client chạy vài lớp đầu và gửi hidden state. Khi đó sanitization hidden state là phòng thủ, còn A5 là đối thủ.

**T2 – người nhận đầu ra của một agent tự host.** Ví dụ là mô hình bệnh viện viết thư gửi bên thanh toán. Ở đây steering, cổng và erasure bên trong agent *có* tác dụng. InferPriv chính là mô hình đe dọa này.

**T3 – đối thủ nắm trọng số.** Rủi ro đến từ PII đã nhớ trong tham số. Đây là sân của unlearning, knowledge editing, neuron và SAE.

Phân biệt này dẫn tới nhận xét có tính định vị: **gần như toàn bộ văn liệu neuron/SAE/editing/unlearning nhắm PII *tham số* (T3), trong khi privacy ủy quyền chủ yếu là PII *trong ngữ cảnh* (T1/T2).** Hai cơ chế này khác nhau: một bên là hồi tưởng từ tham số, một bên là sao chép và induction trong ngữ cảnh. Kết quả định vị ở bên này không tự chuyển sang bên kia.

Steering cho privacy đã đi qua ba giai đoạn.

**Giai đoạn 1 – một hướng toàn cục.** Defeating Cerberus sửa trọng số theo thành phần PCA "PII", không tốn chi phí suy luận, và đạt tỷ lệ từ chối trung bình 93,3% trên VLM ([ACL Anthology](https://aclanthology.org/2026.findings-eacl.154)). PrivMark nén vector steering vào nhiễu pixel (ε = 26/255), ức chế sinh trắc mềm tới 85,9% nhưng chỉ giữ khoảng 75–79% độ chính xác OK-VQA ([arXiv 2611.10528](https://arxiv.org/html/2611.10528)). SALT dùng một vector trung bình-hiệu tại token cuối, giảm rò rỉ privacy ngữ cảnh trong chain-of-thought khoảng 18% với mất utility dưới 5% [S] ([arXiv 2511.07772](https://arxiv.org/html/2511.07772v1)).

**Giai đoạn 2 – steering có điều kiện.** CAST (ICLR 2025 Spotlight) dùng một vector điều kiện làm công tắc theo *chủ đề* của prompt [S] ([arXiv 2409.05907](https://arxiv.org/abs/2409.05907v1)). REPAIR (Findings EMNLP 2026) chọn attention head bằng probe tuyến tính xếp theo AUROC, bỏ phiếu đa số để dự đoán trạng thái tiết lộ, rồi vá activation. Kết quả là Policy Error Distance của Qwen2.5-3B giảm từ 71,11 xuống 6,78 trên 4 policy cố định của P3Bench [V] ([arXiv 2608.21209](https://arxiv.org/html/2608.21209)).

**Giai đoạn 3 – steering đa trục theo contextual integrity (CI).** "Do LLMs Know What Is Private Internally?" (Emory, 3/2026) cho thấy chuẩn mực CI mã hóa gần tuyến tính, với AUROC trên 0,90 ở lớp sâu trên dữ liệu tổng hợp. Probe một thành phần PCA chỉ đạt 0,43 so với 0,77 khi dùng ba thành phần, tức CI *không phải một hướng*. Bài steer riêng theo trục loại thông tin, người nhận và nguyên tắc truyền. Ở α = 1,0, rò rỉ ConfAIde Tier 3 của Llama-3.1-8B giảm từ 24,1% xuống 0,0% [V] ([arXiv 2604.00209](https://arxiv.org/html/2604.00209v1)).

Song song với steering, ba hướng khác đều có giới hạn riêng.

**Định vị neuron và SAE.** Hướng này hoạt động được cho chuỗi nhớ nguyên văn, ví dụ email trong mô hình fine-tune trên Enron:
- DEPN xóa neuron theo integrated gradients, làm perplexity tăng [S] ([arXiv 2310.20138](https://arxiv.org/abs/2310.20138)).
- Mask nhị phân học được tìm thấy neuron PII *rải khắp mọi lớp* [S] ([ACL 2024](https://aclanthology.org/2024.acl-short.25)).
- PrivacyScalpel ablate feature SAE, đưa rò rỉ email từ 5,15% về 0% và tuyên bố giữ trên 99,4% utility [S] ([arXiv 2503.11232](https://arxiv.org/html/2503.11232v1)).
- PAE/PME chỉnh sửa liên kết người–PII hoặc chuỗi đã nhớ [S] ([arXiv 2406.18221](https://arxiv.org/html/2406.18221v2); [arXiv 2506.10024](https://arxiv.org/html/2506.10024v1)).
- LACUNA cho thấy ngay unlearning SOTA "không đạt được độ chính xác định vị đáng kể" dù điểm đầu ra mạnh [S] ([alphaxiv 2607.02513](https://www.alphaxiv.org/abs/2607.02513.md)).

**Concept erasure.** LEACE chứng minh được rằng mọi bộ phân loại *tuyến tính* đều không còn phát hiện được khái niệm [V] ([NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d066d21c619d0a78c5b557fa3291a8f4-Abstract.html)). SPLICE xóa một khái niệm mà vẫn giữ đúng hiệp phương sai với nhãn tác vụ. Đây là bước gần nhất tới erasure "có điều kiện tác vụ", nhưng vẫn tuyến tính [S] ([arXiv 2506.10703](https://arxiv.org/abs/2506.10703v1)). Ghi chú **không tìm thấy bài nào áp INLP/RLACE/LEACE bên trong LLM để chặn nó *suy ra* thuộc tính của người dùng từ ngữ cảnh**. Các phòng thủ chống suy thuộc tính hiện có đều ở phía đầu vào, như hậu tố gây từ chối của TRACE giảm độ chính xác suy thuộc tính từ khoảng 50% xuống dưới 5% [S] ([arXiv 2602.11528](https://arxiv.org/html/2602.11528)).

**Sanitization biểu diễn trong split inference.** Các phương pháp chính:
- DP-Forward: nhiễu ma trận Gauss trên embedding, giảm thành công đảo ngược tới 88 điểm [S] ([arXiv 2309.06746](https://arxiv.org/abs/2309.06746)).
- SnD: client chỉ chạy lớp embedding, thêm nhiễu và khử nhiễu đầu ra [S] ([arXiv 2310.09130](https://arxiv.org/abs/2310.09130)).
- PriPert: nhiễu có hướng theo lớp [V] ([arXiv 2605.23158](https://arxiv.org/abs/2605.23158)).
- Eguard: chiếu theo mutual information, chặn trên 95% đảo ngược token [S] ([arXiv 2411.05034](https://arxiv.org/abs/2411.05034)).
- ConjFormer: xoay trực giao bí mật với transformer O(d)-đẳng biến chính xác. Trên mô hình fine-tune PubMed, khôi phục top-10 token giảm từ trên 35% xuống ≤1,3% và perplexity chỉ tăng 0,4%, nhưng **chỉ được kiểm trước nearest-neighbor inversion** [V] ([arXiv 2606.16461](https://arxiv.org/abs/2606.16461)).

Chi phí mật mã cho thấy vì sao nhóm này hấp dẫn. MPC với PUMA cần khoảng 5 phút/token cho LLaMA-7B [S] ([arXiv 2307.12533](https://arxiv.org/abs/2307.12533)). HE cần khoảng 33–295 giây/token ở 7–8B tùy phần cứng [S] ([arXiv 2601.18511](https://arxiv.org/html/2601.18511v1)).

Bảng dưới xếp các phương pháp theo độ chi tiết điều khiển và theo thứ chúng thực sự được kiểm. Cột "đã kiểm trước" là điểm mấu chốt, vì nó cho thấy khoảng cách giữa con số tiêu đề và mô hình đe dọa ủy quyền.

| Độ chi tiết | Phương pháp | Cơ chế / vị trí | Mục tiêu (tham số vs ngữ cảnh; đầu ra vs suy luận) | Đã kiểm trước | Tấn công thích nghi? | Tag |
|---|---|---|---|---|---|---|
| **Toàn cục** | Defeating Cerberus | Sửa trọng số theo PCA "PII", lớp 15–25 | Ngữ cảnh (ảnh); đầu ra | Tỷ lệ từ chối; từ chối sai trên VHTest | Không; bộ đếm từ khóa tính cả câu vô nghĩa là từ chối | [V-nền] |
| Toàn cục | PrivMark | Vector steering nén vào pixel | Ngữ cảnh (ảnh); thuộc tính sinh trắc | BioleakBench; chuyển giao sang API đóng | Không (để ngỏ) | [V-nền] |
| Toàn cục | SALT | Một vector trung bình-hiệu | Ngữ cảnh; rò rỉ trong CoT | Rò rỉ CPL; utility | Không | [S] |
| Toàn cục | DP-Forward, SnD, PriPert, ConjFormer, Eguard | Nhiễu / xoay / chiếu trên embedding hoặc hidden state | Ngữ cảnh; đảo ngược đầu vào | Inverter cố định hoặc tự đánh giá; ConjFormer chỉ NN-inversion | Một phần, tự báo cáo (Eguard, MixGuard) | [V]/[S] |
| **Theo loại** | DEPN, neuron học được, LDEDE, REVS | Zero hoặc sửa neuron | **Tham số**; chuỗi nhớ | Exposure, trích xuất | Không | [S] |
| Theo loại | PrivacyScalpel | Ablate hoặc steer feature SAE | **Tham số**; email | Rò rỉ logprob; utility | Không; bị audit bác | [S] |
| Theo loại | LEACE/INLP, concept-aware DP | Chiếu xóa khái niệm; nhiễu trên chiều nhạy cảm | Biểu diễn; khái niệm | Probe tuyến tính | Không (chỉ đảm bảo tuyến tính) | [V]/[S] |
| **Theo policy / điều kiện** | CAST | Vector điều kiện làm công tắc | Ngữ cảnh; chủ đề | 450 prompt độc hại / 500 vô hại | Không | [S] |
| Theo policy | REPAIR | Probe head + vá activation | Ngữ cảnh; 4 policy cố định | P3Bench (PED) | Không; không baseline fine-tune | [V] |
| Theo policy | Steering đa trục CI (2604.00209) | Tổng hướng loại thông tin + người nhận + nguyên tắc | Ngữ cảnh; chuẩn mực CI | ConfAIde, PrivaCI-Bench | Không | [V] |
| Theo policy | Steering định vị địa lý (NeurIPS 2026) | Trục tiết lộ thứ bậc theo ngữ cảnh | Ngữ cảnh (ảnh); suy luận vị trí | VLM-GeoPrivacy | Không rõ | [V-nền] |
| Theo policy | SPLICE | Xóa tuyến tính, giữ hiệp phương sai với nhãn | Biểu diễn; có điều kiện tác vụ | Probe | Không | [S] |
| **Theo từng mục, tham số** | PAE, PME, unlearning (RMU…) | Sửa liên kết cụ thể / quên tập dữ liệu | **Tham số**; từng sự kiện | Benchmark unlearning; trích xuất | Có, và bị phá: học lại ≥88%, KSTER, tham chiếu logits | [S] |
| **Theo từng mục, trong ngữ cảnh** | **— (trống)** | — | — | — | — | — |

Có một điểm tinh tế trong bảng (*suy luận*). Điều khiển *theo từng mục* đã tồn tại cho PII tham số (PAE xóa một liên kết người↔PII), và chính ở đó nó bị phá bằng kênh kề. Còn với PII trong ngữ cảnh, tức bài toán "số điện thoại này được, số kia không, theo mục đích này", ô này hoàn toàn trống. Bằng chứng cho thấy ô này *lấp được* đến từ hai phía. Thứ nhất, policy và chuẩn mực decode được từ hidden state với AUROC gần 1,0 ở lớp tốt nhất, trong khi mô hình vẫn vi phạm. Đó là một khoảng cách "biết–làm" ([arXiv 2604.00209](https://arxiv.org/html/2604.00209v1)). Thứ hai, chuẩn mực CI có tính tổ hợp hạng thấp (ba thành phần thắng một). Một cổng song tuyến tính giữa biểu diễn token của giá trị và biểu diễn mục đích là thiết kế tự nhiên. Nhưng chưa có probe nào đọc ở *vị trí token của từng giá trị*: mọi probe tìm thấy đều ở cấp prompt hoặc token cuối.

Văn liệu multi-hop cho một cảnh báo về vị trí can thiệp. Bridge entity được giải ở lớp sớm và bước nhảy thứ hai ở lớp muộn [S] ([arXiv 2406.12775](https://arxiv.org/html/2406.12775v2)). Đáp án có thể decode được *trước* bridge entity [S] ([arXiv 2601.03542](https://arxiv.org/pdf/2601.03542)). Đường suy luận tiềm ẩn chỉ chiếm ưu thế ở một số loại quan hệ [S] ([arXiv 2402.16837](https://arxiv.org/html/2402.16837v2)). Suy thuộc tính lâm sàng thường là chuỗi nhiều bước, ví dụ thuốc → bệnh → nhóm tuổi/giới. Vì vậy can thiệp ở một lớp duy nhất gần như chắc sẽ bị vòng qua. Can thiệp đa lớp, cấp mạch, hoặc huấn luyện có lý do tốt hơn.

## Bốn lỗi hợp lệ khiến phần lớn con số "0% rò rỉ" không đứng vững

Lớp can thiệp nội tại có một vấn đề lớn hơn khoảng trống chức năng: *tính hợp lệ của bằng chứng*. Bốn mô thức dưới đây lặp lại đủ nhiều để thành tiêu chuẩn mà reviewer A\* sẽ áp lên mọi bài mới.

**Thứ nhất, feature được chọn không thắng hướng ngẫu nhiên.** Audit "Reducing Logprob Without Causal Verification" (Findings AACL-IJCNLP 2026) xét 36 trường hợp (mô hình, lớp, loại PII) [V] ([arXiv 2611.04782](https://arxiv.org/abs/2611.04782)):
- 17 trường hợp (47%) trông thành công nếu chỉ nhìn logprob.
- Nhưng **chỉ 1 (2,8%) qua được kiểm định đa chỉ số trước đối chứng hướng ngẫu nhiên đã khớp coherence**.
- Hướng ngẫu nhiên có lúc thắng feature được chọn. Việc chọn feature sụp chung qua các loại PII, tức không có tính đặc hiệu theo loại.
- Một nghiên cứu khả thi trung gian nhân quả với 9.000 lần chạy cho thấy ứng viên chọn theo tương quan hiếm khi qua.

Con số 99,4% utility của PrivacyScalpel vì thế cần được đọc lại dưới chuẩn này.

**Thứ hai, rò rỉ bằng 0 trùng với utility bằng 0.** Bài steering đa trục CI tuyên bố chi phí utility "chấp nhận được", nhưng dữ liệu của chính bài nói khác [V] ([arXiv 2604.00209](https://arxiv.org/html/2604.00209v1)):
- Trên Alpaca, helpfulness của Llama-3.1 rơi từ 4,58 xuống 1,04 ở α = 0,5, và *mọi điểm bằng 1,00* ở α = 1,0, đúng mức α cho "0% rò rỉ".
- Bảng 1 và văn bản mâu thuẫn nhau (5,0% so với 0,5%). Giám khảo là GPT-4o-mini và không có phương sai.
- Llama-2-7B *tệ đi*, từ 23,7% lên 43,3%.

Defeating Cerberus có lỗi cùng họ: bộ phát hiện từ chối bằng từ khóa tính cả đầu ra vô nghĩa là "từ chối" ([arXiv 2509.25525](https://arxiv.org/html/2509.25525v1)). Kết luận *suy luận*: con số tiêu đề của nhóm này một phần là **tạo tác của đầu ra suy biến**. Mọi phương pháp mới phải báo cáo rò rỉ ở utility đã khớp, dưới dạng đường Pareto theo α.

**Thứ ba, "đã xóa" thường chỉ là "đã ức chế ở decoder".** Có bốn bằng chứng:
- Fine-tune trên dữ liệu liên quan khôi phục **ít nhất 88%** độ chính xác trước unlearning với mọi phương pháp được thử. Probe tuyến tính trên mô hình RMU cho điểm thấp *trong khi mô hình vẫn jailbreak được*, nên **probe đánh giá thấp tri thức còn sót** [S] ([arXiv 2410.08827](https://arxiv.org/html/2410.08827v1)).
- Unlearning chủ yếu ức chế ở decoder mà không xóa khỏi biểu diễn ẩn trên TOFU, MUSE và WMDP [S] ([arXiv 2609.36612](https://arxiv.org/pdf/2609.36612)).
- Hạ mức nhớ của một người có thể làm *tăng* mức nhớ của người khác và tăng độ chính xác membership inference trên mẫu khác [S] ([arXiv 2502.15680](https://arxiv.org/html/2502.15680v2)).
- LEACE đưa probe giới tính về mức ngẫu nhiên mà đầu ra mô hình gần như không đổi. Xóa được với probe không đồng nghĩa với đổi hành vi, càng không đồng nghĩa với lợi ích hạ nguồn [S] ([ACL 2026.aacl-short.21](https://aclanthology.org/2026.aacl-short.21.pdf)).

Bài học chuyển giao được là: probe là điều kiện cần, không phải điều kiện đủ. "Probe thất bại" và "jailbreak thành công" có thể cùng xảy ra.

**Thứ tư, không có tấn công thích nghi.** Không bài can thiệp privacy nào được tìm thấy (Cerberus, PrivMark, SALT, 2604.00209, REPAIR, PrivacyScalpel) báo cáo đánh giá thích nghi. Trong khi đó, cơ chế một hướng giòn *theo cấu tạo*: "abliteration" gỡ từ chối bằng một phép chiếu, và Heretic tìm phép chiếu không cần gradient [S] ([arXiv 2609.16204](https://arxiv.org/pdf/2609.16204)). Các phòng thủ làm từ chối bền hơn đều có cho tác hại, nhưng chưa ai chuyển sang privacy [S]:
- DeepRefusal giảm khoảng 95% ASR ([ACL](https://aclanthology.org/2025.findings-emnlp.956.pdf)).
- Extended-refusal trải tín hiệu qua nhiều vị trí token ([arXiv 2505.19056](https://arxiv.org/pdf/2505.19056v2)).
- Latent adversarial training ([arXiv 2504.18872](https://arxiv.org/pdf/2504.18872)).
- Decoy direction ([arXiv 2609.16204](https://arxiv.org/pdf/2609.16204)).

Phía biểu diễn có cùng bệnh, đã được chứng minh qua bốn trường hợp:
- Phòng thủ nhiễu của Vec2Text chỉ được kiểm trước inverter huấn luyện trên embedding không nhiễu [S].
- Nhiễu Gauss "sớm bị đối thủ thích nghi lọc" [S] ([arXiv 2509.17302](https://arxiv.org/pdf/2509.17302v5)).
- Phân tích độ khó bẻ hoán vị của Centaur bị chính tấn công bác bỏ [S].
- Cận Fisher information giả định đối thủ *không chệch*, trong khi inverter dùng prior LLM chệch mạnh về văn bản trôi chảy. Đó chính là lý do chúng vượt cận trong thực tế ([arXiv 2209.10119](https://arxiv.org/abs/2209.10119)) [S].

Các lỗi trên quy về một "hợp đồng đánh giá" mà mọi phương pháp trong chương trình MinNec-Med nên ký từ đầu (*đề xuất*):

| Lỗi hợp lệ | Bằng chứng | Đối chứng bắt buộc |
|---|---|---|
| Feature/hướng không hơn ngẫu nhiên | 1/36 SAE qua đối chứng | Hướng ngẫu nhiên khớp coherence và chuẩn; trung gian nhân quả; báo cáo tỷ lệ qua trên toàn bộ cấu hình, không chọn lọc |
| Rò rỉ 0 do suy biến | Helpfulness 4,58 → 1,00; bộ đếm từ khóa | Pareto rò rỉ × utility theo α; utility trên chính mẫu đó; tách từ chối / vô nghĩa / tuân thủ |
| Từ chối thừa trên mục được phép | Hướng toàn cục từ chối cả PII được phép | Retain@item trên cặp cùng loại; PED (thừa chia sẻ + thừa từ chối) |
| Xóa giả (ức chế decoder) | Học lại ≥88%; probe đánh giá thấp | Fine-tune khôi phục; logit lens; đối thủ sinh song song với probe |
| Đối thủ ghép đôi | SEAL/GRASP tự đối thủ | Đối thủ giữ lại (khác họ mô hình, có truy xuất) không dùng khi huấn luyện |
| Không thích nghi | Toàn bộ bài steering privacy | A2 fine-tune trên đầu ra; ablate hướng; LoRA 100 bước; soft prompt; CoT tái suy luận |
| Chỉ số không so được | 5 định nghĩa "thành công" | Một chỉ số quần thể (k-map) + một chỉ số cấp bản ghi + lợi thế trên prior |
| Bịa tính là rò rỉ / bảo vệ | Rewriter bịa khoảng 6,6%; IncogniText gài giá trị sai | Tách rò rỉ thật / bịa / lạc hướng, và tách tác động lâm sàng của lạc hướng |

## Bảy câu hỏi nghiên cứu, xếp theo mức trống thật và mức chống được bác bỏ

Các câu hỏi dưới đây là *suy luận* của người tổng hợp. Chúng được xếp theo tích của ba yếu tố: (i) khoảng trống sau khi trừ các bài [S] có thể trùng, (ii) khả thi với dữ liệu mở trong 6–9 tháng, và (iii) mức gắn với MinNec-Med. Hướng MinNec-Med là benchmark và phương pháp, trong đó *cùng một hồ sơ lâm sàng* được ủy quyền cho các mục đích HIPAA khác nhau: chuyển tuyến điều trị, thanh toán, truy vấn cohort nghiên cứu, tóm tắt cho bệnh nhân, hồ sơ SUD theo 42 CFR Part 2. Cùng một span vì thế đổi nhãn cần (E) / không cần (N) theo mục đích. Hai phía được chấm là N-leak và E-retention, có đối thủ suy luận.

| Hạng | Câu hỏi nghiên cứu | Dữ liệu | Baseline | Chỉ số | Đe dọa novelty |
|---|---|---|---|---|---|
| **1** | **RQ-A – Tối thiểu hóa theo mục đích, đóng dưới suy luận.** Huấn luyện minimizer cục bộ trước *quần thể đối thủ được làm mới* (A0–A4, gồm inverter A2 fine-tune trên chính đầu ra và đối thủ liên kết quần thể A3) có cho lợi thế suy luận trên prior ≤ δ với tập bí mật *phụ thuộc mục đích* S_p mà vẫn giữ E-retention không? | Pilot MinNec-Med (aci-bench + bản NHS England mở rộng, ghi chú Asclepius tổng hợp); DelegateCI medical làm ngoài miền; MIMIC-IV/i2b2 điền PHI giả cho nhánh cục bộ; bảng quần thể tổng hợp từ thống kê dân số kiểu RAT-Bench cho A3 | Presidio/Philter; anonymizer phản hồi Staab ICLR 2025; IncogniText; SEAL/GRASP/AgentStealth nếu có code; AURA; rewriter GRPO của Need to Know; PAPILLON; DP-Prompt/DP-MLM | Lợi thế trên prior theo từng thuộc tính (nhóm tuổi, giới, chẩn đoán, tình trạng SUD) dưới *đối thủ tệ nhất* và *đối thủ giữ lại*; k-map; E-retention được hiệu chỉnh theo người; task success; tỷ lệ bịa; nhất quán phản thực theo mục đích | GRASP, AURA, AgentStealth, SEAL (toàn văn chưa đọc); Need to Know; Minimax sanitization ITW 2025; "Operationalizing Data Minimization" (ICLR 2026) |
| **2** | **RQ-B – Cổng nội tại theo từng mục, có điều kiện mục đích.** Tín hiệu "E vs N dưới mục đích p" có decode được (song tuyến tính) tại vị trí token của từng giá trị không? Một cổng như vậy có thắng steering toàn cục / theo policy trên cặp cùng loại, ở utility đã khớp và dưới tấn công thích nghi không? | Cặp phản thực MinNec-Med (cùng span, khác mục đích; dữ liệu bệnh nhân là E, cùng loại của người thân là N); DelegateCI; P3Bench nếu phát hành | Prompt; CAST; REPAIR; steering đa trục CI; SALT; LoRA/GRPO fine-tune cùng ngân sách | Leak@item / Retain@item trên cặp cùng loại; PED; Pareto theo α; tỷ lệ qua đối chứng hướng ngẫu nhiên; ASR sau ablate hướng / LoRA / soft prompt | REPAIR (có thể mở rộng lên per-item); 2604.00209; các follow-up CAST |
| **3** | **RQ-C – Xóa *khả năng suy ra*, không phải chuỗi đầu ra, trong agent tự host (T2).** LEACE đa lớp hoặc erasure phi tuyến cho S có giảm rò rỉ suy luận *trong câu trả lời* (kiểu InferPriv) không, hay mô hình tái suy ra S muộn hơn hoặc qua CoT? | Ghi chú lâm sàng có nhãn S; SynthPAI; bộ InferPriv nếu phát hành | Prompt privacy; TRACE; LEACE một lớp; SPLICE | Độ chính xác probe (tuyến tính + MLP) so với suy luận *sinh* của đối thủ; utility; tái suy ra qua CoT | Bài ngắn AACL 2026 (dự báo âm tính); TRACE; sau một kết quả âm tính, phương pháp mới phải xóa theo chính decoding của mô hình |
| **4** | **RQ-D – Đánh giá lại thích nghi các phòng thủ biểu diễn trên dữ liệu lâm sàng**, với đối thủ *suy chẩn đoán* chứ không chỉ khôi phục token | MIMIC (cục bộ); embedding MedCPT/ClinicalBERT; mô hình fine-tune PubMed như ConjFormer | ConjFormer, PriPert, Eguard, SnD, DP-Forward | Token F1 + AUROC suy chẩn đoán dưới A2/A5 (inverter biết cơ chế; tấn công bất biến xoay dùng ma trận Gram) | Các bài trích dẫn ConjFormer (6/2026, cần kiểm); bài suy thuộc tính từ biểu diễn trung gian (Findings ACL 2026) |
| **5** | **RQ-E – Sanitization hidden state có điều kiện mục đích cho split inference lâm sàng.** Biến đổi h → h′ để min lợi thế đối thủ lên S_p, sao cho suffix từ xa vẫn hoàn thành tác vụ p (SPLICE phi tuyến có điều kiện) | Như RQ-D + tác vụ MinNec-Med | DP-Forward, SnD, PriPert, ConjFormer, SPLICE | Như RQ-D + utility tác vụ | Ít bài trực tiếp; rủi ro bị inverter mới phá rất cao |
| **6** | **RQ-F – Surrogate 2.0:** sinh giá trị thay thế mà một discriminator không phân biệt được với PHI thật *và* posterior của đối thủ suy luận giữ gần prior; đo tác động lâm sàng của lạc hướng | n2c2/i2b2 de-id (DUA), aci-bench | HIPS nhất quán; Markov-chain; Faker; IncogniText | Độ chính xác discriminator; lợi thế suy luận; sai lệch nghĩa lâm sàng (do bác sĩ chấm) | BRATsynthetic; 2608.03172 |
| **7** | **RQ-G – Cận cho đối thủ có prior.** Cận kiểu Fano/Bayes với prior LLM thay cho Cramér–Rao không chệch; nối với Pufferfish theo mục đích | Lý thuyết + kiểm chứng trên RQ-A | Cận Fisher (ReFIL, FSInfo) | Khoảng cách cận – thực nghiệm | Văn liệu IB/privacy funnel cổ điển; IB dưới privacy hoàn hảo |

RQ-A đứng đầu vì nó lấp đúng chỗ yếu đã định lượng của mọi phòng thủ hiện có: đối thủ ghép đôi, chưa có A2, chưa có lâm sàng, không có cận. Đồng thời nó là phần phương pháp còn thiếu của MinNec-Med, nên không mở một mặt trận riêng. Điểm khác biệt có thể bảo vệ là *tập bí mật phụ thuộc mục đích* (*suy luận*). Với truy vấn cohort nghiên cứu, danh tính và ngày là bí mật. Với hóa đơn thanh toán, tiền sử xã hội và tình trạng SUD là bí mật. Với thư chuyển tuyến điều trị, danh tính lại là E. Pufferfish cho phép tham số hóa đúng điều này: tập bí mật S_p và cặp phân biệt theo mục đích p, cộng prior quần thể tường minh. Không phòng thủ nào ở bảng trước có trục này. Need to Know có E/N nhưng chỉ cho một nguyên tắc truyền và tự nhận yếu trước rò rỉ suy luận ([arXiv 2606.04067](https://arxiv.org/html/2606.04067v1)). Rủi ro lớn nhất là GRASP hoặc AURA đã có thành phần đối thủ đa dạng mà abstract không nêu. Vì vậy việc đọc toàn văn là bước bắt buộc đầu tiên.

RQ-B có trần novelty cao nhất ở phía can thiệp nội tại, vì nó lấp đúng ô trống của bảng độ chi tiết. Nó cũng có thiết kế đánh giá sẵn từ MinNec-Med: cặp cùng loại, quyết định ngược nhau, trong cùng ngữ cảnh. Đây là thứ không benchmark văn bản nào có, và nó phơi bày theo cấu tạo mọi hướng toàn cục (Cerberus, PrivMark), vì chúng sẽ từ chối cả mục được phép. Giới hạn là RQ-B chỉ phục vụ mô hình đe dọa T2 (agent tự host) và minimizer cục bộ, không chặn được máy chủ tò mò. Bài phải nói thẳng điều này, nếu không reviewer bảo mật sẽ đánh vào đó.

RQ-C nhiều khả năng cho kết quả âm tính: erasure tuyến tính không đổi hành vi, và multi-hop vòng qua lớp đơn. Nhưng một kết quả âm tính có kiểm soát *cộng* một phương pháp xóa theo decoding của chính mô hình là một bài sạch. RQ-D là "chiến thắng nhanh" kiểu tấn công. Lĩnh vực biểu diễn đang ở pha tấn công thống trị, ConjFormer mới 6/2026 và chỉ được kiểm trước nearest-neighbor, còn biến đổi trực giao bảo toàn ma trận Gram giữa các token, tạo một bề mặt tấn công rõ ràng (*suy luận, chưa kiểm*). Bài này có thể là bài phụ 3–4 tháng. RQ-E rủi ro cao vì lịch sử bị phá của cả họ. RQ-F và RQ-G là phần mở rộng hoặc khung lý thuyết cho RQ-A hơn là bài độc lập. Unlearning và editing không nằm trong danh sách hướng chính vì chúng thuộc T3 (PII tham số), trùng sân với các nhóm memorization lâm sàng mạnh, và có lịch sử bị phá dày đặc.

## Gắn vào MinNec-Med: minimizer chống quần thể đối thủ, với can thiệp nội tại làm thước đo và nhánh thứ hai

**Khuyến nghị:** đóng góp phương pháp của MinNec-Med nên là **RQ-A làm lõi**: một minimizer cục bộ 3–8B, huấn luyện GRPO, có điều kiện mục đích. Phần thưởng của nó là (*đề xuất*):

**R = E-retention(p) − λ · max_{a ∈ 𝒜_t} Adv_a(S_p | Z) − μ · bịa.**

Trong đó 𝒜_t là *quần thể đối thủ được làm mới mỗi vòng* theo tinh thần PSRO giản lược. Vòng 0 có A0 và A1. Từ vòng 1, mỗi vòng thêm một inverter A2 fine-tune trên đầu ra hiện tại của minimizer, cộng đối thủ liên kết A3 trên bảng quần thể. Adv là lợi thế trên prior quần thể của thuộc tính. Mục tiêu báo cáo là một cận *thực nghiệm* kiểu Pufferfish: Adv ≤ δ dưới mọi đối thủ trong thang *và* dưới một đối thủ giữ lại không dùng khi huấn luyện. Không tuyên bố đảm bảo hình thức. Cách đặt này trả lời đúng ba điểm yếu đã định lượng: ghép đôi đối thủ (sửa bằng đối thủ giữ lại), thiếu A2 (đưa vào huấn luyện), và mục tiêu "rò rỉ 0" vô nghĩa khi Y tương quan S (thay bằng δ trên prior).

Can thiệp nội tại vào chương trình ở hai vai trò, theo thứ tự rủi ro tăng dần.

**Vai trò 1 – thước đo và phần thưởng dày.** Huấn luyện probe đọc S_p từ hidden state của một mô hình proxy mở khi nó đọc truy vấn đã tối thiểu hóa. Proxy là đối thủ "hộp trắng" A5 thay cho máy chủ từ xa. Probe được dùng làm tín hiệu phần thưởng rẻ, khả vi, bổ sung cho đối thủ sinh đắt tiền. Bài học unlearning nói probe *đánh giá thấp* tri thức còn sót, nên probe chỉ được dùng nếu tương quan của nó với thành công của đối thủ sinh được kiểm chứng. Probe cũng không bao giờ được dùng làm chỉ số báo cáo cuối. Đóng góp phụ có giá trị riêng: một phân tích cơ chế cho thấy *ở đâu* trong mô hình bên nhận S_p được tái suy ra từ truy vấn đã che, và nó phát sinh ở lớp sớm hay muộn, liên hệ với văn liệu multi-hop.

**Vai trò 2 – nhánh phương pháp thứ hai (RQ-B).** Đây là cổng theo từng mục có điều kiện mục đích cho agent lâm sàng tự host. Cổng là một probe song tuyến tính g(h_token, h_purpose). Khi g báo "N dưới p", có hai lựa chọn: vá activation theo kiểu REPAIR nhưng tại vị trí token của giá trị, hoặc dùng circuit-breaker reroute có điều kiện mục đích. Kết hợp sau chưa được khám phá. Để bền trước ablate hướng, cổng được huấn luyện với latent adversarial training hoặc trải tín hiệu qua nhiều vị trí, theo các phòng thủ đã có cho từ chối tác hại. Nhánh này cạnh tranh trực tiếp với minimizer GRPO trên cùng benchmark, nên tự nhiên cho ra bảng so sánh "can thiệp nội tại vs fine-tune" mà REPAIR còn thiếu.

| Giai đoạn | Mục tiêu | Công việc | Tiêu chí go / no-go (*đề xuất*) |
|---|---|---|---|
| **Tuần 1–3: Loại trừ novelty** | Biết chắc phần nào đã có | Đọc toàn văn GRASP, AURA, SEAL, AgentStealth, RUPTA, IncogniText (có đối thủ đa dạng hay A2 không?); InferPriv (đa lượt? dữ liệu?); 2604.00209, REPAIR, CAST (có probe cấp token giá trị không?); bài ngắn AACL 2026 về erasure; Minimax ITW 2025; các bài trích dẫn ConjFormer; kiểm lại các số [S] (NYU 0,34%, ε của Pang, IncogniText >90%) | **No-go cho RQ-A** nếu một bài đã huấn luyện anonymizer trước inverter fine-tune trên đầu ra của chính nó *và* đánh giá bằng đối thủ giữ lại trên dữ liệu lâm sàng. Khi đó chuyển trọng tâm sang RQ-B + thang đối thủ làm đóng góp đánh giá. **No-go cho RQ-B** nếu đã có cổng per-item trong ngữ cảnh với cặp cùng loại |
| **Tuần 3–6: Dựng thang đối thủ** | Chứng minh H2: rò rỉ ẩn sau rewriter tốt nhất | Trên pilot MinNec-Med (~200 hồ sơ × 4–5 mục đích), chạy A0–A4 và A5 (probe trên Llama-3.1-8B / Qwen2.5-7B / Med42-v2-8B) lên đầu ra của Need to Know GRPO, anonymizer Staab, PAPILLON, Presidio; dựng bảng quần thể tổng hợp cho A3; tính k-map | **Go** nếu ở ít nhất 2 thuộc tính, A2 hoặc A3 cho lợi thế trên prior cao hơn A0 ≥ 10 điểm sau baseline mạnh nhất, tức thang đối thủ làm lộ rò rỉ mà đánh giá hiện hành bỏ sót. **No-go** nếu chênh < 3 điểm: phần thưởng đối thủ thích nghi là thừa, nên lùi về đóng góp đo lường |
| **Tuần 5–9: Nghiên cứu cơ chế** | Kiểm tra tiền đề cho vai trò 1 và RQ-B | (a) Probe S_p trên proxy: tương quan Spearman giữa điểm probe và thành công của đối thủ sinh trên từng mẫu. (b) Probe song tuyến tính E/N|p tại token giá trị, đánh giá trên *mục đích giữ lại*, so với probe chỉ theo loại. (c) Đối chứng hướng ngẫu nhiên khớp coherence cho mọi can thiệp thử | **Go vai trò 1** nếu Spearman ≥ 0,6 và giữ được trên mô hình proxy thứ hai. **Go RQ-B** nếu AUROC song tuyến tính ≥ 0,85 trên mục đích giữ lại và hơn probe theo loại ≥ 0,10, *và* can thiệp đầu tiên qua đối chứng ngẫu nhiên. Nếu không, RQ-B dừng ở mức phân tích probe (khoảng cách biết–làm theo mục) |
| **Tuần 8–12: Phương pháp v1** | Có bằng chứng cho H3 | Minimizer GRPO với R ở trên; quần thể đối thủ làm mới 3–4 vòng; ablation: bỏ A2, bỏ A3, bỏ phần thưởng probe, bỏ điều kiện mục đích; nhánh cổng RQ-B trên agent tự host nếu qua go | **Go** nếu ở E-retention khớp (chênh ≤ 2 điểm) so với Need to Know GRPO và anonymizer Staab, lợi thế của *đối thủ tệ nhất* giảm ≥ 30% tương đối *và* lợi thế của đối thủ giữ lại (khác họ mô hình, có truy xuất) cũng giảm ≥ 20%. **No-go** nếu lợi ích biến mất trước đối thủ giữ lại. Khi đó bài trở thành kết quả về "huấn luyện đối kháng không chuyển giao" kèm thang đối thủ, vẫn có giá trị ở venue đánh giá |
| **Tuần 11–14: Tấn công thích nghi cuối** | Đóng sổ "attacker moves second" | Đối thủ biết cơ chế, fine-tune trên đầu ra cuối; tích lũy đa lượt (A4); với cổng: ablate hướng, LoRA 100 bước, soft prompt tối ưu chống cổng, CoT tái suy luận; báo cáo bịa và lạc hướng có tác động lâm sàng do bác sĩ chấm trên tập con | **Go nộp bài** nếu ưu thế Pareto còn lại sau tấn công thích nghi ở ít nhất 2/3 thuộc tính. Venue: ACL/EMNLP qua ARR, hoặc NeurIPS main; nhánh RQ-B có thể tách thành bài riêng ở ICLR |

Ba rủi ro cần quản lý từ đầu. Thứ nhất, **vòng lặp đối thủ–giám khảo**: nếu cùng họ LLM vừa là đối thủ huấn luyện vừa chấm E-retention, kết quả bị nghi ngờ. Nên dùng đối thủ và giám khảo khác họ, và báo cáo riêng phần có nhãn người. Thứ hai, **mất nghĩa lâm sàng do lạc hướng**: các kỹ thuật kiểu IncogniText hay surrogate tăng privacy bằng cách gài giá trị sai, trong lâm sàng có thể đổi chẩn đoán hoặc liều. Phạt bịa μ và việc bác sĩ chấm là bắt buộc, không phải tùy chọn. Thứ ba, **phạm vi mô hình đe dọa**: bài phải tách rõ rằng minimizer chặn T1, còn cổng nội tại chỉ chặn T2. Một reviewer bảo mật sẽ bác ngay mọi tuyên bố "can thiệp nội tại bảo vệ khỏi nhà cung cấp API".

## Kết luận

Sự dịch chuyển đáng chú ý nhất của 2025–2026 là đơn vị bảo vệ đã đổi. Trước đây đơn vị là *chuỗi* (span bị che, token bị xóa, vector bị nhiễu). Bằng chứng mới buộc đơn vị đó thành *khả năng suy ra* của một đối thủ có prior, có truy xuất và được học trên đầu ra của phòng thủ. Dưới đơn vị mới, phần lớn thành tựu của cả hai lớp mất giá cùng lúc. Lớp ngoài gồm scrub, DP văn bản và anonymizer đối kháng tự đánh giá. Lớp trong gồm SAE, steering toàn cục và unlearning. Cả hai mất giá vì cùng một lý do: chúng được đo trước đối thủ mà chính chúng chọn. Can thiệp nội tại không phải lối tắt quanh bài toán này. Trong ủy quyền tới API từ xa, nó không chạm được vào bên tò mò. Giá trị thực của nó nằm ở chỗ khác: làm thước đo hộp trắng cho việc S được tái suy ra ở đâu, và điều khiển theo từng mục trong agent tự host, nơi ô trống còn nguyên.

Với MinNec-Med, điều này biến khung "minimum necessary theo mục đích" từ một benchmark thành một bài toán tối ưu có đối thủ. Tập bí mật phụ thuộc mục đích, mục tiêu là lợi thế có chặn trên prior chứ không phải rò rỉ bằng 0, và bằng chứng phải đứng vững trước đối thủ không tham gia huấn luyện. Nếu tiêu chí go của tuần 3–6 thành, tức thang đối thủ làm lộ ≥ 10 điểm rò rỉ ẩn sau rewriter tốt nhất, chương trình có một luận điểm mà cả cộng đồng privacy lẫn cộng đồng bảo mật đều phải chấp nhận. Nếu tiêu chí đó không thành, chính kết quả âm tính ấy, trên dữ liệu lâm sàng với thang đối thủ đầy đủ, vẫn là một đóng góp đánh giá mà lĩnh vực đang thiếu.
