# Khảo sát sinh chữ viết tay cho ngôn ngữ dùng chữ Latin

Nov 25, 2026 · @zap

## Tóm tắt

Trong các ngôn ngữ dùng chữ Latin, chỉ tiếng Việt và tiếng Đức có bài sinh chữ viết tay chuyên biệt đã được chấp nhận (CONSTANT ở WACV 2026, StylusAI ở ICDAR 2024). Các ngôn ngữ còn lại chỉ xuất hiện như tập đánh giá phụ, hoặc tôi chưa tìm thấy bài nào.

- **Khoảng trống dữ liệu:** bộ chữ viết tay thật ở mức từ có nhãn người viết gần như chỉ có cho Việt (VNOnDB, online), Pháp (RIMES) và Đức (CVL, ScaDS.AI). Tây Ban Nha, Bồ Đào Nha, Ý, Séc chỉ có mức dòng hoặc câu. Ba Lan, Thổ Nhĩ Kỳ, Rumani chưa có bộ chữ thật.
- **Khoảng trống phương pháp:** các mô hình hiện đại (VATr++, DiffusionPen, CONSTANT) được huấn luyện chủ yếu trên IAM tiếng Anh. Chưa thấy bài accepted nào coi dấu kết hợp (diacritic) là một thành phần tách được, và chưa có benchmark đo riêng lỗi dấu.
- **Chia sẻ ký tự theo NFD:** ký tự gốc gần như dùng chung (Jaccard trung bình 0.92), nhưng dấu kết hợp chia sẻ yếu: 7 trong 15 dấu chỉ có ở một ngôn ngữ. Tiếng Việt khác biệt nhất, 66 trong 178 glyph chứa thành phần không ngôn ngữ nào khác có (hook above, horn, dot below, đ). Chi tiết ở mục "Mức độ chia sẻ bảng ký tự theo phân rã NFD".

| Ngôn ngữ | Bài sinh đã accepted | Dữ liệu từ công khai | Mức độ phủ |
| --- | --- | --- | --- |
| Tiếng Việt | CONSTANT (WACV 2026) | VNOnDB-Word (online), UIT-HWDB-word (tổng hợp) | Một bài, dữ liệu thật chủ yếu online |
| Tiếng Pháp | Chỉ là benchmark (RIMES) | RIMES | Có dữ liệu, chưa có bài riêng |
| Tiếng Đức | StylusAI (ICDAR 2024) | CVL, ScaDS.AI | Có bài và dữ liệu |
| Tây Ban Nha, Bồ Đào Nha, Ý, Séc | Chưa thấy | Mức dòng hoặc câu | Chưa phủ |
| Ba Lan, Thổ Nhĩ Kỳ, Rumani | Chưa thấy | Chưa thấy bộ chữ thật | Chưa phủ |

## Phạm vi và cách khảo sát

Khảo sát giới hạn ở các ngôn ngữ dùng chữ Latin, kể cả chữ Latin nhiều dấu như tiếng Việt. Tiếng Anh chỉ dùng làm mốc so sánh; các bảng chữ không phải Latin (Cyrillic, Hy Lạp, Ả Rập, Indic, Á Đông) nằm ngoài phạm vi.

- **Tiêu chí phương pháp:** chỉ tính bài có bằng chứng đã được nhận ở hội nghị hoặc tạp chí (trang hội nghị, nhà xuất bản, hoặc ghi chú accepted trên arXiv). Bản preprint không rõ nơi nhận được liệt kê riêng và không tính.
- **Tiêu chí dữ liệu:** chỉ bộ chữ viết tay công khai, ưu tiên mức từ (word-level). Bộ chỉ có mức dòng, câu hoặc ký tự được ghi riêng.
- **Nguồn:** khoảng 35 truy vấn web trong ngày 25/11/2026, đọc chủ yếu tóm tắt, trang hội nghị và trang dataset. Tôi chưa đọc toàn văn từng bài và chưa tra Google Scholar hay mục lục từng hội nghị.

## Các phương pháp đã accepted

Có hai bài chuyên cho ngôn ngữ Latin khác tiếng Anh, cộng một nhóm phương pháp tổng quát dùng chung cho mọi bộ ký tự Latin.

| Bài | Ngôn ngữ | Nơi nhận | Ghi chú |
| --- | --- | --- | --- |
| [CONSTANT](https://wacv.thecvf.com/virtual/2026/oral/1175) | Việt (cộng Anh, Trung) | WACV 2026 (oral) | One-shot, diffusion; kèm dataset ViHTGen dự kiến công bố |
| [StylusAI](https://arxiv.org/abs/2407.15608) | Đức | ICDAR 2024 | Diffusion, trộn phong cách Anh sang Đức; dataset DHSD 37 phong cách |
| [Alonso et al.](https://arxiv.org/abs/1903.00277) | Pháp (RIMES) | ICDAR 2019 | GAN điều kiện theo chuỗi; Pháp chỉ là tập dữ liệu |
| [ScrabbleGAN](https://arxiv.org/abs/2003.10557) | Pháp (RIMES), Anh | CVPR 2020 | Benchmark trên RIMES và IAM |
| [VATr](https://openaccess.thecvf.com/content/CVPR2023/papers/Pippi_Handwritten_Text_Generation_From_Visual_Archetypes_CVPR_2023_paper.pdf) | Latin (huấn luyện trên IAM) | CVPR 2023 | Visual archetype từ glyph Unifont cho ký tự hiếm |
| [VATr++](https://documentserver.uhasselt.be/handle/1942/44980) | Latin (huấn luyện trên IAM) | IEEE TPAMI 2024 | Nhắm vào ký tự long-tail và ngoài bộ ký tự |
| [DiffusionPen](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/11492_ECCV_2024_paper.php) | Anh (IAM) | ECCV 2024 | Latent diffusion, 5-shot style |

Các bài sau chưa được tính vì chỉ là preprint: [WriteViT](https://arxiv.org/abs/2505.13235) và [FW-GAN](https://arxiv.org/abs/2508.21040) (Việt). WriteViT đáng đọc vì so sánh việc đặt dấu trên chữ Việt với ScrabbleGAN, HiGAN và HWT.

## Bộ dữ liệu công khai mức từ

Có bộ mức từ cho Việt, Pháp và Đức. Chưa kiểm tra giấy phép và link tải của từng bộ, cần xem lại trước khi dùng.

| Ngôn ngữ | Bộ dữ liệu | Mức | Quy mô | Ghi chú |
| --- | --- | --- | --- | --- |
| Việt | [VNOnDB](https://tc11.cvc.uab.es/datasets/HANDS-VNOnDB2018_1) | Từ, dòng, đoạn (online) | 200 người viết, có Writer\_ID | Nét bút, phải render sang ảnh để dùng offline |
| Việt | [UIT-HWDB](https://arxiv.org/abs/2211.05407) | Từ, dòng (offline) | 110,745 ảnh từ, 7,273 ảnh dòng | Tổng hợp từ VNOnDB, không phải chữ thật trên giấy |
| Pháp | [RIMES](https://zenodo.org/records/10812725) | Trang, dòng, từ | Khoảng 60k ảnh từ, 1300 người viết | Có định danh người viết; [Teklia](https://teklia.com/research/rimes-database) có dữ liệu theo cuộc thi |
| Pháp | [CFRAMUZ](https://www.epfl.ch/labs/ivrl/?p=7769) | Từ (lịch sử) | 18,000 từ | Một tác giả, dùng cho word spotting |
| Đức | [CVL](https://cvl.tuwien.ac.at/research/cvl-databases/an-off-line-database-for-writer-retrieval-writer-identification-and-word-spotting/) | Từ (bounding box) | 310 người viết, 1 văn bản Đức và 6 văn bản Anh | Phần đức nhỏ, phi thương mại |
| Đức | [ScaDS.AI](https://scads.ai/open-data-for-german-handwriting-recognition/) | Từ, dòng, trang | Hơn 42,000 từ và dòng, 775 người viết | Bộ đức mức từ mới nhất tôi thấy |
| Tây Ban Nha | [SPA-Sentences](https://riunet.upv.es/handle/10251/198426) | Câu | 13,691 câu, khoảng 100,000 từ, 1617 người viết | Cần tự cắt từ |
| Bồ Đào Nha | [BRESSAY](https://zenodo.org/records/11637681) | Dòng | Bài luận Brazil | Cần tự cắt từ |
| Ý | [LAM](https://arxiv.org/abs/2208.07682) | Dòng | Thư của một sử gia | Chữ lịch sử, một tác giả |
| Séc | [HaCzech](https://lindat.mff.cuni.cz/services/teitok/haczech/index.php) | Dòng | 25k dòng, 2k dòng có nhãn | CC BY-NC-SA, biên niên sử |

Bộ [OpenHand-Synth](https://huggingface.co/datasets/to-be/OpenHand-Synth/blob/main/README.md) trên Hugging Face có 68,077 ảnh chữ viết tay tổng hợp qua 15 ngôn ngữ, không phải chữ thật. Ba Lan, Thổ Nhĩ Kỳ và Rumani không có bộ chữ thật mức từ trong kết quả tìm kiếm.

## Mức độ chia sẻ bảng ký tự theo phân rã NFD

Phần này đo các ngôn ngữ dùng chung bao nhiêu ký tự gốc và dấu kết hợp sau khi phân rã NFD. Kết quả cho biết mô hình học ở ngôn ngữ này có thể dùng lại được bao nhiêu cho ngôn ngữ khác.

**Cách đo**

- Bộ chữ là chữ cái chính của từng ngôn ngữ, theo kiểu danh sách ký tự chính của CLDR, cả hoa và thường. Tôi gõ lại từ kiến thức sẵn có và chưa đối chiếu với file CLDR vì không có mạng. Không tính chữ mượn: tiếng Việt không có f, j, w, z; tiếng Thổ Nhĩ Kỳ không có q, w, x. ß chỉ tính chữ thường.
- Phân rã bằng `unicodedata` NFD của Python. Ký tự gốc là code point đầu tiên, dấu kết hợp là các code point còn lại. Tiếng Việt gồm 29 chữ cái và 5 thanh trên các nguyên âm.
- Độ chia sẻ giữa hai ngôn ngữ là Jaccard của hai tập: ký tự gốc, dấu kết hợp, hoặc glyph hoàn chỉnh.

| Ngôn ngữ | Glyph (hoa + thường) | Glyph có dấu | Dấu kết hợp | Không phân rã được |
| --- | --- | --- | --- | --- |
| Anh | 52 | 0 | không có | không có |
| Pháp | 84 | 28 | grave, acute, circumflex, diaeresis, cedilla | æ œ |
| Đức | 59 | 6 | diaeresis | ß |
| Tây Ban Nha | 66 | 14 | acute, tilde, diaeresis | không có |
| Bồ Đào Nha | 78 | 26 | grave, acute, circumflex, tilde, diaeresis, cedilla | không có |
| Ý | 66 | 14 | grave, acute | không có |
| Séc | 82 | 30 | acute, ring above, caron | không có |
| Ba Lan | 70 | 16 | acute, dot above, ogonek | ł |
| Thổ Nhĩ Kỳ | 58 | 11 | breve, dot above, diaeresis, cedilla | ı |
| Rumani | 62 | 10 | circumflex, breve, comma below | không có |
| Việt | 178 | 132 | grave, acute, circumflex, tilde, breve, hook above, horn, dot below | đ |

**Kết quả chính**

- **Ký tự gốc gần như dùng chung hoàn toàn.** Jaccard giữa các cặp từ 0.75 đến 1.00, trung bình 0.92. Anh, Tây Ban Nha, Bồ Đào Nha, Ý, Séc và Rumani có cùng đúng 52 ký tự gốc. Tiếng Việt thấp nhất (0.75 đến 0.81) vì thiếu f, j, w, z và thêm đ.
- **Dấu kết hợp là phần chia sẻ yếu.** Có 15 dấu khác nhau trong 10 ngôn ngữ. Acute dùng ở 7 ngôn ngữ, diaeresis ở 5, grave và circumflex ở 4, tilde, breve và cedilla ở 3, dot above ở 2. Bảy dấu chỉ xuất hiện ở một ngôn ngữ: caron và ring above (Séc), ogonek (Ba Lan), comma below (Rumani), và hook above, horn, dot below (Việt).
- **Glyph hoàn chỉnh chia sẻ ở mức vừa.** Giữa chín ngôn ngữ ngoài Anh và Việt, Jaccard từ 0.48 đến 0.80, trung bình 0.64. Cặp gần nhất là Tây Ban Nha và Bồ Đào Nha (0.80); xa nhất là Pháp và Séc (0.48), Séc và Thổ Nhĩ Kỳ (0.49). Tiếng Việt chỉ đạt 0.20 đến 0.35 với mọi ngôn ngữ khác.
- **Tiếng Việt là ngoại lệ về cấu trúc.** Có 132 glyph mang dấu, trong đó 60 glyph mang hai dấu chồng (ví dụ ấ gồm a, dấu mũ và dấu sắc); không ngôn ngữ nào khác trong nhóm có dấu chồng. Có 66 glyph chứa thành phần chỉ tiếng Việt có: hook above, horn, dot below, hoặc đ.
- **Một số chữ không phân rã được.** æ, œ, ß, ł, ı và đ không có phân rã NFD nên vẫn là ký tự gốc riêng. Riêng ł và đ có nét gạch trong chữ, nên biểu diễn NFD không giúp gì cho hai chữ này.
- **Ghi chú về tiếng Rumani.** Chuẩn dùng ș và ț (comma below, U+0326). Văn bản thực tế vẫn hay gặp ş và ţ (cedilla, U+0327), vốn là dấu dùng chung với Pháp, Bồ Đào Nha và Thổ Nhĩ Kỳ; nếu dữ liệu dùng cedilla thì độ chia sẻ của Rumani cao hơn số đo ở đây.

**Mô hình đã học từ ngôn ngữ khác thì thấy được bao nhiêu glyph của ngôn ngữ đích?**

| Ngôn ngữ đích | Số glyph | Chỉ học từ tiếng Anh: đã thấy nguyên | Học từ 9 ngôn ngữ còn lại: đã thấy nguyên | Ghép được từ thành phần đã thấy | Có thành phần chưa từng thấy |
| --- | --- | --- | --- | --- | --- |
| Pháp | 84 | 52 (62%) | 72 | 8 | 4 (Æ æ Œ œ) |
| Đức | 59 | 52 (88%) | 56 | 2 | 1 (ß) |
| Tây Ban Nha | 66 | 52 (79%) | 64 | 2 | 0 |
| Bồ Đào Nha | 78 | 52 (67%) | 78 | 0 | 0 |
| Ý | 66 | 52 (79%) | 66 | 0 | 0 |
| Séc | 82 | 52 (63%) | 64 | 0 | 18 |
| Ba Lan | 70 | 52 (74%) | 54 | 10 | 6 |
| Thổ Nhĩ Kỳ | 58 | 46 (79%) | 52 | 5 | 1 (ı) |
| Rumani | 62 | 52 (84%) | 58 | 0 | 4 |
| Việt | 178 | 44 (25%) | 78 | 34 | 66 |

"Đã thấy nguyên" nghĩa là đúng glyph đó có trong bộ chữ của ít nhất một ngôn ngữ nguồn. "Ghép được" nghĩa là glyph chưa có nguyên, nhưng ký tự gốc và mọi dấu của nó đều đã xuất hiện ở ngôn ngữ nguồn. Phép đo chỉ xét sự có mặt trong bộ chữ, không xét số mẫu viết tay thật.

**Điều này có nghĩa gì cho tiếng Việt**

- Nếu chỉ học từ tiếng Anh (như IAM), mô hình chỉ thấy 44 trong 178 glyph Việt, toàn bộ là chữ không dấu.
- Gộp thêm chín ngôn ngữ Latin khác nâng số glyph thấy nguyên lên 78 (44%), và lên 112 (63%) nếu tính cả glyph ghép được từ thành phần đã thấy.
- Phần còn lại, 66 glyph (37%), chứa hook above, horn, dot below hoặc đ. Không ngôn ngữ nào trong nhóm cung cấp các thành phần này, nên dữ liệu tiếng Việt không thể thay bằng dữ liệu ngôn ngữ khác.
- Ngược lại, Bồ Đào Nha, Ý, Tây Ban Nha và Đức gần như được phủ hoàn toàn bởi các ngôn ngữ còn lại. Séc, Ba Lan, Rumani và Pháp mỗi ngôn ngữ có từ 4 đến 18 glyph dùng dấu hoặc chữ riêng.
- Với 34 glyph Việt ghép được, một biểu diễn tách ký tự gốc và dấu có cơ sở để thử, nhưng đây chỉ là giả thuyết, chưa có bài accepted nào kiểm chứng.

## Khoảng trống về dữ liệu

Khoảng trống lớn nhất là thiếu bộ chữ viết tay thật, mức từ, có nhãn người viết, cho hầu hết ngôn ngữ ngoài Anh. Đây là điều kiện để huấn luyện sinh theo phong cách người viết.

| Khoảng trống | Bằng chứng từ khảo sát | Ngôn ngữ bị ảnh hưởng |
| --- | --- | --- |
| Không có bộ chữ thật mức từ | Chỉ tìm thấy mức dòng hoặc câu; Ba Lan, Thổ Nhĩ Kỳ, Rumani không có bộ chữ thật nào | Tây Ban Nha, Bồ Đào Nha, Ý, Séc, Ba Lan, Thổ Nhĩ Kỳ, Rumani |
| Dữ liệu Việt offline thật, mức từ | VNOnDB là online; UIT-HWDB là ảnh tổng hợp; ViHTGen mới được nêu là sẽ công bố | Tiếng Việt |
| Quy mô phần khác Anh nhỏ | Phần Đức trong CVL chỉ là 1 trong 7 văn bản | Đức |
| Chữ lịch sử chiếm ưu thế | CFRAMUZ, LAM và HaCzech đều là văn bản lịch sử, ít tác giả | Pháp, Ý, Séc |
| Giấy phép hạn chế | CVL và HaCzech đều chỉ cho nghiên cứu phi thương mại | Đức, Séc |
| Định dạng không đồng nhất | Có bộ online, có bộ offline, mức trang, dòng, từ lẫn lộn, không có split chuẩn cho sinh | Tất cả |
| Chưa đo độ phủ ký tự hiếm và tổ hợp dấu | Chưa thấy bộ nào báo cáo số mẫu cho từng tổ hợp chữ cái và dấu; VATr++ nêu rõ ký tự long-tail là điểm yếu của HTG | Tiếng Việt, Yoruba, Pinyin và các ngôn ngữ nhiều dấu |

Một systematic review (preprint) cũng nhận xét hầu hết mô hình sinh chữ viết tay được huấn luyện trên dataset chỉ phủ rất ít ngôn ngữ.

## Khoảng trống về mô hình và phương pháp

Các mô hình mới được thiết kế và đánh giá trên tiếng Anh trước, rồi mới được thử sang ngôn ngữ khác. Không có bài accepted nào coi dấu kết hợp là một thành phần độc lập.

- **Ký tự hiếm được xử lý bằng hình dạng, không bằng cấu trúc:** [VATr](https://openaccess.thecvf.com/content/CVPR2023/papers/Pippi_Handwritten_Text_Generation_From_Visual_Archetypes_CVPR_2023_paper.pdf) và [VATr++](https://documentserver.uhasselt.be/handle/1942/44980) dùng glyph Unifont làm archetype để suy ra chữ hiếm từ chữ tương tự. Cách này dựa vào độ giống nhau về hình, không tách chữ gốc và dấu.
- **Chưa có biểu diễn theo thành phần cho dấu Latin:** với chữ Hán, hướng tái tổ hợp thành phần đã được dùng; [DNA](https://arxiv.org/abs/2511.22064) sinh ký tự chưa thấy bằng cách ghép thành phần đã biết, nhưng thất bại khi toàn bộ thành phần là mới. Tôi chưa thấy bài accepted nào làm tương tự cho chữ cái cộng dấu kết hợp (phân rã NFD).
- **Chuyển ngôn ngữ mới ở dạng thử nghiệm đơn lẻ:** StylusAI chuyển từ Anh sang Đức, CONSTANT thêm tiếng Việt. Chưa có nghiên cứu hệ thống so sánh nhiều ngôn ngữ Latin với cùng giao thức.
- **Chưa có metric riêng cho lỗi dấu:** các bài báo cáo FID, HWD, CER trên toàn ảnh. [WriteViT](https://arxiv.org/abs/2505.13235) chỉ đánh giá định tính việc đặt dấu. Tôi chưa thấy bài accepted đo tỉ lệ sai dấu riêng.
- **Sinh online cho chữ Latin nhiều dấu gần như trống:** [DiffInk](https://iclr.cc/virtual/2026/poster/10008981) (ICLR 2026) mới được trình bày với ví dụ tiếng Trung, và dữ liệu online Latin có dấu công khai chỉ thấy ở VNOnDB.

## Hướng nghiên cứu đề xuất và hạn chế

Các hướng dưới đây là đề xuất suy ra từ các khoảng trống ở trên, chưa phải kết quả đã kiểm chứng.

1. **Benchmark word-level đa ngôn ngữ Latin:** ghép RIMES, CVL, ScaDS.AI và VNOnDB (render sang ảnh) thành một giao thức chung có nhãn người viết, chia tập theo từ trong và ngoài từ vựng như IAM.
2. **Chia tập theo tổ hợp dấu:** giữ riêng các tổ hợp chữ cái và dấu hiếm để đo khả năng sinh ký tự chưa thấy.
3. **Thử biểu diễn văn bản theo NFD:** mã hóa chữ gốc và dấu kết hợp thành các token riêng trong text encoder, so với visual archetype của VATr++. Đây là giả thuyết, chưa có bằng chứng từ khảo sát.
4. **Metric lỗi dấu:** dùng OCR đo tỉ lệ đúng dấu theo từng loại dấu, bên cạnh FID và CER.
5. **Nghiên cứu chuyển ngôn ngữ giữa các ngôn ngữ Latin:** cùng một mô hình, cùng giao thức, nhiều ngôn ngữ có dấu khác nhau.

**Hạn chế của khảo sát:**

- Đọc chủ yếu tóm tắt và trang hội nghị, không đọc toàn văn; chưa kiểm chứng số liệu bên trong từng bài.
- Không tra được Google Scholar hay mục lục từng hội nghị, nên "chưa tìm thấy" không có nghĩa là không tồn tại.
- Preprint có thể đã được nhận sau thời điểm tìm kiếm.
- Giấy phép và link tải của các bộ dữ liệu chưa được kiểm tra.
- Phạm vi giới hạn ở ngôn ngữ dùng chữ Latin; các bảng chữ khác (Cyrillic, Hy Lạp, Ả Rập, Indic, Á Đông) không nằm trong báo cáo này.

## Tài liệu tham khảo

**Phương pháp đã accepted**

- CONSTANT (WACV 2026): [trang hội nghị](https://wacv.thecvf.com/virtual/2026/oral/1175), [arXiv](https://arxiv.org/abs/2603.07543)
- StylusAI: [arXiv](https://arxiv.org/abs/2407.15608)
- VATr (CVPR 2023): [bài báo](https://openaccess.thecvf.com/content/CVPR2023/papers/Pippi_Handwritten_Text_Generation_From_Visual_Archetypes_CVPR_2023_paper.pdf)
- VATr++: [UHasselt](https://documentserver.uhasselt.be/handle/1942/44980), [arXiv](https://arxiv.org/abs/2402.10798)
- DiffInk (ICLR 2026): [trang hội nghị](https://iclr.cc/virtual/2026/poster/10008981)

**Khảo sát liên quan**

- Sabourin và cộng sự, Pattern Recognition 162, 2025: [PDF](https://espace2.etsmtl.ca/30554/1/Sabourin-R-2025-30554.pdf)
- Systematic review (preprint): [arXiv](https://arxiv.org/abs/2507.06275)

**Preprint, chưa tính là accepted**

- WriteViT: [arXiv](https://arxiv.org/abs/2505.13235)
- FW-GAN: [arXiv](https://arxiv.org/abs/2508.21040)
- DNA: [arXiv](https://arxiv.org/abs/2511.22064)

Liên kết các bộ dữ liệu nằm trong bảng ở mục "Bộ dữ liệu công khai mức từ".
