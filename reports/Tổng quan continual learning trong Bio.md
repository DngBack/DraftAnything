# Continual learning y sinh cần đổi thước đo

**Continual learning (CL) trong y sinh đã có nhiều setting, nhưng chưa có protocol đánh giá đủ tin cậy để so sánh. Lỗ hổng lớn nhất nằm ở cách đo, không nằm ở thiếu phương pháp.** Nhánh A (thích nghi phân phối) và B (tích lũy task/nhãn) có nhiều công trình nhất: ảnh y khoa, EEG, EHR, single-cell, biomedical NLP. Tuy vậy, chúng chạy trên các luồng ngắn (3–10 domain hoặc task), thứ tự task tùy ý và nhiều epoch mỗi bước. Hầu như không công trình nào báo cáo calibration, chi phí hay label delay. Ở EHR, nơi có bằng chứng thời gian thực, các phương pháp CL không vượt ERM trên MIMIC-IV ([Wild-Time](https://arxiv.org/pdf/2211.14238)). Ba nhánh C, D, E chỉ thực sự hình thành trong 2025–2026 và cho cùng một kết quả âm. Mô hình *nhận ra* tri thức mới tốt hơn nhiều so với *vận dụng* nó hay *bỏ* tri thức cũ đã bị thay thế. MedKIT không thấy phương pháp nào cải thiện được probe compositional hay operational ([MedKIT](https://arxiv.org/html/2609.38543)). GPT-4o chấp nhận khuyến nghị hiện hành với tỷ lệ 0,90 nhưng chỉ bác khuyến nghị lỗi thời ở mức 0,395 ([ConflictMedQA](https://arxiv.org/html/2505.07968v3)). Nhánh F cho thấy re-index toàn bộ kho không phải lựa chọn tốt nhất về chất lượng: bù query drift (QDC) đạt 53,5 nDCG@10, re-index chỉ đạt 50,1 ([QDC](https://arxiv.org/html/2506.00037v2)). Kết quả này mới có trên dữ liệu general-domain. Hệ quả quan trọng nhất cho nhóm là metric chuẩn của CL (BWT, forgetting) coi mọi lần sụt điểm trên đáp án cũ là có hại. Trong y sinh, nhiều đáp án cũ đã *sai* theo bằng chứng mới, nên metric này phạt nhầm việc bỏ tri thức lỗi thời. Hướng đề xuất ở giao điểm D∩E∩F trong deck có cơ sở: giữ backbone cố định, học tính áp dụng của evidence, và bắt buộc thắng baseline metadata có luật. Nhưng hướng này đang đánh giá thấp một rủi ro đã được ghi nhận. Ngay cả khi evidence đúng đã nằm trong context, mô hình vẫn không tích hợp được nó, với khoảng cách 20–32 điểm phần trăm ([ChronoEvo](https://arxiv.org/abs/2610.30631)). Vì vậy pilot phải tách lỗi chọn evidence khỏi lỗi tích hợp evidence ngay từ thiết kế. Deck cũng cần sửa nhiều trích dẫn trước khi dùng làm tiền lệ: MedKIT là NeurIPS 2026 E&D; ChronoExpert và TRACE là general-domain; venue của TRACE chưa xác minh; QDC lệch năm.

Quy ước trạng thái kiểm chứng dùng xuyên suốt báo cáo:

| Ký hiệu | Ý nghĩa |
|---|---|
| **[V]** | Đã đọc trang gốc (arXiv abstract/HTML, ACL Anthology, PubMed, MICCAI) trong đợt nghiên cứu |
| **[S]** | Chỉ xác nhận qua snippet tìm kiếm hoặc nguồn thứ cấp |
| **[M]** | Lấy từ trí nhớ hoặc literature quen thuộc, không fetch lại; cần kiểm tra trước khi trích |
| **[P]** | Đã xác nhận công trình tồn tại, nhưng chi tiết chỉ từ nguồn thứ cấp hoặc tiêu đề |
| **[UNV]** | Không xác minh được |

Những con số không có URL nguồn trong ghi chú đã bị loại khỏi báo cáo.

## Khung sáu nhánh là một reframing thật, nhưng bằng chứng phân bố rất lệch

Các survey về CL y khoa hiện có, bao gồm Kumari et al. trên *Medical Image Analysis* 2025 ([arXiv 2312.17004](https://arxiv.org/html/2312.17004v4)), Qazi et al. ([arXiv 2405.13482](https://arxiv.org/html/2405.13482v2)) và bản ACM CSUR ([DOI 10.1145/3785663](https://dl.acm.org/doi/full/10.1145/3785663)), đều phân loại theo hai trục mượn từ CL tổng quát. Trục thứ nhất là *cơ chế*: replay, regularization, architecture. Trục thứ hai là *scenario*: task-, class-, domain-, instance-incremental. Trong tập công trình Kumari khảo sát, **domain-incremental chiếm 44,4% và class-incremental 32,1%**, còn instance-incremental ít được nghiên cứu nhất ([Kumari](https://arxiv.org/html/2312.17004v4)). Qazi lọc từ khoảng 2.100 kết quả xuống **67 bài**, và hơn một nửa dùng regularization ([Qazi](https://arxiv.org/html/2405.13482v2)). Cả hai survey đều xoay quanh ảnh y khoa. Không survey nào đặt câu hỏi *loại thay đổi nào đang xảy ra với tri thức*. Chúng tôi không tìm thấy survey peer-reviewed nào chuyên về CL hay cập nhật tri thức cho LLM y khoa tính đến tháng 12/2026. Survey CL-LLM tổng quát duy nhất được ghi nhận là Shi et al. ([arXiv 2404.16789](https://arxiv.org/html/2404.16789v3)), và nó không chuyên về y khoa.

Khung sáu nhánh A–F trong deck khác về bản chất, vì mỗi nhánh gắn với một định nghĩa riêng về "hành vi đúng sau cập nhật". Ở A và B, giữ đáp án cũ là đúng, nên BWT là metric hợp lệ. Ở D và E, bỏ đáp án cũ có thể là đúng: guideline thay đổi, bài báo bị rút, biến thể được phân loại lại. Survey theo cơ chế không có phân loại nào cho trường hợp này, và metric của chúng sẽ chấm điểm *supersession đúng* như là *quên*. EvolvingQA đã chứng minh hiện tượng này trong general domain. Các baseline CL vừa khó *cập nhật* vừa khó *loại bỏ* tri thức lỗi thời, và đánh giá kiểu perplexity của TemporalWiki không kiểm tra được việc loại bỏ ([EvolvingQA, NAACL 2024](https://aclanthology.org/2024.naacl-long.302.pdf)). Vì vậy, đóng góp lý thuyết lớn nhất của khung này không phải là gom nhóm cho gọn. Đóng góp đó là chỉ ra rằng **retention phải được đo so với gold còn hiệu lực theo thời gian**, đúng như slide 15 của deck phát biểu.

Bằng chứng phân bố rất lệch giữa các nhánh. A và B có literature từ 2020 với vài chục bài mỗi miền. C, D, E gần như toàn bộ là preprint hoặc bài Findings 2025–2026, nhiều bài chỉ đánh giá mà không huấn luyện. F trong y sinh tập trung vào một nhóm tác giả duy nhất (Zheng Y., BUAA) với chuỗi LWSR → LCBHIR → CCBHIR, tất cả trên TCGA. Sự lệch này có hệ quả trực tiếp. Gap ở A/B là gap về *protocol*, còn gap ở C–F là gap về *định nghĩa bài toán và dữ liệu*. Hai loại gap cần chiến lược nghiên cứu khác nhau.

## Nhánh A: replay vẫn thống trị, còn EHR chỉ retrain theo drift

### Họ phương pháp đi theo ràng buộc privacy của từng modality

Đi qua bốn modality, họ phương pháp chủ đạo thay đổi theo ràng buộc về dữ liệu.

**Ảnh y khoa và pathology** dùng dữ liệu công khai hoặc đã khử định danh, nên vẫn chủ yếu dùng raw replay. Công trình mở đầu là Dynamic Memory của Perkonigg et al. (*Nature Communications* 2021). Phương pháp giữ một tập nhỏ, đa dạng trong bộ nhớ và cân bằng memory bằng cách phát hiện "pseudo-domain", nên không cần biết trước ranh giới scanner. Nó được đánh giá trên phân đoạn cardiac MRI và phát hiện nốt phổi CT ([PMC8479083](https://pmc.ncbi.nlm.nih.gov/articles/PMC8479083)). Các con số Dice/AP/BWT không lấy được vì PMC chặn bot. Giai đoạn 2025–2026 bùng nổ continual test-time adaptation (CTTA) cho phân đoạn đa site: MICCAI 2025 với prostate MRI 116 subject từ 6 site ([MICCAI 2025 #0652](https://papers.miccai.org/miccai-2025/paper/0652_paper.pdf)), SicTTA ([MedIA 2025](https://www.sciencedirect.com/science/article/abs/pii/S1361841525004050)), EDCP ([AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/32591)), ReDi-FM ([IJCAI 2026](https://ijcai.org/proceedings/2026/140)) và TACT ([CVPR 2026 Findings](https://openaccess.thecvf.com/content/CVPR2026F/papers/Ji_Wake_the_Sleeping_Weights_Sparsely-Activated_Continual_Test-Time_Adaptation_for_Medical_CVPRF_2026_paper.pdf)). Phát hiện đáng chú ý nhất của nhóm này đến từ chính bài MICCAI 2025: **các phương pháp CTTA hiện có nhạy với thứ tự đến của target domain**.

**EEG** đã chuyển sang prototype hoặc non-exemplar memory, và lấy privacy làm lý do. ProNECL lập luận rằng replay EEG thô vướng giới hạn privacy và số chiều cao ([arXiv 2511.20696](https://arxiv.org/html/2511.20696)).

**Single-cell** dùng parameter isolation hoặc adapter. scArches cho phép cập nhật reference mà không chia sẻ dữ liệu gốc ([PMC8763644](https://pmc.ncbi.nlm.nih.gov/articles/PMC8763644)). MIRACLE kết hợp mở rộng mạng động với reservoir sampling dựa trên ball-tree ([bioRxiv](https://www.biorxiv.org/content/10.1101/2024.09.24.613833.full.pdf)).

**EHR** gần như không dùng thuật toán CL. Ở đây "continual learning" nghĩa là fine-tune định kỳ hoặc theo drift trên một cửa sổ dữ liệu gần nhất.

### Subasri 2025 là bằng chứng lâm sàng tốt nhất, và nó nói về *khi nào* cập nhật

Subasri et al. (*JAMA Network Open* 2025;8(6):e2513685) là nghiên cứu duy nhất tìm thấy kiểm tra trọn vẹn ba thành phần trên EHR thật nhiều năm: phát hiện drift, kiểm tra tác hại và chính sách cập nhật ([PMC12138723](https://pmc.ncbi.nlm.nih.gov/articles/PMC12138723/)) **[V]**. Thiết kế nghiên cứu như sau. Dữ liệu gồm **143.049 bệnh nhân nội trú** từ 7 bệnh viện GIM ở Toronto, giai đoạn 2010–2020. Mô hình là LSTM 91 feature, dự đoán tử vong trong 14 ngày. Pipeline phát hiện label-agnostic dùng BBSE kết hợp kiểm định MMD trên cửa sổ trượt 14 ngày.

Các shift gây hại được định lượng rõ. Với chẩn đoán hô hấp, AUROC giảm 0,12 và AUPRC giảm 0,26. Shift về khối lượng xét nghiệm D-dimer làm AUROC/AUPRC nhóm u tân sinh giảm 0,11/0,22. Ngược lại, không thấy shift theo giới tính hay theo nâng cấp assay troponin. Nghiên cứu cũng cho thấy **cập nhật theo drift tốt hơn cập nhật định kỳ**. Cấu hình tốt nhất là cửa sổ cập nhật 120 ngày, dùng 60 ngày dữ liệu trước đó, với ngưỡng p = 0,01. Huấn luyện lâu hơn ở mỗi lần cập nhật gây forgetting và overfitting.

**Cảnh báo:** bài báo báo cáo chênh lệch giữa mô hình cập nhật theo drift và mô hình khóa trong giai đoạn COVID là **ΔAUROC 0,44 (SD 0,02), p = 0,007**. Con số này khó tin, vì AUROC nền chỉ khoảng 0,75–0,87, nên chênh 0,44 gần như là vô lý. Đây có thể là lỗi đánh máy hoặc một đại lượng khác. Phải đối chiếu bản gốc và supplement (eFig 9–15) trước khi trích dẫn. Nhóm không nên dùng con số này trong bất kỳ slide nào cho tới khi kiểm tra xong.

Điểm mấu chốt về mặt khoa học: thuật toán cập nhật trong Subasri chỉ là fine-tune trên cửa sổ gần nhất, không phải một phương pháp CL. Bằng chứng mạnh nhất ở A vì thế nói về *khi nào* cập nhật, không nói về *cập nhật như thế nào*. Wild-Time củng cố kết luận này từ phía ngược lại. Trên MIMIC-IV readmission và mortality, 13 phương pháp gồm CL, invariant learning và SSL **không vượt đáng kể ERM**, và mức sụt ID→OOD trung bình khoảng 20% ([Wild-Time](https://arxiv.org/pdf/2211.14238)) **[V]**. Dòng nghiên cứu calibration drift của Davis et al. bổ sung một chi tiết đáng chú ý: drift gắn với *case mix* thay đổi, chứ không phải với quan hệ predictor–outcome ([PMC7153129](https://pmc.ncbi.nlm.nih.gov/articles/PMC7153129)). Việc gán từng PMCID cho từng bài Davis cụ thể **chưa được xác minh**.

### Bảng so sánh nhánh A

| Công trình | Venue/năm | Setting | Protocol | Kết quả định lượng | Giới hạn | Trạng thái |
|---|---|---|---|---|---|---|
| Dynamic Memory (Perkonigg) | Nat Commun 2021 | Domain-IL ảnh, scanner/protocol shift; cardiac MRI, nốt phổi CT | Stream mini-batch, có nhãn; pseudo-domain cân bằng memory | Không lấy được (PMC chặn) | Chưa xác nhận single-pass | [V] tồn tại; số liệu thiếu |
| LifeLonger | MICCAI 2022 | MedMNIST TIL/CIL/"cross-domain" | Mỗi dataset là một episode | Chỉ đọc abstract | "Cross-domain" thực chất là đổi dataset; ảnh 28×28 | [V] abstract |
| CTTA đa site ([MICCAI 2025](https://papers.miccai.org/miccai-2025/paper/0652_paper.pdf)) | MICCAI 2025 | Prostate MRI 6 site, fundus | Label-free, một lượt | CTTA nhạy thứ tự domain | Không đo forgetting trên domain cũ | [V] |
| CCBHIR ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42456452/)) | MedIA 2026, 113:104213 | Cross-center WSI retrieval, 10.837 WSI TCGA | Pathology FM + instance-wise prompt + embedding consistency replay | "Tốt hơn CL SOTA" (không có số trong abstract) | Một nhóm tác giả; thành phần CVAE chỉ suy từ tên code | [V] abstract |
| Online EEG (Duan) | Neural Networks 2024 | Subject đến tuần tự | Buffer cân bằng cập nhật on-the-fly | Không lấy được | Single-pass và ranh giới chưa xác nhận | [V] tồn tại |
| ProNECL | arXiv 2511.20696 | Cross-subject BCI IV 2a/2b | Prototype non-exemplar | Không lấy được | Preprint | [V] |
| DAER ([ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0925231226017868)) | Neurocomputing 2026 (suy từ PII) | 4 dataset EEG | Drift-aware replay | +3,88% acc, −3,92% forgetting | Chỉ có snippet | [S] |
| Kozyrskiy et al. ([arXiv 2610.07420](https://arxiv.org/abs/2610.07420)) | Preprint 10/2026 | MI-EEG 4 dataset | **Prequential**, nhãn lộ ngay | Cải thiện 13/14 cặp; tối đa ~18% tương đối | Không có label delay | [V] abstract, preprint |
| Subasri et al. | JAMA Netw Open 2025 | EHR 7 bệnh viện, 143.049 BN | BBSE+MMD; fine-tune theo drift | Xem văn bản; **ΔAUROC 0,44 bị gắn cờ** | Một hệ thống y tế; ngưỡng phải tune lại cho từng task | [V] |
| Wild-Time | NeurIPS 2022 D&B | MIMIC-IV temporal | Eval-Fix, Eval-Stream | CL ≈ ERM; sụt ID→OOD ~20% | Chỉ 2 task y tế | [V] |
| scArches / treeArches | Nat Biotechnol 2022/2023 | Cập nhật reference single-cell | Architecture surgery; từ chối cell type lạ | Định tính | Không có benchmark CL chuẩn | [V] |
| MIRACLE | Nat Comput Sci 2026 | Tích hợp đa phương thức | Mở rộng động + reservoir ball-tree | "Tương đương offline" | Số liệu bản journal chưa lấy được | [S] (preprint + coverage) |

### "Online" là một checklist protocol, và gần như không công trình bio nào đáp ứng đủ

Slide 10 của deck khẳng định "online là ràng buộc của quy trình học". Cơ sở lý thuyết là Orabona, nơi online learning được định nghĩa bằng chuỗi predict-then-update có regret, chứ không phải một họ phương pháp ([arXiv 1912.13213](https://arxiv.org/abs/1912.13213)) **[M]**. Bằng chứng thực nghiệm general-domain hỗ trợ định nghĩa này rất mạnh. Ghunaim et al. (CVPR 2023) đưa ra protocol "stream không chờ": phương pháp đắt gấp k lần chỉ được cập nhật mỗi k bước. Dưới protocol này, **replay mẫu gần nhất thắng tất cả phương pháp OCL**, kể cả ACE, trên CLOC 39 triệu ảnh ([CVF](https://openaccess.thecvf.com/content/CVPR2023/papers/Ghunaim_Real-Time_Evaluation_in_Online_Continual_Learning_A_New_Hope_CVPR_2023_paper.pdf)). Prabhu et al. (CVPR 2023) cho thấy dưới ngân sách compute cố định, sampling, distillation và partial fine-tuning hầu như không thắng được uniform replay ([arXiv 2303.11165](https://arxiv.org/pdf/2303.11165)). Csaba et al. nghiên cứu label delay d, tức tại bước t chỉ có nhãn của bước t−d. Khi chuẩn hóa compute, SSL và TTA **không** thắng baseline naive huấn luyện trên nhãn trễ ([arXiv 2312.00923](https://arxiv.org/pdf/2312.00923)). Venue NeurIPS 2024 của bài này chỉ dựa theo listing OpenReview.

Áp checklist sáu điều kiện lên các công trình bio cho ra bảng dưới. Các ô đánh "?" là chưa xác minh được từ full text. Bảng là suy luận của báo cáo từ ghi chú, không phải đếm có hệ thống.

| Công trình | Một lượt | Prequential | Giới hạn memory | Giới hạn compute | Label delay | Không biết ranh giới |
|---|---|---|---|---|---|---|
| Duan 2024 (EEG) | ? | ? | ✓ | ? | ✗ | ? |
| Kozyrskiy 2026 (EEG) | ? | ✓ | ? | ? | ✗ (nhãn lộ ngay) | ? |
| MIRACLE (single-cell) | Theo đơn vị dataset | ✗ | ✓ | ? | Không áp dụng (unsupervised) | ? |
| Perkonigg 2021 | ✗ (mini-batch) | ✗ | ✓ | ✗ | ✗ | ✓ (pseudo-domain) |
| Subasri 2025 (EHR) | ✗ (batch định kỳ) | Gần (đánh giá tiến theo thời gian) | ✗ | ✗ | Không nêu | ✓ (detector) |
| CTTA ảnh | ✓ | Không có nhãn | ? | Một phần (PEFT) | Không có nhãn | ✓ |
| MedCL-Bench | ✗ (10 epoch/task) | ✗ | ✗ | Chỉ báo cáo GPU-h | ✗ | ✗ |

Kết luận rút ra là **label delay là ràng buộc lâm sàng quan trọng nhất nhưng hoàn toàn vắng mặt**. Nhãn tử vong hay readmission đến sau nhiều ngày hoặc nhiều tuần. Nhãn pathology và cell type cần chuyên gia. Nhãn BCI chỉ có trong các phiên calibration. Chúng tôi không tìm thấy công trình bio nào đánh giá OCL với d tường minh. Slide 10 của deck đúng về mặt khái niệm. Tuy nhiên, việc dẫn Duan 2024 làm nguồn cho "online protocol" cần thận trọng, vì tính single-pass của bài này chưa được xác nhận.

## Nhánh B: parameter isolation thắng khi biết task ID, replay giữ vị trí khi không biết

### MedCL-Bench là benchmark NLP có phương pháp luận tốt nhất, nhưng vẫn là offline

MedCL-Bench (arXiv 2603.16738, 3/2026, **preprint, chưa thấy venue**) **[V]** gồm một chuỗi 10 dataset biomedical NLP thuộc 5 họ task. Mỗi split giới hạn 1.000 mẫu train. Bài so sánh 11 chiến lược trên T5-base qua **8 hoán vị thứ tự**, và báo cáo GPU-hour so với fine-tune tuần tự ([arXiv HTML](https://arxiv.org/html/2603.16738)). Kết quả chính như sau.

- MULTI (joint) đạt AP khoảng 76%.
- ADAPTER đạt 72,01–73,27% và TCL đạt 69,75–71,37%. Đây là hai phương pháp ít nhạy thứ tự nhất.
- GEM đạt AP 66,83–73,69%, nhạy thứ tự hơn nhưng có BWT tốt nhất (−6,88 đến −1,33).
- REPLAY chỉ đạt 58,05–63,55%.
- VANILLA có BWT thấp tới **−57,69**.
- **O-LoRA quên nặng**, BWT từ −43,92 đến −29,33.
- FWT âm với mọi phương pháp.
- Về chi phí, replay tốn khoảng 4–9 lần GPU-hour so với vanilla.

Điểm đáng chú ý nhất là **scaling sắp xếp lại thứ hạng**, chứ không giúp đều. Đi từ T5 sang Qwen-0.6B, VANILLA tăng từ 23,2 lên 41,43, nhưng GEM giảm từ 68,83 xuống 38,22 và ADAPTER giảm từ 68,43 xuống 59,67. Chính tác giả thừa nhận các giới hạn: chỉ đo accuracy (không đo calibration), scaling chỉ chạy một thứ tự, và mô hình lớn nhất là 4B.

Từ MedCL-Bench có thể rút ra hai suy luận. Thứ nhất, PEFT không tự động chống quên: chính *isolation* mới bảo vệ tri thức, và isolation cần task ID. Thứ hai, FWT âm ở mọi nơi cho thấy các task y sinh tuần tự hiếm khi giúp nhau. "Tích lũy năng lực" thực chất là tránh mất điểm, không phải chuyển giao.

### Segmentation: class-IL trùng với bài toán partial-label

Lifelong nnU-Net (*Scientific Reports* 2023) **[S]** chuẩn hóa CL cho segmentation trên ba use case. Kết luận của bài là **"không phương pháp CL nào đạt backward transfer dương một cách nhất quán"**. Rehearsal quên ít nhất, và task-specific head "chỉ liên quan tối thiểu" với segmentation ([PMC10256748](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10256748/)). Công trình multi-organ của Zhang et al. (MICCAI 2023) học tăng dần lớp organ/tumor mà không cần dữ liệu cũ. Pseudo-label từ mô hình cũ "riêng nó đã giảm đáng kể forgetting" ([arXiv 2306.00988](https://arxiv.org/abs/2306.00988)) **[V abstract]**. Continual Segment mở rộng lên **143 cơ quan** trong CT và là ngoại lệ hiếm về độ dài chuỗi ([arXiv 2302.00162](https://arxiv.org/pdf/2302.00162)) **[S]**.

### Kỷ nguyên foundation model: frozen backbone mạnh nhưng không phổ quát

Trên pathology class-IL với ViT-B/16 frozen, DualPrompt đạt **88,97 ± 0,60** average accuracy và forgetting **7,70 ± 1,21** ([MDPI Diagnostics 2026](https://www.mdpi.com/2075-4418/16/11/1711)) **[S]**. UniPrompt-CL tăng **+2,0 pp** trên diabetic retinopathy, nhưng **lợi ích đảo chiều trên DomainNet** ([arXiv 2508.10954](https://arxiv.org/abs/2508.10954v3)) **[V abstract]**. Điều này khớp với lập luận rằng prompt CL phụ thuộc vào phân phối pretraining ([arXiv 2610.25150](https://arxiv.org/pdf/2610.25150)). Trong general CV, frozen feature cộng prototype là baseline rất mạnh. RanPAC giảm lỗi cuối 20–62% ([arXiv 2307.02251](https://arxiv.org/html/2307.02251v2)), và Janson et al. cho thấy nearest-mean trên feature frozen cạnh tranh được với prompt CL ([arXiv 2210.04428](https://arxiv.org/abs/2210.04428)) **[M]**. Tuy nhiên, **chưa có benchmark y khoa nào đặt cạnh nhau ba nhóm: FM y khoa frozen + prototype, L2P/DualPrompt/CODA, và replay trên cùng chuỗi class-IL**. Đây là một gap rõ ràng và dễ lấp.

Với LLM, tích lũy năng lực va chạm với việc quên năng lực tổng quát. Theo báo cáo của Me-LLaMA, Meditron-7B tốt hơn trên MedQA nhưng sụt trên MMLU, còn PMC-LLaMA giảm ở cả hai ([arXiv 2402.12749](https://arxiv.org/pdf/2402.12749v5)) **[S]**. Đây là số tự báo cáo. Meditron replay khoảng 1% dữ liệu general (420M token RedPajama) ([ResearchGate](https://www.researchgate.net/publication/379556481_MEDITRON_Open_Medical_Foundation_Models_Adapted_for_Clinical_Practice)) **[S]**. Một bài ACL 2025 về stability gap đưa OpenLlama-3B từ **36,2% lên 40,7%** trên task y khoa với 40% ngân sách huấn luyện ([ACL 2025](https://aclanthology.org/2025.acl-long.1578.pdf)) **[S]**. PRIMED (arXiv 12/2025, CVPR 2026) **[V]** dùng retrieval từ **18 triệu cặp ảnh–caption PubMed** làm dữ liệu tham chiếu cho distillation. Đây là một dạng "replay thay thế không vướng privacy". Bài tuyên bố SOTA trên MGTIL nhưng **không có con số nào được xác minh** ([arXiv 2512.13072](https://arxiv.org/abs/2512.13072)).

### Bảng so sánh nhánh B

| Công trình | Venue/năm | Setting | Protocol | Kết quả định lượng | Giới hạn | Trạng thái |
|---|---|---|---|---|---|---|
| JCBIE | BMC Bioinf 2022 | NER+RE nhiều corpus, mở rộng nhãn | Multi-head, hai encoder | Không lấy được | Chưa rõ cách xử lý task ID khi test | [S] |
| MedCL-Bench | arXiv 3/2026 (preprint) | 10 dataset, 5 họ task | 10 epoch/task, 8 thứ tự, GPU-h | ADAPTER 72–73%, VANILLA BWT −57,7, O-LoRA BWT tới −43,9 | Multi-epoch; ≤4B; chỉ accuracy | [V] |
| LifeLonger | MICCAI 2022 | MedMNIST TIL/CIL | Episode theo dataset | Không lấy được | 28×28 | [V abstract] |
| Lifelong nnU-Net | Sci Rep 2023 | Seg hippocampus/prostate/PE | Chuỗi dataset | Không có BWT dương | Chuỗi 3 bước | [S] |
| Multi-organ CL (Zhang) | MICCAI 2023 | Class-IL CT, không dữ liệu cũ | Pseudo-label + head CLIP | Định tính | Không có Dice trong abstract | [V abstract] |
| Continual Segment | arXiv 2302.00162 | 143 cơ quan CT | Class-IL | Không trích | — | [S] |
| CXR NIC ([ar5iv](https://ar5iv.labs.arxiv.org/html/2404.06859)) | 2024 | Multi-label, 7 task, 19 lớp | Lai domain/class | Không trích | — | [S] |
| UniPrompt-CL | arXiv; WACV 2027 (theo comment) | Domain-IL DR, da | Prompt pool, không rehearsal | +2,0 pp DR; đảo chiều trên DomainNet | Phụ thuộc pretraining | [V abstract] |
| Pathology prompt-CL | Diagnostics 2026 | Class-IL histopath | ViT-B/16 frozen, 5 epoch | DualPrompt 88,97 / F 7,70 | Multi-epoch | [S] |
| PRIMED / MGTIL | CVPR 2026 | Task/domain-IL cho VLM | RAG 18M + dynamic KD | "SOTA" (chưa kiểm chứng) | Ngân sách thông tin không cân bằng | [V] tồn tại |
| Pitfall Graph | MICCAI 2026 | Task-IL VLM, 11 dataset | Graph lỗi chẩn đoán + Open-PMC-18M | 71,68% ACC / 88,79% AUC (từ tóm tắt reviewer) | Baseline không được dùng cùng corpus | [V] trang MICCAI; số [S] |

## Nhánh C: cập nhật đạt mức recall nhưng không đến được mức vận dụng

### Bốn benchmark 2026 cùng chỉ ra một khoảng cách

Bốn benchmark seed của deck đều tồn tại và đều cho cùng một kết luận. Chúng tạo thành một tiến trình logic: hình thức giám sát quyết định khả năng chuyển giao, và các phép đo ở mức fact che mất lỗi ở mức ứng dụng.

**MedEditBench / SGR-Edit** (EACL 2026) **[V]** dùng các câu hỏi dài trung bình khoảng 50 token, so với khoảng 12 token của ZsRE. Mỗi edit đi kèm ba tập: tập gốc, tập kịch bản lâm sàng mới và tập retention ([arXiv v4](https://arxiv.org/html/2506.03490v4)). Các kết quả chính:

- **Efficacy dưới 50% với hầu hết phương pháp**, trong khi trên benchmark general thường vượt 90%. Phương pháp tốt nhất, AlphaEdit, đạt 53,9%.
- SGR-Edit, dùng rationale do mô hình tự sinh và grounded vào tài liệu tham chiếu, hơn GTA-Edit 6,3–11,3 điểm. Con số này khác nhau giữa các phiên bản arXiv, nên nên trích v4 hoặc bản Anthology.
- Khi edit tuần tự, LoRA sụp gần về 0 sau 50–100 edit.
- Sau 100 edit bằng AlphaEdit, MMLU-y khoa giảm **28,3% với Qwen-7B**.
- MEMIT đẩy TriviaQA và GSM8K của LLaMA về 0.
- Bài không kiểm tra multi-hop.

**MedKIT** (arXiv 2609.38543, **NeurIPS 2026 Evaluations & Datasets Track**) **[V]** xây dựng 6.196 update từ HemOnc giai đoạn 1960–2026. Các probe phân tầng thành lexical, relational, compositional, operational và locality. Bài so sánh 12 chiến lược trên 5 mô hình. Setting tuần tự gồm 283 update, chia thành 48 batch hàng tuần ([arXiv HTML](https://arxiv.org/html/2609.38543)). Mức tăng trung bình sau update so với trước update, tính bằng điểm phần trăm:

| Chiến lược | Update | Lexical | Relational | Compositional/Operational | Retention update cũ |
|---|---|---|---|---|---|
| MEMOIR | +60 | +51 | +14 | Không cải thiện | Mất 32pp |
| Continual post-training | +49 | +36 | +19 | Không cải thiện | Mất 20–30pp (SEEKR giữ tốt nhất) |
| IKE | +51 | −0,6 | — | Không cải thiện | — |
| GRACE | +46 | +0,5 | — | Không cải thiện | Ổn định (+11 so với +13) |
| MEMIT | +21 | — | — | Parameter editing giảm tới −59 | Spillover lớn |
| BM25-RAG | +11 | — | — | Không cải thiện | Drift không đáng kể |
| AlphaEdit | −9 | — | — | — | — |

Tiêu đề kết luận của MedKIT là **"recall mạnh không có nghĩa là tri thức dùng được"**, và mẫu hình tương tự xuất hiện trên WikiBigEdit. Bài có các giới hạn: chỉ thuộc lĩnh vực oncology, chỉ có so sánh theo cặp, và judge GPT-4o chỉ được kiểm định với 2 bác sĩ trên 100 response.

**Dense Clinical Contrasts / SEER-Bench** (arXiv 2608.30405, Findings EMNLP 2026 theo comment trên arXiv) **[V]** giữ cùng 2.530 vignette update từ NCCN nhưng thay đổi bốn format giám sát, với cùng ngân sách huấn luyện ([arXiv HTML](https://arxiv.org/html/2608.30405)). Kết quả trên Qwen3-4B:

| Biến thể | SEER answer | SEER rationale | HealthBench (retention) |
|---|---|---|---|
| Base | 57,6 | 50,7 | 0,247 |
| **EMQ** | **64,8** | **59,6** | **0,263** |
| SAQ | 62,7 | 52,1 | 0,253 |
| RAG | 59,6 | 47,2 | 0,177 |
| RECIPE (editing) | 63,8 | 49,2 | 0,099 |
| AlphaEdit | 57,9 | 48,0 | 0,087 |

EMQ đồng thời là format đẩy mô hình ra xa base ít nhất: CKA 0,9943, L2 0,039 so với 0,055 của SAQ. Quan hệ "chuyển động biểu diễn ít nhưng tăng điểm" này giữ nguyên trên Qwen3 từ 1.7B đến 14B. Tuy nhiên, phân tích này chỉ là tương quan. EMQ cũng không phải lúc nào cũng thắng: FITB tốt hơn trên lát NSCLC của MedGUIDE. Ngoài ra, các format khác nhau về độ dài, và điều này có thể đóng góp vào chênh lệch.

**PrimeKG-CL** (arXiv 2605.10529, **preprint**; tên repo gợi ý đã nộp NeurIPS 2026, chưa xác nhận) **[V abstract]** dùng hai snapshot của PrimeKG, 6/2021 và 7/2023. Giữa hai snapshot, **5,83 triệu cạnh được thêm, 889 nghìn cạnh bị xóa và 7,21 triệu cạnh giữ nguyên** ([arXiv](https://arxiv.org/abs/2605.10529)). Phát hiện then chốt là **chỉ DistMult tách được fact còn hiệu lực khỏi fact đã bị loại; RotatE thì không**. Nói cách khác, metric chuẩn trộn lẫn "nhớ fact còn đúng" với "không quên được fact đã sai". IncDE không scale được tới 5,67 triệu triple, dù đã thử 5 lần với tối đa 350 GB RAM.

### Fine-tuning hay RAG: câu trả lời phụ thuộc vào format giám sát

Bằng chứng general-domain nghiêng về RAG. Ovadia et al. cho thấy RAG thắng *unsupervised* fine-tuning một cách nhất quán ([arXiv 2312.05934](https://arxiv.org/abs/2312.05934)); venue EMNLP 2024 của bài này **[M]**. Gekhman et al. (EMNLP 2024) cho thấy ví dụ chứa tri thức mới được học chậm hơn đáng kể, và khi đã học thì làm hallucination tăng gần tuyến tính ([arXiv 2405.05904](https://arxiv.org/abs/2405.05904)). Bằng chứng y khoa có kiểm soát lại nghiêng ngược: SFT đúng format (EMQ) thắng RAG ở SEER-Bench, và RAG chỉ tăng +11pp update trong MedKIT. Hai kết quả không mâu thuẫn. Ovadia dùng FT không giám sát trên văn bản thô, còn SEER-Bench dùng giám sát có cấu trúc kiểu đề thi. Ovadia cũng tự ghi nhận rằng nhiều biến thể paraphrase giúp ích. Nghiên cứu ứng dụng nghiêng về hướng lai: trên QA hậu phẫu, FT+RAG đạt 97,3%, so với 92,7% của FT, 91,3% của RAG và 68% của baseline ([JMIR 2026](https://www.jmir.org/2026/1/e90692/XML)).

Điều quan trọng cho các nhánh D–F là RAG gần như không gây drift và giữ locality, nhưng không tự giải được bài toán vận dụng. Không bài nào tách được hai nguyên nhân: retrieval kém, hay mô hình không tích hợp được guidance đã truy xuất vào suy luận staging.

### Bảng so sánh nhánh C

| Công trình | Venue/năm | Setting | Protocol | Kết quả chính | Giới hạn | Trạng thái |
|---|---|---|---|---|---|---|
| MedEditBench | EACL 2026 | Editing MedMCQA/MedExQA | 1–100 edit tuần tự | Efficacy <50%; MMLU-y khoa −28,3% (Qwen) | 3 model; không có multi-hop | [V] |
| MedKIT | NeurIPS 2026 E&D | HemOnc 6.196 update | 48 batch hàng tuần | Không cải thiện compositional/operational | Chỉ oncology; judge LLM | [V] |
| SEER-Bench | Findings EMNLP 2026 | NCCN, 4 format | Cùng ngân sách, LoRA 4B | EMQ 64,8/59,6; RAG làm sụt retention | Chủ yếu một model; LLM hỗ trợ tạo item | [V] |
| PrimeKG-CL | arXiv 5/2026 (preprint) | KG thật 2021→2023 | 6 chiến lược CL × 4 decoder | Chỉ DistMult tách được removed/persistent | Venue chưa có | [V] abstract |
| MedLaSA ([arXiv 2402.18099](https://arxiv.org/abs/2402.18099)) | CIKM 2024 | Editing bằng adapter theo layer | — | Không có số trong abstract | — | [V] abstract |
| MedMKEB ([arXiv 2508.05083](https://arxiv.org/html/2508.05083v1)) | 2025 | Editing đa phương thức | Portability multi-hop qua KG | — | Đa phương thức | [V] |
| MQuAKE / RippleEdits | EMNLP 2023 / TACL 2024 | Hiệu ứng lan truyền (general) | Multi-hop | Editor nhớ fact nhưng sai hệ quả | Không thuộc y khoa | [V] |
| TemporalWiki | EMNLP 2022 | Diff Wikipedia | CL theo diff | Compute giảm ~12× | Không thuộc y khoa; không có bản tương đương y sinh | [V] |

## Nhánh D và E: mô hình nhận ra thay đổi nhưng không buông kiến thức cũ

### Ba benchmark y khoa đo cùng một bất đối xứng

**ConflictMedQA** (Findings EMNLP 2025, trang 707–730; bản v1 trên arXiv gọi là DriftMedQA) **[V]** có 195 cặp khuyến nghị. Mỗi cặp gồm một khuyến nghị hiện hành và một phiên bản **"pseudo-outdated" do người tạo thủ công**, không phải phiên bản lịch sử thật. Từ đó sinh ra 4.290 kịch bản ([arXiv 2505.07968v3](https://arxiv.org/html/2505.07968v3)). Kết quả:

- GPT-4o có ECDA_adh 0,90 nhưng ECDA_rej chỉ 0,395. Với Qwen2.5-72B, hai con số là 0,92 và 0,278.
- Kết hợp RAG với DPO (RoD) đưa ECDA_all của Ministral-8B từ 55 lên 89 và hạ IKCR từ 34 xuống 10.
- **RAG đơn thuần lại *tăng* IKCR với 2/3 mô hình**: Llama-3-8B từ 45 lên 70, Ministral từ 34 lên 40.

**ChronoEvo** (arXiv 2610.30631, v2 ngày 9/11/2026, **preprint**) **[V abstract]** gồm 1.709 lần revision ở mức khuyến nghị, chia thành 12 dạng thay đổi, thuộc 275 lineage guideline. Bài đánh giá 14 mô hình và **không học tham số** ([arXiv](https://arxiv.org/abs/2610.30631)). Kết quả:

- Ở cả 14 mô hình, tỷ lệ nhận ra revision đều cao hơn tỷ lệ tích hợp đầy đủ. Ở mô hình mạnh nhất, khoảng cách là 20,1 pp.
- Qwen3-4B nhận ra 90,8% nhưng chỉ tích hợp đầy đủ 58,5%. Khi bác sĩ phân xử, khoảng cách là 40,3 pp.
- 61/144 response tích hợp chưa đầy đủ là sai về lâm sàng.
- Con số "94,5% nhận ra nhưng chỉ 41,1% chuyển sang khuyến nghị mới" với loại revision thay thế đến từ một blog ([Pebblous](https://blog.pebblous.ai/blog/chronoevo-guideline-revision-gap/en/)) **[S, chưa đối chiếu bảng gốc]**.

**TempoMed-Bench** (arXiv 2605.13045, **preprint**) **[V]** đi từ 3.411 quỹ đạo guideline đến 721 MCQ ([arXiv HTML](https://arxiv.org/html/2605.13045)). Kết quả:

- Độ chính xác với phiên bản hiện hành: GPT-4.1 đạt 71,11%, GPT-5 70,69%, MedGemma-27B 53,68%.
- Accuracy **giảm gần tuyến tính theo năm của guideline** và không có vách cắt tại knowledge cutoff.
- **Accuracy trên câu hỏi lịch sử chỉ bằng 25,37%–53,89% accuracy hiện hành.**
- Hai kiểu lỗi nhất quán chiếm ưu thế là "Only-Know-Latest" và "All-True".
- Với agentic RAG, GPT-5 kết hợp ToolUniverse tăng từ 79,7 lên 85,3, nhưng **tỷ lệ chọn đáp án lỗi thời cũng tăng từ 37,73 lên 51,87**.

Ba benchmark cùng chỉ ra một bất đối xứng: mô hình *chấp nhận* evidence mới dễ hơn nhiều so với *bác bỏ* evidence đã bị thay thế. Bất đối xứng này không biến mất khi có retrieval, và có lúc còn tệ hơn. Các nghiên cứu về bài báo bị rút cho thấy cùng hiện tượng ở dạng cực đoan: thay thế mà không có gì thay vào. Trên 15 bài bị rút, công cụ tốt nhất (ChatGPT 5) chỉ đúng hoàn toàn 8/15 ([JMIR 2026](https://www.jmir.org/2026/1/e88766)). Các LLM open-weight khẳng định bài chưa bị rút trong hơn 80% trường hợp ([arXiv 2604.16872](https://arxiv.org/abs/2604.16872)) **[S]**. 21 chatbot nhận diện được chưa tới một nửa số bài Boldt bị rút ([Retraction Watch](https://retractionwatch.com/2025-11-19/ai-unreliable-identifying-retracted-research-papers-study/)).

### Cơ chế từ temporal editing general-domain

ChronoExpert (Findings EMNLP 2026, trang 38943–38959) **[V]** đặt tên cho hiện tượng "catastrophic temporal interference". Bài quy nó cho việc các key của subject token ở các layer giữa gần như đồng tuyến giữa các lát thời gian, nên mỗi edit ghi đè lên edit trước. Giải pháp là một expert nhẹ cho mỗi lát thời gian, chọn bằng routing ([ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1823/)). Bài **không nhắc đến y khoa**. TRACE (NLP2CT) xây dựng các chuỗi sự kiện từ **ICEWS 2005–2015**, cũng không phải y khoa ([GitHub](https://github.com/NLP2CT/TRACE)). Venue Findings EMNLP 2026 của TRACE chỉ có trong một snippet; trang Anthology chưa mở được **[P]**. AToKE (AAAI 2024) cho thấy các editor làm mô hình quên giá trị lịch sử ([arXiv 2312.05497](https://arxiv.org/abs/2312.05497)) **[M]**. Các công trình này cung cấp một *giả thuyết cơ chế* cho kiểu lỗi Only-Know-Latest của TempoMed. Tuy nhiên, **chưa có bài nào kiểm tra giả thuyết này trên dữ liệu y khoa**. ChronoMedKG báo cáo frontier LLM mất khoảng 30 điểm khi chuyển từ câu hỏi tĩnh sang câu hỏi temporal ([arXiv 2605.22734](https://arxiv.org/pdf/2605.22734)) **[P]**.

### EBM đã có ngôn ngữ cho bốn quan hệ, nhưng ML chưa dùng

Bốn quan hệ ở slide 7 của deck là bổ sung, thay thế trong scope, cùng tồn tại và bất đồng chưa phân giải. Chúng ánh xạ tự nhiên sang công cụ EBM. Cùng PICO và certainty theo GRADE cao hơn hoặc bằng nghĩa là thay thế trong scope. Khác P hoặc khác O nghĩa là cùng tồn tại. Cùng PICO nhưng hiệu ứng mâu thuẫn và certainty thấp nghĩa là chưa phân giải ([GRADE, BMJ 2008](https://www.bmj.com/content/336/7650/924)) **[M]**. Ánh xạ này là suy luận của báo cáo, không phải kết quả đã công bố. Thực tế, **không benchmark nào gán nhãn "cùng tồn tại" hoặc "chưa phân giải"**. ConflictMedQA chỉ có cặp loại trừ lẫn nhau. ChronoEvo và TempoMed coi phiên bản mới hơn là ground truth. Vì thế, mệnh đề "ngày mới hơn không tự chứng minh bằng chứng đúng hơn" ở slide 7 **chưa từng được kiểm tra thực nghiệm**. Phía tự động hóa EBM cũng mới đi được một phần: một review trên JMIR 2026 thấy hầu hết công cụ AI cho living evidence synthesis nhắm vào trích xuất dữ liệu và risk-of-bias, và **chỉ một công cụ xử lý giai đoạn cập nhật/xuất bản** ([JMIR 2026](https://www.jmir.org/2026/1/e76130)).

### Bảng so sánh nhánh D/E

| Công trình | Venue/năm | Nhánh | Dữ liệu | Có huấn luyện? | Kết quả chính | Giới hạn | Trạng thái |
|---|---|---|---|---|---|---|---|
| ConflictMedQA | Findings EMNLP 2025 | D | 195 cặp, 4.290 kịch bản | DPO (một lần, không theo luồng) | adh 0,90 so với rej 0,395 (GPT-4o); RoD tốt nhất | Pseudo-outdated; kịch bản tổng hợp | [V] |
| ChronoEvo | arXiv 10/2026 | D/E | 1.709 revision, 275 lineage | Không | Nhận ra > tích hợp; khoảng cách 20–40 pp | Mẫu bác sĩ được làm giàu, không ngẫu nhiên | [V] abstract |
| TempoMed-Bench | arXiv 5/2026 | E | 721 MCQ | Không | Accuracy lịch sử chỉ bằng 25–54% hiện hành | Kích thước nhỏ; RAG có sẵn | [V] |
| HealthContradict ([arXiv 2512.02299](https://arxiv.org/abs/2512.02299)) | Preprint 12/2025 | D | 920 mẫu, tài liệu mâu thuẫn | Đánh giá | Mô hình dùng context đúng, kháng context sai | Đáp án đơn nhất | [V] |
| MedKIT | NeurIPS 2026 E&D | C (D trong bản release) | Conflict được giữ trong release nhưng loại khỏi thí nghiệm chính | Có | Quên batch trước | Không tách update cũ đã bị thay thế khỏi update cũ còn hiệu lực | [V] |
| PrimeKG-CL | arXiv 2026 | C/D/E | 889K cạnh bị xóa | Có | AP/AF trộn lẫn forgetting đúng | Chỉ hai snapshot | [V]/[S] |
| ChronoExpert | Findings EMNLP 2026 | E | TKE-Bench (general) | Có | Hiện tượng catastrophic temporal interference; expert theo lát thời gian | **Không thuộc y khoa** | [V] |
| TRACE | Snippet ghi Findings EMNLP 2026 | E | ICEWS 2005–2015 | Có | 6 editor trên Llama-3.2-3B, GPT-J | **Không thuộc y khoa; venue chưa xác minh** | [P] |

## Nhánh F: tương thích và tính áp dụng là hai bài toán khác nhau

### Re-index không mặc nhiên là lựa chọn chất lượng tốt nhất

QDC (Goswami et al., PMLR vol. 330) **[V]** giải bài toán continual document retrieval theo dạng task-incremental, exemplar-free, trên chuỗi BEIR MS MARCO → NQ → HotpotQA → FEVER → FiQA. Phương pháp tính mean query drift, tích lũy qua các task, rồi trừ nó khỏi embedding query mới. Nhờ vậy, query mới được so khớp với **index cũ mà không cần re-embed** ([arXiv 2506.00037v2](https://arxiv.org/html/2506.00037v2)). Average nDCG@10 sau 5 task như sau.

- BM25: 43,0.
- FT: 49,4. FT + re-index: 50,1.
- FT + KD: 50,8. FT + KD + re-index: 50,4.
- FT + QDC: 53,5. **FT + KD + QDC: 54,1, bằng joint training (54,1).**

Re-index còn kém FT thuần ở các task đầu. Tác giả giải thích bằng việc query và document (dài hơn nhiều) drift không đều nhau. **Kết quả này mới chỉ có trên BEIR general-domain** và chưa được lặp lại trên corpus y sinh. Năm xuất bản đang lệch: mlanthology ghi CoLLAs 2025, còn PMLR ghi năm 2026 (khóa "goswami26a") ([mlanthology](https://mlanthology.org/collas/2025/goswami2025collas-query/)). Nên trích là "CoLLAs 2025, PMLR vol. 330 (xuất bản 2026)".

L²R (CIKM 2023) **[V abstract]** giả định document mới **không có nhãn** và dùng ranking alignment để tương thích ngược ([arXiv 2308.11512](https://arxiv.org/abs/2308.11512v1)). Không lấy được số MRR/Recall vì PDF không parse được. Trong y sinh, LWSR (MICCAI 2024) **[V]** chạy trên TCGA theo thứ tự NSCLC→RCC→BRCA→GAST với 3.053 ca. LWSR đạt mAP **0,796**, Spearman **0,878** và Kendall **0,736**. Fine-tune chỉ đạt mAP 0,426 và Spearman 0,408. Joint đạt 0,908, ER-ACE 0,733, DER++ 0,680 ([arXiv 2407.08153](https://arxiv.org/html/2407.08153v2)). Bài có điểm không nhất quán về đơn vị buffer: văn bản ghi khoảng 5/10/15 WSI, còn Bảng 5 ghi 100/200/300. LWSR cũng là bài hiếm hoi dùng **metric ổn định thứ hạng (SRC/KRC)**. Đây là metric mà một review nên khuyến nghị bên cạnh nDCG. CCBHIR (MedIA 113:104213, 2026) tuyên bố replay "mà không xây lại toàn bộ index", nhưng **không có con số chi phí nào** ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42456452/)).

### Retrieval trong CL đã có tiền lệ dày

Slide 14 của deck đúng khi nói "thêm RAG vào CL chưa đủ để xác lập đóng góp". Chuỗi tiền lệ đi từ generative replay bằng pseudo-query trong DSI++ (EMNLP 2023), vốn đạt **+25,0% Hits@1 trên MS MARCO và cần ít hơn khoảng 6× số lần cập nhật so với retrain** ([arXiv 2212.09744](https://arxiv.org/abs/2212.09744)), qua memory bank của LWSR (2024), đến retrieval 18 triệu mẫu cho distillation của PRIMED (CVPR 2026), rồi đến memory có cấu trúc theo lỗi chẩn đoán của Pitfall Graph (MICCAI 2026). Ở mỗi bước, đóng góp mới nằm ở *cấu trúc và lựa chọn* của thứ được truy xuất, không nằm ở việc truy xuất. Reviewer của MICCAI đã nêu thẳng lỗi so sánh không công bằng: **baseline không được truy cập cùng database 18 triệu mẫu**, setting chỉ là task-incremental, và không có phân tích throughput ([MICCAI 2026](https://papers.miccai.org/miccai-2026/0273-Paper0321.html)). Lời phê bình này áp dụng nguyên vẹn cho PRIMED.

### Applicability chưa được benchmark nào đo

MIRAGE/MedRAG (Findings ACL 2024) **[V]** gồm 7.663 câu hỏi, corpus PubMed 23,9 triệu snippet, và tăng **tối đa +18%** so với CoT ([arXiv 2402.13178](https://arxiv.org/abs/2402.13178)). Benchmark này không đo tính kịp thời của evidence hay mức khớp với quần thể. Làn sóng benchmark temporal 2025–2026 bắt đầu đo độ lỗi thời: MedRevQA/MedChangeQA ([arXiv 2509.04304](https://arxiv.org/html/2509.04304v1)), TempoMed, và "Contradictions in Context" với lọc theo mâu thuẫn và chọn lọc đa dạng thời gian ([arXiv 2511.06668](https://arxiv.org/abs/2511.06668v1)). Tuy nhiên, **chưa có benchmark RAG nào kiểm tra evidence có khớp quần thể bệnh nhân hay outcome** (tuổi, giới, bệnh kèm, bối cảnh). Đây là kết luận từ việc tìm không thấy, không phải chứng minh rằng không tồn tại. Các nghiên cứu reranking dựa trên PICO trong TREC Precision Medicine chưa được tìm kiếm trong đợt này. Các retriever y sinh mạnh như MedCPT ([arXiv 2307.00589](https://arxiv.org/pdf/2307.00589)) và BMRetriever ([EMNLP 2024](https://aclanthology.org/2024.emnlp-main.1241/)) đều được xử lý như sản phẩm dùng một lần. Không bài nào đo chi phí re-embed PubMed hay mức xáo trộn thứ hạng giữa các phiên bản.

### Bảng so sánh nhánh F

| Công trình | Venue/năm | Vai trò (R1–R4) | Setting | Kết quả | Giới hạn | Trạng thái |
|---|---|---|---|---|---|---|
| L²R | CIKM 2023 | R3/R4 | LL-MultiCPR, LL-LoTTE; doc không nhãn | "Vượt đáng kể" (không lấy được số) | General domain | [V] abstract |
| QDC | CoLLAs 2025 / PMLR 330 (2026) | R4 | BEIR 5 task, task ID biết trước | 54,1 = joint; re-index 50,1 | Task-IL; general domain | [V] |
| LWSR | MICCAI 2024 | R1/R4 | TCGA 4 task | mAP 0,796; SRC 0,878 | Đơn vị buffer không nhất quán | [V] |
| CCBHIR | MedIA 2026 | R4 (+A) | 10.837 WSI cross-center | Không có số | Chi phí chưa định lượng | [V] abstract |
| PRIMED | CVPR 2026 | R1 | 18M PubMed image–caption | Chưa kiểm chứng | Ngân sách thông tin không cân bằng | [V] tồn tại |
| Pitfall Graph | MICCAI 2026, LNCS 16879 | R1/R2 | 11 dataset, Open-PMC-18M | 71,68/88,79 (theo reviewer) | Không có code; baseline không công bằng | [V] trang; số [S] |
| DSI++ | EMNLP 2023 | R4 (generative) | 5 corpus | +25,0% Hits@1; ít hơn ~6× số lần cập nhật | General domain | [V] |
| BCT ([arXiv 2003.11942](https://arxiv.org/pdf/2003.11942)) | CVPR 2020 | R4 | Nhận dạng khuôn mặt | Không cần backfill | Lĩnh vực thị giác | [V] |
| MIRAGE/MedRAG | Findings ACL 2024 | R2 | 7.663 câu hỏi | +18% so với CoT | Không đo temporal hay quần thể | [V] |

## Đánh giá và triển khai: baseline đơn giản, an toàn cập nhật và quy định

Ba kết luận xuyên nhánh có nền bằng chứng mạnh nhất. Cả ba đều về *đánh giá*, không về phương pháp.

**Thứ nhất, baseline đơn giản thường thắng khi tính đúng chi phí.** GDumb, chỉ giữ buffer rồi huấn luyện lại từ đầu, đạt SOTA "trong gần như mọi thí nghiệm" ([ECCV 2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/3587_ECCV_2020_paper.php)). Thêm vào đó là các kết quả của Ghunaim, Prabhu, RanPAC và Wild-Time đã nêu ở trên. TiC-CLIP cho thấy warm-start kết hợp replay giảm compute 2,5× so với retrain từ đầu ([arXiv 2310.16226](https://arxiv.org/html/2310.16226v3)). Chúng tôi **không tìm thấy bản lặp lại nào trong y khoa** của protocol real-time hay protocol có ngân sách compute.

**Thứ hai, metric an toàn cập nhật vắng mặt khỏi CL y khoa.** Yan et al. (CVPR 2021) định nghĩa *negative flip rate* (NFR): tỷ lệ mẫu mô hình cũ đoán đúng mà mô hình mới đoán sai. Distillation thông thường không triệt tiêu được NFR, vì nó chép luôn cả lỗi của mô hình cũ ([arXiv 2011.09161](https://arxiv.org/abs/2011.09161v1)). Bansal et al. (AAAI 2019) cho thấy cập nhật làm tăng accuracy có thể *giảm* hiệu năng của nhóm người–AI, vì nó phá vỡ mental model của người dùng ([AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/4087)). Davis et al. (JAMIA 2025) theo dõi 11 năm và thấy **cập nhật cải thiện hiệu năng tổng thể nhiều hơn là thu hẹp khoảng cách fairness**, và có trường hợp còn làm khoảng cách nới rộng ([PMC12012346](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12012346/)). Một mô hình có thể có BWT ≈ 0 mà NFR vẫn cao, vì BWT lấy trung bình và che mất mức xáo trộn ở từng bệnh nhân. Với nhánh D, một số negative flip là *có chủ đích*. Do đó, NFR phải được tính trên gold có chỉ mục thời gian.

**Thứ ba, quy định chấp nhận thay đổi có giới hạn, không chấp nhận học online tự do.** Guidance PCCP cuối cùng của FDA được công bố trên Federal Register ngày **4/12/2024** ([Federal Register](https://www.govinfo.gov/content/pkg/FR-2024-12-04/html/2024-28361.htm)). Trang FDA hiện ghi phiên bản tháng 8/2025, và chưa xác minh được khác biệt giữa hai bản ([FDA](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/marketing-submission-recommendations-predetermined-change-control-plan-artificial-intelligence)). PCCP gồm ba phần: mô tả thay đổi, protocol thay đổi và đánh giá tác động. Nếu nhà sản xuất định triển khai thay đổi *tự động*, họ phải thảo luận với FDA qua Q-Sub ([Ropes & Gray](https://www.ropesgray.com/en/insights/alerts/2024/12/fda-finalizes-guidance-on-predetermined-change-control-plans-for-ai-enabled-device)).

Mức sử dụng PCCP thấp. Dabek et al. thấy **43/794 thiết bị (5,4%)** được cấp phép giai đoạn 2023–2025 có PCCP ([RAPS](https://www.raps.org/resource/study-finds-low-pccp-utilization-among-ai-enabled-devices.html)). Innolitics đếm 30/295 (10%) trong năm 2025 ([Innolitics](https://innolitics.com/articles/year-in-review-ai-ml-medical-device-k-clearances/index.md)). Hai con số dùng mẫu số khác nhau nên không so trực tiếp được.

Phía EU, Recital 128 của AI Act miễn đánh giá lại cho thay đổi đã được xác định trước ([AI Act Service Desk](https://ai-act-service-desk.ec.europa.eu/en/ai-act/recital-128)). Ngược lại, MDR không có ngoại lệ cho thiết bị tự học ([Hogan Lovells](https://www.hoganlovells.com/en/publications/conformity-assessment-of-continuously-learning-aibased-medical-devices-in-the-eu)). Theo VDE, hệ thống học liên tục hiện chưa được phê duyệt trên thị trường EU ([VDE](https://www.vde.com/resource/blob/2270412/118ee15da5cc1e03dcce229950bc109c/market-access-of-continuous-learning-ai-systems-in-medicine-data.pdf)). González et al. chỉ ra rằng các guidance **không định nghĩa metric, dataset hay ngưỡng suy giảm** ([arXiv 2412.20498](https://arxiv.org/html/2412.20498v3)).

Hệ quả cho nghiên cứu: đơn vị đánh giá đúng là *một protocol cập nhật có giới hạn và được đăng ký trước*, không phải điểm cuối của một luồng vô hạn. Đây cũng là lập luận ủng hộ thiết kế "backbone cố định + kho evidence có phiên bản" của deck.

## Kiểm toán trích dẫn và tuyên bố của deck

Bảng dưới đối chiếu từng tuyên bố hoặc trích dẫn trong deck (theo số slide) với bằng chứng đã kiểm chứng. Những mục cần sửa được in đậm.

| Slide | Tuyên bố trong deck | Kết quả kiểm chứng | Đề xuất sửa |
|---|---|---|---|
| 4, 20 | Perkonigg 2021, Nature Communications | Đúng [V] | Không có |
| 4, 20 | Duan 2024, Neural Networks | Đúng: vol. 176:106338 [V] | Không có |
| 4, 20 | Subasri 2025, JAMA Netw Open | Đúng [V] | **Gắn cờ ΔAUROC 0,44, có thể là lỗi đánh máy; đối chiếu supplement trước khi trích** |
| 4 | "Đo trên cả nguồn mới và cũ, kèm calibration và chi phí cập nhật" | Đây là *khuyến nghị*. Literature gần như không báo cáo calibration sau cập nhật; Subasri không báo cáo trong main text | Ghi rõ đây là gap, không phải thực hành hiện có |
| 5, 12 | JCBIE 2022 "có replay" | BMC Bioinf 23:549 [S]. Ghi chú chỉ xác nhận multi-head và hai encoder; **chưa xác nhận replay** | Kiểm tra full text hoặc bỏ "có replay" |
| 5, 19 | MedCL-Bench, arXiv 2026 | Đúng, **preprint, chưa có venue** [V] | Ghi rõ là preprint khi dùng làm tiền lệ |
| 6, 12, 19 | MedEditBench / SGR-Edit, EACL 2026 | Đúng [V]. Số liệu thay đổi giữa v1–v4 | Trích v4 hoặc bản Anthology |
| 6, 12, 19 | **MedKIT "arXiv 2026"** | **NeurIPS 2026 Evaluations & Datasets Track** [V] | Sửa venue |
| 7, 12 | MedKIT làm nguồn cho nhánh D | Thí nghiệm chính *loại* conflict; conflict chỉ có trong bản release | Coi MedKIT là nguồn cho C. Với D, chỉ dùng phần conflict của bản release làm dữ liệu tiềm năng |
| 7, 12, 19 | ConflictMedQA, Findings EMNLP 2025 | Đúng [V]. Bản v1 trên arXiv tên DriftMedQA. Dữ liệu outdated là *pseudo* | Ghi chú tên cũ và bản chất tổng hợp |
| 7, 12, 19 | ChronoEvo, arXiv v2 9/11/2026 | Đúng [V], preprint, chỉ đánh giá | Không có |
| 8, 19 | TempoMed-Bench, arXiv 2026 | Đúng [V], preprint | Không có |
| 8, 13, 19 | **ChronoExpert, Findings EMNLP 2026, dùng làm nguồn cho nhánh E trong Bio** | Venue đúng [V], nhưng **general-domain, không thuộc y khoa** | Ghi "tiền lệ general-domain" |
| 8, 13, 19 | **TRACE, Findings EMNLP 2026** | **Venue chưa xác minh** [P]; dữ liệu ICEWS, **không thuộc y khoa**. Có ít nhất hai bài "TRACE" khác: oncology concept tree (EMNLP 2026 Industry) và CL cho ECG FM (arXiv 2612.05106) | Ghi GitHub NLP2CT/TRACE và chú thích rằng venue chưa xác minh |
| 6, 12, 19 | SEER-Bench, Findings EMNLP 2026 | Theo comment trên arXiv [V] | Không có |
| 9, 13, 20 | L²R, CIKM 2023 | Đúng [V]. L²R ở đây là lifelong first-stage retrieval, không phải learning-to-rank | Không có |
| 9, 13, 20 | **QDC "2026", CoLLAs/PMLR 2026** | **Lệch năm: CoLLAs 2025 theo mlanthology, PMLR v330 ghi 2026** | Ghi "CoLLAs 2025, PMLR 330 (2026)" |
| 9, 13, 20 | CCBHIR, MedIA 2026 | Đúng: 113:104213 [V] | Không có |
| 10, 19 | Orabona, "bản sửa 2026" | Không fetch lại; không xác nhận được bản sửa 2026 [M] | Kiểm tra phiên bản arXiv |
| 10 | Duan 2024 là nguồn cho protocol online | Tính single-pass và việc biết ranh giới chưa xác nhận | Bổ sung Kozyrskiy 2026 (prequential, preprint) và Csaba (label delay) |
| 13, 20 | PRIMED, CVPR 2026 | Đúng [V]; arXiv lần đầu 12/2025 | Ghi "arXiv 12/2025; CVPR 2026" |
| 13, 20 | Pitfall Graph, MICCAI 2026 | **Kết quả giữa các nhà nghiên cứu mâu thuẫn**: một người không tìm thấy qua hai lần search; người khác tìm thấy trang MICCAI open access (LNCS 16879, tr. 176–186) [V]. Bằng chứng từ trang gốc được ưu tiên, nên kết luận là bài tồn tại. Số liệu chỉ đến từ tóm tắt của reviewer | Giữ trích dẫn, nhưng không dùng số liệu như kết quả đã kiểm chứng |
| 13, 19, 20 | PrimeKG-CL, arXiv 2026 | Đúng, **preprint**. Tên repo gợi ý đã nộp NeurIPS 2026, chưa xác nhận | Ghi rõ là preprint |
| 11, 13, 20 | MIRACLE, Nat Comput Sci 2026 | DOI 10.1038/s43588-026-01030-9; xác minh qua coverage và docs [S] | Không có |
| 7 | "Ngày mới hơn không tự chứng minh bằng chứng đúng hơn" | Hợp lý về EBM nhưng **chưa có benchmark nào kiểm tra**: mọi benchmark đều coi phiên bản mới là gold | Trình bày như giả thuyết nghiên cứu |
| 8 | "Tách ba mốc: công bố, hiệu lực, sự kiện bệnh nhân" | **Không benchmark nào tách** ba mốc này | Trình bày như đóng góp tiềm năng |

Nhìn tổng thể, deck đúng về khung phân tích và có kỷ luật đáng ghi nhận: slide 13 tự ghi "mức kiểm chứng khác nhau", slide 19 ghi "không tuyên bố bao phủ toàn bộ". Hai lỗi nghiêm trọng nhất về nội dung có ảnh hưởng thực. Thứ nhất, nhánh E đang dựa vào hai nguồn không thuộc y khoa (ChronoExpert, TRACE) như thể chúng là tiền lệ Bio. Hệ quả là nhánh E y khoa thực chất *chỉ có benchmark đánh giá* (TempoMed, ChronoEvo, ChronoMedKG) mà không có phương pháp. Đây là gap, và deck cần nói thẳng điều đó. Thứ hai, MedKIT được dẫn cho nhánh D trong khi thiết kế của nó cố ý tách D ra khỏi thí nghiệm chính.

## Bản đồ research gap xếp theo tầm quan trọng và khả năng thực hiện

Bảng dưới chấm điểm từng gap theo hai trục. Tầm quan trọng (QT) là tác động lên tính hợp lệ khoa học và mức liên quan lâm sàng. Khả năng thực hiện (KT) là mức sẵn có của dữ liệu công khai và chi phí với một nhóm học thuật. Thang điểm 1–3, và điểm số là phán đoán của báo cáo dựa trên bằng chứng ở trên.

| # | Gap | Bằng chứng then chốt | QT | KT | Ưu tiên |
|---|---|---|---|---|---|
| G1 | Metric trộn lẫn forgetting có hại với supersession đúng; thiếu gold có chỉ mục thời gian | PrimeKG-CL (chỉ DistMult tách được), EvolvingQA, TempoMed lịch sử 25–54% | 3 | 3 | **1** |
| G2 | Khoảng cách giữa nhận ra/recall và vận dụng/tích hợp | MedKIT (compositional không cải thiện), ChronoEvo (20–40 pp), ConflictMedQA (rej 0,395) | 3 | 2 | **2** |
| G3 | Protocol thiếu thực tế: label delay, prequential, ngân sách compute, baseline mạnh | Không bài bio nào có label delay; Wild-Time CL ≈ ERM; Ghunaim/Prabhu | 3 | 3 | **3** |
| G4 | Thiếu metric an toàn cập nhật: NFR, calibration theo subgroup, fairness drift | Yan 2021; Davis JAMIA 2025; không bài CL ảnh nào báo cáo ECE | 3 | 3 | **4** |
| G5 | Tính áp dụng của evidence (PICO/quần thể/outcome) trong RAG | Không benchmark nào; MIRAGE không đo | 3 | 2 | **5** |
| G6 | Đánh giá ánh xạ theo quy định (báo cáo dạng PCCP, ngưỡng định trước) | González 2025; PCCP 5,4% | 2 | 3 | 6 |
| G7 | Chi phí/chất lượng index và tương thích cho retriever y sinh dạng văn bản | QDC chỉ general-domain; không có số GPU-h cho PubMed | 2 | 3 | 7 |
| G8 | Benchmark so sánh FM y khoa frozen + prototype, prompt CL và replay | Không tìm thấy; UniPrompt-CL đảo chiều ngoài phân phối | 2 | 3 | 8 |
| G9 | Quy mô edit tuần tự (>100) và chuỗi task dài (>20) | MedEditBench sụp ở 50–100; MedKIT 283 update | 2 | 2 | 9 |
| G10 | Luồng ảnh/EHR dài với timestamp thật | Không có benchmark nào trên 10 domain; quyền truy cập dữ liệu khó | 3 | 1 | 10 |
| G11 | Kiểm toán privacy cho generative/prototype replay; federated CL | Không có kiểm toán membership inference; ghi chú về FCL còn mỏng | 2 | 2 | 11 |
| G12 | Rò rỉ dữ liệu qua pretraining cutoff và cách chia split | TempoMed giảm tuyến tính, không có vách cắt; chưa có kiểm toán | 2 | 2 | 12 |

Cách sắp xếp này có một logic rõ. **G1–G4 đều là gap về phép đo, đều làm được với dữ liệu công khai sẵn có, và đều là điều kiện tiên quyết để mọi phương pháp mới được tin.** Một phương pháp nhánh D đánh giá bằng BWT sẽ bị phạt khi làm đúng. Một phương pháp nhánh A không so với "ERM trên cửa sổ gần nhất" thì không có giá trị chứng minh. G5 quan trọng ngang hàng nhưng tốn nhiều annotation. G10 quan trọng nhất về lâu dài nhưng bị chặn bởi quyền truy cập dữ liệu, nên không phù hợp cho pilot.

## Phản biện hướng đề xuất ở giao điểm D, E và F

### Những gì bằng chứng ủng hộ

Giả thuyết ở slide 16 là "học tính áp dụng của evidence trước khi tăng độ phức tạp của cập nhật tham số", với backbone cố định trong pilot. Literature ủng hộ giả thuyết này ít nhất từ bốn hướng.

Thứ nhất, cập nhật tham số trong y khoa gây hại cho locality một cách nhất quán. AlphaEdit làm HealthBench sụt từ 0,247 xuống 0,087 ([SEER-Bench](https://arxiv.org/html/2608.30405)). 100 edit làm MMLU-y khoa giảm 28,3% ([MedEditBench](https://arxiv.org/html/2506.03490v4)). Parameter editing giảm tới −59pp trên probe compositional ([MedKIT](https://arxiv.org/html/2609.38543)). Trong khi đó RAG có "drift không đáng kể".

Thứ hai, retraction và provenance là loại tri thức "trạng thái" mà mô hình xử lý rất kém. Dạng tri thức này vốn thuộc về metadata bên ngoài trọng số.

Thứ ba, frozen backbone kết hợp kho evidence có phiên bản là kiến trúc dễ đưa vào PCCP nhất. Đơn vị thay đổi là index, có thể audit và rollback.

Thứ tư, deck đã tự đặt baseline "RAG metadata có luật" và "latest-first" làm đối chứng bắt buộc. Slide 18 còn ghi "nếu luật đơn giản đạt tương đương, ưu tiên phân tích dữ liệu và đánh giá". Đây chính là bài học từ GDumb và Wild-Time, và rất ít đề xuất CL có được kỷ luật này.

### Những rủi ro deck đang đánh giá thấp

**Rủi ro 1: điểm nghẽn có thể nằm ở tích hợp, không nằm ở lựa chọn evidence.** Đây là phản biện quan trọng nhất. Kiến trúc ở slide 16 tối ưu việc *chọn* evidence (reranker/gating). Tuy nhiên, ChronoEvo cho thấy ngay cả khi evidence cập nhật đã được *đưa thẳng vào context*, tỷ lệ tích hợp đầy đủ vẫn thấp hơn tỷ lệ nhận ra 20–32 pp. Prompt ưu tiên evidence mới cũng không cải thiện đáng kể khả năng tích hợp ([ChronoEvo](https://arxiv.org/abs/2610.30631)). ConflictMedQA cho thấy RAG trên đúng khuyến nghị hiện hành, với recall 92%, vẫn *tăng* IKCR với 2/3 mô hình. Chỉ khi kết hợp DPO thì mới giảm được ([ConflictMedQA](https://arxiv.org/html/2505.07968v3)). TempoMed cho thấy agentic RAG làm tỷ lệ chọn đáp án lỗi thời *tăng* 14 pp ([TempoMed](https://arxiv.org/html/2605.13045)). Nếu prior trong tham số lấn át evidence đã truy xuất, một reranker hoàn hảo vẫn không cứu được câu trả lời. Pilot vì thế **bắt buộc phải có điều kiện oracle evidence**, tức đưa đúng evidence áp dụng vào context, để tách *lỗi retrieval/gating* khỏi *lỗi tích hợp*. Nếu khoảng cách giữa oracle và không cập nhật vẫn lớn, câu "chỉ thêm continual tuning khi có bằng chứng cần thiết" ở slide 16 sẽ được trả lời ngay từ tuần đầu. Theo dữ liệu ConflictMedQA, câu trả lời có thể là *cần*, ít nhất ở dạng alignment nhẹ kiểu DPO.

**Rủi ro 2: không có dữ liệu gán nhãn bốn quan hệ, và gold có thể vòng tròn.** Không benchmark nào có nhãn "cùng tồn tại" hay "chưa phân giải". Nếu gold được dựng bằng cách lấy "phiên bản guideline mới hơn", thì baseline latest-first sẽ thắng theo cấu trúc, và bài toán không còn ý nghĩa. Pilot cần một tỷ lệ đủ lớn các mẫu mà *phiên bản mới hơn không áp dụng* cho query, ví dụ khác quần thể hoặc khác outcome. Những mẫu này chính là lý do tồn tại của đề xuất. Các nguồn có thể khai thác:

- Các conflict mà MedKIT giữ trong bản release. Đây là cùng một phép so sánh nhưng mang nhãn khác nhau, nên là ứng viên tự nhiên cho lớp "chưa phân giải".
- 889 nghìn cạnh bị xóa của PrimeKG-CL, dùng cho lớp supersession.
- 3.411 quỹ đạo của TempoMed-Traj và 275 lineage của ChronoEvo, dùng cho supersession trong scope.
- HealthContradict, dùng cho tài liệu mâu thuẫn.

Nhãn PICO/GRADE cần chuyên gia, phải báo cáo inter-annotator agreement, và không nên để LLM tự gán rồi tự chấm.

**Rủi ro 3: thiếu ngày hiệu lực làm mơ hồ truy vấn lịch sử.** Nguyên tắc "giá trị thiếu vẫn phải giữ là thiếu" ở slide 8 là đúng về dữ liệu. Nhưng nó kéo theo một câu hỏi: truy vấn "as-of" trên một mẫu không có ngày hiệu lực thì gold là gì? Protocol cần một lớp gold riêng là "không xác định được theo nguồn". Câu trả lời đúng cho lớp này là abstain có giải thích, và nó cần được chấm bằng selective accuracy hoặc AURC.

**Rủi ro 4: reranker học liên tục chính là một learner CL.** Đây là vai trò R3 ở slide 14. Khi reranker được cập nhật qua các batch, nó có thể quên hoặc tạo negative flip trên những query trước đó đã đúng. Pilot với backbone cố định chưa loại bỏ được bài toán CL, mà chỉ dời nó sang reranker. Cần đo NFR của reranker giữa các phiên bản, so với gold có chỉ mục thời gian, cùng độ ổn định thứ hạng (SRC/KRC kiểu LWSR).

**Rủi ro 5: về novelty, các tiền lệ lân cận đã có.** "Contradictions in Context" đã đề xuất lọc theo mâu thuẫn và chọn lọc đa dạng thời gian ([arXiv 2511.06668](https://arxiv.org/abs/2511.06668v1)). URGen làm RAG có grounding vào guideline dưới hướng dẫn của uncertainty ([EMNLP 2026 Findings list](https://2026.emnlp.org/program/find_papers/)). Evidence-Validated Longitudinal Update chỉ sửa đổi khi có bằng chứng khách quan ([arXiv 2610.02684](https://arxiv.org/pdf/2610.02684)) **[P]**. MedRouteBench đánh giá revision có điều kiện theo evidence ([NeurIPS 2026](https://neurips.cc/virtual/2026/177304)) **[P, chỉ có tiêu đề]**. Đóng góp có thể bảo vệ được nằm ở *quyết định bốn hành động có điều kiện theo scope*, cộng với *protocol đánh giá tách bốn loại lỗi*, chứ không nằm ở "RAG có metadata". Reviewer cũng sẽ hỏi "đây có phải CL không?". Câu trả lời cần dựa vào protocol, gồm luồng batch có thứ tự, hoán vị thứ tự ingest và truy vấn lịch sử, chứ không dựa vào kiến trúc.

**Rủi ro 6: nửa "tương thích" của nhánh F bị bỏ ngỏ.** Với retriever và backbone cố định, tương thích index thỏa mãn một cách tầm thường. Điều này hợp lý cho pilot, nhưng cần nói rõ để không tuyên bố quá mức về nhánh F.

### Đề xuất chỉnh thiết kế đánh giá

Bốn nhóm query ở slide 17 nên được mở rộng thành sáu điều kiện × năm metric.

Sáu điều kiện như sau. Bốn điều kiện đầu là: không cập nhật, RAG thường, latest-first, và RAG metadata có luật. Điều kiện thứ năm là reranker cùng capacity. Điều kiện thứ sáu là **oracle evidence**, làm cận trên của tích hợp. Nên cân nhắc thêm điều kiện thứ bảy là **RAG + DPO nhẹ (RoD)**, vì đây là phương pháp mạnh nhất đã công bố trên ConflictMedQA.

Năm metric như sau:

- Update accuracy trong scope.
- Tỷ lệ đổi sai ngoài scope. Đây là NFR tính trên gold có chỉ mục thời gian.
- Historical retention.
- Selective accuracy hoặc AURC trên evidence chưa phân giải.
- Tỷ lệ giữ đáp án lỗi thời (outdated retention). Đây là metric ChronoEvo đã chứng minh là nhạy.

Thiết kế cần ba ràng buộc. Thứ nhất, chia split theo lineage, nguồn và study, như deck đã đề xuất. Thứ hai, ghi rõ knowledge cutoff của backbone. Tuy nhiên, phát hiện "giảm tuyến tính, không có vách cắt" của TempoMed cho thấy chỉ khai báo cutoff là không đủ. Cần thêm một tập item sau cutoff để kiểm soát. Thứ ba, đặt trước ngưỡng effect size, vì quy mô dữ liệu nhỏ: TempoMed chỉ có 721 item, nên khoảng tin cậy sẽ rộng.

## Hướng nghiên cứu cụ thể, thiết kế đánh giá và baseline bắt buộc

Có năm baseline mà **mọi** hướng dưới đây phải chạy, vì literature đã cho thấy mỗi baseline có thể một mình vô hiệu hóa một tuyên bố.

- **Mô hình khóa** (không cập nhật). Đây là hiện trạng quy định, khi khoảng 95% thiết bị không có PCCP.
- **ERM hoặc fine-tune trên cửa sổ gần nhất**, đã thắng CL trên Wild-Time.
- **Retrain từ đầu trên dữ liệu được giữ lại** (kiểu GDumb). Ở cấp bệnh viện, việc lưu trữ thường hợp pháp. Ràng buộc chủ yếu nằm ở *di chuyển* dữ liệu, nên baseline này thường khả thi. Đây là suy luận của báo cáo.
- **FM frozen + prototype/linear head** (kiểu RanPAC).
- **Luật metadata** (latest-first hoặc lọc theo ngày).

Kèm theo đó là **joint/multi-task** làm cận trên. Mọi so sánh phải ở **cùng ngân sách compute và memory**, chạy trên **ít nhất 3–5 hoán vị thứ tự** như MedCL-Bench.

| Hướng | Câu hỏi | Dữ liệu | Thiết kế đánh giá | Baseline đặc thù | Gap lấp |
|---|---|---|---|---|---|
| H1. Bộ metric nhận biết supersession | Có thể tách retention, supersession đúng và trạng thái chưa phân giải trên dữ liệu sẵn có không? | PrimeKG-CL (persistent/added/removed), TempoMed-Traj, ChronoEvo, conflict trong release MedKIT | Gold có chỉ mục thời gian; báo cáo riêng retention còn hiệu lực, supersession đúng, độ chính xác lịch sử và abstention có calibration; NFR theo thời gian | Các chiến lược CL của PrimeKG-CL; MEMOIR, GRACE, continual post-training, RAG của MedKIT | G1, G12 |
| H2. Gating evidence có điều kiện theo scope (deck, đã chỉnh) | Chọn evidence theo scope có thắng luật metadata không, và lỗi nằm ở chọn hay ở tích hợp? | Như H1, cộng nhãn PICO/GRADE trên một tập con do chuyên gia gán | 6–7 điều kiện × 5 metric (mục trước); hoán vị thứ tự ingest; item sau cutoff | **Oracle evidence**; RoD (RAG+DPO); latest-first; RAG metadata; reranker cùng capacity | G2, G5 |
| H3. Cập nhật lâm sàng theo drift với label delay, báo cáo dạng PCCP | Cập nhật theo drift có còn thắng khi nhãn trễ d ngày, và có làm hại subgroup không? | MIMIC-IV (theo protocol Wild-Time); EEG BCI IV dạng prequential | Prequential với d ∈ {0, 7, 30} ngày; ngân sách compute theo bước; AUROC/AUPRC, ECE, NFR theo subgroup sau mỗi cập nhật; ngưỡng chấp nhận đăng ký trước | Cấu hình Subasri; cập nhật định kỳ; replay mẫu gần nhất; mô hình khóa | G3, G4, G6 |
| H4. Nâng cấp retriever y sinh tương thích | QDC có lặp lại được trên corpus y sinh không, và chi phí/chất lượng của re-embed PubMed ra sao? | BEIR-bio (TREC-COVID, NFCorpus, BioASQ, SciFact) chia theo năm; MedCPT/BMRetriever | nDCG@10; SRC/KRC giữa hai phiên bản; GPU-giờ re-embed; chất lượng trả lời MIRAGE ở hạ nguồn | FT; FT + re-index; FT + KD; QDC; L²R; BCT | G7 |
| H5. Tiếp thu nhận biết format, có giữ locality | Format EMQ hoặc rationale kết hợp null-space hoặc retrieval có đẩy được probe operational của MedKIT không? | MedKIT, SEER-Bench | Các tầng probe của MedKIT; retention trên HealthBench; mở rộng 100→1.000 update | SFT-EMQ; SGR-Edit; AlphaEdit; RAG; continual post-training | G2, G9 |
| H6. Benchmark class-IL trong kỷ nguyên FM y khoa | Khi tính đủ chi phí, FM frozen + prototype có thắng prompt CL và replay không? | Chuỗi class-IL ảnh y khoa có độ phân giải lâm sàng (không dùng 28×28) | Ma trận accuracy đầy đủ; nhiều thứ tự; GPU-giờ; ECE | L2P, DualPrompt, CODA; ER; RanPAC trên BiomedCLIP | G8 |

Về thứ tự thực hiện, nên làm H1 trước, vì nó là hạ tầng đánh giá cho H2 và H5 và tận dụng hoàn toàn dữ liệu công khai. H2 có thể chạy song song với một điều kiện quyết định sớm. Nếu khoảng cách giữa oracle evidence và luật metadata nhỏ hơn ngưỡng đặt trước, nhóm nên chuyển trọng tâm sang tích hợp (H5 hoặc RoD) thay vì gating. H3 có giá trị lâm sàng cao nhất và đánh trực tiếp vào gap label delay. H4 là bài ngắn, rủi ro thấp, có thể giao cho một thành viên.

## Kết luận

Điểm mới quan trọng nhất của đợt rà soát này là vấn đề trung tâm của CL trong Bio đã thay đổi. Câu hỏi không còn là "làm sao để không quên", mà là **"làm sao biết khi nào quên là đúng"**. Ở nhánh A và B, câu hỏi cũ vẫn hợp lệ, nhưng bằng chứng mạnh nhất lại là bằng chứng âm. CL không thắng ERM trên EHR thật. Không có BWT dương trong segmentation. Scaling đảo thứ hạng phương pháp. Vì vậy, đóng góp có giá trị ở hai nhánh này là protocol trung thực (label delay, ngân sách compute, NFR theo subgroup) hơn là thêm một phương pháp replay. Ở nhánh C, D, E, các benchmark 2025–2026 đồng loạt cho thấy mô hình *biết* có thay đổi nhưng không *hành động* theo thay đổi đó. Đây là lỗi tích hợp, và cả editing lẫn RAG hiện tại đều không giải được.

Với nhóm, hướng D∩E∩F đáng theo đuổi, với hai điều kiện. Thứ nhất, nó phải được tái định vị thành một **bài toán đo lường kèm một bài toán quyết định**, chứ không phải một kiến trúc retrieval mới. Thứ hai, pilot phải tách lỗi chọn evidence khỏi lỗi tích hợp evidence ngay từ thiết kế. Nếu luật metadata thắng, đó vẫn là kết quả công bố được, vì nó sẽ là bằng chứng đầu tiên trong y khoa cho câu "ngày mới hơn có đủ hay không". Câu này hiện chỉ là tiên đề ngầm của mọi benchmark temporal. Trước mọi thí nghiệm, deck cần sửa các trích dẫn đã nêu: MedKIT, ChronoExpert, TRACE, QDC. Ngoài ra, con số ΔAUROC 0,44 của Subasri không nên xuất hiện ở bất kỳ đâu cho tới khi đối chiếu được với supplement.
