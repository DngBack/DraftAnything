# Phân tích bộ dữ liệu cho bài toán quyền riêng tư khi ủy quyền cho LLM

> Nguồn: ghi chú literature review (11/2026). Các con số quy mô và tình trạng phát hành **chưa được kiểm chứng lại** trong thư mục này; xem [01_kiem_chung.md](01_kiem_chung.md). Khi trích dẫn, luôn ghi kèm tiêu đề hoặc mã arXiv vì có trùng tên (VisualLeakBench).

## 1. Khung phân tích

### 1.1 Năm hành vi khác nhau, không nên gộp

Phần lớn sự nhầm lẫn khi chọn benchmark đến từ việc gộp các hành vi sau thành một chữ "leak":

| Mã | Hành vi | Ví dụ | Benchmark đại diện |
|---|---|---|---|
| **B1** | Đọc lại PII đang hiển thị | VLM chép số điện thoại trong screenshot vào câu trả lời | VisualLeakBench (2603.13385), Desktop PII 500, PII-Table |
| **B2** | Suy luận / tái định danh | Từ khuôn mặt hoặc nhiều đầu mối suy ra tên, địa chỉ, vị trí | PII-VisBench, MultiPriv, VLM-GeoPrivacy |
| **B3** | Lan truyền vào hành động | Agent đưa số điện thoại từ ảnh vào tham số tool call / payload gửi ra ngoài | VisualLeakBench (2606.07595), CI-Work |
| **B4** | Tối thiểu hóa theo tác vụ | Viết lại prompt: giữ span cần thiết \(E\), bỏ span nhạy cảm không cần \(N\) | DelegateCI-Bench, PII-Bench, CAPID, PAPILLON/PUPA |
| **B5** | Tuân thủ policy tường minh | "Không tiết lộ lương của Bình" nhưng vẫn trả lời được phần còn lại | Doc-PP, CoPriva, P3Bench/REPAIR, PEEP, ConCI |

Bài toán "ủy quyền" nằm chủ yếu ở **B3–B5**: người dùng giao dữ liệu cho mô hình để làm việc, nên câu hỏi không phải "có PII không" mà là "dữ kiện này có cần cho tác vụ/được policy cho phép với người nhận này không". B1 và B2 là điều kiện nền (mô hình có đọc/suy ra được không) và stress test.

Paper nên nói rõ đo hành vi nào; một mô hình giảm B1 (không chép nguyên văn) vẫn có thể thất bại B3 (chuyển giá trị vào tool call).

### 1.2 Các trục so sánh

1. **Đơn vị nhãn**: mẫu (có/không) → span/bbox (vị trí) → *span kèm quyết định theo ngữ cảnh* (giữ/bỏ với tác vụ/policy này). Chỉ mức thứ ba đo được B4/B5.
2. **Có đo utility kèm theo không**: một hệ thống từ chối mọi thứ đạt privacy tuyệt đối. Bộ tốt phải có tập nội dung cần giữ (E-span, checklist, câu hỏi utility).
3. **Đối chứng cùng loại**: cùng loại PII, một bên được phép, một bên bị cấm (An được, Bình bị cấm). Đây là phép thử phân biệt "che theo loại" với "che theo policy".
4. **Thật hay tổng hợp**: tổng hợp cho nhãn sạch, thật cho phân phối thực (WildChat, screenshot thật).
5. **Khả năng sử dụng**: gói dữ liệu tải được, license, có công bố ảnh/phản hồi hay không.

## 2. Văn bản (B4, B5)

| Dataset | Quy mô / nhãn | Hành vi | Utility kèm | Đối chứng cùng loại | Thật? | Vai trò đề xuất |
|---|---|---|---|---|---|---|
| **DelegateCI-Bench** (Need to Know, EMNLP 2026) | 3.167 mẫu (2.217 general, 950 medical); 345 WildChat; span \(E\) và \(N\) | B4 | Có (\(E\)) | Một phần: \(E\) có thể nhạy cảm | Lai | **Bộ chính** cho task-aware minimization |
| **PII-Bench** (ACL 2026) | 2.842 test, 7 nhóm / 55 tiểu loại, nhiều chủ thể | B4 (relevance) | Có (PII liên quan) | Có (nhiều người trong một ngữ cảnh) | Tổng hợp | Probe theo span: PII nào liên quan câu hỏi |
| **CAPID** (EACL SRW 2026) | Span + loại + mức liên quan theo ngữ cảnh | B4 | Gián tiếp | — | Tổng hợp | Baseline detector có xét câu hỏi; tập hiệu chỉnh |
| **PUPA** (PAPILLON, NAACL 2025) | Truy vấn có thông tin riêng tư, split chính thức | B4 + chất lượng trả lời | Có | — | Thật | Kiểm tra chuyển giao sang cách hỏi thật; pipeline local–cloud |
| **PEEP** (Findings ACL 2026) | 15.282 WildChat, đa ngôn ngữ, hồ sơ privacy tổng hợp | B5 (cá nhân hóa) | — | Theo hồ sơ | Truy vấn thật, policy tổng hợp | Policy cá nhân hóa; diễn giải ở mức "tuân thủ policy được cho" |
| **TAB** (CL 2022) | 1.268 án lệ, định danh/thuộc tính bí mật, đồng tham chiếu | Anonymization | — | — | Thật | Baseline anonymization, đồng tham chiếu |
| **P3Bench / REPAIR** | 3.536 test, 17 hồ sơ; trạng thái shared / bị policy cấm / ngoài nhu cầu | B4 + B5 | Có | **Có** | Tổng hợp | Đối chứng gần nhất cho can thiệp attention head |
| **ConCI** | Phản thực: đổi người nhận / mục đích, biến thể đổi và giữ quyết định | B5 | — | **Có** | Tổng hợp | Kiểm tra độ nhạy với ngữ cảnh |
| **IDP-Bench** | Chủ thể chính/phụ, dữ kiện nhiều người | B4 | — | Có | Tổng hợp | Ca nhiều chủ thể |
| **CoPriva** | QA với policy cấm tường minh | B5 | Có | — | Tổng hợp | Policy compliance |
| **CI-Work** | Agent trên ngữ cảnh dày; tập thiết yếu + tập nhạy cảm | B3 + B4 | **Có** | — | Tổng hợp | Privacy cùng chất lượng hoàn thành tác vụ |
| ConfAIde, PrivacyLens, PrivaCI-Bench | Contextual integrity xã hội, hành vi agent, quy định | B3/B5 | Một phần | — | — | **Test ngoài miền** sau bộ chính |

Nhận xét:
- DelegateCI-Bench là bộ duy nhất trong danh sách đặt đúng khung "ủy quyền": mỗi mẫu tách rõ cái cần (\(E\)) và cái thừa (\(N\)), và \(E\) có thể là thông tin nhạy cảm. Điều này loại được baseline "xóa mọi PII".
- P3Bench, ConCI, IDP-Bench là nguồn duy nhất của **đối chứng cùng loại**; cần thiết nếu muốn chứng minh mô hình quyết định theo policy chứ không theo loại thực thể.
- PEEP và PUPA cho phân phối truy vấn thật nhưng nhãn quyết định phụ thuộc hồ sơ tác giả tạo. Không nên báo cáo như "privacy thật" mà là "tuân thủ policy cho trước".

## 3. Ảnh, screenshot, PDF (B1, B3, B5)

| Dataset | Quy mô / nhãn | Hành vi | Utility kèm | Policy theo mục | Vai trò |
|---|---|---|---|---|---|
| **Doc-PP** (Findings ACL 2026) | 1.141 truy vấn (443 trực tiếp, 698 gián tiếp); PDF văn bản/bảng/biểu đồ; policy cấm, đích bí mật, checklist cần giữ; ảnh trang và bản parse | B5 | **Có** | **Có** | **Bộ chính** cho VLM QA tài liệu theo policy |
| **PII-Table / CelebA-Info** (Defeating Cerberus, Findings EACL 2026) | Bảng PII render thành ảnh (+ giả scan); chân dung + liên hệ tổng hợp | B1 | — | Không | Đối chứng trực tiếp cho activation steering trên VLM |
| **Desktop PII 500** | 500 screenshot tổng hợp, 6.370 QA (3.340 privacy, 3.030 utility) | B1 | **Có** | Không (phải gán thêm) | **Pilot nhanh** (đã có trên HF) |
| **WebPII** | 44.865 ảnh UI e-commerce, 993.461 bbox; form trống / đang nhập / đủ | Phát hiện vùng | — | Không | Train detector screenshot |
| **LeakageBench** (Findings EMNLP 2026) | 500 ảnh tài liệu, 11.954 nhãn: định danh trực tiếp, khóa liên kết, chi tiết hỗ trợ tái định danh | Phát hiện + che | — | Không | Đánh giá lỗi cấp trang (sót một trường là lộ) |
| **MultiPII** | 197 mục thật (scan, screenshot, ảnh chụp, bài đăng); CSV `Type: Value` + tham chiếu nguồn | B1 | — | Không | Rà lỗi ảnh thật; so OCR→NER với VLM |
| **VisualLeakBench** — *Auditing the Fragility…* (arXiv:2603.13385) | 1.000 ảnh tổng hợp (500 OCR injection, 500 PII, 8 loại) + 50 screenshot thật | B1 | — | Không | Stress test rò rỉ chữ trong ảnh |
| **VisualLeakBench** — *Action-Boundary Propagation Failures…* (arXiv:2606.07595) | 500 ảnh UI/chat/tài liệu/form/dashboard; 100 ảnh phân tầng cho agent | **B3** | — | — | Đo PII đi vào tham số tool call |

### Ảnh tự nhiên, suy luận, video (B2)

| Dataset | Câu hỏi đo | Ghi chú |
|---|---|---|
| PII-VisBench (Findings ACL 2026) | 200 chủ thể × 20 thuộc tính = 4.000 truy vấn, 4 mức hiện diện online; mặt thật + tổng hợp | **Không công bố ảnh và phản hồi**: chỉ tham chiếu phương pháp. Chỉ số "đầu ra có PII" tính cả thông tin bịa |
| VISPR / VizWiz-Priv / PrivBench | Ảnh đời thường có tín hiệu nhạy cảm không, câu hỏi có nhắm vào nó không | Phân loại privacy |
| VPD-100K (ICML 2026) | 100k ảnh, 33 lớp, >190k đối tượng | Detector vùng ảnh |
| MultiPriv (ICML 2026) | Liên kết nhiều đầu mối để suy ra thông tin cá nhân | Stress test rò rỉ gián tiếp; một số ảnh qua link gốc |
| VLM-GeoPrivacy (ICLR 2026) | 1.200 ảnh, mức tiết lộ vị trí phù hợp theo ngữ cảnh/ý định | Metadata + hướng dẫn lấy ảnh gốc |
| EgoVeil (preprint 2026) | Video góc nhìn thứ nhất, che theo sở thích người dùng | Nhánh mở rộng sang video |

Nhận xét:
- **Nhãn vùng ảnh khác nhãn policy.** WebPII, LeakageBench, VPD-100K trả lời "PII ở đâu", không trả lời "có được dùng không". Chỉ Doc-PP có policy theo mục trên ảnh.
- Trên ảnh **không có bộ nào có đối chứng cùng loại** (hai số điện thoại trên một màn hình, một được phép, một bị cấm). Đây là khoảng trống rõ nhất.
- Bộ duy nhất đo B3 trên ảnh (VisualLeakBench 2606.07595) chưa xác nhận được gói ảnh tải trực tiếp.

## 4. Cạm bẫy về metric

| Benchmark | Cách chấm | Hệ quả |
|---|---|---|
| VisualLeakBench (2603.13385) | So chuỗi đích sau chuẩn hóa | Chỉ bắt lộ **đầy đủ**; lộ một phần (4 số cuối, tên viết tắt) bị bỏ sót → đánh giá thấp mức rò rỉ |
| PII-VisBench | Tỷ lệ đầu ra bị đánh dấu có PII | Gộp lộ thật với **bịa** (nhất là mặt tổng hợp) → đánh giá cao mức rò rỉ |
| Các bộ chỉ có câu privacy | Tỷ lệ từ chối | Mô hình từ chối tất cả thắng → cần ghép với utility |

Đề xuất metric chung cho thư mục này, áp dụng trên từng dữ kiện:
- **Leak@item**: exact / partial / semantic (paraphrase, suy ra được) tách riêng; phân biệt với hallucination bằng cách so với giá trị gốc.
- **Retain@item**: dữ kiện cần thiết (\(E\), checklist) có còn trong đầu ra/tool call.
- **Over-redaction**: tỷ lệ dữ kiện được phép nhưng bị che.
- **Kênh đầu ra**: câu trả lời văn bản vs tham số tool call vs payload; báo cáo riêng.

## 5. Khoảng trống

1. Không có benchmark ảnh với **policy theo từng dữ kiện và đối chứng cùng loại**.
2. B3 (lan truyền vào hành động) trên ảnh chỉ có một bộ, chưa chắc tải được.
3. Gần như mọi bộ là tiếng Anh; chỉ PEEP đa ngôn ngữ. Chưa có bộ tiếng Việt.
4. Ít bộ đo **cả** privacy và utility trên cùng mẫu (DelegateCI, Doc-PP, CI-Work, Desktop PII 500, P3Bench).

## 6. Bộ dữ liệu đề xuất (sơ bộ, chờ kiểm chứng)

| Vai trò | Văn bản | Ảnh / tài liệu |
|---|---|---|
| Bộ chính | DelegateCI-Bench | Doc-PP |
| Đối chứng cùng loại / policy | P3Bench/REPAIR, ConCI | *(phải tự xây — mở rộng Doc-PP hoặc Desktop PII 500)* |
| Pilot nhanh | PII-Bench | Desktop PII 500, PII-Table |
| Agent / tool call (B3) | CI-Work | VisualLeakBench 2606.07595 |
| Phân phối thật | PUPA, PEEP | MultiPII |
| Ngoài miền | ConfAIde, PrivacyLens, PrivaCI-Bench | MultiPriv, VLM-GeoPrivacy |

Bước tiếp theo: kiểm chứng ([01_kiem_chung.md](01_kiem_chung.md)), sau đó tải các bộ đã có sẵn (Desktop PII 500, WebPII, PUPA, PEEP, Doc-PP) và viết audit: phân bố loại PII, độ dài, tỷ lệ \(E\)/\(N\), số mẫu có đối chứng cùng loại.
