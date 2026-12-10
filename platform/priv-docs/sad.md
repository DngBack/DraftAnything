```{=latex}
\begin{titlepage}
\thispagestyle{empty}
\vspace*{3.2cm}
{\sffamily\color{sadgrey}\large TÀI LIỆU KIẾN TRÚC PHẦN MỀM (SAD)\par}
\vspace{0.6cm}
{\sffamily\bfseries\color{sadblue}\fontsize{30}{36}\selectfont AI Agent Platform\par}
\vspace{0.4cm}
{\sffamily\Large Kiến trúc tham chiếu cho nền tảng agent tự host,\\ dữ liệu sẵn sàng cho AI và tích hợp\par}
\vspace{1.4cm}
\begin{tabular}{@{}ll@{}}
\textbf{Phiên bản} & 0.2 (theo sơ đồ kiến trúc v2)\\
\textbf{Ngày} & 28/11/2026\\
\textbf{Đơn vị soạn} & VTS\\
\textbf{Trạng thái} & Dự thảo nội bộ, chưa phát hành\\
\end{tabular}
\vfill
{\small\color{sadgrey} Tài liệu mô tả kiến trúc tổng quát của nền tảng. Cấu hình phần cứng, phạm vi dữ liệu và chính sách phân loại của từng ứng dụng được mô tả trong tài liệu triển khai riêng của ứng dụng đó.\par}
\end{titlepage}
\setcounter{page}{2}
\section*{Lịch sử phiên bản}
\begin{tabular}{@{}p{1.6cm}p{2.4cm}p{11cm}@{}}
\toprule
\textbf{Phiên bản} & \textbf{Ngày} & \textbf{Nội dung}\\
\midrule
0.1 & -- & Sơ đồ kiến trúc v1 (chỉ có hình, chưa có tài liệu đi kèm).\\
0.2 & 28/11/2026 & Bản SAD đầu tiên, theo sơ đồ v2: thêm Retrieval Service, các kho AI-ready, ETL hai làn, Skill Service, Delivery \& Supply Chain, ranh giới tin cậy; tổng quát hoá khỏi ứng dụng cụ thể.\\
\bottomrule
\end{tabular}
\vspace{0.6cm}
\tableofcontents
\newpage
```

# Giới thiệu

## Mục đích

Tài liệu này mô tả kiến trúc phần mềm của **AI Agent Platform**: một nền tảng tự host để xây và vận hành các trợ lý, workflow và agent trên dữ liệu nội bộ của một tổ chức. Tài liệu giải thích từng thành phần trong sơ đồ kiến trúc v2, các luồng chạy chính, các hợp đồng dữ liệu và giao diện, mô hình bảo mật, cách đóng gói và triển khai, cùng các quyết định kiến trúc và căn cứ của chúng. Mỗi lựa chọn công nghệ có trích dẫn tới tài liệu gốc hoặc nguồn công khai; danh mục ở cuối tài liệu.

Luận điểm trung tâm của kiến trúc: **tổ chức giữ các kho dữ liệu sẵn sàng cho AI, còn nền tảng agent chỉ điều phối và gọi qua hai hợp đồng mỏng**. Đến cuối năm 2026 chưa có định dạng kho nào được mọi nền tảng agent chấp nhận, nhưng hai hợp đồng truy xuất đã hội tụ: HTTP `POST /retrieval` theo khuôn External Knowledge API của Dify, và tool MCP trên Streamable HTTP theo đặc tả MCP 2026-07-28 [[dify-ek,mcp-chg]]. Kiến trúc đóng băng hai hợp đồng này thay vì đóng băng sản phẩm.

## Phạm vi

Tài liệu bao gồm:

- kiến trúc logic của nền tảng: các khối chức năng, trách nhiệm, giao diện và luồng dữ liệu;
- các hợp đồng dữ liệu chuẩn: bản ghi chuẩn, lược đồ chunk, API truy xuất, tool MCP, token của lần chạy;
- mô hình phân quyền và ranh giới tin cậy;
- quan điểm triển khai theo **vai trò nút** (GPU, dữ liệu, ứng dụng, vận hành, điểm truy cập) và lộ trình mở rộng;
- ràng buộc pháp lý Việt Nam ảnh hưởng tới kiến trúc.

Tài liệu **không** bao gồm số lượng và cấu hình máy chủ, danh sách nguồn dữ liệu cụ thể, chính sách phân loại cụ thể hay các skill nghiệp vụ của một ứng dụng nào. Những thông tin đó thuộc tài liệu triển khai của từng ứng dụng chạy trên nền tảng. Một ứng dụng quản lý văn bản hành chính được dùng làm ví dụ minh hoạ ở một số chỗ, vì đó là dạng dữ liệu khó nhất về phân quyền mà nền tảng phải phục vụ.

## Đối tượng đọc

Kiến trúc sư giải pháp và trưởng nhóm kỹ thuật xây dựng hoặc đánh giá nền tảng; kỹ sư dữ liệu phụ trách ETL; kỹ sư hạ tầng và vận hành; bộ phận an toàn thông tin và pháp chế cần đối chiếu kiến trúc với yêu cầu tuân thủ.

## Thuật ngữ và viết tắt

| Thuật ngữ | Giải thích |
|:-----------------|:--------------------------------------------------------------------------------|
| ACL | Access Control List: danh sách chủ thể được hoặc bị cấm truy cập một tài nguyên. |
| `acl_version` | Số phiên bản tăng dần của ACL một văn bản; dùng để phát hiện bản sao quyền đã cũ. |
| Agent platform | Lớp điều phối workflow và agent (Dify, Langflow). Trong kiến trúc này nó không được tin về phân quyền. |
| AI-ready store | Kho trung gian chứa dữ liệu đã chuẩn hoá cho AI: metadata, kết quả parsing, chunk, chỉ mục, đồ thị. |
| CDC | Change Data Capture: bắt thay đổi từ log của CSDL nguồn. |
| Chunk | Đoạn văn bản cắt từ tài liệu đã parse, đơn vị để lập chỉ mục và truy xuất. |
| DoclingDocument | Lược đồ JSON mở của Docling cho kết quả parsing có cấu trúc. |
| HITL | Human-in-the-loop: bước con người duyệt trước khi một đề xuất của AI có hiệu lực. |
| KIE | Key Information Extraction: trích xuất trường thông tin có cấu trúc từ văn bản. |
| MCP | Model Context Protocol: giao thức để agent gọi tool và tài nguyên. |
| PDP / PEP | Policy Decision Point / Policy Enforcement Point: nơi ra quyết định quyền / nơi thực thi quyết định đó. |
| Principal | Chủ thể quyền, có không gian tên: `u:<id>` (người), `unit:<id>` (đơn vị), `role:<id>` (vai trò). |
| Run token | Token ngắn hạn của một lần chạy, do Runtime API cấp, mang danh tính người dùng và agent. |
| Source system | Hệ thống nghiệp vụ là nguồn sự thật của dữ liệu và quyền (system of record). |
| Tombstone | Bản ghi đánh dấu xoá, lan truyền việc thu hồi tới mọi kho dẫn xuất. |

## Độ tin cậy của căn cứ

Các hợp đồng của Dify, Langflow, MCP, A2A và phần authorization của MCP được đọc từ trang gốc. Phần lớn số phiên bản và ngày phát hành của các dự án hạ tầng lấy từ ghi chú phát hành và tin tức công khai, truy cập ngày 28/11/2026. Số liệu benchmark tiếng Việt đều nhỏ hoặc tự báo cáo. Số điều khoản pháp luật lấy từ nguồn thứ cấp, chưa đối chiếu với Công báo. Các điểm này cần kiểm lại trước khi tài liệu được dùng làm hồ sơ chính thức; mục 12 liệt kê các PoC còn treo.

# Bối cảnh, mục tiêu chất lượng và ràng buộc

## Bối cảnh kỹ thuật

Các nền tảng agent phổ biến (Dify, Langflow, RAGFlow, các bộ sản phẩm agent của các hãng đám mây) nhận tri thức qua ba cửa: kho tri thức dựng sẵn (nền tảng tự parse, chunk, embed và giữ dữ liệu theo lược đồ riêng), retriever hoặc vector DB bên ngoài gọi qua HTTP, và MCP server có tool truy xuất. Chỉ qua hai cửa sau tổ chức mới giữ được chunk, embedding và nhãn quyền; nền tảng chỉ nhận lại đoạn văn bản kèm điểm và metadata [[dify-ek,lf-bundles,ragflow]]. MCP là cửa duy nhất có mặt ở mọi nền tảng: Dify, Langflow, Responses API của OpenAI, MCP connector của Claude, Gemini Enterprise, AgentCore Gateway của AWS, connector của Microsoft 365 Copilot, LangSmith và Snowflake [[dify-mcp,lf-mcpc,openai-mcp,claude-mcp,gemini-mcp,agentcore-mcp,copilot-conn,langsmith-mcp,snow-mcp]].

Phát hiện có hệ quả lớn nhất là **không nền tảng tự host nào cắt quyền theo từng người dùng ở lớp knowledge**. Quyền trong Dify gắn với knowledge base và API key, và request `/retrieval` không có trường người dùng [[dify-ek,dify-rel]]. Langflow cô lập theo knowledge base; vai trò và audit ở mức nền tảng chứ không ở mức văn bản [[lf-kb,lf-rel]]. Ngay AWS cũng viết rằng "ACL awareness is not authorization" và ứng dụng phải tự truyền danh tính đã kiểm [[bedrock-acl,aws-blog-acl]]. Open WebUI là ví dụ về hậu quả khi để nền tảng tự lo: CVE-2026-44560 ghi nhận các đường mã RAG truy vấn vector store mà không kiểm quyền [[cve-owui]]. Vì vậy kiến trúc đặt việc thực thi quyền ở dịch vụ sở hữu chỉ mục.

## Mục tiêu chất lượng

| # | Thuộc tính | Mục tiêu | Cơ chế chính trong kiến trúc |
|:----|:--------------|:-------------------------------------------------|:-----------------------------------------------------|
| Q1 | Bảo mật, phân quyền | Cùng câu hỏi, khác người dùng thì kết quả khác đúng theo phạm vi; thu hồi quyền có hiệu lực trước khi chỉ mục kịp đồng bộ | Ranh giới tin cậy; ACL pre-filter cộng late-binding check; fail closed |
| Q2 | Khả năng thay thế | Đổi nền tảng agent, model embedding hay engine tìm kiếm mà không parse lại và không đổi hợp đồng với ứng dụng | Hai hợp đồng truy xuất; chỉ mục và đồ thị là phép chiếu dựng lại được |
| Q3 | Truy vết, giải trình | Mỗi câu trả lời truy được về người hỏi, agent, tool, văn bản đã dùng và quyết định quyền | Audit Writer tại MCP Tool Layer; `trace_id` nối sang trace |
| Q4 | Vận hành trong môi trường kín | Cài đặt, nâng cấp và chạy không cần Internet | Registry nội bộ theo digest; mirror, quét, ký trước khi chuyển |
| Q5 | Chất lượng tiếng Việt | Truy xuất từ khoá và ngữ nghĩa tốt trên văn bản tiếng Việt | Tách từ trong ETL; BM25 + dense + sparse; đo trên bộ thử nội bộ |
| Q6 | Mở rộng | Từ một site nhỏ lên cụm nhiều nút GPU mà không đổi kiến trúc logic | Vai trò nút; Compose sang Kubernetes + KServe + llm-d |
| Q7 | Tuân thủ | Đáp ứng khung pháp lý Việt Nam về bí mật nhà nước, AI, an ninh mạng và dữ liệu cá nhân | Classification Gate; HITL; audit; model tự host |

: Mục tiêu chất lượng

## Ràng buộc kỹ thuật

- Triển khai on-premise, trong mạng nội bộ; môi trường production không gọi API model bên ngoài.
- Ưu tiên phần mềm mã nguồn mở có giấy phép cho phép tự host.
- Mọi giao diện giữa các khối dùng giao thức mở: OIDC/OAuth 2.1, REST + SSE, MCP, API tương thích OpenAI.
- Model dùng chung giữa nhiều ứng dụng nên mỗi lần gọi model phải có lý do; ETL không được thiết kế theo kiểu gọi LLM cho từng chunk.

## Ràng buộc pháp lý (bối cảnh Việt Nam)

Khung pháp lý đã đổi gần hết trong giai đoạn 12/2025 đến 9/2026. Bảng dưới tóm tắt những văn bản định hình kiến trúc; Phụ lục A ánh xạ từng ràng buộc sang thành phần.

| Văn bản | Nội dung liên quan | Hệ quả thiết kế |
|:--------------------|:------------------------------------------------|:-------------------------------------------------|
| Luật Bảo vệ bí mật nhà nước 117/2025/QH15 (hiệu lực 1/3/2026) | Điều 5 cấm soạn thảo, lưu giữ tài liệu mật trên thiết bị kết nối mạng (trừ mạng LAN độc lập); cấm lợi dụng AI xâm phạm bí mật nhà nước [[bvbmnn-d5,bvbmnn-vks,bvbmnn-ai]] | Classification Gate đóng khi nghi ngờ; dữ liệu dẫn xuất kế thừa phân loại của nguồn; nội dung mật cần một bản triển khai tách biệt |
| Luật Trí tuệ nhân tạo 134/2025/QH15, NĐ 142/2026, QĐ 33/2026 | Phân loại rủi ro theo hệ thống; thông báo mức trung bình và cao; báo cáo sự cố nghiêm trọng trong 72 giờ; con người giám sát và can thiệp được [[luat-ai,nd142,qd33]] | HITL; phân loại lại khi agent đổi chức năng; quy trình sự cố dựa trên audit và trace |
| Luật An ninh mạng 116/2025/QH15 (hiệu lực 1/7/2026) | Căn cứ phân cấp độ an toàn hệ thống thông tin [[anm-d44,anm-capdo]] | Hồ sơ cấp độ và thẩm định trước vận hành; ranh giới tin cậy được mô tả |
| NĐ 356/2025/NĐ-CP | Bảo vệ dữ liệu cá nhân, có quy định cho bối cảnh AI [[nd356]] | Chỉ mục và log được phân quyền; che dữ liệu cá nhân theo người xem |
| QĐ 2847/QĐ-BKHCN; CV 2766/BKHCN-TTCNTT; QĐ 1671/QĐ-TTg | Tiêu chí nền tảng AI công vụ: an toàn, kiểm soát, lưu vết, AI chỉ hỗ trợ; cấm đưa tài liệu mật lên AI công cộng; mục tiêu cán bộ dùng AI hằng tuần [[qd2847,cv2766,qd1671]] | Danh tính trên mọi lời gọi; audit không sửa được; model trong nước hoặc tự host; Usage Metrics |
| NĐ 278/2025 | Chia sẻ dữ liệu liên cơ quan qua nền tảng chia sẻ, điều phối dữ liệu và Agent Node [[nd278]] | Tool đọc, ghi dữ liệu cơ quan khác phải bọc các kênh này (nguồn "Other Systems") |

: Ràng buộc pháp lý định hình kiến trúc

# Nguyên tắc kiến trúc

**P1. Tổ chức giữ dữ liệu, nền tảng chỉ gọi.** Bản ghi chuẩn, kết quả parsing, chunk, chỉ mục và đồ thị thuộc về tổ chức và nằm ngoài nền tảng agent. Nền tảng truy cập chúng qua `POST /retrieval` hoặc tool MCP, không qua kho tri thức dựng sẵn của nó.

**P2. Quyền được thực thi trong ranh giới tin cậy.** Chỉ Retrieval Service và MCP Tool Layer được quyết định ai thấy gì. Nền tảng agent và LLM không được tin về phân quyền.

**P3. Danh tính đến từ token đã kiểm.** Người dùng được xác định từ run token có chữ ký, kiểm `iss`, `aud`, `exp`, `scope_version`; không bao giờ từ tham số do LLM sinh ra hay từ giao diện knowledge của nền tảng [[mcp-auth,aims]].

**P4. Đóng khi nghi ngờ.** Thiếu nhãn phân loại thì coi là bị cấm; lỗi ở bước phân giải chủ thể, lọc hay kiểm muộn thì từ chối; ACL nhắc tới nhóm chưa biết thì không khớp ai [[glean-sdk]].

**P5. Nguồn sự thật ở hệ thống nguồn; mọi kho dẫn xuất dựng lại được.** Chỉ mục vector và đồ thị là phép chiếu, có thể xoá và dựng lại từ kho chuẩn và kho parse. Mỗi phép chiếu ghi đủ phả hệ (`doc_id`, phiên bản, `content_sha256`, phiên bản parser, chunker, model).

**P6. AI đề xuất, con người quyết định.** Agent không ghi trực tiếp vào hệ thống nguồn. Mọi thay đổi có hiệu lực pháp lý hay nghiệp vụ đi qua bước duyệt của người có thẩm quyền, thực hiện trên hệ thống nguồn.

**P7. Đóng băng hợp đồng, không đóng băng sản phẩm.** Năm 2026 nhiều dự án hạ tầng đổi tên, đổi chủ hoặc gộp lại chỉ trong vài tháng [[aaif-router,gaie]]. Ứng dụng phụ thuộc vào hợp đồng (REST + SSE, MCP, `/retrieval`, API tương thích OpenAI), không vào một phiên bản sản phẩm.

**P8. Phát hành có cổng.** Định nghĩa flow, prompt, phiên bản model và image đều là artefact có phiên bản, qua cổng đánh giá và red-team trước khi lên production.

# Tổng quan kiến trúc

Hình \ref{fig:full} là sơ đồ kiến trúc v2. Sơ đồ đọc theo ba hướng.

- **Hàng ngang phía trên, trái sang phải: đường yêu cầu.** Người dùng đăng nhập qua Identity (SSO), dùng một Application; yêu cầu đi qua API Gateway & Runtime API, tới AI Agent Platform; nền tảng gọi Skill Service, MCP Tool Layer hoặc Retrieval Service; hai dịch vụ sau đọc AI-ready Stores.
- **Phải sang trái: đường nạp dữ liệu.** Data Sources phát thay đổi; Ingestion / ETL Pipeline xử lý theo hai làn (nội dung và quyền) rồi ghi vào AI-ready Stores.
- **Các dải ngang phía dưới: năng lực dùng chung.** Model Gateway phục vụ mọi lời gọi model; Delivery & Supply Chain đưa artefact lên các môi trường; Observability & Audit thu trace, log, audit và số liệu sử dụng; Infrastructure mô tả vai trò nút.

Khung đỏ nét đứt là **ranh giới tin cậy**: MCP Tool Layer, Retrieval Service và AI-ready Stores nằm trong; mọi quyết định quyền xảy ra trong khung này.

<<fullfig>>

<<crop 20 590 535 853 0.55 legend | Chú giải sơ đồ: kiểu đường, màu và ký hiệu.>>

| Kiểu đường | Ý nghĩa |
|:---------------------------------|:---------------------------------------------------------------------------|
| Xám liền, mũi tên | Lời gọi lúc chạy trên đường yêu cầu (trái sang phải) |
| Xanh dương | Làn nội dung của ETL (phải sang trái): parse, chunk, embed, upsert |
| Xanh ngọc | Làn quyền của ETL: cấp quyền, thu hồi, đổi nhãn; chạy nhanh hơn làn nội dung |
| Xám nét đứt | Tin cậy và kiểm soát: JWKS, `authorize()`, đề xuất quay về hệ thống nguồn |
| Chấm | Telemetry: trace và log OpenTelemetry |
| Nét đứt màu phát hành | Delivery: triển khai artefact, dataset đánh giá |
| Khung đỏ nét đứt | Ranh giới tin cậy |
| Hộp nền trắng nét đứt | Năng lực ở giai đoạn sau (phase 2+) |

: Chú giải các kiểu đường trong sơ đồ

# Mô tả thành phần

Mỗi mục dưới đây gồm: trách nhiệm, các thành phần con trong sơ đồ, giao diện vào ra, công nghệ tham chiếu và căn cứ.

## Identity (SSO)

<<crop 20 85 540 580 0.80 access | Identity (SSO), Applications và API Gateway & Runtime API.>>

**Trách nhiệm.** Xác thực người dùng một lần cho mọi ứng dụng bằng OIDC; phát hành ID token và access token (JWT); công bố khoá công khai qua JWKS để các dịch vụ trong ranh giới tin cậy tự kiểm chữ ký run token mà không gọi lại IdP.

**Giao diện.** `login (OIDC)` từ Applications; `JWKS (public key)` tới MCP Tool Layer và Retrieval Service (đường nét đứt phía trên sơ đồ). Thư mục người dùng, đơn vị và vai trò của tổ chức được ETL đồng bộ từ nguồn "Directory" để phân giải chủ thể.

**Ghi chú thiết kế.** Cơ chế SSO doanh nghiệp mới của MCP (Enterprise-Managed Authorization dựa trên ID-JAG) chưa nên dùng: nền của nó vẫn là Internet-Draft và lúc ra mắt chỉ một IdP hỗ trợ [[idjag]]. Đường thận trọng là OAuth 2.1 với client đăng ký trước và resource indicator (RFC 8707) như đặc tả MCP yêu cầu [[mcp-auth]].

## Applications

**Trách nhiệm.** Giao diện và kênh gọi của người dùng cuối hoặc hệ thống khác. Nền tảng không giả định một ứng dụng cụ thể; mỗi ứng dụng là một bên thuê với chính sách phân loại, nguồn dữ liệu và skill riêng.

| Thành phần con | Vai trò |
|:------------------------|:---------------------------------------------------------------------------|
| AI Assistant Apps | Mỗi ứng dụng một trợ lý (chat, rà soát, soạn thảo); gọi Runtime API qua REST + SSE, nhận kết quả và gửi phê duyệt |
| Business Apps | Ứng dụng nghiệp vụ nhúng chức năng AI (ví dụ nút "tóm tắt", "gợi ý phân luồng") |
| API Clients | Hệ thống khác gọi workflow như một API có xác thực |
| External Agents (phase 2+) | Agent của cơ quan hoặc nền tảng khác gọi vào qua MCP hoặc A2A, đi qua facade ở API Gateway |

**Giao diện.** REST + SSE tới API Gateway, mang phiên người dùng; nhận kết quả, trích dẫn và yêu cầu phê duyệt. Giao thức giao diện sinh động (AG-UI, A2UI 1.0, MCP Apps) chưa thuộc tổ chức chuẩn hoá chính thức nào và không mang danh tính, nên chưa cần [[a2ui,tw-agui]].

## API Gateway & Runtime API

**Trách nhiệm.** Cửa vào duy nhất từ ứng dụng tới nền tảng. Giữ phiên người dùng, đổi phiên lấy **run token** ngắn hạn cho từng lần chạy, giữ trạng thái lần chạy (kể cả lúc chờ người duyệt), giới hạn tần suất, và sau này phơi facade MCP/A2A cho agent bên ngoài.

| Thành phần con | Vai trò |
|:------------------------|:---------------------------------------------------------------------------|
| Session Auth | Kiểm token OIDC của ứng dụng; gắn người dùng vào yêu cầu |
| Run Token | Cấp JWT ngắn hạn có `sub` (người dùng), `act`/agent, `aud` (MCP Tool Layer, Retrieval Service), `scope_version`; xem mục 7.6 |
| Run State & HITL Wait | Lưu trạng thái lần chạy; dừng ở bước cần duyệt và tiếp tục khi người dùng phê duyệt; giữ trạng thái cho việc chạy dài |
| Rate Limit | Hạn mức theo người dùng, ứng dụng và model; bảo vệ GPU dùng chung |
| MCP / A2A Facade (phase 2+) | Phơi flow như MCP server hoặc A2A agent qua gateway có kiểm OAuth |

**Giao diện.** Vào: REST + SSE từ Applications. Ra: `run request` kèm `run token` tới AI Agent Platform. Run token là cơ chế duy nhất mang danh tính xuống các tầng dưới.

**Căn cứ.** Đặc tả MCP 2026-07-28 yêu cầu MCP server là OAuth 2.1 resource server, chỉ nhận token cấp đúng cho nó và không chuyển tiếp token khác [[mcp-auth]]. Bản nháp AIMS của IETF coi API key tĩnh là phản mẫu cho danh tính agent và cấm LLM tiếp cận thông tin xác thực [[aims]]. Vì thế run token có `aud` hẹp, thời hạn ngắn, và do runtime chèn vào header chứ không đặt trong ngữ cảnh của LLM. A2A 1.0 (3/2026, thuộc Linux Foundation) là chuẩn cho agent với agent; facade A2A chỉ cần khi agent bên ngoài gọi vào [[a2a,lf-a2a-press,aaif]].

## AI Agent Platform

<<crop 590 240 920 860 0.62 platform | AI Agent Platform và Skill Service.>>

**Trách nhiệm.** Lớp điều phối: chạy workflow và agent, gọi model qua Model Gateway, gọi tool qua MCP, gọi retriever qua `/retrieval`, dừng ở bước duyệt. Lớp này **không được tin về phân quyền** và không giữ dữ liệu nghiệp vụ lâu dài. Công nghệ tham chiếu là Dify; Langflow là phương án thay thế.

| Thành phần con | Vai trò |
|:------------------------|:---------------------------------------------------------------------------|
| Workflows & Agents | Workflow tất định và agent có tool; tắt node chạy code và node HTTP thô ở production |
| MCP Client | Gọi MCP Tool Layer; run token đi trong header |
| External Knowledge | Gọi `POST /retrieval` cho các bộ sưu tập có quyền đồng nhất (văn bản quy phạm công khai, mẫu, thuật ngữ) |
| Human-in-the-loop Approval | AI đề xuất, con người quyết định; đề xuất được thực hiện trên hệ thống nguồn |
| App & Prompt Versions | Flow là artefact có phiên bản: Dify `.ifpkg` hoặc DSL, Langflow flow JSON |

**Tại sao tri thức đi qua External Knowledge và MCP.** Với External Knowledge, Dify không embed, không chunk và không lưu gì; request gồm `knowledge_id`, `query`, `retrieval_setting` và tùy chọn `metadata_condition`, response là `records[]` với `content`, `score`, `title`, `metadata` [[dify-ek]]. Request này **không có trường người dùng**, nên chỉ dùng cho bộ sưu tập có quyền đồng nhất, mỗi lớp quyền một knowledge base và một API key. Dữ liệu có ACL theo từng người đi qua MCP tool, nơi run token được kiểm. Không thể giao cho Dify một chỉ mục có sẵn bằng cách trỏ `VECTOR_STORE` vào đó, vì Dify ghi collection theo lược đồ riêng [[dify-env]]. Langflow đọc được chỉ mục có sẵn qua component vector store, nhưng cũng không cắt quyền theo người [[lf-bundles,lf-kb]]. Langflow chuyển tiếp được header `Authorization` sang MCP server phía sau, điều cần cho việc truyền run token [[lf-mcpc]].

**Đóng gói.** Dify 1.18 đưa ra gói `.ifpkg`; từ 1.19 mọi lần xuất dùng định dạng gói v2, có CLI `difyctl`, và quy trình lùi phiên bản dựa trên các bản đã publish [[dify-rel,dify-cli,dify-ver]]. Langflow 1.9 có bộ Flow DevOps (`lfx`, `environments.yaml`, push và pull flow), và chart `langflow-runtime` chạy flow không giao diện với hệ thống file chỉ đọc [[lf-19,lf-k8s]]. Artefact không mang secret, endpoint model hay nội dung tri thức; các thứ đó nằm ở cấu hình môi trường (mục 9.2). LangGraph Agent Server tự host được nhưng cần license key kiểm lúc khởi động, nên kém phù hợp khi ưu tiên mã nguồn mở [[langsmith-sa]].

## Skill Service

**Trách nhiệm.** Gói năng lực nghiệp vụ dùng lại được giữa các flow: các bước tất định (luật, biểu thức chính quy, đối chiếu sổ) kết hợp lời gọi model nhỏ. Tách khỏi nền tảng agent để kiểm thử, phiên bản hoá và tái dùng độc lập, và để logic nghiệp vụ không bị khoá vào một nền tảng.

| Thành phần con | Vai trò |
|:------------------------|:---------------------------------------------------------------------------|
| KIE & Classify | Trích trường có cấu trúc và phân loại văn bản bằng model KIE nhỏ |
| Routing Rules | Gợi ý phân luồng, giao việc theo luật nghiệp vụ của ứng dụng |
| Format Check | Kiểm thể thức theo quy định của từng miền (per domain) |
| Drafting | Soạn dự thảo theo mẫu |
| Task Extraction | Trích nhiệm vụ, hạn xử lý, đơn vị chủ trì từ văn bản |
| Citation Check | Đối chiếu trích dẫn trong câu trả lời với văn bản nguồn đã truy xuất |

**Giao diện.** Vào: `skill call · run token` từ nền tảng. Ra: `chat · KIE` tới Model Gateway. Mỗi ứng dụng mang một bộ skill riêng (domain skill pack); nền tảng chỉ cung cấp khung chạy, phiên bản và telemetry.

## MCP Tool Layer

<<crop 975 225 1255 880 0.50 mcp | MCP Tool Layer và Retrieval Service trong ranh giới tin cậy.>>

**Trách nhiệm.** Điểm thực thi chính sách (PEP) duy nhất giữa nền tảng agent và dữ liệu; MCP server trên Streamable HTTP theo đặc tả 2026-07-28. Mọi tool đọc dữ liệu nghiệp vụ đều đi qua đây, và đây là nơi ghi bản audit có thẩm quyền.

| Thành phần con | Vai trò |
|:------------------------|:---------------------------------------------------------------------------|
| Token Validation | Kiểm chữ ký run token qua JWKS; kiểm `aud`, `iss`, `exp`, `scope_version`; thiếu scope trả 403 `insufficient_scope` |
| Metric / SQL Tools | Truy vấn số liệu qua Semantic Layer bằng metric đã định nghĩa, không cho agent viết SQL tự do |
| Principal Resolver | Bung người dùng thành tập chủ thể (`u:`, `unit:`, `role:`) và mức phân loại được phép, ở phía máy chủ |
| Document Tools (search · fetch) | Tìm và đọc văn bản; gọi Retrieval Service với truy vấn và tập chủ thể |
| Graph Tools | Tool có tham số trên đồ thị tất định (văn bản liên quan, lịch sử xử lý, căn cứ); tự chèn bộ lọc chủ thể |
| Late-binding Check | Gọi `authorize(user, doc_ids, acl_version)` của hệ thống nguồn trước khi trả kết quả; lệch thì loại và yêu cầu đồng bộ lại |
| Audit Writer | Ghi người dùng, agent, tool, `doc_id` đã trả và đã loại, quyết định, thời điểm, `trace_id` |

**Căn cứ.** MCP 2026-07-28 bỏ phiên ở mức giao thức và bước `initialize`, nên server chạy được sau bộ cân bằng tải thông thường; transport HTTP+SSE cũ bị deprecated với thời hạn tối thiểu 12 tháng [[mcp-chg]]. Server phải công bố Protected Resource Metadata (RFC 9728), kiểm audience và không chuyển tiếp token [[mcp-auth]]. Vì không chuyển tiếp token, MCP Tool Layer gọi hệ thống nguồn bằng token exchange (RFC 8693) hoặc bằng lời gọi `authorize` có xác thực dịch vụ. Do một số client của nền tảng còn theo bản giao thức cũ (Dify ghi "2025-03-26" khi thêm MCP hai chiều), server phải trả lời được cả client cũ trong thời hạn deprecation [[dify-mcp-blog]]. Truy xuất phải phơi dưới dạng **tool**, không dạng MCP resource, vì các client phía nền tảng chỉ dùng tool [[claude-mcp,openai-mcp,lf-mcpc]].

**Mở rộng.** Khi có từ hai MCP server trở lên, agentgateway (dự án của Agentic AI Foundation, hiểu MCP và A2A) có thể nhận phần kiểm token, định tuyến, giới hạn tần suất và telemetry; tool nghiệp vụ và chính sách vẫn là mã riêng [[agentgw]]. Tool sinh tự động từ OpenAPI phải được rà mô tả để chống tool poisoning [[owasp-mcp,csa-mcp]].

## Retrieval Service

**Trách nhiệm.** Một retriever duy nhất phơi hai hợp đồng: `POST /retrieval` cho bộ sưu tập có quyền đồng nhất, và năng lực tìm kiếm cho Document Tools của MCP Tool Layer. Retrieval Service sở hữu logic truy vấn, bộ lọc quyền, hợp nhất, rerank và trích dẫn, nên đổi engine tìm kiếm không ảnh hưởng tới nền tảng hay ứng dụng.

| Thành phần con | Vai trò |
|:------------------------|:---------------------------------------------------------------------------|
| POST /retrieval (shared corpora) | Hợp đồng External Knowledge của Dify; kiểm API key (Dify không tự kiểm) |
| Hybrid Query | BM25 trên văn bản đã tách từ tiếng Việt, dense k-NN và neural sparse trong một truy vấn |
| ACL Pre-filter | Bộ lọc chủ thể và phân loại áp bên trong từng truy vấn con, trước khi hợp nhất |
| Fusion & Rerank | Hợp nhất kết quả các vế rồi rerank; reranker chỉ thấy văn bản đã qua lọc |
| Citations | Trả trích dẫn có `doc_id`, phiên bản, trang và vị trí |

**Giao diện.** Vào: `query + principals` từ MCP Tool Layer; `POST /retrieval · API key` từ nền tảng. Ra: `filtered query` tới Hybrid Index và Graph Store; `embed query · rerank` tới Model Gateway.

**Căn cứ.** Lọc phải nằm *trong* truy vấn `knn` chứ không lọc sau: OpenSearch tự chọn giữa tìm chính xác trên tập đã lọc và ANN có lọc, bảo đảm trả đủ k kết quả [[os-knn]]. Với bộ lọc rất hẹp (một người chỉ thấy phần nhỏ của kho) đây là chỗ pgvector yếu: iterative scan bị chặn bởi `hnsw.max_scan_tuples` và về bản chất vẫn là lọc sau [[pgvector,filtered-ann]]. Số đếm và thống kê chỉ tính trên tập nhìn thấy được, vì bản thân số đếm làm lộ sự tồn tại của văn bản ẩn. Khoá bộ đệm luôn gắn người dùng và `scope_version`.

## AI-ready Stores

<<crop 1310 240 1630 880 0.50 stores | AI-ready Stores, thuộc sở hữu của tổ chức.>>

**Trách nhiệm.** Các kho trung gian theo chuẩn đầu vào của nền tảng, thuộc sở hữu của tổ chức. Kho chuẩn và kho parse là nguồn để dựng lại mọi thứ khác; chỉ mục và đồ thị là phép chiếu dựng lại được.

| Kho | Công nghệ tham chiếu | Nội dung | Ghi chú |
|:-------------------|:-----------------|:-----------------------------------------|:---------------------------------------|
| Semantic Layer | Cube, dbt, WrenAI | Metric, định nghĩa số liệu, cặp câu hỏi và SQL mẫu | Phục vụ Metric / SQL Tools; agent không viết SQL tự do |
| Canonical Store | PostgreSQL | Metadata, kết quả trích xuất, ACL grant, nhãn phân loại, `acl_version` | Một bản ghi chuẩn cho mỗi phiên bản văn bản (mục 7.1) |
| Parse Store | MinIO (bật versioning) | File gốc, bản dựng, DoclingDocument JSON | Khoá `(doc_id, version, parser_version)` |
| Chunk Store | PostgreSQL + snapshot Parquet | Chunk kèm phả hệ `(doc_id, version, hash)` | Snapshot để dựng lại chỉ mục mà không parse lại |
| Hybrid Index | OpenSearch | BM25 (tiếng Việt đã tách từ), dense, sparse; trường ACL trên mọi chunk | Collection theo phiên bản model, đặt sau alias |
| Graph Store | Apache AGE (extension PostgreSQL) | Đồ thị tất định từ quan hệ ở nguồn | GraphRAG do LLM trích để sau, chỉ trên bộ sưu tập giới hạn |

: Các kho AI-ready

**Kết quả parsing.** Chưa có lược đồ parsing nào được một tổ chức chuẩn hoá phê chuẩn; DocLang (LF AI & Data, 6/2026) mới là nhóm công tác, chưa có phiên bản [[doclang]]. DoclingDocument là lược đồ mở giàu nhất: các danh sách `texts`, `tables`, `pictures`, `key_value_items`, cây `body` giữ thứ tự đọc, `furniture` cho header và footer, bounding box và nguồn gốc từng phần tử [[docling-doc]]. Kiến trúc lưu DoclingDocument JSON không mất mát làm bản gốc, sinh Markdown cho LLM và bảng chunk phẳng cho chỉ mục. Danh sách element phẳng của Unstructured là định dạng de facto còn lại, ánh xạ được nếu cần [[unstructured]]. Khi DocLang ổn định thì thêm một bước xuất, không đổi kho.

**Lakehouse.** Iceberg 1.11 đủ đặc tả v3 và OpenLineage 1.53 có facet lineage tường minh, nhưng Iceberg v3 chưa có kiểu vector; định dạng mở nhắm vào embedding là Lance [[iceberg,openlineage,lance]]. Kiến trúc giữ PostgreSQL làm kho chuẩn, xuất snapshot Parquet, dùng `runId` của OpenLineage làm `pipeline_run_id`, và chỉ chuyển sang Iceberg khi lõi platform phải phục vụ nhiều nguồn hoặc nhiều engine.

**Chọn engine chỉ mục.** Cuối 2026 engine nghiêm túc nào cũng có ANN nhận biết bộ lọc, nên khác biệt nằm ở tìm từ khoá tiếng Việt, bảo mật mức văn bản và độ nặng vận hành.

| Engine | Từ khoá và sparse | ANN có lọc | Bảo mật mức văn bản | Vận hành |
|:------------------|:---------------------------|:---------------------------|:---------------------------|:-----------|
| OpenSearch 3.x | Lucene BM25, chuỗi analyzer đầy đủ; neural sparse | Lọc trong truy vấn `knn` | Có: DLS trong Security plugin | Trung bình |
| Elasticsearch 9.x | Lucene BM25 | ACORN-1 từ 9.1 | DLS thuộc gói trả phí | Trung bình |
| Qdrant 1.20 | BM25 trên chỉ mục full-text; sparse | HNSW lọc được; ACORN | Không; ứng dụng tự lọc | Nhẹ |
| Milvus 3.0 | BM25; từ điển tùy biến | Có | Không ở mức văn bản | Nặng |
| PostgreSQL + pgvector 0.8 | FTS, không có cấu hình tiếng Việt | Iterative scan, bản chất lọc sau | Có: Row-Level Security | Nhẹ nhất nếu đã có Postgres |

: So sánh engine chỉ mục (nguồn: [[os-2025,os-knn,os-dls,es-acorn,qdrant-120,milvus,pgvector,filtered-ann]])

OpenSearch được chọn vì làm BM25, dense, sparse và hybrid trong một truy vấn với một bộ lọc chung, và có DLS làm lớp thực thi thứ hai bên dưới bộ lọc của ứng dụng [[os-knn,os-dls]]. Việc hybrid search chạy đúng dưới DLS chưa được xác nhận (một chủ đề diễn đàn còn bỏ ngỏ), nên đây là PoC bắt buộc [[os-forum]]. Với kho nhỏ có thể bắt đầu bằng pgvector, vì hợp đồng truy xuất che engine.

**Tiếng Việt.** Plugin `vi_analyzer` do cộng đồng bảo trì, phụ thuộc thư viện native và chưa ghi tương thích với OpenSearch 3.x [[vi-analyzer]]. Kiến trúc tách từ ngay trong ETL, lưu vào trường dùng analyzer `whitespace`, áp cùng bộ tách từ cho câu truy vấn trong Retrieval Service, thêm bản bỏ dấu cho truy vấn không dấu, một trường riêng cho mã định danh có "/" và "-" (ví dụ số ký hiệu văn bản), và chuẩn hoá Unicode NFC ở cả hai phía.

**Model embedding và rerank.** BGE-M3 là mặc định: một lượt chạy cho cả vector dense và sparse; điểm retrieval trên VN-MTEB 39,84, sát multilingual-e5-large-instruct (40,88), trong khi các bản tinh chỉnh tiếng Việt lại thấp hơn [[vnmteb]]. Hơn điểm trên bảng tổng không bảo đảm hơn ở ngôn ngữ ít tài nguyên [[khmer-rag]]. Reranker cơ sở là bge-reranker-v2-m3, như các hệ thống VLSP 2025 về truy xuất pháp luật; Qwen3-Reranker-0.6B có điểm đa ngữ do hãng công bố cao hơn [[vlsp,qwen3-emb]]. Không con số nào đo trên dữ liệu của ứng dụng; mỗi ứng dụng cần bộ thử nội bộ vài trăm cặp câu hỏi và văn bản. Đổi model theo quy trình: ghi song song, backfill, đo recall, rồi chuyển alias [[qdrant-mig]].

**Đồ thị.** Bằng chứng 2025--2026 nhất quán: ở câu hỏi tra dữ kiện, RAG đồ thị chỉ ngang RAG vector làm tốt; nó hơn ở suy luận nhiều bước và tóm tắt cả kho, với chi phí lập chỉ mục cao hơn nhiều khi đồ thị do LLM trích [[graphrag-bench,vec-vs-graph]]. Phần đồ thị có giá trị nhất thường đã nằm trong bảng quan hệ của hệ thống nguồn (ai ban hành, gửi ai, trả lời hay thay thế văn bản nào, bước xử lý nào do ai làm), nên lớp tất định được dựng trước, không cần LLM. Bộ từ vựng ELI của EU là nguồn tên gọi tốt cho quan hệ giữa văn bản quy phạm [[eli]]. Apache AGE 1.7 có row-level security và nằm cùng PostgreSQL với kho chuẩn [[age]]; Neo4j Community thiếu clustering và kiểm soát truy cập theo vai trò theo nguồn thứ cấp [[neo4j-alt]]. GraphRAG do LLM trích chỉ thử trên bộ sưu tập có quyền đồng nhất: một bản tóm tắt cộng đồng sinh từ văn bản có quyền khác nhau không thể hiển thị cho người chỉ được xem một phần (đây là suy luận thiết kế, chưa có nguồn phân tích). LazyGraphRAG không có trong gói mã nguồn mở [[ms-graphrag]].

## Ingestion / ETL Pipeline

<<crop 1640 240 2230 880 0.78 etl | Ingestion / ETL Pipeline hai làn và Data Sources.>>

**Trách nhiệm.** Đưa dữ liệu từ hệ thống nguồn vào các kho AI-ready, giữ cho phép chiếu quyền luôn đủ mới. Pipeline idempotent theo khoá `(doc_id, version, hash)`; mỗi bước chỉ chạy lại khi phiên bản công cụ của bước đó đổi. Phần khó nhất không phải parsing hay embedding mà là làn quyền.

**Làn nội dung (content lane).**

| Bước | Việc | Kho đích | Khoá hoặc quy tắc |
|:-------------------|:-----------------------------------------|:-----------------|:-----------------------------------------|
| Change Capture | Nạp lô, rồi gọi API nguồn định kỳ, rồi CDC hoặc outbox (phase 2+) | Hàng đợi sự kiện | Sự kiện miền; đối soát định kỳ bù sự kiện sót |
| Classification Gate (fail-closed) | Đọc nhãn phân loại; so với chính sách của ứng dụng; thiếu hoặc lạ thì dừng | -- | Không nhãn là từ chối; tài khoản ETL không có quyền đọc dữ liệu bị cấm tại nguồn |
| Dedup (sha256) | Băm file; nhận diện phiên bản | Canonical Store | Cùng file chỉ xử lý một lần; không gộp quyền giữa các văn bản khác nhau |
| Parse / OCR (Docling) | PDF, DOCX, ảnh quét thành DoclingDocument JSON và Markdown | Parse Store | `(doc_id, version, parser_version)` |
| Extract & Validate | KIE theo trường của nguồn; đối chiếu với dòng trong CSDL nguồn | Canonical Store | Lệch thì vào hàng đợi rà soát, không vào chỉ mục |
| Chunk & Segment (vi) | Cắt theo cấu trúc; tách từ tiếng Việt; chuẩn hoá NFC | Chunk Store | `chunk_id` tất định từ văn bản, phiên bản, parser, chunker, thứ tự |
| Embed (BGE-M3) | Vector dense và sparse | Hybrid Index | Collection theo phiên bản model |
| Index & Graph Upsert | Trường BM25, vector, trường ACL; nút và cạnh đồ thị | Hybrid Index, Graph Store | Upsert theo `chunk_id`; đồ thị tất định không dùng LLM |

: Các bước của làn nội dung

**Làn quyền (ACL lane, chạy nhanh).**

- **ACL Sync (acl_version).** Chỉ mang `doc_id`, `acl_version`, danh sách chủ thể và nhãn phân loại; cập nhật trường lọc trong chỉ mục và đồ thị mà không parse hay embed lại; chỉ áp khi `acl_version` đến lớn hơn bản đang lưu; thu hẹp quyền chạy trước nới quyền.
- **Tombstone / Recall.** Thu hồi, xoá hoặc đổi nhãn sang mức bị cấm thì đánh dấu xoá và lan tới mọi kho dẫn xuất: chunk, vector, nút đồ thị, cache, log prompt.
- **Reconcile (periodic).** Job đối soát định kỳ so `(doc_id, acl_version)` giữa nguồn và từng kho, vì CDC hay polling đều có thể sót sự kiện.

**Quality & Lineage (dùng chung).** Ghi cho mỗi lần chạy: độ tin cậy OCR, tỷ lệ trang phải OCR, tỷ lệ dấu thanh hợp lệ, kết quả đối chiếu trường trích xuất; phả hệ theo OpenLineage [[openlineage]].

**Căn cứ.** Mẫu tự host phổ biến là CDC bằng Debezium 3.x đẩy vào bộ điều phối hiểu asset; Airflow 3.2 có asset partitioning, hợp với cách mỗi phiên bản văn bản một partition [[debezium,airflow]]. Không có chuẩn cho việc lập chỉ mục lại khi quyền đổi; thực hành gần chuẩn nhất từ tìm kiếm doanh nghiệp là tách quyền thành một dòng riêng chạy nhanh hơn nội dung. Glean quét thay đổi quyền mỗi 10 phút và quét toàn bộ mỗi 28 ngày; Elastic khuyên đặt lịch đồng bộ quyền riêng [[glean-drive,elastic-dls]]. Chunk theo cấu trúc bằng `HybridChunker` của Docling, gắn đường dẫn tiêu đề qua `contextualize()` [[docling-chunk]]. Contextual retrieval tốn một lời gọi LLM cho mỗi chunk, trái với ràng buộc model dùng chung, nên tiền tố tiêu đề và metadata là mức cơ sở [[chunk-study]]. Với OCR văn bản quét tiếng Việt, bảng xếp hạng công khai (OmniDocBench, SEA-Vision) không thay được phép đo trên bộ mẫu đã gán nhãn của ứng dụng [[omnidoc,seavision]].

## Data Sources

**Trách nhiệm.** Nguồn sự thật của dữ liệu và quyền. Nền tảng chỉ đọc; mọi thay đổi có hiệu lực đi qua bước duyệt của con người trên chính hệ thống nguồn.

| Nhóm | Thành phần | Nội dung |
|:------------------|:------------------------|:---------------------------------------------------------------|
| System of record | Relational DB | Metadata, trạng thái luồng xử lý |
| | Object Storage | File gốc |
| | Workflow & Tasks | Luồng xử lý, giao việc (thường là nơi quyền xem được suy ra) |
| | authorize API (PDP) | Quyết định truy cập theo từng văn bản; dùng cho late-binding check |
| Other inputs | User Uploads | File người dùng tự tải lên; đi qua cùng pipeline và Classification Gate |
| | Directory | Đơn vị, người dùng, vai trò |
| | Other Systems | LGSP, nền tảng chia sẻ dữ liệu, API của cơ quan khác |
| | Reference Data | Văn bản pháp luật công khai, mẫu, thuật ngữ |

**Ghi chú.** Ở nhiều hệ thống nghiệp vụ, quyền xem một bản ghi được suy ra từ luồng giao việc chứ không phải ACL sửa tay, nên nhãn quyền trong ETL là một phép chiếu phải tính lại mỗi khi có giao việc, trả lại hay thu hồi. Nếu sửa được ứng dụng nguồn, bảng outbox phát sự kiện miền (`DocumentPublished`, `AclChanged`, `ClassificationChanged`, `DocumentRevoked`) sạch hơn việc dịch ngược thay đổi mức dòng. Chia sẻ dữ liệu liên cơ quan phải đi qua các kênh theo NĐ 278/2025, không mở API điểm nối điểm [[nd278]].

## Model Gateway

<<crop 295 910 1255 1055 1.0 modelgw | Model Gateway: LiteLLM trước các tiến trình vLLM.>>

**Trách nhiệm.** Một điểm vào cho mọi lời gọi model (nền tảng, Skill Service, Retrieval Service, ETL), với API tương thích OpenAI, bí danh model, hạn mức, khoá theo ứng dụng và telemetry. Ở production chỉ có model tự host.

| Thành phần con | Công nghệ | API |
|:--------------------|:------------------------|:---------------------------------------------------|
| LLM | vLLM, model cỡ Qwen | `/v1/chat/completions` |
| KIE / Guard | vLLM, model nhỏ | `/v1/chat/completions` (đầu ra có cấu trúc); kiểm nội dung vào ra |
| OCR / Parsing | vLLM, VLM-OCR | `/v1/chat/completions` với ảnh trang |
| Embedding | vLLM hoặc TEI | `/v1/embeddings` (theo OpenAI) |
| Reranker | vLLM hoặc TEI | `/v1/rerank` (theo Jina, tương thích Cohere) |
| External APIs | Nhà cung cấp ngoài | Chỉ ở môi trường dev, tắt ở production |

**Căn cứ.** vLLM phục vụ cả `/v1/embeddings` và `/v1/rerank`; OpenAI không định nghĩa endpoint rerank [[vllm-serve]]. vLLM ra bản minor khoảng hai tuần một lần và có thay đổi phá vỡ tương thích (v0.33 chỉ còn artefact CUDA 13.0, v0.34 bỏ Model Runner V1), nên image phải được ghim và nâng cấp có chủ đích cùng driver [[vllm-rel]]. LiteLLM ra nhiều bản mỗi ngày và có dòng LTS; tháng 3/2026 hai bản PyPI bị cài mã độc qua thông tin CI/CD bị đánh cắp, trong khi image Docker chính thức không bị ảnh hưởng [[litellm-rel,litellm-sec,jfrog]]. Hệ quả: chỉ dùng image chính thức theo digest, bám dòng LTS, không `pip install` trong vùng kín, và coi gateway là kho secret giá trị cao. CV 2766 khuyến khích AI nội bộ hoặc đặt trong nước, nên External APIs chỉ dùng cho phát triển với dữ liệu giả [[cv2766]].

## Delivery & Supply Chain

<<crop 20 1060 1040 1205 1.0 delivery | Delivery & Supply Chain.>>

**Trách nhiệm.** Đưa artefact từ phát triển lên production trong môi trường kín: mirror, quét, ký, chuyển, phê duyệt, promote.

| Thành phần con | Nội dung |
|:--------------------|:---------------------------------------------------------------------------|
| Git | Flow, prompt, cấu hình môi trường (không chứa secret) |
| Internal Registry | OCI registry nội bộ: image, trọng số model, plugin, chart; tham chiếu theo digest |
| Eval & Red-team Gate | Langfuse (dataset, thí nghiệm), DeepEval (ngưỡng đạt, trượt), garak và PyRIT (red-team) |
| Promote | dev → staging → prod; cùng artefact, khác cấu hình môi trường |

**Căn cứ.** Thiết kế tham chiếu AI Factory for Government của NVIDIA gói quy trình thành sáu động từ "mirror, scan, sign, transfer, approve, promote" và loại mọi phụ thuộc bên ngoài theo mặc định [[nvidia-gov]]. Harbor nhận artefact model như đối tượng hạng nhất; KitOps đóng gói model, dữ liệu và mã thành artefact OCI có chữ ký cosign [[harbor,kitops]]. Plugin của Dify mặc định kéo từ marketplace và PyPI lúc cài; bản Enterprise có cách tắt marketplace và trỏ sang mirror, còn bản cộng đồng phải đóng gói lại, đôi khi kèm tắt kiểm chữ ký plugin, tức đổi tiện lợi lấy độ tin cậy chuỗi cung ứng [[dify-offline]]. Sự cố LiteLLM cho thấy vùng kín không chặn được artefact đã nhiễm độc được mang vào; quét và kiểm chữ ký phải xong ở phía có mạng [[jfrog]]. Ba thứ thay đổi độc lập đều phải qua cổng: định nghĩa flow, prompt, và phiên bản model hoặc vLLM [[langfuse,deepeval,garak]].

## Observability & Audit

<<crop 1100 1060 2230 1205 1.0 obs | Observability & Audit.>>

**Trách nhiệm.** Thu trace, log, metric từ mọi khối; giữ nhật ký audit không sửa được; cung cấp số liệu sử dụng theo người dùng và đơn vị.

| Thành phần con | Nội dung |
|:--------------------|:---------------------------------------------------------------------------|
| Audit Log | Chỉ ghi thêm, theo người dùng; nguồn ghi duy nhất là Audit Writer của MCP Tool Layer |
| OTel Collector | OTLP; thuộc tính `gen_ai.*`; phiên bản convention được ghim |
| Traces & Evals | Langfuse tự host: trace, phiên bản prompt, dataset, điểm đánh giá |
| Logs & Metrics | Log, metric hạ tầng, cảnh báo |
| Usage Metrics | Số liệu sử dụng theo người dùng, theo đơn vị |

**Căn cứ.** OpenTelemetry GenAI semantic conventions là điểm hội tụ cho trace của agent, nhưng mọi thuộc tính `gen_ai.*` vẫn ở trạng thái Development [[otel-genai,dash0-otel]]. Dify 1.20 xuất trace tới bất kỳ OTel collector nào và Langflow hỗ trợ từ 1.12 [[dify-rel,lf-112]]. Langfuse v4 tự host cần PostgreSQL và ClickHouse, và phải nâng phiên bản cùng nền tảng agent [[langfuse-sh]]. Trace và audit là hai bản ghi khác nhau: trace phục vụ gỡ lỗi và mặc định không ghi nội dung prompt; audit phục vụ giải trình, do bản nháp AIMS đòi nhật ký chống sửa đổi [[aims]]. Số liệu sử dụng theo người dùng phục vụ báo cáo theo mục tiêu của QĐ 1671 [[qd1671]].

## Infrastructure

<<crop 20 1215 1203 1315 1.0 infra | Infrastructure (nửa trái): nhãn khối và các vai trò nút GPU, Data, Application.>>

<<crop 1203 1215 2230 1315 0.87 infra2 | Infrastructure (nửa phải): Operations, Access Points và ghi chú cách chạy.>>

Kiến trúc mô tả **vai trò nút**, không mô tả số máy. Số lượng và cấu hình nút là chi tiết triển khai của từng ứng dụng (mục 9).

| Vai trò | Chạy gì |
|:--------------------|:---------------------------------------------------------------------------|
| GPU Nodes | Phục vụ model (vLLM); không đặt dịch vụ khác |
| Data Nodes | PostgreSQL + AGE, OpenSearch, MinIO |
| Application Nodes | API Gateway, Runtime API, nền tảng agent, Skill Service, MCP Tool Layer, Retrieval Service, LiteLLM, worker ETL |
| Operations Nodes | OTel collector, Langfuse, log và metric, kho audit, registry mirror |
| Access Points | Điểm truy cập của người dùng tại các site; không giữ bản sao dữ liệu hay cache lâu dài |

# Luồng chính

## Truy vấn có phân quyền

Đây là luồng quyết định tính đúng của nền tảng. Một lần truy xuất qua Document Tools chạy sáu bước; lỗi ở bước 2, 3 hoặc 4 đều dẫn tới từ chối.

1. **Xác định người dùng.** MCP Tool Layer kiểm run token (chữ ký qua JWKS, `iss`, `aud`, `exp`, `scope_version`). Không có token hợp lệ thì trả 401 hoặc 403.
2. **Phân giải chủ thể.** Principal Resolver bung người dùng thành tập chủ thể (`u:`, `unit:`, `role:`) và mức phân loại được phép, ở phía máy chủ.
3. **Truy vấn có lọc.** Retrieval Service chạy hybrid query, với bộ lọc chủ thể và phân loại áp trong từng truy vấn con trước khi hợp nhất.
4. **Kiểm muộn.** Late-binding Check gọi `authorize(user, doc_ids, acl_version)` của hệ thống nguồn cho các `doc_id` đầu bảng; kết quả lệch bị loại và văn bản đó được đưa vào hàng đợi đồng bộ lại.
5. **Rerank và trích dẫn.** Reranker chỉ thấy văn bản đã qua lọc; kết quả trả kèm trích dẫn.
6. **Ghi audit.** Audit Writer ghi người dùng, agent, tool, `doc_id` đã trả và đã loại, quyết định, `trace_id`.

Kết hợp ràng buộc sớm (chép ACL lên chunk) và ràng buộc muộn (kiểm lại ở nguồn có thẩm quyền) là thực hành đang hội tụ; OpenFGA mô tả cả hai luồng, Elastic đề xuất kiểm ReBAC trên từng chunk khi bộ lọc thuộc tính không đủ [[openfga-rag,elastic-rebac]].

## Nạp nội dung

Hệ thống nguồn phát sự kiện (hoặc ETL quét theo lô) → Change Capture → Classification Gate → Dedup → Parse / OCR → Extract & Validate → Chunk & Segment → Embed → Index & Graph Upsert. Các bước OCR, KIE và embedding gọi Model Gateway theo lô (`OCR · KIE · embeddings (batch)`), tách khỏi lưu lượng tương tác. Bản ghi bị lệch ở bước Extract & Validate vào hàng đợi rà soát, không vào chỉ mục.

## Thay đổi quyền và thu hồi

Giao việc, trả lại, thu hồi hay đổi nhãn tại nguồn → ACL Sync cập nhật trường ACL trong Hybrid Index, Graph Store và Canonical Store với `acl_version` mới (thu hẹp chạy trước) → nếu là thu hồi hoặc nhãn bị cấm thì Tombstone / Recall xoá khỏi mọi kho dẫn xuất. Trong khoảng trễ trước khi đồng bộ xong, Late-binding Check bảo đảm văn bản vừa bị thu hồi không ra khỏi ranh giới tin cậy. Reconcile định kỳ bắt các sự kiện bị sót.

## Đề xuất và phê duyệt của con người

Agent hoặc skill tạo đề xuất (ví dụ phân luồng, dự thảo, danh sách nhiệm vụ) → Runtime API giữ lần chạy ở trạng thái chờ (Run State & HITL Wait) → người dùng duyệt trong ứng dụng → người có thẩm quyền thực hiện hành động trên hệ thống nguồn. Trợ lý không bao giờ ghi trực tiếp vào hệ thống nguồn (đường `proposal → a human acts in the source system`). Thiết kế này khớp với yêu cầu con người giám sát và can thiệp được trong QĐ 33/2026 và nguyên tắc AI chỉ hỗ trợ của QĐ 2847 [[qd33,qd2847]].

## Phát hành

Thay đổi flow, prompt hay cấu hình được commit vào Git → artefact và image được build, quét, ký, đẩy vào Internal Registry → Eval & Red-team Gate chạy dataset từ Langfuse và bộ red-team → đạt ngưỡng thì Promote lên staging rồi production. Canary giữa hai phiên bản của cùng một app không có sẵn trong Dify hay Langflow, nên nếu cần phải làm ở lớp gateway.

## Quan sát và audit

Mọi khối (nền tảng, Skill Service, MCP Tool Layer, Retrieval Service, Model Gateway, ETL) phát trace và log OTel tới OTel Collector. Audit đi đường riêng từ Audit Writer tới Audit Log, gắn `trace_id` để nối sang trace.

## Tổng hợp các đường trên sơ đồ

| Từ → Đến | Nhãn trên sơ đồ | Giao thức, nội dung |
|:-------------------------------------|:-----------------------------|:-------------------------------------------------|
| Applications → Identity | login (OIDC) | OIDC authorization code |
| Applications ↔ API Gateway | REST + SSE · session; results · approvals | REST, Server-Sent Events |
| External Agents → Facade | (phase 2+) | MCP hoặc A2A 1.0 |
| API Gateway → AI Agent Platform | run request · run token | API của nền tảng; JWT trong header |
| AI Agent Platform ↔ Model Gateway | OpenAI-compatible API | `/v1/chat/completions` |
| AI Agent Platform → Skill Service | skill call · run token | HTTP; JWT |
| Skill Service → Model Gateway | chat · KIE | `/v1/chat/completions` |
| MCP Client → MCP Tool Layer | MCP · run token (header) | MCP Streamable HTTP |
| External Knowledge → Retrieval Service | POST /retrieval · API key | External Knowledge API |
| Metric / SQL Tools → Semantic Layer | metric query | API của semantic layer |
| MCP Tool Layer → Retrieval Service | query + principals | HTTP nội bộ |
| Retrieval Service → Stores | filtered query | OpenSearch query DSL; openCypher |
| Retrieval Service → Model Gateway | embed query · rerank | `/v1/embeddings`, `/v1/rerank` |
| Late-binding Check → authorize API | authorize(user, doc_ids, acl_version) · fail closed | AuthZEN Evaluation API |
| Identity → MCP, Retrieval | JWKS (public key) | JWKS |
| Data Sources → content lane | (sự kiện nội dung) | Lô, API, CDC, outbox |
| Data Sources → ACL lane | (sự kiện quyền) | Lô, API, CDC, outbox |
| Content lane → Stores | upsert | Ghi theo khoá tất định |
| ACL lane → Stores | ACL update · tombstone | Cập nhật trường; đánh dấu xoá |
| ETL → Model Gateway | OCR · KIE · embeddings (batch) | API tương thích OpenAI |
| Audit Writer → Audit Log | audit record | Ghi thêm |
| Mọi khối → OTel Collector | OTel traces · logs | OTLP |
| Delivery → Platform, Skill, Model GW | deploy: artefact + env config | Artefact từ registry |
| Eval Gate ↔ Traces & Evals | datasets · scores | API của Langfuse |
| Assistant → Source system | proposal → a human acts | Bước duyệt của con người |

: Các đường trên sơ đồ v2

# Hợp đồng dữ liệu và giao diện

## Bản ghi chuẩn

Mọi hợp đồng nạp theo văn bản của các bộ sản phẩm lớn (Gemini Enterprise, Microsoft 365 Copilot connector, Bedrock Managed KB) đều cần cùng một hình dạng: định danh, tiêu đề, URL nguồn, metadata nghiệp vụ, danh sách chủ thể được đọc và mức phân loại [[bedrock-acl,copilot-conn]]. Canonical Store giữ đúng hình dạng đó, nên xuất sang nền tảng khác chỉ là một phép ánh xạ.

```json
{
  "doc_id": "src:doc:2026-000123", "version": 3, "content_sha256": "9f2c...",
  "title": "...", "source_uri": "https://source.example/docs/2026-000123",
  "profile": "admin-document",
  "business": {"identifier": "123/QD-XYZ", "doc_type": "decision",
               "issuer": "unit:42", "issued_at": "2026-11-20"},
  "security": {"classification": "internal", "acl_version": 17,
               "allowed_principals": ["unit:42", "role:secretary", "u:1001"],
               "denied_principals": [], "pii_flags": ["person_name"]},
  "parse_ref": "s3://parse/src-doc-2026-000123/v3/docling-2.x.json",
  "markdown_ref": "s3://parse/src-doc-2026-000123/v3/doc.md"
}
```

Trường `profile` chọn bộ metadata nghiệp vụ theo loại dữ liệu của ứng dụng; nền tảng chỉ bắt buộc các nhóm định danh, phả hệ và bảo mật.

## Lược đồ chunk

Không chuẩn nào quy định metadata của chunk. Lược đồ dưới là đề xuất tổng hợp với hai nguyên tắc: tách `text` khỏi `contextualized_text` (thứ thực sự được embed), và ghi phiên bản parser, chunker, model để chunk lại hoặc embed lại có chọn lọc mà không phải parse lại.

| Nhóm | Trường |
|:--------------------|:---------------------------------------------------------------------------|
| Định danh, phả hệ | `chunk_id`, `doc_id`, `doc_version`, `attachment_id`, `content_sha256`, `source_uri`, `parser`, `parser_version`, `chunker`, `chunker_version`, `pipeline_run_id` |
| Vị trí | `page_from`, `page_to`, `bboxes`, `doc_item_refs` (JSON pointer vào DoclingDocument), `heading_path`, `element_types`, `ordinal` |
| Nội dung | `text`, `text_segmented` (đã tách từ), `contextualized_text`, `lang`, `ocr_confidence`, `token_count` |
| Nghiệp vụ | Theo `profile` của ứng dụng; ví dụ văn bản hành chính: số ký hiệu, loại văn bản, cơ quan ban hành, ngày ban hành, trích yếu, trạng thái luồng |
| Bảo mật | `classification`, `allowed_principals[]`, `denied_principals[]`, `acl_version`, `acl_synced_at`, `pii_flags`, cờ xoá |
| Embedding | `embedding_model`, `embedding_model_version`, `embedding_dim`, `embedded_at` |

: Lược đồ metadata của chunk

`allowed_principals` lưu quyền như nguồn cấp (đơn vị, vai trò, nhóm, người được nêu tên), không bung ra từng cá nhân; người hỏi mới là bên được bung thành tập chủ thể lúc truy vấn. Nhờ vậy điều chuyển nhân sự hay đổi thành viên nhóm không phải lập chỉ mục lại.

## API truy xuất `POST /retrieval`

Theo khuôn External Knowledge API của Dify [[dify-ek]]. RAGFlow cũng mang một route tương thích và dùng `metadata_condition` gần cùng hình dạng [[ragflow]].

```json
// Request (Authorization: Bearer <API key của knowledge base>)
{"knowledge_id": "public-legal", "query": "...",
 "retrieval_setting": {"top_k": 8, "score_threshold": 0.3},
 "metadata_condition": {"logical_operator": "and",
   "conditions": [{"name": "doc_type", "comparison_operator": "is",
                   "value": "decree"}]}}
// Response
{"records": [{"content": "...", "score": 0.82, "title": "...",
              "metadata": {"doc_id": "...", "version": 2, "page_from": 4,
                           "source_uri": "..."}}]}
```

Endpoint này chỉ phục vụ bộ sưu tập có quyền đồng nhất. Retrieval Service tự kiểm API key, vì Dify không kiểm.

## Tool MCP

| Tool | Tham số | Kết quả | Ghi chú |
|:-----------------------------|:-----------------------------|:-----------------------------|:-------------------------------------|
| `search_documents` | `query`, `filters`, `top_k` | Đoạn văn bản, điểm, trích dẫn | Danh tính chỉ từ run token trong header |
| `fetch_document` | `doc_id`, `version?`, `pages?` | Markdown hoặc đoạn theo trang | Late-binding check trước khi trả |
| `get_related_documents` | `doc_id`, `relation`, `depth` | Danh sách văn bản liên quan | Cypher có tham số, tự chèn bộ lọc chủ thể |
| `get_history` | `doc_id` | Các bước xử lý, người xử lý, thời điểm | Từ đồ thị tất định |
| `get_legal_basis` | `doc_id` | Văn bản căn cứ, thay thế | Cạnh trích bằng biểu thức chính quy rồi đối chiếu |
| `query_metric` | `metric`, `dimensions`, `filters` | Bảng số liệu | Qua Semantic Layer; không SQL tự do |

: Tool MCP tối thiểu của nền tảng

Server tuân theo MCP 2026-07-28: Streamable HTTP, `/.well-known/oauth-protected-resource`, challenge `WWW-Authenticate` có `scope`, token ở header `Authorization` thay vì tham số tool [[mcp-auth]]. Trong workflow tất định, nếu nền tảng chưa chuyển được header, run token có thể tạm gán từ biến của lần chạy vào tham số (LLM không chạm vào); trong agent node thì không được, vì khi đó token nằm trong ngữ cảnh của LLM [[aims]].

## API model

`/v1/chat/completions`, `/v1/embeddings` theo OpenAI và `/v1/rerank` theo Jina, tương thích Cohere; mọi bên gọi dùng bí danh model trên LiteLLM, không gọi thẳng vLLM [[vllm-serve,litellm-rel]].

## Run token

```json
{"iss": "https://runtime.example/", "sub": "u:1001",
 "act": {"sub": "agent:assistant-x@3"},
 "aud": ["mcp-tool-layer", "retrieval-service"], "app": "assistant-x",
 "scope": "documents:read graph:read metrics:read", "scope_version": 42,
 "run_id": "run_7f3a", "iat": 1764300000, "exp": 1764300600}
```

`scope_version` tăng khi quyền của người dùng thay đổi ở mức phiên, để vô hiệu hoá bộ đệm và token cũ. Token sống ngắn (vài phút) và chỉ có audience là các dịch vụ trong ranh giới tin cậy.

## Quyết định quyền (AuthZEN)

OpenID AuthZEN Authorization API 1.0 được phê chuẩn Final ngày 12/1/2026 và là chuẩn thực sự duy nhất cho API giữa PEP và PDP; OpenFGA hiện thực nó sau cờ thử nghiệm [[authzen,openfga-authzen]]. Bọc `authorize()` của hệ thống nguồn theo hình dạng này thì MCP Tool Layer, Retrieval Service và hệ thống nguồn thật dùng chung một hợp đồng, chưa cần dựng thêm kho OpenFGA riêng.

```json
{"subject": {"type": "user", "id": "u:1001"}, "action": {"name": "read"},
 "resource": {"type": "document", "id": "src:doc:2026-000123",
              "properties": {"acl_version": 17}},
 "context": {"app": "assistant-x", "run_id": "run_7f3a"}}
// -> {"decision": true}
```

## Sự kiện miền

`DocumentPublished`, `DocumentUpdated`, `AclChanged`, `ClassificationChanged`, `DocumentRevoked`; mỗi sự kiện mang `doc_id`, `version` hoặc `acl_version`, thời điểm và nguồn phát. Sự kiện quyền đi vào ACL lane, sự kiện nội dung vào content lane.

# Bảo mật và phân quyền

<<crop 960 175 2230 895 1.0 trust | Ranh giới tin cậy cùng các đường kiểm soát: JWKS, late-binding authorize và đề xuất quay về hệ thống nguồn.>>

## Mô hình tin cậy

| Thành phần | Được tin về phân quyền? | Lý do |
|:-------------------------------|:-------------|:---------------------------------------------------------------|
| Identity, hệ thống nguồn (PDP) | Có | Nguồn sự thật về danh tính và quyền |
| MCP Tool Layer, Retrieval Service, AI-ready Stores | Có, trong ranh giới tin cậy | Thực thi quyền; kiểm token; ghi audit |
| API Gateway & Runtime API | Có, cho danh tính | Cấp run token; không quyết định quyền trên dữ liệu |
| AI Agent Platform, Skill Service | Không | Chạy prompt và tool do LLM chọn; có thể bị prompt injection |
| LLM | Không | Có thể bị điều khiển qua nội dung truy xuất hoặc mô tả tool |

## Chuỗi danh tính

Người dùng đăng nhập SSO bằng OIDC → Runtime API đổi phiên lấy run token ngắn hạn có `aud` là MCP Tool Layer và Retrieval Service, mang cả người dùng lẫn định danh agent → MCP Tool Layer kiểm token rồi gọi hệ thống nguồn bằng token exchange (RFC 8693) hoặc bằng `authorize` có xác thực dịch vụ, không chuyển tiếp token của người dùng [[mcp-auth]]. Khi knowledge base được phơi thành tool mà model tự điền ngữ cảnh người dùng, không có gì đối chiếu tham số đó với người đã xác thực; AWS khuyến nghị chèn thuộc tính từ JWT đã kiểm ở gateway, đúng như cách run token được dùng ở đây [[aws-blog-acl]]. Azure AI Search cắt kết quả theo token của người dùng nhưng tính năng còn preview, cho thấy hướng đi chung [[azure-rbac]].

## Rò rỉ gián tiếp

- Reranker và LLM chỉ thấy văn bản đã qua lọc.
- Số đếm, thống kê, facet chỉ tính trên tập nhìn thấy được.
- Khoá bộ đệm (kết quả truy xuất, câu trả lời) gắn người dùng và `scope_version`.
- Tóm tắt nhiều văn bản sinh lúc truy vấn từ chunk đã lọc, không sinh trước cho cả kho.
- Dữ liệu dẫn xuất (chunk, vector, đồ thị, cache, log prompt) kế thừa phân loại và ACL của nguồn.

## Phân loại và dữ liệu bị cấm

Classification Gate đặt trước mọi bước xử lý nội dung. Mỗi ứng dụng khai báo chính sách phân loại của mình (nhãn nào được nạp); thiếu nhãn hoặc nhãn lạ thì từ chối. Tài khoản ETL không được cấp quyền đọc dữ liệu bị cấm ngay tại nguồn, để cổng không phải là lớp phòng vệ duy nhất. Với dữ liệu thuộc phạm vi bí mật nhà nước, cách đọc thận trọng Điều 5 Luật BVBMNN 2025 là embedding và ngữ cảnh LLM cũng là "lưu giữ"; khi đó đường hợp pháp thấy được là một bản triển khai thứ hai của nền tảng, tách vật lý trong mạng LAN độc lập, không phải một bên thuê của bản triển khai chung [[bvbmnn-d5,bvbmnn-vks]].

## Mối đe doạ riêng của agent

Tool poisoning (chèn chỉ dẫn vào mô tả, schema, thông báo lỗi của tool) và confused deputy là hai lớp tấn công MCP được OWASP và CSA nêu [[owasp-mcp,csa-mcp]]. Biện pháp: danh mục tool được rà và ký; tool có tham số thay vì truy vấn tự do (không Cypher, không SQL tự do); tắt node chạy code và HTTP thô trong nền tảng agent; khi cần chạy code thì dùng sandbox theo phiên, ví dụ `agent-sandbox` của Kubernetes trên gVisor hoặc Kata [[agent-sandbox]].

## Dữ liệu cá nhân

Chỉ mục và log on-prem vẫn cần căn cứ xử lý, người phụ trách bảo vệ dữ liệu và đánh giá tác động theo NĐ 356/2025 [[nd356]]. Che dữ liệu cá nhân là chính sách hiển thị theo người xem, không phải bước xoá lúc nạp, vì người có thẩm quyền cần bản gốc. Presidio có recognizer dựa trên GLiNER nhưng không nêu hỗ trợ tiếng Việt, nên bộ nhận diện cần được đo trên dữ liệu thật [[presidio]].

# Quan điểm triển khai

## Vai trò nút và môi trường

Kiến trúc logic không đổi theo quy mô; chỉ số nút cho mỗi vai trò thay đổi. Mỗi ứng dụng có tài liệu triển khai riêng xác định số nút, cấu hình GPU, nơi đặt điểm truy cập và chính sách sao lưu. Ba môi trường dev, staging và prod dùng cùng artefact, khác cấu hình. External APIs chỉ bật ở dev với dữ liệu giả.

## Đóng gói

Đơn vị triển khai gồm hai phần: **artefact** (flow `.ifpkg`/DSL hoặc flow JSON, image dịch vụ, trọng số model, plugin, chart), lưu trong Git hoặc registry theo digest; và **cấu hình môi trường** (bí danh model trên LiteLLM, thông tin xác thực, định danh knowledge base, phiên bản plugin). Vì định dạng gói của Dify có phiên bản, các instance phải cùng minor hoặc production phải nâng trước [[dify-rel]]. Langflow có mô hình runtime bất biến hợp GitOps hơn [[lf-k8s]].

## Lộ trình mở rộng

| Quy mô | Cách chạy | Khi nào chuyển |
|:-------------------------|:-------------------------------------------------|:-----------------------------------------|
| Một site, một nút GPU | Docker Compose; image ghim theo digest; mỗi kho một nút | Mặc định cho thử nghiệm và ứng dụng nhỏ |
| Nhiều nút GPU | Kubernetes + GPU Operator; KServe `LLMInferenceService`; DRA và Kueue để chia GPU | Mỗi model cần nhiều bản sao, hoặc cần tính sẵn sàng cao |
| Cụm lớn, tải không đều | Thêm llm-d: định tuyến theo cache, tách prefill và decode | Độ trễ đuôi trở thành vấn đề |

: Lộ trình mở rộng hạ tầng

KServe 0.17 đưa `LLMInferenceService` lên mức production; llm-d đạt 1.0 ngày 20/10/2026; Red Hat mô tả phân vai: KServe quản vòng đời, vLLM chạy suy luận trong pod, llm-d thêm trí tuệ liên pod [[kserve,llmd,gaie,rh-llmd]]. DRA đã GA từ Kubernetes 1.34 và Kueue chia GPU giữa phục vụ và job lô [[k8s-dra,kueue]]. Các thành phần này chỉ có ích khi mỗi model có nhiều bản sao. Dify nên chạy bằng Docker Compose như ghi chú phát hành thượng nguồn; chart Helm cộng đồng chậm hơn bản phát hành khoảng hai minor [[dify-helm]].

## Sao lưu và khả năng khôi phục

Nguồn cần sao lưu là Canonical Store, Parse Store, Chunk Store (cùng snapshot Parquet), cấu hình, Git và Audit Log. Hybrid Index và Graph Store dựng lại được từ các kho đó, nên snapshot của chúng chỉ để rút ngắn thời gian khôi phục. Sao lưu PostgreSQL, MinIO và snapshot OpenSearch phải nhất quán với nhau theo `pipeline_run_id`.

# Quan sát, kiểm toán và đánh giá

- **Trace.** Mỗi lần chạy có một `trace_id` xuyên từ Runtime API qua nền tảng, Skill Service, MCP Tool Layer, Retrieval Service tới Model Gateway; thuộc tính theo OTel GenAI ở phiên bản đã ghim; mặc định không ghi nội dung prompt [[otel-genai]].
- **Audit.** Bản ghi có thẩm quyền do MCP Tool Layer ghi: người dùng, agent, tool, `doc_id` đã trả và đã loại, quyết định của `authorize`, thời điểm, `trace_id`. Lưu chỉ ghi thêm, tách khỏi kho trace, thời hạn lưu theo cấp độ hệ thống (cần xác nhận).
- **Đánh giá.** Dataset và thí nghiệm trên Langfuse; DeepEval cho ngưỡng đạt, trượt và metric agent như ToolCorrectness; garak và PyRIT cho red-team [[langfuse,deepeval,garak]]. Mọi metric dùng giám khảo cần một model giám khảo nội bộ sau gateway; chất lượng chấm tiếng Việt phải đối chiếu với nhãn của người trước khi đặt ngưỡng cứng.
- **Kiểm thử quyền bắt buộc.** Cùng câu hỏi, khác người dùng thì kết quả khác đúng theo phạm vi; thu hồi một quyền thì văn bản biến mất trước khi chỉ mục kịp đồng bộ; đổi model embedding mà không parse lại.
- **Sự cố.** Audit và trace là đầu vào cho quy trình báo cáo sơ bộ sự cố nghiêm trọng trong 72 giờ theo Luật AI [[nd142]].

# Quyết định kiến trúc

| # | Quyết định | Căn cứ chính | Xét lại khi |
|:-----|:-------------------------------------|:-------------------------------------|:-------------------------|
| AD1 | Tổ chức giữ các kho AI-ready; nền tảng agent chỉ gọi qua Retrieval Service có hai mặt: `POST /retrieval` và tool MCP | Không có chuẩn kho chung; hai hợp đồng phủ gần hết nền tảng; kho dựng sẵn làm lặp ETL và mất nhãn quyền [[dify-ek,mcp-chg]] | Xuất hiện chuẩn retriever trung lập |
| AD2 | Quyền thực thi ở Retrieval Service và MCP Tool Layer: lọc trước, kiểm lại ở nguồn, đóng khi lỗi; danh tính từ token đã kiểm | Dify, Langflow không cắt quyền theo người; tuyên bố của AWS; CVE của Open WebUI [[bedrock-acl,cve-owui]] | Không xét lại |
| AD3 | ETL có Classification Gate trước mọi bước, làn quyền tách khỏi làn nội dung, job đối soát | Luật BVBMNN 2025; thực hành của Glean và Elastic [[bvbmnn-d5,glean-drive,elastic-dls]] | Không xét lại |
| AD4 | PostgreSQL (kho chuẩn, chunk, AGE) + MinIO (file, DoclingDocument) + OpenSearch (chỉ mục hybrid) | Một engine cho BM25 tiếng Việt, dense, sparse và DLS; RLS cho đồ thị [[os-knn,os-dls,age]] | PoC hybrid dưới DLS thất bại thì lọc ở ứng dụng; kho nhỏ thì dùng pgvector |
| AD5 | Đồ thị tất định từ quan hệ ở nguồn trước; GraphRAG do LLM trích chỉ trên bộ sưu tập quyền đồng nhất | Bằng chứng GraphRAG 2025--2026; vấn đề ACL của tóm tắt cộng đồng [[graphrag-bench,vec-vs-graph]] | Có cơ chế tóm tắt nhận biết ACL |
| AD6 | Nền tảng agent (Dify; Langflow thay thế) làm lớp điều phối không được tin về quyền; flow là artefact có phiên bản; tắt node code và HTTP thô | Hợp đồng `/retrieval`; gói `.ifpkg`; Flow DevOps của Langflow [[dify-rel,lf-19]] | PoC truyền danh tính không đạt, hoặc điều khoản giấy phép không cho phép |
| AD7 | vLLM ghim phiên bản sau LiteLLM dòng LTS, image theo digest; production không gọi API model bên ngoài | Nhịp phát hành và sự cố chuỗi cung ứng; CV 2766 [[vllm-rel,litellm-sec,cv2766]] | Không xét lại |
| AD8 | Ứng dụng gọi bằng REST + SSE; agent gọi tool bằng MCP; A2A 1.0 qua facade ở giai đoạn sau | Phân vai MCP cho tool, A2A cho agent với agent [[a2a,mcp-chg]] | Có nhu cầu liên thông agent liên cơ quan |
| AD9 | Docker Compose cho một site; Kubernetes + KServe khi có nhiều nút GPU, rồi llm-d | Các thành phần K8s chỉ có ích khi có nhiều bản sao [[kserve,rh-llmd]] | Theo tài liệu triển khai của từng ứng dụng |

: Các quyết định kiến trúc

# Rủi ro, giả định và vấn đề mở

## Việc cần kiểm bằng PoC

| Việc cần kiểm | Vì sao quan trọng | Cách kiểm |
|:-------------------------------------|:-------------------------------------|:-------------------------------------|
| Nền tảng agent có chuyển danh tính người dùng cuối sang MCP server qua header không; token có bị ghi vào log chạy không | Quyết định token đi ở header hay tham số tool | PoC trên bản Dify đang dùng với một MCP server có kiểm token |
| Node Knowledge Retrieval có nhận biến làm giá trị lọc metadata không | Kho dựng sẵn có dùng được cho lớp quyền thô không | Đọc tài liệu tích hợp, rồi thử |
| Hybrid query của OpenSearch 3.x chạy đúng dưới DLS | Lớp thực thi thứ hai | Thử với bộ lọc mảng chủ thể |
| Recall và độ trễ của ANN có lọc trên phân bố quyền thật | Chọn OpenSearch hay pgvector cho giai đoạn đầu | Bộ tài khoản mẫu với phân bố quyền giống thật |
| Tách từ trong ETL so với plugin tiếng Việt | Chất lượng BM25 | Bộ truy vấn nội bộ |
| OCR, embedding, reranker trên dữ liệu của ứng dụng | Bảng xếp hạng công khai không phủ miền này | Bộ mẫu gán nhãn; vài trăm cặp truy vấn |
| Model giám khảo nội bộ chấm tiếng Việt | Ngưỡng của cổng phát hành | Đối chiếu với nhãn của người |
| Năng lực GPU cho tổ hợp model của ứng dụng | Sizing | Đo tải theo tài liệu triển khai của ứng dụng |

: Các PoC còn treo

## Rủi ro

| Rủi ro | Ảnh hưởng | Giảm thiểu |
|:-------------------------------------|:-------------------------|:-------------------------------------------------|
| Nền tảng agent và hạ tầng đổi phiên bản, đổi tên nhanh | Gãy tích hợp, tốn công nâng cấp | Phụ thuộc vào hợp đồng (P7); ghim phiên bản; nâng có chủ đích |
| Artefact nhiễm độc đi vào vùng kín | Lộ secret, mã độc | Mirror, quét, ký ở phía có mạng; digest; không `pip install` trong vùng kín |
| OTel GenAI conventions chưa ổn định | Đổi tên thuộc tính trace | Ghim phiên bản convention; audit không phụ thuộc trace |
| Danh mục bí mật nhà nước các ngành đang rà soát (trước 1/1/2027) | Chính sách phân loại của ứng dụng đổi giữa dự án | Classification Gate theo cấu hình; Tombstone / Recall lan truyền đổi nhãn |
| Phép chiếu quyền bị trễ hoặc sót sự kiện | Lộ văn bản đã thu hồi | Late-binding check; Reconcile; thu hẹp trước nới |
| Triển khai nhỏ mỗi kho một nút | Mất nút dữ liệu là dừng hệ thống | Sao lưu nhất quán; kho dẫn xuất dựng lại được; nâng quy mô theo lộ trình |

: Rủi ro chính

## Giả định

- Hệ thống nguồn có, hoặc sẽ có, một API `authorize` theo từng bản ghi, hoặc cho phép dựng nó từ dữ liệu giao việc.
- Nhãn phân loại tồn tại ở nguồn cho mọi bản ghi cần nạp; nếu không, bản ghi không được nạp.
- Các ứng dụng chấp nhận gọi nền tảng qua Runtime API thay vì gọi thẳng nền tảng agent.

## Trình tự tuân thủ trước vận hành

Suy ra từ các nguồn ở mục 2.4: hồ sơ phân loại rủi ro AI và thông báo nếu ở mức trung bình trở lên; hồ sơ cấp độ theo các nghị định an ninh mạng 2026 và thẩm định; đánh giá tác động dữ liệu cá nhân; đối chiếu với tiêu chí QĐ 2847; quy trình ứng phó sự cố có mốc 72 giờ. Thời hạn lưu log theo cấp độ và nghị định thay thế NĐ 85/2016 chưa xác nhận được và cần hỏi cơ quan có thẩm quyền.

# Phụ lục A. Ánh xạ ràng buộc pháp lý sang thành phần {-}

| Ràng buộc | Hệ quả thiết kế | Thành phần trong sơ đồ v2 |
|:----------------------|:-------------------------------------------------|:-------------------------------------|
| Luật BVBMNN 2025, Điều 5 | Chỉ nạp dữ liệu có nhãn được phép; thiếu nhãn thì từ chối; dữ liệu dẫn xuất kế thừa phân loại; thu hồi và đổi nhãn lan tới mọi kho | Classification Gate; ACL lane (Tombstone / Recall) |
| Luật AI 2025, NĐ 142/2026, QĐ 33/2026 | Hồ sơ phân loại rủi ro; cho người dùng biết đang tương tác với AI; báo cáo sự cố 72 giờ; phân loại lại khi agent đổi chức năng | Human-in-the-loop Approval; Run State & HITL Wait; Audit Log |
| Luật An ninh mạng 2025 | Hồ sơ cấp độ và thẩm định; ranh giới tin cậy và đường ETL được mô tả | Trust boundary; Infrastructure |
| NĐ 356/2025 | Chỉ mục và log chứa dữ liệu cá nhân được phân quyền; che theo người xem | Retrieval Service; Audit Log |
| QĐ 2847, CV 2766, QĐ 1671 | Lưu vết theo danh tính; người quyết định; model tự host hoặc trong nước; số liệu sử dụng theo người dùng | Audit Log; Usage Metrics; Model Gateway (External APIs tắt ở production) |
| NĐ 278/2025 | Dữ liệu liên cơ quan qua nền tảng chia sẻ dữ liệu và Agent Node | Data Sources: Other Systems (LGSP · APIs) |

: Ánh xạ ràng buộc pháp lý

<<references>>
