# \[261109\] VATr và VATr++

# Tổng Quan & Phân Tích Kỹ Thuật: VATr và VATr++ trong Sinh Chữ Viết Tay

VATr và VATr++ cùng giải quyết bài toán sinh chữ viết tay theo phong cách của một người (Handwritten Text Generation - HTG), nhưng can thiệp ở hai tầng khác nhau:

- **VATr:** Cải thiện **cách biểu diễn ký tự** (representation layer).
- **VATr++:** Cải thiện **dữ liệu và tín hiệu huấn luyện** (data & objective layer).

Cả hai nghiên cứu đều tập trung giải quyết vấn đề cốt lõi: **mô hình viết tốt chữ thường nhưng dễ sai chữ hoa, chữ số và các ký tự hiếm.**

---

## 1. Tổng Quan Bài Toán & Bài Báo

- **VATr:** *Handwritten Text Generation from Visual Archetypes* (CVPR 2023).
- **VATr++:** *Choose Your Words Wisely for Handwritten Text Generation* (arXiv 2024, TPAMI 2025).

### Bài toán (Offline Handwritten Text Generation - Few-shot)

Sinh ảnh chữ viết tay trực tiếp (không dự đoán tọa độ nét bút) theo công thức:

$$\\hat{x} = G(X\_w, c)$$

Trong đó:

- $X\_w$: Tập ảnh mẫu phong cách của người $w$ (thường chọn 15 ảnh từ trong các thực nghiệm chính).
- $c$: Chuỗi văn bản cần sinh (ví dụ: `"Apollo11"`).
- $\\hat{x}$: Ảnh chữ viết tay đầu ra.

**Mục tiêu đầu ra:**

1. Đúng nội dung $c$.
2. Đúng phong cách người viết $X\_w$.
3. Trông tự nhiên và liền mạch.

---

## 2. VATr: Giải Quyết Biểu Diễn Ký Tự (Visual Archetypes)

### 2.1 Hạn chế của ID Embedding thông thường

Cách phổ biến là gán mỗi ký tự một ID riêng và tra bảng embedding:

$$e\_c = E\[c\]$$

**Bất lợi:**

- Các ký tự như `a`, `o`, `0`, `O` được coi là những ID độc lập.
- Quan hệ hình học giữa chúng phải tự học từ dữ liệu.
- Khi phân phối dữ liệu bị lệch (chữ thường xuất hiện rất nhiều; chữ hoa, chữ số và dấu câu rất ít), mô hình không thể chuyển giao tri thức hình học (ví dụ: hình vòng tròn của `o`) sang ký tự hiếm như `0`.

### 2.2 Đột phá của VATr: Visual Archetype (Glyph Nhị Phân)

Thay vì dùng ID, VATr cung cấp trực tiếp **ảnh glyph chuẩn** của ký tự.

Với mỗi ký tự $c$, render bằng font GNU Unifont thành ảnh nhị phân $16 \\times 16$, sau đó trải phẳng và chiếu tuyến tính:

$$g(c) \\in {0, 1}^{16 \\times 16}$$

$$q\_c = W \\cdot \\operatorname{vec}(g(c)) + b \\in \\mathbb{R}^{512}$$

| Tiêu chí | Biểu diễn qua ID | Biểu diễn Visual Archetype (VATr) |
| --- | --- | --- |
| **Bản chất** | Cho biết ký tự là ai | Cung cấp hình dạng chuẩn của ký tự |
| **Không gian Trọng số** | Mỗi ký tự có embedding riêng | Các ký tự dùng chung phép chiếu $W, b$ |
| **Quan hệ hình học** | Phải suy ra hoàn toàn từ dữ liệu | Đã hiện diện sẵn ở đầu vào |
| **Ký tự mới / Hiếm** | Cần cập nhật bảng ký tự | Có thể tạo ngay đầu vào từ glyph tương ứng |

> **Lưu ý đối với tiếng Việt:** Glyph của `Ô` chứa thân chữ `O` và dấu mũ. Đây là thông tin trực quan hữu ích hơn một ID tùy ý. Tuy nhiên, VATr **chưa có cơ chế phân rã explicit** $\\text{Ô} = \\text{O} + \\text{dấu mũ}$, mà chỉ dừng lại ở thiên kiến hình học (inductive bias) thông qua ảnh glyph nhị phân.

---

## 3. Kiến Trúc Mô Hình VATr

Mô hình kết hợp biểu diễn hình học với đặc trưng phong cách thông qua các thành phần cốt lõi:

```
[Ảnh mẫu X_w] ───> [ResNet18 + Trans. Encoder] ───> [Tokens Phong Cách S_w] ──┐
                                                                              ├──> [Trans. Decoder] ──> [CNN Decoder] ──> [Ảnh sinh]
[Text c] ────────> [Glyph 16x16 + Linear Proj] ───> [Tokens Nội Dung Q] ──────┘

```

### 3.1 Style Encoder (Trích xuất phong cách cục bộ)

Từng ảnh mẫu $x\_{w,i}$ đi qua ResNet18 tạo feature map, trải phẳng thành token và đưa qua Transformer Encoder:

$$S\_w = \\operatorname{TransformerEncoder}\\left(\\operatorname{Concat}*i \\operatorname{Flatten}(\\operatorname{CNN}(x*{w,i}))\\right)$$

- $S\_w$ là một chuỗi vector phong cách (thay vì 1 vector trung bình), giúp giữ lại đặc trưng nét cục bộ (vòng chữ, nét móc, nét nối).
- **Pretraining:** Backbone ResNet18 được pretrain phân loại 10,400 font trên \>100 triệu ảnh tổng hợp để học cách trích xuất nét chữ ổn định.

### 3.2 Feature Fusion qua Cross-Attention

Decoder thực hiện Self-Attention trên các token nội dung, sau đó Cross-Attention với chuỗi phong cách:

$$\\operatorname{Attention}(Q, K, V) = \\operatorname{softmax}\\left(\\frac{Q K^\\top}{\\sqrt{d}}\\right) V$$

Trong đó $Q$ là đặc trưng nội dung, $K, V$ là đặc trưng phong cách $S\_w$.

### 3.3 Hàm Mới (Loss Functions)

| Thành phần Loss | Mục tiêu |
| --- | --- |
| **Adversarial Loss ($\\mathcal{L}\_{\\text{adv}}$)** | Đảm bảo ảnh trông giống chữ viết tay thật. |
| **HTR Loss ($\\mathcal{L}\_{\\text{text}}$)** | Giữ đúng nội dung văn bản: $\\mathcal{L}\_{\\text{text}} = -\\log p(c \\mid R(\\hat{x}))$. |
| **Writer Classification Loss ($\\mathcal{L}\_{\\text{cls}}$)** | Đảm bảo ảnh mang đúng phong cách người viết. |
| **Style Cycle Consistency ($\\mathcal{L}\_{\\text{cycle}}$)** | Ép đặc trưng phong cách của ảnh sinh giống ảnh mẫu: $\\left\\|E(X\_w) - E(\\hat{X}\_w)\\right\\|\_1$. |

---

## 4. VATr++: Tối Ưu Dữ Liệu & Tín Hiệu Huấn Luyện

VATr++ giữ nguyên kiến trúc gốc của VATr và tập trung xử lý lý do tại sao ký tự hiếm vẫn sai ở hệ thống huấn luyện.

### 4.1 Bốn cải tiến chính trong VATr++

1. **Sửa ảnh dấu câu (Punctuation Handling):**
   - Trong tập IAM, dấu câu đơn lẻ thường bị tách thành một ảnh từ riêng và bị resize về cùng chiều cao, làm biến dạng tỷ lệ và mất vị trí đường chân chữ (baseline).
   - VATr++ dùng bounding box ghép dấu câu trở lại từ lân cận (ví dụ: đổi ảnh đốm mực thành ảnh `"hello."`), giúp giữ chuẩn tỷ lệ và vị trí.
2. **Text Augmentation (Thay thế ký tự phổ biến bằng ký tự hiếm):**
   - Tỷ lệ thay thế ký tự hiện tại: $p\_{\\text{swap}}(c) = \\alpha \\cdot r(c)$ với $r(c) = \\frac{f(c)}{\\max\_j f(j)}$ và $\\alpha = 0.4$.
   - Ký tự mới được chọn dựa trên trọng số $p(c\_{\\text{new}} = j) \\propto 1 - r(j)$.
   - Ví dụ: Chuỗi ban đầu `"Orval"` được biến đổi thành `"Orv5l"` ở transcript yêu cầu sinh, tạo cơ hội cho Generator tập viết ký tự hiếm.
3. **HTR Regularization (Augmentation cho bộ nhận dạng):**
   - Áp dụng biến đổi nhẹ (xoay, biến dạng đàn hồi, noise, erosion/dilation) lên ảnh thật đưa vào mạng HTR.
   - Giúp HTR nhận diện được ký tự hiếm ở nhiều biến thể nét khác nhau, tránh truyền gradient sai lệch cho Generator.
4. **Discriminator Random Crop (Chống đường tắt nội dung):**
   - Sau khi thay thế ký tự hiếm, Generator sinh ra nhiều từ "lạ". Discriminator dễ học đường tắt: *từ nào lạ thì là ảnh giả*.
   - Giải pháp: Random crop 30% trường hợp cả ảnh thật và ảnh sinh (chiều rộng 64–128 pixel, giữ nguyên chiều cao). Việc này ép Discriminator phải đánh giá chất lượng nét chữ cục bộ thay vì cấu trúc từ.

---

## 5. Đánh Giá Kết Quả & Hạn Chế

### 5.1 So sánh CER (%) trên các tập dữ liệu (Đánh giá bằng TrOCR)

| Mô hình | Từ IAM chứa ký tự hiếm | Tập Balanced | Chuỗi ký tự ngẫu nhiên |
| --- | --- | --- | --- |
| **HWT** | 6.98% | 16.68% | 82.52% |
| **VATr** | 5.73% | 13.07% | 70.75% |
| **VATr++** | **2.34%** | **6.54%** | **63.89%** |

### 5.2 Các hạn chế cần chú ý

1. **Glyph $\\neq$ Khả năng viết:** Nhận được visual archetype chỉ cung cấp thông tin hình học đầu vào, Generator vẫn cần dữ liệu thực hành để học cách biểu diễn nét viết.
2. **Mức độ từ (Word-level) vs. Dòng (Line-level):** Huấn luyện chủ yếu ở cấp độ từ. Khi đánh giá sinh toàn bộ dòng text, VATr++ chưa thể hiện ưu thế rõ rệt so với VATr gốc.
3. **Cấu trúc chữ có dấu:** Cả hai bài báo chưa giải quyết tường minh bài toán phân rã thân chữ, dấu phụ và quy tắc bố trí vị trí dấu (quan trọng cho tiếng Việt).

---

## 6. Đề Xuất Hướng Kiểm Tra Cho Tiếng Việt (Chữ `Ô`, `Ứ`, `Ắ`,...)

Khi mô hình gặp lỗi với các ký tự tiếng Việt có dấu hoặc ký tự hiếm, cần phân lập 3 nguyên nhân chính:

```
                      ┌─── 1. Khả năng biểu diễn (Representation)
                      │    Glyph chưa truyền đủ thông tin cấu trúc chữ + dấu.
                      │
Kiểm tra nguyên nhân ─┼─── 2. Tần suất huấn luyện (Data Schedule)
                      │    Ký tự hiếm không được yêu cầu sinh đủ nhiều.
                      │
                      └─── 3. Tín hiệu phản hồi (Auxiliary Loss Signal)
                           HTR hoặc Discriminator đánh giá sai các mẫu hiếm.

```

- **Hướng khắc phục 1:** Cải tiến visual archetype (nâng độ phân giải glyph hoặc phân rã explicit thân chữ + dấu phụ).
- **Hướng khắc phục 2:** Áp dụng Text Augmentation theo công thức của VATr++ để tăng tần suất các từ chứa `Ô`, `Ứ`, `Ắ` trong transcript huấn luyện.
- **Hướng khắc phục 3:** Áp dụng Random Crop cho Discriminator và Augmentation cho HTR để tránh hiện tượng phạt nhầm ký tự hiếm.
