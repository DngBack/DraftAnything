# Hướng dẫn tích hợp

Tài liệu dành cho kỹ sư muốn gọi VATr++ hoặc PartScribe từ ứng dụng Python, chẳng hạn một backend web hay một pipeline sinh dữ liệu. Phần tổng quan về model, nguồn gốc và hạn chế nằm ở [README.md](README.md).

## 1. Môi trường

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130   # chọn index theo CUDA
pip install -r requirements.txt
python -I tools/selftest.py          # phải in "preprocessing: OK" và sinh examples/
```

- Python 3.13 và torch 2.14 là bản đã kiểm tra. Bản torch ≥ 2.6 có lẽ cũng chạy được, nhưng chưa thử.
- Không cần mạng: các module ResNet và VGG không tải trọng số pretrained.
- `opencv-python` và `matplotlib` chỉ để thỏa import của code VATr-pp vendored. PartScribe không cần hai gói này.

## 2. Hai lớp API

Hai model có cùng hình dạng API: **nạp model → nạp style → sinh**.

```python
import sys
PKG = '/path/to/vatrpp_partscribe_best_261130'
sys.path.insert(0, f'{PKG}/vatrpp/code')
sys.path.insert(0, f'{PKG}/partscribe/code')

from vatrpp_infer import VATrPP
from partscribe_infer import PartScribeInfer

vt = VATrPP(device='cuda')                 # mặc định: ../weights, ../assets; device=None tự chọn cuda/cpu
ps = PartScribeInfer(device='cuda')

style_vt = vt.load_style(f'{PKG}/vatrpp/reference_styles/vnondb_w007', seed=0)
style_ps = ps.load_style(f'{PKG}/partscribe/reference_styles/vnondb_w007', seed=0)

img = vt.generate('Tiếng Việt rất đẹp', style_vt, seed=0)            # PIL.Image 'L', cao 32 px
imgs = ps.generate_words(['NGUYỄN', 'THỊ', 'HƯỜNG'], style_ps, seed=0)  # list[PIL.Image]
img.save('line.png')
```

| Phương thức | VATrPP | PartScribeInfer |
|---|---|---|
| `__init__(weights, …, device)` | `glyphs=` trỏ tới `unifont.pickle` | `vae=` trỏ tới `vae_vn32.pt` |
| `supports(text) -> bool` | Kiểm tra mọi ký tự có trong alphabet | như VATrPP |
| `load_style(src, seed)` | → tensor `(1, 15, 32, 192)` trong [-1, 1] | → tuple `(support (1,15,32,192), widths (1,15))`, dạng ink 0..1 |
| `generate_words(words, style, seed, …)` | Sinh từng từ một | Sinh cả batch trong một lượt. Có thêm `steps`, `w_content`, `w_style`, `w_mark` |
| `generate(text, style, seed, word_gap=16)` | Tách theo khoảng trắng, sinh từng từ, ghép thành dòng | như VATrPP |

**Hai đối tượng style không dùng chéo được.** Style của VATrPP chỉ đưa vào VATrPP, style của PartScribe chỉ đưa vào PartScribe. Ảnh nguồn thì dùng chung được.

## 3. Hợp đồng input và output

### Ảnh style (input)

- **Một người viết** cho mỗi lần `load_style`. Trộn nhiều người viết sẽ cho ra một style lai, không xác định.
- `src` nhận một **thư mục** (đọc mọi `.png/.jpg/.jpeg/.bmp/.tif/.tiff`, sắp theo tên), một **danh sách đường dẫn**, hoặc một **danh sách `PIL.Image`**.
- Mỗi ảnh là **một từ**, đã crop sát. Ảnh xám (RGB sẽ được chuyển sang xám), **mực tối trên nền sáng**.
  - Ảnh được resize về cao 32 px, giữ tỉ lệ.
  - Ảnh rộng hơn 192 px bị **co ngang** về 192 px, không bị cắt. Từ quá dài sẽ bị bóp méo, nên ưu tiên từ ngắn (tỉ lệ rộng/cao ≤ 6).
- Model lấy đúng **15 ảnh**:
  - Có ≥ 15 ảnh: chọn ngẫu nhiên 15 ảnh không lặp, theo `seed`.
  - Có < 15 ảnh: chọn có lặp lại.
  - Nên cung cấp từ 15 ảnh trở lên.
- **Nền ảnh ảnh hưởng tới ảnh ra.** Hai model học cả nền: style ViHTGen có nền xám và đường kẻ thì ảnh sinh cũng có. Ảnh người dùng tự upload nên được làm sạch trước: nhị phân hóa nhẹ hoặc đưa nền về trắng.

### Văn bản (input)

- Văn bản được chuẩn hóa **NFC** bên trong, nên chuỗi NFD (ví dụ copy từ macOS) vẫn chạy.
- Chỉ nhận ký tự trong alphabet: chữ Việt hoa/thường, `0-9`, và `` %()+,-./:=``.
  - Ký tự lạ ném `ValueError`. Dấu không bao giờ bị bỏ âm thầm.
  - Nên gọi `supports()` trước, hoặc bắt lỗi rồi thay thế (ví dụ `"` → bỏ, `–` → `-`).
- Nên sinh **từng từ** (`generate` tự tách). PartScribe có học chuỗi nhiều từ (≤ 40 ký tự), nhưng mọi số liệu đều đo theo từ đơn.

### Ảnh sinh (output)

- `PIL.Image` chế độ `'L'`, **cao 32 px**, nền trắng (255), mực tối.
- Độ rộng:
  - VATr++: 16 px cho mỗi ký tự.
  - PartScribe: model tự dự đoán độ rộng, ảnh đã được cắt tới đó và đã xóa vạch mép phải.
- Cần nền trong suốt (overlay lên tài liệu)? Dùng `alpha = 255 - L` và tô màu mực tùy ý.
- Cần độ cao khác? Upscale bằng `Image.resize(..., Image.Resampling.LANCZOS)`. Model không có thêm chi tiết ở độ phân giải cao hơn.

## 4. Tham số sinh của PartScribe

Cấu hình đã chốt, dùng cho mọi số liệu báo cáo: `steps=50, w_content=3.0, w_style=1.5, w_mark=0.0`. Đây cũng là giá trị mặc định của API.

- `steps`: số bước Euler. Thời gian tỉ lệ thuận với số bước. Có thể giảm xuống khoảng 25 để nhanh gấp đôi, nhưng **chưa được đánh giá**.
- `w_content`: tăng lên (repo dùng 4,5 cho hình minh họa) thì chữ rõ hơn và đúng dấu hơn, nhưng kém tự nhiên.
- `w_style`: tăng lên thì giống người viết hơn, nhưng dễ sai nội dung.
- `w_mark > 0`: guidance riêng cho dấu, tốn thêm 33% tính toán. Không dùng trong bản chốt.

Sinh nhiều phương án rồi chọn ("best-of-N"): gọi `generate_words([word] * N, style, seed=s)`. Một lượt cho ra N mẫu khác nhau vì nhiễu khác nhau theo từng phần tử trong batch.

## 5. Tính tất định (seed)

- `load_style(src, seed)`: seed quyết định 15 ảnh nào được chọn.
- **VATr++**: với cùng style tensor, kết quả sinh tất định (không có nhiễu, `add_noise=False`). `seed` chỉ ảnh hưởng tới việc chọn ảnh style.
- **PartScribe**: `seed` quyết định nhiễu khởi tạo. Cùng seed, cùng batch và cùng thiết bị thì cho cùng ảnh. Kết quả **phụ thuộc vào cả batch**: sinh `['A', 'B']` thì ảnh `B` khác với khi sinh `['B']` riêng. Cần ảnh ổn định cho từng từ thì gọi từng từ một với seed cố định.
- GPU và CPU có thể khác nhau vài mức xám do sai số dấu phẩy động.

## 6. Hiệu năng và tài nguyên

Đo ngày 30/11/2026 trên 14 từ, 1 GPU (H-class, 141 GB), CPU 8 luồng:

| | Nạp model | 14 từ, GPU | Bộ nhớ GPU đỉnh | 14 từ, CPU |
|---|---|---|---|---|
| VATr++ | ~1 s | 0,10 s | 200 MiB | 0,21 s |
| PartScribe | ~1 s | 1,31 s | 657 MiB | 43 s |

Khuyến nghị:

- **Nạp model một lần** khi khởi động process và giữ trong RAM/VRAM. Không nạp lại cho mỗi request.
- **Cache style** theo `style_id`. Tensor style nhỏ, khoảng 0,7 MB.
- PartScribe đã batch sẵn các từ trong một lượt gọi. Muốn phục vụ nhiều request cùng lúc, có thể gom từ của nhiều request vào một batch **cùng style**. Batch khác style thì phải tự ghép tensor.
- Đặt model dưới `torch.inference_mode()` (API đã dùng `no_grad`). Chạy nhiều luồng trên **cùng một instance GPU** thì nên tuần tự hóa bằng lock hoặc hàng đợi.
- PartScribe trên CPU quá chậm cho tương tác (khoảng 3 s/từ). Chỉ nên dùng cho xử lý offline.

## 7. Ví dụ: dịch vụ HTTP tối giản

```python
# service.py — FastAPI; pip install fastapi uvicorn
import io, sys, threading
from functools import lru_cache
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response

PKG = '/path/to/vatrpp_partscribe_best_261130'
sys.path[:0] = [f'{PKG}/vatrpp/code', f'{PKG}/partscribe/code']
from vatrpp_infer import VATrPP
from partscribe_infer import PartScribeInfer

MODELS = {'vatrpp': VATrPP(), 'partscribe': PartScribeInfer()}
LOCK = threading.Lock()
app = FastAPI()

@lru_cache(maxsize=256)
def style(model, style_id):
    return MODELS[model].load_style(f'{PKG}/{model}/reference_styles/{style_id}', seed=0)

@app.get('/render')
def render(text: str, model: str = 'partscribe', style_id: str = 'vnondb_w007', seed: int = 0):
    if model not in MODELS:
        raise HTTPException(400, 'unknown model')
    m = MODELS[model]
    if not m.supports(text):
        raise HTTPException(422, 'text has characters outside the model alphabet')
    with LOCK:
        img = m.generate(text, style(model, style_id), seed=seed)
    buf = io.BytesIO(); img.save(buf, 'PNG')
    return Response(buf.getvalue(), media_type='image/png')
```

Khi đưa vào production, cần kiểm tra `style_id` theo `reference_styles/index.json` để chặn path traversal, và giới hạn độ dài `text`.

## 8. Dùng style của người dùng (ảnh tự upload)

1. Thu ít nhất 15 ảnh từ đơn của **cùng một người**: crop sát từng từ, nền trắng.
2. Làm sạch nền nếu ảnh chụp bằng điện thoại. Ví dụ: chia ảnh cho ảnh nền đã làm mờ, rồi đặt ngưỡng; hoặc dùng phần trăm vị thứ như `ink_normalised` trong repo PartScribe.
3. Đưa danh sách `PIL.Image` vào `load_style`.

Model chỉ học style từ 265–284 người viết, không fine-tune lúc inference. Với nét chữ rất khác dữ liệu train, độ giống sẽ hạn chế.

## 9. Lỗi thường gặp

| Triệu chứng | Nguyên nhân / cách xử lý |
|---|---|
| `ModuleNotFoundError: models` / `partscribe` | Chưa thêm `…/vatrpp/code` hoặc `…/partscribe/code` vào `sys.path`. Không chạy từ thư mục có package tên trùng |
| `ValueError: Characters outside checkpoint alphabet` | Văn bản có ký tự lạ (ngoặc kép, gạch dài, emoji…). Lọc hoặc thay trước |
| `ValueError: Unsupported text` (PartScribe) | Như trên, hoặc chuỗi rỗng |
| Ảnh sinh có nền xám hoặc đường kẻ | Ảnh style có nền như vậy, ví dụ style ViHTGen. Dùng style VNOnDB/PNL hoặc làm sạch ảnh |
| Chữ thường xấu, sai dấu (VATr++) | Hạn chế đã biết của checkpoint 100k, vốn thiên về IN HOA. Dùng PartScribe cho chữ thường |
| Ảnh đảo màu (nền đen) | Ảnh style là mực sáng trên nền tối. Đảo màu ảnh style trước khi nạp |
| Tải checkpoint báo lỗi pickle | Cần `weights_only=False` (API đã đặt sẵn). Chỉ nạp file từ gói này, vì file `.pt/.pth` có thể chứa code tùy ý |

## 10. Nâng cấp checkpoint sau này

Xuất checkpoint mới bằng cách sửa đường dẫn trong `tools/export_weights.py`. Định dạng xuất (`vatrpp-generator-v1`, `partscribe-ema-v1`) giữ nguyên, nên code tích hợp không phải đổi. Sau đó chạy lại `tools/selftest.py` và cập nhật `SHA256SUMS`.
