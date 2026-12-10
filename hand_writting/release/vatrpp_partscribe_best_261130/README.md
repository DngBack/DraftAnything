# Gói phát hành: VATr++ và PartScribe, checkpoint tốt nhất (30/11/2026)

Gói này chạy độc lập để sinh chữ viết tay tiếng Việt theo phong cách của một người viết. Bên trong có trọng số chỉ dùng cho inference, config, code inference, và bộ ảnh reference style lấy từ tập train của từng model.

- Hướng dẫn tích hợp vào ứng dụng: **[INTEGRATION.md](INTEGRATION.md)**.
- Gói không cần repo gốc, dữ liệu HDF5 hay mạng. Đã kiểm tra bằng `python -I`.

## Hai model

| | VATr++ | PartScribe v3 |
|---|---|---|
| Checkpoint gốc | `VATr-pp/runs/component176500_pnl_bs8_img50_query50_100000steps/train/checkpoint_100000.pth` | `PartScribe/runs/gen_vn_nfd_v3/snap_350000.pt` |
| Bước | 100.000 (fine-tune từ component 176.500, có thêm PNL) | 350.000 (bản chốt `docs/final_v3_350k.json`) |
| Trọng số trong gói | Chỉ Generator G, 39,8M tham số | Chỉ trọng số EMA (48,5M tham số) + VAE |
| Kiến trúc | GAN, Transformer với query glyph Unifont | Rectified flow DiT trên latent VAE, nội dung biểu diễn bằng thành phần NFD |
| Ảnh ra | Cao 32 px, mỗi ký tự rộng 16 px | Cao 32 px, độ rộng do model dự đoán |
| Tốc độ (14 từ, GPU) | 0,10 s, 200 MiB | 1,31 s, 657 MiB (50 bước Euler) |
| Tốc độ (14 từ, CPU 8 luồng) | 0,21 s | 43 s |

Mỗi model có 16 style mẫu. Code inference của gói được so với code gốc của repo trên checkpoint gốc: với cùng input, ảnh ra **giống nhau từng pixel** (max abs diff = 0, trên 4 từ có dấu và chữ hoa, cho cả hai model).

## Cấu trúc thư mục

```
vatrpp_partscribe_best_261130/
├── README.md, INTEGRATION.md, requirements.txt, SHA256SUMS
├── vatrpp/
│   ├── code/vatrpp_infer.py       # API + CLI
│   ├── code/models, util, data/   # code VATr-pp vendored, không sửa
│   ├── weights/vatrpp_G_step100000.pth
│   ├── assets/unifont.pickle      # glyph cho query (bắt buộc)
│   ├── config/train_config.json   # config train gốc
│   ├── config/model_config.json   # config kiến trúc + nguồn gốc trọng số
│   ├── reference_styles/<style_id>/00..14.png + meta.json, index.json
│   ├── previews/reference_styles.png
│   └── LICENSE_VATr.txt           # MIT, của VATr gốc
├── partscribe/
│   ├── code/partscribe_infer.py   # API + CLI
│   ├── code/partscribe/           # module cần cho inference, không sửa
│   ├── weights/partscribe_nfd_v3_350k_ema.pt, vae_vn32.pt
│   ├── config/train_config.json, vae_config.json, model_config.json
│   ├── config/final_v3_350k.json  # quyết định chốt v3 và toàn bộ số liệu
│   ├── reference_styles/…, previews/…
├── examples/compare_{line,name,mixed}.png   # 16 style × 2 model
└── tools/
    ├── export_weights.py          # cách tạo trọng số từ checkpoint gốc
    ├── export_report.json         # SHA-256 của nguồn và file xuất
    ├── build_reference_styles.py  # cách chọn ảnh style
    └── selftest.py                # kiểm thử nhanh + sinh examples/
```

## Chạy nhanh

```bash
pip install -r requirements.txt        # hoặc dùng sẵn VATr-pp/.venv-infer trên máy nội bộ
python -I tools/selftest.py            # kiểm tra và sinh lại examples/

python vatrpp/code/vatrpp_infer.py --style vatrpp/reference_styles/vnondb_w007 \
    --text "Tiếng Việt rất đẹp" --out out/vatrpp.png
python partscribe/code/partscribe_infer.py --style partscribe/reference_styles/vnondb_w007 \
    --text "Tiếng Việt rất đẹp" --out out/partscribe.png
```

## Bộ reference style

Ảnh được lấy từ **tập train** của chính model, mỗi style gồm 15 ảnh của **một người viết**. Ảnh xám, cao 32 px, mực tối trên nền trắng, rộng ≤ 192 px nên không bị co ngang khi đưa vào model.

| Nhóm | style_id | Ghi chú |
|---|---|---|
| VNOnDB (6) | `vnondb_w007 w017 w040 w046 w048 w082` | Render từ nét online, nền sạch. **Nên dùng mặc định** |
| ViHTGen (6) | `vihtgen_w106 w134 w156 w193 w289 w294` | Ảnh scan phiếu, có nền xám và đường kẻ. Model tái tạo cả đường kẻ |
| PNL (4) | `pnl_nv01 nv02 nv10 nv22` | Gần như toàn chữ IN HOA có dấu |

- Hai model dùng **cùng người viết**. Với VNOnDB và ViHTGen là cùng chỉ số ảnh và pixel giống hệt nhau trong dữ liệu train của hai model. Với PNL là cùng transcript; nguồn ảnh PNL của hai model được đóng gói riêng, nhưng kết quả ở đây cũng trùng nhau.
- Cách chọn: seed 20261130, xem `tools/build_reference_styles.py`. PartScribe dùng tập train **sau khi đã áp protocol giữ lại v1**, và không dùng 5 người viết PNL test (NV08/09/14/16/19).
- `meta.json` trong mỗi thư mục ghi transcript và chỉ số nguồn của từng ảnh.

## Số liệu đã có (không đo lại trong gói này)

**PartScribe v3 350k**, nguồn `partscribe/config/final_v3_350k.json`, trên val:

- Chuẩn: FID 16,47, HWD 0,866, CER 2,77%.
- Ký tự bị giữ lại: `pair_ok` C1+C2 = 0,823.
- IN HOA, 5 người viết PNL test: HWD 0,685, CER 6,83%.

**VATr++ 100k**, nguồn `VATr-pp/docs/261124_report_01_…`, §3.2, chấm bằng OCR proxy:

- Benchmark IN HOA: CER 19,06% → **13,20%**, exact (không phân biệt hoa/thường) 51,6% → 75,5%.
- **Đánh đổi:** chữ thường và từ phổ biến kém đi. Trên panel cũ, CER 12,69% → 21,58%; nhóm chữ thường 4,42% → 14,64%.
- Benchmark IN HOA trùng 115/144 từ với dữ liệu PNL.
- Bảng metric chuẩn (FID/HWD) trong repo chỉ có VATr++ 175,5k và 250k, **không có run 100k này**.

## Hạn chế cần biết

- **Độ cao 32 px** cho cả hai model, do dữ liệu tiếng Việt chỉ có 32 px. Khi cần hiển thị lớn, phải upscale.
- **Ký tự:** chỉ nhận ký tự thuộc alphabet 207 ký tự (kể cả khoảng trắng) (chữ Việt hoa/thường, số, ` %()+,-./:=`). Ký tự ngoài alphabet báo lỗi, không bị bỏ qua.
- **VATr++ 100k:**
  - Yếu với chữ thường (xem trên).
  - Style ít thay đổi giữa các người viết.
  - Ký tự hoa đứng riêng (`Ễ Ỡ Ắ Ự Ỹ`) gần như luôn sai.
- **PartScribe v3:**
  - Dấu nặng của `ẹ` (ký tự bị giữ lại) vẫn thường mất.
  - Chữ IN HOA ít khác biệt giữa các người viết hơn ảnh thật.
  - Chậm hơn VATr++ khoảng 13 lần trên GPU.
- Mọi số liệu đều đo trên val hoặc trên người viết PNL giữ lại. Tập test tiếng Việt vẫn niêm phong.

## Nguồn gốc và kiểm tra toàn vẹn

- `tools/export_report.json` ghi SHA-256 của checkpoint gốc và file xuất.
  - SHA của PartScribe đã khớp với `final_v3_350k.json` trước khi xuất.
  - VATr++: nguồn `9d026577…42d7`.
- Kiểm tra mọi file: `sha256sum -c SHA256SUMS`.
- Code trong `vatrpp/code/{models,util,data}` và `partscribe/code/partscribe` được copy nguyên từ repo (nhánh `research/partscribe`, ngày 30/11/2026). Chỉ `*_infer.py` và `tools/` là viết mới.
