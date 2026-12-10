"""English versions of the report figures, for the preprint.

Runs paper/make_figures.py (plots) and paper/make_gen_figures.py (GPU samples) with their labels
translated and their output redirected to paper/preprint/figures. The figure logic is not copied.

    python paper/preprint/make_figures_en.py [plots] [gen]     (from hand_writting/PartScribe)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
OUT = HERE / 'figures'

PLOTS = {
    "'+ 42 chữ hoa có dấu khác: 0 ảnh trong train VN\\n(không có trên trục; ví dụ Ễ, Ê, Ộ)'":
        "'+ 42 other accented capitals: 0 images in VN training\\n(not on the axis; e.g. Ễ, Ê, Ộ)'",
    "'100 bước'": "'100 steps'",
    "'CER (%) ↓  (độ đọc đúng)'": "'CER (%) ↓  (legibility)'",
    "'HWD ↓  (độ giống writer)'": "'HWD ↓  (writer similarity)'",
    "'L1 biên (Sobel)'": "'L1 edges (Sobel)'",
    "'L1 tái tạo'": "'L1 reconstruction'",
    "'bước (nghìn)'": "'step (thousands)'",
    "'bước train (nghìn)'": "'training step (thousands)'",
    "'bản chốt\\nv3 350k'": "'final\\nv3 350k'",
    "'bị giữ lại (0 ảnh train)'": "'held out (0 training images)'",
    "'char (mọi mốc)'": "'char (all checkpoints)'",
    "'chấm dưới\\n(n = 32)'": "'dot below\\n(n = 32)'",
    "'chữ hoa'": "'uppercase'",
    "'chữ thường'": "'lowercase'",
    "'cột latent (4 px mỗi cột)'": "'latent column (4 px each)'",
    "'cột tính từ mép phải (0 = cột cuối)'": "'column from right edge (0 = last)'",
    "'dấu ở trên\\n(n = 151)'": "'upper mark\\n(n = 151)'",
    "'dữ liệu (t = 0)'": "'data (t = 0)'",
    "'flow loss (trung bình 5k bước)'": "'flow loss (5k-step mean)'",
    "'ký tự (key)'": "'character (key)'",
    "'loss phụ của style g'": "'auxiliary losses on g'",
    "'mặc định'": "'default'",
    "'nhiễu (t = 1)'": "'noise (t = 1)'",
    "'số lần xuất hiện trong train\\n(sau khi giữ lại)'": "'occurrences in training\\n(after hold-out)'",
    "'thật vs thật'": "'real vs real'",
    "'trước khi sửa'": "'before fix'",
    "'sau decode_generated'": "'after fix'",
    "'tần suất tự nhiên (ablation)'": "'natural frequency (ablation)'",
    "'tỉ lệ vẫn \"đọc ra dấu\"\\nsau khi xóa dấu khỏi ảnh thật'": "'rate of reading an erased\\nmark from a real image'",
    "'tự nhiên'": "'natural'",
    "'v2 (sửa mép)'": "'v2 (edge fix)'",
    "'v2a: ghép từ lệch dòng'": "'v2a: misaligned word joining'",
    "'v3 (+ chữ hoa PNL)'": "'v3 (+ PNL capitals)'",
    "f'{len(letters)} chữ cái có trong train, xếp theo tần suất giảm dần'":
        "f'{len(letters)} letters present in training, by decreasing frequency'",
    "'độ đúng ký tự giữ lại C1+C2'": "'held-out accuracy, C1+C2'",
    "'độ đậm trung vị theo cột (0–255)'": "'median column intensity (0–255)'",
    "'ảnh thật'": "'real images'",
    "'VATr++\\n175,5k'": "'VATr++\\n175.5k'",
    "'content 4,5'": "'content 4.5'", "'style 1,0'": "'style 1.0'", "'style 2,5'": "'style 2.5'",
}
GEN = {
    "'char, có dấu'": "'char, with marks'",
    "'nfd, bỏ dấu'": "'nfd, marks stripped'",
    "'nfd, có dấu'": "'nfd, with marks'",
    "'x_t (giải mã)'": "'x_t (decoded)'",
    "'ước lượng x₀'": "'x̂₀ estimate'",
    "'ảnh mẫu (1/15)'": "'style'",
}


def load(path, table, name):
    src = path.read_text()
    for a, b in table.items():
        assert a in src, f'{path.name}: label not found: {a}'
        src = src.replace(a, b)
    src = src.replace("OUT = ROOT / 'paper' / 'figures'", f"OUT = Path({str(OUT)!r})")
    src = src.replace("if __name__ == '__main__':", "if False:")
    ns = {'__name__': name, '__file__': str(path)}
    exec(compile(src, str(path), 'exec'), ns)
    return ns


def plots():
    ns = load(PAPER / 'make_figures.py', PLOTS, 'plots_en')
    for f in ('fig_training', 'fig_heldout', 'fig_std', 'fig_sweep', 'fig_edge', 'fig_ocr_gate',
              'fig_align_bias', 'fig_data'):
        ns[f](); print('ok', f, flush=True)


def gen():
    ns = load(PAPER / 'make_gen_figures.py', GEN, 'gen_en')
    vae, vstate = ns['load_vae'](ns['ROOT'] / 'runs/vae_vn32/final.pt', ns['DEV'])
    models = {a: ns['load'](a)[0] for a in ('nfd', 'char')}
    st = ns['load']('nfd')[1]
    ds = ns['load_vn'](str(ns['VATR'] / 'files/vietnamese/manifest.json'), str(ns['ROOT'] / 'data/vn'), 'val',
                       apply_holdout=True)
    bt = ns['Batcher'](ds, lambda t: True, n_support=15, support_width=st['meta'].get('support_width'), seed=0)
    h = vstate['height']
    ns['fig_pairs'](models, bt, vae, h); print('ok pairs', flush=True)
    ns['fig_styles'](models, bt, vae, h); print('ok styles', flush=True)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ['plots', 'gen']
    if 'plots' in which:
        plots()
    if 'gen' in which:
        gen()
