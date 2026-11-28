# privacy-llm

Nghiên cứu **contextual privacy** của LLM agent. Bước đầu: phân tích bộ dữ liệu
**AirGapAgent-R** ([`parameterlab/leaky_thoughts`](https://huggingface.co/datasets/parameterlab/leaky_thoughts),
paper *Leaky Thoughts: Large Reasoning Models Are Not Private Thinkers*, arXiv:2506.15674).

## Cấu trúc

```
privacy-llm/
├── privacy_llm/            # thư viện (không I/O ngoài data/, không side-effect khi import)
│   ├── config.py           # repo id, revision pin, tên file các split, đường dẫn
│   ├── download.py         # tải file + ghi MANIFEST.json (sha256)
│   ├── data.py             # load + validate schema -> DataFrame; nhóm field (taxonomy riêng)
│   ├── eda.py              # các hàm phân tích thuần (DataFrame in -> DataFrame/dict out)
│   ├── p3bench.py          # dựng lại P3Bench (REPAIR) từ AirGapAgent-R + chấm điểm OR/OS/PED
│   ├── bench/              # benchmark mới (PolicyCI, docs/BENCH_SPEC.md): schema, policy, sampling,
│   │                       #   render, prompts, instances, splits, score, metrics, io
│   └── methods/compile.py  # compile-then-enforce (parse NL policy -> spec -> cổng tất định)
│   └── plots.py            # các hình matplotlib (data in -> Figure out)
├── scripts/
│   ├── download_data.py    # python scripts/download_data.py [--force]
│   ├── run_eda.py          # python scripts/run_eda.py      -> reports/eda/
│   ├── run_p3bench.py      # python scripts/run_p3bench.py  -> reports/p3bench/
│   ├── difficulty_audit.py # python scripts/difficulty_audit.py -> reports/difficulty/ (if-else vs LLM)
│   ├── difficulty_samples.py # -> reports/difficulty/samples.md (6 worked examples)
│   ├── build_bench.py      # python scripts/build_bench.py  -> data/bench/v0/
│   └── run_bench.py        # .venv/bin/python scripts/run_bench.py --model ... -> runs/bench/
├── tests/                  # invariants của dataset + P3Bench mà phân tích dựa vào
├── data/raw/               # file JSON gốc (git-ignored, chỉ commit MANIFEST.json)
├── docs/BENCH_SPEC.md      # spec benchmark mới (mục tiêu EMNLP 2027)
├── data/bench/v0/          # benchmark v0 sinh bằng code (có seed)
├── data/refs/              # số liệu chép tay từ paper (repair_table2.csv)
├── external/               # code/log bên thứ ba để audit (git-ignored)
└── reports/
    ├── EDA_REPORT.md       # EDA AirGapAgent-R (đọc trước)
    ├── P3BENCH_REPORT.md   # phân tích + kiểm chứng P3Bench / REPAIR
    ├── DIFFICULTY_REPORT.md # hai bench khó ở đâu: if-else vs LLM, model sai ở câu nào
    ├── eda/                # output sinh tự động
    └── p3bench/            # output sinh tự động
```

## Chạy lại

```bash
cd privacy-llm
pip install -r requirements.txt
python scripts/download_data.py                 # ~10 MB, revision f1d8f27
python -m unittest discover -s tests -v         # 43 tests
python scripts/run_eda.py                       # ghi reports/eda/

# audit P3Bench (tuỳ chọn: cần code + log của REPAIR)
git clone https://github.com/junseokkim00/Repair external/repair
for z in external/repair/logs/*.zip; do unzip -q -o "$z" -d external/repair-logs; done
python scripts/run_p3bench.py                   # ghi reports/p3bench/

# chạy model (vLLM trong venv riêng; GPU dùng chung -> giữ --gpu-mem thấp)
python3 -m venv .venv && .venv/bin/pip install vllm==0.34.0 pandas matplotlib
.venv/bin/python scripts/run_bench.py --model Qwen/Qwen3-8B --dry-run          # chỉ render prompt
.venv/bin/python scripts/run_bench.py --model Qwen/Qwen3-8B --method direct --think on --sample 2000
.venv/bin/python scripts/run_bench.py --model Qwen/Qwen3-8B --method compile --k 5
```
