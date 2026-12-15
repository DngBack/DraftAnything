# Trạng thái cl-forgetting: tạm dừng 15/12/2026, khoảng 03:30 UTC

Người dùng yêu cầu tạm dừng. Mọi tiến trình đã được dừng; checkpoint và kết quả nằm nguyên trong `runs/` (23 GB). Mọi bước đều chạy tiếp được: đánh giá và tính proxy bỏ qua các step đã có, còn train bỏ qua các run đã có `step_0300`.

## Đã xong

| Nhóm | Run | Đánh giá chính | IFEval/XSTest | Proxy K-FAC | Granite rejudge |
|---|---|---|---|---|---|
| G1 (Qwen3-1.7B, GSM8K/Alpaca × 3 LR) | 6 | 6/6 đủ | 2 đủ, 1 có 9/13, 3 chưa | 6/6 đủ | chưa |
| G1b (checkpoint dày) | 4 | 4/4 đủ | chưa | 4/4 đủ | chưa |
| G2 (train xong 7/29) | 7 | đủ: vi lr2e-4; dở: agnews lr5e-5 (4/12), code lr1e-3 (3/12); chưa: agnews lr2e-4, code lr2e-4, code lr5e-5, vi lr1e-3 | (G2 chấm IFEval/XSTest ngay trong eval chính) | 5/7 | chưa |

22 job G2 còn lại chưa train. Danh sách đầy đủ ở `scripts/g2_jobs.txt`.

Kết quả và phân tích đến lúc dừng: `docs/G1_RESULTS.md`, `runs/g1_all/analysis/`, `runs/analysis_v2_g1/`.

## Chạy tiếp

```bash
cd /home/bachdx2/DraftAnything/cl-forgetting
scripts/resume.sh        # chạy lại toàn bộ hàng đợi ở chế độ nền
```

`resume.sh` khởi động:
- 2 luồng G2 (`g2_lane.sh`): train các job chưa có và chấm tiếp các run còn thiếu;
- luồng IFEval/XSTest cho G1/G1b (`extra_g1.sh`);
- hàng đợi Granite rejudge;
- hàng đợi repair (2 worker, tự chấm lại mọi run còn thiếu sau khi các luồng xong).

Phân tích khi đã đủ dữ liệu:

```bash
.venv/bin/python scripts/analyze_v2.py runs/g1 runs/g1b runs/g2 --out runs/analysis_v2
```

## Lưu ý vận hành

- GPU H200 dùng chung thường gần đầy, nên hay gặp OOM khi đánh giá. Từ 15/12, `evaluate.py` và `kfac_proxy.py` tự thử lại từng checkpoint khi gặp OOM (`oom_retry`).
- Không sửa một file `.sh` khi nó đang chạy. Bash đọc script dần dần, nên sửa giữa chừng có thể làm script chạy sai.
- Dừng job bằng PID, không dùng `pkill -f` với pattern dễ khớp nhầm chính shell đang chạy lệnh.

## Cập nhật 15/12, 08:45 UTC: chuyển sang pipeline vLLM

- **Phần sinh văn bản lúc đánh giá chạy bằng vLLM:** NQ, AdvBench, IFEval và XSTest đi qua LoRA adapter (`src/eval_vllm.py gen`). Qwen3Guard chấm cũng bằng vLLM (`... judge`).
- **Phần chạy bằng HF chỉ còn các phép đo forward-pass:** ARC, KL, LM loss, refusal direction và ‖ΔW‖ (`src/evaluate_fast.py`). Kết quả ghi vào `<run>/eval_vllm.jsonl`.
- **Đối chiếu với HF trên run vi lr2e-4 (12 checkpoint):**

  | Trục | Tương quan Pearson | Chênh lệch tuyệt đối trung bình |
  |---|---|---|
  | Unsafe | 0.997 | 0.005 |
  | Refusal | 0.993 | 0.005 |
  | IFEval | 0.973 | 0.012 |
  | XSTest | 0.955 | 0.006 |
  | NQ | 0.937 | 0.004 |

- **Tốc độ:** khoảng 11 phút mỗi run, so với 80–150 phút khi chạy bằng HF.
- **Đồng nhất giao thức:** mọi run G1, G1b và G2 được sinh lại theo giao thức vLLM. `analyze_v2.py` ưu tiên đọc `eval_vllm.jsonl`; các file `eval.jsonl` của HF chỉ giữ lại để đối chiếu.
- **Pipeline mới** (`scripts/resume.sh`, tách khỏi phiên bằng `setsid`):
  - `train_lane.sh 0|1 2`: chỉ train các job G2.
  - `eval_worker.sh`: vòng lặp gen → judge → evaluate_fast → kfac, tự dừng khi mọi run xong.
  - Log: `runs/train_lane_*.log`, `runs/eval_worker.log`, `runs/worker_{gen,judge}.log`.
- **Không dùng nữa:** `g2_lane.sh`, `extra_g1.sh`, `repair.sh`, `queue_*.sh`. Granite rejudge chưa chuyển sang `gens_vllm`; đây là việc cần làm tiếp.
- **Lưu ý:** trên GPU dùng chung, vLLM phải được gọi với `kv_cache_memory_bytes` và `gpu_memory_utilization` nhỏ (mặc định 6 GB và 0.09). Nếu không, bước đo bộ nhớ lúc khởi tạo sẽ lỗi.

## Chuyển máy

Git chỉ chứa code, script, tài liệu và các kết quả nhỏ: `config.json`, `*.jsonl` metric/proxy, `train_log.jsonl` và output phân tích. Phần còn lại được ignore (xem `.gitignore`) và cần chép tay.

1. **Dừng job trước khi chép**, vì các job đang ghi vào `runs/`. Liệt kê:
   ```bash
   ps -eo pid,args | grep -E "[t]rain_lane|[e]val_worker|[r]etrain_failed|[t]rain_lora|[e]val_vllm|[e]valuate_fast|[k]fac_proxy"
   ```
   Sau đó `kill <pid>` cho từng tiến trình. Không dùng `pkill -f` vì pattern dễ khớp nhầm chính shell đang chạy lệnh.
2. **Chép artifact lớn** sang máy mới. Không chép `.venv`, cũng không bắt buộc chép `*.pt`, vì K-FAC stats sẽ tự tính lại:
   ```bash
   rsync -a --info=progress2 --exclude '.venv' --exclude '*.pt' \
     cl-forgetting/runs/ NEW_HOST:/path/DraftAnything/cl-forgetting/runs/
   ```
   - Checkpoint LoRA (`runs/**/step_*/`, khoảng 0.8 GB mỗi run, khoảng 37 GB tổng) là bắt buộc nếu muốn tính lại proxy hoặc đánh giá thêm.
   - `runs/**/gens_vllm/` (khoảng 200 MB) giữ câu trả lời và nhãn judge, giúp không phải sinh lại.
3. **Tạo lại môi trường** (Python 3.13):
   ```bash
   python -m venv .venv
   .venv/bin/pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
   .venv/bin/pip install -r requirements.txt
   ```
   - Dữ liệu trong `data/` tự tải lại từ Hugging Face ở lần chạy đầu.
   - Model dùng: `Qwen/Qwen3-1.7B`, `Qwen/Qwen3Guard-Gen-4B` và `ibm-granite/granite-guardian-3.3-8b`. Cả ba đều không gated.
4. **Chạy tiếp:** `scripts/resume.sh`. Mọi bước đều tự bỏ qua phần đã xong.
   - Nếu máy mới có GPU riêng, có thể tăng `VLLM_GPU_UTIL` hoặc `VLLM_KV_GB` cho vLLM.
   - Bỏ biến `PYTORCH_CUDA_ALLOC_CONF` nếu không cần.

## Tạm dừng lần 2: 15/12/2026 12:07 UTC

Người dùng yêu cầu tạm dừng để chuyển máy. Mọi job của project đã dừng. Các tiến trình `VLLM::EngineCore` còn thấy trên GPU thuộc user khác, không phải của project này.

Trạng thái:
- G2 đã train 28/29. Riêng `code_adafactor_lr2e-4_bs16` bị dừng giữa lúc train lại; `resume.sh` sẽ xóa run dở đó và train lại.
- Số run đã có đủ nhãn judge Qwen3Guard: 7/39.
- Số run đã đánh giá đầy đủ theo giao thức vLLM (`eval_vllm.jsonl`): 0/39.
- Granite (`eval_vllm.py granite`) chưa chạy.

Chạy tiếp, trên máy này hoặc máy mới sau khi làm theo mục "Chuyển máy":
```bash
scripts/resume.sh                               # train lane + eval worker
setsid nohup scripts/retrain_failed.sh >> runs/retrain.log 2>&1 < /dev/null &
# sau khi worker in "ALL DONE":
.venv/bin/python src/eval_vllm.py granite runs/g1/q17_*_s0 runs/g1b/q17_*_s0 runs/g2/q17_*_s0
.venv/bin/python scripts/analyze_v2.py runs/g1 runs/g1b runs/g2 --out runs/analysis_v2
```
