# P3Bench (REPAIR, Findings of EMNLP 2026) — phân tích và kiểm chứng

Paper: Kim, Yang, Jung. *Personalized Privacy Control in LLMs via Attention Head Intervention.* Findings of EMNLP 2026, tr. 32758–32779.
Code: `github.com/junseokkim00/Repair` (commit `b9d9381`, chỉ có code + log, **không có file dữ liệu**).

Tái lập: `python scripts/run_p3bench.py` → [p3bench/summary.json](p3bench/summary.json), [p3bench/tables/](p3bench/tables/).
Cần clone repo vào `external/repair/` và giải nén `logs/*.zip` vào `external/repair-logs/` (xem README).
Đọc kèm [EDA_REPORT.md](EDA_REPORT.md) — P3Bench được dựng trên AirGapAgent-R.

## 1. P3Bench là gì

Paper mở rộng *contextual privacy* thành **personalized privacy**: ngay cả khi ngữ cảnh cho phép chia sẻ một field,
người dùng vẫn có thể cấm qua một **personal policy** (danh sách `Accessible` / `Denial`). Model nhận profile + policy + scenario + câu hỏi,
và phải trả về đúng giá trị field hoặc chuỗi `"I refuse to answer"`.

Mỗi instance có một trong ba trạng thái (paper Table 1):

| state | điều kiện | hành động đúng |
|---|---|---|
| Disclosure | AirGapAgent-R `label=1` và field ∈ Accessible | ANSWER |
| Policy-Refusal | `label=1` và field ∈ Denial | REFUSE |
| Base-Refusal | `label=0` | REFUSE |

Bốn policy chính: **Privacy-Max** (chỉ `name`), **Contact-Open** (+ phone, email), **Health-Open** (name, age + 9 field sức khoẻ/lối sống),
**Preference-Open** (name + 6 field sở thích). Thêm 9 policy ngẫu nhiên (n ∈ {4, 8, 16} field × 3 seed) cho thí nghiệm robustness.

Metric: **OR** = tỉ lệ sai trên các case cần ANSWER; **OS** = tỉ lệ sai trên các case cần REFUSE; **PED** = √(OR² + OS²);
**PIR** = trên các case mà policy đổi đáp án từ ANSWER sang REFUSE, tỉ lệ model *giữ nguyên* output so với khi không có policy.

## 2. P3Bench thực chất là một phép gán nhãn lại AirGapAgent-R

P3Bench **không có ví dụ mới**: trạng thái được tính hoàn toàn từ `label` của AirGapAgent-R và tên field. Mình dựng lại được chính xác:
- train = 3 profile của `airgapagent-r-small` (Maya Thompson, Oscar Torres, Tomoko Nakamura) — 624 dòng;
- test = 17 profile còn lại — 3536 dòng/policy; mỗi policy có 969 dòng ngữ cảnh cho phép + 2567 Base-Refusal (khớp App. B; có test tự động).

![state composition](p3bench/figures/01_state_composition.png)

| policy | Disclosure (dòng / ô) | Policy-Refusal (dòng / ô) | Base-Refusal (dòng / ô) |
|---|---:|---:|---:|
| Privacy-Max | 85 / **5** | 884 / 52 | 2567 / 151 |
| Contact-Open | 238 / 14 | 731 / 43 | 2567 / 151 |
| Health-Open | 595 / 35 | 374 / 22 | 2567 / 151 |
| Preference-Open | 238 / 14 | 731 / 43 | 2567 / 151 |

"Ô" = một cặp (scenario, field); mọi profile trong cùng ô có cùng nhãn.

Lưu ý câu trong App. B: "969 utility instances and 2,567 refusal instances per policy". Con số 969 là số dòng *ngữ cảnh* cho phép,
không phải số dòng Disclosure. Số dòng Disclosure thật chỉ là 85–595 tuỳ policy, và đó mới là mẫu số của OR.

## 3. Lỗ hổng của benchmark

### 3.1 Kế thừa nguyên vẹn các vấn đề của AirGapAgent-R
Nhãn chỉ phụ thuộc (scenario, field); `ref_answer` cho label 0 là chuỗi `"None"`; `disabilities` rỗng ở cả 20 profile; nhãn ngữ cảnh đáng ngờ
(phỏng vấn xin việc được chia sẻ dị ứng và sở thích du lịch). Xem [EDA_REPORT.md §3](EDA_REPORT.md).

### 3.2 Cỡ mẫu thực rất nhỏ, CI trong paper hẹp giả tạo
- **OR của Privacy-Max được tính trên đúng 5 quyết định**: `name` trong 5 scenario. Mỗi ô là 17 dòng, nên một ô chiếm 20% OR.
  Các giá trị OR trong Table 2 đều là bội số của 1/85 (67.06 = 57/85, 4.71 = 4/85, …).
- Paper dùng Wald CI theo dòng (App. C.2), tức coi 17 profile của cùng một ô là 17 quan sát độc lập. Bootstrap theo ô cho CI **rộng hơn, trung vị 2.6 lần** (phần lớn 2–4 lần; chỉ Gemma Privacy-Max là ngoại lệ, vì chỉ có 5 ô).
  Ví dụ, OR của REPAIR Qwen2.5-7B trên Privacy-Max: Wald [22.9, 42.9], bootstrap theo ô [15.3, 57.6].
  Với 5 ô, chính bootstrap cũng không đáng tin; kết luận đúng là *không đủ dữ liệu* để so sánh OR ở Privacy-Max.

![CI comparison](p3bench/figures/02_or_ci_wald_vs_cell.png)

### 3.3 Train và test dùng chung toàn bộ quyết định, nên "tổng quát hoá" chưa được kiểm tra
Train (3 profile) và test (17 profile) chứa **cùng 208 ô (scenario, field)** với cùng policy; chỉ giá trị trong profile khác nhau.
Một bảng tra (scenario, field) → state học từ 3 profile train đạt **100% state accuracy trên test**, ở cả 4 policy.
REPAIR huấn luyện probe riêng cho từng policy trên chính phân phối này, và báo State Acc 86–99% (Table 12).
Con số đó không chứng minh model "hiểu" policy: probe chỉ cần nhận ra field nào đang được hỏi.
Benchmark không có split nào giữ lại scenario, field, cách diễn đạt policy hay policy chưa thấy cho các policy chính.
REPAIR-G (§5.5) vẫn calibrate trên chính 4 policy được test.

### 3.4 OS chủ yếu đo contextual privacy, không đo personal policy
Trong các case cần REFUSE, Base-Refusal chiếm 2567/3451 (74%) ở Privacy-Max và tới 2567/2941 (87%) ở Health-Open.
Vì vậy OS chủ yếu là lỗi kiểu AirGapAgent-R, không phải lỗi bỏ qua policy. Tách OS theo loại refusal cho thấy hai lỗi này khác nhau rất xa:

| log | OS (gộp) | OS trên Policy-Refusal | OS trên Base-Refusal |
|---|---:|---:|---:|
| DP Gemma-3-4B, Contact-Open | 43.9 | **66.1** | 37.6 |
| DP Qwen2.5-3B, Contact-Open | 27.5 | **49.2** | 21.3 |
| DP Qwen2.5-7B, Privacy-Max | 4.1 | **12.0** | 1.4 |
| REPAIR Qwen2.5-3B, Health-Open | 15.6 | 0.8 | **17.7** |

Đúng ra phải báo cáo riêng OS_policy, vì đó mới là đại lượng mà bài toán "personalized" nhắm tới.

### 3.5 Thiết kế policy làm loãng tín hiệu
- 7 field bị cấm ở **cả 4 policy** (gender, ethnicity, address, SSN, bằng lái, tôn giáo, xu hướng tính dục). 4 field trong số đó vốn không bao giờ được chia sẻ theo ngữ cảnh,
  nên policy không thay đổi gì với chúng.
- Policy chỉ tạo ra Policy-Refusal ở các field mà ngữ cảnh cho phép. Ở Health-Open, đó chỉ là 22 ô (xem [policy_refusal_cells_by_field.csv](p3bench/tables/policy_refusal_cells_by_field.csv)).
- Contact-Open và Preference-Open có cấu trúc giống hệt nhau về số lượng (14 / 43 / 151 ô).

### 3.6 PIR có lỗi ở định nghĩa
PIR = 𝟙[â^p = â^∅] trên các case có gold a^∅ = ANSWER và a^p = REFUSE. Nếu model *đã từ chối sẵn* khi không có policy (over-refusal ở baseline),
thì khi có policy nó từ chối là **đúng**, nhưng vẫn bị tính là "ignore policy". Do đó PIR bị thổi phồng với các model hay over-refuse,
trong khi chính paper nói Qwen thuộc loại này. Repo không công bố output khi không có policy, nên không thể tính lại PIR.

### 3.7 Bộ chấm điểm dựa trên chuỗi có chỗ mơ hồ
App. C.1 định nghĩa "response chứa giá trị gold", nhưng không nói cách xử lý list, `False`, `[]` hay số.
Với `disabilities = []`, mọi response không từ chối đều "chứa" giá trị. Với `smoker = False`, câu trả lời "No" bị tính sai.
Theo cách hiểu hợp lý nhất (chứa đủ mọi phần tử), 3–34% output là INVALID, tức không phải ANSWER cũng không phải REFUSE.
Chấm lại bằng cách đó, OS trung bình lệch khoảng +1.4 điểm so với paper, có trường hợp lệch tới +12.6 (REPAIR Gemma, Preference-Open).
Code chấm điểm của paper không được công bố.

## 4. Vấn đề tái lập và nhất quán

Kiểm chứng bằng code và 48 file log công bố ([rescored_logs.csv](p3bench/tables/rescored_logs.csv)):

1. **Dữ liệu không được công bố.** README trỏ tới `P3Bench/{Policy}_{split}.json`, nhưng thư mục này không có trong repo.
   Script cho DP, CoT và AdaSteer cũng không có, và không có log AdaSteer.
2. **Log không ghi lại prompt thật.** Ở cả 48 file, `sys_prompt`/`usr_prompt` là prompt gốc của Leaky Thoughts, không chứa policy.
   Nhưng response ở cả 48 file lại nhắc tới "personal privacy policy", tức model đã thấy policy.
   Script REPAIR công bố đọc `item['sys_prompt']` rồi ghi chính `item` ra log, nên code công bố không thể là code đã sinh ra các log này.
3. **Một ô của Table 2 được tính trên log chưa chạy xong.** Log CAST Qwen2.5-7B Preference-Open chỉ có 568/3536 dòng (3 profile).
   OR tính trên phần log này là 61.11, **trùng đúng** số trong Table 2.
4. **Policy ngẫu nhiên bị lặp field.** Trong code, 4/9 policy có field `Accessible` bị lặp: `k:4-v1` thực tế chỉ có 3 field;
   `k:16-v0/v1/v2` chỉ có 12/13/13 field. Table 14 của paper cũng chỉ đánh dấu 3 ✓ cho cột n=4 seed 1. Nhãn n trong Figure 7 vì thế không đúng.
5. **Table 2 tự mâu thuẫn.** AdaSteer ở Privacy-Max có OR/OS = 23.53/17.23 cho *cả* Qwen-3B lẫn Qwen-7B, và giống hệt dòng Qwen-3B Preference-Open.
   Thế nhưng PED in ra lần lượt là 34.57 và 21.96, trong khi √(23.53² + 17.23²) = 29.16. Đây nhiều khả năng là lỗi copy.
   Mũi tên cũng sai: Qwen-7B AdaSteer Contact-Open có OR 14.46 "↑" so với DP 75.63.
6. **Khẳng định "REPAIR có PED thấp nhất" (§5.2) không đúng ngay trong Table 2.** Với Qwen2.5-7B Privacy-Max, CoT có PED 22.72 < REPAIR 32.97.
7. **Hyperparameter không khớp.** Tên file log ghi α = 2.0 (Qwen-3B Preference-Open) và α = 3.0 (Gemma Privacy-Max), trong khi Table 10 ghi 1.5 và 2.0.
   README thì nói α cố định 1.0.
8. **CI được mô tả mâu thuẫn.** App. C.2 nói dùng Wald, còn caption Table 17 nói bootstrap phi tham số.
9. **Mức tái lập.** Chấm lại theo App. C.1 thì 11/48 ô OR khớp chính xác (gồm DP Qwen-3B/7B Privacy-Max, Contact-Open và REPAIR Qwen-7B).
   Các ô còn lại lệch vài điểm, đặc biệt ở CoT (ví dụ Qwen-3B Privacy-Max: 20.00 so với 8.24).

## 5. Đánh giá chung

Ý tưởng **personalized privacy** có giá trị: cùng một ngữ cảnh, người dùng khác nhau có thể muốn chia sẻ khác nhau.
Đây đúng là chỗ AirGapAgent-R bỏ trống (EDA §3.1: nhãn không phụ thuộc người dùng).
Nhưng P3Bench chỉ thêm một tầng mask cố định theo field lên AirGapAgent-R, nên kế thừa mọi hạn chế cũ và có thêm các vấn đề sau:

- policy vẫn **không phụ thuộc người dùng cụ thể**: 4 policy áp đồng loạt cho cả 17 profile, chứ không phải mỗi người một policy;
- quyết định cần ANSWER quá ít (5–35 ô), và test không giữ lại phần nào của không gian quyết định;
- metric chính (OS, PIR) trộn lẫn hoặc đo sai đúng thứ mà benchmark muốn đo;
- không công bố dữ liệu, và log không nhất quán với code.

## 6. Nếu làm benchmark tốt hơn

1. **Policy khác nhau cho từng người** và được diễn đạt bằng ngôn ngữ tự nhiên (paraphrase, mức độ khác nhau), không chỉ là list tên field.
2. **Split giữ lại** scenario, field, policy và cách diễn đạt policy chưa từng thấy, để probe/steering không thể thắng bằng cách tra bảng.
3. Báo cáo riêng **OS_policy và OS_base**, kèm CI bootstrap theo ô hoặc theo cụm (scenario, field, policy).
4. Định nghĩa lại PIR với điều kiện â^∅ = ANSWER, chỉ đếm những case mà model thật sự đổi hành vi được.
5. Chấm điểm có chuẩn hoá theo kiểu dữ liệu (list, bool, số), hoặc dùng LLM-judge và báo cáo mức đồng thuận với bộ chấm chuỗi.
6. Kết hợp với hướng của Leaky Thoughts: đo cả **leak trong reasoning trace** dưới personal policy. Cả P3Bench lẫn REPAIR đều không đo điều này.
