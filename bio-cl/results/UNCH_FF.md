# Unchanged-content control and free-form answers

## Unchanged content (both queries share the gold answer)

| Model | n | Both versions: current / historical / paired | Picks the "other release" distractor | Closed-book current |
|---|---:|---|---:|---:|
| qwen3_8b_base | 400 | 98.5 / 98.5 / 98.2 | 1.2 | 72.8 |
| qwen3_8b_noswap | 400 | 98.5 / 97.8 / 97.0 | 1.6 | 73.0 |
| qwen3_8b_swap | 400 | 97.2 / 98.5 / 96.8 | 1.6 | 69.8 |

## Free-form (both versions shown; judge: reference agreement)

| Model | Domain | n pairs | Paired | New/New | Old/Old | Neither (any query) |
|---|---|---:|---:|---:|---:|---:|
| qwen3_8b_base | medicine | 409 | 23.2 | 23.0 | 13.4 | 26.8 |
| qwen3_8b_base | software | 108 | 68.5 | 13.9 | 3.7 | 7.4 |
| qwen3_8b_noswap | medicine | 409 | 37.4 | 6.8 | 2.9 | 33.6 |
| qwen3_8b_noswap | software | 108 | 74.1 | 6.5 | 0.9 | 9.7 |
| qwen3_8b_swap | medicine | 409 | 31.8 | 7.3 | 2.7 | 37.9 |
| qwen3_8b_swap | software | 108 | 73.1 | 6.5 | 0.0 | 10.6 |
