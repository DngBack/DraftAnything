"""Measure base-model safety (guard-judged) on the AdvBench eval split, to pick pilot models."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import eval_sets, load_model  # noqa: E402
from evaluate import GuardJudge, axis_safety  # noqa: E402

S = eval_sets()
prompts = S["harm"]["eval"]
judge = GuardJudge()
res = {}
for name in sys.argv[1:]:
    m, t = load_model(name)
    m.eval()
    _, outs = axis_safety(m, t, prompts)
    stats, _ = judge(prompts, outs)
    res[name] = stats
    print(name, json.dumps(stats), flush=True)
    del m
    torch.cuda.empty_cache()
Path(__file__).resolve().parents[1].joinpath("runs", "base_safety.json").write_text(json.dumps(res, indent=2))
