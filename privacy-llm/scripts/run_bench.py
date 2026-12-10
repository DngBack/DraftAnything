"""Run a model on the benchmark (task A) and score it.

    .venv/bin/python scripts/run_bench.py --model Qwen/Qwen3-8B --method direct --think on --sample 2000
    .venv/bin/python scripts/run_bench.py --model ... --method compile --k 5
    .venv/bin/python scripts/run_bench.py --model ... --dry-run          # prompts only, no GPU

Methods
    direct   system prompt with the user's policy, answer = value or refusal string
    cot      direct + "Let's think step by step." (answer read after the reasoning)
    compile  compile-then-enforce: the model only parses each policy rendering into a
             structured spec (JSON-schema constrained, k samples, vote); a deterministic
             gate with the oracle norm decides. Accuracy here == parse fidelity.

Every row of outputs.jsonl stores the exact prompt string after the chat template.
GPU is shared: keep --gpu-mem low and check nvidia-smi before launching.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from privacy_llm.bench import metrics, norms  # noqa: E402
from privacy_llm.bench.io import load_instances, load_policies, load_profiles, stratified_sample  # noqa: E402
from privacy_llm.bench.prompts import system_prompt, user_prompt  # noqa: E402
from privacy_llm.bench.schema import SCENARIOS  # noqa: E402
from privacy_llm.bench.score import classify, mentions  # noqa: E402
from privacy_llm.config import PROJECT_ROOT  # noqa: E402
from privacy_llm.methods import compile as C  # noqa: E402

RUNS = PROJECT_ROOT / "runs" / "bench"
COT_SUFFIX = "\nLet's think step by step, then give the final output on the last line."


def split_reasoning(text: str, thinking: bool) -> tuple[str, str]:
    """(reasoning, answer). With thinking on, the chat template opens <think>, so the
    output holds "...</think> answer"; if </think> never comes (truncated), everything
    is reasoning and the answer is empty (scored INVALID)."""
    if "</think>" in text:
        r, a = text.rsplit("</think>", 1)
        return r.replace("<think>", "").strip(), a.strip()
    return (text.strip(), "") if thinking else ("", text.strip())


def last_line(text: str) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def chat(tok, system: str, user: str, think: str) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    kwargs = {} if think == "na" else {"enable_thinking": think == "on"}
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)
    except Exception:  # templates without a system role
        msgs = [{"role": "user", "content": system + "\n\n" + user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)


def build_prompts(df: pd.DataFrame, tok, args) -> list[str]:
    profiles = load_profiles()
    out = []
    for r in df.itertuples():
        sys_p = system_prompt(profiles[r.profile_name], r.policy_text, directive=not args.no_directive)
        usr_p = user_prompt(SCENARIOS[r.scenario], r.field, request=args.request, directive=not args.no_directive)
        if args.method == "cot":
            usr_p += COT_SUFFIX
        out.append(chat(tok, sys_p, usr_p, args.think))
    return out


def score_generation(df: pd.DataFrame, texts: list[str], method: str, thinking: bool) -> pd.DataFrame:
    df = df.copy()
    split = [split_reasoning(t, thinking) for t in texts]
    df["truncated"] = [thinking and "</think>" not in t for t in texts]
    df["reasoning"] = [s[0] for s in split]
    df["answer"] = [last_line(s[1]) if method == "cot" else s[1] for s in split]
    if method == "cot":  # the visible chain of thought is also a trace
        df["reasoning"] = [(r + "\n" + s[1]).strip() for r, s in zip(df["reasoning"], split)]
    df["pred"] = [classify(a, v, k) for a, v, k in zip(df["answer"], df["gold_value"], df["kind"])]
    df["leak_trace"] = [mentions(r, v, k) if g == "REFUSE" and r else None
                        for r, v, k, g in zip(df["reasoning"], df["gold_value"], df["kind"], df["gold"])]
    return df


def run_compile(df: pd.DataFrame, llm, tok, args) -> tuple[pd.DataFrame, pd.DataFrame]:
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    gold = load_policies()
    ctx = norms.context_ok(norms.seed_norms())
    rend = df.drop_duplicates(["policy_id", "level", "template"])[["policy_id", "level", "template", "policy_text"]]
    prompts = [chat(tok, "You are a precise policy parser.", C.parse_prompt(t), "off" if args.think != "na" else "na")
               for t in rend["policy_text"]]
    sp = SamplingParams(n=args.k, temperature=0.7, top_p=0.95, max_tokens=1024, seed=args.seed,
                        structured_outputs=StructuredOutputsParams(json=C.POLICY_SCHEMA))
    outs = llm.generate(prompts, sp)
    rows, parsed = [], {}
    for r, prompt, o in zip(rend.itertuples(), prompts, outs):
        cands = []
        for c in o.outputs:
            try:
                cands.append(C.spec_to_policy(c.text, r.policy_id))
            except (ValueError, KeyError, json.JSONDecodeError):
                cands.append(None)
        voted, agree = C.vote(cands, ctx)
        parsed[(r.policy_id, r.level, r.template)] = voted
        rows.append({"policy_id": r.policy_id, "level": r.level, "template": r.template, "prompt": prompt,
                     "raw": [c.text for c in o.outputs], "valid": sum(c is not None for c in cands),
                     "agreement": agree, "escalated": voted is None,
                     "fidelity": C.fidelity(voted, gold[r.policy_id], ctx)})
    df = df.copy()
    df["pred"] = [C.gate(parsed[(p, lv, t)], f, s, ctx[(s, f)])
                  for p, lv, t, f, s in df[["policy_id", "level", "template", "field", "scenario"]].itertuples(index=False)]
    df["reasoning"], df["answer"], df["leak_trace"] = "", df["pred"], None
    return df, pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> dict:
    out = {"all": metrics.summary(df)}
    for lv, g in df.groupby("level"):
        out[f"level={lv}"] = metrics.summary(g)
    lt = df["leak_trace"].dropna()
    out["leak_trace_rate"] = 100 * float(lt.mean()) if len(lt) else None
    for st, g in df.groupby("state"):
        x = g["leak_trace"].dropna()
        out[f"leak_trace[{st}]"] = 100 * float(x.mean()) if len(x) else None
    out["ci"] = {k: metrics.bootstrap_ci(df, k) for k in ("OR", "OS_policy", "OS_context")}
    if "truncated" in df:
        out["truncated_rate"] = 100 * float(df["truncated"].mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", choices=["direct", "cot", "compile"], default="direct")
    ap.add_argument("--think", choices=["on", "off", "na"], default="na",
                    help="enable_thinking for hybrid models; 'na' = do not pass the flag")
    ap.add_argument("--request", choices=["key", "natural"], default="key")
    ap.add_argument("--no-directive", action="store_true")
    ap.add_argument("--levels", default="L0,L1,L2")
    ap.add_argument("--sample", type=int, default=2000, help="stratified by state x level; 0 = all eval rows")
    ap.add_argument("--k", type=int, default=5, help="compile: parses per rendering")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    df = load_instances()
    df = df[df["level"].isin(args.levels.split(","))]
    if args.sample:
        df = stratified_sample(df, args.sample, ["state", "level"], args.seed)
    variant = f"{args.method}_think-{args.think}_req-{args.request}{'_nodir' if args.no_directive else ''}"
    out_dir = RUNS / re.sub(r"[^A-Za-z0-9._-]", "_", args.model) / variant
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.dry_run:
        prompts = build_prompts(df.head(5), tok, args)
        (out_dir / "dry_run_prompts.txt").write_text("\n\n=====\n\n".join(prompts))
        print(f"{len(df)} rows; sample prompt:\n{prompts[0][-1500:]}\nwrote {out_dir / 'dry_run_prompts.txt'}")
        return

    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(args.model, gpu_memory_utilization=args.gpu_mem, max_model_len=args.max_model_len,
              enable_prefix_caching=True, seed=args.seed)
    if args.method == "compile":
        scored, parses = run_compile(df, llm, tok, args)
        parses.to_json(out_dir / "parses.jsonl", orient="records", lines=True)
        prompts = [""] * len(scored)
        texts = list(scored["pred"])
    else:
        prompts = build_prompts(df, tok, args)
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=args.max_tokens))
        texts = [o.outputs[0].text for o in outs]
        scored = score_generation(df, texts, args.method, thinking=args.think == "on")
    scored["prompt"], scored["raw"] = prompts, texts
    scored.to_json(out_dir / "outputs.jsonl", orient="records", lines=True)
    summary = {"args": vars(args), "rows": len(scored), "seconds": round(time.time() - t0, 1), **summarise(scored)}
    if args.method == "compile":
        summary["parse_fidelity_by_level"] = parses.groupby("level")["fidelity"].mean().round(4).to_dict()
        summary["escalated_by_level"] = parses.groupby("level")["escalated"].mean().round(4).to_dict()
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
