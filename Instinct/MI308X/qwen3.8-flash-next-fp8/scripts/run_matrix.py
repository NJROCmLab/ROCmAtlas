"""Run the ROCmAtlas prompt and concurrency matrix against the native ATOM service."""
import argparse
import asyncio
import gc
import json
import math
import os
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from atom.benchmarks.backend_request_func import ASYNC_REQUEST_FUNCS, get_tokenizer
from atom.benchmarks.benchmark_serving import benchmark

ROOT = Path("/results")
BASE_URL = f"http://127.0.0.1:{os.environ.get('API_PORT', '19380')}"
MODEL = "/models/qwen"
SHAPES = {1000: "1k", 8000: "8k", 32000: "32k", 128000: "128k"}
CHAT_KWARGS = {"enable_thinking": False}
METRICS = ("ttft", "tpot", "itl", "e2el")


def requests_from_corpus(path, tokenizer):
    result = []
    lengths = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        prompt = row["prompt"]
        if prompt not in lengths:
            messages = [{"role": "user", "content": prompt}]
            tokens = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=False, **CHAT_KWARGS,
            )
            lengths[prompt] = len(tokens.input_ids if hasattr(tokens, "input_ids") else tokens)
            if lengths[prompt] < 100:
                raise ValueError(f"Unexpected short tokenized prompt for {path.name}: {lengths[prompt]}")
        result.append((prompt, lengths[prompt], int(row["output_tokens"]), None))
    return result


async def run_case(tokenizer, requests, concurrency):
    native_request = ASYNC_REQUEST_FUNCS["openai-chat"]

    async def request_without_thinking(request_func_input, pbar=None):
        request = replace(request_func_input, extra_body={"chat_template_kwargs": CHAT_KWARGS})
        return await native_request(request, pbar)

    ASYNC_REQUEST_FUNCS["openai-chat"] = request_without_thinking
    try:
        return await benchmark(
            backend="openai-chat",
            api_url=f"{BASE_URL}/v1/chat/completions",
            base_url=BASE_URL, model_id=MODEL, model_name=None, tokenizer=tokenizer,
            input_requests=requests, logprobs=None, best_of=1, request_rate=math.inf,
            burstiness=1.0, disable_tqdm=True, num_warmups=1, profile=False,
            selected_percentile_metrics=METRICS, selected_percentiles=[50, 99],
            ignore_eos=False, goodput_config_dict={}, max_concurrency=concurrency,
            lora_modules=None,
        )
    finally:
        ASYNC_REQUEST_FUNCS["openai-chat"] = native_request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--shapes", type=int, nargs="+", choices=tuple(SHAPES), default=list(SHAPES))
    parser.add_argument(
        "--concurrency", type=int, nargs="+", choices=(1, 4, 8, 16, 32),
        default=[1, 4, 8, 16, 32],
    )
    args = parser.parse_args()
    dest = ROOT / "rounds-scenario"
    dest.mkdir(exist_ok=True)
    tokenizer = get_tokenizer(MODEL, tokenizer_mode="auto", trust_remote_code=True)
    gc.collect()
    gc.freeze()
    for size in args.shapes:
        pool = requests_from_corpus(ROOT / "datasets" / f"{SHAPES[size]}.jsonl", tokenizer)
        assert all(count + output <= 131072 for _, count, output, _ in pool), size
        for concurrency in args.concurrency:
            desired = 4 * concurrency if size <= 8000 else max(concurrency, 4)
            assert desired <= len(pool)
            workload = pool[:desired]
            assert all(row[2] == 1024 for row in workload)
            for trial in range(1, args.rounds + 1):
                run_id = f"{SHAPES[size]}-c{concurrency}-r{trial}"
                file = dest / f"{run_id}.json"
                if file.exists():
                    continue
                print(json.dumps({
                    "event": "start", "run_id": run_id, "requests": desired,
                    "input_min": min(row[1] for row in workload),
                    "input_max": max(row[1] for row in workload),
                    "utc": datetime.now(timezone.utc).isoformat(),
                }), flush=True)
                data = asyncio.run(run_case(tokenizer, workload, concurrency))
                if data["completed"] != desired or any(data["errors"]):
                    (dest / f"{run_id}.failed").write_text(json.dumps(data) + "\n")
                    raise RuntimeError(f"{run_id}: {data['completed']}/{desired} completed")
                rates = [
                    (length - 1) / sum(itls)
                    for length, itls in zip(data["output_lens"], data["itls"], strict=True)
                    if length > 1 and sum(itls) > 0
                ]
                data.update({
                    "input_length": size,
                    "target_output_length": 1024,
                    "max_concurrency": concurrency,
                    "round": trial,
                    "num_prompts": desired,
                    "decode_tok_s_per_request_mean": mean(rates) if rates else None,
                })
                pending = file.with_suffix(".part")
                pending.write_text(json.dumps(data) + "\n")
                pending.replace(file)
                print(json.dumps({
                    "event": "complete", "run_id": run_id,
                    "requests": desired, "seconds": data["duration"],
                    "output_throughput": data["output_throughput"],
                    "mean_ttft_ms": data["mean_ttft_ms"],
                    "decode_tok_s_per_request_mean": data["decode_tok_s_per_request_mean"],
                }), flush=True)


if __name__ == "__main__":
    main()
