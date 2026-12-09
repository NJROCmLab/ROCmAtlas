"""Quality-gate the one-million-token text scenario before measuring concurrency."""
import argparse
import asyncio
import json
from statistics import mean

from run_matrix import MODEL, ROOT, get_tokenizer, requests_from_corpus, run_case


def normalize(text):
    return " ".join(text.casefold().split())


def score(text, expected):
    text = text.strip().removeprefix("```json").removesuffix("```").strip()
    try:
        response = json.loads(text)
    except json.JSONDecodeError:
        return False
    return isinstance(response, list) and len(response) >= len(expected) and all(
        isinstance(answer, str) and normalize(answer) == normalize(wanted)
        for answer, wanted in zip(response, expected)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--concurrency", type=int, choices=(1, 4, 8), nargs="+", default=[1, 4, 8])
    args = parser.parse_args()
    dest = ROOT / "rounds-yarn"
    dest.mkdir(exist_ok=True)
    tokenizer = get_tokenizer(MODEL, tokenizer_mode="auto", trust_remote_code=True)
    (prompt,) = requests_from_corpus(ROOT / "datasets/1m-single.jsonl", tokenizer)
    assert prompt[1] == 1048298 and prompt[2] == 256 and prompt[1] + prompt[2] <= 1048576
    expected = json.loads((ROOT / "datasets/1m-meta.json").read_text())["expected_descriptions"]
    for concurrency in args.concurrency:
        for trial in range(1, args.rounds + 1):
            run_id = f"1m-c{concurrency}-r{trial}"
            file = dest / f"{run_id}.json"
            if file.exists():
                continue
            print(json.dumps({"event": "start", "run_id": run_id, "requests": concurrency}), flush=True)
            data = asyncio.run(run_case(tokenizer, [prompt] * concurrency, concurrency))
            scores = [score(text, expected) for text in data["generated_texts"]]
            rates = [
                (length - 1) / sum(itls)
                for length, itls in zip(data["output_lens"], data["itls"], strict=True)
                if length > 1 and sum(itls) > 0
            ]
            data.update({
                "input_length": 1048305, "target_output_length": 256,
                "max_concurrency": concurrency, "round": trial, "num_prompts": concurrency,
                "decode_tok_s_per_request_mean": mean(rates) if rates else None,
                "retrieval_correct": sum(scores), "retrieval_checked": len(scores),
            })
            if data["completed"] != concurrency or any(data["errors"]) or not all(scores):
                file.with_suffix(".failed").write_text(json.dumps(data) + "\n")
                raise RuntimeError(f"{run_id} did not pass the exact retrieval check: {sum(scores)}/{concurrency}")
            pending = file.with_suffix(".part")
            pending.write_text(json.dumps(data) + "\n")
            pending.replace(file)
            print(json.dumps({
                "event": "complete", "run_id": run_id, "requests": concurrency,
                "mean_ttft_ms": data["mean_ttft_ms"],
                "output_throughput": data["output_throughput"],
                "correct": sum(scores),
            }), flush=True)


if __name__ == "__main__":
    main()
