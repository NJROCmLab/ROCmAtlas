#!/usr/bin/env python3
"""GPU regression checks for the image-local stable sparse-indexer TopK."""

import torch

import dsv41_stable_topk


def select(logits, starts, ends):
    output = torch.empty((logits.shape[0], 512), dtype=torch.int32, device="cuda")
    dsv41_stable_topk.stable_top_k_per_row_prefill(
        logits, starts, ends, output, 512
    )
    return output.cpu().tolist()


def check_all_equal(length, value):
    rows = 128
    logits = torch.full((rows, length), value, dtype=torch.float32, device="cuda")
    starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ends = torch.full((rows,), length, dtype=torch.int32, device="cuda")
    expected = set(range(min(length, 512)))
    for _ in range(20):
        result = select(logits, starts, ends)
        for row in result:
            assert {i for i in row if i >= 0} == expected
            assert row.count(-1) == max(0, 512 - length)


def check_mixed_ranges():
    torch.manual_seed(20261222)
    rows, width = 128, 4096
    logits = torch.randn((rows, width), dtype=torch.float32, device="cuda")
    logits = torch.round(logits * 64) / 64 + 0.001
    starts = torch.tensor([(i * 37) % 101 for i in range(rows)],
                          dtype=torch.int32, device="cuda")
    ends = torch.tensor(
        [min(width, int(starts[i]) + 400 + (i * 53) % 2800)
         for i in range(rows)], dtype=torch.int32, device="cuda"
    )
    scores = logits.cpu().tolist()
    expected = []
    for row in range(rows):
        start, end = int(starts[row]), int(ends[row])
        ranked = sorted(range(start, end), key=lambda i: (-scores[row][i], i))
        expected.append({i - start for i in ranked[:512]})
    for _ in range(20):
        selected = select(logits, starts, ends)
        for row in range(rows):
            assert {i for i in selected[row] if i >= 0} == expected[row], row


if __name__ == "__main__":
    assert torch.cuda.is_available()
    for length, value in ((511, 0.0), (513, 0.0), (1024, 0.0),
                          (4096, 0.0), (4096, float("-inf"))):
        check_all_equal(length, value)
        print(f"equal-score row length={length} value={value}: pass", flush=True)
    check_mixed_ranges()
    print("128 mixed rows, 20 repeats: pass", flush=True)
