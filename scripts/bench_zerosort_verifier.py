#!/usr/bin/env python3
"""Standalone Reproducibility Benchmark for Table 4 / Fig. 2: Sort-based GBV vs. Zero-Sort Greedy-OT.

Benchmarks `torch.sort` vocabulary sorting overhead against our single-file `python/zerosort_verifier.py`
(`greedy_ot_verify_lazy` at B=1 and `greedy_ot_verify_zerosync` at B=8) at V=151,936 (Qwen2.5 vocab size).
Runs automatically on CUDA if available, otherwise on CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from python.zerosort_verifier import greedy_ot_draft_root, greedy_ot_verify_lazy, greedy_ot_verify_zerosync


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def bench_verifier(v: int, k: int, l_steps: int, b: int, iters: int, device: torch.device) -> dict:
    torch.manual_seed(20261209)
    p = torch.softmax(torch.randn(b, v, device=device), dim=-1)
    q = torch.softmax(torch.randn(b, v, device=device), dim=-1)
    draft_ids, top_mask, p_tail, collapsed = greedy_ot_draft_root(p, k)

    # 1. Sort-based GBV-i.i.d. baseline (L full-vocab sorts per batch)
    for _ in range(3):
        for _l in range(l_steps):
            _ = torch.sort(q, dim=-1, descending=True)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        for _l in range(l_steps):
            _ = torch.sort(q, dim=-1, descending=True)
    sync(device)
    sort_ms = (time.perf_counter() - t0) * 1e3 / iters

    # 2. Lazy Zero-Sort Greedy-OT (serial across batch B)
    for _ in range(3):
        for i in range(b):
            greedy_ot_verify_lazy(p[i], q[i], draft_ids[i], top_mask[i], p_tail[i], collapsed[i])
    sync(device)
    t1 = time.perf_counter()
    for _ in range(iters):
        for i in range(b):
            greedy_ot_verify_lazy(p[i], q[i], draft_ids[i], top_mask[i], p_tail[i], collapsed[i])
    sync(device)
    lazy_ms = (time.perf_counter() - t1) * 1e3 / iters

    # 3. Batched Zero-Sync Greedy-OT (0 host .item() syncs)
    for _ in range(3):
        greedy_ot_verify_zerosync(p, q, draft_ids, top_mask, p_tail, collapsed)
    sync(device)
    t2 = time.perf_counter()
    for _ in range(iters):
        greedy_ot_verify_zerosync(p, q, draft_ids, top_mask, p_tail, collapsed)
    sync(device)
    zerosync_ms = (time.perf_counter() - t2) * 1e3 / iters

    return {
        "device": str(device),
        "B": b,
        "V": v,
        "K": k,
        "L": l_steps,
        "sort_gbv_ms": round(sort_ms, 3),
        "lazy_zerosort_ms": round(lazy_ms, 3),
        "zerosync_got_ms": round(zerosync_ms, 3),
        "lazy_speedup": round(sort_ms / max(lazy_ms, 1e-6), 2),
        "zerosync_speedup": round(sort_ms / max(zerosync_ms, 1e-6), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=151936)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--l", type=int, default=4)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {
        "B1": bench_verifier(args.vocab, args.k, args.l, 1, args.iters, dev),
        "B8": bench_verifier(args.vocab, args.k, args.l, 8, args.iters, dev),
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
