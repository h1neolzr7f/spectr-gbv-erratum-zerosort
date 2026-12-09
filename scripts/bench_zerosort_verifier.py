#!/usr/bin/env python3
"""Equal-Work Reproducibility Benchmark: Sort-based GBV vs. Zero-Sort Repaired Greedy-OT.

Fixes audit finding Z01 & Z03:
  1. BOTH baseline and proposed paths execute identical work across all `L` positions
     (`[B, L, V]` tensors, `B * L` drafted & verified positions per step, exact matched
     emitted-token count `B * L`).
  2. Separates:
     - (A) Primitive Microbench: `L`-position `torch.sort(q)` vs `L`-position `torch.topk(p, K-1)`.
     - (B) Equal-Work Complete `L`-Position Verifiers:
         * Full Sort-based GBV verifier (`gbv_sort_verify_block`: sorts `q` and builds full-vocab
           sorted acceptance + residual + multinomial sampling across all `[B, L, V]` positions).
         * Lazy Zero-Sort Greedy-OT (`greedy_ot_draft_root` + `greedy_ot_verify_lazy` across all
           `B * L` positions).
         * Batched Zero-Sync Greedy-OT (`greedy_ot_draft_root` + `greedy_ot_verify_zerosync` across
           all `[B, L, V]` positions in one branchless call).
  3. On CUDA, runs `torch.profiler` over the Zero-Sync draft+verify path and reports actual
     host-sync / D2H copy counts rather than relying on `.item()` monkeypatching alone.

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from python.zerosort_verifier import (
    greedy_ot_draft_root,
    greedy_ot_verify_lazy,
    greedy_ot_verify_zerosync,
)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def gbv_sort_verify_block(
    p: torch.Tensor,
    q: torch.Tensor,
    k: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Faithful equal-work full-vocab sort-based GBV verifier over `[B, L, V]` positions.

    Performs full-vocabulary descending sort of `q` (as required by SpecTr-GBV / sorted-OT
    verifiers), samples `K` i.i.d. drafts per position from `p`, evaluates per-token Eq. (3)
    acceptance probabilities, and draws from the normalized residual on rejection, returning
    emitted tokens of shape `[B, L]` (exact same `[B, L]` output contract as Zero-Sort).
    """
    b, l_steps, v = p.shape
    flat_p = p.reshape(-1, v)
    flat_q = q.reshape(-1, v)
    n_rows = flat_p.shape[0]

    # Full-vocabulary sort required by sort-based GBV / ranked-OT verifiers
    q_sorted, sort_idx = torch.sort(flat_q, dim=-1, descending=True)
    p_sorted = torch.gather(flat_p, -1, sort_idx)

    # Sample K i.i.d. drafts per position in sorted index space
    drafts = torch.multinomial(p_sorted, num_samples=k, replacement=True, generator=generator)  # [N, K]
    row = torch.arange(n_rows, device=p.device).unsqueeze(-1)
    pd = p_sorted[row, drafts]
    qd = q_sorted[row, drafts]

    # Eq. (3) acceptance probabilities on drafted tokens
    ratio = torch.clamp(pd / torch.clamp(qd, min=1e-30), max=1.0)
    num = qd * (1.0 - torch.pow(1.0 - ratio, k))
    den = torch.clamp(1.0 - torch.pow(1.0 - pd, k), min=1e-30)
    h_d = torch.clamp(num / den, min=0.0, max=1.0)

    u = torch.rand(n_rows, k, device=p.device, generator=generator)
    acc = u < h_d
    any_acc = acc.any(dim=-1)
    first_pos = acc.to(torch.int64).argmax(dim=-1)
    acc_tok_sorted = drafts[torch.arange(n_rows, device=p.device), first_pos]

    # Eq. (4) residual across full vocabulary
    ratio_all = torch.clamp(p_sorted / torch.clamp(q_sorted, min=1e-30), max=1.0)
    cov_h = q_sorted * (1.0 - torch.pow(1.0 - ratio_all, k))
    res = torch.clamp(q_sorted - cov_h, min=0.0)
    res_sum = res.sum(dim=-1, keepdim=True)
    res_probs = torch.where(res_sum > 1e-12, res / torch.clamp(res_sum, min=1e-30), q_sorted)
    res_tok_sorted = torch.multinomial(res_probs, num_samples=1, generator=generator).squeeze(-1)

    chosen_sorted = torch.where(any_acc, acc_tok_sorted, res_tok_sorted)
    emitted = sort_idx[torch.arange(n_rows, device=p.device), chosen_sorted]
    return emitted.reshape(b, l_steps)


def _measure(fn, warmup: int, iters: int, device: torch.device) -> dict:
    for _ in range(warmup):
        out = fn()
    sync(device)
    samples_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        sync(device)
        samples_ms.append((time.perf_counter() - t0) * 1e3)
    samples_ms.sort()
    p95_idx = min(len(samples_ms) - 1, int(0.95 * len(samples_ms)))
    return {
        "median_ms": round(statistics.median(samples_ms), 3),
        "mean_ms": round(statistics.fmean(samples_ms), 3),
        "p95_ms": round(samples_ms[p95_idx], 3),
        "min_ms": round(samples_ms[0], 3),
        "raw_ms": [round(x, 3) for x in samples_ms],
        "emitted_shape": list(out.shape) if isinstance(out, torch.Tensor) else list(out),
    }


def _profile_cuda_syncs(p: torch.Tensor, q: torch.Tensor, k: int) -> dict | None:
    if p.device.type != "cuda":
        return None
    # Warmup
    d, m, pt, col = greedy_ot_draft_root(p, k, validate_inputs=False)
    _ = greedy_ot_verify_zerosync(p, q, d, m, pt, col, validate_inputs=False)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof:
        d, m, pt, col = greedy_ot_draft_root(p, k, validate_inputs=False)
        _ = greedy_ot_verify_zerosync(p, q, d, m, pt, col, validate_inputs=False)
    sync_events = []
    for evt in prof.key_averages():
        name_l = evt.key.lower()
        if any(tok in name_l for tok in ("synchronize", "dtoh", "memcpyasync", "item", "nonzero")):
            sync_events.append({"key": evt.key, "count": int(evt.count)})
    return {
        "sync_or_d2h_events": sync_events,
        "total_sync_events": sum(e["count"] for e in sync_events),
    }


@torch.no_grad()
def bench_equal_work(
    v: int, k: int, l_steps: int, b: int, warmup: int, iters: int, device: torch.device
) -> dict:
    torch.manual_seed(20261209)
    p = torch.softmax(torch.randn(b, l_steps, v, device=device), dim=-1)
    q = torch.softmax(torch.randn(b, l_steps, v, device=device), dim=-1)

    # A. Isolated primitive microbench (equal [B, L, V] tensor shape)
    prim_sort = _measure(lambda: torch.sort(q, dim=-1, descending=True).indices, warmup, iters, device)
    prim_topk = _measure(lambda: torch.topk(p, k=k - 1, dim=-1).indices, warmup, iters, device)

    # B. Equal-work complete L-position verifiers (all emit [B, L] tokens!)
    full_sort_gbv = _measure(lambda: gbv_sort_verify_block(p, q, k), warmup, iters, device)

    def _run_lazy_block():
        d, m, pt, col = greedy_ot_draft_root(p, k, validate_inputs=False)
        emitted = torch.empty((b, l_steps), dtype=torch.int64)
        for bi in range(b):
            for li in range(l_steps):
                _, tok = greedy_ot_verify_lazy(
                    p[bi, li], q[bi, li], d[bi, li], m[bi, li], pt[bi, li], col[bi, li],
                    validate_inputs=False,
                )
                emitted[bi, li] = tok
        return emitted

    def _run_zerosync_block():
        d, m, pt, col = greedy_ot_draft_root(p, k, validate_inputs=False)
        _, tok = greedy_ot_verify_zerosync(p, q, d, m, pt, col, validate_inputs=False)
        return tok

    full_lazy = _measure(_run_lazy_block, warmup, iters, device)
    full_zerosync = _measure(_run_zerosync_block, warmup, iters, device)

    res = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "B": b,
        "L": l_steps,
        "V": v,
        "K": k,
        "positions_per_call": b * l_steps,
        "primitive_microbench": {
            "sort_q_ms": prim_sort,
            "topk_p_ms": prim_topk,
            "primitive_speedup_median": round(prim_sort["median_ms"] / max(prim_topk["median_ms"], 1e-6), 2),
        },
        "complete_verifier_equal_work": {
            "sort_gbv_block": full_sort_gbv,
            "lazy_zerosort_block": full_lazy,
            "zerosync_got_block": full_zerosync,
            "lazy_speedup_median": round(full_sort_gbv["median_ms"] / max(full_lazy["median_ms"], 1e-6), 2),
            "zerosync_speedup_median": round(full_sort_gbv["median_ms"] / max(full_zerosync["median_ms"], 1e-6), 2),
        },
    }
    if device.type == "cuda":
        res["cuda_profiler_zerosync_draft_plus_verify"] = _profile_cuda_syncs(p, q, k)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=151936)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--l", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {
        "schema": "equal_work_verifier_benchmark_v2",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "B1": bench_equal_work(args.vocab, args.k, args.l, 1, args.warmup, args.iters, dev),
        "B8": bench_equal_work(args.vocab, args.k, args.l, 8, args.warmup, args.iters, dev),
    }
    txt = json.dumps(res, indent=2)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
