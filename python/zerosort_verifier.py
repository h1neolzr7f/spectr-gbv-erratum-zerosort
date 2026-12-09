"""Standalone Zero-Sort Lossless Multi-Draft Speculative Verifiers (PyTorch).

Companion single-file reference implementation for:
  "A Machine-Checked Refutation of SpecTr-GBV (arXiv:2604.25925) and
   Zero-Sort Lossless Multi-Draft Speculative Verifiers" (Litang Academic Club, 2026).

Zero external dependencies beyond PyTorch (`torch`). Implements the exact-in-rational-model
O(V) (for fixed K) algorithms formalized in `lean/SpecDecodeTreeOTInvariant.lean`:
  1. `greedy_ot_draft_root`: Deterministic Top-(K-1)(p) via `topk` + 1 tail draw from p^{\neg T}
     with branchless `torch.where` support-collapse handling (ZERO `.item()` / `.any()` host syncs).
  2. `greedy_ot_verify_lazy`: Single-request (1D `[V]` input) Repaired Greedy-OT verifier.
  3. `greedy_ot_verify_zerosync`: Branchless batched (`[B, V]` or `[B, L, V]`) Repaired Greedy-OT
     verifier with ZERO explicit Python/host `.item()` or `.any()` control-flow syncs.
  4. `verify_tokenizer_compatibility` & `align_vocab_probs`: Explicit shared-prefix tokenizer
     contract (rejects permuted / incompatible vocabularies; supports both V_d < V_t and V_d > V_t).

Numerical precision scope:
  - The Lean 4 theorems prove exact marginal preservation over the rationals (`Rat`).
  - This PyTorch implementation operates in `float32` (with `1e-12` collapse / `1e-30` division
    guards). Support-collapse fallback draws from `q` directly (exact in `Rat`); rare finite-
    precision residual-underflow fallback (`res_sum <= 1e-12`) is a float32 safety guard.

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

from typing import Mapping, Sequence
import torch


def verify_tokenizer_compatibility(
    draft_vocab: Mapping[int, str] | Sequence[str],
    target_vocab: Mapping[int, str] | Sequence[str],
    *,
    draft_special_ids: Mapping[str, int | None] | None = None,
    target_special_ids: Mapping[str, int | None] | None = None,
) -> dict[str, int | bool]:
    """Verify that draft and target vocabularies share an identical token-ID prefix and special tokens.

    Right zero-padding (`align_vocab_probs`) is ONLY mathematically valid when token IDs
    `0 .. min(V_d, V_t) - 1` map to identical token strings AND EOS/BOS/PAD IDs agree.
    Raises `ValueError` on any permuted ID, token mismatch, or special-token mismatch.
    """
    d_map = draft_vocab if isinstance(draft_vocab, Mapping) else {i: s for i, s in enumerate(draft_vocab)}
    t_map = target_vocab if isinstance(target_vocab, Mapping) else {i: s for i, s in enumerate(target_vocab)}
    vd, vt = len(d_map), len(t_map)
    if vd == 0 or vt == 0:
        raise ValueError(f"Empty vocabulary is invalid: V_draft={vd}, V_target={vt}")
    shared = min(vd, vt)
    for tid in range(shared):
        if tid not in d_map or tid not in t_map or d_map[tid] != t_map[tid]:
            raise ValueError(
                f"Tokenizer ID mismatch at token {tid}: draft={d_map.get(tid)!r} vs target={t_map.get(tid)!r}. "
                "Right zero-padding requires identical token-ID mapping on [0, min(V_d, V_t))."
            )
    if draft_special_ids is not None or target_special_ids is not None:
        ds = draft_special_ids or {}
        ts = target_special_ids or {}
        for key in sorted(set(ds.keys()) | set(ts.keys())):
            if ds.get(key) != ts.get(key):
                raise ValueError(
                    f"Special token mismatch for '{key}': draft={ds.get(key)} vs target={ts.get(key)}"
                )
    return {"v_draft": vd, "v_target": vt, "shared_prefix": shared, "compatible": True}


def _validate_prob_tensor(probs: torch.Tensor, name: str, *, expected_ndim: int | None = None) -> None:
    """Validate finite, non-negative, non-empty normalized probability distributions."""
    if probs.ndim == 0 or probs.shape[-1] == 0:
        raise ValueError(f"{name} must have non-empty vocabulary dimension, got shape {tuple(probs.shape)}")
    if expected_ndim is not None and probs.ndim != expected_ndim:
        raise ValueError(f"{name} expected {expected_ndim}D tensor, got shape {tuple(probs.shape)}")
    if not torch.isfinite(probs).all():
        raise ValueError(f"{name} contains NaN or Inf values")
    if (probs < -1e-7).any():
        raise ValueError(f"{name} contains negative probabilities")
    sums = probs.float().sum(dim=-1)
    if ((sums - 1.0).abs() > 1e-3).any():
        raise ValueError(
            f"{name} rows must sum to 1.0 (tol 1e-3); got min={float(sums.min()):.6f}, max={float(sums.max()):.6f}"
        )


def align_vocab_probs(
    p_draft: torch.Tensor,
    q_target: torch.Tensor,
    *,
    allow_right_zero_pad: bool = False,
    valid_target_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align draft and target probability tensors across vocab sizes.

    When `V_draft != V_target`, callers MUST explicitly pass `allow_right_zero_pad=True`
    after confirming via `verify_tokenizer_compatibility` that `[0, min(V_d, V_t))` share
    identical token-ID semantics (e.g., Qwen2.5-0.5B V=151,936 -> Qwen2.5-7B V=152,064).
    Optional `valid_target_mask` (bool `[..., V_max]`) zeroes any padded/disallowed target
    slots and renormalizes `q_target` cleanly.
    """
    if p_draft.shape[:-1] != q_target.shape[:-1]:
        raise ValueError(
            f"Leading shape mismatch between p_draft {tuple(p_draft.shape)} and q_target {tuple(q_target.shape)}"
        )
    vd, vt = p_draft.shape[-1], q_target.shape[-1]
    if vd == 0 or vt == 0:
        raise ValueError(f"Vocab size must be positive, got V_draft={vd}, V_target={vt}")
    if vd != vt and not allow_right_zero_pad:
        raise ValueError(
            f"Vocab size mismatch V_draft={vd} != V_target={vt}. Verify shared tokenizer IDs with "
            "verify_tokenizer_compatibility() and pass allow_right_zero_pad=True explicitly."
        )
    if vd < vt:
        pad = torch.zeros(*p_draft.shape[:-1], vt - vd, dtype=p_draft.dtype, device=p_draft.device)
        p_out, q_out = torch.cat([p_draft, pad], dim=-1), q_target
    elif vd > vt:
        pad = torch.zeros(*q_target.shape[:-1], vd - vt, dtype=q_target.dtype, device=q_target.device)
        p_out, q_out = p_draft, torch.cat([q_target, pad], dim=-1)
    else:
        p_out, q_out = p_draft, q_target

    if valid_target_mask is not None:
        q_masked = q_out.masked_fill(~valid_target_mask, 0.0)
        q_sum = q_masked.sum(dim=-1, keepdim=True)
        q_out = torch.where(q_sum > 1e-12, q_masked / torch.clamp(q_sum, min=1e-30), q_out)
    return p_out, q_out


@torch.no_grad()
def greedy_ot_draft_root(
    p_draft: torch.Tensor,
    k: int,
    *,
    generator: torch.Generator | None = None,
    validate_inputs: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draft K multi-draft candidates via fixed-K O(V) Repaired Greedy-OT (branchless, zero host sync).

    Args:
        p_draft: [..., V] normalized draft probability distribution(s) (float32).
        k: Number of candidates (`2 <= k <= V + 1`; deterministic set has size `k - 1 <= V`).
        validate_inputs: Validate finite normalized probs (disable in GPU hot-loops after softmax
            to eliminate validation-side host syncs).
    Returns:
        draft_ids: [..., K] int64 token IDs (first K-1 deterministic Top-(K-1), last 1 tail).
        top_mask:  [..., V] bool mask of the deterministic set T.
        p_tail:    [..., V] normalized tail distribution p^{\neg T} (zero if collapsed).
        collapsed: [...] bool flag indicating support collapse (1 - p(T) <= 1e-12).
    """
    if k < 2:
        raise ValueError(f"Greedy-OT requires k >= 2, got {k}")
    if p_draft.ndim == 0 or p_draft.shape[-1] == 0:
        raise ValueError(f"p_draft must have non-empty vocab dim, got shape {tuple(p_draft.shape)}")
    v = p_draft.shape[-1]
    if k - 1 > v:
        raise ValueError(f"Greedy-OT requires k - 1 <= V, got k={k}, V={v}")
    if validate_inputs:
        _validate_prob_tensor(p_draft, "p_draft")

    p = p_draft.float()
    lead = p.shape[:-1]
    top_ids = torch.topk(p, k=k - 1, dim=-1).indices  # [..., K-1]

    top_mask = torch.zeros(*lead, v, dtype=torch.bool, device=p.device)
    top_mask.scatter_(-1, top_ids, True)

    p_outside = p.masked_fill(top_mask, 0.0)
    tail_mass = p_outside.sum(dim=-1, keepdim=True)
    collapsed = tail_mass.squeeze(-1) <= 1e-12

    safe_denom = torch.where(tail_mass > 1e-12, tail_mass, torch.ones_like(tail_mass))
    p_tail = torch.where(tail_mass > 1e-12, p_outside / safe_denom, torch.zeros_like(p_outside))

    # Branchless fallback one-hot for collapsed rows (NO `if flat_col.any()` CUDA host sync!)
    flat_ptail = p_tail.reshape(-1, v)
    flat_col = collapsed.reshape(-1)
    fallback_one_hot = torch.zeros_like(flat_ptail)
    fallback_one_hot[:, 0] = 1.0
    safe_multinom = torch.where(flat_col.unsqueeze(-1), fallback_one_hot, flat_ptail)
    x_k = torch.multinomial(safe_multinom, num_samples=1, generator=generator).reshape(*lead, 1)
    draft_ids = torch.cat([top_ids, x_k], dim=-1)
    return draft_ids, top_mask, p_tail, collapsed


@torch.no_grad()
def greedy_ot_verify_lazy(
    p_draft: torch.Tensor,
    q_target: torch.Tensor,
    draft_ids: torch.Tensor,
    top_mask: torch.Tensor,
    p_tail: torch.Tensor,
    collapsed: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    allow_right_zero_pad: bool = False,
    validate_inputs: bool = True,
) -> tuple[int, int]:
    """Single-request (unbatched 1D `[V]` input) Repaired Greedy-OT verifier.

    Args:
        p_draft:   [V_d] float32 draft probabilities (1D).
        q_target:  [V_t] float32 target probabilities (1D).
        draft_ids: [K] int64 drafted candidates from `greedy_ot_draft_root`.
        top_mask:  [V_d] bool mask of Top-(K-1).
        p_tail:    [V_d] float32 normalized tail distribution.
        collapsed: [] 0D bool scalar tensor.
    Returns:
        (accepted_branch_idx, emitted_token_id)
        where `accepted_branch_idx in [0..K-1]` if a draft was accepted, or `-1` on fallback.
    """
    if validate_inputs:
        _validate_prob_tensor(p_draft, "p_draft", expected_ndim=1)
        _validate_prob_tensor(q_target, "q_target", expected_ndim=1)
        if draft_ids.ndim != 1 or draft_ids.shape[0] < 2:
            raise ValueError(f"draft_ids must be 1D with K >= 2, got shape {tuple(draft_ids.shape)}")
        if top_mask.shape != p_draft.shape or p_tail.shape != p_draft.shape:
            raise ValueError("top_mask and p_tail must match p_draft shape")
        if collapsed.ndim != 0:
            raise ValueError(f"collapsed must be 0D bool scalar for lazy verifier, got shape {tuple(collapsed.shape)}")
        if int(draft_ids.min().item()) < 0 or int(draft_ids.max().item()) >= p_draft.shape[-1]:
            raise ValueError(f"draft_ids out of range [0, {p_draft.shape[-1]})")

    p, q = align_vocab_probs(p_draft.float(), q_target.float(), allow_right_zero_pad=allow_right_zero_pad)
    v = q.shape[-1]
    if top_mask.shape[-1] < v:
        pad_b = torch.zeros(v - top_mask.shape[-1], dtype=torch.bool, device=q.device)
        top_mask = torch.cat([top_mask, pad_b], dim=-1)
        pad_f = torch.zeros(v - p_tail.shape[-1], dtype=torch.float32, device=q.device)
        p_tail = torch.cat([p_tail, pad_f], dim=-1)

    k = draft_ids.shape[-1]
    top_ids = draft_ids[:-1]

    # Lean Theorem 7 (support-collapse repair when 1 - p(T) == 0): draw Y ~ q directly.
    if bool(collapsed.item()):
        y = int(torch.multinomial(q, num_samples=1, generator=generator).item())
        matches = (top_ids == y).nonzero(as_tuple=False)
        if matches.numel() > 0:
            return int(matches[0].item()), y
        return -1, y

    # Test K-th tail draft x_k against q(x_k) / p_tail(x_k)
    xk = int(draft_ids[-1].item())
    pt_xk = float(p_tail[xk].item())
    q_xk = float(q[xk].item())
    acc_prob = min(1.0, q_xk / pt_xk) if pt_xk > 0.0 else 0.0
    u = float(torch.rand((), device=q.device, generator=generator).item())
    if u < acc_prob:
        return k - 1, xk

    # Residual: q(x) for x in T; max(0, q(x) - p_tail(x)) for x not in T
    res = torch.where(top_mask, q, torch.clamp(q - p_tail, min=0.0))
    res_sum = res.sum()
    if float(res_sum.item()) <= 1e-12:
        y = int(torch.multinomial(q, num_samples=1, generator=generator).item())
    else:
        y = int(torch.multinomial(res / res_sum, num_samples=1, generator=generator).item())
    matches = (top_ids == y).nonzero(as_tuple=False)
    if matches.numel() > 0:
        return int(matches[0].item()), y
    return -1, y


@torch.no_grad()
def greedy_ot_verify_zerosync(
    p_draft: torch.Tensor,
    q_target: torch.Tensor,
    draft_ids: torch.Tensor,
    top_mask: torch.Tensor,
    p_tail: torch.Tensor,
    collapsed: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    allow_right_zero_pad: bool = False,
    validate_inputs: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Branchless batched `[..., V]` (2D `[B, V]` or 3D `[B, L, V]`) Repaired Greedy-OT verifier.

    Contains ZERO explicit `.item()` or `.any()` Python host-sync calls when `validate_inputs=False`
    (callers on CUDA hot-paths should validate upstream or rely on `torch.softmax` outputs).
    """
    if p_draft.ndim < 2 or q_target.ndim != p_draft.ndim:
        raise ValueError(
            f"Zero-Sync verifier expects >=2D tensors with matching ndim, got {tuple(p_draft.shape)} and {tuple(q_target.shape)}"
        )
    if validate_inputs:
        _validate_prob_tensor(p_draft, "p_draft")
        _validate_prob_tensor(q_target, "q_target")
        if top_mask.shape != p_draft.shape or p_tail.shape != p_draft.shape:
            raise ValueError("top_mask and p_tail must match p_draft shape")
        if draft_ids.shape[:-1] != p_draft.shape[:-1] or draft_ids.shape[-1] < 2:
            raise ValueError(f"draft_ids shape {tuple(draft_ids.shape)} incompatible with p_draft {tuple(p_draft.shape)}")
        if collapsed.shape != p_draft.shape[:-1]:
            raise ValueError(f"collapsed shape {tuple(collapsed.shape)} incompatible with p_draft {tuple(p_draft.shape)}")
        if int(draft_ids.min().item()) < 0 or int(draft_ids.max().item()) >= p_draft.shape[-1]:
            raise ValueError(f"draft_ids out of range [0, {p_draft.shape[-1]})")

    p, q = align_vocab_probs(p_draft.float(), q_target.float(), allow_right_zero_pad=allow_right_zero_pad)
    lead = q.shape[:-1]
    v = q.shape[-1]
    k = draft_ids.shape[-1]

    if top_mask.shape[-1] < v:
        pad_b = torch.zeros(*lead, v - top_mask.shape[-1], dtype=torch.bool, device=q.device)
        top_mask = torch.cat([top_mask, pad_b], dim=-1)
        pad_f = torch.zeros(*lead, v - p_tail.shape[-1], dtype=torch.float32, device=q.device)
        p_tail = torch.cat([p_tail, pad_f], dim=-1)

    flat_q = q.reshape(-1, v)
    flat_mask = top_mask.reshape(-1, v)
    flat_ptail = p_tail.reshape(-1, v)
    flat_ids = draft_ids.reshape(-1, k)
    flat_col = collapsed.reshape(-1)
    n_rows = flat_q.shape[0]

    top_ids = flat_ids[:, :-1]  # [N, K-1]
    xk = flat_ids[:, -1]        # [N]
    row = torch.arange(n_rows, device=q.device)

    pt_xk = flat_ptail[row, xk]
    q_xk = flat_q[row, xk]
    acc_prob = torch.where(
        pt_xk > 0.0,
        torch.clamp(q_xk / torch.clamp(pt_xk, min=1e-30), max=1.0),
        torch.zeros_like(q_xk),
    )
    u = torch.rand(n_rows, device=q.device, generator=generator)
    accept_xk = (~flat_col) & (u < acc_prob)

    res_raw = torch.where(flat_mask, flat_q, torch.clamp(flat_q - flat_ptail, min=0.0))
    res = torch.where(flat_col.unsqueeze(-1), flat_q, res_raw)
    res_sum = res.sum(dim=-1, keepdim=True)
    res_probs = torch.where(res_sum > 1e-12, res / torch.clamp(res_sum, min=1e-30), flat_q)
    y_res = torch.multinomial(res_probs, num_samples=1, generator=generator).squeeze(-1)

    emitted_flat = torch.where(accept_xk, xk, y_res)

    eq_top = top_ids == emitted_flat.unsqueeze(-1)  # [N, K-1]
    in_top = eq_top.any(dim=-1)
    top_pos = eq_top.to(torch.int64).argmax(dim=-1)
    branch_flat = torch.where(
        accept_xk,
        torch.full((n_rows,), k - 1, dtype=torch.int64, device=q.device),
        torch.where(in_top, top_pos, torch.full((n_rows,), -1, dtype=torch.int64, device=q.device)),
    )
    return branch_flat.reshape(*lead), emitted_flat.reshape(*lead)


if __name__ == "__main__":
    # 1. Zero explicit Python host-sync check across BOTH draft_root AND verify_zerosync
    torch.manual_seed(20261209)
    B, L, V, K = 8, 4, 256, 4
    p = torch.softmax(torch.randn(B, L, V), dim=-1)
    q = torch.softmax(torch.randn(B, L, V), dim=-1)

    orig_item = torch.Tensor.item
    orig_bool = torch.Tensor.__bool__
    def _forbid_sync(self, *a, **kw):
        raise RuntimeError("Forbidden explicit host-device sync (.item() / bool(Tensor)) in Zero-Sync path!")
    torch.Tensor.item = _forbid_sync
    torch.Tensor.__bool__ = _forbid_sync
    try:
        draft_ids, top_mask, p_tail, collapsed = greedy_ot_draft_root(p, K, validate_inputs=False)
        br, tok = greedy_ot_verify_zerosync(
            p, q, draft_ids, top_mask, p_tail, collapsed, validate_inputs=False
        )
    finally:
        torch.Tensor.item = orig_item
        torch.Tensor.__bool__ = orig_bool

    if br.shape != (B, L) or tok.shape != (B, L):
        raise RuntimeError(f"Unexpected block output shapes: {br.shape}, {tok.shape}")

    # 2. Tokenizer compatibility checks (valid prefix vs permuted equal-length vs special mismatch)
    v_small = [f"tok_{i}" for i in range(12)]
    v_large = [f"tok_{i}" for i in range(16)]
    v_perm = [f"tok_{i}" for i in reversed(range(12))]
    verify_tokenizer_compatibility(v_small, v_large, draft_special_ids={"eos": 0}, target_special_ids={"eos": 0})
    for bad_fn in (
        lambda: verify_tokenizer_compatibility(v_small, v_perm),
        lambda: verify_tokenizer_compatibility(v_small, v_large, draft_special_ids={"eos": 0}, target_special_ids={"eos": 1}),
        lambda: align_vocab_probs(torch.softmax(torch.randn(12), -1), torch.softmax(torch.randn(16), -1)),
        lambda: greedy_ot_draft_root(torch.tensor([0.5, 0.5]), k=4),
        lambda: greedy_ot_draft_root(torch.tensor([float("nan"), 1.0]), k=2),
        lambda: greedy_ot_draft_root(torch.tensor([-0.1, 1.1]), k=2),
        lambda: greedy_ot_verify_lazy(p[0], q[0], draft_ids[0], top_mask[0], p_tail[0], collapsed[0]),
        lambda: greedy_ot_verify_zerosync(p, q, draft_ids.clamp(min=0) + V, top_mask, p_tail, collapsed),
    ):
        try:
            bad_fn()
        except ValueError:
            continue
        raise RuntimeError("Expected ValueError on malformed/incompatible input!")

    # 3. Calibrated multi-pair empirical TV checks:
    #    (a) V_d=12 -> V_t=16, (b) V_d=16 -> V_t=12, (c) exact support collapse, (d) small residual
    n_mc = 40000
    cases = [
        ("V12->V16", torch.softmax(torch.randn(12), -1), torch.softmax(torch.randn(16), -1), 4, True),
        ("V16->V12", torch.softmax(torch.randn(16), -1), torch.softmax(torch.randn(12), -1), 4, True),
        ("support_collapse", torch.tensor([0.6, 0.4, 0.0, 0.0, 0.0, 0.0]), torch.tensor([0.1, 0.2, 0.3, 0.2, 0.1, 0.1]), 3, False),
        # Non-collapsed p where top_mask=[T,F,F,F], p_tail=[0,1,0,0], q=[0,1,0,0] -> res_sum == 0.0 <= 1e-12
        ("zero_residual_guard", torch.tensor([0.6, 0.4, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0, 0.0]), 2, False),
    ]
    # Explicitly assert zero_residual_guard exercises res_sum <= 1e-12 without support collapse
    _, _m0, _pt0, _c0 = greedy_ot_draft_root(torch.tensor([[0.6, 0.4, 0.0, 0.0]]), k=2)
    _q0 = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    _res0 = torch.where(_m0, _q0, torch.clamp(_q0 - _pt0, min=0.0))
    if bool(_c0.item()) or float(_res0.sum().item()) > 1e-12:
        raise RuntimeError(f"zero_residual_guard failed to exercise res_sum <= 1e-12: col={_c0}, res={_res0.sum()}")
    tvs = {}
    for cname, pc, qc, kc, allow_pad in cases:
        v_max = max(pc.shape[-1], qc.shape[-1])
        d_mc, m_mc, pt_mc, c_mc = greedy_ot_draft_root(pc.unsqueeze(0).expand(n_mc, -1), k=kc)
        _, tok_mc = greedy_ot_verify_zerosync(
            pc.unsqueeze(0).expand(n_mc, -1), qc.unsqueeze(0).expand(n_mc, -1),
            d_mc, m_mc, pt_mc, c_mc, allow_right_zero_pad=allow_pad,
        )
        emp = torch.bincount(tok_mc, minlength=v_max).float() / float(n_mc)
        _, q_aligned = align_vocab_probs(pc, qc, allow_right_zero_pad=allow_pad)
        tv = 0.5 * float((emp - q_aligned).abs().sum().item())
        tvs[cname] = round(tv, 5)
        if tv >= 0.015:
            raise RuntimeError(f"Case {cname} exceeded TV floor: {tv}")
    print(f"Zero-Sync self-test PASSED: B={B}, L={L}, V={V}, K={K}, 0 explicit syncs, TVs={tvs}")
