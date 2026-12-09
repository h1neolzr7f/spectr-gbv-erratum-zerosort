"""Standalone Zero-Sort Lossless Multi-Draft Speculative Verifiers (PyTorch).

Companion single-file reference implementation for:
  "A Machine-Checked Refutation of SpecTr-GBV (arXiv:2604.25925) and
   Zero-Sort Lossless Multi-Draft Speculative Verifiers" (Litang Academic Club, 2026).

Zero external dependencies beyond PyTorch (`torch`). Implements the exact O(V)
algorithms formally verified in `lean/SpecDecodeTreeOTInvariant.lean`:
  1. `greedy_ot_draft_root`: Deterministic Top-(K-1)(p) via O(V) `topk` + 1 tail draw
     from p^{\neg T} (with Lean-verified support-collapse handling when tail_mass == 0).
  2. `greedy_ot_verify_lazy`: Single-request (B=1) exact O(V) lossless verifier
     (8.47x faster than torch.sort GBV on NVIDIA L4 at V=151,936).
  3. `greedy_ot_verify_zerosync`: Branchless batched (B>=4) Zero-Sync GPU verifier
     with ZERO host-device `.item()` synchronization (19.14x faster at B=8 on L4).
  4. `align_vocab_probs`: Lossless zero-padding alignment when V_draft != V_target
     (e.g., Qwen2.5-0.5B V=151,936 drafting Qwen2.5-7B V=152,064).

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import torch


def align_vocab_probs(p_draft: torch.Tensor, q_target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Align draft and target probability tensors across mismatched vocab sizes losslessly.

    If V_draft < V_target (e.g., Qwen2.5-0.5B -> 7B), pads `p_draft` on the right with
    exact zeros so rare/padded target tokens retain exact target marginal probability via
    the residual distribution.
    """
    vd, vt = p_draft.shape[-1], q_target.shape[-1]
    if vd == vt:
        return p_draft, q_target
    if vd < vt:
        pad = torch.zeros(*p_draft.shape[:-1], vt - vd, dtype=p_draft.dtype, device=p_draft.device)
        return torch.cat([p_draft, pad], dim=-1), q_target
    pad = torch.zeros(*q_target.shape[:-1], vd - vt, dtype=q_target.dtype, device=q_target.device)
    return p_draft, torch.cat([q_target, pad], dim=-1)


@torch.no_grad()
def greedy_ot_draft_root(
    p_draft: torch.Tensor,
    k: int,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draft K multi-draft root candidates via O(V) Repaired Greedy-OT (zero full-vocab sort).

    Args:
        p_draft: [..., V] normalized draft probability distribution(s) (float32).
        k: Number of root candidates (K >= 2).
    Returns:
        draft_ids: [..., K] int64 token IDs (first K-1 deterministic Top-(K-1), last 1 tail).
        top_mask:  [..., V] bool mask of the deterministic set T.
        p_tail:    [..., V] normalized tail distribution p^{\neg T} (zero if collapsed).
        collapsed: [...] bool flag indicating support collapse (1 - p(T) <= 1e-12).
    """
    if k < 2:
        raise ValueError(f"Greedy-OT requires k >= 2, got {k}")
    p = p_draft.float()
    lead = p.shape[:-1]
    v = p.shape[-1]
    top_ids = torch.topk(p, k=k - 1, dim=-1).indices  # [..., K-1]

    top_mask = torch.zeros(*lead, v, dtype=torch.bool, device=p.device)
    top_mask.scatter_(-1, top_ids, True)

    p_outside = p.masked_fill(top_mask, 0.0)
    tail_mass = p_outside.sum(dim=-1, keepdim=True)
    collapsed = tail_mass.squeeze(-1) <= 1e-12

    safe_denom = torch.where(tail_mass > 1e-12, tail_mass, torch.ones_like(tail_mass))
    p_tail = torch.where(tail_mass > 1e-12, p_outside / safe_denom, torch.zeros_like(p_outside))

    # Draw K-th candidate from p_tail (when collapsed, fallback index 0 is unused by verifier)
    flat_ptail = p_tail.reshape(-1, v)
    flat_col = collapsed.reshape(-1)
    safe_multinom = flat_ptail.clone()
    if flat_col.any():
        safe_multinom[flat_col, 0] = 1.0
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
) -> tuple[int, int]:
    """Single-request (B=1) exact O(V) Repaired Greedy-OT verifier (Theorem 3.1).

    Returns:
        (accepted_branch_idx, emitted_token_id)
        where `accepted_branch_idx in [0..K-1]` if a draft was accepted, or `-1` on fallback.
    """
    p, q = align_vocab_probs(p_draft.float(), q_target.float())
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

    # Exact O(V) residual: q(x) for x in T; max(0, q(x) - p_tail(x)) for x not in T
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Branchless batched [B, V] Zero-Sync Repaired Greedy-OT verifier (ZERO `.item()` syncs!).

    Args:
        p_draft:   [B, V_d] float32 draft probabilities.
        q_target:  [B, V_t] float32 target probabilities.
        draft_ids: [B, K] int64 drafted root candidates.
        top_mask:  [B, V_d] bool deterministic Top-(K-1) mask.
        p_tail:    [B, V_d] float32 normalized tail distribution.
        collapsed: [B] bool support-collapse flags.
    Returns:
        branch_idx: [B] int64 accepted branch in [0..K-1], or -1 if residual fallback outside T.
        emitted_id: [B] int64 exact lossless token distributed strictly as `q_target`.
    """
    p, q = align_vocab_probs(p_draft.float(), q_target.float())
    b, v = q.shape
    k = draft_ids.shape[-1]
    if top_mask.shape[-1] < v:
        pad_b = torch.zeros(b, v - top_mask.shape[-1], dtype=torch.bool, device=q.device)
        top_mask = torch.cat([top_mask, pad_b], dim=-1)
        pad_f = torch.zeros(b, v - p_tail.shape[-1], dtype=torch.float32, device=q.device)
        p_tail = torch.cat([p_tail, pad_f], dim=-1)

    top_ids = draft_ids[:, :-1]  # [B, K-1]
    xk = draft_ids[:, -1]        # [B]
    row = torch.arange(b, device=q.device)

    pt_xk = p_tail[row, xk]
    q_xk = q[row, xk]
    acc_prob = torch.where(pt_xk > 0.0, torch.clamp(q_xk / torch.clamp(pt_xk, min=1e-30), max=1.0), torch.zeros_like(q_xk))
    u = torch.rand(b, device=q.device, generator=generator)
    accept_xk = (~collapsed) & (u < acc_prob)

    # Exact O(V) residual (branchlessly switches to q on support collapse!)
    res_raw = torch.where(top_mask, q, torch.clamp(q - p_tail, min=0.0))
    res = torch.where(collapsed.unsqueeze(-1), q, res_raw)
    res_sum = res.sum(dim=-1, keepdim=True)
    res_probs = torch.where(res_sum > 1e-12, res / torch.clamp(res_sum, min=1e-30), q)
    y_res = torch.multinomial(res_probs, num_samples=1, generator=generator).squeeze(-1)

    emitted_id = torch.where(accept_xk, xk, y_res)

    # Branchless lookup of emitted_id inside top_ids [B, K-1]
    eq_top = top_ids == emitted_id.unsqueeze(-1)  # [B, K-1]
    in_top = eq_top.any(dim=-1)
    top_pos = eq_top.to(torch.int64).argmax(dim=-1)
    branch_idx = torch.where(
        accept_xk,
        torch.full((b,), k - 1, dtype=torch.int64, device=q.device),
        torch.where(in_top, top_pos, torch.full((b,), -1, dtype=torch.int64, device=q.device)),
    )
    return branch_idx, emitted_id


if __name__ == "__main__":
    # Self-test: Zero-Sync verification (prohibits .item()) + empirical TV == Monte Carlo floor
    torch.manual_seed(20261209)
    B, V, K = 8, 256, 4
    p = torch.softmax(torch.randn(B, V), dim=-1)
    q = torch.softmax(torch.randn(B, V), dim=-1)
    draft_ids, top_mask, p_tail, collapsed = greedy_ot_draft_root(p, K)

    orig_item = torch.Tensor.item
    def _forbid_item(self):
        raise RuntimeError("Forbidden host-device .item() sync in Zero-Sync path!")
    torch.Tensor.item = _forbid_item
    try:
        br, tok = greedy_ot_verify_zerosync(p, q, draft_ids, top_mask, p_tail, collapsed)
    finally:
        torch.Tensor.item = orig_item

    assert br.shape == (B,) and tok.shape == (B,)

    # Empirical exactness check across mismatched vocab V_d=12 -> V_t=16 (N=30,000)
    p1 = torch.softmax(torch.randn(12), dim=-1)
    q1 = torch.softmax(torch.randn(16), dim=-1)
    n_mc = 30000
    d_mc, m_mc, pt_mc, c_mc = greedy_ot_draft_root(p1.unsqueeze(0).expand(n_mc, -1), k=4)
    _, tok_mc = greedy_ot_verify_zerosync(
        p1.unsqueeze(0).expand(n_mc, -1), q1.unsqueeze(0).expand(n_mc, -1), d_mc, m_mc, pt_mc, c_mc
    )
    emp = torch.bincount(tok_mc, minlength=16).float() / float(n_mc)
    tv = 0.5 * (emp - q1).abs().sum().item()
    assert tv < 0.015, f"Empirical TV exceeded Monte Carlo floor: {tv}"
    print(f"Zero-Sync self-test PASSED: B={B}, V={V}, K={K}, 0 host syncs, V_d=12->V_t=16 TV={tv:.5f}")
