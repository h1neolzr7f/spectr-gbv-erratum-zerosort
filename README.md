# A Machine-Checked Refutation of SpecTr-GBV (arXiv:2604.25925) and Zero-Sort Lossless Multi-Draft Speculative Verifiers

[![CI](https://github.com/h1neolzr7f/spectr-gbv-erratum-zerosort/actions/workflows/verify.yml/badge.svg)](https://github.com/h1neolzr7f/spectr-gbv-erratum-zerosort/actions/workflows/verify.yml)
[![HF Space](https://img.shields.io/badge/HuggingFace-Interactive%20Lab-yellow.svg)](https://huggingface.co/spaces/master-is-six/verified-ai-systems-lab)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24994595.svg)](https://doi.org/10.5281/zenodo.24994595)

Companion formally verified artifact (`v1.0.2`) refuting Theorem 4.2 of *SpecTr-GBV* (`arXiv:2604.25925v1`, restricted strictly to the printed Algorithm 1 / Eqs. (3)–(4) and stated assumptions) via an executable finite-state probabilistic interpreter in pure Lean 4.36.0 core, together with zero-sort lossless multi-draft verifiers and equal-work CUDA benchmarks.

> **Review Status**: Neither a Zenodo DOI, green CI, nor machine-checked rational lemmas constitute independent peer review. Typed claim-to-evidence anchors live in `reports/claims_manifest.json`.

## Key Machine-Checked & Empirical Findings (`v1.0.2`)

1. **Executable-Interpreter Formal Refutation (`lean/SpecDecodeTreeOTInvariant.lean`, 14 Theorems, 494 Lines)**:
   - Encodes an executable finite-state probabilistic interpreter (`evalSpecTrGBVLoop` + `spectrGBVMarginalK2`) of `arXiv:2604.25925v1` Algorithm 1 (with `H`, early `break`, Eqs. (3)–(4), and ordered i.i.d. draws).
   - On `V = 2, K = 2, L = 1`, `p = [1/2, 1/2]`, `q = [9/10, 1/10]`, proves exact emission **`755/810 = 151/162 != 9/10`** (`TV = 13/405`, Theorem 12) and without `H`: **`1829/2025 != 9/10`** (`TV = 13/4050`, Theorem 13).
   - **Reachable `p = q` `0/0` singularity (Theorem 14)**: proves that at `p = q = [1/2, 1/2]`, `h(0) = h(1) = 2/3 < 1`, so Eq. (4) is `0/0` AND Algorithm 1 actually enters that `0/0` branch with positive probability **`2/9`** (with `H`) and **`1/9`** (without `H`).
   - On a 20×20 rational grid (`380` distinct pairs), **`380/380` (100%)** are distorted (up to `TV = 11/100`). On `V = 1,000` Zipfian vocabulary (`N = 100,000`), distortion grows monotonically with `K ∈ {2, 4, 8}` (`TV = 0.1343 → 0.2195`, `Chi2(19) = 7,961.84 → 22,241.45`), while Repaired Greedy-OT stays at the Oracle AR floor (`Chi2(19) ≤ 24.82`).
2. **Constructive Zero-Sort Replacements (11 Lean Rational Theorems) & Equal-Work CUDA Benchmark**:
   - Repaired Greedy-OT (`arXiv:2502.18779v2` + support-collapse repair) and Repaired Traversal-WOR telescoping (`arXiv:2505.12398`), zero Mathlib, zero `sorry`, standard axioms only (`Rat` exactness; float32/BF16 numerical edges audited separately across 10 seeds × 50k CUDA draws).
   - **Equal-Work `[B, L=4, V=151,936]` NVIDIA Tesla T4 CUDA Benchmark (`data/gpu_equal_work_v2.json`, 30 iters)**: ZeroSync Greedy-OT achieves **`1.73×` (`B=1`)** and **`1.84×` (`B=8`)** complete draft+verify speedup over batched Sort-GBV (**`3.17×` verify-only**; `3.50×–6.02×` faster than serial Lazy at `B=8`). CUDA `torch.profiler` verifies `0` explicit Python `.item()`/`.any()` syncs and transparently reveals `1` internal ATen `multinomial` CUDA sync.

## Quickstart: Drop-In Single-File PyTorch Verifier

`python/zerosort_verifier.py` enforces an explicit shared-prefix tokenizer contract (`verify_tokenizer_compatibility`), branchless drafting (`torch.where`, zero `if .any()`), and supports `[B, V]` and `[B, L, V]` blocks:

```python
import torch
from python.zerosort_verifier import (
    verify_tokenizer_compatibility,
    greedy_ot_draft_root,
    greedy_ot_verify_zerosync,
)

# Verify shared prefix before right-padding mismatched vocabularies
verify_tokenizer_compatibility(draft_vocab, target_vocab)
p = torch.softmax(torch.randn(8, 4, 151936), dim=-1)
q = torch.softmax(torch.randn(8, 4, 152064), dim=-1)
draft_ids, top_mask, p_tail, collapsed = greedy_ot_draft_root(p, k=4, validate_inputs=False)
branch_idx, emitted_tokens = greedy_ot_verify_zerosync(
    p, q, draft_ids, top_mask, p_tail, collapsed,
    allow_right_zero_pad=True, validate_inputs=False,
)
```

## Reproducibility

```bash
make lean    # Verify Lean 4.36.0 proof directly (14 theorems, 494 lines)
make verify  # Independent stdlib-only exact rational verifier + SHA-256 audit
make pdf     # Compile preprint PDF (requires tectonic)
python3 scripts/bench_zerosort_verifier.py --vocab 151936 --k 4 --l 4 --warmup 10 --iters 30
```

## Directory Layout

- `lean/SpecDecodeTreeOTInvariant.lean` — Pure Lean 4.36.0 core proof (14 public theorems, 494 lines)
- `python/zerosort_verifier.py` — Standalone PyTorch verifier with tokenizer contract & branchless drafting
- `scripts/bench_zerosort_verifier.py` — Equal-work `[B, L, V]` verifier benchmark + CUDA `torch.profiler` sync audit
- `scripts/independent_verify.py` — Zero-dependency stdlib Python rational verifier
- `data/gpu_equal_work_v2.json` — Raw equal-work Tesla T4 CUDA benchmark + 10-seed numerical edge audit
- `reports/claims_manifest.json` — Typed claim-to-evidence manifest
