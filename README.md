# A Machine-Checked Refutation of SpecTr-GBV (arXiv:2604.25925) and Zero-Sort Lossless Multi-Draft Speculative Verifiers

[![CI](https://github.com/h1neolzr7f/spectr-gbv-erratum-zerosort/actions/workflows/verify.yml/badge.svg)](https://github.com/h1neolzr7f/spectr-gbv-erratum-zerosort/actions/workflows/verify.yml)
[![HF Space](https://img.shields.io/badge/HuggingFace-Interactive%20Lab-yellow.svg)](https://huggingface.co/spaces/master-is-six/verified-ai-systems-lab)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24994595.svg)](https://doi.org/10.5281/zenodo.24994595)

Companion formally verified artifact for our preprint refuting Theorem 4.2 of *SpecTr-GBV* (`arXiv:2604.25925v1`) in pure Lean 4.36.0 core and providing zero-sort lossless multi-draft / tree speculative verifiers verified on NVIDIA L4 24GB (`Qwen2.5-0.5B-Instruct` → `Qwen2.5-7B-Instruct`).

## Key Machine-Checked Findings

1. **Formal Refutation (`spectr_gbv_alg1_target_distortion_counterexample`)**:
   - On `V = 2, K = 2, L = 1`, draft `p = [1/2, 1/2]`, target `q = [9/10, 1/10]`, literal execution of `arXiv:2604.25925v1` Algorithm 1 (with rejected set `H` and early `break`) emits token `0` with exact probability **`755/810 = 151/162 != 9/10`** (`TV = 13/405 ≈ 0.0321`).
   - Removing `H`-skipping still distorts the target law (`1829/2025 != 9/10`, `TV = 13/4050`).
   - On a 20×20 rational grid of all `380` distinct `(p0, q0)` pairs, **`380/380` (100%)** are distorted (up to `TV = 11/100 = 0.1100`).
   - Eq. (4) hits a `0/0` singularity whenever `p == q`.
   - **Large-vocabulary Zipfian scaling (`V = 1,000, N = 100,000`)**: distortion scales *monotonically upward* with draft count `K ∈ {2, 4, 8}` (`TV = 0.1343 → 0.1893 → 0.2195`, Pearson `Chi2(19) = 7,961.84 → 16,358.40 → 22,241.45`), while Repaired Greedy-OT stays indistinguishable from exact Oracle AR (`Chi2(19) = 8.19–24.82`).
2. **Constructive Zero-Sort Lossless Replacements (11 Lean 4.36.0 Theorems) & Real L4 Hardware Validation**:
   - Repaired Greedy-OT (`arXiv:2502.18779v2` + support-collapse repair), Repaired Traversal-WOR telescoping (`arXiv:2505.12398`), and FR-Spec shortlist rare-token recovery (`arXiv:2502.14856`), zero Mathlib, zero `sorry`, standard axioms only (`propext`, `Classical.choice`, `Quot.sound`).
   - Benchmarked on real NVIDIA L4 24GB (`Qwen2.5-0.5B-Instruct` → `Qwen2.5-7B-Instruct`, BF16, 28 layers): `19.14×` batched Zero-Sync CUDA verifier speedup (`B = 8`), `4.29×` real 32K FR-Spec LM-head speedup, verified 28-layer KV-cache parity (`top1_match = True`, exact `0.0` single-step tree KV commit), and up to `2.33×` end-to-end throughput (`39.5 tok/s`).

## Quickstart: Drop-In Single-File PyTorch Verifier

`python/zerosort_verifier.py` provides the exact standalone O(V) Repaired Greedy-OT verifier (`greedy_ot_verify_lazy` for `B=1`, `greedy_ot_verify_zerosync` for `B>=4` with zero `.item()` syncs):

```python
import torch
from python.zerosort_verifier import greedy_ot_draft_root, greedy_ot_verify_zerosync

p = torch.softmax(torch.randn(8, 151936), dim=-1)  # draft probs
q = torch.softmax(torch.randn(8, 152064), dim=-1)  # target probs (auto-aligned!)
draft_ids, top_mask, p_tail, collapsed = greedy_ot_draft_root(p, k=4)
branch_idx, emitted_tokens = greedy_ot_verify_zerosync(p, q, draft_ids, top_mask, p_tail, collapsed)
```

## Reproducibility

```bash
# 1. Verify Lean 4.36.0 proof directly
make lean

# 2. Run independent stdlib-only exact rational verifier + Lean axiom & SHA-256 audit
make verify

# 3. Compile preprint PDF (requires tectonic)
make pdf
```

## Directory Layout

- `lean/SpecDecodeTreeOTInvariant.lean` — Pure Lean 4.36.0 core proof (12 theorems, 344 lines)
- `lean/lean-toolchain`, `lean/lakefile.toml` — Pinned toolchain (`leanprover/lean4:v4.36.0`)
- `scripts/independent_verify.py` — Zero-dependency stdlib Python rational verifier
- `scripts/review_harness.py` — Automated claim-evidence, Lean traceability & Zenodo readiness audit
- `paper/main.tex`, `paper/refs.bib` — Preprint LaTeX source & verified bibliography
- `reports/verification_report.json`, `reports/prior_art_report.json` — Timestamped Stage 1 & 2 evidence
