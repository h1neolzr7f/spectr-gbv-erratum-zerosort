/-!
# Multi-Draft Optimal Transport & Tree Traversal Speculative Decoding Gene Library
# (Pure Lean 4.36.0 Core — Zero Mathlib, Zero `sorry`, Zero `native_decide`, Zero Extra Axioms)

Primary sources:
  - `arXiv:2502.18779v2` (*Towards Optimal Multi-draft Speculative Decoding*, Hu et al., Nov 2026)
  - `arXiv:2505.12398` (*Traversal Verification for Speculative Tree Decoding*, May 2025)
  - `arXiv:2604.25925` (*SpecTr-GBV*, Apr 2026 — formally refuted via exact counterexample!)

Machine-checked invariants (12 theorems):
  1. `min_add_pos_sub`: `min a b + max 0 (a - b) = a`.
  2. `greedy_ot_tail_prob_ge`: for `0 < t ≤ 1` and `0 ≤ q`, `q ≤ q / t`.
  3. `greedy_ot_exact_marginal_in_top`: for `y ∈ T`, residual mass restores exact target `p(y)`.
  4. `greedy_ot_exact_marginal_outside_top`: for `y ∉ T`, accepted + residual mass equals `p(y)`.
  5. `greedy_ot_acceptance_dominates_single`: unconditional dominance
     `α_Greedy(p, q, T) ≥ ∑_x min(p(x), q(x))` for ALL valid `p, q` and ANY subset `T` with `q(T) < 1`.
  6. `greedy_ot_acceptance_le_one`: `α_Greedy(p, q, T) ≤ ∑_x p(x)`.
  7. `greedy_ot_tail_collapse_repair_dominates`: when `q(T) = 1` (support collapse singularity),
     exact repair `Y ~ p` accepts with probability `∑_{x ∈ T} p(x) ≥ ∑_x min(p(x), q(x))` with zero `0/0`.
  8. `traversal_pointwise_conservation`: `min (w * p x) (q x) + max 0 (w * p x - q x) = w * p x`.
  9. `traversal_sum_conservation`: finite-sum lifting of pointwise conservation.
 10. `traversal_step_telescoping_identity`: exact leaf-elimination telescoping identity
     `a + (1 - a) * (r / (r + 1 - w)) = w` when `a + r = w` and `r + 1 - w > 0`.
 11. `traversal_accept_prob_bounds`: `0 ≤ r / (r + 1 - w) ≤ 1` for `0 ≤ w ≤ 1`, `0 ≤ r`, `r + 1 - w > 0`.
 12. `spectr_gbv_alg1_target_distortion_counterexample`: exact rational refutation of `arXiv:2604.25925`
     Alg 1 on `V = 2, K = 2, L = 1, p = [1/2, 1/2], q = [9/10, 1/10]`, proving output prob of token 0
     is `755 / 810 ≠ 9 / 10` (exact distortion `13 / 405 > 0`).
-/

namespace SpecDecodeTreeOTInvariant

-- ---------------------------------------------------------------------------
-- Pure Rat helpers (no Mathlib)
-- ---------------------------------------------------------------------------

private def posPart (x : Rat) : Rat :=
  if (0 : Rat) ≤ x then x else 0

private def rmin (a b : Rat) : Rat :=
  if a ≤ b then a else b

private def finSum : (n : Nat) → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => finSum n (fun i => f i.castSucc) + f (Fin.last n)

private theorem rat_sub_mul (a b c : Rat) : (a - b) * c = a * c - b * c := by
  rw [Rat.sub_eq_add_neg, Rat.add_mul, Rat.neg_mul, ← Rat.sub_eq_add_neg]

private theorem rat_mul_sub (a b c : Rat) : a * (b - c) = a * b - a * c := by
  rw [Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_neg, ← Rat.sub_eq_add_neg]

private theorem rat_add_le_add {a b c d : Rat} (hab : a ≤ b) (hcd : c ≤ d) : a + c ≤ b + d :=
  Rat.le_trans (Rat.add_le_add_right.mpr hab) (Rat.add_le_add_left.mpr hcd)

private theorem rat_mul_nonneg {a b : Rat} (ha : (0 : Rat) ≤ a) (hb : (0 : Rat) ≤ b) : (0 : Rat) ≤ a * b := by
  have h := Rat.mul_le_mul_of_nonneg_left hb ha
  simpa [Rat.mul_zero] using h

private theorem rat_ne_zero_of_pos {a : Rat} (ha : (0 : Rat) < a) : a ≠ 0 := by
  intro h; rw [h] at ha; exact Rat.lt_irrefl ha

private theorem rat_inv_nonneg_of_pos {a : Rat} (ha : (0 : Rat) < a) : (0 : Rat) ≤ a⁻¹ := by
  have hne : a ≠ 0 := rat_ne_zero_of_pos ha
  have hnot : ¬ (a⁻¹ < 0) := by
    intro hlt
    have hneg : (0 : Rat) ≤ -a⁻¹ := by
      have h1 : a⁻¹ + (-a⁻¹) ≤ (0 : Rat) + (-a⁻¹) := Rat.add_le_add_right.mpr (Rat.le_of_lt hlt)
      rw [Rat.add_neg_cancel, Rat.zero_add] at h1
      exact h1
    have hprod : (0 : Rat) ≤ a * (-a⁻¹) := rat_mul_nonneg (Rat.le_of_lt ha) hneg
    rw [Rat.mul_neg, Rat.mul_inv_cancel a hne] at hprod
    exact (by decide : ¬ ((0 : Rat) ≤ -(1 : Rat))) hprod
  exact Rat.not_lt.mp hnot

private theorem rat_div_nonneg {a b : Rat} (ha : (0 : Rat) ≤ a) (hb : (0 : Rat) < b) : (0 : Rat) ≤ a / b := by
  rw [Rat.div_def]
  exact rat_mul_nonneg ha (rat_inv_nonneg_of_pos hb)

private theorem rat_div_le_one {a b : Rat} (hab : a ≤ b) (hb : (0 : Rat) < b) : a / b ≤ 1 := by
  have hne : b ≠ 0 := rat_ne_zero_of_pos hb
  have hinv := rat_inv_nonneg_of_pos hb
  have hmul : a * b⁻¹ ≤ b * b⁻¹ := Rat.mul_le_mul_of_nonneg_right hab hinv
  rw [Rat.mul_inv_cancel b hne] at hmul
  simpa [Rat.div_def] using hmul

private theorem rat_sub_nonneg_of_le {a b : Rat} (h : a ≤ b) : (0 : Rat) ≤ b - a := by
  have h1 : a + (-a) ≤ b + (-a) := Rat.add_le_add_right.mpr h
  rw [Rat.add_neg_cancel] at h1
  simpa [Rat.sub_eq_add_neg] using h1

private theorem rat_le_of_sub_nonneg {a b : Rat} (h : (0 : Rat) ≤ b - a) : a ≤ b := by
  have h1 : (0 : Rat) + a ≤ (b - a) + a := Rat.add_le_add_right.mpr h
  rw [Rat.zero_add, Rat.sub_add_cancel] at h1
  exact h1

private theorem rmin_le_left (a b : Rat) : rmin a b ≤ a := by
  unfold rmin
  by_cases h : a ≤ b
  · simp [h]
  · simp [h]; exact Rat.le_of_lt (Rat.not_le.mp h)

private theorem rmin_le_right (a b : Rat) : rmin a b ≤ b := by
  unfold rmin
  by_cases h : a ≤ b
  · simp [h]
  · simp [h]

private theorem rmin_le_rmin_right {a b c : Rat} (hbc : b ≤ c) : rmin a b ≤ rmin a c := by
  unfold rmin
  by_cases hab : a ≤ b
  · have hac : a ≤ c := Rat.le_trans hab hbc
    simp [hab, hac]
  · simp [hab]
    by_cases hac : a ≤ c
    · simp [hac]; exact Rat.le_of_lt (Rat.not_le.mp hab)
    · simp [hac]; exact hbc

private theorem finSum_add (n : Nat) (f g : Fin n → Rat) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => simp [finSum, Rat.add_zero]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    rw [Rat.add_assoc, ← Rat.add_assoc (finSum k (fun i => g i.castSucc)) (f (Fin.last k))]
    rw [Rat.add_comm (finSum k (fun i => g i.castSucc)) (f (Fin.last k))]
    rw [Rat.add_assoc, ← Rat.add_assoc]

private theorem finSum_mul_left (n : Nat) (c : Rat) (f : Fin n → Rat) :
    finSum n (fun i => c * f i) = c * finSum n f := by
  induction n with
  | zero => simp [finSum, Rat.mul_zero]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), Rat.mul_add]

private theorem finSum_le_finSum (n : Nat) (f g : Fin n → Rat) (h : ∀ i, f i ≤ g i) :
    finSum n f ≤ finSum n g := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    exact rat_add_le_add (ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc))
      (h (Fin.last k))

private theorem finSum_congr (n : Nat) (f g : Fin n → Rat) (h : ∀ i, f i = g i) :
    finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc), h (Fin.last k)]

-- ---------------------------------------------------------------------------
-- 1. Core Algebraic Splitting Gene
-- ---------------------------------------------------------------------------

/-- Theorem 1: Fundamental speculative acceptance/residual split `min(a, b) + max(0, a - b) = a`. -/
theorem min_add_pos_sub (a b : Rat) : rmin a b + posPart (a - b) = a := by
  unfold rmin posPart
  by_cases h : a ≤ b
  · simp only [h, ite_true]
    by_cases h0 : (0 : Rat) ≤ a - b
    · have hba : b ≤ a := rat_le_of_sub_nonneg h0
      have heq : a = b := Rat.le_antisymm h hba
      rw [heq, Rat.sub_self]
      simp [Rat.add_zero]
    · simp only [h0, ite_false, Rat.add_zero]
  · simp only [h, ite_false]
    have hba : b ≤ a := Rat.le_of_lt (Rat.not_le.mp h)
    have h0 : (0 : Rat) ≤ a - b := rat_sub_nonneg_of_le hba
    simp only [h0, ite_true]
    rw [Rat.add_comm, Rat.sub_add_cancel]

-- ---------------------------------------------------------------------------
-- 2. Greedy-OT Multi-Draft Verification (arXiv:2502.18779v2 Sec 5 + Repair)
-- ---------------------------------------------------------------------------

/-- Theorem 2: Renormalizing draft tail `q / t` with `0 < t ≤ 1` never shrinks probabilities. -/
theorem greedy_ot_tail_prob_ge {q t : Rat} (hq : (0 : Rat) ≤ q) (ht_pos : (0 : Rat) < t) (ht_le : t ≤ 1) :
    q ≤ q / t := by
  have hne : t ≠ 0 := rat_ne_zero_of_pos ht_pos
  have hqt : q * t ≤ q * 1 := Rat.mul_le_mul_of_nonneg_left ht_le hq
  rw [Rat.mul_one] at hqt
  have hinv := rat_inv_nonneg_of_pos ht_pos
  have hmul : (q * t) * t⁻¹ ≤ q * t⁻¹ := Rat.mul_le_mul_of_nonneg_right hqt hinv
  rw [Rat.mul_assoc, Rat.mul_inv_cancel t hne, Rat.mul_one] at hmul
  simpa [Rat.div_def] using hmul

/-- Residual distribution numerator for Greedy-OT with deterministic set `inTop` and tail mass `t`. -/
def greedyOtTailLaw (q : Fin n → Rat) (inTop : Fin n → Bool) (t : Rat) (i : Fin n) : Rat :=
  if inTop i then 0 else q i / t

/-- Unnormalized Greedy-OT residual mass at token `i`: `max(0, p(i) - q^{\neg T}(i))`. -/
def greedyOtResidualMass (p q : Fin n → Rat) (inTop : Fin n → Bool) (t : Rat) (i : Fin n) : Rat :=
  posPart (p i - greedyOtTailLaw q inTop t i)

/-- Theorem 3: For every deterministic top token `y ∈ T`, its exact Greedy-OT residual mass
equals `p(y)`, so total emitted probability for `y` is `0 + p(y) = p(y)`. -/
theorem greedy_ot_exact_marginal_in_top
    {n : Nat} (p q : Fin n → Rat) (inTop : Fin n → Bool) (t : Rat)
    (y : Fin n) (hp : (0 : Rat) ≤ p y) (hy : inTop y = true) :
    greedyOtResidualMass p q inTop t y = p y := by
  unfold greedyOtResidualMass greedyOtTailLaw posPart
  rw [hy]
  simp only [ite_true]
  have hsub : p y - 0 = p y := by
    rw [Rat.sub_eq_add_neg]
    have h0 : -(0 : Rat) = 0 := by decide
    rw [h0, Rat.add_zero]
  rw [hsub]
  simp only [hp, ite_true]

/-- Theorem 4: For every tail token `y ∉ T`, accepted mass `min(p(y), q^{\neg T}(y))` plus
residual mass `max(0, p(y) - q^{\neg T}(y))` equals exact target `p(y)`. -/
theorem greedy_ot_exact_marginal_outside_top
    {n : Nat} (p q : Fin n → Rat) (inTop : Fin n → Bool) (t : Rat) (y : Fin n) :
    rmin (p y) (greedyOtTailLaw q inTop t y) + greedyOtResidualMass p q inTop t y = p y := by
  unfold greedyOtResidualMass
  exact min_add_pos_sub (p y) (greedyOtTailLaw q inTop t y)

/-- Greedy-OT acceptance contribution of token `i` (Theorem 8 of arXiv:2502.18779v2). -/
def greedyOtAcceptTerm (p q : Fin n → Rat) (inTop : Fin n → Bool) (t : Rat) (i : Fin n) : Rat :=
  if inTop i then p i else rmin (p i) (q i / t)

/-- Theorem 5 (Unconditional Dominance): For ANY distributions `p, q` and ANY deterministic prefix
set `T` with `0 < t ≤ 1` (`t = 1 - q(T)`), Greedy-OT acceptance rate dominates single-draft SD:
`∑_{i ∈ T} p(i) + ∑_{i ∉ T} min(p(i), q(i)/t) ≥ ∑_i min(p(i), q(i))`. -/
theorem greedy_ot_acceptance_dominates_single
    {n : Nat} (p q : Fin n → Rat) (inTop : Fin n → Bool) (t : Rat)
    (hq : ∀ i, (0 : Rat) ≤ q i) (ht_pos : (0 : Rat) < t) (ht_le : t ≤ 1) :
    finSum n (fun i => rmin (p i) (q i)) ≤ finSum n (greedyOtAcceptTerm p q inTop t) := by
  apply finSum_le_finSum
  intro i
  unfold greedyOtAcceptTerm
  cases h : inTop i
  · simp only [Bool.false_eq_true, ite_false]
    exact rmin_le_rmin_right (greedy_ot_tail_prob_ge (hq i) ht_pos ht_le)
  · simp only [ite_true]
    exact rmin_le_left (p i) (q i)

/-- Theorem 6: Greedy-OT acceptance rate never exceeds `∑_i p(i)` (so `≤ 1` for normalized `p`). -/
theorem greedy_ot_acceptance_le_one
    {n : Nat} (p q : Fin n → Rat) (inTop : Fin n → Bool) (t : Rat) :
    finSum n (greedyOtAcceptTerm p q inTop t) ≤ finSum n p := by
  apply finSum_le_finSum
  intro i
  unfold greedyOtAcceptTerm
  cases h : inTop i
  · simp only [Bool.false_eq_true, ite_false]
    exact rmin_le_left (p i) (q i / t)
  · simp only [ite_true]
    exact Rat.le_refl

/-- Theorem 7 (Trap #1 Tail-Collapse Repair): When `q` is fully supported inside `T`
(`∀ i, inTop i = false → q i = 0`, so `1 - q(T) = 0`), sampling `Y ~ p` and accepting iff `Y ∈ T`
avoids `0/0` and still dominates single-draft SD: `∑_{i ∈ T} p(i) ≥ ∑_i min(p(i), q(i))`. -/
theorem greedy_ot_tail_collapse_repair_dominates
    {n : Nat} (p q : Fin n → Rat) (inTop : Fin n → Bool)
    (hsupp : ∀ i, inTop i = false → q i = 0) :
    finSum n (fun i => rmin (p i) (q i)) ≤ finSum n (fun i => if inTop i then p i else 0) := by
  apply finSum_le_finSum
  intro i
  cases h : inTop i
  · simp only [Bool.false_eq_true, ite_false]
    rw [hsupp i h]
    exact rmin_le_right (p i) 0
  · simp only [ite_true]
    exact rmin_le_left (p i) (q i)

-- ---------------------------------------------------------------------------
-- 3. Traversal Verification & Lazy Block Verification (arXiv:2505.12398 Eq 1-3)
-- ---------------------------------------------------------------------------

/-- Theorem 8: Pointwise conservation for weighted residual at prefix weight `w`. -/
theorem traversal_pointwise_conservation (w px qx : Rat) :
    rmin (w * px) qx + posPart (w * px - qx) = w * px :=
  min_add_pos_sub (w * px) qx

/-- Theorem 9: Summed conservation `∑ min(w*p(x), q(x)) + ∑ max(0, w*p(x) - q(x)) = w * ∑ p(x)`. -/
theorem traversal_sum_conservation {n : Nat} (w : Rat) (p q : Fin n → Rat) :
    finSum n (fun i => rmin (w * p i) (q i)) + finSum n (fun i => posPart (w * p i - q i)) =
      w * finSum n p := by
  rw [← finSum_add, ← finSum_mul_left]
  exact finSum_congr n _ _ (fun i => traversal_pointwise_conservation w (p i) (q i))

/-- Theorem 10 (Inductive Leaf-to-Root Telescoping Identity — Eq. (3) of arXiv:2505.12398):
If accepted mass `a` and residual mass `r` satisfy `a + r = w` and `r + 1 - w > 0`, then
setting parent backup acceptance `h = r / (r + 1 - w)` satisfies `a + (1 - a) * h = w` identically! -/
theorem traversal_step_telescoping_identity
    {w a r : Rat} (hsum : a + r = w) (hden : r + (1 - w) ≠ 0) :
    a + (1 - a) * (r / (r + (1 - w))) = w := by
  have h1ma : 1 - a = r + (1 - w) := by
    rw [← hsum]
    rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.neg_add]
    rw [Rat.add_comm r, Rat.add_assoc, Rat.add_assoc (-a), Rat.neg_add_cancel, Rat.add_zero]
  rw [h1ma, Rat.div_def, ← Rat.mul_assoc, Rat.mul_comm (r + (1 - w)) r, Rat.mul_assoc]
  rw [Rat.mul_inv_cancel (r + (1 - w)) hden, Rat.mul_one]
  exact hsum

/-- Theorem 11: Backup acceptance probability `h = r / (r + (1 - w))` lies in `[0, 1]`. -/
theorem traversal_accept_prob_bounds
    {w r : Rat} (hw_le : w ≤ 1) (hr_nn : (0 : Rat) ≤ r) (hden_pos : (0 : Rat) < r + (1 - w)) :
    (0 : Rat) ≤ r / (r + (1 - w)) ∧ r / (r + (1 - w)) ≤ 1 := by
  constructor
  · exact rat_div_nonneg hr_nn hden_pos
  · have h1mw : (0 : Rat) ≤ 1 - w := rat_sub_nonneg_of_le hw_le
    have hle : r ≤ r + (1 - w) := by
      have h : r + 0 ≤ r + (1 - w) := Rat.add_le_add_left.mpr h1mw
      simpa [Rat.add_zero] using h
    exact rat_div_le_one hle hden_pos

-- ---------------------------------------------------------------------------
-- 4. Formal Counterexample Refuting arXiv:2604.25925 (SpecTr-GBV Alg 1)
-- ---------------------------------------------------------------------------

/-- Theorem 12 (Refutation of SpecTr-GBV Alg 1, arXiv:2604.25925):
On `V = 2, K = 2, L = 1`, draft `p = [1/2, 1/2]`, target `q = [9/10, 1/10]`,
Eq. (3) yields `h_0 = (9/10 * (1 - (4/9)^2)) / (3/4) = 26/27` and `h_1 = 2/15`,
Eq. (4) yields `p_res = [1, 0]`. Executing Algorithm 1 sequentially across `x_1, x_2 ~ p`
gives exact output probability `755 / 810` for token 0 instead of `9 / 10 = 729 / 810`,
proving an irreducible target-distribution distortion of `13 / 405 > 0`. -/
theorem spectr_gbv_alg1_target_distortion_counterexample :
    let p0 : Rat := 1 / 2
    let p1 : Rat := 1 / 2
    let q0 : Rat := 9 / 10
    let q1 : Rat := 1 / 10
    let h0 : Rat := (q0 * (1 - (1 - p0 / q0) * (1 - p0 / q0))) / (1 - (1 - p0) * (1 - p0))
    let h1 : Rat := (q1 * (1 - (1 - 1) * (1 - 1))) / (1 - (1 - p1) * (1 - p1))
    let out0 : Rat :=
      (p0 * p0) * (h0 + (1 - h0) * 1) +
      (p0 * p1) * (h0 + (1 - h0) * (1 - h1) * 1) +
      (p1 * p0) * ((1 - h1) * (h0 + (1 - h0) * 1)) +
      (p1 * p1) * ((1 - h1) * 1)
    out0 = 755 / 810 ∧ out0 - q0 = 13 / 405 ∧ out0 ≠ q0 := by
  dsimp only
  have hh0 : ((9 : Rat) / 10 * (1 - (1 - (1 / 2) / (9 / 10)) * (1 - (1 / 2) / (9 / 10)))) /
      (1 - (1 - 1 / 2) * (1 - 1 / 2)) = 26 / 27 := by grind
  have hh1 : ((1 : Rat) / 10 * (1 - (1 - 1) * (1 - 1))) /
      (1 - (1 - 1 / 2) * (1 - 1 / 2)) = 2 / 15 := by grind
  rw [hh0, hh1]
  grind

/-- Theorem 13 (No-H Variant Still Distorted):
Even if rejected-set skipping (`x_k ∉ H`) is removed from SpecTr-GBV Alg. 1 so duplicate
drafts are re-tested independently, the `(1, 1)` outcome changes from `(1 - h1)` to
`(1 - h1)^2` and exact emission probability for token 0 becomes `1829 / 2025 ≠ 9 / 10`
(exact irreducible target-distribution distortion `13 / 4050 > 0`). -/
theorem spectr_gbv_alg1_no_H_distortion_counterexample :
    let p0 : Rat := 1 / 2
    let p1 : Rat := 1 / 2
    let q0 : Rat := 9 / 10
    let q1 : Rat := 1 / 10
    let h0 : Rat := (q0 * (1 - (1 - p0 / q0) * (1 - p0 / q0))) / (1 - (1 - p0) * (1 - p0))
    let h1 : Rat := (q1 * (1 - (1 - 1) * (1 - 1))) / (1 - (1 - p1) * (1 - p1))
    let out0_noH : Rat :=
      (p0 * p0) * (h0 + (1 - h0) * h0 + (1 - h0) * (1 - h0) * 1) +
      (p0 * p1) * (h0 + (1 - h0) * (1 - h1) * 1) +
      (p1 * p0) * ((1 - h1) * (h0 + (1 - h0) * 1)) +
      (p1 * p1) * ((1 - h1) * (1 - h1) * 1)
    out0_noH = 1829 / 2025 ∧ out0_noH - q0 = 13 / 4050 ∧ out0_noH ≠ q0 := by
  dsimp only
  have hh0 : ((9 : Rat) / 10 * (1 - (1 - (1 / 2) / (9 / 10)) * (1 - (1 / 2) / (9 / 10)))) /
      (1 - (1 - 1 / 2) * (1 - 1 / 2)) = 26 / 27 := by grind
  have hh1 : ((1 : Rat) / 10 * (1 - (1 - 1) * (1 - 1))) /
      (1 - (1 - 1 / 2) * (1 - 1 / 2)) = 2 / 15 := by grind
  rw [hh0, hh1]
  grind

end SpecDecodeTreeOTInvariant
