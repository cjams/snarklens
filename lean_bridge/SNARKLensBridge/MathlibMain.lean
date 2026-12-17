-- Copyright 2026 SNARKLens Contributors
-- SPDX-License-Identifier: Apache-2.0
import SNARKLensBridge.Link.SoundSNARKLens

/-!
# `SNARKLensBridge.MathlibMain` — Human-Auditable Mathlib + FlashProve Top-Level Theorems

This file is the **single human-auditable entry point** for SNARKLens's formal verification.
Every public definition and theorem statement in this file uses **strictly standard Mathlib
types** (`ZMod Code.pGold`, `Cb.Gl.E`, `∑`, `∏`, `Finset.univ.filter`, `Finset.card`,
`Fintype.card`, `ℝ≥0∞`) together with unmodified upstream FlashProve definitions
(`VerifierAndGoals`, `VerifiableInference`, `ZKCP`) and explicit numeric literals — with
**zero** custom `SNARKLens.*` or `SNARKLensBridge.*` symbols appearing in any public statement.

**What a human reviewer needs to audit (and what they do NOT need to audit):**
- A reviewer only needs to check that the short self-contained definitions in Section 1
  (`eqPoly`, `tapTrueCoord`, `tapLhs`, `tapSparseLhs`, `tapRhs`, `steer5LimbBound`,
  `steerDiffBound`, `steerEval2D`, `steerRank1Eval`, `steerSparseToDense`, `steerSparseEval`,
  `steerRank1SparseEval`, `GateMode`, `evalGate`, `isCausalStage`, `execStageRank`, `stageLt`)
  and the headline theorem statements in Section 3 match the protocol's algebra and security claims.
- A reviewer does **NOT** need to audit SNARKLens's ~110 KB of custom pure-Lean algebra
  (`SNARKLens/GoldilocksField.lean`, `SNARKLens/Polynomials.lean`, `SNARKLens/Tap.lean`,
  `SNARKLens/Steer.lean`): Lean's kernel mechanically checks the proofs in Section 2
  bridging them via `SNARKLensBridge.Link.equivGlE : SNARKLens.GoldilocksE ≃ Cb.Gl.E`
  into standard Mathlib types.

## Headline Theorems
1. `mi_tap_readout_injective_mathlib` & `mi_tap_readout_injective_b62_mathlib` — Standalone
   `𝔽_p` (`ZMod Code.pGold`) readout injectivity (`|a|, |b| ≤ B`, `2 * B < p`, instantiated at `B = 2^62`).
2. `mi_tap_dense_soundness_mathlib` — Dense `MI_TAP` Schwartz–Zippel soundness over `Cb.Gl.E`
   stated with `Finset.card` and `Fintype.card Cb.Gl.E`.
3. `mi_tap_sparse_soundness_mathlib` — Sparse `MI_TAP` Schwartz–Zippel soundness over `Cb.Gl.E`.
4. `mi_steer_residual_soundness_mathlib` & `steerRank1Eval_eq_eval2D` — Dense `MI_STEER` 2D
   residual check soundness over `Cb.Gl.E` (using the signed-byte 5-limb bound `551,911,719,040`).
5. `mi_steer_sparse_residual_soundness_mathlib` & `steerRank1SparseEval_eq_eval2D` — Sparse
   `MI_STEER` (`nnz ≤ 1024`, strictly increasing `idx`) residual check soundness over `Cb.Gl.E`.
6. `mi_steer_causal_acyclic_mathlib` — Strict partial order and global causal acyclicity of
   `isCausalStage` (matching `prover/mi/plan_rounds.h:1990` 1-to-1; no non-empty causal cycle).
7. `mi_closed_loop_shared_zt_soundness_mathlib` — Same-group shared-`z_t` closed-loop
   (dense `MI_TAP` + deterministic `evalGate` + dense `MI_STEER`) soundness over `Cb.Gl.E`.
8. `mi_closed_loop_cross_segment_soundness_mathlib` — Cross-segment closed-loop soundness over
   independent challenges `((γ, z₁), (z₂, z_J))` with tight `max(lt + R - 1, lt + lJ) / |E|` and
   union `(2 * lt + lJ + R - 1) / |E|` bounds.
9. `snarklens_upstream_and_mi_bounds_mathlib` — Pairs unmodified upstream FlashProve single-proof
   soundness (`VerifierAndGoals.AtTheName.sound_of_verify_at`) and tight `M`-request batch
   soundness (verifier query allowance `1,623,938,924`, closing upstream `GAPS.md` §70(c))
   with concrete `R16b`-packed MI-layer error bounds (`ll = 2`, `lJ = 15` for Llama-3-8B:
   `922 / |E| < 2^{-182}` at `K_tap=6, K_steer=4` and `648 / |E| < 2^{-182}` at `K_tap=4, K_steer=4`;
   `lJ = 18` for 70B 256-slot saturation: `273,152 / |E| < 2^{-173}`).

Zero `sorry`, zero custom axioms, zero `native_decide`.
-/

set_option autoImplicit false
set_option relaxedAutoImplicit false
set_option maxRecDepth 100000

noncomputable section

namespace SNARKLensBridge.MathlibMain

open scoped ENNReal BigOperators
open SNARKLensBridge.Link SNARKLensBridge.Batch
open VerifierAndGoals VerifierAndGoals.AtTheName
open VerifiableInference VerifiableInference.OnPublicFiles

/-! ## Section 1. Human-Auditable Mathlib Definitions (Zero Custom Algebra) -/

/-- Goldilocks cubic extension field `E = 𝔽_p[u]/(u³ - 2)` from Mathlib/FlashProve (`|E| = p³`). -/
abbrev E : Type := Cb.Gl.E

/-- Cardinality of `E` equals `p³ = (2^64 - 2^32 + 1)³ > 2^191`. -/
theorem card_E_eq : Fintype.card E = Code.pGold ^ 3 :=
  Cb.Gl.gl_card.2.1

/-- Multilinear equality indicator `eq(z, t) = ∏_{i < n} (t_i · z_i + (1 - t_i)(1 - z_i))`
    over `{0,1}^n` in MSB-first bit order (`i = 0` is bit `n - 1` of `t`). -/
def eqPoly {n : ℕ} (z : Fin n → E) (t : Fin (2 ^ n)) : E :=
  ∏ i : Fin n, if t.val.testBit (n - 1 - i.val) then z i else 1 - z i

/-- Exact integer matrix-product readout `C_true(t, m) = ∑_{j < D} V(m, j) · wire(t, j)`. -/
def tapTrueCoord {lt siteDim R : ℕ}
    (V : Fin R → Fin siteDim → ℤ) (wire : Fin (2 ^ lt) → Fin siteDim → ℤ)
    (t : Fin (2 ^ lt)) (m : Fin R) : ℤ :=
  ∑ j : Fin siteDim, V m j * wire t j

/-- `MI_TAP` dense LHS over `E`:
    `∑_{j < D} (∑_{m < R} γ^m · V(m, j)) · (∑_{t < 2^lt} eq(z, t) · wire(t, j))`. -/
def tapLhs {lt siteDim R : ℕ}
    (V : Fin R → Fin siteDim → ℤ) (wire : Fin (2 ^ lt) → Fin siteDim → ℤ)
    (γ : E) (z : Fin lt → E) : E :=
  ∑ j : Fin siteDim,
    (∑ m : Fin R, γ ^ m.val * (V m j : E)) *
    (∑ t : Fin (2 ^ lt), eqPoly z t * (wire t j : E))

/-- `MI_TAP` sparse LHS over `E`:
    `∑_{m < R} γ^m · (∑_{t < 2^lt} eq(z, t) · wire(t, idx(m)))`. -/
def tapSparseLhs {lt siteDim R : ℕ}
    (idx : Fin R → Fin siteDim) (wire : Fin (2 ^ lt) → Fin siteDim → ℤ)
    (γ : E) (z : Fin lt → E) : E :=
  ∑ m : Fin R, γ ^ m.val * ∑ t : Fin (2 ^ lt), eqPoly z t * (wire t (idx m) : E)

/-- `MI_TAP` RHS over `E`:
    `∑_{m < R} γ^m · (∑_{t < 2^lt} eq(z, t) · C_pub(t, m))`. -/
def tapRhs {lt R : ℕ}
    (C_pub : Fin (2 ^ lt) → Fin R → ℤ) (γ : E) (z : Fin lt → E) : E :=
  ∑ m : Fin R, γ ^ m.val * ∑ t : Fin (2 ^ lt), eqPoly z t * (C_pub t m : E)

/-- `MI_STEER` 2D multilinear residual evaluation over `E`:
    `∑_{j < d} eq(z_J, j) · (∑_{t < 2^lt} eq(z_t, t) · Δ(t, j))`.
    *Scope note*: models contiguous single-layer placement (`c_0 = 0`, `l_L = 0`); FlashProve's
    packed `R16b` lookup call embeds `j ↦ c_0 + j` across `l_J = 15` bits and folds `l_L = 2`
    layer-axis bits inside each 4-layer segment `G_g`. -/
def steerEval2D {lt lJ d : ℕ} (hd : d ≤ 2 ^ lJ)
    (Delta : Fin (2 ^ lt) → Fin d → ℤ) (zt : Fin lt → E) (zj : Fin lJ → E) : E :=
  ∑ j : Fin d,
    eqPoly zj ⟨j.val, lt_of_lt_of_le j.isLt hd⟩ *
    ∑ t : Fin (2 ^ lt), eqPoly zt t * (Delta t j : E)

/-- `MI_STEER` factored rank-1 evaluation over `E`:
    `(∑_{t < 2^lt} eq(z_t, t) · w(t)) · (∑_{j < d} eq(z_J, j) · u(j))`. -/
def steerRank1Eval {lt lJ d : ℕ} (hd : d ≤ 2 ^ lJ)
    (w : Fin (2 ^ lt) → ℤ) (u : Fin d → ℤ) (zt : Fin lt → E) (zj : Fin lJ → E) : E :=
  (∑ t : Fin (2 ^ lt), eqPoly zt t * (w t : E)) *
  (∑ j : Fin d, eqPoly zj ⟨j.val, lt_of_lt_of_le j.isLt hd⟩ * (u j : E))

/-- Dense expansion of a sparse steering vector `(idx, vals)` over `Fin d`:
    `steerSparseToDense idx vals j = ∑_{i < nnz, idx i = j} vals i`. -/
def steerSparseToDense {nnz d : ℕ} (idx : Fin nnz → Fin d) (vals : Fin nnz → ℤ) (j : Fin d) : ℤ :=
  ∑ i : Fin nnz, if idx i = j then vals i else 0

/-- Sparse feature-dimension evaluation over `E`:
    `∑_{i < nnz} eq(z_J, idx(i)) · vals(i)`. -/
def steerSparseEval {lJ nnz d : ℕ} (hd : d ≤ 2 ^ lJ)
    (idx : Fin nnz → Fin d) (vals : Fin nnz → ℤ) (zj : Fin lJ → E) : E :=
  ∑ i : Fin nnz, eqPoly zj ⟨(idx i).val, lt_of_lt_of_le (idx i).isLt hd⟩ * (vals i : E)

/-- `MI_STEER` factored rank-1 sparse evaluation over `E`:
    `(∑_{t < 2^lt} eq(z_t, t) · w(t)) · (∑_{i < nnz} eq(z_J, idx(i)) · vals(i))`. -/
def steerRank1SparseEval {lt lJ nnz d : ℕ} (hd : d ≤ 2 ^ lJ)
    (w : Fin (2 ^ lt) → ℤ) (idx : Fin nnz → Fin d) (vals : Fin nnz → ℤ)
    (zt : Fin lt → E) (zj : Fin lJ → E) : E :=
  (∑ t : Fin (2 ^ lt), eqPoly zt t * (w t : E)) * steerSparseEval hd idx vals zj

/-- Five-limb signed-byte (`[-128, 127]`) residual stream bound:
    `128 * (1 + 256 + 256^2 + 256^3 + 256^4) = 551,911,719,040`. -/
abbrev steer5LimbBound : ℕ := 551911719040

/-- Five-limb residual difference bound `3 * B_{5-limb} = 3 * 551,911,719,040 = 1,655,735,157,120`
    (so `2 * steerDiffBound < p`, 22 bits below `p/2`, guaranteeing zero mod-`p` wrap). -/
abbrev steerDiffBound : ℕ := 3 * 551911719040

/-- Deterministic `MI_STEER` gate modes (self-contained in `MathlibMain`). -/
inductive GateMode where
  | const
  | condGt
  | condLt
  | condSpanMax
  | proportional
  deriving DecidableEq, Repr

/-- Exact symmetric round-half-away-from-zero of `raw / 2^shift`. -/
def symRoundDiv (raw : ℤ) (shift : ℕ) : ℤ :=
  if shift = 0 then raw
  else
    let half : ℕ := 2 ^ (shift - 1)
    let denom : ℕ := 2 ^ shift
    if 0 ≤ raw then (((raw.toNat + half) / denom : ℕ) : ℤ)
    else -(((((-raw).toNat + half) / denom : ℕ) : ℤ))

/-- Clamp `x` to `[-maxAbsW, maxAbsW]`. -/
def clampInt (maxAbsW : ℕ) (x : ℤ) : ℤ :=
  if x > (maxAbsW : ℤ) then (maxAbsW : ℤ)
  else if x < -(maxAbsW : ℤ) then -(maxAbsW : ℤ)
  else x

/-- Causal prefix trigger for `COND_SPAN_MAX`: `true` at `t` iff `∃ t' ≤ t, C t' > threshold`. -/
def prefixTriggered (C : ℕ → ℤ) (threshold : ℤ) : ℕ → Bool
  | 0 => decide (C 0 > threshold)
  | t + 1 => prefixTriggered C threshold t || decide (C (t + 1) > threshold)

/-- Pure deterministic integer gate evaluator matching `mi_steer_eval_gates` across all 5 modes. -/
def evalGate (mode : GateMode) (active : Bool) (alpha threshold : ℤ)
    (shift maxAbsW : ℕ) (C : ℕ → ℤ) (t : ℕ) : ℤ :=
  match mode with
  | .const        => if active then alpha else 0
  | .condGt       => if active && decide (C t > threshold) then alpha else 0
  | .condLt       => if active && decide (C t < threshold) then alpha else 0
  | .condSpanMax  => if active && prefixTriggered C threshold t then alpha else 0
  | .proportional => if active then clampInt maxAbsW (symRoundDiv (alpha * C t) shift) else 0

/-- Exact causality predicate between a `MI_TAP` site (`0 = resid_attn_in`, `1 = resid_mlp_in`,
    `2 = attn_out`; unwired MLP sites `3, 4` rejected unconditionally) and a `MI_STEER` write site
    (`0 = post_attn/"O"`, `1 = post_ffn/"D"`), matching `mi_steer_is_causal_stage`
    (`prover/mi/plan_rounds.h:1990`) and `SNARKLens.isCausal` 1-to-1. -/
def isCausalStage (tapLayer : ℕ) (tapSite : Fin 5) (steerLayer : ℕ) (writeSite : Fin 2) : Prop :=
  tapSite.val ≤ 2 ∧
  (tapLayer < steerLayer ∨
   (tapLayer = steerLayer ∧
     (tapSite.val = 0 ∨ tapSite.val = 2 ∨ (tapSite.val = 1 ∧ writeSite.val = 1))))

/-- Monotone execution-stage rank in the transformer forward pass (6 slots per layer):
    - `6*L + 0`: `inl (L, 0)` = tap `resid_attn_in` (`a`)
    - `6*L + 1`: `inl (L, 2)` = tap `attn_out` (`o`, before `"O"` residual add)
    - `6*L + 2`: `inr (L, 0)` = steer `post_attn` (`"O"`)
    - `6*L + 3`: `inl (L, 1)` = tap `resid_mlp_in` (`m`)
    - `6*L + 4`: `inl (L, 3)` / `inl (L, 4)` = tap `mlp_gate_silu` / `mlp_up` (unwired)
    - `6*L + 5`: `inr (L, 1)` = steer `post_ffn` (`"D"`). -/
def execStageRank : (ℕ × Fin 5) ⊕ (ℕ × Fin 2) → ℕ
  | .inl (l, ⟨0, _⟩) => 6 * l + 0
  | .inl (l, ⟨2, _⟩) => 6 * l + 1
  | .inr (l, ⟨0, _⟩) => 6 * l + 2
  | .inl (l, ⟨1, _⟩) => 6 * l + 3
  | .inl (l, ⟨3, _⟩) => 6 * l + 4
  | .inl (l, ⟨4, _⟩) => 6 * l + 4
  | .inr (l, ⟨1, _⟩) => 6 * l + 5

/-- Strict causal ordering on transformer execution stages (`execStageRank s₁ < execStageRank s₂`). -/
def stageLt (s₁ s₂ : (ℕ × Fin 5) ⊕ (ℕ × Fin 2)) : Prop :=
  execStageRank s₁ < execStageRank s₂

/-! ## Section 2. Private Mechanical Bridge (`SNARKLens` Pure Core → Mathlib `Cb.Gl.E`) -/

private def GateMode.toCore : GateMode → SNARKLens.SteerGateMode
  | .const        => .const
  | .condGt       => .condGt
  | .condLt       => .condLt
  | .condSpanMax  => .condSpanMax
  | .proportional => .proportional

private lemma prefixTriggered_eq_core (C : ℕ → ℤ) (threshold : ℤ) :
    ∀ t : ℕ, prefixTriggered C threshold t = SNARKLens.steerPrefixTriggered C threshold t
  | 0 => rfl
  | t + 1 => by simp only [prefixTriggered, SNARKLens.steerPrefixTriggered, prefixTriggered_eq_core C threshold t]

private lemma evalGate_eq_core (mode : GateMode) (active : Bool) (alpha threshold : ℤ)
    (shift maxAbsW : ℕ) (C : ℕ → ℤ) (t : ℕ) :
    evalGate mode active alpha threshold shift maxAbsW C t =
      SNARKLens.steerEvalGate mode.toCore active alpha threshold shift maxAbsW C t := by
  cases mode with
  | const | condGt | condLt | proportional => rfl
  | condSpanMax => simp only [evalGate, GateMode.toCore, SNARKLens.steerEvalGate, prefixTriggered_eq_core]

private lemma toGlF_intToGoldilocks (x : ℤ) :
    toGlF (SNARKLens.intToGoldilocks x) = (x : Cb.Gl.F) := by
  have hval : ((SNARKLens.intToGoldilocks x).val : ℤ) = x % (Code.pGold : ℤ) := by
    rw [SNARKLens.intToGoldilocks_val, goldilocks_p_eq_pGold]
  unfold toGlF
  have hmod : ((x % (Code.pGold : ℤ) : ℤ) : Cb.Gl.F) = (x : Cb.Gl.F) := by
    have hdiv := Int.emod_add_mul_ediv x (Code.pGold : ℤ)
    have hcast : ((x % (Code.pGold : ℤ) + (Code.pGold : ℤ) * (x / (Code.pGold : ℤ)) : ℤ) : Cb.Gl.F) =
        (x : Cb.Gl.F) := congrArg (Int.cast : ℤ → Cb.Gl.F) hdiv
    rw [Int.cast_add, Int.cast_mul, Int.cast_natCast, ZMod.natCast_self, zero_mul, add_zero] at hcast
    exact hcast
  rw [← hmod, ← hval, Int.cast_natCast]

private lemma toGlE_intToE (x : ℤ) :
    toGlE (SNARKLens.intToE x) = (x : E) := by
  have h0 : toGlF (0 : SNARKLens.GoldilocksF) = 0 := toGlF_zero
  change (⟨toGlF (SNARKLens.intToGoldilocks x), toGlF 0, toGlF 0⟩ : Cb.Gl.E) = (x : Cb.Gl.E)
  rw [toGlF_intToGoldilocks, h0]
  have halg : (⟨(x : Cb.Gl.F), 0, 0⟩ : Cb.Gl.E) = algebraMap Cb.Gl.F Cb.Gl.E (x : Cb.Gl.F) := rfl
  rw [halg, map_intCast]

private lemma toGlE_fpow (a : SNARKLens.GoldilocksE) (n : ℕ) :
    toGlE (SNARKLens.Field.fpow a n) = (toGlE a) ^ n := by
  induction n with
  | zero => rw [SNARKLens.Field.fpow_zero, toGlE_one, pow_zero]
  | succ k ih => rw [SNARKLens.Field.fpow_succ, toGlE_mul, ih, pow_succ]

private lemma toGlE_sumField (f : ℕ → SNARKLens.GoldilocksE) (n : ℕ) :
    toGlE (SNARKLens.sumField f n) = ∑ i : Fin n, toGlE (f i.val) := by
  induction n with
  | zero => simp [SNARKLens.sumField, toGlE_zero]
  | succ k ih =>
    rw [SNARKLens.sumField, toGlE_add, ih, Fin.sum_univ_castSucc]
    rfl

private lemma sumInt_eq_finset_sum (f : ℕ → ℤ) (n : ℕ) :
    SNARKLens.sumInt f n = ∑ i : Fin n, f i.val := by
  induction n with
  | zero => simp [SNARKLens.sumInt]
  | succ k ih =>
    rw [SNARKLens.sumInt, ih, Fin.sum_univ_castSucc]
    rfl

private lemma toGlE_batchSumPow :
    ∀ (r : ℕ) (f : Fin r → SNARKLens.GoldilocksE) (γ : SNARKLens.GoldilocksE),
      toGlE (SNARKLens.batchSumPow r f γ) = ∑ m : Fin r, (toGlE γ) ^ m.val * toGlE (f m)
  | 0, _, _ => by simp [SNARKLens.batchSumPow, toGlE_zero]
  | k + 1, f, γ => by
    unfold SNARKLens.batchSumPow
    rw [toGlE_add, toGlE_mul, toGlE_fpow, toGlE_batchSumPow k, Fin.sum_univ_castSucc]
    rfl

private lemma finToBoolVec_eq_testBit :
    ∀ {n : ℕ} (t : Fin (2 ^ n)) (i : Fin n),
      SNARKLens.finToBoolVec t i = t.val.testBit (n - 1 - i.val)
  | 0, _, i => Fin.elim0 i
  | n + 1, t, i => by
    unfold SNARKLens.finToBoolVec
    dsimp only
    cases i using Fin.cases with
    | zero =>
      change decide (2 ^ n ≤ t.val) = t.val.testBit (n + 1 - 1 - 0)
      have hsub : n + 1 - 1 - 0 = n := by omega
      rw [hsub, Nat.testBit, Nat.shiftRight_eq_div_pow]
      have hlt : t.val < 2 ^ (n + 1) := t.isLt
      have hpow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by rw [Nat.pow_succ]; omega
      by_cases h : 2 ^ n ≤ t.val
      · have hdiv : t.val / 2 ^ n = 1 := by
          have h1 : 1 ≤ t.val / 2 ^ n :=
            (Nat.le_div_iff_mul_le (Nat.pow_pos (by omega))).mpr (by simpa using h)
          have h2 : t.val / 2 ^ n < 2 :=
            (Nat.div_lt_iff_lt_mul (Nat.pow_pos (by omega))).mpr (by omega)
          omega
        simp [h, hdiv]
      · have hdiv : t.val / 2 ^ n = 0 := Nat.div_eq_of_lt (by omega)
        simp [h, hdiv]
    | succ j =>
      let rem : ℕ := if 2 ^ n ≤ t.val then t.val - 2 ^ n else t.val
      have hrem_lt : rem < 2 ^ n := by
        have hlt : t.val < 2 ^ (n + 1) := t.isLt
        have hpow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by rw [Nat.pow_succ]; omega
        by_cases h : 2 ^ n ≤ t.val <;> simp only [rem, h, ↓reduceIte] <;> omega
      change SNARKLens.finToBoolVec ⟨rem, hrem_lt⟩ j = t.val.testBit (n + 1 - 1 - (j.val + 1))
      have hj : n - 1 - j.val < n := by omega
      have hsub : n + 1 - 1 - (j.val + 1) = n - 1 - j.val := by omega
      rw [hsub, finToBoolVec_eq_testBit ⟨rem, hrem_lt⟩ j]
      by_cases h : 2 ^ n ≤ t.val
      · simp only [rem, h, ↓reduceIte]
        have hmod : t.val - 2 ^ n = t.val % 2 ^ n := by
          have hlt : t.val < 2 ^ (n + 1) := t.isLt
          have hpow : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by rw [Nat.pow_succ]; omega
          have hdiv : t.val / 2 ^ n = 1 := by
            have h1 : 1 ≤ t.val / 2 ^ n :=
              (Nat.le_div_iff_mul_le (Nat.pow_pos (by omega))).mpr (by simpa using h)
            have h2 : t.val / 2 ^ n < 2 :=
              (Nat.div_lt_iff_lt_mul (Nat.pow_pos (by omega))).mpr (by omega)
            omega
          have := Nat.div_add_mod t.val (2 ^ n)
          rw [hdiv, mul_one] at this
          omega
        rw [hmod, Nat.testBit_mod_two_pow]
        simp [hj]
      · simp only [rem, h, ↓reduceIte]

private lemma toGlE_eqVec_bool :
    ∀ {n : ℕ} (z : Fin n → SNARKLens.GoldilocksE) (b : Fin n → Bool),
      toGlE (SNARKLens.eqVec z b) =
        ∏ i : Fin n, if b i then toGlE (z i) else 1 - toGlE (z i)
  | 0, _, _ => by simp [SNARKLens.eqVec, toGlE_one]
  | k + 1, z, b => by
    unfold SNARKLens.eqVec
    rw [toGlE_mul, Fin.prod_univ_succ]
    congr 1
    · unfold SNARKLens.eqBit
      change toGlE (if b 0 = true then z 0 else 1 - z 0) = if b 0 = true then toGlE (z 0) else 1 - toGlE (z 0)
      cases b 0 <;> simp [toGlE_sub, toGlE_one]
    · exact toGlE_eqVec_bool (SNARKLens.vecTail z) (SNARKLens.vecTail b)

private lemma toGlE_eqVec {n : ℕ} (z : Fin n → SNARKLens.GoldilocksE) (t : Fin (2 ^ n)) :
    toGlE (SNARKLens.eqVec z (SNARKLens.finToBoolVec t)) = eqPoly (fun i => toGlE (z i)) t := by
  rw [toGlE_eqVec_bool]
  unfold eqPoly
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [finToBoolVec_eq_testBit t i]

private lemma toGlE_mle_aux :
    ∀ (n : ℕ) (f : (Fin n → Bool) → SNARKLens.GoldilocksE) (z : Fin n → SNARKLens.GoldilocksE),
      toGlE (SNARKLens.mle n f z) =
        ∑ t : Fin (2 ^ n), eqPoly (fun i => toGlE (z i)) t * toGlE (f (SNARKLens.finToBoolVec t))
  | 0, f, z => by
    rw [SNARKLens.mle_zero]
    simp only [Nat.pow_zero, Fin.sum_univ_one, eqPoly, Finset.univ_eq_empty, Finset.prod_empty, one_mul]
    rfl
  | k + 1, f, z => by
    rw [SNARKLens.mle_succ, toGlE_add, toGlE_mul, toGlE_mul, toGlE_sub, toGlE_one,
      toGlE_mle_aux k, toGlE_mle_aux k]
    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; omega
    let e : Fin (2 ^ k) ⊕ Fin (2 ^ k) ≃ Fin (2 ^ (k + 1)) :=
      finSumFinEquiv.trans (finCongr hpow.symm)
    rw [← Equiv.sum_comp e, Fintype.sum_sum_type, Finset.mul_sum, Finset.mul_sum]
    congr 1
    · refine Finset.sum_congr rfl fun t _ => ?_
      have hval : (e (Sum.inl t)).val = t.val := rfl
      have hbv : SNARKLens.finToBoolVec (e (Sum.inl t)) =
          SNARKLens.vecCons false (SNARKLens.finToBoolVec t) := by
        have hnot : ¬ (2 ^ k ≤ (e (Sum.inl t)).val) := by rw [hval]; omega
        rw [SNARKLens.finToBoolVec]
        simp only [hnot, decide_false, ↓reduceIte]
        have hfin : (⟨(e (Sum.inl t)).val, by rw [hval]; exact t.isLt⟩ : Fin (2 ^ k)) = t :=
          Fin.ext hval
        exact congrArg (SNARKLens.vecCons false) (congrArg SNARKLens.finToBoolVec hfin)
      have heq : eqPoly (fun i => toGlE (z i)) (e (Sum.inl t)) =
          (1 - toGlE (z ⟨0, Nat.zero_lt_succ k⟩)) * eqPoly (fun i => toGlE (SNARKLens.vecTail z i)) t := by
        rw [← toGlE_eqVec, hbv, SNARKLens.eqVec, SNARKLens.vecCons_zero, SNARKLens.vecTail_vecCons,
          toGlE_mul, toGlE_eqVec]
        simp [SNARKLens.eqBit, toGlE_sub, toGlE_one]
      rw [hbv, heq, mul_assoc]
    · refine Finset.sum_congr rfl fun t _ => ?_
      have hval : (e (Sum.inr t)).val = 2 ^ k + t.val := rfl
      have hbv : SNARKLens.finToBoolVec (e (Sum.inr t)) =
          SNARKLens.vecCons true (SNARKLens.finToBoolVec t) := by
        have hge : 2 ^ k ≤ (e (Sum.inr t)).val := by rw [hval]; omega
        rw [SNARKLens.finToBoolVec]
        simp only [hge, decide_true, ↓reduceIte]
        have hfin : (⟨(e (Sum.inr t)).val - 2 ^ k, by rw [hval]; omega⟩ : Fin (2 ^ k)) = t :=
          Fin.ext (by dsimp only; omega)
        exact congrArg (SNARKLens.vecCons true) (congrArg SNARKLens.finToBoolVec hfin)
      have heq : eqPoly (fun i => toGlE (z i)) (e (Sum.inr t)) =
          toGlE (z ⟨0, Nat.zero_lt_succ k⟩) * eqPoly (fun i => toGlE (SNARKLens.vecTail z i)) t := by
        rw [← toGlE_eqVec, hbv, SNARKLens.eqVec, SNARKLens.vecCons_zero, SNARKLens.vecTail_vecCons,
          toGlE_mul, toGlE_eqVec]
        simp [SNARKLens.eqBit]
      rw [hbv, heq, mul_assoc]

private lemma toGlE_mle {n : ℕ} (f : Fin (2 ^ n) → SNARKLens.GoldilocksE)
    (z : Fin n → SNARKLens.GoldilocksE) :
    toGlE (SNARKLens.mle n (fun x => f (SNARKLens.boolVecToFin x)) z) =
      ∑ t : Fin (2 ^ n), eqPoly (fun i => toGlE (z i)) t * toGlE (f t) := by
  rw [toGlE_mle_aux]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [SNARKLens.boolVecToFin_finToBoolVec]

private lemma allTuples_mem_gl (n : ℕ) (z : Fin n → SNARKLens.GoldilocksE) :
    z ∈ SNARKLens.allTuples SNARKLens.GoldilocksE n := by
  induction n with
  | zero =>
    have hz : z = Fin.elim0 := by funext i; exact Fin.elim0 i
    subst hz; simp [SNARKLens.allTuples]
  | succ k ih =>
    simp only [SNARKLens.allTuples, List.mem_flatMap, List.mem_map]
    refine ⟨SNARKLens.vecTail z, ih (SNARKLens.vecTail z), z ⟨0, Nat.zero_lt_succ k⟩,
      SNARKLens.GoldilocksE.allElems_complete _, ?_⟩
    funext i
    cases i using Fin.cases with
    | zero => rfl
    | succ j => rfl

private lemma allTuples_nodup_gl (n : ℕ) :
    (SNARKLens.allTuples SNARKLens.GoldilocksE n).Nodup := by
  induction n with
  | zero => simp [SNARKLens.allTuples]
  | succ k ih =>
    simp only [SNARKLens.allTuples]
    rw [List.nodup_flatMap]
    refine ⟨?_, ?_⟩
    · intro tail _
      refine List.Nodup.map ?_ SNARKLens.GoldilocksE.allElems_nodup
      intro a b h
      have h0 := congrFun h ⟨0, Nat.zero_lt_succ k⟩
      simpa [SNARKLens.vecCons] using h0
    · refine List.Pairwise.imp_of_mem ?_ ih
      intro u v _ _ hne
      rw [Function.onFun, List.disjoint_left]
      intro z hzu hzv
      rcases List.mem_map.mp hzu with ⟨a, _, rfl⟩
      rcases List.mem_map.mp hzv with ⟨b, _, heq⟩
      apply hne
      funext i
      have hi := congrFun heq i.succ
      simpa [SNARKLens.vecCons] using hi.symm

private lemma card_filter_tuple_eq_countTuplePred (n : ℕ)
    (p : (Fin n → E) → Prop) [DecidablePred p]
    (q : (Fin n → SNARKLens.GoldilocksE) → Prop) [DecidablePred q]
    (h : ∀ z, p (fun i => toGlE (z i)) ↔ q z) :
    (Finset.univ.filter p).card = SNARKLens.countTuplePred n q := by
  let eTuple : (Fin n → SNARKLens.GoldilocksE) ≃ (Fin n → E) :=
    Equiv.arrowCongr (Equiv.refl (Fin n)) equivGlE
  have hmap : ((SNARKLens.allTuples SNARKLens.GoldilocksE n).map eTuple).Nodup :=
    (allTuples_nodup_gl n).map eTuple.injective
  have hfin : (Finset.univ : Finset (Fin n → E)) =
      ((SNARKLens.allTuples SNARKLens.GoldilocksE n).map eTuple).toFinset := by
    ext y
    simp only [Finset.mem_univ, List.mem_toFinset, List.mem_map, true_iff]
    exact ⟨eTuple.symm y, allTuples_mem_gl n _, eTuple.apply_symm_apply y⟩
  have hnd : (((SNARKLens.allTuples SNARKLens.GoldilocksE n).map eTuple).filter
      (fun y => decide (p y))).Nodup := hmap.filter _
  have hset : (Finset.univ.filter p) =
      (((SNARKLens.allTuples SNARKLens.GoldilocksE n).map eTuple).filter
        (fun y => decide (p y))).toFinset := by
    ext y
    rw [Finset.mem_filter, hfin, List.mem_toFinset, List.mem_toFinset, List.mem_filter]
    simp only [decide_eq_true_eq]
  rw [hset, List.toFinset_card_of_nodup hnd, List.filter_map, List.length_map]
  unfold SNARKLens.countTuplePred
  exact congrArg List.length (List.filter_congr fun z _ => by
    simp only [Function.comp_apply, decide_eq_decide]
    exact h z)

private lemma card_filter_pair_eq_countPairPred (lt : ℕ)
    (p : E × (Fin lt → E) → Prop) [DecidablePred p]
    (q : SNARKLens.GoldilocksE → (Fin lt → SNARKLens.GoldilocksE) → Prop) [∀ γ, DecidablePred (q γ)]
    (h : ∀ γ z, p (toGlE γ, fun i => toGlE (z i)) ↔ q γ z) :
    (Finset.univ.filter p).card = SNARKLens.countPairPredGammaFirst lt q := by
  have hsum : (Finset.univ.filter p).card =
      ∑ γ : E, (Finset.univ.filter (fun z : Fin lt → E => p (γ, z))).card := by
    rw [Finset.card_filter, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun γ _ => ?_
    rw [Finset.card_filter]
  rw [hsum]
  have hlist : (Finset.univ : Finset E) = (SNARKLens.GoldilocksE.allElems.map toGlE).toFinset := by
    ext y
    simp only [Finset.mem_univ, List.mem_toFinset, List.mem_map, true_iff]
    exact ⟨ofGlE y, SNARKLens.GoldilocksE.allElems_complete _, toGlE_ofGlE y⟩
  have hnd : (SNARKLens.GoldilocksE.allElems.map toGlE).Nodup :=
    SNARKLens.GoldilocksE.allElems_nodup.map equivGlE.injective
  rw [hlist, List.sum_toFinset _ hnd, List.map_map]
  unfold SNARKLens.countPairPredGammaFirst
  change (List.map ((fun γ => (Finset.univ.filter (fun z => p (γ, z))).card) ∘ toGlE)
      SNARKLens.GoldilocksE.allElems).sum =
    (List.map (fun γ => SNARKLens.countTuplePred lt (q γ))
      SNARKLens.GoldilocksE.allElems).sum
  exact congrArg List.sum (List.map_congr_left fun γ _ =>
    card_filter_tuple_eq_countTuplePred lt (fun z => p (toGlE γ, z)) (q γ) (h γ))

private lemma card_filter_shared_zt_eq_countSharedZtPred (lt lJ : ℕ)
    (p : E × (Fin lt → E) × (Fin lJ → E) → Prop) [DecidablePred p]
    (q : SNARKLens.GoldilocksE → (Fin lt → SNARKLens.GoldilocksE) → (Fin lJ → SNARKLens.GoldilocksE) → Prop)
    [∀ γ zt, DecidablePred (q γ zt)]
    (h : ∀ γ zt zj, p (toGlE γ, fun i => toGlE (zt i), fun i => toGlE (zj i)) ↔ q γ zt zj) :
    (Finset.univ.filter p).card = SNARKLens.countSharedZtPred lt lJ q := by
  have hsum : (Finset.univ.filter p).card =
      ∑ γ : E, ∑ zt : Fin lt → E, (Finset.univ.filter (fun zj : Fin lJ → E => p (γ, zt, zj))).card := by
    rw [Finset.card_filter, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun γ _ => ?_
    rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun zt _ => ?_
    rw [Finset.card_filter]
  rw [hsum]
  have hlistE : (Finset.univ : Finset E) = (SNARKLens.GoldilocksE.allElems.map toGlE).toFinset := by
    ext y
    simp only [Finset.mem_univ, List.mem_toFinset, List.mem_map, true_iff]
    exact ⟨ofGlE y, SNARKLens.GoldilocksE.allElems_complete _, toGlE_ofGlE y⟩
  have hndE : (SNARKLens.GoldilocksE.allElems.map toGlE).Nodup :=
    SNARKLens.GoldilocksE.allElems_nodup.map equivGlE.injective
  let eZt : (Fin lt → SNARKLens.GoldilocksE) ≃ (Fin lt → E) :=
    Equiv.arrowCongr (Equiv.refl (Fin lt)) equivGlE
  have hlistZt : (Finset.univ : Finset (Fin lt → E)) =
      ((SNARKLens.allTuples SNARKLens.GoldilocksE lt).map eZt).toFinset := by
    ext y
    simp only [Finset.mem_univ, List.mem_toFinset, List.mem_map, true_iff]
    exact ⟨eZt.symm y, allTuples_mem_gl lt _, eZt.apply_symm_apply y⟩
  have hndZt : ((SNARKLens.allTuples SNARKLens.GoldilocksE lt).map eZt).Nodup :=
    (allTuples_nodup_gl lt).map eZt.injective
  rw [hlistE, List.sum_toFinset _ hndE, List.map_map]
  unfold SNARKLens.countSharedZtPred
  change (List.map ((fun γ => ∑ zt : Fin lt → E, (Finset.univ.filter (fun zj => p (γ, zt, zj))).card) ∘ toGlE)
      SNARKLens.GoldilocksE.allElems).sum =
    (List.map (fun γ => ((SNARKLens.allTuples SNARKLens.GoldilocksE lt).map
      (fun zt => SNARKLens.countTuplePred lJ (q γ zt))).sum)
      SNARKLens.GoldilocksE.allElems).sum
  refine congrArg List.sum (List.map_congr_left fun γ _ => ?_)
  dsimp only [Function.comp_apply]
  rw [hlistZt, List.sum_toFinset _ hndZt, List.map_map]
  exact congrArg List.sum (List.map_congr_left fun zt _ =>
    card_filter_tuple_eq_countTuplePred lJ (fun zj => p (toGlE γ, eZt zt, zj)) (q γ zt) (h γ zt))

private def pad2 {A B : ℕ} (f : Fin A → Fin B → ℤ) (a b : ℕ) : ℤ :=
  if ha : a < A then if hb : b < B then f ⟨a, ha⟩ ⟨b, hb⟩ else 0 else 0

private def pad1 {A : ℕ} (f : Fin A → ℤ) (a : ℕ) : ℤ :=
  if ha : a < A then f ⟨a, ha⟩ else 0

private lemma vecSplitLeft_eval {α : Type} :
    ∀ (a b : ℕ) (w : Fin (b + a) → α) (k : Fin a),
      SNARKLens.vecSplitLeft (a := a) (b := b) w k = w ⟨k.val, by omega⟩
  | 0, _, _, k => Fin.elim0 k
  | a' + 1, b, w, k => by
    cases k using Fin.cases with
    | zero => rfl
    | succ k' => exact vecSplitLeft_eval a' b (SNARKLens.vecTail w) k'

private lemma vecSplitRight_eval {α : Type} :
    ∀ (a b : ℕ) (w : Fin (b + a) → α) (k : Fin b),
      SNARKLens.vecSplitRight (a := a) (b := b) w k = w ⟨a + k.val, by omega⟩
  | 0, _, _, k => by simp [SNARKLens.vecSplitRight]
  | a' + 1, b, w, k => by
    have ih := vecSplitRight_eval a' b (SNARKLens.vecTail w) k
    simpa [SNARKLens.vecSplitRight, SNARKLens.vecTail, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using ih

private lemma steerEval2D_sub {lt lJ d : ℕ} (hd : d ≤ 2 ^ lJ)
    (A B : Fin (2 ^ lt) → Fin d → ℤ) (zt : Fin lt → E) (zj : Fin lJ → E) :
    steerEval2D hd (fun t j => A t j - B t j) zt zj =
      steerEval2D hd A zt zj - steerEval2D hd B zt zj := by
  unfold steerEval2D
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← mul_sub, ← Finset.sum_sub_distrib]
  congr 1
  refine Finset.sum_congr rfl fun t _ => ?_
  push_cast
  ring

private lemma int_mul_abs_le_nat {x y : ℤ} {A B : ℕ}
    (hx : -(A : ℤ) ≤ x ∧ x ≤ (A : ℤ))
    (hy : -(B : ℤ) ≤ y ∧ y ≤ (B : ℤ)) :
    -((A * B : ℕ) : ℤ) ≤ x * y ∧ x * y ≤ ((A * B : ℕ) : ℤ) := by
  have hx' : |x| ≤ (A : ℤ) := abs_le.mpr hx
  have hy' : |y| ≤ (B : ℤ) := abs_le.mpr hy
  have hmul : |x * y| ≤ (A : ℤ) * (B : ℤ) := by
    rw [abs_mul]
    exact mul_le_mul hx' hy' (abs_nonneg y) (Nat.cast_nonneg A)
  rw [← Nat.cast_mul] at hmul
  exact abs_le.mp hmul

private lemma evalGate_abs_le_local (mode : GateMode) (active : Bool) (alpha threshold : ℤ)
    (shift maxAbsW : ℕ) (C : ℕ → ℤ) (t : ℕ)
    (halpha : -(maxAbsW : ℤ) ≤ alpha ∧ alpha ≤ (maxAbsW : ℤ)) :
    -(maxAbsW : ℤ) ≤ evalGate mode active alpha threshold shift maxAbsW C t ∧
    evalGate mode active alpha threshold shift maxAbsW C t ≤ (maxAbsW : ℤ) := by
  rw [evalGate_eq_core]
  exact SNARKLens.steer_gate_abs_le mode.toCore active alpha threshold shift maxAbsW C t halpha

private lemma evalGate_causal_prefix_local (mode : GateMode) (active : Bool) (alpha threshold : ℤ)
    (shift maxAbsW : ℕ) (C₁ C₂ : ℕ → ℤ) (t : ℕ)
    (hpre : ∀ t', t' ≤ t → C₁ t' = C₂ t') :
    evalGate mode active alpha threshold shift maxAbsW C₁ t =
    evalGate mode active alpha threshold shift maxAbsW C₂ t := by
  rw [evalGate_eq_core, evalGate_eq_core]
  exact SNARKLens.steer_gate_causal_prefix mode.toCore active alpha threshold shift maxAbsW C₁ C₂ t hpre

private def tapSiteOfFin : Fin 5 → SNARKLens.TapSiteId
  | ⟨0, _⟩ => .residAttnIn
  | ⟨1, _⟩ => .residMlpIn
  | ⟨2, _⟩ => .attnOut
  | ⟨3, _⟩ => .mlpGateSilu
  | ⟨4, _⟩ => .mlpUp

private def writeSiteOfFin : Fin 2 → SNARKLens.SteerWriteSite
  | ⟨0, _⟩ => .postAttn
  | ⟨1, _⟩ => .postFfn

private lemma isCausalStage_iff_core (tapLayer : ℕ) (tapSite : Fin 5)
    (steerLayer : ℕ) (writeSite : Fin 2) :
    isCausalStage tapLayer tapSite steerLayer writeSite ↔
      SNARKLens.isCausal tapLayer (tapSiteOfFin tapSite) steerLayer (writeSiteOfFin writeSite) = true := by
  rcases tapSite with ⟨ts, hts⟩
  rcases writeSite with ⟨ws, hws⟩
  interval_cases ts <;> interval_cases ws <;>
    simp [isCausalStage, tapSiteOfFin, writeSiteOfFin, SNARKLens.isCausal, SNARKLens.TapSiteId.wiredInG]

private lemma stageLt_chain_rank_lt :
    ∀ (k : ℕ) (chain : Fin (k + 1) → (ℕ × Fin 5) ⊕ (ℕ × Fin 2)),
      1 ≤ k → (∀ i : Fin k, stageLt (chain i.castSucc) (chain i.succ)) →
      stageLt (chain 0) (chain (Fin.last k))
  | 0, _, hk, _ => by omega
  | 1, chain, _, hchain => hchain 0
  | k + 2, chain, _, hchain => by
    let prefixChain : Fin (k + 2) → (ℕ × Fin 5) ⊕ (ℕ × Fin 2) := fun i => chain i.castSucc
    have hpre : ∀ i : Fin (k + 1), stageLt (prefixChain i.castSucc) (prefixChain i.succ) :=
      fun i => hchain i.castSucc
    have ih := stageLt_chain_rank_lt (k + 1) prefixChain (by omega) hpre
    have hlast := hchain (Fin.last (k + 1))
    exact Nat.lt_trans ih hlast

private lemma card_tap_domain_abs {α : Type*} [Fintype α] (lt : ℕ) :
    Fintype.card (α × (Fin lt → α)) = (Fintype.card α) ^ (lt + 1) := by
  simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, pow_succ']

private lemma card_steer_domain_abs {α : Type*} [Fintype α] (lt lJ : ℕ) :
    Fintype.card ((Fin lt → α) × (Fin lJ → α)) = (Fintype.card α) ^ (lt + lJ) := by
  simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, pow_add]

private lemma card_cross_domain_abs {α : Type*} [Fintype α] (lt lJ : ℕ) :
    Fintype.card ((α × (Fin lt → α)) × ((Fin lt → α) × (Fin lJ → α))) =
      Fintype.card α * (Fintype.card α) ^ (2 * lt + lJ) := by
  simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin]
  have hexp : lt + (lt + lJ) = 2 * lt + lJ := by omega
  calc Fintype.card α * (Fintype.card α) ^ lt * ((Fintype.card α) ^ lt * (Fintype.card α) ^ lJ)
      = Fintype.card α * ((Fintype.card α) ^ lt * ((Fintype.card α) ^ lt * (Fintype.card α) ^ lJ)) := by ring
    _ = Fintype.card α * (Fintype.card α) ^ (lt + (lt + lJ)) := by rw [← pow_add, ← pow_add]
    _ = Fintype.card α * (Fintype.card α) ^ (2 * lt + lJ) := by rw [hexp]

private lemma cross_pow_combine_abs (c lt lJ : ℕ) :
    c ^ (lt + 1) * ((lt + lJ) * c ^ (lt + lJ - 1)) = (lt + lJ) * c ^ (2 * lt + lJ) := by
  by_cases h0 : lt + lJ = 0
  · rw [h0]; simp
  · have hexp : (lt + 1) + (lt + lJ - 1) = 2 * lt + lJ := by omega
    calc c ^ (lt + 1) * ((lt + lJ) * c ^ (lt + lJ - 1))
        = (lt + lJ) * (c ^ (lt + 1) * c ^ (lt + lJ - 1)) := by ring
      _ = (lt + lJ) * c ^ ((lt + 1) + (lt + lJ - 1)) := by rw [← pow_add]
      _ = (lt + lJ) * c ^ (2 * lt + lJ) := by rw [hexp]

private lemma cross_frac_le_abs {c cnt num exp : ℕ} (hc : 0 < c) (hle : cnt ≤ num * c ^ exp) :
    (cnt : ℝ≥0∞) / ((c * c ^ exp : ℕ) : ℝ≥0∞) ≤ (num : ℝ≥0∞) / (c : ℝ≥0∞) := by
  have hpow_ne0 : ((c ^ exp : ℕ) : ℝ≥0∞) ≠ 0 :=
    Nat.cast_ne_zero.mpr (Nat.ne_of_gt (pow_pos hc _))
  have hpow_neTop : ((c ^ exp : ℕ) : ℝ≥0∞) ≠ ⊤ := ENNReal.natCast_ne_top _
  rw [Nat.cast_mul]
  calc (cnt : ℝ≥0∞) / ((c : ℝ≥0∞) * ((c ^ exp : ℕ) : ℝ≥0∞))
      ≤ ((num * c ^ exp : ℕ) : ℝ≥0∞) / ((c : ℝ≥0∞) * ((c ^ exp : ℕ) : ℝ≥0∞)) :=
        ENNReal.div_le_div_right (by exact_mod_cast hle) _
    _ = ((num : ℝ≥0∞) * ((c ^ exp : ℕ) : ℝ≥0∞)) / ((c : ℝ≥0∞) * ((c ^ exp : ℕ) : ℝ≥0∞)) := by
        rw [Nat.cast_mul]
    _ = (num : ℝ≥0∞) / (c : ℝ≥0∞) :=
        ENNReal.mul_div_mul_right _ _ hpow_ne0 hpow_neTop

/-! ## Section 3. Public Headline Theorems (100% Standard Mathlib + FlashProve Types) -/

/-- **Headline Theorem 0a (`mi_tap_readout_injective_mathlib`):**
Standalone `𝔽_p` (`ZMod Code.pGold`) readout injectivity: any two integers `a, b : ℤ` bounded in
magnitude by `B` with `2 * B < Code.pGold` that map to the same element of `ZMod Code.pGold`
are identically equal over `ℤ` (zero mod-`p` wrap-around). -/
theorem mi_tap_readout_injective_mathlib
    (B : ℕ) (hB : 2 * B < Code.pGold) (a b : ℤ)
    (ha : |a| ≤ (B : ℤ)) (hb : |b| ≤ (B : ℤ))
    (heq : (a : ZMod Code.pGold) = (b : ZMod Code.pGold)) :
    a = b := by
  have hsub0 : ((a - b : ℤ) : ZMod Code.pGold) = 0 := by
    rw [Int.cast_sub, sub_eq_zero]
    exact heq
  have hdvd : (Code.pGold : ℤ) ∣ (a - b) :=
    (ZMod.intCast_zmod_eq_zero_iff_dvd (a - b) Code.pGold).mp hsub0
  rcases hdvd with ⟨k, hk⟩
  have ha' := abs_le.mp ha
  have hb' := abs_le.mp hb
  have hp : (2 : ℤ) * (B : ℤ) < (Code.pGold : ℤ) := by exact_mod_cast hB
  have hbound : -(Code.pGold : ℤ) < a - b ∧ a - b < (Code.pGold : ℤ) := by omega
  have hk0 : k = 0 := by
    by_contra hne
    have hppos : (0 : ℤ) < (Code.pGold : ℤ) := by omega
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · have hk1 : k ≤ -1 := by omega
      have hmul : (Code.pGold : ℤ) * k ≤ (Code.pGold : ℤ) * (-1) :=
        mul_le_mul_of_nonneg_left hk1 (le_of_lt hppos)
      omega
    · have hk1 : 1 ≤ k := by omega
      have hmul : (Code.pGold : ℤ) * 1 ≤ (Code.pGold : ℤ) * k :=
        mul_le_mul_of_nonneg_left hk1 (le_of_lt hppos)
      omega
  rw [hk0, mul_zero] at hk
  omega

/-- **Headline Theorem 0b (`mi_tap_readout_injective_b62_mathlib`):**
Concrete instantiation of `mi_tap_readout_injective_mathlib` at `B = 2^62` (strictly covering
SNARKLens's `MI_TAP_MAX_BMAX = 2^48` policy ceiling with 14 bits to spare and `2 * 2^62 < p`). -/
theorem mi_tap_readout_injective_b62_mathlib
    (a b : ℤ)
    (ha : |a| ≤ (2 ^ 62 : ℤ)) (hb : |b| ≤ (2 ^ 62 : ℤ))
    (heq : (a : ZMod Code.pGold) = (b : ZMod Code.pGold)) :
    a = b :=
  mi_tap_readout_injective_mathlib (2 ^ 62) (by unfold Code.pGold; decide) a b
    (by exact_mod_cast ha) (by exact_mod_cast hb) heq

/-- **Headline Theorem 1 (`mi_tap_dense_soundness_mathlib`):**
Over Mathlib's cubic Goldilocks extension `E = Cb.Gl.E` (`|E| = p³`, `p = 2^64 - 2^32 + 1`):
if `siteDim * S_v * maxAbsWire ≤ 2^48`, all entries respect their integer bounds, and the
published readout `C_pub` differs from the exact integer matrix product `C_true = wire · Vᵀ`
at **any** single coordinate `(t*, m*)`, then the number of challenge pairs `(γ, z) ∈ E × E^lt`
passing the `MI_TAP` check is at most `(lt + R - 1) · |E|^lt` (out of `|E|^(lt + 1)`). -/
theorem mi_tap_dense_soundness_mathlib
    {lt siteDim R : ℕ} (S_v maxAbsWire : ℕ)
    (V : Fin R → Fin siteDim → ℤ)
    (wire : Fin (2 ^ lt) → Fin siteDim → ℤ)
    (C_pub : Fin (2 ^ lt) → Fin R → ℤ)
    (hcap : siteDim * S_v * maxAbsWire ≤ 2 ^ 48)
    (hV : ∀ m j, -(S_v : ℤ) ≤ V m j ∧ V m j ≤ (S_v : ℤ))
    (hw : ∀ t j, -(maxAbsWire : ℤ) ≤ wire t j ∧ wire t j ≤ (maxAbsWire : ℤ))
    (hpub : ∀ t m, -((siteDim * S_v * maxAbsWire : ℕ) : ℤ) ≤ C_pub t m ∧
      C_pub t m ≤ ((siteDim * S_v * maxAbsWire : ℕ) : ℤ))
    (hforge : ∃ tStar mStar, C_pub tStar mStar ≠ tapTrueCoord V wire tStar mStar) :
    (Finset.univ.filter (fun p : E × (Fin lt → E) =>
      tapLhs V wire p.1 p.2 = tapRhs C_pub p.1 p.2)).card ≤
      (lt + R - 1) * (Fintype.card E) ^ lt := by
  have hcard : Fintype.card E = SNARKLens.GOLDILOCKS_P ^ 3 := by
    rw [card_E_eq, goldilocks_p_eq_pGold]
  rw [hcard]
  rw [card_filter_pair_eq_countPairPred lt _
    (fun γ z => SNARKLens.tapLhsDenseInt lt siteDim R (pad2 V) (pad2 wire) γ z =
                SNARKLens.tapRhsInt lt R (pad2 C_pub) γ z)]
  · apply (SNARKLens.tap_dense_soundness_GoldilocksE lt siteDim R S_v maxAbsWire
      (pad2 V) (pad2 wire) (pad2 C_pub) hcap ?_ ?_ ?_ ?_).1
    · intro m j hj; simp only [pad2, m.isLt, hj, ↓reduceDIte]; exact hV m ⟨j, hj⟩
    · intro t j hj; simp only [pad2, t.isLt, hj, ↓reduceDIte]; exact hw t ⟨j, hj⟩
    · intro t m; simp only [pad2, t.isLt, m.isLt, ↓reduceDIte, SNARKLens.tapBMax]; exact hpub t m
    · rcases hforge with ⟨tStar, mStar, hne⟩
      refine ⟨tStar, mStar, ?_⟩
      simp only [pad2, tStar.isLt, mStar.isLt, ↓reduceDIte, SNARKLens.tapCoordTrueDense, sumInt_eq_finset_sum]
      intro heq
      apply hne
      rw [heq]
      unfold tapTrueCoord
      refine Finset.sum_congr rfl fun j _ => by simp [j.isLt]
  · intro γ z
    have hlhs : toGlE (SNARKLens.tapLhsDenseInt lt siteDim R (pad2 V) (pad2 wire) γ z) =
        tapLhs V wire (toGlE γ) (fun i => toGlE (z i)) := by
      unfold SNARKLens.tapLhsDenseInt SNARKLens.jspaceLhsInt SNARKLens.jspaceLhs SNARKLens.jspaceFoldedWeight tapLhs
      rw [toGlE_sumField]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [toGlE_mul, toGlE_batchSumPow]
      congr 1
      · refine Finset.sum_congr rfl fun m _ => by simp [pad2, m.isLt, j.isLt, toGlE_intToE]
      · rw [toGlE_mle (fun t => SNARKLens.intToE (pad2 wire t.val j.val)) z]
        refine Finset.sum_congr rfl fun t _ => by simp [pad2, t.isLt, j.isLt, toGlE_intToE]
    have hrhs : toGlE (SNARKLens.tapRhsInt lt R (pad2 C_pub) γ z) =
        tapRhs C_pub (toGlE γ) (fun i => toGlE (z i)) := by
      unfold SNARKLens.tapRhsInt SNARKLens.jspaceRhsInt SNARKLens.jspaceRhs tapRhs
      rw [toGlE_batchSumPow]
      refine Finset.sum_congr rfl fun m _ => ?_
      congr 1
      rw [toGlE_mle (fun t => SNARKLens.intToE (pad2 C_pub t.val m.val)) z]
      refine Finset.sum_congr rfl fun t _ => by simp [pad2, t.isLt, m.isLt, toGlE_intToE]
    rw [← hlhs, ← hrhs]
    exact ⟨fun h => equivGlE.injective h, fun h => congrArg toGlE h⟩

/-- **Headline Theorem 2 (`mi_tap_sparse_soundness_mathlib`):**
Sparse neuron-selector `MI_TAP` soundness over Mathlib's `E = Cb.Gl.E`:
if `C_pub` differs from `wire(t, idx(m))` at any `(t*, m*)`, at most `(lt + R - 1) · |E|^lt`
challenge pairs `(γ, z) ∈ E × E^lt` pass. -/
theorem mi_tap_sparse_soundness_mathlib
    {lt siteDim R : ℕ} (maxAbsWire : ℕ)
    (idx : Fin R → Fin siteDim)
    (wire : Fin (2 ^ lt) → Fin siteDim → ℤ)
    (C_pub : Fin (2 ^ lt) → Fin R → ℤ)
    (hcap : siteDim * 1 * maxAbsWire ≤ 2 ^ 48)
    (hw : ∀ t j, -(maxAbsWire : ℤ) ≤ wire t j ∧ wire t j ≤ (maxAbsWire : ℤ))
    (hpub : ∀ t m, -((siteDim * 1 * maxAbsWire : ℕ) : ℤ) ≤ C_pub t m ∧
      C_pub t m ≤ ((siteDim * 1 * maxAbsWire : ℕ) : ℤ))
    (hforge : ∃ tStar mStar, C_pub tStar mStar ≠ wire tStar (idx mStar)) :
    (Finset.univ.filter (fun p : E × (Fin lt → E) =>
      tapSparseLhs idx wire p.1 p.2 = tapRhs C_pub p.1 p.2)).card ≤
      (lt + R - 1) * (Fintype.card E) ^ lt := by
  have hcard : Fintype.card E = SNARKLens.GOLDILOCKS_P ^ 3 := by
    rw [card_E_eq, goldilocks_p_eq_pGold]
  rw [hcard]
  rw [card_filter_pair_eq_countPairPred lt _
    (fun γ z => SNARKLens.tapLhsSparseInt lt siteDim R idx (pad2 wire) γ z =
                SNARKLens.tapRhsInt lt R (pad2 C_pub) γ z)]
  · apply (SNARKLens.tap_sparse_soundness_GoldilocksE lt siteDim R maxAbsWire
      idx (pad2 wire) (pad2 C_pub) hcap ?_ ?_ ?_).1
    · intro t j hj; simp only [pad2, t.isLt, hj, ↓reduceDIte]; exact hw t ⟨j, hj⟩
    · intro t m; simp only [pad2, t.isLt, m.isLt, ↓reduceDIte, SNARKLens.tapBMax]; exact hpub t m
    · rcases hforge with ⟨tStar, mStar, hne⟩
      refine ⟨tStar, mStar, ?_⟩
      simpa [pad2, tStar.isLt, mStar.isLt, (idx mStar).isLt, SNARKLens.tapCoordTrueSparse] using hne
  · intro γ z
    have hlhs : toGlE (SNARKLens.tapLhsSparseInt lt siteDim R idx (pad2 wire) γ z) =
        tapSparseLhs idx wire (toGlE γ) (fun i => toGlE (z i)) := by
      rw [SNARKLens.tap_lhs_sparse_int_eq_dense_int]
      unfold SNARKLens.tapLhsDenseInt SNARKLens.jspaceLhsInt SNARKLens.jspaceLhs SNARKLens.jspaceFoldedWeight tapSparseLhs
      rw [toGlE_sumField]
      have hswap : ∀ (F : Fin siteDim → E),
          (∑ j : Fin siteDim,
            (∑ m : Fin R, (toGlE γ) ^ m.val *
              (if j.val = (idx m).val then (1 : E) else 0)) * F j) =
          ∑ m : Fin R, (toGlE γ) ^ m.val * F (idx m) := by
        intro F
        calc ∑ j : Fin siteDim,
              (∑ m : Fin R, (toGlE γ) ^ m.val * (if j.val = (idx m).val then (1 : E) else 0)) * F j
            = ∑ j : Fin siteDim, ∑ m : Fin R,
                (toGlE γ) ^ m.val * (if j.val = (idx m).val then (1 : E) else 0) * F j :=
              Finset.sum_congr rfl fun j _ => Finset.sum_mul _ _ _
          _ = ∑ m : Fin R, ∑ j : Fin siteDim,
                (toGlE γ) ^ m.val * (if j.val = (idx m).val then (1 : E) else 0) * F j :=
              Finset.sum_comm
          _ = ∑ m : Fin R, (toGlE γ) ^ m.val * F (idx m) := by
              refine Finset.sum_congr rfl fun m _ => ?_
              rw [Finset.sum_eq_single (idx m)]
              · simp
              · intro j _ hne
                have hval : j.val ≠ (idx m).val := fun h => hne (Fin.ext h)
                simp [hval]
              · intro h; exact absurd (Finset.mem_univ _) h
      have hconv :
          ∑ j : Fin siteDim,
            toGlE (SNARKLens.batchSumPow R (fun m => SNARKLens.intToE (SNARKLens.sparseToDenseNat idx m.val j.val)) γ *
              SNARKLens.mle lt (fun x => SNARKLens.intToE (pad2 wire (SNARKLens.boolVecToFin x).val j.val)) z) =
          ∑ j : Fin siteDim,
            (∑ m : Fin R, (toGlE γ) ^ m.val * (if j.val = (idx m).val then (1 : E) else 0)) *
            (∑ t : Fin (2 ^ lt), eqPoly (fun i => toGlE (z i)) t * (wire t j : E)) := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [toGlE_mul, toGlE_batchSumPow]
        congr 1
        · refine Finset.sum_congr rfl fun m _ => ?_
          unfold SNARKLens.sparseToDenseNat SNARKLens.sparseToDense
          simp only [m.isLt, j.isLt, ↓reduceDIte, toGlE_intToE]
          by_cases hjm : j = idx m
          · subst hjm; simp
          · have hval : j.val ≠ (idx m).val := fun h => hjm (Fin.ext h)
            simp [hjm, hval]
        · rw [toGlE_mle (fun t => SNARKLens.intToE (pad2 wire t.val j.val)) z]
          refine Finset.sum_congr rfl fun t _ => by simp [pad2, t.isLt, j.isLt, toGlE_intToE]
      rw [hconv]
      exact hswap (fun j => ∑ t : Fin (2 ^ lt), eqPoly (fun i => toGlE (z i)) t * (wire t j : E))
    have hrhs : toGlE (SNARKLens.tapRhsInt lt R (pad2 C_pub) γ z) =
        tapRhs C_pub (toGlE γ) (fun i => toGlE (z i)) := by
      unfold SNARKLens.tapRhsInt SNARKLens.jspaceRhsInt SNARKLens.jspaceRhs tapRhs
      rw [toGlE_batchSumPow]
      refine Finset.sum_congr rfl fun m _ => ?_
      congr 1
      rw [toGlE_mle (fun t => SNARKLens.intToE (pad2 C_pub t.val m.val)) z]
      refine Finset.sum_congr rfl fun t _ => by simp [pad2, t.isLt, m.isLt, toGlE_intToE]
    rw [← hlhs, ← hrhs]
    exact ⟨fun h => equivGlE.injective h, fun h => congrArg toGlE h⟩

/-- **Rank-1 Factorization Identity (`steerRank1Eval_eq_eval2D`):**
The verifier's O(T + d) factored evaluation `w̃(z_t) · d̃(z_J)` equals the 2D multilinear
evaluation of the rank-1 steering tensor `Δ(t, j) = w(t) · u(j)`. -/
theorem steerRank1Eval_eq_eval2D
    {lt lJ d : ℕ} (hd : d ≤ 2 ^ lJ)
    (w : Fin (2 ^ lt) → ℤ) (u : Fin d → ℤ)
    (zt : Fin lt → E) (zj : Fin lJ → E) :
    steerRank1Eval hd w u zt zj = steerEval2D hd (fun t j => w t * u j) zt zj := by
  unfold steerRank1Eval steerEval2D
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun t _ => ?_
  push_cast
  ring

/-- **Headline Theorem 3 (`mi_steer_residual_soundness_mathlib`):**
Over Mathlib's `E = Cb.Gl.E`, if the prover's actual injected residual shift `Delta_prov`
differs from the required shift `Delta_true` at **any** `(t*, j*)` (including omitting a
triggered steer or injecting an unauthorized steering vector when `Delta_true = 0`), then
at most `(lt + lJ) · |E|^(lt + lJ - 1)` challenge points `(z_t, z_J) ∈ E^lt × E^lJ` pass
the residual consistency check. -/
theorem mi_steer_residual_soundness_mathlib
    {lt lJ d : ℕ} (hd : d ≤ 2 ^ lJ)
    (Delta_prov Delta_true : Fin (2 ^ lt) → Fin d → ℤ)
    (hprov : ∀ t j, -(steerDiffBound : ℤ) ≤ Delta_prov t j ∧
      Delta_prov t j ≤ (steerDiffBound : ℤ))
    (htrue : ∀ t j, -(steerDiffBound : ℤ) ≤ Delta_true t j ∧
      Delta_true t j ≤ (steerDiffBound : ℤ))
    (hforge : ∃ tStar jStar, Delta_prov tStar jStar ≠ Delta_true tStar jStar) :
    (Finset.univ.filter (fun p : (Fin lt → E) × (Fin lJ → E) =>
      steerEval2D hd Delta_prov p.1 p.2 = steerEval2D hd Delta_true p.1 p.2)).card ≤
      (lt + lJ) * (Fintype.card E) ^ (lt + lJ - 1) := by
  have hcard : Fintype.card E = SNARKLens.GOLDILOCKS_P ^ 3 := by
    rw [card_E_eq, goldilocks_p_eq_pGold]
  rw [hcard]
  let splitE : (Fin (lt + lJ) → E) ≃ (Fin lt → E) × (Fin lJ → E) :=
    { toFun := fun z =>
        (SNARKLens.vecSplitRight (a := lJ) (b := lt) z,
         SNARKLens.vecSplitLeft (a := lJ) (b := lt) z)
      invFun := fun ⟨zt, zj⟩ =>
        fun i => if h : i.val < lJ then zj ⟨i.val, h⟩ else zt ⟨i.val - lJ, by omega⟩
      left_inv := fun z => by
        funext i
        by_cases h : i.val < lJ
        · simp only [h, ↓reduceDIte]
          rw [vecSplitLeft_eval lJ lt z ⟨i.val, h⟩]
        · simp only [h, ↓reduceDIte]
          rw [vecSplitRight_eval lJ lt z ⟨i.val - lJ, by omega⟩]
          congr 1; apply Fin.ext; dsimp only; omega
      right_inv := fun ⟨zt, zj⟩ => by
        apply Prod.ext
        · funext k
          dsimp only
          rw [vecSplitRight_eval lJ lt _ k]
          have hnot : ¬ (lJ + k.val < lJ) := by omega
          simp only [hnot, ↓reduceDIte]
          congr 1; apply Fin.ext; dsimp only; omega
        · funext k
          dsimp only
          rw [vecSplitLeft_eval lJ lt _ k]
          simp [k.isLt] }
  have hbij :
      (Finset.univ.filter (fun p : (Fin lt → E) × (Fin lJ → E) =>
        steerEval2D hd Delta_prov p.1 p.2 = steerEval2D hd Delta_true p.1 p.2)).card =
      (Finset.univ.filter (fun z : Fin (lt + lJ) → E =>
        steerEval2D hd Delta_prov (splitE z).1 (splitE z).2 =
        steerEval2D hd Delta_true (splitE z).1 (splitE z).2)).card := by
    refine Finset.card_bij (fun p _ => splitE.symm p) ?_ ?_ ?_
    · intro p hp
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hp ⊢
      simpa [splitE.apply_symm_apply] using hp
    · intro p₁ _ p₂ _ h; exact splitE.symm.injective h
    · intro z hz
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hz
      refine ⟨splitE z, ?_, splitE.symm_apply_apply z⟩
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      exact hz
  rw [hbij]
  rw [card_filter_tuple_eq_countTuplePred (lt + lJ) _
    (fun z : Fin (lt + lJ) → SNARKLens.GoldilocksE =>
      let zt := SNARKLens.vecSplitRight (a := lJ) (b := lt) z
      let ew := SNARKLens.steerEw lJ (SNARKLens.vecSplitLeft (a := lJ) (b := lt) z)
      SNARKLens.steerDenseEval2DInt lt d (pad2 Delta_prov) zt ew =
      SNARKLens.steerDenseEval2DInt lt d (pad2 Delta_true) zt ew)]
  · apply SNARKLens.steer_residual_soundness_GoldilocksE lt lJ d hd
      (pad2 Delta_prov) (pad2 Delta_true)
    · intro t j; simp only [pad2, t.isLt, j.isLt, ↓reduceDIte]; exact hprov t j
    · intro t j; simp only [pad2, t.isLt, j.isLt, ↓reduceDIte]; exact htrue t j
    · rcases hforge with ⟨tStar, jStar, hne⟩
      refine ⟨tStar, jStar, ?_⟩
      simpa [pad2, tStar.isLt, jStar.isLt] using hne
  · intro z
    have hsplitR : SNARKLens.vecSplitRight (a := lJ) (b := lt) (fun i => toGlE (z i)) =
        fun i => toGlE (SNARKLens.vecSplitRight (a := lJ) (b := lt) z i) := by
      funext k
      rw [vecSplitRight_eval, vecSplitRight_eval]
    have hsplitL : SNARKLens.vecSplitLeft (a := lJ) (b := lt) (fun i => toGlE (z i)) =
        fun i => toGlE (SNARKLens.vecSplitLeft (a := lJ) (b := lt) z i) := by
      funext k
      rw [vecSplitLeft_eval, vecSplitLeft_eval]
    have heval : ∀ (D : Fin (2 ^ lt) → Fin d → ℤ),
        toGlE (SNARKLens.steerDenseEval2DInt lt d (pad2 D)
          (SNARKLens.vecSplitRight (a := lJ) (b := lt) z)
          (SNARKLens.steerEw lJ (SNARKLens.vecSplitLeft (a := lJ) (b := lt) z))) =
        steerEval2D hd D (splitE (fun i => toGlE (z i))).1 (splitE (fun i => toGlE (z i))).2 := by
      intro D
      unfold SNARKLens.steerDenseEval2DInt SNARKLens.steerDenseEval2D steerEval2D
      rw [toGlE_sumField]
      refine Finset.sum_congr rfl fun j _ => ?_
      have hj : j.val < 2 ^ lJ := lt_of_lt_of_le j.isLt hd
      rw [toGlE_mul, SNARKLens.steerEw, dif_pos hj, toGlE_eqVec]
      dsimp only [splitE, Equiv.coe_fn_mk]
      rw [hsplitR, hsplitL]
      congr 1
      rw [toGlE_mle (fun t => SNARKLens.intToE (pad2 D t.val j.val))
        (SNARKLens.vecSplitRight (a := lJ) (b := lt) z)]
      refine Finset.sum_congr rfl fun t _ => by simp [pad2, t.isLt, j.isLt, toGlE_intToE]
    rw [← heval Delta_prov, ← heval Delta_true]
    exact ⟨fun h => equivGlE.injective h, fun h => congrArg toGlE h⟩

/-- **Sparse Rank-1 Factorization Identity (`steerRank1SparseEval_eq_eval2D`):**
The verifier's `O(T + nnz)` sparse factored evaluation `w̃(z_t) · ∑_i eq(z_J, idx(i)) · vals(i)`
equals the 2D multilinear evaluation of the dense expansion `Δ(t, j) = w(t) · steerSparseToDense idx vals j`. -/
theorem steerRank1SparseEval_eq_eval2D
    {lt lJ nnz d : ℕ} (hd : d ≤ 2 ^ lJ)
    (w : Fin (2 ^ lt) → ℤ) (idx : Fin nnz → Fin d) (vals : Fin nnz → ℤ)
    (zt : Fin lt → E) (zj : Fin lJ → E) :
    steerRank1SparseEval hd w idx vals zt zj =
      steerEval2D hd (fun t j => w t * steerSparseToDense idx vals j) zt zj := by
  have hsparse : steerSparseEval hd idx vals zj =
      ∑ j : Fin d, eqPoly zj ⟨j.val, lt_of_lt_of_le j.isLt hd⟩ * (steerSparseToDense idx vals j : E) := by
    unfold steerSparseEval steerSparseToDense
    have hcomm :
        (∑ j : Fin d, eqPoly zj ⟨j.val, lt_of_lt_of_le j.isLt hd⟩ *
          ((∑ i : Fin nnz, if idx i = j then vals i else 0 : ℤ) : E)) =
        ∑ i : Fin nnz, ∑ j : Fin d,
          eqPoly zj ⟨j.val, lt_of_lt_of_le j.isLt hd⟩ * (if idx i = j then (vals i : E) else 0) := by
      calc ∑ j : Fin d, eqPoly zj ⟨j.val, lt_of_lt_of_le j.isLt hd⟩ *
              ((∑ i : Fin nnz, if idx i = j then vals i else 0 : ℤ) : E)
          = ∑ j : Fin d, ∑ i : Fin nnz,
              eqPoly zj ⟨j.val, lt_of_lt_of_le j.isLt hd⟩ * (if idx i = j then (vals i : E) else 0) := by
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Int.cast_sum, Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => ?_
            split_ifs <;> simp
        _ = ∑ i : Fin nnz, ∑ j : Fin d,
              eqPoly zj ⟨j.val, lt_of_lt_of_le j.isLt hd⟩ * (if idx i = j then (vals i : E) else 0) :=
            Finset.sum_comm
    rw [hcomm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_eq_single (idx i)]
    · simp
    · intro j _ hne
      have hne' : idx i ≠ j := hne.symm
      simp [hne']
    · intro h; exact absurd (Finset.mem_univ _) h
  unfold steerRank1SparseEval
  rw [hsparse]
  exact steerRank1Eval_eq_eval2D hd w (steerSparseToDense idx vals) zt zj

/-- **Headline Theorem 3b (`mi_steer_sparse_residual_soundness_mathlib`):**
Sparse `MI_STEER` (`nnz ≤ 1024`, strictly increasing `idx : Fin nnz → Fin d`, `d ≤ 2^lJ`) residual
check soundness over Mathlib's `E = Cb.Gl.E`, using the signed-byte 5-limb bound
`steerDiffBound = 3 * 551,911,719,040`: if `Delta_prov` disagrees with `w(t) · steerSparseToDense idx vals j`
at ANY `(t*, j*)`, at most `(lt + lJ) · |E|^(lt + lJ - 1)` challenge pairs `(z_t, z_J)` pass. -/
theorem mi_steer_sparse_residual_soundness_mathlib
    {lt lJ nnz d : ℕ} (maxAbsW maxAbsU : ℕ) (hd : d ≤ 2 ^ lJ)
    (_hnnz : nnz ≤ 1024)
    (w : Fin (2 ^ lt) → ℤ)
    (idx : Fin nnz → Fin d) (hmono : StrictMono idx)
    (vals : Fin nnz → ℤ)
    (Delta_prov : Fin (2 ^ lt) → Fin d → ℤ)
    (hw : ∀ t, -(maxAbsW : ℤ) ≤ w t ∧ w t ≤ (maxAbsW : ℤ))
    (hvals : ∀ i, -(maxAbsU : ℤ) ≤ vals i ∧ vals i ≤ (maxAbsU : ℤ))
    (hcap : maxAbsW * maxAbsU ≤ 2 ^ 28)
    (hprov : ∀ t j, -(steerDiffBound : ℤ) ≤ Delta_prov t j ∧
      Delta_prov t j ≤ (steerDiffBound : ℤ))
    (hforge : ∃ tStar jStar, Delta_prov tStar jStar ≠ w tStar * steerSparseToDense idx vals jStar) :
    (Finset.univ.filter (fun p : (Fin lt → E) × (Fin lJ → E) =>
      steerEval2D hd Delta_prov p.1 p.2 =
      steerRank1SparseEval hd w idx vals p.1 p.2)).card ≤
      (lt + lJ) * (Fintype.card E) ^ (lt + lJ - 1) := by
  have hu_bd : ∀ j : Fin d, -(maxAbsU : ℤ) ≤ steerSparseToDense idx vals j ∧
      steerSparseToDense idx vals j ≤ (maxAbsU : ℤ) := by
    intro j
    by_cases hex : ∃ i : Fin nnz, idx i = j
    · rcases hex with ⟨i, hi⟩
      have hval : steerSparseToDense idx vals j = vals i := by
        unfold steerSparseToDense
        rw [Finset.sum_eq_single i]
        · simp [hi]
        · intro i' _ hne
          have hneq : idx i' ≠ j := by
            intro heq
            exact hne (hmono.injective (heq.trans hi.symm))
          simp [hneq]
        · intro h; exact absurd (Finset.mem_univ _) h
      rw [hval]
      exact hvals i
    · have hzero : steerSparseToDense idx vals j = 0 := by
        unfold steerSparseToDense
        refine Finset.sum_eq_zero fun i _ => ?_
        have hneq : idx i ≠ j := fun h => hex ⟨i, h⟩
        simp [hneq]
      rw [hzero]
      omega
  have htrue_bd : ∀ t j, -(steerDiffBound : ℤ) ≤ w t * steerSparseToDense idx vals j ∧
      w t * steerSparseToDense idx vals j ≤ (steerDiffBound : ℤ) := by
    intro t j
    have hmul := int_mul_abs_le_nat (hw t) (hu_bd j)
    have hcap' : ((maxAbsW * maxAbsU : ℕ) : ℤ) ≤ (steerDiffBound : ℤ) := by
      have h1 : 2 ^ 28 ≤ steerDiffBound := by decide
      exact_mod_cast le_trans hcap h1
    omega
  have hfilt :
      Finset.univ.filter (fun p : (Fin lt → E) × (Fin lJ → E) =>
        steerEval2D hd Delta_prov p.1 p.2 = steerRank1SparseEval hd w idx vals p.1 p.2) =
      Finset.univ.filter (fun p : (Fin lt → E) × (Fin lJ → E) =>
        steerEval2D hd Delta_prov p.1 p.2 =
        steerEval2D hd (fun t j => w t * steerSparseToDense idx vals j) p.1 p.2) := by
    ext p
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, steerRank1SparseEval_eq_eval2D]
  rw [hfilt]
  exact mi_steer_residual_soundness_mathlib hd Delta_prov
    (fun t j => w t * steerSparseToDense idx vals j) hprov htrue_bd hforge

/-- **Headline Theorem 3c (`mi_steer_causal_acyclic_mathlib`):**
Strict partial order and global causal acyclicity for `isCausalStage` (matching
`prover/mi/plan_rounds.h:1990` 1-to-1):
1. `isCausalStage` is characterized exactly by wired tap sites (`tapSite ≤ 2`) together with the
   strict execution-stage rank order `stageLt`,
2. `stageLt` is a strict partial order (irreflexive, asymmetric, transitive),
3. No non-empty causal cycle of any length `k ≥ 1` exists over execution stages,
4. No non-empty cycle of causal tap-to-steer hooks exists. -/
theorem mi_steer_causal_acyclic_mathlib :
    (∀ tapLayer tapSite steerLayer writeSite,
      isCausalStage tapLayer tapSite steerLayer writeSite ↔
        tapSite.val ≤ 2 ∧ stageLt (.inl (tapLayer, tapSite)) (.inr (steerLayer, writeSite))) ∧
    (∀ s, ¬ stageLt s s) ∧
    (∀ s₁ s₂, stageLt s₁ s₂ → ¬ stageLt s₂ s₁) ∧
    (∀ s₁ s₂ s₃, stageLt s₁ s₂ → stageLt s₂ s₃ → stageLt s₁ s₃) ∧
    (∀ (k : ℕ) (chain : Fin (k + 1) → (ℕ × Fin 5) ⊕ (ℕ × Fin 2)),
      1 ≤ k → (∀ i : Fin k, stageLt (chain i.castSucc) (chain i.succ)) →
      chain (Fin.last k) ≠ chain 0) ∧
    (∀ (k : ℕ) (taps : Fin (k + 1) → ℕ × Fin 5) (steers : Fin k → ℕ × Fin 2),
      1 ≤ k →
      (∀ i : Fin k, isCausalStage (taps i.castSucc).1 (taps i.castSucc).2 (steers i).1 (steers i).2) →
      (∀ i : Fin k, stageLt (.inr (steers i)) (.inl (taps i.succ))) →
      taps (Fin.last k) ≠ taps 0) := by
  have hchar : ∀ tapLayer tapSite steerLayer writeSite,
      isCausalStage tapLayer tapSite steerLayer writeSite ↔
        tapSite.val ≤ 2 ∧ stageLt (.inl (tapLayer, tapSite)) (.inr (steerLayer, writeSite)) := by
    intro tapLayer tapSite steerLayer writeSite
    rcases tapSite with ⟨ts, hts⟩
    rcases writeSite with ⟨ws, hws⟩
    interval_cases ts <;> interval_cases ws <;>
      simp [isCausalStage, stageLt, execStageRank] <;> omega
  refine ⟨hchar, fun _ => Nat.lt_irrefl _, fun _ _ h => Nat.not_lt_of_gt h,
    fun _ _ _ => Nat.lt_trans, ?_, ?_⟩
  · intro k chain hk hchain heq
    have hlt := stageLt_chain_rank_lt k chain hk hchain
    rw [heq] at hlt
    exact Nat.lt_irrefl _ hlt
  · intro k taps steers hk hhooks hnext heq
    let tapChain : Fin (k + 1) → (ℕ × Fin 5) ⊕ (ℕ × Fin 2) := fun i => .inl (taps i)
    have hstep : ∀ i : Fin k, stageLt (tapChain i.castSucc) (tapChain i.succ) := by
      intro i
      have h1 : stageLt (.inl (taps i.castSucc)) (.inr (steers i)) :=
        ((hchar _ _ _ _).mp (hhooks i)).2
      exact Nat.lt_trans h1 (hnext i)
    have hlt := stageLt_chain_rank_lt k tapChain hk hstep
    dsimp only [tapChain] at hlt
    rw [heq] at hlt
    exact Nat.lt_irrefl _ hlt

/-- **Headline Theorem 4 (`mi_closed_loop_shared_zt_soundness_mathlib`):**
Same-group closed-loop soundness over Mathlib's `E = Cb.Gl.E` when a dense `MI_TAP` readout and
a dense `MI_STEER` intervention share the segment's token challenge `z_t`:
if the prover produces a forged downstream steered residual `Delta_prov ≠ w_true(t) · u(j)`
(whether by forging the upstream tap readout `C_pub` or by tampering directly with `Delta_prov`,
including skipping a triggered intervention or steering a benign prompt; tap-only forgeries that
leave `Delta_prov` unchanged are bounded directly by `mi_tap_dense_soundness_mathlib` and
`mi_tap_sparse_soundness_mathlib`), then at most `max(lt + R - 1, lt + lJ) · |E|^(lt + lJ)`
triples `(γ, z_t, z_J) ∈ E × E^lt × E^lJ` pass both checks simultaneously. -/
theorem mi_closed_loop_shared_zt_soundness_mathlib
    {lt lJ siteDim d R : ℕ} (S_v maxAbsWire maxAbsW maxAbsU shift : ℕ)
    (hd : d ≤ 2 ^ lJ)
    (V : Fin R → Fin siteDim → ℤ)
    (srcRow : Fin R)
    (mode : GateMode) (activeFn : ℕ → Bool)
    (alpha threshold : ℤ)
    (wire : Fin (2 ^ lt) → Fin siteDim → ℤ)
    (C_pub : Fin (2 ^ lt) → Fin R → ℤ)
    (u : Fin d → ℤ)
    (Delta_prov : Fin (2 ^ lt) → Fin d → ℤ)
    (hcap_tap : siteDim * S_v * maxAbsWire ≤ 2 ^ 48)
    (hV : ∀ m j, -(S_v : ℤ) ≤ V m j ∧ V m j ≤ (S_v : ℤ))
    (hw_wire : ∀ t j, -(maxAbsWire : ℤ) ≤ wire t j ∧ wire t j ≤ (maxAbsWire : ℤ))
    (hpub_tap : ∀ t m, -((siteDim * S_v * maxAbsWire : ℕ) : ℤ) ≤ C_pub t m ∧
      C_pub t m ≤ ((siteDim * S_v * maxAbsWire : ℕ) : ℤ))
    (halpha : -(maxAbsW : ℤ) ≤ alpha ∧ alpha ≤ (maxAbsW : ℤ))
    (hu : ∀ j, -(maxAbsU : ℤ) ≤ u j ∧ u j ≤ (maxAbsU : ℤ))
    (hcap_steer : maxAbsW * maxAbsU ≤ 2 ^ 28)
    (hprov_bd : ∀ t j, -(steerDiffBound : ℤ) ≤ Delta_prov t j ∧
      Delta_prov t j ≤ (steerDiffBound : ℤ))
    (hattack :
      let w_true : Fin (2 ^ lt) → ℤ := fun t =>
        evalGate mode (activeFn t.val) alpha threshold shift maxAbsW
          (fun t' => if h : t' < 2 ^ lt then tapTrueCoord V wire ⟨t', h⟩ srcRow else 0) t.val
      ∃ tStar jStar, Delta_prov tStar jStar ≠ w_true tStar * u jStar) :
    let w_pub : Fin (2 ^ lt) → ℤ := fun t =>
      evalGate mode (activeFn t.val) alpha threshold shift maxAbsW
        (fun t' => if h : t' < 2 ^ lt then C_pub ⟨t', h⟩ srcRow else 0) t.val
    (Finset.univ.filter (fun p : E × (Fin lt → E) × (Fin lJ → E) =>
      tapLhs V wire p.1 p.2.1 = tapRhs C_pub p.1 p.2.1 ∧
      steerEval2D hd Delta_prov p.2.1 p.2.2 =
      steerRank1Eval hd w_pub u p.2.1 p.2.2)).card ≤
      max (lt + R - 1) (lt + lJ) * (Fintype.card E) ^ (lt + lJ) := by
  dsimp only
  have hcard : Fintype.card E = SNARKLens.GOLDILOCKS_P ^ 3 := by
    rw [card_E_eq, goldilocks_p_eq_pGold]
  rw [hcard]
  let basis : SNARKLens.TapBasisInt R siteDim := SNARKLens.TapBasisInt.dense (pad2 V) S_v
  let w_pub_nat : ℕ → ℤ := fun t =>
    SNARKLens.steerEvalGate mode.toCore (activeFn t) alpha threshold shift maxAbsW
      (fun t' => pad2 C_pub t' srcRow.val) t
  rw [card_filter_shared_zt_eq_countSharedZtPred lt lJ _
    (fun γ zt zj =>
      basis.lhsInt lt (pad2 wire) γ zt = SNARKLens.tapRhsInt lt R (pad2 C_pub) γ zt ∧
      SNARKLens.steerDenseEval2DInt lt d (pad2 Delta_prov) zt (SNARKLens.steerEw lJ zj) =
      SNARKLens.steerRank1DenseInt lt d w_pub_nat (pad1 u) zt (SNARKLens.steerEw lJ zj))]
  · apply (SNARKLens.steer_closed_loop_shared_zt_soundness_GoldilocksE
      lt lJ siteDim d R maxAbsWire maxAbsW maxAbsU shift hd basis srcRow
      mode.toCore activeFn alpha threshold (pad2 wire) (pad2 C_pub) (pad1 u) (pad2 Delta_prov)
      hcap_tap ?_ ?_ ?_ halpha ?_ hcap_steer ?_ ?_).1
    · intro m j hj; simp only [pad2, m.isLt, hj, ↓reduceDIte]; exact hV m ⟨j, hj⟩
    · intro t j hj; simp only [pad2, t.isLt, hj, ↓reduceDIte]; exact hw_wire t ⟨j, hj⟩
    · intro t m; simp only [basis, SNARKLens.TapBasisInt.effMaxAbsV, pad2, t.isLt, m.isLt, ↓reduceDIte, SNARKLens.tapBMax]; exact hpub_tap t m
    · intro j; simp only [pad1, j.isLt, ↓reduceDIte]; exact hu j
    · intro t j; simp only [pad2, t.isLt, j.isLt, ↓reduceDIte]; exact hprov_bd t j
    · rcases hattack with ⟨tStar, jStar, hne⟩
      refine ⟨tStar, jStar, ?_⟩
      have hCeq : ∀ t' (ht' : t' < 2 ^ lt),
          basis.coordTrue (pad2 wire) t' srcRow =
            tapTrueCoord V wire ⟨t', ht'⟩ srcRow := by
        intro t' ht'
        simp only [basis, SNARKLens.TapBasisInt.coordTrue, SNARKLens.tapCoordTrueDense,
          sumInt_eq_finset_sum, tapTrueCoord]
        refine Finset.sum_congr rfl fun j _ => by simp [pad2, srcRow.isLt, ht', j.isLt]
      have hwEq :
          SNARKLens.steerEvalGate mode.toCore (activeFn tStar.val) alpha threshold shift maxAbsW
            (fun t' => basis.coordTrue (pad2 wire) t' srcRow) tStar.val =
          evalGate mode (activeFn tStar.val) alpha threshold shift maxAbsW
            (fun t' => if h : t' < 2 ^ lt then tapTrueCoord V wire ⟨t', h⟩ srcRow else 0) tStar.val := by
        rw [evalGate_eq_core]
        apply SNARKLens.steer_gate_causal_prefix
        intro t' ht'
        have htlt : t' < 2 ^ lt := lt_of_le_of_lt ht' tStar.isLt
        rw [dif_pos htlt, hCeq t' htlt]
      simp only [pad2, pad1, tStar.isLt, jStar.isLt, ↓reduceDIte, SNARKLens.steerSlotDelta]
      rw [hwEq]
      exact hne
  · intro γ zt zj
    have htapL : toGlE (basis.lhsInt lt (pad2 wire) γ zt) =
        tapLhs V wire (toGlE γ) (fun i => toGlE (zt i)) := by
      unfold basis SNARKLens.TapBasisInt.lhsInt SNARKLens.tapLhsDenseInt SNARKLens.jspaceLhsInt
        SNARKLens.jspaceLhs SNARKLens.jspaceFoldedWeight tapLhs
      rw [toGlE_sumField]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [toGlE_mul, toGlE_batchSumPow]
      congr 1
      · refine Finset.sum_congr rfl fun m _ => by simp [pad2, m.isLt, j.isLt, toGlE_intToE]
      · rw [toGlE_mle (fun t => SNARKLens.intToE (pad2 wire t.val j.val)) zt]
        refine Finset.sum_congr rfl fun t _ => by simp [pad2, t.isLt, j.isLt, toGlE_intToE]
    have htapR : toGlE (SNARKLens.tapRhsInt lt R (pad2 C_pub) γ zt) =
        tapRhs C_pub (toGlE γ) (fun i => toGlE (zt i)) := by
      unfold SNARKLens.tapRhsInt SNARKLens.jspaceRhsInt SNARKLens.jspaceRhs tapRhs
      rw [toGlE_batchSumPow]
      refine Finset.sum_congr rfl fun m _ => ?_
      congr 1
      rw [toGlE_mle (fun t => SNARKLens.intToE (pad2 C_pub t.val m.val)) zt]
      refine Finset.sum_congr rfl fun t _ => by simp [pad2, t.isLt, m.isLt, toGlE_intToE]
    have hsteerL : toGlE (SNARKLens.steerDenseEval2DInt lt d (pad2 Delta_prov) zt (SNARKLens.steerEw lJ zj)) =
        steerEval2D hd Delta_prov (fun i => toGlE (zt i)) (fun i => toGlE (zj i)) := by
      unfold SNARKLens.steerDenseEval2DInt SNARKLens.steerDenseEval2D steerEval2D
      rw [toGlE_sumField]
      refine Finset.sum_congr rfl fun j _ => ?_
      have hj : j.val < 2 ^ lJ := lt_of_lt_of_le j.isLt hd
      rw [toGlE_mul, SNARKLens.steerEw, dif_pos hj, toGlE_eqVec]
      congr 1
      rw [toGlE_mle (fun t => SNARKLens.intToE (pad2 Delta_prov t.val j.val)) zt]
      refine Finset.sum_congr rfl fun t _ => by simp [pad2, t.isLt, j.isLt, toGlE_intToE]
    have hsteerR : toGlE (SNARKLens.steerRank1DenseInt lt d w_pub_nat (pad1 u) zt (SNARKLens.steerEw lJ zj)) =
        steerRank1Eval hd
          (fun t => evalGate mode (activeFn t.val) alpha threshold shift maxAbsW
            (fun t' => if h : t' < 2 ^ lt then C_pub ⟨t', h⟩ srcRow else 0) t.val)
          u (fun i => toGlE (zt i)) (fun i => toGlE (zj i)) := by
      unfold SNARKLens.steerRank1DenseInt SNARKLens.steerWTime SNARKLens.steerUFeatDense steerRank1Eval
      rw [toGlE_mul, toGlE_mle (fun t => SNARKLens.intToE (w_pub_nat t.val)) zt, toGlE_sumField]
      congr 1
      · refine Finset.sum_congr rfl fun t _ => ?_
        congr 1
        rw [toGlE_intToE]
        congr 1
        dsimp only
        rw [evalGate_eq_core]
        apply SNARKLens.steer_gate_causal_prefix
        intro t' ht'
        have htlt : t' < 2 ^ lt := lt_of_le_of_lt ht' t.isLt
        simp [pad2, htlt, srcRow.isLt]
      · refine Finset.sum_congr rfl fun j _ => ?_
        have hj : j.val < 2 ^ lJ := lt_of_lt_of_le j.isLt hd
        rw [toGlE_mul, SNARKLens.steerEw, dif_pos hj, toGlE_eqVec]
        simp [pad1, j.isLt, toGlE_intToE]
    rw [← htapL, ← htapR, ← hsteerL, ← hsteerR]
    exact ⟨fun ⟨h1, h2⟩ => ⟨equivGlE.injective h1, equivGlE.injective h2⟩,
           fun ⟨h1, h2⟩ => ⟨congrArg toGlE h1, congrArg toGlE h2⟩⟩

/-- **Headline Theorem 4b (`mi_closed_loop_cross_segment_soundness_mathlib`):**
Cross-segment closed-loop soundness over Mathlib's `E = Cb.Gl.E` when an upstream dense `MI_TAP`
readout `C_pub` (checked with `(γ, z₁) ∈ E × E^lt`) determines downstream deterministic `MI_STEER`
gate weights `w(C_pub)` (checked with independent `(z₂, z_J) ∈ E^lt × E^lJ` in a later segment):
if EITHER `C_pub ≠ C_true` OR `x_steered ≠ x_old + s + w(C_true) · u` at any coordinate (with
each residual term bounded by the 5-limb signed-byte bound `551,911,719,040`), then the fraction
of independent challenge tuples `((γ, z₁), (z₂, z_J))` passing both checks is at most
`max(lt + R - 1, lt + lJ) / |E| ≤ (2 * lt + lJ + R - 1) / |E|` (proved in both cardinality and
`ℝ≥0∞` fraction form). -/
theorem mi_closed_loop_cross_segment_soundness_mathlib
    {lt lJ siteDim d R : ℕ} (S_v maxAbsWire maxAbsW maxAbsU shift : ℕ)
    (hd : d ≤ 2 ^ lJ)
    (V : Fin R → Fin siteDim → ℤ)
    (srcRow : Fin R)
    (mode : GateMode) (activeFn : ℕ → Bool)
    (alpha threshold : ℤ)
    (wire : Fin (2 ^ lt) → Fin siteDim → ℤ)
    (C_pub : Fin (2 ^ lt) → Fin R → ℤ)
    (u : Fin d → ℤ)
    (x_steered x_old s : Fin (2 ^ lt) → Fin d → ℤ)
    (hcap_tap : siteDim * S_v * maxAbsWire ≤ 2 ^ 48)
    (hV : ∀ m j, -(S_v : ℤ) ≤ V m j ∧ V m j ≤ (S_v : ℤ))
    (hw_wire : ∀ t j, -(maxAbsWire : ℤ) ≤ wire t j ∧ wire t j ≤ (maxAbsWire : ℤ))
    (hpub_tap : ∀ t m, -((siteDim * S_v * maxAbsWire : ℕ) : ℤ) ≤ C_pub t m ∧
      C_pub t m ≤ ((siteDim * S_v * maxAbsWire : ℕ) : ℤ))
    (halpha : -(maxAbsW : ℤ) ≤ alpha ∧ alpha ≤ (maxAbsW : ℤ))
    (hu : ∀ j, -(maxAbsU : ℤ) ≤ u j ∧ u j ≤ (maxAbsU : ℤ))
    (hcap_steer : maxAbsW * maxAbsU ≤ 2 ^ 28)
    (hx_steered : ∀ t j, -(steer5LimbBound : ℤ) ≤ x_steered t j ∧
      x_steered t j ≤ (steer5LimbBound : ℤ))
    (hx_old : ∀ t j, -(steer5LimbBound : ℤ) ≤ x_old t j ∧
      x_old t j ≤ (steer5LimbBound : ℤ))
    (hs : ∀ t j, -(steer5LimbBound : ℤ) ≤ s t j ∧
      s t j ≤ (steer5LimbBound : ℤ))
    (hattack :
      (∃ tStar mStar, C_pub tStar mStar ≠ tapTrueCoord V wire tStar mStar) ∨
      (let w_true : Fin (2 ^ lt) → ℤ := fun t =>
         evalGate mode (activeFn t.val) alpha threshold shift maxAbsW
           (fun t' => if h : t' < 2 ^ lt then tapTrueCoord V wire ⟨t', h⟩ srcRow else 0) t.val
       ∃ tStar jStar, x_steered tStar jStar ≠ x_old tStar jStar + s tStar jStar + w_true tStar * u jStar)) :
    let w_pub : Fin (2 ^ lt) → ℤ := fun t =>
      evalGate mode (activeFn t.val) alpha threshold shift maxAbsW
        (fun t' => if h : t' < 2 ^ lt then C_pub ⟨t', h⟩ srcRow else 0) t.val
    let badSet := Finset.univ.filter (fun p : (E × (Fin lt → E)) × ((Fin lt → E) × (Fin lJ → E)) =>
      tapLhs V wire p.1.1 p.1.2 = tapRhs C_pub p.1.1 p.1.2 ∧
      steerEval2D hd x_steered p.2.1 p.2.2 - steerEval2D hd x_old p.2.1 p.2.2 -
        steerRank1Eval hd w_pub u p.2.1 p.2.2 = steerEval2D hd s p.2.1 p.2.2)
    badSet.card ≤ max (lt + R - 1) (lt + lJ) * (Fintype.card E) ^ (2 * lt + lJ) ∧
    badSet.card ≤ (2 * lt + lJ + R - 1) * (Fintype.card E) ^ (2 * lt + lJ) ∧
    (badSet.card : ℝ≥0∞) /
      (Fintype.card ((E × (Fin lt → E)) × ((Fin lt → E) × (Fin lJ → E))) : ℝ≥0∞) ≤
      ((max (lt + R - 1) (lt + lJ) : ℕ) : ℝ≥0∞) / (Fintype.card E : ℝ≥0∞) ∧
    (badSet.card : ℝ≥0∞) /
      (Fintype.card ((E × (Fin lt → E)) × ((Fin lt → E) × (Fin lJ → E))) : ℝ≥0∞) ≤
      ((2 * lt + lJ + R - 1 : ℕ) : ℝ≥0∞) / (Fintype.card E : ℝ≥0∞) := by
  dsimp only
  haveI : Nonempty E := ⟨0⟩
  set w_pub : Fin (2 ^ lt) → ℤ := fun t =>
    evalGate mode (activeFn t.val) alpha threshold shift maxAbsW
      (fun t' => if h : t' < 2 ^ lt then C_pub ⟨t', h⟩ srcRow else 0) t.val
  set badSet : Finset ((E × (Fin lt → E)) × ((Fin lt → E) × (Fin lJ → E))) :=
    Finset.univ.filter (fun p =>
      tapLhs V wire p.1.1 p.1.2 = tapRhs C_pub p.1.1 p.1.2 ∧
      steerEval2D hd x_steered p.2.1 p.2.2 - steerEval2D hd x_old p.2.1 p.2.2 -
        steerRank1Eval hd w_pub u p.2.1 p.2.2 = steerEval2D hd s p.2.1 p.2.2)
  let S_tap := Finset.univ.filter (fun p₁ : E × (Fin lt → E) =>
    tapLhs V wire p₁.1 p₁.2 = tapRhs C_pub p₁.1 p₁.2)
  let S_steer := Finset.univ.filter (fun p₂ : (Fin lt → E) × (Fin lJ → E) =>
    steerEval2D hd x_steered p₂.1 p₂.2 - steerEval2D hd x_old p₂.1 p₂.2 -
      steerRank1Eval hd w_pub u p₂.1 p₂.2 = steerEval2D hd s p₂.1 p₂.2)
  have hprod : badSet.card = S_tap.card * S_steer.card := by
    have hset : badSet = S_tap ×ˢ S_steer := by
      ext ⟨p₁, p₂⟩
      simp [badSet, S_tap, S_steer]
    rw [hset, Finset.card_product]
  have hR_pos : 1 ≤ R := Nat.pos_of_ne_zero (by intro h0; subst h0; exact Fin.elim0 srcRow)
  have htight : badSet.card ≤ max (lt + R - 1) (lt + lJ) * (Fintype.card E) ^ (2 * lt + lJ) := by
    rw [hprod]
    by_cases htap_forge : ∃ tStar mStar, C_pub tStar mStar ≠ tapTrueCoord V wire tStar mStar
    · have htap := mi_tap_dense_soundness_mathlib S_v maxAbsWire V wire C_pub
        hcap_tap hV hw_wire hpub_tap htap_forge
      have hsteer_le : S_steer.card ≤ (Fintype.card E) ^ (lt + lJ) := by
        calc S_steer.card ≤ (Finset.univ : Finset ((Fin lt → E) × (Fin lJ → E))).card :=
              Finset.card_filter_le _ _
          _ = Fintype.card ((Fin lt → E) × (Fin lJ → E)) := Finset.card_univ
          _ = (Fintype.card E) ^ (lt + lJ) := card_steer_domain_abs (α := E) lt lJ
      calc S_tap.card * S_steer.card
          ≤ ((lt + R - 1) * (Fintype.card E) ^ lt) * (Fintype.card E) ^ (lt + lJ) :=
            Nat.mul_le_mul htap hsteer_le
        _ = (lt + R - 1) * (Fintype.card E) ^ (2 * lt + lJ) := by
            rw [mul_assoc, ← pow_add]
            congr 2; omega
        _ ≤ max (lt + R - 1) (lt + lJ) * (Fintype.card E) ^ (2 * lt + lJ) :=
            Nat.mul_le_mul_right _ (le_max_left _ _)
    · have hhonest : ∀ t m, C_pub t m = tapTrueCoord V wire t m := by
        intro t m
        by_contra hne
        exact htap_forge ⟨t, m, hne⟩
      have hsteer_forge :
          ∃ tStar jStar, x_steered tStar jStar - x_old tStar jStar - s tStar jStar ≠
            w_pub tStar * u jStar := by
        rcases hattack with h1 | ⟨tStar, jStar, hne⟩
        · exact absurd h1 htap_forge
        · refine ⟨tStar, jStar, ?_⟩
          have hw_eq : w_pub tStar =
              evalGate mode (activeFn tStar.val) alpha threshold shift maxAbsW
                (fun t' => if h : t' < 2 ^ lt then tapTrueCoord V wire ⟨t', h⟩ srcRow else 0)
                tStar.val := by
            apply evalGate_causal_prefix_local
            intro t' ht'
            have htlt : t' < 2 ^ lt := lt_of_le_of_lt ht' tStar.isLt
            simp [htlt, hhonest ⟨t', htlt⟩ srcRow]
          rw [hw_eq]
          dsimp only at hne
          omega
      have hprov_bd : ∀ t j, -(steerDiffBound : ℤ) ≤ x_steered t j - x_old t j - s t j ∧
          x_steered t j - x_old t j - s t j ≤ (steerDiffBound : ℤ) := by
        intro t j
        have h1 := hx_steered t j
        have h2 := hx_old t j
        have h3 := hs t j
        unfold steerDiffBound steer5LimbBound at *
        omega
      have htrue_bd : ∀ t j, -(steerDiffBound : ℤ) ≤ w_pub t * u j ∧
          w_pub t * u j ≤ (steerDiffBound : ℤ) := by
        intro t j
        have hwg : -(maxAbsW : ℤ) ≤ w_pub t ∧ w_pub t ≤ (maxAbsW : ℤ) :=
          evalGate_abs_le_local mode (activeFn t.val) alpha threshold shift maxAbsW
            (fun t' => if h : t' < 2 ^ lt then C_pub ⟨t', h⟩ srcRow else 0) t.val halpha
        have hmul := int_mul_abs_le_nat hwg (hu j)
        have hcap' : ((maxAbsW * maxAbsU : ℕ) : ℤ) ≤ (steerDiffBound : ℤ) := by
          unfold steerDiffBound
          exact_mod_cast le_trans hcap_steer (by omega)
        omega
      have hsteer_eq : S_steer =
          Finset.univ.filter (fun p₂ : (Fin lt → E) × (Fin lJ → E) =>
            steerEval2D hd (fun t j => x_steered t j - x_old t j - s t j) p₂.1 p₂.2 =
            steerEval2D hd (fun t j => w_pub t * u j) p₂.1 p₂.2) := by
        ext p₂
        simp only [S_steer, Finset.mem_filter, Finset.mem_univ, true_and,
          steerEval2D_sub, steerRank1Eval_eq_eval2D]
        constructor <;> intro h
        · rw [sub_eq_iff_eq_add] at h ⊢
          rw [h]
          ring
        · rw [sub_eq_iff_eq_add] at h ⊢
          rw [h]
          ring
      have hsteer_snd : S_steer.card ≤ (lt + lJ) * (Fintype.card E) ^ (lt + lJ - 1) := by
        rw [hsteer_eq]
        exact mi_steer_residual_soundness_mathlib hd
          (fun t j => x_steered t j - x_old t j - s t j)
          (fun t j => w_pub t * u j) hprov_bd htrue_bd hsteer_forge
      have htap_le : S_tap.card ≤ (Fintype.card E) ^ (lt + 1) := by
        calc S_tap.card ≤ (Finset.univ : Finset (E × (Fin lt → E))).card :=
              Finset.card_filter_le _ _
          _ = Fintype.card (E × (Fin lt → E)) := Finset.card_univ
          _ = (Fintype.card E) ^ (lt + 1) := card_tap_domain_abs (α := E) lt
      calc S_tap.card * S_steer.card
          ≤ (Fintype.card E) ^ (lt + 1) * ((lt + lJ) * (Fintype.card E) ^ (lt + lJ - 1)) :=
            Nat.mul_le_mul htap_le hsteer_snd
        _ = (lt + lJ) * (Fintype.card E) ^ (2 * lt + lJ) :=
            cross_pow_combine_abs (Fintype.card E) lt lJ
        _ ≤ max (lt + R - 1) (lt + lJ) * (Fintype.card E) ^ (2 * lt + lJ) :=
            Nat.mul_le_mul_right _ (le_max_right _ _)
  have hmax_le : max (lt + R - 1) (lt + lJ) ≤ 2 * lt + lJ + R - 1 := by omega
  have hunion : badSet.card ≤ (2 * lt + lJ + R - 1) * (Fintype.card E) ^ (2 * lt + lJ) :=
    le_trans htight (Nat.mul_le_mul_right _ hmax_le)
  have hdom : Fintype.card ((E × (Fin lt → E)) × ((Fin lt → E) × (Fin lJ → E))) =
      Fintype.card E * (Fintype.card E) ^ (2 * lt + lJ) :=
    card_cross_domain_abs (α := E) lt lJ
  have hcard_pos : 0 < Fintype.card E := by
    rw [card_E_eq]
    exact pow_pos (by unfold Code.pGold; omega) 3
  refine ⟨htight, hunion, ?_, ?_⟩
  · rw [hdom]
    exact cross_frac_le_abs hcard_pos htight
  · rw [hdom]
    exact cross_frac_le_abs hcard_pos hunion

/-- **Headline Theorem 5 (`snarklens_upstream_and_mi_bounds_mathlib`):**
Pairs unmodified upstream FlashProve base-inference soundness with SNARKLens's tight `M`-request
batch soundness and concrete `R16b`-packed MI-layer algebraic soundness bounds, using explicit
numeric literals:
1. Unmodified upstream FlashProve single-proof soundness (`VerifierAndGoals.AtTheName.sound_of_verify_at`),
2. Tight `M`-request batch soundness with explicit verifier query allowance `1,623,938,924 ≈ 2^{30.60}`
   (no factor-`M` loss, closing FlashProve `GAPS.md` §70(c)),
3. Tight `M`-request session-augmented binding across `M` proofs under one Model Anchor,
4. Concrete `R16b`-packed `MI_TAP + MI_STEER` algebraic error bounds (accounting for the packed
   `R16b` column axis `lJ_R16b` plus `ll = 2` layer-group bits inside each 4-layer segment `G_g`):
   - Llama-3-8B eval (`K_tap = 6, K_steer = 4, lt = 8, R = 130, lJ_R16b = 15, ll = 2`):
     `6 * 137 + 4 * 25 = 922`, `922 / |E| < 2^{-182}`,
   - Llama-3-8B (`K_tap = 4, K_steer = 4, lt = 8, R = 130, lJ_R16b = 15, ll = 2`):
     `4 * 137 + 4 * 25 = 648`, `648 / |E| < 2^{-182}`,
   - 70B-class 256-slot saturation (`K_tap = 256, K_steer = 256, lt = 12, R = 1024, lJ_R16b = 18, ll = 2`):
     `256 * 1035 + 256 * 32 = 273,152`, `273,152 / |E| < 2^{-173}`.

*Explicit Scope & Honesty Note*:
`VerifierAndGoals.theDescription` is the **unmodified upstream ZK FlashProve verifier** (checking
base inference, NOT `MI_TAP`/`MI_STEER` or `non_zk 1` anchor-only mode). This theorem **pairs**
upstream FlashProve's zero-extra-hypothesis soundness and our tight batch-`M` theorem with our
standalone MI-layer algebraic error bounds; it does **not** formally couple `MI_TAP`/`MI_STEER`
into `systemOfRecord` (for the parametric joint-experiment coupling interface targeting a future
lifted extended verifier, see `SNARKLensBridge.Link.sound_of_verify_snarklens_coupled`). -/
theorem snarklens_upstream_and_mi_bounds_mathlib
    (Z : VerifierAndGoals.PublicFiles) (pp : Inst.Model.ScalesAndPolicy)
    (scope : InScope Z = true) (read : readFiles Z = .ok pp)
    (exact : pp.pol = Inst.Model.AcceptancePolicy.exact) :
    -- (1) Upstream FlashProve single-proof soundness
    VerifiableInference.Sound
      (systemOfRecord (atSecondHashFunction theDescription) Z (settingsOfRead pp))
      (fun t => VerifierAndGoals.soundnessErrorInQueries t 1) ∧
    -- (2) Tight M-request batch soundness (explicit qVer = 1,623,938,924; closing GAPS.md §70(c))
    VerifiableInference.SoundManyProofs
      (systemOfRecord (atSecondHashFunction theDescription) Z (settingsOfRead pp))
      (fun queries M => VerifierAndGoals.soundnessErrorInQueries (queries + M * 1623938924) 1) ∧
    -- (3) Tight M-request session-augmented binding
    ZKCP.HasSessionAugmentedBinding
      (systemOfRecord (atSecondHashFunction theDescription) Z (settingsOfRead pp)).uploadRelation
      (systemOfRecord (atSecondHashFunction theDescription) Z (settingsOfRead pp)).uploadArgument
      (fun tC tP M => VerifierAndGoals.soundnessErrorInQueries (tC + (tP + M * 1623938924)) 1) ∧
    -- (4) Concrete Llama-3-8B eval R16b-packed MI error (K_tap=6, K_steer=4, lt=8, R=130, lJ=15, ll=2: 922/|E|) < 2^{-182}
    ((6 * (8 + 130 - 1) + 4 * (8 + 15 + 2) : ℕ) : ℝ≥0∞) / (Fintype.card E : ℝ≥0∞) <
      ((2 ^ 182 : ℕ) : ℝ≥0∞)⁻¹ ∧
    -- (5) Concrete Llama-3-8B R16b-packed MI error (K_tap=4, K_steer=4, lt=8, R=130, lJ=15, ll=2: 648/|E|) < 2^{-182}
    ((4 * (8 + 130 - 1) + 4 * (8 + 15 + 2) : ℕ) : ℝ≥0∞) / (Fintype.card E : ℝ≥0∞) <
      ((2 ^ 182 : ℕ) : ℝ≥0∞)⁻¹ ∧
    -- (6) Concrete 70B-class 256-slot R16b-packed MI error (K_tap=256, K_steer=256, lt=12, R=1024, lJ=18, ll=2: 273152/|E|) < 2^{-173}
    ((256 * (12 + 1024 - 1) + 256 * (12 + 18 + 2) : ℕ) : ℝ≥0∞) / (Fintype.card E : ℝ≥0∞) <
      ((2 ^ 173 : ℕ) : ℝ≥0∞)⁻¹ := by
  have hcard : Fintype.card E = goldilocksExtSize := by
    rw [card_E_eq, goldilocksExtSize, goldilocks_p_eq_pGold]
  have hq : qVerInScope = 1623938924 := rfl
  refine ⟨VerifierAndGoals.AtTheName.sound_of_verify_at Z pp scope read exact,
    by simpa only [hq] using soundManyProofs_tight_inScope_of_verify_at Z pp scope read exact,
    by simpa only [hq] using sessionAugmented_tight_inScope_of_verify_at Z pp scope read exact,
    ?_, ?_, ?_⟩
  · rw [hcard]
    apply div_goldilocksExtSize_lt_inv_pow2
    unfold goldilocksExtSize SNARKLens.GOLDILOCKS_P
    decide
  · rw [hcard]
    apply div_goldilocksExtSize_lt_inv_pow2
    unfold goldilocksExtSize SNARKLens.GOLDILOCKS_P
    decide
  · rw [hcard]
    apply div_goldilocksExtSize_lt_inv_pow2
    unfold goldilocksExtSize SNARKLens.GOLDILOCKS_P
    decide

end SNARKLensBridge.MathlibMain
