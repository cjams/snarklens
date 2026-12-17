# `SNARKLensBridge` (`lean_bridge/`)

Formal Lean 4 (`v4.29.1`) bridge connecting FlashProve's upstream Mathlib-based soundness mechanization (`../FlashProve/lean`, package `verifiableInference`) with SNARKLens's pure-Lean core (`../lean`, package `snarklens`).

## Start Here for Human Review: `SNARKLensBridge/MathlibMain.lean`

If you want to audit what SNARKLens formally proves **without** reviewing ~110 KB of custom pure-Lean field/polynomial code, start at [`SNARKLensBridge/MathlibMain.lean`](SNARKLensBridge/MathlibMain.lean). Every public definition and theorem statement in `MathlibMain.lean` uses **strictly standard Mathlib types** (`ZMod Code.pGold`, `Cb.Gl.E`, `∑`, `∏`, `Finset.univ.filter`, `Finset.card`, `Fintype.card`, `ℝ≥0∞`), explicit numeric literals, and unmodified upstream FlashProve definitions (`VerifierAndGoals.AtTheName.sound_of_verify_at`, `VerifiableInference.Sound`, `VerifiableInference.SoundManyProofs`, `ZKCP.HasSessionAugmentedBinding`), with **zero** custom `SNARKLens` symbols in any public statement:

1. `mi_tap_readout_injective_mathlib` & `mi_tap_readout_injective_b62_mathlib` — Exact `ℤ ↪ ZMod Code.pGold` readout injectivity for bounded integer readouts (instantiated at `B = 2^62`, covering `MI_TAP_MAX_BMAX = 2^48`).
2. `mi_tap_dense_soundness_mathlib` — Dense `MI_TAP` Schwartz–Zippel bound `≤ (lt + R - 1) · |E|^lt` over `Cb.Gl.E`.
3. `mi_tap_sparse_soundness_mathlib` — Sparse neuron-selector `MI_TAP` bound `≤ (lt + R - 1) · |E|^lt` over `Cb.Gl.E`.
4. `mi_steer_residual_soundness_mathlib` & `steerRank1Eval_eq_eval2D` — Dense `MI_STEER` 2D residual bound `≤ (lt + lJ) · |E|^(lt + lJ - 1)` (covering all signed 5-limb bytes up to `551,911,719,040`) and rank-1 factorization identity.
5. `mi_steer_sparse_residual_soundness_mathlib` & `steerRank1SparseEval_eq_eval2D` — Sparse `MI_STEER` 2D residual bound `≤ (lt + lJ) · |E|^(lt + lJ - 1)` and sparse rank-1 factorization identity.
6. `mi_steer_causal_acyclic_mathlib` — Strict stage-order causality (`isCausalStage`, matching `plan_rounds.h:1990`) and global no-cycle theorem over any sequence of causal tap-to-steer hooks.
7. `mi_closed_loop_shared_zt_soundness_mathlib` — Same-group shared-`z_t` closed-loop (dense `MI_TAP` + deterministic `evalGate` + dense `MI_STEER`) bound `≤ max(lt + R - 1, lt + lJ) · |E|^(lt + lJ)`.
8. `mi_closed_loop_cross_segment_soundness_mathlib` — Cross-segment closed-loop bound `≤ max(lt + R - 1, lt + lJ) / |E| ≤ (2·lt + lJ + R - 1) / |E|` over independent segment challenges `((γ, z₁), (z₂, z_J))`.
9. `snarklens_upstream_and_mi_bounds_mathlib` — Pairs unmodified upstream FlashProve single-proof soundness, tight `M`-request batch soundness (`qVer = 1,623,938,924`, closing `GAPS.md` §70(c)), and concrete `R16b`-degree MI-layer bounds: `< 2^{-182}` (Llama-3-8B eval `K_tap=6, K_steer=4, lJ=15, ll=2`, numerator `922`), `< 2^{-182}` (`K_tap=4, K_steer=4`, numerator `648`), and `< 2^{-173}` (70B-class 256-slot saturation `lJ=18, ll=2`, numerator `273,152`).

Lean's kernel mechanically verifies the isomorphism proofs (`SNARKLens.GoldilocksE ≃ Cb.Gl.E`) linking the pure-Lean proofs into those Mathlib statements.

## Module Map (12 Library Modules + `AxiomAudit.lean`, 298 Audited Public Theorems)

1. **Human-Auditable Mathlib Entry Point**: `SNARKLensBridge/MathlibMain.lean` (13 public theorems).
2. **Non-ZK (`non_zk 1`) Policy, Zero-Salt Coding, Zero-Blinding RS, & 2-Stage Anchor-Only Soundness**: `SNARKLensBridge/NonZk/{Params,ZeroSaltCoding,ZeroBlindingRS,AnchorOnlySound}.lean`, plus the adversarial negative theorem `nonzk_not_index_private` (`¬ ZKCP.HasIndexPrivacy`).
3. **Closure of Upstream `FlashProve/lean/GAPS.md` §70(c) (`M`-Request Batching)**: `SNARKLensBridge/Batch/{VerifierQueryBound,BatchMSound}.lean` (`qVerInScope = 1,623,938,924 ≈ 2^{30.60}`, zero factor-`M` penalty).
4. **Mechanical Linkage to Upstream FlashProve Types**: `SNARKLensBridge/Link/{FieldIso,TranscriptBinding,LimbRanges,GGroupWire,SoundSNARKLens}.lean` (bijections `Goldilocks{F,E} ≃ OnBytes.{F,E} ≃ Cb.Gl.{F,E}`, BLAKE2b `Domain::STATEMENT` disjointness, 2-limb/5-limb range wiring, benign CAST identity, `LimbInt8` serving parity, and coupled joint-experiment soundness).
5. **100% Public-Theorem Axiom Audit & Non-Vacuity Witnesses**: `SNARKLensBridge/AxiomAudit.lean` — all **298 public theorems** depend strictly on `[propext, Classical.choice, Quot.sound]` (0 `sorry`, 0 custom axioms, 0 `native_decide`).

## Building & Checking

```bash
cd lean_bridge
lake exe cache get          # fetch prebuilt Mathlib .oleans
lake build SNARKLensBridge  # 0 errors, 0 warnings
lake env leanchecker SNARKLensBridge
```

To also run the executable differential check comparing SNARKLens's Lean 4 verifier specs (`tapCheckBounds`, `tapCheckSparseIndices`, `tapCheckCoordsRange`, `tapFoldWeightsDense`, `tapFoldWeightsSparse`, `tapEvalRhs`, `isCausal`, `steerCheckSpec`, `steerEvalGates`, `steerEvalDelta`) bit-for-bit against the compiled C++ verifier header `FlashProve/prover/mi/plan_rounds.h` (845 checks across all 25 shipped `.tap`/`.steer` binaries, real binary `SLTP`/`SLST`/`SLTC` parsers, 32-case + 36-case heterogeneous tap-slot causality, `INT64_MIN` and empty-span edge cases, 591 gate traces, and 72 single-slot + 19 multi-slot `mi_steer_eval_site_delta_E` 192-bit Goldilocks `E` algebraic evaluations; zero `-Wall -Wextra` warnings):

```bash
python3 ../lean/diff_check/run_diff_check.py
```

### ARM64 (`aarch64`) First-Time Upstream Dependency Build Note

`lakefile.toml` passes `moreLeanArgs = ["--tstack=131072"]` for `SNARKLensBridge`. Because Lake does not forward downstream `moreLeanArgs` when compiling upstream `../FlashProve/lean`, building `OnBytes.TypedOracleCompiler.Slice.EntryRunAny` from scratch on Linux `aarch64` (8 MiB default pthread stack) requires prebuilding `../FlashProve/lean` with `--tstack=131072` (via a local `lean` wrapper). Once `../FlashProve/lean/.lake/build/` is populated, `lake build SNARKLensBridge` succeeds directly.
