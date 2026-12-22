# `SNARKLensBridge`

Lean 4 `v4.29.1` bridge connecting FlashProve's upstream Mathlib soundness proof in `../FlashProve/lean` with SNARKLens's pure-Lean core in `../lean`.

## Human Review Entry Point: `SNARKLensBridge/MathlibMain.lean`

Start at [`SNARKLensBridge/MathlibMain.lean`](SNARKLensBridge/MathlibMain.lean) to audit what SNARKLens formally proves without reading the pure-Lean core. Every public definition and theorem uses strictly standard Mathlib types, explicit numeric literals, and unmodified upstream FlashProve definitions, with zero custom `SNARKLens` symbols in public statements:

1. `mi_tap_readout_injective_mathlib` & `mi_tap_readout_injective_b62_mathlib`: exact `ℤ ↪ ZMod Code.pGold` readout injectivity for bounded integer readouts up to `2^62`, covering `MI_TAP_MAX_BMAX = 2^48`.
2. `mi_tap_dense_soundness_mathlib`: dense `MI_TAP` Schwartz-Zippel bound `<= (lt + R - 1) * |E|^lt` over `Cb.Gl.E`.
3. `mi_tap_sparse_soundness_mathlib`: sparse neuron-selector `MI_TAP` bound `<= (lt + R - 1) * |E|^lt` over `Cb.Gl.E`.
4. `mi_steer_residual_soundness_mathlib` & `steerRank1Eval_eq_eval2D`: dense `MI_STEER` 2D residual bound `<= (lt + lJ) * |E|^(lt + lJ - 1)` and rank-1 factorization identity.
5. `mi_steer_sparse_residual_soundness_mathlib` & `steerRank1SparseEval_eq_eval2D`: sparse `MI_STEER` 2D residual bound and sparse rank-1 factorization identity.
6. `mi_steer_causal_acyclic_mathlib`: strict stage-order causality matching `plan_rounds.h` and global acyclicity over causal tap-to-steer hooks.
7. `mi_closed_loop_shared_zt_soundness_mathlib`: same-group shared-`z_t` closed-loop soundness bound.
8. `mi_closed_loop_cross_segment_soundness_mathlib`: cross-segment closed-loop soundness bound over independent segment challenges.
9. `snarklens_upstream_and_mi_bounds_mathlib`: pairs unmodified upstream FlashProve single-proof soundness, tight `M`-request batch soundness closing `GAPS.md` §70c with `qVer = 1,623,938,924`, and concrete MI-layer bounds `< 2^-182` on Llama-3-8B and `< 2^-173` at 70B 256-slot saturation.

Lean's kernel checks the field isomorphism linking the pure-Lean proofs into these Mathlib statements.

## Module Map

12 library modules plus `AxiomAudit.lean`, covering 298 audited public theorems:

1. **Mathlib entry point:** `SNARKLensBridge/MathlibMain.lean`, 13 public theorems.
2. **Non-ZK policy & anchor-only soundness:** `SNARKLensBridge/NonZk/{Params,ZeroSaltCoding,ZeroBlindingRS,AnchorOnlySound}.lean`, plus the negative privacy theorem `nonzk_not_index_private`.
3. **$M$-request batching:** `SNARKLensBridge/Batch/{VerifierQueryBound,BatchMSound}.lean`, closing `FlashProve/lean/GAPS.md` §70c with zero factor `M` penalty.
4. **Upstream linkage:** `SNARKLensBridge/Link/{FieldIso,TranscriptBinding,LimbRanges,GGroupWire,SoundSNARKLens}.lean`.
5. **Axiom audit:** `SNARKLensBridge/AxiomAudit.lean`. All 298 public theorems depend strictly on `propext`, `Classical.choice`, and `Quot.sound` with zero `sorry`, zero custom axioms, and zero `native_decide`.

## Building & Checking

```bash
cd lean_bridge
lake exe cache get
lake build SNARKLensBridge
lake env leanchecker SNARKLensBridge
```

Run the 845-case Lean-vs-C++ differential suite against `FlashProve/prover/mi/plan_rounds.h`:

```bash
python3 ../lean/diff_check/run_diff_check.py
```

### ARM64 First-Time Build Note

`lakefile.toml` passes `moreLeanArgs = ["--tstack=131072"]` for `SNARKLensBridge`. Lake does not forward downstream `moreLeanArgs` to `../FlashProve/lean`, so building `OnBytes.TypedOracleCompiler.Slice.EntryRunAny` from scratch on Linux `aarch64` requires prebuilding `../FlashProve/lean` with `--tstack=131072`. Once `../FlashProve/lean/.lake/build/` is populated, `lake build SNARKLensBridge` succeeds directly.
