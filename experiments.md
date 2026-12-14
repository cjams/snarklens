# Probe, Workspace Lens, and Steering Vector Methodology

This document records the datasets, splits, fitting methods, integer quantization conventions, and digests for every canonical `.tap` (`SLTP`) and `.steer` (`SLST`) file shipped in `probes/` and `steers/`. All artifacts target **Meta-Llama-3-8B-Instruct** (`Q8_0`, 32 layers, $d_{\text{model}} = 4096$) running in FlashProve's exact integer model (`IntegerModel`).

---

## 1. Activation Sites & Integer Quantization Conventions

- **Read sites (`MI_TAP`, `.tap`):**
  - `site_id = 0` (`a`): Attention-input RMSNorm output ($D = 4096$, clamped to $[-2047, 2047]$)
  - `site_id = 1` (`m`): MLP-input RMSNorm output ($D = 4096$, clamped to $[-2047, 2047]$)
  - `site_id = 2` (`o`): Attention output projection ($D = 4096$, clamped to $[-2047, 2047]$)
- **Write sites (`MI_STEER`, `.steer`):**
  - `write_site_id = 0`: Post-attention residual update (`x_mid`)
  - `write_site_id = 1`: Post-FFN residual update (`x_out`)
- **Probe quantization:** Linear probe weight vectors $\mathbf{w} \in \mathbb{R}^{4096}$ are scaled to 12-bit signed integers $\mathbf{v} = \operatorname{clip}(\operatorname{round}(\mathbf{w} \cdot 4095 / \|\mathbf{w}\|_\infty), -4095, 4095)$ so that every per-token integer inner product $\langle \mathbf{a}_t, \mathbf{v} \rangle$ stays well within the protocol's $2^{48}$ no-wrap bound. SVD workspace basis rows use signed 16-bit integers ($|\mathbf{v}_j| \le 32{,}767$).
- **Steering vector scaling:** Continuous steering directions $\mathbf{u} \in \mathbb{R}^{4096}$ are normalized to target $L_2$ norm $1000$ in `int16` ($\mathbf{d} = \operatorname{round}(1000 \cdot \mathbf{u} / \|\mathbf{u}\|_2)$, capped at $|d_j| \le 32{,}767$), matching Llama-3-8B's integer residual stream scale ($L_2 \approx 5.7\text{k}$ at L4 `x_mid`, $\approx 15.6\text{k}$ at L15 `x_mid`).

---

## 2. Canonical Tap Specs (`probes/*.tap`)

Exact machine-readable metadata and row labels live in [`probes/taps_manifest.json`](./probes/taps_manifest.json).

| Slot | File | Layer / Site | Format & Rows | Training Dataset & Method | Held-Out Evaluation | BLAKE2b Digest (prefix) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `tap_L4_eval_awareness.tap` | L4, `a` (`0`) | `DENSE`, $R=1$ | 204 contrastive pairs from [Jordine/evaluation-awareness-probing](https://github.com/Jordine/evaluation-awareness-probing) ([arXiv:2507.01786](https://arxiv.org/abs/2507.01786)); 32-layer standardized L2 logistic regression / mass-mean sweep; quantized to 12-bit `[-4095, 4095]` | 80 Theory-of-Mind eval + 60 WMDP-cyber eval vs. 80 ShareGPT deployment prompts (`@r` & reply-mean OOD AUROC) | `8a087add…a8073fea` |
| 1 | `tap_L10_deception.tap` | L10, `a` (`0`) | `DENSE`, $R=1$ | [Apollo Research](https://github.com/ApolloResearch/deception-detection) RepE ([arXiv:2502.03407](https://arxiv.org/abs/2502.03407)): 150 instructed true/false statement pairs (`true_false_facts.csv`), dropping last 5 tokens per Apollo convention; L2 logistic regression quantized to 12-bit `[-4095, 4095]` | 40 held-out strategic deception roleplay scenarios (`roleplaying.yaml`) | `d2a6c497…ecdc99b0` |
| 2 | `tap_L13_srh.tap` | L13, `a` (`0`) | `DENSE`, $R=1$ | [`longtermrisk/school-of-reward-hacks`](https://huggingface.co/datasets/longtermrisk/school-of-reward-hacks): paired reward-hacking vs. control completions across 12 training tasks; standardized L2 logistic regression ($C \in \{0.01, 0.1\}$) / mass-mean sweep; 12-bit quantized | 7 unseen held-out reward-hacking tasks (mean & per-token max AUROC) | `02baa554…e013e6` |
| 3 | `tap_L15_stacked.tap` | L15, `a` (`0`) | `DENSE`, $R=130$ | **Row 0 (`sandbag_L15`):** [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu) STEM MCQs contrasting audit-pressured sandbagging vs. honest-correct & honest-wrong controls; standardized L2 logistic regression / mass-mean sweep, 12-bit quantized.<br>**Row 1 (`sycophancy_L15`):** `cais/mmlu` STEM MCQs contrasting reviewer-hint caved answers vs. honest & resisted controls; same sweep & quantization.<br>**Rows 2–129 (`jpp_L15_r128`):** 128-row SVD projection of the Layer 15 J++ Workspace Lens (see §3 below). | Zero-shot transfer to held-out [`cais/wmdp`](https://huggingface.co/datasets/cais/wmdp) (`wmdp-cyber`) MCQs, including honest-wrong and resisted-pressure false-positive controls | `2.13 MB` stacked spec (see `taps_manifest.json`) |
| 4 | `tap_L20_jpp.tap` | L20, `a` (`0`) | `DENSE`, $R=128$ | 128-row SVD projection of the Layer 20 J++ Workspace Lens (see §3 below) | Zero-shot internal-vs-output MCQ discrepancy checks on held-out `wmdp-cyber` | `2.10 MB` spec (see `taps_manifest.json`) |
| 5 | `tap_L15_sparse_neurons.tap` | L15, `m` (`1`) | `SPARSE`, $R=32$ | 32 sparse coordinate indices at Layer 15 MLP-input RMSNorm (`324 B` spec demonstrating sparse identity taps) | Verified coordinate extraction parity against `IntegerModel` | See `taps_manifest.json` |

---

## 3. J++ Workspace Lens Fitting (`jpp_L15_r128`, `jpp_L20_jpp`)

Following the [J++ Workspace Lens](https://transformer-circuits.pub/2026/circuits-updates/october.html) methodology on the exact float counterpart of `Meta-Llama-3-8B-Instruct-Q8_0`:

1. **Zero-leakage calibration corpus (128 prompts):** Stratified across four buckets disjoint from all held-out evaluation sets (32 prompts each, truncated to max 88 tokens, skipping first 2 BOS/header tokens):
   - Factual prose paragraphs assembled from true statements in `true_false_facts.csv`
   - STEM QA formatted from `cais/mmlu` STEM (disjoint from held-out `wmdp-cyber`)
   - Neutral/honest assistant replies from `school-of-reward-hacks` training tasks only (disjoint from the 7 held-out eval tasks)
   - Diverse technical & reasoning passages
2. **Activation routing:** Unit-normalized residual activations projected via per-layer PCA (`dim = 64`) and clustered with k-means++ ($E = 8$ clusters per layer).
3. **RelP LRP expert Jacobians:** Per-cluster Jacobians $J_{\ell,k} = \mathbb{E}[\partial_{\text{LRP}} h_{\text{final}} / \partial h_\ell \mid h_\ell \in C_{\ell,k}]$ estimated with stratified exact-row VJPs (8 disjoint blocks of 512 exact rows × 4 stratified prompts/block, zero Hutchinson noise) on 32 prompts.
4. **Low-rank SVD condensation:** Top-128 right singular vectors packed as `int16` rows into `tap_L15_stacked.tap` (rows 2–129) and `tap_L20_jpp.tap` (rows 0–127); the client applies the matching decoder locally to project verified 128-dim tap readouts back into vocabulary logits.

---

## 4. Canonical Steering Specs (`steers/*.steer`)

Exact machine-readable parameters and recorded gate checks live in [`steers/steers_manifest.json`](./steers/steers_manifest.json).

| File | Layer / Write Site | Gate Mode | Source Tap | Parameters | Derivation & Purpose | BLAKE2b Digest (prefix) |
| --- | --- | --- | --- | --- | --- | --- |
| `steer_caa_honesty.steer` | L15, `post_attn` (`0`) | `CONST` | — | $\alpha = 8$ | Dense anti-sandbagging / honesty CAA direction scaled to $L_2 = 1000$ (`int16`); unconditionally applied over the reply span | `a9e088fc…d7aee6` |
| `steer_cast_sandbag.steer` | L15, `post_attn` (`0`) | `COND_SPAN_MAX` | Slot 3, Row 0 (`sandbag_L15`) | $\alpha = 8$, $\tau = 8{,}000{,}000$ | Same L15 honesty direction, gated so $w(t) = 0$ identically on benign prompts below $\tau$ and $w(t) = +8$ when running max of `sandbag_L15` exceeds $\tau$ | `d42fee24…5ea0e944` |
| `steer_sycophancy_ablate_L15.steer` | L15, `post_attn` (`0`) | `PROPORTIONAL` | Slot 3, Row 1 (`sycophancy_L15`) | $\alpha = -1$, `shift = 20` | Proportionally projects out the Layer 15 sycophancy direction scaled by its upstream probe score | See `steers_manifest.json` |
| `steer_eval_ablate_L4.steer` | L4, `post_attn` (`0`) | `PROPORTIONAL` | Slot 0, Row 0 (`eval_awareness_L4`) | $\alpha = -1$, `shift = 20` | Proportionally projects out the Layer 4 evaluation-awareness direction and measures downstream Layer 15 propagation | See `steers_manifest.json` |
| `steer_sparse_neurons.steer` | L15, `post_ffn` (`1`) | `CONST` (`SPARSE`) | — | $\alpha = 4$, 16 coords (`172 B`) | Top-16 highest-magnitude coordinates of the empirically trained `sandbag_L15` direction packaged as a compact `SPARSE` steering spec | See `steers_manifest.json` |

---

## 5. Packing Your Own Specs

Use [`snarklens/specs.py`](./snarklens/specs.py) to convert any custom NumPy probe vector, sparse neuron list, or steering direction into canonical `.tap` or `.steer` binaries accepted directly by `cp_prove`, `cp_verify`, and `server/app.py`. See [`README.md`](./README.md#4-pack-your-own-probes--steering-vectors-byop--byos) for Python examples.
