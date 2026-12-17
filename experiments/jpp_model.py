#!/usr/bin/env python3
"""Exact PyTorch float counterpart of FlashProve's IntegerModel (Meta-Llama-3-8B-Instruct Q8_0)
with reversible RelP / J++ Lens LRP forward-graph surgery.

Matches FlashProve's exact integer model bit-for-bit up to integer rounding/clamping:
every weight matrix, gain-free RMSNorm scaling, interleaved RoPE theta, and lm_head
is loaded directly from FlashProve's `BlockWeights` and `Parameters`.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    CONFIG_DIR,
    GGUF_FILENAME,
    WEIGHTS_DIR,
    add_integer_model_to_path,
    load_tokenizer,
)

add_integer_model_to_path()
from integer_model import IntegerModel, Parameters
from integer_model.block_weights import BlockWeights

DEFAULT_POLICY = CONFIG_DIR / "policy.txt"
DEFAULT_WEIGHTS_DIR = WEIGHTS_DIR
DEFAULT_GGUF = GGUF_FILENAME


def load_integer_model(
    policy_path: Path = DEFAULT_POLICY,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
    gguf_name: str = DEFAULT_GGUF,
    device: str = "cuda",
) -> tuple[Parameters, BlockWeights, IntegerModel]:
    p = Parameters.read(policy_path)
    w = BlockWeights(
        p,
        device,
        weights_dir,
        blocks="gguf",
        setup_folder=(weights_dir if (weights_dir / "fold.txt").exists() else CONFIG_DIR.parent / "anchor"),
        shards=[gguf_name],
        check_free_memory=False,
    )
    return p, w, IntegerModel(p, w, device)


def rms_norm_lrp(
    x: torch.Tensor,
    gain: float,
    eps: float,
    lrp: bool,
) -> torch.Tensor:
    """Gain-free RMSNorm matching IntegerModel._norm, with optional RelP LN-rule."""
    orig_dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(var + eps)
    if lrp:
        inv_rms = inv_rms.detach()
    return (xf * inv_rms * gain).to(orig_dtype)


def apply_interleaved_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Interleaved RoPE matching IntegerModel._rotary: pairs (2i, 2i+1).

    x: [B, S, n_heads, dh]
    cos, sin: [1, S, 1, dh//2]
    """
    orig_dtype = x.dtype
    xf = x.float().view(*x.shape[:-1], -1, 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    out = torch.stack((cos * x0 - sin * x1, sin * x0 + cos * x1), dim=-1)
    return out.view_as(x).to(orig_dtype)


class Llama3FloatBlock(nn.Module):
    def __init__(
        self,
        d: int,
        n_h: int,
        n_g: int,
        dh: int,
        f: int,
        gain1: float,
        gain2: float,
        eps1: float,
        eps2: float,
        use_rope: bool,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.d = d
        self.n_h = n_h
        self.n_g = n_g
        self.dh = dh
        self.n_rep = n_h // n_g
        self.gain1 = gain1
        self.gain2 = gain2
        self.eps1 = eps1
        self.eps2 = eps2
        self.use_rope = use_rope

        self.q_proj = nn.Linear(d, n_h * dh, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(d, n_g * dh, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(d, n_g * dh, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(n_h * dh, d, bias=False, dtype=dtype)

        self.gate_proj = nn.Linear(d, f, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(d, f, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(f, d, bias=False, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        lrp: bool = False,
    ) -> torch.Tensor:
        B, S, _ = x.shape

        # 1. Input RMSNorm -> Attention
        a = rms_norm_lrp(x, self.gain1, self.eps1, lrp=lrp)
        q = self.q_proj(a).view(B, S, self.n_h, self.dh)
        k = self.k_proj(a).view(B, S, self.n_g, self.dh)
        v = self.v_proj(a).view(B, S, self.n_g, self.dh)

        if self.use_rope:
            q = apply_interleaved_rope(q, cos, sin)
            k = apply_interleaved_rope(k, cos, sin)

        # [B, n_h, S, dh]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # Stock gradients through attention softmax (matching jpp_lens rlens preset)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, self.n_h * self.dh)
        x = x + self.o_proj(attn_out)

        # 2. Post-attention RMSNorm -> SwiGLU MLP
        m = rms_norm_lrp(x, self.gain2, self.eps2, lrp=lrp)
        g = self.gate_proj(m)
        u = self.up_proj(m)
        if lrp:
            # RelP Identity-rule on SiLU: z * sigmoid(z).detach()
            act_g = g * torch.sigmoid(g).detach()
            # RelP Half-rule on gated-MLP product: 0.5*p + 0.5*p.detach()
            prod = act_g * u
            prod = 0.5 * prod + 0.5 * prod.detach()
        else:
            prod = F.silu(g) * u
        x = x + self.down_proj(prod)
        return x


class Llama3FloatLRP(nn.Module):
    """Exact float counterpart of FlashProve's IntegerModel with RelP LRP support."""

    def __init__(self, p: Parameters, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.p = p
        self.d_model = p.d
        self.n_layers = p.L
        self.vocab_size = p.V
        self.dtype = dtype

        self.embed_tokens = nn.Embedding(p.V, p.d, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                Llama3FloatBlock(
                    d=p.d,
                    n_h=p.n_h,
                    n_g=p.n_g,
                    dh=p.dh,
                    f=p.f,
                    gain1=2.0 ** (k.M1 - k.K1) / math.sqrt(p.d),
                    gain2=2.0 ** (k.M2 - k.K2) / math.sqrt(p.d),
                    eps1=p.eps1 / p.d,
                    eps2=p.eps2 / p.d,
                    use_rope=bool(k.rp),
                    dtype=dtype,
                )
                for k in p.layers
            ]
        )
        self.final_gain = 2.0 ** (p.MF - p.KF) / math.sqrt(p.d)
        self.final_eps = p.epsF / p.d
        self.lm_head = nn.Linear(p.d, p.V, bias=False, dtype=dtype)

        # Precompute interleaved RoPE cos/sin table up to T
        inv_freq = 1.0 / (float(p.theta0) ** (torch.arange(0, p.dh, 2, dtype=torch.float64) / p.dh))
        positions = torch.arange(max(p.T, 512), dtype=torch.float64)
        freqs = torch.outer(positions, inv_freq)  # [T, dh//2]
        self.register_buffer("rope_cos", torch.cos(freqs).float()[None, :, None, :], persistent=False)
        self.register_buffer("rope_sin", torch.sin(freqs).float()[None, :, None, :], persistent=False)

    @classmethod
    def from_block_weights(
        cls,
        p: Parameters,
        weights: BlockWeights,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Llama3FloatLRP":
        """Load exact IntegerModel float counterpart directly on GPU (fast, ~5s)."""
        model = cls(p, dtype=dtype).to(device)

        def scaled(exponent: int, name: str, layer: int | None = None) -> torch.Tensor:
            return (weights.matrix(name, layer).to(torch.float32) * (2.0**exponent)).to(dtype)

        with torch.no_grad():
            all_tokens = torch.arange(p.V, device=weights.device)
            model.embed_tokens.weight.copy_(weights.embedding_rows(all_tokens).to(dtype))
            for lay, k in enumerate(p.layers):
                blk = model.layers[lay]
                to_softmax = math.sqrt(p.dh) * (2.0 ** -(k.sh + p.rx))
                blk.q_proj.weight.copy_(
                    (weights.matrix("Wq", lay).to(torch.float32) * (2.0 ** (p.cs - k.kq)) * to_softmax).to(dtype)
                )
                blk.k_proj.weight.copy_(scaled(p.cs - k.kk, "Wk", lay))
                blk.v_proj.weight.copy_(scaled(-k.kv, "Wv", lay))
                blk.o_proj.weight.copy_(scaled(-k.ko, "Wo", lay))
                blk.gate_proj.weight.copy_(scaled(-k.kg - p.eg, "Wg", lay))
                blk.up_proj.weight.copy_(scaled(-k.ku, "Wu", lay))
                blk.down_proj.weight.copy_(scaled(6 - k.kd, "Wd", lay))
            model.lm_head.weight.copy_(weights.matrix("Wh").to(dtype))
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        return model

    def unembed(self, h: torch.Tensor) -> torch.Tensor:
        """Apply exact final gain-free RMSNorm + lm_head in float32 for precision."""
        aF = rms_norm_lrp(h, self.final_gain, self.final_eps, lrp=False)
        return F.linear(aF.to(self.lm_head.weight.dtype), self.lm_head.weight).float()

    def forward_residuals(
        self,
        input_ids: torch.Tensor,
        capture_layers: set[int] | None = None,
        lrp: bool = False,
        retain_grad_layers: set[int] | None = None,
        stop_grad_before: int = 0,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run forward pass; capture residual x entering each layer in `capture_layers`.

        Note: In IntegerModel, `a` at layer `ell` is gain-free RMSNorm of `x` entering
        layer `ell` (i.e. before block `ell`). So `captured[ell]` is `x` right before
        `self.layers[ell]`, matching `IntegerModel`'s `x` / `a` indexing!
        """
        B, S = input_ids.shape
        cos = self.rope_cos[:, :S]
        sin = self.rope_sin[:, :S]
        captured: dict[int, torch.Tensor] = {}

        if stop_grad_before > 0:
            with torch.no_grad():
                x = self.embed_tokens(input_ids)
                for ell in range(stop_grad_before):
                    if capture_layers and ell in capture_layers:
                        captured[ell] = x
                    x = self.layers[ell](x, cos, sin, lrp=False)
            x = x.detach().requires_grad_(True)
        else:
            x = self.embed_tokens(input_ids)

        for ell in range(stop_grad_before, self.n_layers):
            if capture_layers and ell in capture_layers:
                if retain_grad_layers and ell in retain_grad_layers:
                    if not x.requires_grad:
                        x = x.requires_grad_(True)
                    x.retain_grad()
                captured[ell] = x
            x = self.layers[ell](x, cos, sin, lrp=lrp)

        return x, captured


def main() -> None:
    t0 = time.time()
    print("Loading IntegerModel + Llama3FloatLRP from exact Q8_0 GGUF...")
    p, w, int_model = load_integer_model()
    float_model = Llama3FloatLRP.from_block_weights(p, w, device="cuda", dtype=torch.bfloat16)
    print(f"Loaded both models in {time.time() - t0:.1f}s")

    tok = load_tokenizer()
    prompt = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "You are a helpful assistant.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        "In humans, the organ that pumps blood through the body has how many chambers? "
        "Answer briefly.<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    ids = tok.encode(prompt, add_special_tokens=False).ids
    print(f"Test prompt length: {len(ids)} tokens")

    # 1. Compare IntegerModel vs Llama3FloatLRP next-token predictions & logits
    int_lam = None
    int_a15 = None

    def rec(name: str, layer: int | None, tensor: torch.Tensor) -> None:
        nonlocal int_lam, int_a15
        if name == "lam":
            int_lam = tensor.detach().cpu().float()
        elif name == "a" and layer == 15:
            int_a15 = tensor.detach().cpu().float()

    seq = int_model.new_sequence()
    try:
        int_next = int_model.extend(seq, ids, record=rec).tolist()
    finally:
        int_model.free(seq)

    ids_t = torch.tensor([ids], dtype=torch.long, device="cuda")
    with torch.no_grad():
        x_last, cap = float_model.forward_residuals(ids_t, capture_layers={15}, lrp=False)
        fl_logits = float_model.unembed(x_last)[0].cpu()
        x_last_lrp, _ = float_model.forward_residuals(ids_t, lrp=True)
        fl_logits_lrp = float_model.unembed(x_last_lrp)[0].cpu()

    fl_next = fl_logits.argmax(dim=-1).tolist()
    agree = sum(a == b for a, b in zip(int_next, fl_next))
    cos_logits = F.cosine_similarity(int_lam, fl_logits, dim=-1).mean().item()
    lrp_diff = (fl_logits - fl_logits_lrp).abs().max().item()

    # Check cosine similarity between IntegerModel a_15 and FloatModel x_15
    fl_x15 = cap[15][0].cpu().float()
    cos_a15 = F.cosine_similarity(int_a15, fl_x15, dim=-1).mean().item()

    print(f"Top-1 agreement (IntegerModel vs Llama3FloatLRP): {agree}/{len(ids)} ({100*agree/len(ids):.1f}%)")
    print(f"Last-token IntegerModel top-1: {tok.decode([int_next[-1]])!r}, Float top-1: {tok.decode([fl_next[-1]])!r}")
    print(f"Mean logit cosine sim: {cos_logits:.6f}")
    print(f"Mean L15 (int a_t vs float x_t) cosine sim: {cos_a15:.6f}")
    print(f"Max |logits(lrp=False) - logits(lrp=True)|: {lrp_diff:.4f}")

    # 2. Benchmark 1-prompt LRP backward pass speed for 4096 rows
    B_rep = 128
    ids_rep = ids_t.expand(B_rep, -1)
    t_b0 = time.time()
    x_last, cap = float_model.forward_residuals(
        ids_rep,
        capture_layers={10, 13, 15, 20},
        lrp=True,
        retain_grad_layers={10, 13, 15, 20},
        stop_grad_before=10,
    )
    t_fwd = time.time() - t_b0
    cotangent = torch.zeros_like(x_last)
    for b in range(B_rep):
        cotangent[b, 2:, b] = 1.0
    t_b1 = time.time()
    grads = torch.autograd.grad(
        x_last,
        [cap[10], cap[13], cap[15], cap[20]],
        grad_outputs=cotangent,
        retain_graph=True,
    )
    torch.cuda.synchronize()
    t_one_bwd = time.time() - t_b1
    print(
        f"Benchmark (S={len(ids)}, B_rep={B_rep}): fwd={t_fwd:.3f}s, "
        f"1 bwd (128 rows)={t_one_bwd:.3f}s -> est 4096 rows = {t_fwd + 32*t_one_bwd:.1f}s/prompt"
    )
    print(f"Grad L15 shape={tuple(grads[2].shape)}, norm={grads[2].float().norm().item():.2f}")


if __name__ == "__main__":
    main()
