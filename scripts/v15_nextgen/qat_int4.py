"""Yanwai NextGen (v15) — Differentiable Symmetric Block-64 W4 (+ Optional A8) QAT Controller.

Matches ONNX Runtime's `SQ-A8W4-b64-sym` quantization scheme (`edge_quant_lab.py`):
  - `MatMulNBits`: bits=4, block_size=64, is_symmetric=True, quant_axis=0 on ONNX W^T
    (== dim=-1 `in_features` on PyTorch `nn.Linear.weight [out_features, in_features]`)
  - `GatherBlockQuantized`: bits=4, block_size=64, is_symmetric=True, quant_axis=1 on
    PyTorch `nn.Embedding.weight [num_embeddings, embedding_dim]` (== dim=-1 `embedding_dim`)
  - Optional dynamic per-token symmetric INT8 activation STE (`accuracy_level=4` A8W4).

Zero-Schema-Drift Design:
  - Patches `module.forward` in place ONLY on targeted `nn.Linear` & large `nn.Embedding`
    instances without renaming or wrapping `nn.Parameter` keys!
  - Preserves 100% compatibility with `AdamW`, EMA shadow dicts, `grad_ckpt`, `R-Drop`,
    `load_state_dict(..., strict=True)`, `save_file()`, and `hf/modeling_yanwai.py`.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def fake_quant_w4_block_sym(
    w: torch.Tensor,
    block_size: int = 64,
    *,
    qmin: int = -8,
    qmax: int = 7,
    mix: float = 1.0,
) -> torch.Tensor:
    """Differentiable symmetric block-wise 4-bit weight fake quantization with STE.

    Quantizes along the last dimension (`dim=-1`) in contiguous blocks of `block_size`,
    zero-padding the tail block when `w.shape[-1] % block_size != 0` (exact match to
    ONNX Runtime `MatMulNBits` on Linear weights & `GatherBlockQuantized` on Embeddings).
    """
    if mix <= 0.0:
        return w
    orig_dtype = w.dtype
    orig_shape = w.shape
    last = orig_shape[-1]
    w_f = w.float()
    w2 = w_f.reshape(-1, last)
    pad = (-last) % block_size
    w_pad = F.pad(w2, (0, pad), value=0.0) if pad else w2
    blocks = w_pad.view(w2.shape[0], -1, block_size)

    # Symmetric 4-bit per-block scale: zero_point = 0, covers [-8, 7] via absmax / 7.0
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / float(qmax)
    q = torch.clamp(torch.round(blocks / scale), float(qmin), float(qmax))
    w_deq = (q * scale).view(w2.shape[0], -1)
    if pad:
        w_deq = w_deq[:, :last]
    w_deq = w_deq.reshape(orig_shape).to(orig_dtype)

    if mix < 1.0:
        w_tgt = w + float(mix) * (w_deq - w)
    else:
        w_tgt = w_deq
    # Straight-Through Estimator: exact quantized value in forward, identity gradient in backward
    return w + (w_tgt - w).detach()


def fake_quant_a8_per_token(
    x: torch.Tensor,
    *,
    mix: float = 1.0,
) -> torch.Tensor:
    """Differentiable dynamic per-token symmetric INT8 activation fake quantization (STE)."""
    if mix <= 0.0:
        return x
    orig_dtype = x.dtype
    x_f = x.float()
    amax = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    q = torch.clamp(torch.round(x_f / scale), -127.0, 127.0)
    x_deq = (q * scale).to(orig_dtype)
    if mix < 1.0:
        x_tgt = x + float(mix) * (x_deq - x)
    else:
        x_tgt = x_deq
    return x + (x_tgt - x).detach()


class QATInt4Controller:
    """Non-invasive controller attaching reversible W4-b64-sym (+ optional A8) STE hooks."""

    def __init__(
        self,
        block_size: int = 64,
        act_a8: bool = False,
        min_linear_in: int = 16,
        min_emb_rows: int = 256,
        min_emb_dim: int = 64,
        exclude_name_substrings: Tuple[str, ...] = ("hint_proj",),
    ) -> None:
        self.block_size = int(block_size)
        self.act_a8 = bool(act_a8)
        self.min_linear_in = int(min_linear_in)
        self.min_emb_rows = int(min_emb_rows)
        self.min_emb_dim = int(min_emb_dim)
        self.exclude_name_substrings = tuple(exclude_name_substrings)

        self.active: bool = False
        self.mix: float = 0.0
        self._patched: List[Tuple[str, nn.Module, Callable]] = []
        self.n_linear: int = 0
        self.n_embedding: int = 0

    def attach(self, net: nn.Module) -> Dict[str, int]:
        """Patch targeted Linear & Embedding forwards in-place without altering state_dict keys."""
        if self._patched:
            self.restore()
        self.n_linear = 0
        self.n_embedding = 0

        for name, mod in net.named_modules():
            if any(sub in name for sub in self.exclude_name_substrings):
                continue
            if isinstance(mod, nn.Linear) and mod.in_features >= self.min_linear_in:
                orig_fwd = mod.forward
                mod.forward = self._make_linear_forward(mod)
                self._patched.append((name, mod, orig_fwd))
                self.n_linear += 1
            elif (
                isinstance(mod, nn.Embedding)
                and mod.num_embeddings >= self.min_emb_rows
                and mod.embedding_dim >= self.min_emb_dim
            ):
                orig_fwd = mod.forward
                mod.forward = self._make_embedding_forward(mod)
                self._patched.append((name, mod, orig_fwd))
                self.n_embedding += 1

        return {"n_linear": self.n_linear, "n_embedding": self.n_embedding, "total": len(self._patched)}

    def _make_linear_forward(self, mod: nn.Linear) -> Callable:
        ctrl = self

        def _fwd(x: torch.Tensor) -> torch.Tensor:
            w = mod.weight
            if ctrl.active and ctrl.mix > 0.0:
                if ctrl.act_a8:
                    x = fake_quant_a8_per_token(x, mix=ctrl.mix)
                w = fake_quant_w4_block_sym(w, block_size=ctrl.block_size, mix=ctrl.mix)
            return F.linear(x, w, mod.bias)

        return _fwd

    def _make_embedding_forward(self, mod: nn.Embedding) -> Callable:
        ctrl = self

        def _fwd(inp: torch.Tensor) -> torch.Tensor:
            w = mod.weight
            if ctrl.active and ctrl.mix > 0.0:
                w = fake_quant_w4_block_sym(w, block_size=ctrl.block_size, mix=ctrl.mix)
            return F.embedding(
                inp,
                w,
                mod.padding_idx,
                mod.max_norm,
                mod.norm_type,
                mod.scale_grad_by_freq,
                mod.sparse,
            )

        return _fwd

    def set_state(self, active: bool, mix: float = 1.0) -> None:
        self.active = bool(active)
        self.mix = float(max(0.0, min(1.0, mix)))

    def restore(self) -> None:
        """Remove all forward patches cleanly, restoring original nn.Module forwards."""
        for _, mod, orig_fwd in self._patched:
            mod.forward = orig_fwd
        self._patched.clear()
        self.active = False
        self.mix = 0.0

    @torch.no_grad()
    def measure_quant_error(self) -> Dict[str, float]:
        """Compute exact W4-b64-sym relative quantization RMSE across all patched weights."""
        if not self._patched:
            return {"mean_rel_rmse": 0.0, "max_rel_rmse": 0.0, "n_layers": 0}
        rels: List[float] = []
        for _, mod, _ in self._patched:
            w = mod.weight.detach().float()
            wq = fake_quant_w4_block_sym(w, block_size=self.block_size, mix=1.0)
            denom = float(w.norm().clamp(min=1e-8).item())
            rmse = float((w - wq).norm().item()) / denom
            rels.append(rmse)
        return {
            "mean_rel_rmse": round(sum(rels) / len(rels), 5),
            "max_rel_rmse": round(max(rels), 5),
            "n_layers": len(rels),
        }
