from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

QUANT_FORMAT_VERSION = "scry_int4_asym_v1"
DEFAULT_INT4_GROUP_SIZE = 32
DEFAULT_EMBED_GROUP_SIZE = 64
DEFAULT_QUANT_PRESET = "gptq_w4w8"
VALID_QUANT_PRESETS = ("gptq_w4w8", "gptq_w4w8_gdn8", "int4_gptq_all", "int4_rtn", "int8")
DEFAULT_CLIP_GRID: Tuple[float, ...] = (1.00, 0.98, 0.96, 0.94, 0.92)
DEFAULT_GPTQ_BLOCK_SIZE = 128
DEFAULT_GPTQ_PERCDAMP = 0.01

DEFAULT_SKIP_NAME_SUBSTRINGS: Tuple[str, ...] = (
    "lm_head",
    "in_proj_a",
    "in_proj_b",
    "conv1d",
    "norm",
    "heads",
)
FULL_ATTN_QK_PROJS: Tuple[str, ...] = ("self_attn.q_proj", "self_attn.k_proj")
FULL_ATTN_VO_PROJS: Tuple[str, ...] = ("self_attn.v_proj", "self_attn.o_proj")
GDN_OUT_PROJS: Tuple[str, ...] = ("linear_attn.out_proj",)
GDN_QKV_PROJS: Tuple[str, ...] = ("linear_attn.in_proj_qkv",)

_TRITON_AVAILABLE = False
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _unpack_int4_asym_kernel(
        qweight_ptr,
        scales_ptr,
        zeros_ptr,
        out_ptr,
        n_groups,
        half_g: tl.constexpr,
        BLOCK_GROUPS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_offsets = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_offsets < n_groups

        sc = tl.load(scales_ptr + g_offsets, mask=g_mask, other=0.0).to(tl.float32)
        zr = tl.load(zeros_ptr + g_offsets, mask=g_mask, other=0.0).to(tl.float32)

        k_offsets = tl.arange(0, half_g)
        qw_idx = g_offsets[:, None] * half_g + k_offsets[None, :]
        packed = tl.load(qweight_ptr + qw_idx, mask=g_mask[:, None], other=0).to(tl.uint8)

        lo = (packed & 0x0F).to(tl.float32) * sc[:, None] + zr[:, None]
        hi = ((packed >> 4) & 0x0F).to(tl.float32) * sc[:, None] + zr[:, None]

        out_base = g_offsets[:, None] * (2 * half_g)
        tl.store(out_ptr + out_base + k_offsets[None, :], lo.to(tl.bfloat16), mask=g_mask[:, None])
        tl.store(
            out_ptr + out_base + half_g + k_offsets[None, :],
            hi.to(tl.bfloat16),
            mask=g_mask[:, None],
        )

    _TRITON_AVAILABLE = True
except Exception:
    _TRITON_AVAILABLE = False


def _choose_effective_group_size(in_features: int, requested_group_size: int) -> int:
    g = int(requested_group_size)
    if g < 2 or g % 2 != 0:
        raise ValueError(f"group_size must be an even integer >= 2, got {requested_group_size}")
    if in_features % g == 0:
        return g
    gcd_val = math.gcd(int(in_features), g)
    if gcd_val >= 2 and gcd_val % 2 == 0:
        return gcd_val
    if in_features >= 2 and in_features % 2 == 0:
        return int(in_features)
    raise ValueError(
        f"in_features={in_features} must be even for packed INT4 quantization (requested group_size={g})"
    )


def _fit_group_scale_zero_asym(
    w_grp: torch.Tensor,
    clip_grid: Sequence[float] = DEFAULT_CLIP_GRID,
) -> Tuple[torch.Tensor, torch.Tensor]:
    w_min_0 = w_grp.amin(dim=-1, keepdim=True)
    w_max_0 = w_grp.amax(dim=-1, keepdim=True)
    center = 0.5 * (w_min_0 + w_max_0)
    half_span = 0.5 * (w_max_0 - w_min_0)
    grid = tuple(float(s) for s in clip_grid) if clip_grid else (1.0,)

    best_mse: Optional[torch.Tensor] = None
    best_scale: Optional[torch.Tensor] = None
    best_zero: Optional[torch.Tensor] = None

    for shrink in grid:
        lo = center - shrink * half_span
        hi = center + shrink * half_span
        scale_bf = ((hi - lo) / 15.0).clamp(min=1e-8).to(torch.bfloat16)
        zero_bf = lo.to(torch.bfloat16)
        sc_fp = scale_bf.float().clamp(min=1e-8)
        zr_fp = zero_bf.float()
        q = torch.round((w_grp.clamp(lo, hi) - zr_fp) / sc_fp).clamp(0.0, 15.0)
        deq = q * sc_fp + zr_fp
        mse = ((w_grp - deq) ** 2).mean(dim=-1)

        if best_mse is None:
            best_mse = mse
            best_scale = scale_bf.squeeze(-1)
            best_zero = zero_bf.squeeze(-1)
        else:
            better = mse < best_mse
            if bool(better.any()):
                best_mse = torch.where(better, mse, best_mse)
                best_scale = torch.where(better, scale_bf.squeeze(-1), best_scale)
                best_zero = torch.where(better, zero_bf.squeeze(-1), best_zero)

    assert best_scale is not None and best_zero is not None
    return best_scale, best_zero


def quantize_tensor_int4_asym(
    weight: torch.Tensor,
    group_size: int = DEFAULT_INT4_GROUP_SIZE,
    clip_grid: Sequence[float] = DEFAULT_CLIP_GRID,
    row_chunk_size: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    eff_g = _choose_effective_group_size(in_features, group_size)
    n_groups = in_features // eff_g
    half_g = eff_g // 2

    dev = weight.device
    qweight_out = torch.empty((out_features, n_groups, half_g), dtype=torch.uint8, device=dev)
    scales_out = torch.empty((out_features, n_groups), dtype=torch.bfloat16, device=dev)
    zeros_out = torch.empty((out_features, n_groups), dtype=torch.bfloat16, device=dev)
    grid = tuple(float(s) for s in clip_grid) if clip_grid else (1.0,)

    with torch.no_grad():
        for start in range(0, out_features, max(1, int(row_chunk_size))):
            end = min(out_features, start + max(1, int(row_chunk_size)))
            w_chunk = weight[start:end].detach().float().view(end - start, n_groups, eff_g)
            w_min_0 = w_chunk.amin(dim=-1, keepdim=True)
            w_max_0 = w_chunk.amax(dim=-1, keepdim=True)
            center = 0.5 * (w_min_0 + w_max_0)
            half_span = 0.5 * (w_max_0 - w_min_0)

            best_mse: Optional[torch.Tensor] = None
            best_q: Optional[torch.Tensor] = None
            best_scale: Optional[torch.Tensor] = None
            best_zero: Optional[torch.Tensor] = None

            for shrink in grid:
                lo = center - shrink * half_span
                hi = center + shrink * half_span
                scale_bf = ((hi - lo) / 15.0).clamp(min=1e-8).to(torch.bfloat16)
                zero_bf = lo.to(torch.bfloat16)
                sc_fp = scale_bf.float().clamp(min=1e-8)
                zr_fp = zero_bf.float()
                q = torch.round((w_chunk.clamp(lo, hi) - zr_fp) / sc_fp).clamp(0.0, 15.0)
                deq = q * sc_fp + zr_fp
                mse = ((w_chunk - deq) ** 2).mean(dim=-1)

                if best_mse is None:
                    best_mse = mse
                    best_q = q.to(torch.uint8)
                    best_scale = scale_bf.squeeze(-1)
                    best_zero = zero_bf.squeeze(-1)
                else:
                    better = mse < best_mse
                    if bool(better.any()):
                        best_mse = torch.where(better, mse, best_mse)
                        best_q = torch.where(better.unsqueeze(-1), q.to(torch.uint8), best_q)
                        best_scale = torch.where(better, scale_bf.squeeze(-1), best_scale)
                        best_zero = torch.where(better, zero_bf.squeeze(-1), best_zero)

            assert best_q is not None and best_scale is not None and best_zero is not None
            qweight_out[start:end] = best_q[:, :, :half_g] | (best_q[:, :, half_g:] << 4)
            scales_out[start:end] = best_scale
            zeros_out[start:end] = best_zero

    return qweight_out, scales_out, zeros_out, eff_g


def quantize_tensor_gptq_int4_asym(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    group_size: int = DEFAULT_INT4_GROUP_SIZE,
    block_size: int = DEFAULT_GPTQ_BLOCK_SIZE,
    percdamp: float = DEFAULT_GPTQ_PERCDAMP,
    clip_grid: Sequence[float] = DEFAULT_CLIP_GRID,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Cholesky-GPTQ asymmetric uint4 quantizer packing split halves into uint8 [O, G, g//2]."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    if hessian.shape != (in_features, in_features):
        raise ValueError(
            f"Hessian shape {tuple(hessian.shape)} != ({in_features}, {in_features})"
        )

    eff_g = _choose_effective_group_size(in_features, group_size)
    n_groups = in_features // eff_g
    half_g = eff_g // 2
    dev = weight.device

    with torch.no_grad():
        W = weight.detach().to(device=dev, dtype=torch.float32).clone()
        H = hessian.detach().to(device=dev, dtype=torch.float32).clone()
        H = 0.5 * (H + H.transpose(0, 1))
        diag_h = torch.diag(H)
        dead = diag_h <= 0.0
        if bool(dead.any()):
            H[dead, dead] = 1.0
            W[:, dead] = 0.0

        diag_idx = torch.arange(in_features, device=dev)
        mean_diag = float(torch.mean(torch.diag(H)).clamp(min=1e-6).item())

        # Escalate diagonal damping if H is near-singular so Cholesky succeeds.
        H_inv_chol: Optional[torch.Tensor] = None
        for damp_mult in (1.0, 5.0, 20.0, 100.0):
            H_try = H.clone()
            H_try[diag_idx, diag_idx] += float(percdamp) * damp_mult * mean_diag
            try:
                L = torch.linalg.cholesky(H_try)
                H_inv = torch.cholesky_inverse(L)
                H_inv = 0.5 * (H_inv + H_inv.transpose(0, 1))
                H_inv_chol = torch.linalg.cholesky(H_inv, upper=True)
                break
            except RuntimeError:
                continue

        if H_inv_chol is None:
            return quantize_tensor_int4_asym(weight, group_size=eff_g, clip_grid=clip_grid)

        # Keep block width a multiple of eff_g so group boundaries align inside blocks.
        blk = max(eff_g, ((int(block_size) + eff_g - 1) // eff_g) * eff_g)

        q_int = torch.empty((out_features, in_features), dtype=torch.uint8, device=dev)
        scales_out = torch.empty((out_features, n_groups), dtype=torch.bfloat16, device=dev)
        zeros_out = torch.empty((out_features, n_groups), dtype=torch.bfloat16, device=dev)

        for i1 in range(0, in_features, blk):
            i2 = min(i1 + blk, in_features)
            count = i2 - i1
            W1 = W[:, i1:i2].clone()
            Err1 = torch.zeros_like(W1)
            Hinv1 = H_inv_chol[i1:i2, i1:i2]

            cur_sc_fp: Optional[torch.Tensor] = None
            cur_zr_fp: Optional[torch.Tensor] = None

            for local_j in range(count):
                global_j = i1 + local_j
                if global_j % eff_g == 0:
                    g_idx = global_j // eff_g
                    sc_bf, zr_bf = _fit_group_scale_zero_asym(
                        W1[:, local_j : local_j + eff_g], clip_grid=clip_grid
                    )
                    scales_out[:, g_idx] = sc_bf
                    zeros_out[:, g_idx] = zr_bf
                    cur_sc_fp = sc_bf.float().clamp(min=1e-8)
                    cur_zr_fp = zr_bf.float()

                assert cur_sc_fp is not None and cur_zr_fp is not None
                w_col = W1[:, local_j]
                d = Hinv1[local_j, local_j].clamp(min=1e-8)
                q_col = torch.round((w_col - cur_zr_fp) / cur_sc_fp).clamp(0.0, 15.0)
                w_q = q_col * cur_sc_fp + cur_zr_fp
                q_int[:, global_j] = q_col.to(torch.uint8)

                err = (w_col - w_q) / d
                Err1[:, local_j] = err
                if local_j + 1 < count:
                    W1[:, local_j + 1 :] -= err.unsqueeze(1) * Hinv1[local_j, local_j + 1 :].unsqueeze(0)

            if i2 < in_features:
                W[:, i2:] -= Err1 @ H_inv_chol[i1:i2, i2:]

        q_grouped = q_int.view(out_features, n_groups, eff_g)
        qweight_out = q_grouped[:, :, :half_g] | (q_grouped[:, :, half_g:] << 4)

    return qweight_out, scales_out, zeros_out, eff_g


def dequantize_int4_asym(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    use_triton: bool = True,
) -> torch.Tensor:
    out_features, n_groups, half_g = int(qweight.shape[0]), int(qweight.shape[1]), int(qweight.shape[2])
    in_features = n_groups * (2 * half_g)

    if (
        use_triton
        and _TRITON_AVAILABLE
        and qweight.is_cuda
        and out_dtype == torch.bfloat16
        and half_g in (8, 16, 32, 64)
        and qweight.is_contiguous()
        and scales.is_contiguous()
        and zeros.is_contiguous()
    ):
        total_groups = out_features * n_groups
        out = torch.empty((out_features, in_features), dtype=torch.bfloat16, device=qweight.device)
        block_groups = 128
        grid = ((total_groups + block_groups - 1) // block_groups,)
        _unpack_int4_asym_kernel[grid](
            qweight,
            scales,
            zeros,
            out,
            total_groups,
            half_g=half_g,
            BLOCK_GROUPS=block_groups,
        )
        return out

    lo = (qweight & 0x0F).to(out_dtype)
    hi = ((qweight >> 4) & 0x0F).to(out_dtype)
    sc = scales.to(out_dtype).unsqueeze(-1)
    zr = zeros.to(out_dtype).unsqueeze(-1)
    w = torch.cat([lo, hi], dim=-1) * sc + zr
    return w.reshape(out_features, in_features)


class PackedInt4Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = DEFAULT_INT4_GROUP_SIZE,
        has_bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = _choose_effective_group_size(self.in_features, int(group_size))
        self.n_groups = self.in_features // self.group_size
        self.half_g = self.group_size // 2

        self.register_buffer(
            "qweight",
            torch.zeros((self.out_features, self.n_groups, self.half_g), dtype=torch.uint8),
        )
        self.register_buffer(
            "scales",
            torch.ones((self.out_features, self.n_groups), dtype=torch.bfloat16),
        )
        self.register_buffer(
            "zeros",
            torch.zeros((self.out_features, self.n_groups), dtype=torch.bfloat16),
        )
        if has_bias:
            self.register_buffer("bias", torch.zeros((self.out_features,), dtype=torch.bfloat16))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        group_size: int = DEFAULT_INT4_GROUP_SIZE,
        clip_grid: Sequence[float] = DEFAULT_CLIP_GRID,
        hessian: Optional[torch.Tensor] = None,
        gptq_block_size: int = DEFAULT_GPTQ_BLOCK_SIZE,
        gptq_percdamp: float = DEFAULT_GPTQ_PERCDAMP,
    ) -> "PackedInt4Linear":
        if hessian is not None:
            qw, sc, zr, eff_g = quantize_tensor_gptq_int4_asym(
                linear.weight.data,
                hessian=hessian,
                group_size=group_size,
                block_size=gptq_block_size,
                percdamp=gptq_percdamp,
                clip_grid=clip_grid,
            )
        else:
            qw, sc, zr, eff_g = quantize_tensor_int4_asym(
                linear.weight.data, group_size=group_size, clip_grid=clip_grid
            )
        mod = cls(
            in_features=int(linear.in_features),
            out_features=int(linear.out_features),
            group_size=eff_g,
            has_bias=linear.bias is not None,
        )
        mod.qweight = qw
        mod.scales = sc
        mod.zeros = zr
        if linear.bias is not None:
            mod.bias = linear.bias.detach().to(dtype=torch.bfloat16, device=qw.device).clone()
        return mod

    def dequantize_weight(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return dequantize_int4_asym(self.qweight, self.scales, self.zeros, out_dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"group_size={self.group_size}, bias={self.bias is not None}"
        )


class PackedInt8Linear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer(
            "qweight",
            torch.zeros((self.out_features, self.in_features), dtype=torch.int8),
        )
        self.register_buffer(
            "scales",
            torch.ones((self.out_features,), dtype=torch.bfloat16),
        )
        if has_bias:
            self.register_buffer("bias", torch.zeros((self.out_features,), dtype=torch.bfloat16))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "PackedInt8Linear":
        with torch.no_grad():
            w = linear.weight.data.detach().float()
            dev = linear.weight.device
            max_abs = w.abs().amax(dim=-1)
            scales_bf = (max_abs / 127.0).clamp(min=1e-8).to(torch.bfloat16)
            scales_fp = scales_bf.float().clamp(min=1e-8).unsqueeze(-1)
            qw = torch.round(w / scales_fp).clamp(-127.0, 127.0).to(torch.int8)

        mod = cls(
            in_features=int(linear.in_features),
            out_features=int(linear.out_features),
            has_bias=linear.bias is not None,
        )
        mod.qweight = qw.to(device=dev)
        mod.scales = scales_bf.to(device=dev)
        if linear.bias is not None:
            mod.bias = linear.bias.detach().to(dtype=torch.bfloat16, device=dev).clone()
        return mod

    def dequantize_weight(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return self.qweight.to(dtype=dtype) * self.scales.to(dtype=dtype).unsqueeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits=8, bias={self.bias is not None}"
        )


class PackedInt4Embedding(nn.Module):
    """Packed INT4 embedding table with BF16 overrides for the 4 read sentinels."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        group_size: int = DEFAULT_EMBED_GROUP_SIZE,
        padding_idx: Optional[int] = None,
        sentinel_ids: Sequence[int] = (),
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = padding_idx
        self.group_size = _choose_effective_group_size(self.embedding_dim, int(group_size))
        self.n_groups = self.embedding_dim // self.group_size
        self.half_g = self.group_size // 2

        self.register_buffer(
            "qweight",
            torch.zeros((self.num_embeddings, self.n_groups, self.half_g), dtype=torch.uint8),
        )
        self.register_buffer(
            "scales",
            torch.ones((self.num_embeddings, self.n_groups), dtype=torch.bfloat16),
        )
        self.register_buffer(
            "zeros",
            torch.zeros((self.num_embeddings, self.n_groups), dtype=torch.bfloat16),
        )
        s_ids = [int(i) for i in sentinel_ids]
        self.register_buffer("sentinel_ids", torch.tensor(s_ids, dtype=torch.long))
        self.register_buffer(
            "sentinel_weights",
            torch.zeros((len(s_ids), self.embedding_dim), dtype=torch.bfloat16),
        )

    @classmethod
    def from_embedding(
        cls,
        emb: nn.Embedding,
        group_size: int = DEFAULT_EMBED_GROUP_SIZE,
        sentinel_ids: Sequence[int] = (),
        clip_grid: Sequence[float] = DEFAULT_CLIP_GRID,
    ) -> "PackedInt4Embedding":
        qw, sc, zr, eff_g = quantize_tensor_int4_asym(
            emb.weight.data, group_size=group_size, clip_grid=clip_grid
        )
        valid_sids = [int(i) for i in sentinel_ids if 0 <= int(i) < int(emb.num_embeddings)]
        mod = cls(
            num_embeddings=int(emb.num_embeddings),
            embedding_dim=int(emb.embedding_dim),
            group_size=eff_g,
            padding_idx=emb.padding_idx,
            sentinel_ids=valid_sids,
        )
        mod.qweight = qw
        mod.scales = sc
        mod.zeros = zr
        if valid_sids:
            idx_t = torch.tensor(valid_sids, dtype=torch.long, device=emb.weight.device)
            mod.sentinel_ids = idx_t.to(device=qw.device)
            mod.sentinel_weights = (
                emb.weight.data.index_select(0, idx_t)
                .detach()
                .to(dtype=torch.bfloat16, device=qw.device)
                .clone()
            )
        return mod

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        flat = input_ids.reshape(-1)
        qw_sel = self.qweight.index_select(0, flat)
        sc_sel = self.scales.index_select(0, flat)
        zr_sel = self.zeros.index_select(0, flat)
        out = dequantize_int4_asym(
            qw_sel, sc_sel, zr_sel, out_dtype=self.scales.dtype, use_triton=False
        )
        if self.sentinel_ids.numel() > 0:
            for idx_i in range(int(self.sentinel_ids.numel())):
                mask = flat == self.sentinel_ids[idx_i]
                if bool(mask.any()):
                    out[mask] = self.sentinel_weights[idx_i].to(dtype=out.dtype)
        return out.view(*orig_shape, self.embedding_dim)

    def extra_repr(self) -> str:
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"group_size={self.group_size}, exact_sentinels={int(self.sentinel_ids.numel())}"
        )


def _should_quantize_linear(
    module_name: str,
    mod: nn.Linear,
    min_features: int = 64,
    skip_substrings: Sequence[str] = DEFAULT_SKIP_NAME_SUBSTRINGS,
) -> bool:
    for sub in skip_substrings:
        if sub in module_name:
            return False
    return int(mod.in_features) >= int(min_features) and int(mod.out_features) >= int(min_features)


def _matches_any(module_name: str, patterns: Sequence[str]) -> bool:
    return any(p in module_name for p in patterns)


def classify_linear_precision(
    module_name: str,
    mod: nn.Linear,
    quant_preset: str = DEFAULT_QUANT_PRESET,
    min_linear_features: int = 64,
    skip_substrings: Sequence[str] = DEFAULT_SKIP_NAME_SUBSTRINGS,
) -> str:
    if not _should_quantize_linear(
        module_name, mod, min_features=min_linear_features, skip_substrings=skip_substrings
    ):
        return "bf16"
    if quant_preset == "int8":
        return "int8"
    if quant_preset in ("int4_rtn", "int4_gptq_all"):
        return "int4"
    if quant_preset == "gptq_w4w8":
        # Keep FullAttn q/k_proj in BF16 to avoid dot-product noise on A_tail;
        # v/o_proj and GDN out_proj use per-channel INT8, MLPs use GPTQ INT4.
        if _matches_any(module_name, FULL_ATTN_QK_PROJS):
            return "bf16"
        if _matches_any(module_name, FULL_ATTN_VO_PROJS) or _matches_any(module_name, GDN_OUT_PROJS):
            return "int8"
        return "int4"
    if quant_preset == "gptq_w4w8_gdn8":
        if _matches_any(module_name, FULL_ATTN_QK_PROJS):
            return "bf16"
        if (
            _matches_any(module_name, FULL_ATTN_VO_PROJS)
            or _matches_any(module_name, GDN_OUT_PROJS)
            or _matches_any(module_name, GDN_QKV_PROJS)
        ):
            return "int8"
        return "int4"
    raise ValueError(f"Unknown quant_preset={quant_preset!r}; expected one of {VALID_QUANT_PRESETS}")


@torch.inference_mode()
def collect_id_gptq_hessians(
    model: Any,
    cal_items: Sequence[Dict[str, Any]],
    target_module_names: Sequence[str],
    max_items: int = 128,
) -> Dict[str, torch.Tensor]:
    model.eval()
    backbone = model.backbone
    target_set = set(target_module_names)
    if not target_set:
        return {}

    def _hessian_group_key(mname: str) -> str:
        if mname.endswith(".gate_proj") or mname.endswith(".up_proj"):
            return mname.rsplit(".", 1)[0] + ".__mlp_in__"
        if mname.endswith(".in_proj_qkv") or mname.endswith(".in_proj_z"):
            return mname.rsplit(".", 1)[0] + ".__gdn_in__"
        if mname.endswith(".q_proj") or mname.endswith(".k_proj") or mname.endswith(".v_proj"):
            return mname.rsplit(".", 1)[0] + ".__attn_in__"
        return mname

    group_to_members: Dict[str, List[str]] = {}
    group_hook_owner: Dict[str, str] = {}
    for mname in sorted(target_set):
        gkey = _hessian_group_key(mname)
        group_to_members.setdefault(gkey, []).append(mname)
        if gkey not in group_hook_owner:
            group_hook_owner[gkey] = mname

    hessians: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    handles = []

    def _make_hook(gkey: str):
        def _pre_hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
            if not inp or not torch.is_tensor(inp[0]):
                return
            x = inp[0].detach().float()
            x2d = x.reshape(-1, x.shape[-1])
            n_tok = int(x2d.shape[0])
            if n_tok == 0:
                return
            xtx = torch.matmul(x2d.transpose(0, 1), x2d)
            if gkey not in hessians:
                hessians[gkey] = xtx
                counts[gkey] = n_tok
            else:
                hessians[gkey].add_(xtx)
                counts[gkey] += n_tok

        return _pre_hook

    owner_to_group = {owner: gkey for gkey, owner in group_hook_owner.items()}
    for mod_name, mod in backbone.named_modules():
        if mod_name in owner_to_group and isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_pre_hook(_make_hook(owner_to_group[mod_name])))

    try:
        for it in list(cal_items)[: int(max_items)]:
            cands = [
                str(c["formatted"]) if isinstance(c, dict) else str(c)
                for c in it["candidates"]
            ]
            model.predict_pool(str(it["question"]), cands, use_compiled=False, bidir_ensemble=False)
    finally:
        for h in handles:
            h.remove()

    out_hessians: Dict[str, torch.Tensor] = {}
    for gkey, h_mat in hessians.items():
        h_scaled = h_mat * (2.0 / float(max(1, counts[gkey])))
        for mname in group_to_members[gkey]:
            out_hessians[mname] = h_scaled
    return out_hessians


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def compute_module_storage_bytes(module: nn.Module) -> Dict[str, Any]:
    seen_ptrs: set[Tuple[int, int]] = set()
    param_bytes = 0
    buffer_bytes = 0
    quant_bytes = 0
    unquant_bytes = 0

    for name, p in module.named_parameters():
        key = (p.data_ptr(), p.numel() * p.element_size())
        if key in seen_ptrs:
            continue
        seen_ptrs.add(key)
        nbytes = int(p.numel() * p.element_size())
        param_bytes += nbytes
        unquant_bytes += nbytes

    for name, b in module.named_buffers():
        if b is None:
            continue
        key = (b.data_ptr(), b.numel() * b.element_size())
        if key in seen_ptrs:
            continue
        seen_ptrs.add(key)
        nbytes = int(b.numel() * b.element_size())
        buffer_bytes += nbytes
        if name.endswith((".qweight", ".scales", ".zeros")):
            quant_bytes += nbytes
        else:
            unquant_bytes += nbytes

    total = param_bytes + buffer_bytes
    return {
        "total_bytes": total,
        "total_mb": round(total / (1024.0 * 1024.0), 3),
        "param_bytes": param_bytes,
        "buffer_bytes": buffer_bytes,
        "quant_buffer_mb": round(quant_bytes / (1024.0 * 1024.0), 3),
        "unquant_mb": round(unquant_bytes / (1024.0 * 1024.0), 3),
    }


def quantize_scry_model_int4(
    model: Any,
    group_size: int = DEFAULT_INT4_GROUP_SIZE,
    embed_group_size: Optional[int] = None,
    quant_preset: str = DEFAULT_QUANT_PRESET,
    quantize_embeddings: bool = True,
    min_linear_features: int = 64,
    clip_grid: Sequence[float] = DEFAULT_CLIP_GRID,
    cal_items: Optional[Sequence[Dict[str, Any]]] = None,
    gptq_max_cal_items: int = 128,
    gptq_block_size: int = DEFAULT_GPTQ_BLOCK_SIZE,
    gptq_percdamp: float = DEFAULT_GPTQ_PERCDAMP,
    skip_substrings: Sequence[str] = DEFAULT_SKIP_NAME_SUBSTRINGS,
) -> Dict[str, Any]:
    if quant_preset not in VALID_QUANT_PRESETS:
        raise ValueError(
            f"Unknown quant_preset={quant_preset!r}; expected one of {VALID_QUANT_PRESETS}"
        )

    before_stats = compute_module_storage_bytes(model)
    backbone = model.backbone
    sentinel_ids = tuple(int(x) for x in getattr(model.config, "sentinel_ids", ()))
    eff_embed_g = (
        int(embed_group_size)
        if embed_group_size is not None
        else (DEFAULT_EMBED_GROUP_SIZE if quant_preset.startswith("gptq_w4w8") else int(group_size))
    )

    plan_int4: List[Tuple[str, nn.Linear]] = []
    plan_int8: List[Tuple[str, nn.Linear]] = []
    skipped_bf16: List[str] = []
    for mod_name, mod in backbone.named_modules():
        if isinstance(mod, nn.Linear):
            prec = classify_linear_precision(
                mod_name,
                mod,
                quant_preset=quant_preset,
                min_linear_features=min_linear_features,
                skip_substrings=skip_substrings,
            )
            if prec == "int4":
                plan_int4.append((mod_name, mod))
            elif prec == "int8":
                plan_int8.append((mod_name, mod))
            else:
                skipped_bf16.append(mod_name)

    use_gptq = (quant_preset in ("gptq_w4w8", "gptq_w4w8_gdn8", "int4_gptq_all")) and (
        cal_items is not None and len(cal_items) > 0
    )
    hessians: Dict[str, torch.Tensor] = {}
    if use_gptq and plan_int4:
        assert cal_items is not None
        hessians = collect_id_gptq_hessians(
            model=model,
            cal_items=cal_items,
            target_module_names=[m for m, _ in plan_int4],
            max_items=gptq_max_cal_items,
        )

    # ScryModel runs self.backbone directly; drop lm_head to free ~508 MiB of BF16 weights.
    if hasattr(model, "lm") and hasattr(model.lm, "lm_head"):
        model.lm.lm_head = nn.Identity()

    quantized_embeddings: List[str] = []
    if quantize_embeddings and hasattr(backbone, "embed_tokens") and isinstance(backbone.embed_tokens, nn.Embedding):
        q_emb = PackedInt4Embedding.from_embedding(
            backbone.embed_tokens,
            group_size=eff_embed_g,
            sentinel_ids=sentinel_ids,
            clip_grid=clip_grid,
        )
        backbone.embed_tokens = q_emb
        quantized_embeddings.append("embed_tokens")

    quantized_int8_linears: List[str] = []
    for mod_name, lin in plan_int8:
        q_mod = PackedInt8Linear.from_linear(lin)
        _set_submodule(backbone, mod_name, q_mod)
        quantized_int8_linears.append(mod_name)

    quantized_int4_linears: List[str] = []
    n_gptq_calibrated = 0
    for mod_name, lin in plan_int4:
        h_mat = hessians.get(mod_name)
        if h_mat is not None:
            n_gptq_calibrated += 1
        q_lin = PackedInt4Linear.from_linear(
            lin,
            group_size=group_size,
            clip_grid=clip_grid,
            hessian=h_mat,
            gptq_block_size=gptq_block_size,
            gptq_percdamp=gptq_percdamp,
        )
        _set_submodule(backbone, mod_name, q_lin)
        quantized_int4_linears.append(mod_name)

    hessians.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    after_stats = compute_module_storage_bytes(model)
    return {
        "format": QUANT_FORMAT_VERSION,
        "quant_preset": str(quant_preset),
        "gptq_calibrated": bool(n_gptq_calibrated > 0),
        "n_gptq_calibrated_linears": int(n_gptq_calibrated),
        "gptq_cal_items": int(min(len(cal_items), gptq_max_cal_items)) if cal_items else 0,
        "gptq_block_size": int(gptq_block_size),
        "gptq_percdamp": float(gptq_percdamp),
        "bits": 4,
        "group_size": int(group_size),
        "embed_group_size": int(eff_embed_g),
        "quantize_embeddings": bool(quantize_embeddings),
        "min_linear_features": int(min_linear_features),
        "clip_grid": list(float(x) for x in clip_grid),
        "sentinel_ids": list(sentinel_ids),
        "n_quantized_int4_linears": len(quantized_int4_linears),
        "n_quantized_int8_linears": len(quantized_int8_linears),
        "n_quantized_embeddings": len(quantized_embeddings),
        "n_skipped_bf16_linears": len(skipped_bf16),
        "quantized_int4_linears": quantized_int4_linears,
        "quantized_int8_linears": quantized_int8_linears,
        "quantized_embeddings": quantized_embeddings,
        "skipped_bf16_linears": skipped_bf16,
        "before_mb": before_stats["total_mb"],
        "after_mb": after_stats["total_mb"],
        "compression_ratio": round(
            before_stats["total_bytes"] / max(1, after_stats["total_bytes"]), 3
        ),
    }


def save_quantized_scry_checkpoint(
    model: Any,
    save_dir: str | Path,
    quant_meta: Dict[str, Any],
    extra_manifest: Optional[Dict[str, Any]] = None,
) -> Path:
    from dataclasses import asdict
    from safetensors.torch import save_file

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "backbone_config").mkdir(parents=True, exist_ok=True)

    model.lm.config.save_pretrained(out_dir / "backbone_config")
    if hasattr(model.tokenizer, "save_pretrained"):
        model.tokenizer.save_pretrained(out_dir / "tokenizer")

    cfg_dict = asdict(model.config)
    cfg_dict["sentinel_ids"] = list(model.config.sentinel_ids)
    with open(out_dir / "scry_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, indent=2)
    torch.save(model.heads.state_dict(), out_dir / "scry_heads.pt")

    bb_state: Dict[str, torch.Tensor] = {}
    for k, v in model.backbone.state_dict().items():
        bb_state[k] = v.detach().cpu().contiguous()
    weights_path = out_dir / "quantized_backbone.safetensors"
    save_file(bb_state, str(weights_path))

    module_specs: Dict[str, Dict[str, Any]] = {}
    for mod_name, mod in model.backbone.named_modules():
        if isinstance(mod, PackedInt4Linear):
            module_specs[mod_name] = {
                "type": "PackedInt4Linear",
                "in_features": mod.in_features,
                "out_features": mod.out_features,
                "group_size": mod.group_size,
                "has_bias": mod.bias is not None,
            }
        elif isinstance(mod, PackedInt8Linear):
            module_specs[mod_name] = {
                "type": "PackedInt8Linear",
                "in_features": mod.in_features,
                "out_features": mod.out_features,
                "has_bias": mod.bias is not None,
            }
        elif isinstance(mod, PackedInt4Embedding):
            module_specs[mod_name] = {
                "type": "PackedInt4Embedding",
                "num_embeddings": mod.num_embeddings,
                "embedding_dim": mod.embedding_dim,
                "group_size": mod.group_size,
                "padding_idx": mod.padding_idx,
                "sentinel_ids": [int(x) for x in mod.sentinel_ids.detach().cpu().tolist()],
            }

    qcfg = {
        **quant_meta,
        "weights_file": weights_path.name,
        "weights_bytes": int(weights_path.stat().st_size),
        "weights_mb": round(weights_path.stat().st_size / (1024.0 * 1024.0), 3),
        "module_specs": module_specs,
    }
    with open(out_dir / "quant_config.json", "w", encoding="utf-8") as f:
        json.dump(qcfg, f, indent=2)

    if extra_manifest is not None:
        manifest = {**extra_manifest, "quantization": "int4", "weights_mb": qcfg["weights_mb"]}
        with open(out_dir / "sdk_manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    return out_dir


def load_quantized_scry_checkpoint(
    ckpt_dir: str | Path,
    device: Optional[torch.device | str] = None,
    tokenizer: Optional[Any] = None,
    local_files_only: bool = True,
) -> Any:
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from scry.models.scry_model import ScryConfig, ScryModel
    from scry.models.tail_attention import get_qwen35_text_backbone
    from scry.models.tokens import SENTINEL_ID_LIST

    cdir = Path(ckpt_dir)
    qcfg = json.loads((cdir / "quant_config.json").read_text(encoding="utf-8"))
    if qcfg.get("format") != QUANT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported INT4 format {qcfg.get('format')!r} in {cdir} (expected {QUANT_FORMAT_VERSION!r})"
        )

    raw_cfg = json.loads((cdir / "scry_config.json").read_text(encoding="utf-8"))
    raw_cfg.pop("extra_meta", None)
    raw_cfg["sentinel_ids"] = tuple(int(x) for x in raw_cfg.get("sentinel_ids", SENTINEL_ID_LIST))
    cfg = ScryConfig(**raw_cfg)

    if tokenizer is None:
        tok_path = cdir / "tokenizer" if (cdir / "tokenizer").is_dir() else cfg.model_id
        tokenizer = AutoTokenizer.from_pretrained(
            str(tok_path), trust_remote_code=True, local_files_only=local_files_only
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

    hf_cfg = AutoConfig.from_pretrained(
        str(cdir / "backbone_config"), trust_remote_code=True, local_files_only=True
    )
    attn_impl = cfg.attn_implementation
    if cfg.order_mode == "block_diag_flex" and attn_impl == "flash_attention_2":
        attn_impl = "sdpa"
    hf_cfg._attn_implementation = attn_impl
    if hasattr(hf_cfg, "text_config") and hf_cfg.text_config is not None:
        hf_cfg.text_config._attn_implementation = attn_impl

    with torch.device("meta"):
        lm = AutoModelForCausalLM.from_config(hf_cfg, trust_remote_code=True)
    if hasattr(lm, "lm_head"):
        lm.lm_head = nn.Identity()

    backbone = get_qwen35_text_backbone(lm)
    module_specs: Dict[str, Dict[str, Any]] = qcfg["module_specs"]
    for mod_name, spec in module_specs.items():
        if spec["type"] == "PackedInt4Linear":
            q_mod: nn.Module = PackedInt4Linear(
                in_features=int(spec["in_features"]),
                out_features=int(spec["out_features"]),
                group_size=int(spec["group_size"]),
                has_bias=bool(spec["has_bias"]),
            )
        elif spec["type"] == "PackedInt8Linear":
            q_mod = PackedInt8Linear(
                in_features=int(spec["in_features"]),
                out_features=int(spec["out_features"]),
                has_bias=bool(spec["has_bias"]),
            )
        elif spec["type"] == "PackedInt4Embedding":
            q_mod = PackedInt4Embedding(
                num_embeddings=int(spec["num_embeddings"]),
                embedding_dim=int(spec["embedding_dim"]),
                group_size=int(spec["group_size"]),
                padding_idx=spec.get("padding_idx"),
                sentinel_ids=spec.get("sentinel_ids") or (),
            )
        else:
            raise ValueError(f"Unknown quantized module type {spec['type']!r} for {mod_name}")
        _set_submodule(backbone, mod_name, q_mod)

    lm.to_empty(device="cpu")
    # Non-persistent RoPE inv_freq buffers are omitted from safetensors and left uninitialized by to_empty().
    for mod in backbone.modules():
        if hasattr(mod, "inv_freq") and hasattr(mod, "config"):
            fresh_rope = type(mod)(mod.config)
            mod.register_buffer("inv_freq", fresh_rope.inv_freq.detach().clone(), persistent=False)
            if hasattr(mod, "original_inv_freq") and hasattr(fresh_rope, "original_inv_freq"):
                mod.register_buffer(
                    "original_inv_freq",
                    fresh_rope.original_inv_freq.detach().clone(),
                    persistent=False,
                )
            if hasattr(mod, "attention_scaling") and hasattr(fresh_rope, "attention_scaling"):
                mod.attention_scaling = fresh_rope.attention_scaling

    target_dev = str(device) if device is not None else "cpu"
    state_dict = load_file(str(cdir / qcfg["weights_file"]), device="cpu")
    missing, unexpected = backbone.load_state_dict(state_dict, strict=False, assign=True)
    real_missing = [k for k in missing if "inv_freq" not in k]
    if real_missing or unexpected:
        raise RuntimeError(
            f"INT4 state_dict mismatch loading {cdir}: missing={real_missing}, unexpected={unexpected}"
        )

    model = ScryModel(lm, tokenizer, cfg, init_sentinels=False)
    heads_state = torch.load(cdir / "scry_heads.pt", map_location="cpu", weights_only=True)
    heads_state.setdefault("suff_bias", torch.tensor(0.0, dtype=torch.float32))
    model.heads.load_state_dict(heads_state)
    if device is not None:
        model = model.to(torch.device(target_dev))
    model.eval()
    return model
