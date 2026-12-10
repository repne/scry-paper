from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


def _l2norm_fp32(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


@torch.inference_mode()
def pure_fp32_forward_gdn(
    q_s: torch.Tensor,
    k_s: torch.Tensor,
    v_s: torch.Tensor,
    g_s: torch.Tensor,
    b_s: torch.Tensor,
) -> torch.Tensor:
    L, H_k, d_k = k_s.shape
    H_v, d_v = v_s.shape[1], v_s.shape[2]
    q = q_s.float()
    k = k_s.float()
    v = v_s.float()
    g = g_s.float()
    beta = b_s.float()
    # Qwen3.5-4B/9B use 2:1 value-to-key head grouping in GDN layers.
    if H_v != H_k:
        rep = H_v // H_k
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)
    q = _l2norm_fp32(q, dim=-1) / math.sqrt(float(d_k))
    k = _l2norm_fp32(k, dim=-1)
    state = torch.zeros((H_v, d_k, d_v), dtype=torch.float32, device=v.device)
    out = torch.empty((L, H_v, d_v), dtype=torch.float32, device=v.device)
    for t in range(L):
        state = state * g[t].exp()[:, None, None]
        kt = k[t]
        kv_mem = (state * kt.unsqueeze(-1)).sum(dim=-2)
        delta = (v[t] - kv_mem) * beta[t].unsqueeze(-1)
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        out[t] = (state * q[t].unsqueeze(-1)).sum(dim=-2)
    return out


@torch.inference_mode()
def compute_gdn_exact_q_to_p_weights(
    q_seq: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    g_seq: torch.Tensor,
    beta_seq: torch.Tensor,
    q_positions: Sequence[int],
    p_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Propagate the backward GDN adjoint w <- alpha_p * (w - c_p * k_p) in O(L * d_k) time.

    Recovers exact value-contribution weights c(q, p) such that o_q = sum_{p <= q} c(q, p) v_p.
    """
    L, H_k, d_k = k_seq.shape
    H_v = v_seq.shape[1]
    rep = H_v // H_k
    q_f = _l2norm_fp32(q_seq.float(), dim=-1) / math.sqrt(float(d_k))
    k_f = _l2norm_fp32(k_seq.float(), dim=-1)
    if rep > 1:
        q_f = q_f.repeat_interleave(rep, dim=1)
        k_f = k_f.repeat_interleave(rep, dim=1)
    alpha = g_seq.float().exp()
    beta = beta_seq.float()

    q_pos_list = [int(x) for x in q_positions]
    nq = len(q_pos_list)
    max_q = max(q_pos_list)

    w = torch.zeros((H_v, nq, d_k), dtype=torch.float32, device=k_f.device)
    c_full = torch.zeros((H_v, nq, max_q + 1), dtype=torch.float32, device=k_f.device)

    q_ht = q_f.transpose(0, 1).contiguous()
    k_ht = k_f.transpose(0, 1).contiguous()
    a_ht = alpha.transpose(0, 1).contiguous()
    b_ht = beta.transpose(0, 1).contiguous()

    activate_at: Dict[int, List[int]] = {}
    for qi, qp in enumerate(q_pos_list):
        activate_at.setdefault(qp, []).append(qi)

    for p in range(max_q, -1, -1):
        if p in activate_at:
            for qi in activate_at[p]:
                w[:, qi, :] = q_ht[:, p, :]
        kp = k_ht[:, p, :]
        dot = (w * kp.unsqueeze(1)).sum(dim=-1)
        bp = b_ht[:, p].unsqueeze(1)
        cp = bp * dot
        c_full[:, :, p] = cp
        ap = a_ht[:, p].unsqueeze(1).unsqueeze(2)
        w = ap * (w - cp.unsqueeze(-1) * kp.unsqueeze(1))

    v_norm_full = v_seq.float().norm(dim=-1).transpose(0, 1)
    if p_indices is not None:
        return c_full[:, :, p_indices], v_norm_full[:, p_indices]
    return c_full, v_norm_full


def causal_conv1d_compat(
    conv1d: torch.nn.Conv1d,
    x: torch.Tensor,
    conv_state: Optional[torch.Tensor] = None,
    layer_idx: Optional[int] = None,
    activation: str = "silu",
) -> torch.Tensor:
    if conv_state is None:
        try:
            from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_forward

            return causal_conv1d_forward(conv1d, x, None, layer_idx, activation=activation)
        except ImportError:
            pass

    k_size = int(conv1d.weight.shape[-1])
    if conv_state is not None:
        pad_left = conv_state[:, :, -(k_size - 1) :].to(dtype=x.dtype, device=x.device)
    else:
        pad_left = torch.zeros((x.shape[0], x.shape[1], k_size - 1), dtype=x.dtype, device=x.device)
    conv_in = torch.cat([pad_left, x], dim=-1)
    out = F.conv1d(conv_in, conv1d.weight, conv1d.bias, groups=x.shape[1], padding=0)
    if activation in ("silu", "swish"):
        out = F.silu(out)
    return out


def extract_gdn_qkvgb_from_module(
    mod: Any,
    hidden_states: torch.Tensor,
    cache: Any = None,
    attention_mask: Optional[torch.Tensor] = None,
    conv_state_in: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, _ = hidden_states.shape
    mixed_qkv = mod.in_proj_qkv(hidden_states).transpose(1, 2)
    b = mod.in_proj_b(hidden_states)
    a = mod.in_proj_a(hidden_states)
    mixed_qkv = causal_conv1d_compat(
        mod.conv1d,
        mixed_qkv,
        conv_state=conv_state_in,
        layer_idx=getattr(mod, "layer_idx", None),
        activation=getattr(mod, "activation", "silu"),
    ).transpose(1, 2)
    query, key, value = torch.split(mixed_qkv, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
    query = query.reshape(bsz, seq_len, -1, mod.head_k_dim)[0]
    key = key.reshape(bsz, seq_len, -1, mod.head_k_dim)[0]
    value = value.reshape(bsz, seq_len, -1, mod.head_v_dim)[0]
    beta = b.sigmoid()[0]
    g = (-mod.A_log.float().exp() * F.softplus(a.float() + mod.dt_bias))[0]
    return query, key, value, g, beta
