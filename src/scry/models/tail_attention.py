from __future__ import annotations

import types
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5 import modeling_qwen3_5 as _qwen35_mod
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    apply_rotary_pos_emb,
    eager_attention_forward,
    repeat_kv,
)

_CPU_FALLBACK_INSTALLED = False


def ensure_qwen35_cpu_fallback() -> None:
    # transformers>=5.24 dispatches causal_conv1d / fla CUDA kernels whenever
    # installed, which fails on CPU tensors unless we unwrap __wrapped__ here.
    global _CPU_FALLBACK_INSTALLED
    if _CPU_FALLBACK_INSTALLED:
        return
    for fn_name in (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
    ):
        orig_fn = getattr(_qwen35_mod, fn_name, None)
        if orig_fn is None:
            continue
        ref_fn = orig_fn
        while hasattr(ref_fn, "__wrapped__"):
            ref_fn = ref_fn.__wrapped__
        if ref_fn is orig_fn:
            continue

        def _make_dispatch(cuda_fn: Callable[..., Any], cpu_fn: Callable[..., Any]) -> Callable[..., Any]:
            def _dispatch(first_tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                if isinstance(first_tensor, torch.Tensor) and not first_tensor.is_cuda:
                    return cpu_fn(first_tensor, *args, **kwargs)
                return cuda_fn(first_tensor, *args, **kwargs)

            return _dispatch

        setattr(_qwen35_mod, fn_name, _make_dispatch(orig_fn, ref_fn))
    _CPU_FALLBACK_INSTALLED = True


def get_qwen35_text_backbone(model: nn.Module) -> nn.Module:
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        inner = inner.language_model
    if not hasattr(inner, "layers"):
        raise ValueError(f"Could not locate transformer layers on {type(model).__name__}")
    return inner


def discover_qwen35_full_attn_layers(model: nn.Module) -> List[Tuple[int, Qwen3_5Attention]]:
    backbone = get_qwen35_text_backbone(model)
    full_layers: List[Tuple[int, Qwen3_5Attention]] = []
    for idx, layer in enumerate(backbone.layers):
        attn = getattr(layer, "self_attn", None)
        if isinstance(attn, Qwen3_5Attention):
            full_layers.append((idx, attn))
    if not full_layers:
        raise ValueError("No Qwen3_5Attention FullAttn layers found in model")
    return full_layers


def compute_tail_attention_from_qk(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    num_key_value_groups: int,
    scaling: float,
    tail_positions: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact O(L) FP32 softmax attention from tail sentinel positions over [0..L-1]."""
    bsz, h_q, seq_len, head_dim = query_states.shape
    r_len = int(tail_positions.shape[1])

    gather_idx = tail_positions.view(bsz, 1, r_len, 1).expand(bsz, h_q, r_len, head_dim)
    q_tail = torch.gather(query_states, dim=2, index=gather_idx)
    k_rep = repeat_kv(key_states, num_key_value_groups)

    logits = torch.matmul(q_tail.float(), k_rep.float().transpose(-2, -1)) * float(scaling)

    k_abs = torch.arange(seq_len, device=logits.device, dtype=tail_positions.dtype).view(1, 1, 1, seq_len)
    q_abs = tail_positions.view(bsz, 1, r_len, 1)
    disallowed = k_abs > q_abs  # intra-tail causal mask

    if attention_mask_2d is not None:
        pad_mask = (attention_mask_2d == 0).view(bsz, 1, 1, seq_len)
        disallowed = disallowed | pad_mask

    logits = logits.masked_fill(disallowed, float("-inf"))
    return F.softmax(logits, dim=-1, dtype=torch.float32)


def compute_tail_attention_from_hidden(
    self_attn: Qwen3_5Attention,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    tail_positions: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    bsz, seq_len, hidden_size = hidden_states.shape
    r_len = int(tail_positions.shape[1])
    hd = self_attn.head_dim

    h_idx = tail_positions.view(bsz, r_len, 1).expand(bsz, r_len, hidden_size)
    h_tail = torch.gather(hidden_states, dim=1, index=h_idx)

    # Qwen3.5 packs the sigmoid output gate into q_proj (2 * head_dim per head).
    q_raw = self_attn.q_proj(h_tail)
    q_s, _ = torch.chunk(q_raw.view(bsz, r_len, -1, hd * 2), 2, dim=-1)
    k_all = self_attn.k_proj(hidden_states).view(bsz, seq_len, -1, hd)

    q_s = self_attn.q_norm(q_s).transpose(1, 2)
    k_all = self_attn.k_norm(k_all).transpose(1, 2)

    cos, sin = position_embeddings
    rot_dim = int(cos.shape[-1])
    if cos.shape[0] == 1 and bsz > 1:
        cos_b = cos.expand(bsz, seq_len, rot_dim)
        sin_b = sin.expand(bsz, seq_len, rot_dim)
    else:
        cos_b, sin_b = cos, sin
    rope_idx = tail_positions.view(bsz, r_len, 1).expand(bsz, r_len, rot_dim)
    cos_tail = torch.gather(cos_b, dim=1, index=rope_idx)
    sin_tail = torch.gather(sin_b, dim=1, index=rope_idx)

    q_s, _ = apply_rotary_pos_emb(q_s, q_s, cos_tail, sin_tail)
    _, k_all = apply_rotary_pos_emb(k_all, k_all, cos_b, sin_b)

    k_rep = repeat_kv(k_all, self_attn.num_key_value_groups)
    logits = torch.matmul(q_s.float(), k_rep.float().transpose(-2, -1)) * float(self_attn.scaling)

    k_abs = torch.arange(seq_len, device=logits.device, dtype=tail_positions.dtype).view(1, 1, 1, seq_len)
    q_abs = tail_positions.view(bsz, 1, r_len, 1)
    disallowed = k_abs > q_abs  # intra-tail causal mask
    if attention_mask_2d is not None:
        disallowed = disallowed | (attention_mask_2d == 0).view(bsz, 1, 1, seq_len)
    logits = logits.masked_fill(disallowed, float("-inf"))
    return F.softmax(logits, dim=-1, dtype=torch.float32)


def renormalize_tail_attention(
    attn_tail_layers: Sequence[torch.Tensor],
    cand_token_mask: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Max-pool over the 4 tail sentinels and renormalize over candidate spans
    # so prompt delimiters and the repeated query cannot act as attention sinks.
    attn_all = torch.cat(list(attn_tail_layers), dim=1)
    a_qmax_full = attn_all.max(dim=2).values
    mask = cand_token_mask.unsqueeze(1).to(dtype=a_qmax_full.dtype)
    a_cand = a_qmax_full * mask
    denom = a_cand.sum(dim=-1, keepdim=True) + float(eps)
    r = a_cand / denom
    return r, a_cand


def build_block_diag_4d_mask(
    token_to_cand: torch.Tensor,
    query_starts: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    # Restricts candidate tokens to intra-passage causal attention while letting
    # trailing query + sentinel tokens attend globally. Separators and pad tokens
    # self-attend on the diagonal to prevent cross-passage leakage and all-inf NaNs.
    bsz, seq_len = token_to_cand.shape
    device = token_to_cand.device
    pos = torch.arange(seq_len, device=device)
    causal = pos.view(1, seq_len, 1) >= pos.view(1, 1, seq_len)
    eye = torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0)

    q_cand = token_to_cand.unsqueeze(2)
    k_cand = token_to_cand.unsqueeze(1)
    same_cand = (q_cand >= 0) & (q_cand == k_cand) & causal

    is_global_q = pos.view(1, seq_len, 1) >= query_starts.view(bsz, 1, 1)
    global_allow = is_global_q & causal

    is_sep = (~is_global_q) & (q_cand < 0)
    sep_allow = is_sep & eye

    allowed = same_cand | global_allow | sep_allow

    if attention_mask_2d is not None:
        valid_q = (attention_mask_2d > 0).view(bsz, seq_len, 1)
        valid_k = (attention_mask_2d > 0).view(bsz, 1, seq_len)
        allowed = (allowed & valid_q & valid_k) | ((~valid_q) & eye)

    min_val = torch.finfo(dtype).min
    mask_4d = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=dtype)
    mask_4d = mask_4d.masked_fill(~allowed.unsqueeze(1), min_val)
    return mask_4d


def build_block_diag_attention_mapping(
    token_to_cand: torch.Tensor,
    query_starts: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor],
    dtype: torch.dtype,
    attn_implementation: str = "sdpa",
) -> Dict[str, Any]:
    full_mask: Any = None
    if attn_implementation == "flex_attention" and token_to_cand.is_cuda:
        try:
            from torch.nn.attention.flex_attention import create_block_mask

            bsz, seq_len = token_to_cand.shape
            t2c = token_to_cand
            qst = query_starts
            am2d = attention_mask_2d

            def _mask_mod(b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor):
                causal = q_idx >= kv_idx
                qc = t2c[b, q_idx]
                kc = t2c[b, kv_idx]
                same_cand = (qc >= 0) & (qc == kc) & causal
                is_glob = q_idx >= qst[b]
                glob_allow = is_glob & causal
                sep_allow = (~is_glob) & (qc < 0) & (q_idx == kv_idx)
                allow = same_cand | glob_allow | sep_allow
                if am2d is not None:
                    vq = am2d[b, q_idx] > 0
                    vk = am2d[b, kv_idx] > 0
                    allow = (allow & vq & vk) | ((~vq) & (q_idx == kv_idx))
                return allow

            full_mask = create_block_mask(
                _mask_mod, B=bsz, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=token_to_cand.device
            )
        except Exception:
            full_mask = None

    if full_mask is None:
        full_mask = build_block_diag_4d_mask(
            token_to_cand=token_to_cand,
            query_starts=query_starts,
            attention_mask_2d=attention_mask_2d,
            dtype=dtype,
        )

    # GDN linear-attention layers take the 2D mask directly without a .item() sync.
    return {"full_attention": full_mask, "linear_attention": attention_mask_2d}


@dataclass
class TailAttentionCollector:
    full_layer_indices: List[int]
    num_attention_heads: int
    head_dim: int
    active: bool = False
    tail_positions: Optional[torch.Tensor] = None
    attention_mask_2d: Optional[torch.Tensor] = None
    captured: List[Optional[torch.Tensor]] = field(default_factory=list)
    _orig_forwards: Dict[int, Callable[..., Any]] = field(default_factory=dict, repr=False)
    _modules: Dict[int, Qwen3_5Attention] = field(default_factory=dict, repr=False)

    @property
    def num_full_layers(self) -> int:
        return len(self.full_layer_indices)

    @property
    def total_heads(self) -> int:
        return len(self.full_layer_indices) * self.num_attention_heads

    @classmethod
    def attach(cls, model: nn.Module) -> "TailAttentionCollector":
        full_layers = discover_qwen35_full_attn_layers(model)
        first_attn = full_layers[0][1]
        num_heads = int(first_attn.config.num_attention_heads)
        head_dim = int(first_attn.head_dim)
        collector = cls(
            full_layer_indices=[idx for idx, _ in full_layers],
            num_attention_heads=num_heads,
            head_dim=head_dim,
            captured=[None] * len(full_layers),
        )

        for slot_idx, (layer_idx, attn_mod) in enumerate(full_layers):
            collector._modules[layer_idx] = attn_mod
            collector._orig_forwards[layer_idx] = attn_mod.forward
            attn_mod.forward = types.MethodType(
                cls._make_wrapped_forward(collector, slot_idx),
                attn_mod,
            )
        return collector

    @staticmethod
    def _make_wrapped_forward(collector: "TailAttentionCollector", slot_idx: int) -> Callable[..., Any]:
        def _wrapped_forward(
            self_attn: Qwen3_5Attention,
            hidden_states: torch.Tensor,
            position_embeddings: Tuple[torch.Tensor, torch.Tensor],
            attention_mask: Optional[torch.Tensor],
            cache: Any = None,
            **kwargs: Any,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self_attn.head_dim)

            query_states, gate = torch.chunk(
                self_attn.q_proj(hidden_states).view(*input_shape, -1, self_attn.head_dim * 2),
                2,
                dim=-1,
            )
            gate = gate.reshape(*input_shape, -1)

            query_states = self_attn.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
            key_states = self_attn.k_norm(self_attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            if cache is None and "past_key_values" in kwargs:
                cache = kwargs.pop("past_key_values")
            if cache is not None:
                key_states, value_states = cache.update(
                    key_states, value_states, self_attn.layer_idx, kwargs=kwargs
                )

            if collector.active and collector.tail_positions is not None:
                collector.captured[slot_idx] = compute_tail_attention_from_qk(
                    query_states=query_states,
                    key_states=key_states,
                    num_key_value_groups=self_attn.num_key_value_groups,
                    scaling=self_attn.scaling,
                    tail_positions=collector.tail_positions,
                    attention_mask_2d=collector.attention_mask_2d,
                )

            attention_interface: Callable[..., Any] = ALL_ATTENTION_FUNCTIONS.get_interface(
                self_attn.config._attn_implementation, eager_attention_forward
            )
            attn_output, attn_weights = attention_interface(
                self_attn,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self_attn.training else self_attn.attention_dropout,
                scaling=self_attn.scaling,
                **kwargs,
            )

            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = attn_output * torch.sigmoid(gate)
            attn_output = self_attn.o_proj(attn_output)
            return attn_output, attn_weights

        return _wrapped_forward

    def begin(
        self,
        tail_positions: torch.Tensor,
        attention_mask_2d: Optional[torch.Tensor] = None,
    ) -> None:
        self.tail_positions = tail_positions
        self.attention_mask_2d = attention_mask_2d
        self.captured = [None] * len(self.full_layer_indices)
        self.active = True

    def finish(self) -> List[torch.Tensor]:
        self.active = False
        self.tail_positions = None
        self.attention_mask_2d = None
        out: List[torch.Tensor] = []
        for idx, t in zip(self.full_layer_indices, self.captured):
            if t is None:
                raise RuntimeError(f"FullAttn layer {idx} did not record tail attention")
            out.append(t)
        self.captured = [None] * len(self.full_layer_indices)
        return out

    def detach(self) -> None:
        self.active = False
        for layer_idx, orig_fn in self._orig_forwards.items():
            self._modules[layer_idx].forward = orig_fn
        self._orig_forwards.clear()
        self._modules.clear()
