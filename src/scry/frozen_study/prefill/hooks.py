from __future__ import annotations

import types
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from scry.frozen_study.config import is_offline_mode, resolve_model_id
from scry.frozen_study.prefill.cache import apply_rope, repeat_kv_generic


def load_model_and_tokenizer(
    model_tag: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    local_files_only: bool | None = None,
) -> Tuple[Any, Any, str]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = resolve_model_id(model_tag)
    offline = is_offline_mode() if local_files_only is None else bool(local_files_only)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=offline)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, trust_remote_code=True, local_files_only=offline
        )
        .to(device)
        .eval()
    )
    return model, tok, model_id


def get_qwen35_layers(model: Any) -> Tuple[List[Tuple[int, Any]], List[Tuple[int, Any]]]:
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5GatedDeltaNet

    full_layers = [
        (i, l.self_attn)
        for i, l in enumerate(model.model.layers)
        if isinstance(getattr(l, "self_attn", None), Qwen3_5Attention)
    ]
    gdn_layers = [
        (i, l.linear_attn)
        for i, l in enumerate(model.model.layers)
        if isinstance(getattr(l, "linear_attn", None), Qwen3_5GatedDeltaNet)
    ]
    return full_layers, gdn_layers


def get_attention_layers(model: Any, is_qwen35: bool = False) -> List[Tuple[int, Any]]:
    if is_qwen35:
        full_layers, _ = get_qwen35_layers(model)
        return full_layers
    return [
        (i, l.self_attn)
        for i, l in enumerate(model.model.layers)
        if hasattr(l, "self_attn")
    ]


@torch.inference_mode()
def capture_c_qmax_branch(
    model: Any,
    cache: Any,
    ids_br: Sequence[int],
    snap_len: int,
    qs_r: int,
    qe_r: int,
    p_idx_t: torch.Tensor,
    attn_layers: Sequence[Tuple[int, Any]],
    device: torch.device,
    is_qwen35: bool = True,
    return_raw_mass: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor | None]:
    branch_cache = cache
    layer_indices = [i for i, _ in attn_layers]
    cap_qm: Dict[int, torch.Tensor] = {}
    cap_mass: Dict[int, torch.Tensor] = {}
    orig_fwds: Dict[int, Any] = {}

    if is_qwen35:
        try:
            from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv
        except ImportError:
            apply_rotary_pos_emb, repeat_kv = apply_rope, repeat_kv_generic

        def _mw_qwen(l_idx: int, orig_fn: Any):
            def _w(
                self_attn,
                hidden_states,
                position_embeddings,
                attention_mask=None,
                cache=None,
                **kwargs,
            ):
                call_kwargs = dict(kwargs)
                if cache is not None:
                    call_kwargs["cache"] = cache
                out_f = orig_fn(
                    hidden_states,
                    position_embeddings,
                    attention_mask=attention_mask,
                    **call_kwargs,
                )
                input_shape = hidden_states.shape[:-1]
                hd = self_attn.head_dim
                q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*input_shape, -1, hd * 2), 2, dim=-1)
                q_s = self_attn.q_norm(q_s).transpose(1, 2)
                cos, sin = position_embeddings
                q_s, _ = apply_rotary_pos_emb(q_s, q_s, cos, sin)
                active_cache = cache if cache is not None else branch_cache
                k_full = active_cache.layers[l_idx].keys
                k_rep = repeat_kv(k_full, self_attn.num_key_value_groups)
                logits = (torch.matmul(q_s[0, :, qs_r:qe_r, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                q_abs = torch.arange(snap_len + qs_r, snap_len + qe_r, device=logits.device).unsqueeze(1)
                k_abs = torch.arange(k_full.shape[2], device=logits.device).unsqueeze(0)
                logits = logits.masked_fill(k_abs > q_abs, -1e9)
                attn_p = F.softmax(logits, dim=-1)[:, :, p_idx_t]
                cap_qm[l_idx] = attn_p.max(dim=1).values.detach().cpu()
                if return_raw_mass:
                    cap_mass[l_idx] = attn_p.sum(dim=-1).mean(dim=-1).detach().cpu()
                return out_f

            return _w

        for l_idx, mod in attn_layers:
            orig_fwds[l_idx] = mod.forward
            mod.forward = types.MethodType(_mw_qwen(l_idx, orig_fwds[l_idx]), mod)
    else:
        def _mw_gqa(l_idx: int, orig_fn: Any):
            def _w(self_attn, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
                call_kwargs = dict(kwargs)
                if cache is not None:
                    call_kwargs["cache"] = cache
                out_f = orig_fn(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    **call_kwargs,
                )
                input_shape = hidden_states.shape[:-1]
                hd = self_attn.head_dim
                q_s = self_attn.q_proj(hidden_states).view(*input_shape, -1, hd).transpose(1, 2)
                cos, sin = position_embeddings
                q_s, _ = apply_rope(q_s, q_s, cos, sin)
                active_cache = cache if cache is not None else branch_cache
                k_full = active_cache.layers[l_idx].keys
                k_rep = repeat_kv_generic(k_full, self_attn.num_key_value_groups)
                logits = (torch.matmul(q_s[0, :, qs_r:qe_r, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                q_abs = torch.arange(snap_len + qs_r, snap_len + qe_r, device=logits.device).unsqueeze(1)
                k_abs = torch.arange(k_full.shape[2], device=logits.device).unsqueeze(0)
                logits = logits.masked_fill(k_abs > q_abs, -1e9)
                attn_p = F.softmax(logits, dim=-1)[:, :, p_idx_t]
                cap_qm[l_idx] = attn_p.max(dim=1).values.detach().cpu()
                if return_raw_mass:
                    cap_mass[l_idx] = attn_p.sum(dim=-1).mean(dim=-1).detach().cpu()
                return out_f

            return _w

        for l_idx, mod in attn_layers:
            orig_fwds[l_idx] = mod.forward
            mod.forward = types.MethodType(_mw_gqa(l_idx, orig_fwds[l_idx]), mod)

    try:
        _ = model.model(
            input_ids=torch.tensor([list(ids_br)], dtype=torch.long, device=device),
            cache=cache,
            cache_position=torch.arange(snap_len, snap_len + len(ids_br), device=device),
            use_cache=True,
            return_dict=True,
        )
    finally:
        for l_idx, mod in attn_layers:
            mod.forward = orig_fwds[l_idx]

    r_qm = torch.cat([cap_qm[l] for l in layer_indices], dim=0)
    r_qm = r_qm / r_qm.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    raw_mass = torch.cat([cap_mass[l] for l in layer_indices], dim=0) if return_raw_mass else None
    return r_qm, raw_mass
