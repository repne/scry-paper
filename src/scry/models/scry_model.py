from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scry.models.decoders import (
    ADA_CFG,
    GLR_BM25,
    decode_glr_spans_per_candidate,
    extract_adasparse_kept,
)
from scry.models.heads import ScryHeadOutputs, ScryHeads, select_dynamic_k
from scry.models.tail_attention import (
    TailAttentionCollector,
    build_block_diag_attention_mapping,
    ensure_qwen35_cpu_fallback,
    get_qwen35_text_backbone,
    renormalize_tail_attention,
)
from scry.models.tokens import (
    SENTINEL_ID_LIST,
    TAIL_IDX_SUFF,
    VALID_ORDER_MODES,
    ScryInputPacker,
    collate_packed_pools,
    initialize_sentinel_embeddings,
)


def _is_offline_env() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip() in ("1", "true", "True") or (
        os.environ.get("TRANSFORMERS_OFFLINE", "").strip() in ("1", "true", "True")
    )


@dataclass
class ScryConfig:
    model_id: str = "Qwen/Qwen3.5-0.8B"
    order_mode: str = "standard"
    ablation_1a_layer_staged: bool = False
    top_m: int = 8
    pool_tau: float = 1.0
    suff_hidden_dim: int = 256
    suff_dropout: float = 0.1
    max_cand_tokens: int = 256
    max_query_tokens: int = 128
    attn_implementation: str = "sdpa"
    sentinel_ids: Tuple[int, ...] = SENTINEL_ID_LIST
    min_dynamic_k: int = 2
    max_dynamic_k: int = 4

    def __post_init__(self) -> None:
        if self.order_mode not in VALID_ORDER_MODES:
            raise ValueError(
                f"Invalid order_mode={self.order_mode!r}; expected one of {VALID_ORDER_MODES}"
            )
        self.sentinel_ids = tuple(int(x) for x in self.sentinel_ids)


class ScryModel(nn.Module):
    """Zero-decode multi-hop retrieval controller built on Qwen3.5."""

    DEFAULT_COMPILE_BUCKETS: Tuple[int, ...] = (512, 1024, 1536, 2048, 2560, 3072, 4096, 6144, 8192)

    def __init__(
        self,
        backbone_lm: nn.Module,
        tokenizer: Any,
        config: ScryConfig,
        init_sentinels: bool = True,
    ) -> None:
        super().__init__()
        ensure_qwen35_cpu_fallback()
        self.config = config
        self.name = f"scry_{Path(config.model_id).name}_{config.order_mode}"
        self.tokenizer = tokenizer
        self.lm = backbone_lm
        self.backbone = get_qwen35_text_backbone(backbone_lm)

        # Recomputing forward under activation checkpointing would double-fire the
        # TailAttentionCollector hooks during backward; full BF16 fits in ~17 GB.
        if hasattr(self.lm, "activation_checkpointing_disable"):
            self.lm.activation_checkpointing_disable()
        elif hasattr(self.lm, "gradient_checkpointing_disable"):
            self.lm.gradient_checkpointing_disable()
        if hasattr(self.backbone, "gradient_checkpointing"):
            self.backbone.gradient_checkpointing = False
        if hasattr(self.lm, "config"):
            self.lm.config.use_cache = False

        if init_sentinels:
            sentinel_ids = initialize_sentinel_embeddings(
                self.lm, tokenizer, sentinel_ids=config.sentinel_ids
            )
        else:
            sentinel_ids = tuple(int(x) for x in config.sentinel_ids)
        self.config.sentinel_ids = sentinel_ids

        self.collector = TailAttentionCollector.attach(self.lm)

        text_cfg = getattr(self.backbone, "config", None) or getattr(self.lm.config, "text_config", self.lm.config)
        self.hidden_size = int(text_cfg.hidden_size)
        self.vocab_size = int(text_cfg.vocab_size)

        self.heads = ScryHeads(
            hidden_size=self.hidden_size,
            num_full_layers=self.collector.num_full_layers,
            num_heads_per_layer=self.collector.num_attention_heads,
            top_m=config.top_m,
            pool_tau=config.pool_tau,
            suff_hidden_dim=config.suff_hidden_dim,
            suff_dropout=config.suff_dropout,
            ablation_1a_layer_staged=config.ablation_1a_layer_staged,
        )

        self.packer = ScryInputPacker(
            tokenizer=tokenizer,
            sentinel_ids=self.config.sentinel_ids,
            order_mode=config.order_mode,
            max_cand_tokens=config.max_cand_tokens,
            max_query_tokens=config.max_query_tokens,
        )

        # Isolate compiled cores by batch size (bs=1 fast vs bs=2 bidir) so CUDA graphs don't collide.
        self.bidir_ensemble: bool = False
        self._compiled_cores: Dict[int, Any] = {}
        self._compile_buckets: Tuple[int, ...] = self.DEFAULT_COMPILE_BUCKETS
        self._compile_mode: Optional[str] = None

    @property
    def _compiled_core(self) -> Optional[Any]:
        return self._compiled_cores.get(1)

    @classmethod
    def from_pretrained(
        cls,
        config: ScryConfig,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device | str] = None,
        local_files_only: Optional[bool] = None,
    ) -> "ScryModel":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        offline = _is_offline_env() if local_files_only is None else bool(local_files_only)
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_id,
            trust_remote_code=True,
            local_files_only=offline,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        attn_impl = config.attn_implementation
        if config.order_mode == "block_diag_flex" and attn_impl == "flash_attention_2":
            attn_impl = "sdpa"

        lm = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            dtype=dtype,
            attn_implementation=attn_impl,
            trust_remote_code=True,
            local_files_only=offline,
        )
        model = cls(lm, tokenizer, config, init_sentinels=True)
        if device is not None:
            model = model.to(device)
        return model

    @property
    def pad_token_id(self) -> int:
        pid = getattr(self.tokenizer, "pad_token_id", None)
        if pid is None:
            pid = getattr(self.tokenizer, "eos_token_id", 0)
        return int(pid or 0)

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    @property
    def backbone_dtype(self) -> torch.dtype:
        return next(self.backbone.parameters()).dtype

    def _run_backbone_core(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        tail_positions: torch.Tensor,
        cand_token_mask: torch.Tensor,
        token_to_cand: Optional[torch.Tensor] = None,
        query_starts: Optional[torch.Tensor] = None,
        order_mode: Optional[str] = None,
        pass_mask_directly: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        mode = order_mode or self.config.order_mode
        if mode == "block_diag_flex":
            if token_to_cand is None or query_starts is None:
                raise ValueError("block_diag_flex requires token_to_cand and query_starts")
            model_attn_mask: Any = build_block_diag_attention_mapping(
                token_to_cand=token_to_cand,
                query_starts=query_starts,
                attention_mask_2d=attention_mask,
                dtype=self.backbone_dtype,
                attn_implementation=self.config.attn_implementation,
            )
        elif pass_mask_directly:
            # Avoid .any() host sync inside torch.compile / CUDAGraph capture.
            model_attn_mask = attention_mask
        else:
            if attention_mask is not None and bool((attention_mask == 0).any()):
                model_attn_mask = attention_mask
            else:
                model_attn_mask = None

        self.collector.begin(tail_positions=tail_positions, attention_mask_2d=attention_mask)
        try:
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=model_attn_mask,
                use_cache=False,
                return_dict=True,
            )
            attn_tail_layers = self.collector.finish()
        except Exception:
            self.collector.active = False
            raise

        last_hidden = outputs.last_hidden_state
        bsz = last_hidden.shape[0]
        suff_pos = tail_positions[:, TAIL_IDX_SUFF]
        batch_idx = torch.arange(bsz, device=last_hidden.device)
        h_suff = last_hidden[batch_idx, suff_pos, :]

        r, _ = renormalize_tail_attention(attn_tail_layers, cand_token_mask)
        return r, h_suff, attn_tail_layers

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cand_token_mask: torch.Tensor,
        tail_positions: torch.Tensor,
        cand_spans: Sequence[Sequence[Tuple[int, int]]],
        cand_valid_mask: torch.Tensor,
        token_to_cand: Optional[torch.Tensor] = None,
        query_starts: Optional[torch.Tensor] = None,
        gold_mask: Optional[torch.Tensor] = None,
        gold_hop_orders: Optional[Sequence[Sequence[int]]] = None,
        sufficient: Optional[torch.Tensor] = None,
        bridge_token_labels: Optional[torch.Tensor] = None,
        has_bridge_span: Optional[torch.Tensor] = None,
        order_mode: Optional[str] = None,
        return_attn_tail: bool = False,
        loss_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        r, h_suff, attn_tail_layers = self._run_backbone_core(
            input_ids=input_ids,
            attention_mask=attention_mask,
            tail_positions=tail_positions,
            cand_token_mask=cand_token_mask,
            token_to_cand=token_to_cand,
            query_starts=query_starts,
            order_mode=order_mode,
        )

        head_out: ScryHeadOutputs = self.heads(
            r=r,
            h_suff=h_suff,
            cand_token_mask=cand_token_mask,
            cand_spans=cand_spans,
            cand_valid_mask=cand_valid_mask,
        )

        result: Dict[str, Any] = {
            "r": r,
            "h_suff": h_suff,
            "s_t": head_out.s_t,
            "cand_scores": head_out.cand_scores,
            "member_logits": head_out.member_logits,
            "member_probs": head_out.member_probs,
            "suff_logits": head_out.suff_logits,
            "suff_probs": head_out.suff_probs,
            "span_logits": head_out.span_logits,
            "per_head_entropy": head_out.per_head_entropy,
            "per_head_top2_mass": head_out.per_head_top2_mass,
            "sorted_top6_scores": head_out.sorted_top6_scores,
            "head_outputs": head_out,
        }
        if return_attn_tail:
            result["attn_tail_layers"] = attn_tail_layers

        if gold_mask is not None:
            bsz = input_ids.shape[0]
            if sufficient is None:
                sufficient = torch.full((bsz,), -1.0, device=input_ids.device, dtype=torch.float32)
            if bridge_token_labels is None:
                bridge_token_labels = torch.zeros_like(cand_token_mask, dtype=torch.float32)
            if has_bridge_span is None:
                has_bridge_span = torch.zeros((bsz,), device=input_ids.device, dtype=torch.bool)
            losses = self.heads.compute_losses(
                outputs=head_out,
                gold_mask=gold_mask,
                cand_valid_mask=cand_valid_mask,
                sufficient=sufficient,
                cand_token_mask=cand_token_mask,
                bridge_token_labels=bridge_token_labels,
                has_bridge_span=has_bridge_span,
                gold_hop_orders=gold_hop_orders,
                **(loss_kwargs or {}),
            )
            result.update(losses)
        return result

    def _make_compiled_core(self, mode: str) -> Any:
        if self.config.order_mode == "block_diag_flex":
            def _static_core_bd(
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                tail_positions: torch.Tensor,
                cand_token_mask: torch.Tensor,
                token_to_cand: torch.Tensor,
                query_starts: torch.Tensor,
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                r, h_suff, _ = self._run_backbone_core(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    tail_positions=tail_positions,
                    cand_token_mask=cand_token_mask,
                    token_to_cand=token_to_cand,
                    query_starts=query_starts,
                    order_mode="block_diag_flex",
                    pass_mask_directly=True,
                )
                return r, h_suff

            return torch.compile(_static_core_bd, mode=mode)

        def _static_core(
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            tail_positions: torch.Tensor,
            cand_token_mask: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            r, h_suff, _ = self._run_backbone_core(
                input_ids=input_ids,
                attention_mask=attention_mask,
                tail_positions=tail_positions,
                cand_token_mask=cand_token_mask,
                order_mode=self.config.order_mode,
                pass_mask_directly=True,
            )
            return r, h_suff

        return torch.compile(_static_core, mode=mode)

    def compile_for_inference(
        self,
        mode: str = "reduce-overhead",
        buckets: Sequence[int] = DEFAULT_COMPILE_BUCKETS,
        batch_sizes: Sequence[int] = (1, 2),
    ) -> "ScryModel":
        self.eval()
        # Hybrid GDN + FullAttn masks across multiple length buckets exceed Dynamo's default limit of 8.
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        torch._dynamo.config.accumulated_cache_size_limit = max(
            256, int(torch._dynamo.config.accumulated_cache_size_limit)
        )
        self._compile_buckets = tuple(sorted(int(b) for b in buckets))
        self._compile_mode = str(mode)
        self._compiled_cores = {int(bsz): self._make_compiled_core(mode) for bsz in batch_sizes}
        return self

    @torch.inference_mode()
    def warmup_compiled_buckets(
        self,
        bucket_lengths: Sequence[int],
        batch_size: int = 1,
        n_iters: int = 3,
    ) -> None:
        compiled_fn = self._compiled_cores.get(int(batch_size))
        if compiled_fn is None:
            return
        dev = self.device
        bsz = int(batch_size)
        sorted_buckets = sorted({max(16, int(b)) for b in bucket_lengths})

        bucket_inputs = []
        for blen in sorted_buckets:
            b_ids = torch.full((bsz, blen), self.pad_token_id, dtype=torch.long, device=dev)
            b_ids[:, : blen - 4] = 1
            b_ids[:, blen - 4 :] = torch.tensor(self.config.sentinel_ids, dtype=torch.long, device=dev)
            b_am = torch.ones((bsz, blen), dtype=torch.long, device=dev)
            b_tp = (
                torch.arange(blen - 4, blen, dtype=torch.long, device=dev)
                .unsqueeze(0)
                .expand(bsz, 4)
                .contiguous()
            )
            b_cm = torch.zeros((bsz, blen), dtype=torch.bool, device=dev)
            b_cm[:, : max(1, blen - 12)] = True
            if self.config.order_mode == "block_diag_flex":
                b_t2c = torch.full((bsz, blen), -1, dtype=torch.long, device=dev)
                b_t2c[:, : max(1, blen - 12)] = 0
                b_qst = torch.full((bsz,), max(1, blen - 12), dtype=torch.long, device=dev)
                bucket_inputs.append((b_ids, b_am, b_tp, b_cm, b_t2c, b_qst))
            else:
                bucket_inputs.append((b_ids, b_am, b_tp, b_cm))

        # Warm Triton GDN / conv1d kernels eagerly and flush GC first so CompiledKernel.__del__
        # never calls cuModuleUnload mid-CUDA-graph capture.
        for inp in bucket_inputs:
            if self.config.order_mode == "block_diag_flex":
                b_ids, b_am, b_tp, b_cm, b_t2c, b_qst = inp
                self._run_backbone_core(
                    b_ids, b_am, b_tp, b_cm,
                    token_to_cand=b_t2c, query_starts=b_qst,
                    order_mode="block_diag_flex", pass_mask_directly=True,
                )
            else:
                b_ids, b_am, b_tp, b_cm = inp
                self._run_backbone_core(
                    b_ids, b_am, b_tp, b_cm,
                    order_mode=self.config.order_mode, pass_mask_directly=True,
                )
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            for inp in bucket_inputs:
                for _ in range(max(1, int(n_iters))):
                    compiled_fn(*inp)
        finally:
            if gc_was_enabled:
                gc.enable()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def disable_compiled_inference(self) -> None:
        self._compiled_cores.clear()
        self._compile_mode = None

    def _select_bucket_len(self, seq_len: int) -> int:
        for b in self._compile_buckets:
            if seq_len <= b:
                return b
        return ((seq_len + 511) // 512) * 512

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[Any],
        bm25: Optional[Any] = None,
        use_compiled: bool = True,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        bidir_ensemble: Optional[bool] = None,
    ) -> Dict[str, Any]:
        self.eval()
        dev = self.device
        use_bidir = self.bidir_ensemble if bidir_ensemble is None else bool(bidir_ensemble)
        k_count = len(candidates)

        if use_bidir and k_count >= 1:
            packed_fwd = self.packer.pack_inference(question, candidates, perm=list(range(k_count)))
            packed_rev = self.packer.pack_inference(
                question, candidates, perm=list(range(k_count - 1, -1, -1))
            )
            batch = collate_packed_pools([packed_fwd, packed_rev], pad_token_id=self.pad_token_id)
            packed = packed_fwd
            bsz = 2
        else:
            packed = self.packer.pack_inference(question, candidates)
            packed_rev = None
            batch = collate_packed_pools([packed], pad_token_id=self.pad_token_id)
            bsz = 1

        seq_len = int(batch["input_ids"].shape[1])
        input_ids = batch["input_ids"].to(dev)
        attention_mask = batch["attention_mask"].to(dev)
        cand_token_mask = batch["cand_token_mask"].to(dev)
        tail_positions = batch["tail_positions"].to(dev)
        cand_valid_mask = batch["cand_valid_mask"].to(dev)
        token_to_cand = batch["token_to_cand"].to(dev)
        query_starts = batch["query_starts"].to(dev)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        compiled_fn = self._compiled_cores.get(bsz) if use_compiled else None
        if compiled_fn is not None:
            bucket_len = self._select_bucket_len(seq_len)
            pad_n = bucket_len - seq_len
            if pad_n > 0:
                b_ids = F.pad(input_ids, (0, pad_n), value=self.pad_token_id)
                b_am = F.pad(attention_mask, (0, pad_n), value=0)
                b_cm = F.pad(cand_token_mask, (0, pad_n), value=False)
                b_t2c = F.pad(token_to_cand, (0, pad_n), value=-1)
            else:
                b_ids, b_am, b_cm, b_t2c = input_ids, attention_mask, cand_token_mask, token_to_cand

            if self.config.order_mode == "block_diag_flex":
                r_full, h_suff = compiled_fn(
                    b_ids, b_am, tail_positions, b_cm, b_t2c, query_starts
                )
            else:
                r_full, h_suff = compiled_fn(b_ids, b_am, tail_positions, b_cm)
            r = r_full[:, :, :seq_len]
        else:
            r, h_suff, _ = self._run_backbone_core(
                input_ids=input_ids,
                attention_mask=attention_mask,
                tail_positions=tail_positions,
                cand_token_mask=cand_token_mask,
                token_to_cand=token_to_cand,
                query_starts=query_starts,
            )

        head_out = self.heads(
            r=r,
            h_suff=h_suff,
            cand_token_mask=cand_token_mask,
            cand_spans=batch["cand_spans"],
            cand_valid_mask=cand_valid_mask,
        )

        if use_bidir and bsz == 2:
            # Align reversed pass (row 1) back to forward candidate order (row 0) before averaging.
            s_fwd = head_out.cand_scores[0, :k_count]
            s_rev = torch.flip(head_out.cand_scores[1, :k_count], dims=[0])
            cand_scores_avg = 0.5 * (s_fwd + s_rev)
            max_sc = (
                cand_scores_avg.max()
                if cand_scores_avg.numel() > 0
                else cand_scores_avg.new_tensor(0.0)
            )
            member_logits_avg = (
                self.heads.alpha_0 * cand_scores_avg
                + self.heads.alpha_1 * (cand_scores_avg - max_sc)
                + self.heads.beta_0
            )
            member_probs_avg = torch.sigmoid(member_logits_avg)

            suff_logit_t = 0.5 * (head_out.suff_logits[0] + head_out.suff_logits[1])
            temp = self.heads.suff_temperature.clamp(min=1e-3)
            p_suff_t = torch.sigmoid((suff_logit_t + self.heads.suff_bias) / temp)

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            latency_ms = 1000.0 * (time.perf_counter() - t0)

            scores = [float(x) for x in cand_scores_avg.detach().cpu().tolist()]
            probs = [float(x) for x in member_probs_avg.detach().cpu().tolist()]
            p_suff = float(p_suff_t.detach().cpu().item())
            suff_logit = float(suff_logit_t.detach().cpu().item())
        else:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            latency_ms = 1000.0 * (time.perf_counter() - t0)

            scores = [float(x) for x in head_out.cand_scores[0].detach().cpu().tolist()]
            probs = [float(x) for x in head_out.member_probs[0].detach().cpu().tolist()]
            p_suff = float(head_out.suff_probs[0].detach().cpu().item())
            suff_logit = float(head_out.suff_logits[0].detach().cpu().item())

        tau_sel = float(self.heads.tau_sel.detach().cpu().item())
        tau_stop = float(self.heads.tau_stop.detach().cpu().item())
        stop_search = bool(p_suff >= tau_stop)

        selected_dynamic = select_dynamic_k(
            scores=scores,
            probs=probs,
            tau_sel=tau_sel,
            min_k=self.config.min_dynamic_k,
            max_k=self.config.max_dynamic_k,
        )

        sel_texts: List[str] = []
        sel_cs_list: List[List[Tuple[int, int]]] = []
        sel_span_chunks: List[torch.Tensor] = []

        if use_bidir and bsz == 2 and packed_rev is not None:
            span_fwd = head_out.span_logits[0].detach().float().cpu()
            span_rev = head_out.span_logits[1].detach().float().cpu()
            for c_idx in selected_dynamic:
                s0, e0 = packed.cand_token_spans[c_idx]
                s1, e1 = packed_rev.cand_token_spans[k_count - 1 - c_idx]
                sel_texts.append(packed.cand_texts[c_idx])
                sel_cs_list.append(packed.cand_char_spans[c_idx])
                n_tok = min(max(0, e0 - s0), max(0, e1 - s1))
                if n_tok > 0:
                    sel_span_chunks.append(0.5 * (span_fwd[s0 : s0 + n_tok] + span_rev[s1 : s1 + n_tok]))
                else:
                    sel_span_chunks.append(torch.zeros((0,), dtype=torch.float32))
        else:
            span_row = head_out.span_logits[0].detach().float().cpu()
            for c_idx in selected_dynamic:
                s_idx, e_idx = packed.cand_token_spans[c_idx]
                sel_texts.append(packed.cand_texts[c_idx])
                sel_cs_list.append(packed.cand_char_spans[c_idx])
                if e_idx > s_idx:
                    sel_span_chunks.append(span_row[s_idx:e_idx])
                else:
                    sel_span_chunks.append(torch.zeros((0,), dtype=torch.float32))

        sel_attn_list: List[np.ndarray] = []
        chunk_lens = [int(ch.numel()) for ch in sel_span_chunks]
        if sum(chunk_lens) > 0:
            cat_logits = torch.cat([ch for ch in sel_span_chunks if ch.numel() > 0], dim=0)
            cat_attn = F.softmax(cat_logits, dim=-1).numpy().astype(np.float32)
            offset = 0
            for ln in chunk_lens:
                if ln > 0:
                    sel_attn_list.append(cat_attn[offset : offset + ln])
                    offset += ln
                else:
                    sel_attn_list.append(np.zeros((0,), dtype=np.float32))
        else:
            sel_attn_list = [np.zeros((0,), dtype=np.float32) for _ in chunk_lens]

        ada_params = dict(ADA_CFG)
        if ada_cfg:
            ada_params.update(ada_cfg)
        kept_terms, _, _ = extract_adasparse_kept(
            question=question,
            p_texts=sel_texts,
            cs_list=sel_cs_list,
            attn_list=sel_attn_list,
            bm25=bm25,
            k_max=int(ada_params["k_max"]),
            alpha_mass=float(ada_params["alpha_mass"]),
            tau_rel=float(ada_params["tau_rel"]),
            w_right=int(ada_params["w_right"]),
            exclude_q=bool(ada_params["exclude_q"]),
        )

        glr_params = dict(GLR_BM25)
        if glr_cfg:
            glr_params.update(glr_cfg)
        raw_spans = decode_glr_spans_per_candidate(
            p_texts=sel_texts,
            cs_list=sel_cs_list,
            attn_list=sel_attn_list,
            cand_indices=list(range(len(selected_dynamic))),
            tau0=float(glr_params["tau0"]),
            beta_open=float(glr_params["beta_open"]),
            beta_len=float(glr_params["beta_len"]),
            max_len=int(glr_params["max_len"]),
            w_right_pre=int(glr_params["w_right_pre"]),
        )
        spans: List[Dict[str, Any]] = []
        for sp in raw_spans:
            sp_mapped = dict(sp)
            sp_mapped["cand_idx"] = int(selected_dynamic[int(sp["cand_idx"])])
            spans.append(sp_mapped)

        return {
            "scores": scores,
            "probs": probs,
            "selected_dynamic": selected_dynamic,
            "p_sufficient": p_suff,
            "suff_logit": suff_logit,
            "stop_search": stop_search,
            "bridge_terms": kept_terms,
            "spans": spans,
            "latency_ms": float(latency_ms),
        }

    def save_checkpoint(self, save_dir: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_dict = asdict(self.config)
        cfg_dict["sentinel_ids"] = list(self.config.sentinel_ids)
        if extra_meta:
            cfg_dict["extra_meta"] = extra_meta
        with open(out_dir / "scry_config.json", "w", encoding="utf-8") as f:
            json.dump(cfg_dict, f, indent=2)

        self.lm.save_pretrained(out_dir / "backbone")
        if hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(out_dir / "tokenizer")
        torch.save(self.heads.state_dict(), out_dir / "scry_heads.pt")
        return out_dir

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_dir: str | Path,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device | str] = None,
        local_files_only: bool = True,
    ) -> "ScryModel":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cdir = Path(ckpt_dir)
        with open(cdir / "scry_config.json", "r", encoding="utf-8") as f:
            raw = json.load(f)
        raw.pop("extra_meta", None)
        raw["sentinel_ids"] = tuple(int(x) for x in raw.get("sentinel_ids", SENTINEL_ID_LIST))
        cfg = ScryConfig(**raw)

        tok_path = cdir / "tokenizer" if (cdir / "tokenizer").is_dir() else cfg.model_id
        tokenizer = AutoTokenizer.from_pretrained(
            str(tok_path), trust_remote_code=True, local_files_only=local_files_only
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        attn_impl = cfg.attn_implementation
        if cfg.order_mode == "block_diag_flex" and attn_impl == "flash_attention_2":
            attn_impl = "sdpa"

        lm = AutoModelForCausalLM.from_pretrained(
            str(cdir / "backbone"),
            dtype=dtype,
            attn_implementation=attn_impl,
            trust_remote_code=True,
            local_files_only=True,
        )
        model = cls(lm, tokenizer, cfg, init_sentinels=False)
        heads_state = torch.load(cdir / "scry_heads.pt", map_location="cpu", weights_only=True)
        # Early T-only checkpoints predate 2-param Platt scaling and omit suff_bias.
        heads_state.setdefault("suff_bias", torch.tensor(0.0, dtype=torch.float32))
        model.heads.load_state_dict(heads_state)
        if device is not None:
            model = model.to(device)
        return model
