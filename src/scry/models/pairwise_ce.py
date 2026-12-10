from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scry.models.heads import compute_multi_positive_set_loss, select_dynamic_k
from scry.models.tail_attention import ensure_qwen35_cpu_fallback, get_qwen35_text_backbone
from scry.models.tokens import (
    SENTINEL_ID_LIST,
    extract_candidate_text,
    initialize_sentinel_embeddings,
)


def _is_offline_env() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip() in ("1", "true", "True") or (
        os.environ.get("TRANSFORMERS_OFFLINE", "").strip() in ("1", "true", "True")
    )


@dataclass
class PairwiseCEConfig:
    model_id: str = "Qwen/Qwen3.5-0.8B"
    max_cand_tokens: int = 256
    max_query_tokens: int = 128
    attn_implementation: str = "sdpa"
    sentinel_ids: Tuple[int, ...] = SENTINEL_ID_LIST
    min_dynamic_k: int = 2
    max_dynamic_k: int = 4

    def __post_init__(self) -> None:
        self.sentinel_ids = tuple(int(x) for x in self.sentinel_ids)


class PairwiseCEModel(nn.Module):
    DEFAULT_COMPILE_BUCKETS: Tuple[int, ...] = (128, 256, 384, 512, 640, 768)

    def __init__(
        self,
        backbone_lm: nn.Module,
        tokenizer: Any,
        config: PairwiseCEConfig,
        init_sentinels: bool = True,
    ) -> None:
        super().__init__()
        ensure_qwen35_cpu_fallback()
        self.config = config
        self.name = f"pairwise_ce_{Path(config.model_id).name}"
        self.tokenizer = tokenizer
        self.lm = backbone_lm
        self.backbone = get_qwen35_text_backbone(backbone_lm)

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
        self.score_token_id = int(self.config.sentinel_ids[0])

        text_cfg = getattr(self.backbone, "config", None) or getattr(
            self.lm.config, "text_config", self.lm.config
        )
        self.hidden_size = int(text_cfg.hidden_size)

        self.score_head = nn.Linear(self.hidden_size, 1)
        self.alpha_0 = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.alpha_1 = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.beta_0 = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        self.register_buffer("tau_sel", torch.tensor(0.5, dtype=torch.float32))

        self._q_sep_ids = [int(x) for x in tokenizer.encode("\n\nQuestion: ", add_special_tokens=False)]
        if not self._q_sep_ids:
            self._q_sep_ids = [int(getattr(tokenizer, "eos_token_id", 0) or 0)]

        self._compiled_core: Optional[Any] = None
        self._compile_buckets: Tuple[int, ...] = self.DEFAULT_COMPILE_BUCKETS
        self._compile_mode: Optional[str] = None

    @classmethod
    def from_pretrained(
        cls,
        config: PairwiseCEConfig,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device | str] = None,
        local_files_only: Optional[bool] = None,
    ) -> "PairwiseCEModel":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        offline = _is_offline_env() if local_files_only is None else bool(local_files_only)
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_id, trust_remote_code=True, local_files_only=offline
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        lm = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            dtype=dtype,
            attn_implementation=config.attn_implementation,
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

    def pack_pairs(
        self,
        question: str,
        candidates: Sequence[Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_ids = [
            int(x)
            for x in self.tokenizer.encode(question, add_special_tokens=False)[
                : self.config.max_query_tokens
            ]
        ]
        seqs: List[List[int]] = []
        last_pos: List[int] = []
        for cand in candidates:
            c_txt = extract_candidate_text(cand)
            c_ids = [
                int(x)
                for x in self.tokenizer.encode(c_txt, add_special_tokens=False)[
                    : self.config.max_cand_tokens
                ]
            ]
            seq = c_ids + self._q_sep_ids + q_ids + [self.score_token_id]
            seqs.append(seq)
            last_pos.append(len(seq) - 1)

        k_count = len(seqs)
        max_len = max((len(s) for s in seqs), default=1)
        input_ids = torch.full((k_count, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((k_count, max_len), dtype=torch.long)
        for i, seq in enumerate(seqs):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, : len(seq)] = 1
        return input_ids, attention_mask, torch.tensor(last_pos, dtype=torch.long)

    def _score_chunk_core(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        last_positions: torch.Tensor,
    ) -> torch.Tensor:
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        bsz = input_ids.shape[0]
        h_last = out.last_hidden_state[
            torch.arange(bsz, device=input_ids.device), last_positions, :
        ]
        return self.score_head(h_last.float()).squeeze(-1)

    def compile_for_inference(
        self,
        mode: str = "reduce-overhead",
        buckets: Sequence[int] = DEFAULT_COMPILE_BUCKETS,
    ) -> "PairwiseCEModel":
        self.eval()
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        torch._dynamo.config.accumulated_cache_size_limit = max(
            256, int(torch._dynamo.config.accumulated_cache_size_limit)
        )
        self._compile_buckets = tuple(sorted(int(b) for b in buckets))
        self._compile_mode = str(mode)

        def _static_pair_core(
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            last_positions: torch.Tensor,
        ) -> torch.Tensor:
            return self._score_chunk_core(input_ids, attention_mask, last_positions)

        self._compiled_core = torch.compile(_static_pair_core, mode=mode)
        return self

    def disable_compiled_inference(self) -> None:
        self._compiled_core = None
        self._compile_mode = None

    def _select_bucket_len(self, seq_len: int) -> int:
        for b in self._compile_buckets:
            if seq_len <= b:
                return b
        return ((seq_len + 127) // 128) * 128

    @torch.inference_mode()
    def warmup_compiled_buckets(
        self,
        bucket_lengths: Sequence[int],
        pair_batch_size: int = 20,
        n_iters: int = 3,
    ) -> None:
        if self._compiled_core is None:
            return
        dev = self.device
        bsz = int(pair_batch_size)
        bucket_inputs = []
        for blen in sorted({max(16, int(b)) for b in bucket_lengths}):
            b_ids = torch.ones((bsz, blen), dtype=torch.long, device=dev)
            b_ids[:, -1] = self.score_token_id
            b_am = torch.ones((bsz, blen), dtype=torch.long, device=dev)
            b_lp = torch.full((bsz,), blen - 1, dtype=torch.long, device=dev)
            bucket_inputs.append((b_ids, b_am, b_lp))

        # Compile Triton kernels eagerly and pause cyclic GC before CUDAGraph capture.
        for b_ids, b_am, b_lp in bucket_inputs:
            self._score_chunk_core(b_ids, b_am, b_lp)
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            for b_ids, b_am, b_lp in bucket_inputs:
                for _ in range(max(1, int(n_iters))):
                    self._compiled_core(b_ids, b_am, b_lp)
        finally:
            if gc_was_enabled:
                gc.enable()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def score_packed_pairs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        last_positions: torch.Tensor,
        pair_batch_size: int = 20,
        use_compiled: bool = False,
    ) -> torch.Tensor:
        n_pairs = int(input_ids.shape[0])
        scores_chunks: List[torch.Tensor] = []
        for start in range(0, n_pairs, max(1, int(pair_batch_size))):
            end = min(n_pairs, start + max(1, int(pair_batch_size)))
            ids_c = input_ids[start:end]
            am_c = attention_mask[start:end]
            lp_c = last_positions[start:end]
            if use_compiled and self._compiled_core is not None:
                seq_len = int(ids_c.shape[1])
                bucket_len = self._select_bucket_len(seq_len)
                pad_n = bucket_len - seq_len
                if pad_n > 0:
                    ids_c = F.pad(ids_c, (0, pad_n), value=self.pad_token_id)
                    am_c = F.pad(am_c, (0, pad_n), value=0)
                sc = self._compiled_core(ids_c, am_c, lp_c)
            else:
                has_pad = bool((am_c == 0).any())
                out = self.backbone(
                    input_ids=ids_c,
                    attention_mask=am_c if has_pad else None,
                    use_cache=False,
                    return_dict=True,
                )
                h_last = out.last_hidden_state[
                    torch.arange(end - start, device=ids_c.device), lp_c, :
                ]
                sc = self.score_head(h_last.float()).squeeze(-1)
            scores_chunks.append(sc)
        return torch.cat(scores_chunks, dim=0)

    def forward_pool_batch(
        self,
        items: Sequence[Dict[str, Any]],
        pair_batch_size: int = 20,
        margin: float = 1.0,
        margin_weight: float = 0.5,
        member_bce_weight: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        dev = self.device
        bsz = len(items)
        max_k = max(len(it["candidates"]) for it in items)

        cand_scores = torch.full((bsz, max_k), -1e4, device=dev, dtype=torch.float32)
        cand_valid_mask = torch.zeros((bsz, max_k), device=dev, dtype=torch.bool)
        gold_mask = torch.zeros((bsz, max_k), device=dev, dtype=torch.float32)

        for b, it in enumerate(items):
            cands = it["candidates"]
            k_b = len(cands)
            ids, am, lp = self.pack_pairs(it["question"], cands)
            sc = self.score_packed_pairs(
                ids.to(dev), am.to(dev), lp.to(dev), pair_batch_size=pair_batch_size
            )
            cand_scores[b, :k_b] = sc
            cand_valid_mask[b, :k_b] = True
            for g_idx in it.get("gold_indices", []):
                if 0 <= int(g_idx) < k_b:
                    gold_mask[b, int(g_idx)] = 1.0

        masked_sc = cand_scores.masked_fill(~cand_valid_mask, float("-inf"))
        max_sc = masked_sc.max(dim=-1, keepdim=True).values
        max_sc = torch.where(torch.isfinite(max_sc), max_sc, torch.zeros_like(max_sc))
        member_logits = self.alpha_0 * cand_scores + self.alpha_1 * (cand_scores - max_sc) + self.beta_0
        member_probs = torch.sigmoid(member_logits)

        loss_set, loss_listnet, loss_margin = compute_multi_positive_set_loss(
            cand_scores=cand_scores,
            gold_mask=gold_mask,
            cand_valid_mask=cand_valid_mask,
            margin=margin,
            margin_weight=margin_weight,
        )
        member_losses = [
            F.binary_cross_entropy_with_logits(
                member_logits[b, cand_valid_mask[b]], gold_mask[b, cand_valid_mask[b]]
            )
            for b in range(bsz)
            if cand_valid_mask[b].any()
        ]
        loss_member = torch.stack(member_losses).mean() if member_losses else (cand_scores.sum() * 0.0)
        total_loss = loss_set + float(member_bce_weight) * loss_member

        return {
            "loss": total_loss,
            "loss_listnet": loss_listnet,
            "loss_margin": loss_margin,
            "loss_member": loss_member,
            "cand_scores": cand_scores,
            "member_logits": member_logits,
            "member_probs": member_probs,
        }

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[Any],
        bm25: Optional[Any] = None,
        pair_batch_size: int = 20,
        use_compiled: bool = True,
    ) -> Dict[str, Any]:
        del bm25
        self.eval()
        dev = self.device
        ids, am, lp = self.pack_pairs(question, candidates)
        ids, am, lp = ids.to(dev), am.to(dev), lp.to(dev)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        sc_t = self.score_packed_pairs(
            ids, am, lp, pair_batch_size=pair_batch_size, use_compiled=use_compiled
        )
        max_sc = sc_t.max() if sc_t.numel() > 0 else sc_t.new_tensor(0.0)
        member_logits = self.alpha_0 * sc_t + self.alpha_1 * (sc_t - max_sc) + self.beta_0
        probs_t = torch.sigmoid(member_logits)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        latency_ms = 1000.0 * (time.perf_counter() - t0)

        scores = [float(x) for x in sc_t.detach().cpu().tolist()]
        probs = [float(x) for x in probs_t.detach().cpu().tolist()]
        tau_sel = float(self.tau_sel.detach().cpu().item())
        selected_dynamic = select_dynamic_k(
            scores=scores,
            probs=probs,
            tau_sel=tau_sel,
            min_k=self.config.min_dynamic_k,
            max_k=self.config.max_dynamic_k,
        )
        return {
            "scores": scores,
            "probs": probs,
            "selected_dynamic": selected_dynamic,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": float(latency_ms),
        }

    def save_checkpoint(self, save_dir: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_dict = asdict(self.config)
        cfg_dict["sentinel_ids"] = list(self.config.sentinel_ids)
        if extra_meta:
            cfg_dict["extra_meta"] = extra_meta
        with open(out_dir / "pairwise_ce_config.json", "w", encoding="utf-8") as f:
            json.dump(cfg_dict, f, indent=2)

        self.lm.save_pretrained(out_dir / "backbone")
        if hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(out_dir / "tokenizer")
        head_state = {
            "score_head": self.score_head.state_dict(),
            "alpha_0": self.alpha_0.detach().cpu(),
            "alpha_1": self.alpha_1.detach().cpu(),
            "beta_0": self.beta_0.detach().cpu(),
            "tau_sel": self.tau_sel.detach().cpu(),
        }
        torch.save(head_state, out_dir / "pairwise_ce_head.pt")
        return out_dir

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_dir: str | Path,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device | str] = None,
        local_files_only: bool = True,
    ) -> "PairwiseCEModel":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cdir = Path(ckpt_dir)
        with open(cdir / "pairwise_ce_config.json", "r", encoding="utf-8") as f:
            raw = json.load(f)
        raw.pop("extra_meta", None)
        raw["sentinel_ids"] = tuple(int(x) for x in raw.get("sentinel_ids", SENTINEL_ID_LIST))
        cfg = PairwiseCEConfig(**raw)

        tok_path = cdir / "tokenizer" if (cdir / "tokenizer").is_dir() else cfg.model_id
        tokenizer = AutoTokenizer.from_pretrained(
            str(tok_path), trust_remote_code=True, local_files_only=local_files_only
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        lm = AutoModelForCausalLM.from_pretrained(
            str(cdir / "backbone"),
            dtype=dtype,
            attn_implementation=cfg.attn_implementation,
            trust_remote_code=True,
            local_files_only=True,
        )
        model = cls(lm, tokenizer, cfg, init_sentinels=False)
        head_state = torch.load(cdir / "pairwise_ce_head.pt", map_location="cpu", weights_only=True)
        model.score_head.load_state_dict(head_state["score_head"])
        with torch.no_grad():
            model.alpha_0.copy_(head_state["alpha_0"])
            model.alpha_1.copy_(head_state["alpha_1"])
            model.beta_0.copy_(head_state["beta_0"])
            model.tau_sel.copy_(head_state["tau_sel"])
        if device is not None:
            model = model.to(device)
        return model
