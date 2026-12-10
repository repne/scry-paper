from __future__ import annotations

import hashlib
import math
import re
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scry.config import get_ckpt_dir, get_frozen_weights_dir
from scry.data.adasparse import ADA_CFG, extract_adasparse_kept
from scry.data.bm25 import FastSparseBM25, score_pool_bm25
from scry.eval.answerer import FEWSHOT_D2B, get_chat_parts, get_stop_ids, is_offline_mode
from scry.eval.metrics import select_topk_indices

DEFAULT_QWEN4B_PROBE_PATH = get_frozen_weights_dir() / "qwen35_4b_standalone_129_chathdr.pt"
EXPECTED_QWEN4B_PROBE_SHA256 = "82d81c6ff379738b0b9e54ab7dfee510dc14ab6318a999de3f07613659dfded8"
DEFAULT_QWEN4B_G2B_CKPT = get_ckpt_dir("frozen_study") / "g2b_second_read_lora_qwen35_4b.pt"


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class BM25PoolPredictor:
    name = "bm25"

    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[FastSparseBM25] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        scores = score_pool_bm25(question, candidates)
        ms = 1000.0 * (time.perf_counter() - t0)
        return {
            "scores": scores,
            "probs": None,
            "selected_dynamic": None,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": ms,
        }


class BGEM3PoolPredictor:
    name = "bge_m3"

    def __init__(
        self,
        model_id: str = "BAAI/bge-m3",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        max_length: int = 512,
        local_files_only: Optional[bool] = None,
    ):
        from transformers import AutoModel, AutoTokenizer

        self.model_id = model_id
        self.device = torch.device(device)
        self.max_length = int(max_length)
        offline = is_offline_mode() if local_files_only is None else bool(local_files_only)
        self.tok = AutoTokenizer.from_pretrained(model_id, local_files_only=offline)
        self.model = (
            AutoModel.from_pretrained(model_id, dtype=dtype, local_files_only=offline)
            .to(self.device)
            .eval()
        )

    @torch.inference_mode()
    def encode_texts(self, texts: Sequence[str], batch_size: int = 128, max_length: Optional[int] = None) -> np.ndarray:
        ml = int(max_length or self.max_length)
        embs: List[np.ndarray] = []
        for st in range(0, len(texts), batch_size):
            batch = list(texts[st : st + batch_size])
            enc = self.tok(
                batch,
                padding=True,
                truncation=True,
                max_length=ml,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**enc).last_hidden_state[:, 0]
            out = F.normalize(out.float(), p=2, dim=-1)
            embs.append(out.cpu().numpy())
        return np.vstack(embs) if embs else np.zeros((0, 1024), dtype=np.float32)

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[FastSparseBM25] = None,
    ) -> Dict[str, Any]:
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        all_texts = [question] + list(candidates)
        enc = self.tok(
            all_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        emb = F.normalize(self.model(**enc).last_hidden_state[:, 0].float(), p=2, dim=-1)
        sims = (emb[1:] @ emb[0]).cpu().tolist()
        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)
        return {
            "scores": [float(s) for s in sims],
            "probs": None,
            "selected_dynamic": None,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": ms,
        }


class BGERerankerV2M3Predictor:
    name = "bge_reranker_v2_m3"

    def __init__(
        self,
        model_id: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        max_length: int = 512,
        batch_size: int = 20,
        compile_model: bool = False,
        local_files_only: Optional[bool] = None,
    ):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_id = model_id
        self.device = torch.device(device)
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        offline = is_offline_mode() if local_files_only is None else bool(local_files_only)
        self.tok = AutoTokenizer.from_pretrained(model_id, local_files_only=offline)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model_id, dtype=dtype, local_files_only=offline)
            .to(self.device)
            .eval()
        )
        if compile_model:
            self.model = torch.compile(self.model, mode="default", dynamic=True)
            self.name = "bge_reranker_v2_m3_compiled"
        self.compile_model = bool(compile_model)

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[FastSparseBM25] = None,
    ) -> Dict[str, Any]:
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        scores: List[float] = []
        raw_probs: List[float] = []
        n = len(candidates)
        pad_mult = 64 if self.compile_model else None
        for st in range(0, n, self.batch_size):
            chunk = list(candidates[st : st + self.batch_size])
            pairs = [[question, c] for c in chunk]
            enc = self.tok(
                pairs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                pad_to_multiple_of=pad_mult,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc, return_dict=True).logits.view(-1).float()
            pr = torch.sigmoid(logits)
            scores.extend(logits.cpu().tolist())
            raw_probs.extend(pr.cpu().tolist())
        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)
        return {
            "scores": [float(s) for s in scores],
            "probs": None,
            "raw_probs": [float(p) for p in raw_probs],
            "selected_dynamic": None,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": ms,
        }


class JinaRerankerV3Predictor:
    name = "jina_reranker_v3"

    def __init__(
        self,
        model_id: str = "jinaai/jina-reranker-v3",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        max_doc_length: int = 512,
        compile_model: bool = False,
        local_files_only: Optional[bool] = None,
    ):
        from transformers import AutoModel, AutoTokenizer

        self.model_id = model_id
        self.device = torch.device(device)
        self.max_doc_length = int(max_doc_length)
        offline = is_offline_mode() if local_files_only is None else bool(local_files_only)
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=offline)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.unk_token or self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = (
            AutoModel.from_pretrained(
                model_id,
                dtype=dtype,
                trust_remote_code=True,
                local_files_only=offline,
            )
            .to(self.device)
            .eval()
        )
        self.model._tokenizer = self.tok
        self.model.lm_head = nn.Identity()
        self.compile_model = bool(compile_model)
        self._compiled_backbone = None
        if compile_model:
            self._compiled_backbone = torch.compile(self.model.model, mode="default", dynamic=True)
            self.name = "jina_reranker_v3_compiled"

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[FastSparseBM25] = None,
    ) -> Dict[str, Any]:
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        if self._compiled_backbone is not None:
            q_tr, docs_tr, _, _ = self.model._truncate_texts(
                question, list(candidates), max_query_length=512, max_doc_length=self.max_doc_length
            )
            from importlib import import_module

            mod = import_module(self.model.__class__.__module__)
            prompt = mod.format_docs_prompts_func(
                q_tr,
                docs_tr,
                instruction=None,
                special_tokens=self.model.special_tokens,
                no_thinking=True,
            )
            batch = self.tok(
                text=[prompt],
                padding=True,
                padding_side="left",
                pad_to_multiple_of=128,
                return_tensors="pt",
            ).to(self.device)
            input_ids = batch["input_ids"]
            outputs = self._compiled_backbone(
                input_ids=input_ids,
                attention_mask=batch.get("attention_mask"),
                use_cache=False,
            )
            hidden_states = outputs.last_hidden_state
            bsz, _, dim = hidden_states.shape
            q_mask = torch.eq(input_ids, self.model.query_embed_token_id)
            d_mask = torch.eq(input_ids, self.model.doc_embed_token_id)
            doc_embeds = self.model.projector(hidden_states[d_mask].view(bsz, -1, dim))
            query_embeds = self.model.projector(hidden_states[q_mask].unsqueeze(1))
            scores_t = F.cosine_similarity(doc_embeds, query_embeds.expand_as(doc_embeds), dim=-1).view(-1)
            scores = scores_t.float().cpu().tolist()
        else:
            res = self.model.rerank(
                question,
                list(candidates),
                top_n=len(candidates),
                max_doc_length=self.max_doc_length,
            )
            scores = [0.0] * len(candidates)
            for r in res:
                scores[int(r["index"])] = float(r["relevance_score"])
        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)
        return {
            "scores": scores,
            "probs": None,
            "selected_dynamic": None,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": ms,
        }


class _ToggleLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / float(rank)
        self.enabled = True
        in_f, out_f = base.in_features, base.out_features
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.zeros(rank, in_f, device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
        return out + delta.to(out.dtype)


class Frozen4BPrefillPredictor:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-4B",
        device: str = "cuda:0",
        mode: str = "frozen_b2",
        probe_path: Optional[Path] = None,
        g2b_ckpt_path: Optional[Path] = None,
        snip_words: int = 120,
        local_files_only: Optional[bool] = None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

        assert mode in ("frozen_b2", "g2b_qk_lora", "g2b_qonly_branch"), f"Unknown mode: {mode}"
        self.model_id = model_id
        self.device = torch.device(device)
        self.mode = mode
        self.name = f"qwen35_4b_{mode}"
        self.snip_words = int(snip_words)
        offline = is_offline_mode() if local_files_only is None else bool(local_files_only)

        p_path = Path(probe_path) if probe_path else DEFAULT_QWEN4B_PROBE_PATH
        if not p_path.exists():
            raise FileNotFoundError(f"Frozen 4B probe weights not found: {p_path}")
        actual_sha = _sha256_file(p_path)
        if actual_sha != EXPECTED_QWEN4B_PROBE_SHA256:
            raise RuntimeError(
                f"SHA-256 mismatch for {p_path.name}: expected {EXPECTED_QWEN4B_PROBE_SHA256}, got {actual_sha}"
            )
        self.hm_frozen: Dict[str, Any] = torch.load(p_path, map_location="cpu", weights_only=False)
        self.w_init = torch.tensor(np.asarray(self.hm_frozen["w"], dtype=np.float32), device=self.device)
        self.b_init = float(self.hm_frozen.get("b", 0.0))
        self.mu_t = torch.tensor(np.asarray(self.hm_frozen["mean"], dtype=np.float32), device=self.device)
        self.sd_t = torch.tensor(np.asarray(self.hm_frozen["std"], dtype=np.float32), device=self.device).clamp(min=1e-6)
        self.use_log = bool(self.hm_frozen.get("use_log", True))

        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=offline)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                trust_remote_code=True,
                local_files_only=offline,
            )
            .to(self.device)
            .eval()
        )
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.user_hdr, self.asst_hdr, _ = get_chat_parts(self.tok, model_id)
        self.full_layers: List[Tuple[int, Any]] = [
            (i, l.self_attn)
            for i, l in enumerate(self.model.model.layers)
            if isinstance(getattr(l, "self_attn", None), Qwen3_5Attention)
        ]

        self.lora_q: Dict[int, _ToggleLoRALinear] = {}
        self.lora_k: Dict[int, _ToggleLoRALinear] = {}
        self.head_w = self.w_init.clone()
        self.temp_scale = 1.0
        if mode in ("g2b_qk_lora", "g2b_qonly_branch"):
            g2b_p = Path(g2b_ckpt_path) if g2b_ckpt_path else DEFAULT_QWEN4B_G2B_CKPT
            if not g2b_p.exists():
                raise FileNotFoundError(f"G2b checkpoint not found: {g2b_p}")
            ckpt = torch.load(g2b_p, map_location="cpu", weights_only=False)
            best_state = ckpt["best_state"]
            params: List[nn.Parameter] = []
            for l_idx, mod in self.full_layers:
                lq = _ToggleLoRALinear(mod.q_proj, rank=4, alpha=8.0)
                lk = _ToggleLoRALinear(mod.k_proj, rank=4, alpha=8.0)
                mod.q_proj = lq
                mod.k_proj = lk
                self.lora_q[l_idx] = lq
                self.lora_k[l_idx] = lk
                params.extend([lq.lora_a, lq.lora_b, lk.lora_a, lk.lora_b])
            assert len(best_state) == len(params) + 2, f"G2b state len mismatch: {len(best_state)} vs {len(params) + 2}"
            with torch.no_grad():
                for idx_p, p in enumerate(params):
                    p.copy_(best_state[idx_p].to(self.device))
                self.head_w = best_state[len(params)].to(self.device, dtype=torch.float32)
                self.temp_scale = float(best_state[len(params) + 1].item())

    def set_mode(self, mode: str) -> None:
        assert mode in ("frozen_b2", "g2b_qk_lora", "g2b_qonly_branch")
        if mode != "frozen_b2" and not self.lora_q:
            raise RuntimeError("LoRA layers not initialized; instantiate with mode='g2b_qk_lora' first.")
        self.mode = mode
        self.name = f"qwen35_4b_{mode}"

    def _build_unrooted_prompt(self, candidates: Sequence[str], question: str) -> Tuple[str, List[Tuple[int, int]], int]:
        full_str = f"{self.user_hdr}{FEWSHOT_D2B}Candidate passages:"
        cand_char_ranges: List[Tuple[int, int]] = []
        for ci, txt_c in enumerate(candidates, start=1):
            snip = " ".join(str(txt_c).split()[: self.snip_words]) if self.snip_words > 0 else str(txt_c)
            hdr = f"\n(C{ci}) "
            st = len(full_str) + len(hdr)
            full_str += hdr + snip
            cand_char_ranges.append((st, len(full_str)))
        q_cs = len(full_str) + len("\n\nQuestion: ")
        full_str += f"\n\nQuestion: {question}"
        return full_str, cand_char_ranges, q_cs

    def _build_anchored_b2_prompt(
        self,
        p1_pair_texts: Sequence[str],
        candidates: Sequence[str],
        question: str,
        snip_words: int = 52,
    ) -> Tuple[str, List[Tuple[int, int]], int]:
        pre = (
            f"{self.user_hdr}{FEWSHOT_D2B}Reference passages:\n"
            f"[1] {p1_pair_texts[0]}\n[2] {p1_pair_texts[1]}\nCandidate passages:"
        )
        full_str = pre
        cand_char_ranges: List[Tuple[int, int]] = []
        for ci, txt_c in enumerate(candidates, start=1):
            snip = " ".join(str(txt_c).split()[:snip_words]) if snip_words > 0 else str(txt_c)
            hdr = f"\n(C{ci}) "
            st = len(full_str) + len(hdr)
            full_str += hdr + snip
            cand_char_ranges.append((st, len(full_str)))
        q_cs = len(full_str) + len("\n\nQuestion: ")
        full_str += f"\n\nQuestion: {question}"
        return full_str, cand_char_ranges, q_cs

    @torch.inference_mode()
    def _score_prompt_candidates(
        self,
        full_str: str,
        cand_char_ranges: Sequence[Tuple[int, int]],
        q_cs: int,
    ) -> Tuple[List[float], List[np.ndarray], List[List[Tuple[int, int]]]]:
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

        enc = self.tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        cand_tidx: List[List[int]] = [[] for _ in cand_char_ranges]
        cand_csl: List[List[Tuple[int, int]]] = [[] for _ in cand_char_ranges]
        q_tidx: List[int] = []
        for ti, (cs, ce) in enumerate(offs):
            if ce <= cs:
                continue
            if ce > q_cs:
                q_tidx.append(ti)
            else:
                for ci, (cst, cen) in enumerate(cand_char_ranges):
                    if ce > cst and cs < cen:
                        cand_tidx[ci].append(ti)
                        cand_csl[ci].append((max(0, cs - cst), min(cen - cst, ce - cst)))
                        break
        if not q_tidx:
            q_tidx = [len(ids) - 1]
        qs_r, qe_r = q_tidx[0], q_tidx[-1] + 1
        flat_c = [t for sub in cand_tidx for t in sub]
        p_idx_t = torch.tensor(flat_c, dtype=torch.long, device=self.device)

        for m in list(self.lora_q.values()) + list(self.lora_k.values()):
            m.enabled = False
        cap_h: Dict[int, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = {}
        orig_f: Dict[int, Any] = {}

        def _cap_hook(l_idx: int, orig_fn: Any):
            def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                cap_h[l_idx] = (
                    hidden_states.detach(),
                    (position_embeddings[0].detach(), position_embeddings[1].detach()),
                )
                return orig_fn(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)

            return _w

        try:
            for l_idx, mod in self.full_layers:
                orig_f[l_idx] = mod.forward
                mod.forward = types.MethodType(_cap_hook(l_idx, orig_f[l_idx]), mod)
            _ = self.model.model(
                input_ids=torch.tensor([ids], dtype=torch.long, device=self.device),
                use_cache=False,
                return_dict=True,
            )
        finally:
            for l_idx, mod in self.full_layers:
                if l_idx in orig_f:
                    mod.forward = orig_f[l_idx]

        enable_q = self.mode != "frozen_b2"
        enable_k = self.mode == "g2b_qk_lora"
        for m in self.lora_q.values():
            m.enabled = enable_q
        for m in self.lora_k.values():
            m.enabled = enable_k

        head_blocks: List[torch.Tensor] = []
        for l_idx, self_attn in self.full_layers:
            h_in, (cos, sin) = cap_h[l_idx]
            _, seq_l, _ = h_in.shape
            hd = self_attn.head_dim
            q_s, _ = torch.chunk(self_attn.q_proj(h_in).view(*h_in.shape[:-1], -1, hd * 2), 2, dim=-1)
            q_s = self_attn.q_norm(q_s).transpose(1, 2)
            k_s = self_attn.k_norm(self_attn.k_proj(h_in).view(*h_in.shape[:-1], -1, hd)).transpose(1, 2)
            q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
            k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
            logits = (torch.matmul(q_s[0, :, qs_r:qe_r, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
            q_abs = torch.arange(qs_r, qe_r, device=logits.device).unsqueeze(1)
            k_abs = torch.arange(seq_l, device=logits.device).unsqueeze(0)
            logits = logits.masked_fill(k_abs > q_abs, -1e9)
            head_blocks.append(F.softmax(logits, dim=-1)[:, :, p_idx_t].max(dim=1).values)

        r128 = torch.cat(head_blocks, dim=0)
        r128 = r128 / r128.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        x = torch.log(r128.T.clamp(min=1e-6)) if self.use_log else r128.T
        hw = self.w_init if self.mode == "frozen_b2" else self.head_w
        tok_logits = ((x - self.mu_t) / self.sd_t) @ hw + (self.b_init if self.mode == "frozen_b2" else 0.0)
        tok_probs = F.softmax(tok_logits, dim=-1).cpu().numpy().astype(np.float32)

        scores: List[float] = []
        attn_list: List[np.ndarray] = []
        pos = 0
        for sub in cand_tidx:
            L_sub = len(sub)
            sl = tok_logits[pos : pos + L_sub]
            attn_list.append(tok_probs[pos : pos + L_sub])
            pos += L_sub
            if L_sub == 0:
                scores.append(-1e4)
            else:
                scores.append(float(torch.logsumexp(sl, dim=0).item()))

        for m in list(self.lora_q.values()) + list(self.lora_k.values()):
            m.enabled = False
        return scores, attn_list, cand_csl

    @torch.inference_mode()
    def predict_anchored_second_read(
        self,
        question: str,
        p1_pair_texts: Sequence[str],
        candidates: Sequence[str],
        snip_words: int = 52,
    ) -> Tuple[List[float], float]:
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        full_str, cand_char_ranges, q_cs = self._build_anchored_b2_prompt(
            p1_pair_texts=p1_pair_texts,
            candidates=candidates,
            question=question,
            snip_words=snip_words,
        )
        scores, _, _ = self._score_prompt_candidates(full_str, cand_char_ranges, q_cs)
        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)
        return scores, ms

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[FastSparseBM25] = None,
    ) -> Dict[str, Any]:
        _sync_cuda(self.device)
        t0 = time.perf_counter()

        full_str, cand_char_ranges, q_cs = self._build_unrooted_prompt(candidates, question)
        scores, attn_list, cand_csl = self._score_prompt_candidates(full_str, cand_char_ranges, q_cs)

        top2 = select_topk_indices(scores, k=min(2, len(candidates)))
        snip_texts = [
            (" ".join(str(candidates[i]).split()[: self.snip_words]) if self.snip_words > 0 else str(candidates[i]))
            for i in top2
        ]
        kept, _, _ = extract_adasparse_kept(
            question=question,
            p_texts=snip_texts,
            cs_list=[cand_csl[i] for i in top2],
            attn_list=[attn_list[i] for i in top2],
            bm25=bm25,
            k_max=int(ADA_CFG["k_max"]),
            alpha_mass=float(ADA_CFG["alpha_mass"]),
            tau_rel=float(ADA_CFG["tau_rel"]),
            w_right=int(ADA_CFG["w_right"]),
        )

        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)
        return {
            "scores": scores,
            "probs": None,
            "selected_dynamic": None,
            "p_sufficient": None,
            "bridge_terms": kept,
            "spans": [],
            "latency_ms": ms,
        }

    @torch.inference_mode()
    def extract_wave3_adasparse_2passage(
        self,
        question: str,
        p1_txt: str,
        p2_txt: str,
        bm25: Optional[FastSparseBM25] = None,
    ) -> Tuple[List[Tuple[str, float]], float]:
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

        for m in list(self.lora_q.values()) + list(self.lora_k.values()):
            m.enabled = False
        _sync_cuda(self.device)
        t0 = time.perf_counter()

        pre = f"{self.user_hdr}{FEWSHOT_D2B}Reference passages:\n[1] "
        mid = "\n[2] "
        q_hdr = "\n\nQuestion: "
        p1_cs, p1_ce = len(pre), len(pre) + len(p1_txt)
        p2_cs, p2_ce = p1_ce + len(mid), p1_ce + len(mid) + len(p2_txt)
        q_cs = p2_ce + len(q_hdr)
        full_str = pre + p1_txt + mid + p2_txt + q_hdr + question

        enc = self.tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        p1_tidx, p1_csl, p2_tidx, p2_csl, q_tidx = [], [], [], [], []
        for ti, (cs, ce) in enumerate(offs):
            if ce <= cs:
                continue
            if ce > p1_cs and cs < p1_ce:
                p1_tidx.append(ti)
                p1_csl.append((max(0, cs - p1_cs), min(len(p1_txt), ce - p1_cs)))
            elif ce > p2_cs and cs < p2_ce:
                p2_tidx.append(ti)
                p2_csl.append((max(0, cs - p2_cs), min(len(p2_txt), ce - p2_cs)))
            elif ce > q_cs:
                q_tidx.append(ti)
        if not q_tidx:
            q_tidx = [len(ids) - 1]
        qs_r, qe_r = q_tidx[0], q_tidx[-1] + 1
        p_idx_t = torch.tensor(p1_tidx + p2_tidx, dtype=torch.long, device=self.device)

        cap: Dict[int, torch.Tensor] = {}
        orig_f: Dict[int, Any] = {}

        def _mw(l_idx: int, orig_fn: Any):
            def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                out_f = orig_fn(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
                _, seq_l, _ = hidden_states.shape
                hd = self_attn.head_dim
                q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*hidden_states.shape[:-1], -1, hd * 2), 2, dim=-1)
                q_s = self_attn.q_norm(q_s).transpose(1, 2)
                k_s = self_attn.k_norm(self_attn.k_proj(hidden_states).view(*hidden_states.shape[:-1], -1, hd)).transpose(1, 2)
                cos, sin = position_embeddings
                q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
                logits = (torch.matmul(q_s[0, :, qs_r:qe_r, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                q_abs = torch.arange(qs_r, qe_r, device=logits.device).unsqueeze(1)
                k_abs = torch.arange(seq_l, device=logits.device).unsqueeze(0)
                logits = logits.masked_fill(k_abs > q_abs, -1e9)
                cap[l_idx] = F.softmax(logits, dim=-1)[:, :, p_idx_t].max(dim=1).values
                return out_f

            return _w

        try:
            for l_idx, mod in self.full_layers:
                orig_f[l_idx] = mod.forward
                mod.forward = types.MethodType(_mw(l_idx, orig_f[l_idx]), mod)
            _ = self.model.model(
                input_ids=torch.tensor([ids], dtype=torch.long, device=self.device),
                use_cache=False,
                return_dict=True,
            )
        finally:
            for l_idx, mod in self.full_layers:
                if l_idx in orig_f:
                    mod.forward = orig_f[l_idx]

        r128 = torch.cat([cap[l] for l, _ in self.full_layers], dim=0)
        r128 = r128 / r128.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        x = torch.log(r128.T.clamp(min=1e-6)) if self.use_log else r128.T
        a_1d = F.softmax(((x - self.mu_t) / self.sd_t) @ self.w_init + self.b_init, dim=-1).cpu().numpy().astype(np.float32)
        l1 = len(p1_tidx)
        kept, _, _ = extract_adasparse_kept(
            question=question,
            p_texts=[p1_txt, p2_txt],
            cs_list=[p1_csl, p2_csl],
            attn_list=[a_1d[:l1], a_1d[l1:]],
            bm25=bm25,
            k_max=int(ADA_CFG["k_max"]),
            alpha_mass=float(ADA_CFG["alpha_mass"]),
            tau_rel=float(ADA_CFG["tau_rel"]),
            w_right=int(ADA_CFG["w_right"]),
        )
        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)
        return kept, ms


def _parse_ranked_ids(text: str, n_cands: int) -> List[int]:
    nums = [int(m) for m in re.findall(r"\d+", str(text))]
    out: List[int] = []
    seen = set()
    for v in nums:
        idx = v - 1
        if 0 <= idx < n_cands and idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


class DecodedListwisePredictor:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-0.8B",
        device: str = "cuda:0",
        max_new_tokens: int = 24,
        snip_words: int = 80,
        compile_decode: bool = False,
        local_files_only: Optional[bool] = None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.device = torch.device(device)
        self.max_new_tokens = int(max_new_tokens)
        self.snip_words = int(snip_words)
        self.compile_decode = bool(compile_decode)
        tag = model_id.split("/")[-1].lower().replace(".", "_")
        self.name = f"decoded_listwise_{tag}_{'compiled' if compile_decode else 'eager'}"

        offline = is_offline_mode() if local_files_only is None else bool(local_files_only)
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=offline)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                trust_remote_code=True,
                local_files_only=offline,
            )
            .to(self.device)
            .eval()
        )
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.user_hdr, self.asst_hdr, _ = get_chat_parts(self.tok, model_id)
        self.stop_ids = get_stop_ids(self.tok)

        self._step_fn = self.model
        if compile_decode:
            self._step_fn = torch.compile(self.model, mode="default", dynamic=True)

    def _build_prompt(self, question: str, candidates: Sequence[str]) -> str:
        lines = []
        for i, c in enumerate(candidates, start=1):
            snip = " ".join(str(c).split()[: self.snip_words]) if self.snip_words > 0 else str(c)
            lines.append(f"[{i}] {snip}")
        body = (
            "Identify the 4 passages that together contain the complete chain of evidence needed "
            "to answer the multi-hop question. Output ONLY the 4 passage numbers in descending order "
            "of importance formatted like `[3] > [12] > [7] > [1]`.\n\n"
            + "\n".join(lines)
            + f"\n\nQuestion: {question}\nTop 4 passages:"
        )
        return f"{self.user_hdr}{body}{self.asst_hdr}"

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[FastSparseBM25] = None,
    ) -> Dict[str, Any]:
        _sync_cuda(self.device)
        t0 = time.perf_counter()

        prompt = self._build_prompt(question, candidates)
        ids = self.tok.encode(prompt, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=inp, use_cache=True, logits_to_keep=1, return_dict=True)
        cache = getattr(out, "cache", None) or out.past_key_values
        nxt = int(torch.argmax(out.logits[0, -1], dim=-1).item())
        gen: List[int] = []
        pos = len(ids)
        for _ in range(self.max_new_tokens):
            if nxt in self.stop_ids:
                break
            gen.append(nxt)
            step_out = self._step_fn(
                input_ids=torch.tensor([[nxt]], dtype=torch.long, device=self.device),
                cache=cache,
                cache_position=torch.tensor([pos], dtype=torch.long, device=self.device),
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            cache = getattr(step_out, "cache", None) or step_out.past_key_values
            nxt = int(torch.argmax(step_out.logits[0, -1], dim=-1).item())
            pos += 1
        decoded = self.tok.decode(gen, skip_special_tokens=True).strip()
        ranked = _parse_ranked_ids(decoded, len(candidates))

        bm_scores = score_pool_bm25(question, candidates)
        bm_order = select_topk_indices(bm_scores, k=len(candidates))
        full_order = list(ranked) + [i for i in bm_order if i not in set(ranked)]
        scores = [0.0] * len(candidates)
        for rank_pos, cid in enumerate(full_order):
            scores[cid] = float(len(candidates) - rank_pos)

        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)
        return {
            "scores": scores,
            "probs": None,
            "selected_dynamic": ranked[:4] if len(ranked) >= 2 else None,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": ms,
            "decoded_text": decoded,
            "decoded_tokens": len(gen),
        }
