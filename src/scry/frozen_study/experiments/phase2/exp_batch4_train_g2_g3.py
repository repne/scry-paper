from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scry.frozen_study.config import load_hf_dataset as load_dataset
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

from scry.frozen_study.retrieval.prompts import FEWSHOT_D2B, compute_em_and_f1
from scry.frozen_study.retrieval.bm25 import bm25_tokenize as _bm25_tok
from scry.frozen_study.prefill.cache import restore_hybrid_cache, snapshot_hybrid_cache
from scry.frozen_study.prefill.probes import apply_head_logistic_np
from scry.frozen_study.retrieval.adasparse import extract_adasparse_kept as _extract_adasparse_kept, terms_from_kept as _terms_from_kept
from scry.frozen_study.retrieval.bm25 import STOPWORDS
from scry.frozen_study.retrieval.prompts import extract_oracle_additions_multi, score_arm_multi
from scry.frozen_study.prefill.cache import get_chat_parts as _get_chat_parts, get_stop_ids as _get_stop_ids
from scry.frozen_study.experiments.common import (
    CACHE_P2,
    QWEN4B_HEAD_CKPT,
    RESULTS_P2,
    ensure_dirs,
    extract_gdn_qkvgb_from_module,
    get_qwen35_layers,
    load_dataset_cell,
    load_qwen35_model,
)
from scry.frozen_study.experiments.phase2.exp_batch2_f1_f3_f4_b3 import (
    _apply_rope_delta_on_keys,
    _compute_passage_gdn_operator,
    _greedy_decode_bare_lm,
)


def tokenize_and_find_spans(
    tok: Any,
    user_hdr: str,
    p1_text: str,
    p2_text: str,
    question: str,
) -> Tuple[str, List[int], List[Tuple[int, int]], List[int], List[int], List[Tuple[int, int]], List[Tuple[int, int]], int]:
    pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:\n[1] "
    mid = "\n[2] "
    q_hdr = "\n\nQuestion: "
    p1_s = len(pre)
    p1_e = p1_s + len(p1_text)
    p2_s = p1_e + len(mid)
    p2_e = p2_s + len(p2_text)
    q_s = p2_e + len(q_hdr)
    full_str = pre + p1_text + mid + p2_text + q_hdr + question
    enc = tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    offs = list(enc["offset_mapping"])
    p1_tidx, p1_csl, p2_tidx, p2_csl, q_tidx = [], [], [], [], []
    for ti, (cs, ce) in enumerate(offs):
        if ce <= cs:
            continue
        if ce > p1_s and cs < p1_e:
            p1_tidx.append(ti)
            p1_csl.append((max(0, cs - p1_s), min(len(p1_text), ce - p1_s)))
        elif ce > p2_s and cs < p2_e:
            p2_tidx.append(ti)
            p2_csl.append((max(0, cs - p2_s), min(len(p2_text), ce - p2_s)))
        elif ce > q_s:
            q_tidx.append(ti)
    if not q_tidx:
        q_tidx = [len(ids) - 1]
    return full_str, ids, offs, p1_tidx + p2_tidx, q_tidx, p1_csl, p2_csl, len(p1_tidx)


def _load_musique_train_items(max_items: int = 10000) -> List[Dict[str, Any]]:
    ds = load_dataset("dgslibisey/MuSiQue", split="train")
    items: List[Dict[str, Any]] = []
    for row in ds:
        if not row.get("answerable", True):
            continue
        decomp = row.get("question_decomposition") or []
        if len(decomp) < 2:
            continue
        paras = row.get("paragraphs") or []
        by_idx = {int(p["idx"]): p for p in paras if "idx" in p}
        p1_idx = decomp[0].get("paragraph_support_idx")
        p2_idx = decomp[1].get("paragraph_support_idx")
        if p1_idx is None or p2_idx is None or int(p1_idx) not in by_idx or int(p2_idx) not in by_idx:
            continue
        p1 = by_idx[int(p1_idx)]
        p2 = by_idx[int(p2_idx)]
        p1_txt = f"{p1['title']}: {p1['paragraph_text']}".strip()
        p2_txt = f"{p2['title']}: {p2['paragraph_text']}".strip()
        dist = None
        for p in paras:
            if not p.get("is_supporting", False) and int(p["idx"]) not in (int(p1_idx), int(p2_idx)):
                dist = f"{p['title']}: {p['paragraph_text']}".strip()
                break
        if dist is None:
            continue
        bridge = str(decomp[0].get("answer", "")).strip()
        p2_title = str(p2.get("title", "")).strip()
        target_terms = [t for t in _bm25_tok(bridge + " " + p2_title) if t not in STOPWORDS and len(t) > 1]
        if not target_terms:
            continue
        items.append({
            "question": str(row["question"]),
            "answer": str(row["answer"]),
            "p1_text": p1_txt,
            "dist_text": dist,
            "p2_text": p2_txt,
            "bridge": bridge,
            "p2_title": p2_title,
            "target_terms": set(target_terms),
        })
        if len(items) >= max_items:
            break
    print(f"[MUSIQUE TRAIN] Loaded {len(items)} 2-hop trainable items (strictly train split).", flush=True)
    return items


def _build_token_label_mask(
    full_str: str,
    offsets: Sequence[Tuple[int, int]],
    p_tidx: Sequence[int],
    target_terms: set,
    bridge: str = "",
) -> np.ndarray:
    low = full_str.lower()
    char_pos = np.zeros(len(full_str), dtype=bool)
    for m in re.finditer(r"[a-z0-9]+", low):
        if m.group(0) in target_terms:
            char_pos[m.start() : m.end()] = True
    br_low = bridge.strip().lower()
    if len(br_low) >= 2:
        start_s = 0
        while True:
            idx = low.find(br_low, start_s)
            if idx < 0:
                break
            char_pos[idx : idx + len(br_low)] = True
            start_s = idx + 1
    y = np.zeros(len(p_tidx), dtype=np.float32)
    for k, ti in enumerate(p_tidx):
        cs, ce = offsets[ti]
        if ce > cs and char_pos[cs:ce].any():
            y[k] = 1.0
    return y


@torch.inference_mode()
def run_g1_extract_10k(device: torch.device, max_items: int = 10000) -> Path:
    out_pt = CACHE_P2 / "g1_musique_train10k_qwen35_4b.pt"
    if out_pt.exists():
        print(f"[G1 EXTRACT] Already cached at {out_pt}, skipping.", flush=True)
        return out_pt

    t0 = time.time()
    items = _load_musique_train_items(max_items=max_items)
    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    full_layers, _ = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    user_hdr, _, _ = _get_chat_parts(tok, model_id)

    feats: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    kept = 0

    for i, it in enumerate(items):
        pa, pb = (it["p1_text"], it["dist_text"]) if (i % 2 == 0) else (it["dist_text"], it["p1_text"])
        full_str, ids, offs, p_tidx, q_tidx, _, _, _ = tokenize_and_find_spans(tok, user_hdr, pa, pb, it["question"])
        if len(ids) > 1200 or not p_tidx or not q_tidx:
            continue
        y_np = _build_token_label_mask(full_str, offs, p_tidx, it["target_terms"], bridge=it["bridge"])
        if y_np.sum() < 1.0:
            continue

        p_idx_t = torch.tensor(p_tidx, dtype=torch.long, device=device)
        qs, qe = q_tidx[0], q_tidx[-1] + 1
        cap: Dict[int, torch.Tensor] = {}
        orig_fwds = {}

        def _mw(l_idx: int, orig_fn: Any):
            def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                out_f = orig_fn(
                    hidden_states, position_embeddings, attention_mask=attention_mask,
                    cache=cache, **kwargs
                )
                inp_sh = hidden_states.shape[:-1]
                hd = self_attn.head_dim
                q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*inp_sh, -1, hd * 2), 2, dim=-1)
                k_s = self_attn.k_proj(hidden_states).view(*inp_sh, -1, hd)
                q_s = self_attn.q_norm(q_s).transpose(1, 2)
                k_s = self_attn.k_norm(k_s).transpose(1, 2)
                cos, sin = position_embeddings
                q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
                logits = (torch.matmul(q_s[0, :, qs:qe, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                q_abs = torch.arange(qs, qe, device=logits.device).unsqueeze(1)
                k_abs = torch.arange(len(ids), device=logits.device).unsqueeze(0)
                logits = logits.masked_fill(k_abs > q_abs, -1e9)
                cap[l_idx] = F.softmax(logits, dim=-1)[:, :, p_idx_t].max(dim=1).values.detach().cpu()
                return out_f
            return _w

        for l_idx, mod in full_layers:
            orig_fwds[l_idx] = mod.forward
            mod.forward = types.MethodType(_mw(l_idx, orig_fwds[l_idx]), mod)
        _ = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
        for l_idx, mod in full_layers:
            mod.forward = orig_fwds[l_idx]

        r128 = torch.cat([cap[l] for l in full_indices], dim=0)
        r128 = r128 / r128.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        feats.append(r128.T.contiguous().to(torch.float16))
        labels.append(torch.tensor(y_np, dtype=torch.float32))
        kept += 1

        if kept % 1000 == 0 or (i + 1) == len(items):
            print(f"  [G1 EXTRACT] scanned={i+1}/{len(items)} kept={kept} ({time.time()-t0:.1f}s)", flush=True)

    torch.save({"x_attn": feats, "y": labels, "n_kept": kept, "n_heads": 128}, out_pt)
    print(f"[G1 EXTRACT SAVED] {out_pt} (n={kept}, {time.time()-t0:.1f}s)", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out_pt


class _ToggleLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / float(rank)
        self.enabled = True
        in_f, out_f = base.in_features, base.out_features
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.randn(rank, in_f, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(in_f)))
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
        return out + delta.to(out.dtype)


def _eval_adasparse_chain(
    a_1d: np.ndarray,
    p1_txt: str,
    p2_txt: str,
    p1_csl: Sequence[Tuple[int, int]],
    p2_csl: Sequence[Tuple[int, int]],
    l1: int,
    q: str,
    p1_pair: Sequence[int],
    gold_pair: Sequence[int],
    bm25: Any,
) -> Tuple[int, List[int]]:
    kept, _, _ = _extract_adasparse_kept(
        q, [p1_txt, p2_txt], [p1_csl, p2_csl], [a_1d[:l1], a_1d[l1:]], bm25, k_max=8
    )
    picks = bm25.search_weighted_topk(_terms_from_kept(q, kept, beta=6.0), k=2, exclude=list(p1_pair))
    pool = set(p1_pair) | set(picks)
    chain = int(gold_pair[0] in pool and gold_pair[1] in pool)
    return chain, picks


def run_g2_branch_only_lora(device: torch.device, n_steps: int = 2000) -> Dict[str, Any]:
    t0 = time.time()
    train_items = _load_musique_train_items(max_items=4000)
    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    hm_frozen = torch.load(QWEN4B_HEAD_CKPT, map_location="cpu", weights_only=False)
    full_layers, _ = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    user_hdr, _, _ = _get_chat_parts(tok, model_id)

    for p in model.parameters():
        p.requires_grad_(False)

    lora_q: Dict[int, _ToggleLoRALinear] = {}
    lora_k: Dict[int, _ToggleLoRALinear] = {}
    trainable_params: List[nn.Parameter] = []
    for l_idx, mod in full_layers:
        lq = _ToggleLoRALinear(mod.q_proj, rank=4, alpha=8.0)
        lk = _ToggleLoRALinear(mod.k_proj, rank=4, alpha=8.0)
        mod.q_proj = lq
        mod.k_proj = lk
        lora_q[l_idx] = lq
        lora_k[l_idx] = lk
        trainable_params.extend([lq.lora_a, lq.lora_b, lk.lora_a, lk.lora_b])

    w_init = torch.tensor(np.asarray(hm_frozen["w"], dtype=np.float32), device=device)
    mu_t = torch.tensor(np.asarray(hm_frozen.get("mean", hm_frozen.get("mu")), dtype=np.float32), device=device)
    sd_t = torch.tensor(np.asarray(hm_frozen.get("std", hm_frozen.get("sd")), dtype=np.float32), device=device).clamp(min=1e-6)
    use_log_hm = bool(hm_frozen.get("use_log", True))
    head_w = nn.Parameter(w_init.clone())
    trainable_params.append(head_w)

    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[G2 4B] Attached rank-4 LoRA on 8 FullAttn (q_proj, k_proj) + 128 head weights | trainable={n_trainable:,}", flush=True)

    grad_accum = 4
    opt = torch.optim.AdamW(trainable_params, lr=2e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps // grad_accum), eta_min=1e-5)

    def _set_lora(q_on: bool, k_on: bool) -> None:
        for l_idx in full_indices:
            lora_q[l_idx].enabled = q_on
            lora_k[l_idx].enabled = k_on

    valid_train: List[Tuple[List[int], List[int], int, int, torch.Tensor]] = []
    for i, it in enumerate(train_items):
        pa, pb = (it["p1_text"], it["dist_text"]) if (i % 2 == 0) else (it["dist_text"], it["p1_text"])
        full_str, ids, offs, p_tidx, q_tidx, _, _, _ = tokenize_and_find_spans(tok, user_hdr, pa, pb, it["question"])
        if len(ids) > 1000 or not p_tidx or not q_tidx:
            continue
        y_np = _build_token_label_mask(full_str, offs, p_tidx, it["target_terms"], bridge=it["bridge"])
        if y_np.sum() < 1.0:
            continue
        valid_train.append((ids, p_tidx, q_tidx[0], q_tidx[-1] + 1, torch.tensor(y_np, dtype=torch.float32)))
    print(f"[G2 4B] Pre-tokenized {len(valid_train)} valid MuSiQue train prompts. Training {n_steps} micro-steps ({n_steps//grad_accum} opt steps)...", flush=True)

    rng = random.Random(42)
    losses_log: List[float] = []
    opt.zero_grad(set_to_none=True)

    for step in range(1, n_steps + 1):
        ids, p_tidx, qs, qe, y_cpu = valid_train[rng.randrange(len(valid_train))]
        p_idx_t = torch.tensor(p_tidx, dtype=torch.long, device=device)
        y_t = y_cpu.to(device)
        y_dist = y_t / y_t.sum().clamp(min=1.0)

        cap_h: Dict[int, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = {}
        orig_fwds = {}

        def _mk_cap(l_idx: int, orig_fn: Any):
            def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                cap_h[l_idx] = (hidden_states.detach(), (position_embeddings[0].detach(), position_embeddings[1].detach()))
                return orig_fn(
                    hidden_states, position_embeddings, attention_mask=attention_mask,
                    cache=cache, **kwargs
                )
            return _w

        _set_lora(False, False)
        with torch.no_grad():
            for l_idx, mod in full_layers:
                orig_fwds[l_idx] = mod.forward
                mod.forward = types.MethodType(_mk_cap(l_idx, orig_fwds[l_idx]), mod)
            _ = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
            for l_idx, mod in full_layers:
                mod.forward = orig_fwds[l_idx]

        _set_lora(True, (step % 4 != 0))
        per_layer_rows: List[torch.Tensor] = []
        L = len(ids)
        q_abs = torch.arange(qs, qe, device=device).unsqueeze(1)
        k_abs = torch.arange(L, device=device).unsqueeze(0)
        causal_mask = k_abs > q_abs

        for l_idx, mod in full_layers:
            h_in, (cos, sin) = cap_h[l_idx]
            inp_sh = h_in.shape[:-1]
            hd = mod.head_dim
            q_s, _ = torch.chunk(mod.q_proj(h_in).view(*inp_sh, -1, hd * 2), 2, dim=-1)
            k_s = mod.k_proj(h_in).view(*inp_sh, -1, hd)
            q_s = mod.q_norm(q_s).transpose(1, 2)
            k_s = mod.k_norm(k_s).transpose(1, 2)
            q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
            k_rep = repeat_kv(k_s, mod.num_key_value_groups)
            logits = (torch.matmul(q_s[0, :, qs:qe, :], k_rep[0].transpose(-2, -1)) * mod.scaling).float()
            logits = logits.masked_fill(causal_mask.unsqueeze(0), -1e9)
            probs_p = F.softmax(logits, dim=-1)[:, :, p_idx_t]
            per_layer_rows.append(probs_p.max(dim=1).values)

        r128 = torch.cat(per_layer_rows, dim=0)
        r128 = r128 / r128.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        feat_r = torch.log(r128.clamp(min=1e-7)) if use_log_hm else r128
        z = (feat_r - mu_t[:, None]) / sd_t[:, None]
        scores = torch.matmul(head_w, z)
        log_p = F.log_softmax(scores, dim=0)
        loss = -(y_dist * log_p).sum() / float(grad_accum)
        loss.backward()
        losses_log.append(float(loss.item() * grad_accum))

        if step % grad_accum == 0 or step == n_steps:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()

        if step % 400 == 0 or step == n_steps:
            print(f"  [G2 train] step {step}/{n_steps} | loss_last200={np.mean(losses_log[-200:]):.4f} ({time.time()-t0:.1f}s)", flush=True)

    eval_res: Dict[str, Any] = {}
    with torch.inference_mode():
        for ds_name in ("2wiki", "hotpotqa"):
            cell = load_dataset_cell(ds_name)
            n_eval = 500
            meta, bp, p1_all, bm25 = cell["meta"][:n_eval], cell["bp"], cell["p1_all"][:n_eval], cell["bm25"]
            or_d = extract_oracle_additions_multi(meta, bp, p1_all)
            p2_or = [bm25.search_text_topk(f"{meta[i]['question']} {or_d['span_added'][i]}", k=2, exclude=p1_all[i]) for i in range(n_eval)]
            or_sc = score_arm_multi(meta, p1_all, p2_or, ["oracle"] * n_eval, or_d["mention_in_p1"])

            hits_frozen, hits_qk, hits_qonly = [], [], []
            for i in range(n_eval):
                q = str(meta[i]["question"])
                j0, j1 = p1_all[i]
                gpair = meta[i]["gold_bank_pair"]
                full_str, ids, offs, p_tidx, q_tidx, p1_csl, p2_csl, l1 = tokenize_and_find_spans(tok, user_hdr, bp[j0], bp[j1], q)
                p_idx_t = torch.tensor(p_tidx, dtype=torch.long, device=device)
                qs, qe = q_tidx[0], q_tidx[-1] + 1
                L = len(ids)
                q_abs = torch.arange(qs, qe, device=device).unsqueeze(1)
                k_abs = torch.arange(L, device=device).unsqueeze(0)
                causal_mask = k_abs > q_abs

                cap_h: Dict[int, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = {}
                orig_fwds = {}

                def _mk_cap2(l_idx: int, orig_fn: Any):
                    def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                        cap_h[l_idx] = (hidden_states.detach(), (position_embeddings[0].detach(), position_embeddings[1].detach()))
                        return orig_fn(
                            hidden_states, position_embeddings, attention_mask=attention_mask,
                            cache=cache, **kwargs
                        )
                    return _w

                _set_lora(False, False)
                for l_idx, mod in full_layers:
                    orig_fwds[l_idx] = mod.forward
                    mod.forward = types.MethodType(_mk_cap2(l_idx, orig_fwds[l_idx]), mod)
                _ = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
                for l_idx, mod in full_layers:
                    mod.forward = orig_fwds[l_idx]

                def _score_mode(q_on: bool, k_on: bool, use_trained_w: bool) -> int:
                    _set_lora(q_on, k_on)
                    rows = []
                    for l_idx, mod in full_layers:
                        h_in, (cos, sin) = cap_h[l_idx]
                        inp_sh = h_in.shape[:-1]
                        hd = mod.head_dim
                        q_s, _ = torch.chunk(mod.q_proj(h_in).view(*inp_sh, -1, hd * 2), 2, dim=-1)
                        k_s = mod.k_proj(h_in).view(*inp_sh, -1, hd)
                        q_s = mod.q_norm(q_s).transpose(1, 2)
                        k_s = mod.k_norm(k_s).transpose(1, 2)
                        q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                        k_rep = repeat_kv(k_s, mod.num_key_value_groups)
                        logits = (torch.matmul(q_s[0, :, qs:qe, :], k_rep[0].transpose(-2, -1)) * mod.scaling).float()
                        logits = logits.masked_fill(causal_mask.unsqueeze(0), -1e9)
                        rows.append(F.softmax(logits, dim=-1)[:, :, p_idx_t].max(dim=1).values)
                    r128 = torch.cat(rows, dim=0)
                    r128 = r128 / r128.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    if use_trained_w:
                        feat_r = torch.log(r128.clamp(min=1e-7)) if use_log_hm else r128
                        lg = torch.matmul(head_w, (feat_r - mu_t[:, None]) / sd_t[:, None])
                        a_1d = F.softmax(lg, dim=-1).cpu().numpy().astype(np.float32)
                    else:
                        a_1d = apply_head_logistic_np(r128.cpu(), hm_frozen)
                    ch, _ = _eval_adasparse_chain(a_1d, bp[j0], bp[j1], p1_csl, p2_csl, l1, q, p1_all[i], gpair, bm25)
                    return ch

                hits_frozen.append(_score_mode(False, False, False))
                hits_qk.append(_score_mode(True, True, True))
                hits_qonly.append(_score_mode(True, False, True))

            f_pct = round(100.0 * float(np.mean(hits_frozen)), 2)
            qk_pct = round(100.0 * float(np.mean(hits_qk)), 2)
            qo_pct = round(100.0 * float(np.mean(hits_qonly)), 2)
            eval_res[ds_name] = {
                "n": n_eval,
                "frozen_129_chain_pct": f_pct,
                "g2_qk_lora_chain_pct": qk_pct,
                "g2_qk_delta_pp": round(qk_pct - f_pct, 2),
                "g2_qonly_branch_chain_pct": qo_pct,
                "g2_qonly_delta_pp": round(qo_pct - f_pct, 2),
                "oracle_span_chain_pct": or_sc["chain_full_pct"],
            }
            print(
                f"  [G2 EVAL {ds_name}] frozen={f_pct:.2f}% | q+k_lora={qk_pct:.2f}% ({qk_pct-f_pct:+.2f}pp) | "
                f"q_only_branch={qo_pct:.2f}% ({qo_pct-f_pct:+.2f}pp) | oracle={or_sc['chain_full_pct']:.2f}%",
                flush=True,
            )

    ckpt_path = CACHE_P2 / "g2_branch_lora_qwen35_4b.pt"
    torch.save(
        {
            "lora_q": {l: {"a": m.lora_a.detach().cpu(), "b": m.lora_b.detach().cpu()} for l, m in lora_q.items()},
            "lora_k": {l: {"a": m.lora_a.detach().cpu(), "b": m.lora_b.detach().cpu()} for l, m in lora_k.items()},
            "head_w": head_w.detach().cpu(),
        },
        ckpt_path,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "experiment": "G2_Branch_Only_Rank4_LoRA_Qwen35_4B",
        "n_steps": n_steps,
        "n_trainable_params": n_trainable,
        "train_loss_start": round(float(np.mean(losses_log[:50])), 4),
        "train_loss_end": round(float(np.mean(losses_log[-100:])), 4),
        "eval": eval_res,
        "checkpoint": str(ckpt_path),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (RESULTS_P2 / "exp_g2_branch_only_lora.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_g3_splice_tax(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    cell = load_dataset_cell("2wiki")
    n = 300
    meta, bp = cell["meta"][:n], cell["bp"]
    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    full_layers, gdn_layers = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    gdn_indices = [i for i, _ in gdn_layers]
    user_hdr, asst_hdr, _ = _get_chat_parts(tok, model_id)
    stop_ids = _get_stop_ids(tok)
    rotary_emb = model.model.rotary_emb

    pre_str = f"{user_hdr}{FEWSHOT_D2B}Reference passages:"
    ids_pre = tok.encode(pre_str, add_special_tokens=False)
    pre_len = len(ids_pre)

    def _answer_from_cache(cache_obj: Any, pos_len: int, q_str: str, aliases: List[str]) -> int:
        cont_ids = tok.encode(f"\n\nQuestion: {q_str}\nAnswer:{asst_hdr}", add_special_tokens=False)
        out_c = model(
            input_ids=torch.tensor([cont_ids], dtype=torch.long, device=device),
            cache=cache_obj,
            cache_position=torch.arange(pos_len, pos_len + len(cont_ids), device=device),
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        pred, _ = _greedy_decode_bare_lm(model, tok, out_c.logits[0, -1], cache_obj, pos_len + len(cont_ids), stop_ids, device, max_new=20)
        return int(compute_em_and_f1(pred, aliases)[0])

    @torch.inference_mode()
    def _measure_arms(eval_items_n: int, include_all_4: bool = True, adapt_mods: Sequence[_ToggleLoRALinear] = ()) -> Dict[str, Any]:
        for m in adapt_mods:
            m.enabled = False
        out_s0 = model.model(input_ids=torch.tensor([ids_pre], dtype=torch.long, device=device), use_cache=True, return_dict=True)
        cache = getattr(out_s0, "cache", None) or out_s0.past_key_values
        snap_s0 = snapshot_hybrid_cache(cache)

        hits: Dict[str, List[int]] = {
            "contiguous_prefill": [],
            "live_branch_restore": [],
            "independent_spliced_hypic": [],
            "independent_spliced_naive_gdn": [],
        }

        for i in range(eval_items_n):
            q = str(meta[i]["question"])
            aliases = meta[i].get("aliases") or [meta[i]["answer"]]
            g1, g2 = int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])
            ids_a = tok.encode(f"\n[1] {bp[g1]}", add_special_tokens=False)
            ids_b = tok.encode(f"\n[2] {bp[g2]}", add_special_tokens=False)
            la, lb = len(ids_a), len(ids_b)
            target_len = pre_len + la + lb

            if include_all_4:
                restore_hybrid_cache(cache, snap_s0)
                _ = model.model(
                    input_ids=torch.tensor([ids_a + ids_b], dtype=torch.long, device=device),
                    cache=cache,
                    cache_position=torch.arange(pre_len, target_len, device=device),
                    use_cache=True,
                    return_dict=True,
                )
                snap_ab = snapshot_hybrid_cache(cache)
                hits["contiguous_prefill"].append(_answer_from_cache(cache, target_len, q, aliases))

                restore_hybrid_cache(cache, snap_ab)
                ids_br = tok.encode(f"\n\nQuestion: {q}", add_special_tokens=False)
                _ = model.model(
                    input_ids=torch.tensor([ids_br], dtype=torch.long, device=device),
                    cache=cache,
                    cache_position=torch.arange(target_len, target_len + len(ids_br), device=device),
                    use_cache=True,
                    return_dict=True,
                )
                restore_hybrid_cache(cache, snap_ab)
                hits["live_branch_restore"].append(_answer_from_cache(cache, target_len, q, aliases))

            for m in adapt_mods:
                m.enabled = False
            restore_hybrid_cache(cache, snap_s0)
            cap_a, cap_b = {}, {}
            orig_gdn = {}

            def _mk_c(store: Dict[int, torch.Tensor]):
                def _f(l_idx: int, orig_fn: Any):
                    def _w(self_mod, hidden_states, *args, **kwargs):
                        store[l_idx] = hidden_states.detach()
                        return orig_fn(hidden_states, *args, **kwargs)
                    return _w
                return _f

            for l_idx, mod in gdn_layers:
                orig_gdn[l_idx] = mod.forward
                mod.forward = types.MethodType(_mk_c(cap_a)(l_idx, orig_gdn[l_idx]), mod)
            _ = model.model(
                input_ids=torch.tensor([ids_a], dtype=torch.long, device=device),
                cache=cache, cache_position=torch.arange(pre_len, pre_len + la, device=device),
                use_cache=True, return_dict=True,
            )
            for l_idx, mod in gdn_layers:
                mod.forward = orig_gdn[l_idx]
            snap_a = snapshot_hybrid_cache(cache)

            restore_hybrid_cache(cache, snap_s0)
            for l_idx, mod in gdn_layers:
                mod.forward = types.MethodType(_mk_c(cap_b)(l_idx, orig_gdn[l_idx]), mod)
            _ = model.model(
                input_ids=torch.tensor([ids_b], dtype=torch.long, device=device),
                cache=cache, cache_position=torch.arange(pre_len, pre_len + lb, device=device),
                use_cache=True, return_dict=True,
            )
            for l_idx, mod in gdn_layers:
                mod.forward = orig_gdn[l_idx]
            snap_b = snapshot_hybrid_cache(cache)

            delta_b = torch.full((lb,), la, dtype=torch.long, device=device)

            def _apply_splice(use_hypic: bool) -> None:
                restore_hybrid_cache(cache, snap_b)
                for l_idx in full_indices:
                    k_a = snap_a[l_idx]["keys"]
                    v_a = snap_a[l_idx]["values"]
                    k_b_only = snap_b[l_idx]["keys"][:, :, pre_len : pre_len + lb, :]
                    v_b_only = snap_b[l_idx]["values"][:, :, pre_len : pre_len + lb, :]
                    k_b_rot = _apply_rope_delta_on_keys(k_b_only, delta_b, rotary_emb)
                    cache.layers[l_idx].keys = torch.cat([k_a, k_b_rot], dim=2)
                    cache.layers[l_idx].values = torch.cat([v_a, v_b_only], dim=2)
                for l_idx, mod in gdn_layers:
                    if use_hypic:
                        cs0 = snap_s0[l_idx]["conv_states"][0]
                        csa = snap_a[l_idx]["conv_states"][0]
                        qa, ka, va, ga, ba = extract_gdn_qkvgb_from_module(mod, cap_a[l_idx], conv_state_in=cs0)
                        phi_a, del_a, _ = _compute_passage_gdn_operator(qa, ka, va, ga, ba)
                        qb, kb, vb, gb, bb = extract_gdn_qkvgb_from_module(mod, cap_b[l_idx], conv_state_in=csa)
                        phi_b, del_b, _ = _compute_passage_gdn_operator(qb, kb, vb, gb, bb)
                        s0_t = snap_s0[l_idx]["recurrent_states"][0]
                        s_a = torch.einsum("hde,hef->hdf", phi_a, s0_t[0].float()) + del_a
                        s_ab = (torch.einsum("hde,hef->hdf", phi_b, s_a) + del_b).unsqueeze(0)
                        cache.layers[l_idx].recurrent_states[0] = s_ab.to(s0_t.dtype)
                    lay_g = cache.layers[l_idx]
                    if hasattr(lay_g, "cumulative_length_linear"):
                        lay_g.cumulative_length_linear = torch.tensor(target_len, dtype=torch.long, device=lay_g.cumulative_length_linear.device)

            _apply_splice(use_hypic=True)
            for m in adapt_mods:
                m.enabled = True
            hits["independent_spliced_hypic"].append(_answer_from_cache(cache, target_len, q, aliases))
            if include_all_4:
                _apply_splice(use_hypic=False)
                hits["independent_spliced_naive_gdn"].append(_answer_from_cache(cache, target_len, q, aliases))

            if (i + 1) % 100 == 0 or (i + 1) == eval_items_n:
                if include_all_4:
                    print(
                        f"  [G3 {i+1}/{eval_items_n}] contig={100*np.mean(hits['contiguous_prefill']):.1f}% | "
                        f"branch={100*np.mean(hits['live_branch_restore']):.1f}% | "
                        f"indep_hypic={100*np.mean(hits['independent_spliced_hypic']):.1f}% | "
                        f"indep_naive_gdn={100*np.mean(hits['independent_spliced_naive_gdn']):.1f}%",
                        flush=True,
                    )
                else:
                    print(f"  [G3 post-adapt {i+1}/{eval_items_n}] indep_hypic={100*np.mean(hits['independent_spliced_hypic']):.1f}%", flush=True)

        return {k: round(100.0 * float(np.mean(v)), 2) for k, v in hits.items() if v}

    print(f"[G3 4B] Measuring splice tax on 2Wiki[:{n}]...", flush=True)
    before = _measure_arms(n, include_all_4=True)

    b1_path = RESULTS_P2 / "exp_b1_f2_eviction_state_only.json"
    b1_ref = None
    if b1_path.exists():
        b1_j = json.loads(b1_path.read_text(encoding="utf-8"))
        b1_blk = b1_j.get("b1", b1_j.get("b1_eviction", {}))
        if "arms" in b1_blk:
            b1_ref = {
                "b1_guided_100_em_pct": b1_blk["arms"]["guided_1.0"]["em_pct"],
                "b1_guided_25_gaps_em_pct": b1_blk["arms"]["guided_0.25_gaps"]["em_pct"],
                "b1_guided_25_compact_em_pct": b1_blk["arms"]["guided_0.25_compact"]["em_pct"],
            }

    tax_hypic = round(before["contiguous_prefill"] - before["independent_spliced_hypic"], 2)
    tax_naive = round(before["contiguous_prefill"] - before["independent_spliced_naive_gdn"], 2)
    print(f"[G3 4B] Measured tax: HYPIC={tax_hypic:+.2f} pp | naive_GDN={tax_naive:+.2f} pp (threshold >= 5.0 pp)", flush=True)

    after_adapt = None
    if tax_hypic >= 5.0:
        print(f"[G3 4B] Splice tax ({tax_hypic:.2f} pp >= 5.0 pp) detected! Training 500-step rank-4 splice adapter...", flush=True)
        for p in model.parameters():
            p.requires_grad_(False)
        adapt_mods = []
        adapt_params = []
        for l_idx, mod in full_layers:
            lo = _ToggleLoRALinear(mod.o_proj, rank=4, alpha=8.0)
            mod.o_proj = lo
            adapt_mods.append(lo)
            adapt_params.extend([lo.lora_a, lo.lora_b])
        opt = torch.optim.AdamW(adapt_params, lr=2e-4, weight_decay=1e-2)
        tr_items = _load_musique_train_items(max_items=600)
        with torch.no_grad():
            for m in adapt_mods:
                m.enabled = False
            out_s0 = model.model(input_ids=torch.tensor([ids_pre], dtype=torch.long, device=device), use_cache=True, return_dict=True)
            cache = getattr(out_s0, "cache", None) or out_s0.past_key_values
            snap_s0 = snapshot_hybrid_cache(cache)

        rng = random.Random(42)
        opt.zero_grad(set_to_none=True)
        for step in range(1, 501):
            it = tr_items[rng.randrange(len(tr_items))]
            ids_a = tok.encode(f"\n[1] {it['p1_text']}", add_special_tokens=False)
            ids_b = tok.encode(f"\n[2] {it['p2_text']}", add_special_tokens=False)
            la, lb = len(ids_a), len(ids_b)
            pos_start = pre_len + la + lb
            with torch.no_grad():
                for m in adapt_mods:
                    m.enabled = False
                cap_a, cap_b, orig_gdn = {}, {}, {}

                def _mk_ct(store: Dict[int, torch.Tensor]):
                    def _f(l_idx: int, orig_fn: Any):
                        def _w(self_mod, hidden_states, *args, **kwargs):
                            store[l_idx] = hidden_states.detach()
                            return orig_fn(hidden_states, *args, **kwargs)
                        return _w
                    return _f

                restore_hybrid_cache(cache, snap_s0)
                for l_idx, mod in gdn_layers:
                    orig_gdn[l_idx] = mod.forward
                    mod.forward = types.MethodType(_mk_ct(cap_a)(l_idx, orig_gdn[l_idx]), mod)
                _ = model.model(input_ids=torch.tensor([ids_a], dtype=torch.long, device=device), cache=cache,
                                cache_position=torch.arange(pre_len, pre_len + la, device=device), use_cache=True, return_dict=True)
                for l_idx, mod in gdn_layers:
                    mod.forward = orig_gdn[l_idx]
                snap_a = snapshot_hybrid_cache(cache)

                restore_hybrid_cache(cache, snap_s0)
                for l_idx, mod in gdn_layers:
                    mod.forward = types.MethodType(_mk_ct(cap_b)(l_idx, orig_gdn[l_idx]), mod)
                _ = model.model(input_ids=torch.tensor([ids_b], dtype=torch.long, device=device), cache=cache,
                                cache_position=torch.arange(pre_len, pre_len + lb, device=device), use_cache=True, return_dict=True)
                for l_idx, mod in gdn_layers:
                    mod.forward = orig_gdn[l_idx]
                snap_b = snapshot_hybrid_cache(cache)

                delta_b = torch.full((lb,), la, dtype=torch.long, device=device)
                restore_hybrid_cache(cache, snap_b)
                for l_idx in full_indices:
                    k_a, v_a = snap_a[l_idx]["keys"], snap_a[l_idx]["values"]
                    k_b_rot = _apply_rope_delta_on_keys(snap_b[l_idx]["keys"][:, :, pre_len : pre_len + lb, :], delta_b, rotary_emb)
                    cache.layers[l_idx].keys = torch.cat([k_a, k_b_rot], dim=2)
                    cache.layers[l_idx].values = torch.cat([v_a, snap_b[l_idx]["values"][:, :, pre_len : pre_len + lb, :]], dim=2)
                for l_idx, mod in gdn_layers:
                    cs0 = snap_s0[l_idx]["conv_states"][0]
                    csa = snap_a[l_idx]["conv_states"][0]
                    qa, ka, va, ga, ba = extract_gdn_qkvgb_from_module(mod, cap_a[l_idx], conv_state_in=cs0)
                    phi_a, del_a, _ = _compute_passage_gdn_operator(qa, ka, va, ga, ba)
                    qb, kb, vb, gb, bb = extract_gdn_qkvgb_from_module(mod, cap_b[l_idx], conv_state_in=csa)
                    phi_b, del_b, _ = _compute_passage_gdn_operator(qb, kb, vb, gb, bb)
                    s0_t = snap_s0[l_idx]["recurrent_states"][0]
                    s_a = torch.einsum("hde,hef->hdf", phi_a, s0_t[0].float()) + del_a
                    s_ab = (torch.einsum("hde,hef->hdf", phi_b, s_a) + del_b).unsqueeze(0)
                    cache.layers[l_idx].recurrent_states[0] = s_ab.to(s0_t.dtype)
                    lay_g = cache.layers[l_idx]
                    if hasattr(lay_g, "cumulative_length_linear"):
                        lay_g.cumulative_length_linear = torch.tensor(pos_start, dtype=torch.long, device=lay_g.cumulative_length_linear.device)

            for l_idx in full_indices:
                cache.layers[l_idx].keys = cache.layers[l_idx].keys.detach().clone()
                cache.layers[l_idx].values = cache.layers[l_idx].values.detach().clone()
            for l_idx, _ in gdn_layers:
                lay_g = cache.layers[l_idx]
                if isinstance(lay_g.recurrent_states, dict):
                    lay_g.recurrent_states = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in lay_g.recurrent_states.items()}
                else:
                    lay_g.recurrent_states = [(v.detach().clone() if torch.is_tensor(v) else v) for v in lay_g.recurrent_states]
                if isinstance(lay_g.conv_states, dict):
                    lay_g.conv_states = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in lay_g.conv_states.items()}
                else:
                    lay_g.conv_states = [(v.detach().clone() if torch.is_tensor(v) else v) for v in lay_g.conv_states]
            cache.update_recurrent_state = lambda states, layer_idx, *a, **k: states
            cache.update_conv_state = lambda states, layer_idx, *a, **k: states

            for m in adapt_mods:
                m.enabled = True
            q_ids = tok.encode(f"\n\nQuestion: {it['question']}\nAnswer:{asst_hdr}", add_special_tokens=False)
            ans_ids = tok.encode(it["answer"].strip(), add_special_tokens=False) + [tok.eos_token_id]
            inp_ids = q_ids + ans_ids
            out = model(
                input_ids=torch.tensor([inp_ids], dtype=torch.long, device=device),
                cache=cache,
                cache_position=torch.arange(pos_start, pos_start + len(inp_ids), device=device),
                use_cache=True,
                return_dict=True,
            )
            logits = out.logits[0, len(q_ids) - 1 : len(inp_ids) - 1, :].float()
            targets = torch.tensor(ans_ids, dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, targets) / 4.0
            loss.backward()
            if step % 4 == 0 or step == 500:
                torch.nn.utils.clip_grad_norm_(adapt_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if step % 100 == 0:
                print(f"  [G3 adapt] step {step}/500 loss={loss.item()*4:.4f}", flush=True)

        after_adapt = _measure_arms(n, include_all_4=False, adapt_mods=adapt_mods)
        print(f"[G3 4B POST-ADAPT] indep_hypic={after_adapt['independent_spliced_hypic']:.2f}% (was {before['independent_spliced_hypic']:.2f}%)", flush=True)
    else:
        print(f"[G3 4B] Splice tax < 5.0 pp ({tax_hypic:+.2f} pp) — skipping training per spec!", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "experiment": "G3_The_Splice_Tax_Qwen35_4B",
        "n": n,
        "before_training": before,
        "b1_evicted_reference": b1_ref,
        "tax_independent_hypic_pp": tax_hypic,
        "tax_independent_naive_gdn_pp": tax_naive,
        "trained_500_steps": bool(tax_hypic >= 5.0),
        "after_training": after_adapt,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (RESULTS_P2 / "exp_g3_splice_tax.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["g1_extract", "g2", "g3"], choices=["g1_extract", "g2", "g3"])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    ensure_dirs()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    for t in args.tasks:
        print(f"\n{'='*72}\nSTARTING TASK {t.upper()}\n{'='*72}", flush=True)
        if t == "g1_extract":
            run_g1_extract_10k(device)
        elif t == "g2":
            run_g2_branch_only_lora(device)
        elif t == "g3":
            run_g3_splice_tax(device)


if __name__ == "__main__":
    main()
