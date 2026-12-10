from __future__ import annotations

import argparse
import gc
import json
import re
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

from scry.frozen_study.retrieval.prompts import FEWSHOT_D2B, build_qa_prompt, compute_em_and_f1
from scry.frozen_study.retrieval.bm25 import bm25_tokenize as _bm25_tok
from scry.frozen_study.prefill.cache import restore_hybrid_cache, snapshot_hybrid_cache
from scry.frozen_study.prefill.probes import apply_head_logistic_np, fit_head_logistic
from scry.frozen_study.retrieval.prompts import build_bridge_prompt as _build_bridge_prompt
from scry.frozen_study.retrieval.adasparse import extract_adasparse_kept as _extract_adasparse_kept, terms_from_kept as _terms_from_kept
from scry.frozen_study.retrieval.adasparse import build_classic_tfidf_prf_terms
from scry.frozen_study.retrieval.bm25 import search_bm25_topL_scores
from scry.frozen_study.retrieval.glr import GLR_BM25
from scry.frozen_study.retrieval.bm25 import FastSparseBM25
from scry.frozen_study.retrieval.prompts import build_search_query_prompt as _build_search_query_prompt
from scry.frozen_study.retrieval.adasparse import shuffle_attn_list as _shuffle_attn_list
from scry.frozen_study.retrieval.bm25 import build_weighted_added_bm25_terms
from scry.frozen_study.retrieval.glr import decode_glr_text_span_multi
from scry.frozen_study.retrieval.prompts import extract_oracle_additions_multi
from scry.frozen_study.retrieval.prompts import score_arm_multi
from scry.frozen_study.prefill.cache import get_chat_parts as _get_chat_parts, get_stop_ids as _get_stop_ids
from scry.frozen_study.retrieval.adasparse import ADA_CFG
from scry.frozen_study.retrieval.prompts import score_title_chain_hits
from scry.frozen_study.retrieval.fusion import fuse_shafer76_ds_with_rel
from scry.frozen_study.config import resolve_weight_path
from scry.frozen_study.experiments.common import (
    ALL_QWEN35_TAGS,
    CACHE_P2,
    QWEN4B_HEAD_CKPT,
    RESULTS_P2,
    batched_greedy_decode_with_margin,
    compute_gdn_exact_q_to_p_weights,
    ensure_dirs,
    extract_gdn_qkvgb_from_module,
    get_qwen35_layers,
    load_dataset_cell,
    load_musique_train_400,
    load_qwen35_model,
)
from scry.frozen_study.stats.noninferiority import paired_binary_noninferiority


def _is_malformed_query(s: str) -> bool:
    st = (s or "").strip()
    if len(st) < 2:
        return True
    toks = _bm25_tok(st)
    if len(toks) == 0 or len(toks) > 25:
        return True
    low = st.lower()
    if any(bad in low for bad in ("thinking process", "i cannot", "unknown", "n/a", "none", "sorry")):
        return True
    return False


@torch.inference_mode()
def extract_qwen35_pass0_and_attn(
    model: Any,
    tok: Any,
    model_id: str,
    questions: Sequence[str],
    passage_pairs: Sequence[Tuple[str, str]],
    device: torch.device,
    hm_attn: Optional[Dict[str, Any]] = None,
    bridge_answers: Optional[Sequence[str]] = None,
    capture_gdn_indices: Optional[set] = None,
    save_pass0_indices: Optional[set] = None,
    tag: str = "",
) -> Dict[str, Any]:
    t0 = time.time()
    n = len(questions)
    user_hdr, _, _ = _get_chat_parts(tok, model_id)
    full_layers, gdn_layers = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    gdn_indices = [i for i, _ in gdn_layers]

    x_attn_tr: List[torch.Tensor] = []
    x_gdn_tr: List[torch.Tensor] = []
    y_tr: List[torch.Tensor] = []

    eval_attn: List[List[np.ndarray]] = []
    cs_all: List[List[List[Tuple[int, int]]]] = []
    pass0_items: Dict[int, Dict[str, Any]] = {}

    for i in range(n):
        q = str(questions[i])
        p1_txt, p2_txt = passage_pairs[i]
        pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:\n[1] "
        mid = "\n[2] "
        full_str = pre + p1_txt + mid + p2_txt + f"\n\nQuestion: {q}"
        p1_cs, p1_ce = len(pre), len(pre) + len(p1_txt)
        p2_cs, p2_ce = p1_ce + len(mid), p1_ce + len(mid) + len(p2_txt)
        q_cs = p2_ce + len("\n\nQuestion: ")

        enc = tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        p1_tidx, p1_csl, p2_tidx, p2_csl, q_tidx, q_csl = [], [], [], [], [], []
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
                q_csl.append((max(0, cs - q_cs), min(len(q), ce - q_cs)))
        if not q_tidx:
            q_tidx = [len(ids) - 1]
            q_csl = [(0, len(q))]
        qs_r, qe_r = q_tidx[0], q_tidx[-1] + 1
        l1, l2 = len(p1_tidx), len(p2_tidx)
        p_idx_t = torch.tensor(p1_tidx + p2_tidx, dtype=torch.long, device=device)

        need_gdn = (capture_gdn_indices is not None and i in capture_gdn_indices)
        need_p0 = (save_pass0_indices is not None and i in save_pass0_indices)

        cap_attn_qxp: Dict[int, torch.Tensor] = {}
        cap_gdn_in: Dict[int, torch.Tensor] = {}
        orig_full = {}
        orig_gdn = {}

        def _mw_full(l_idx: int, orig_fn: Any):
            def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                out_f = orig_fn(
                    hidden_states, position_embeddings, attention_mask=attention_mask,
                    cache=cache, **kwargs
                )
                _, q_len, _ = hidden_states.shape
                input_shape = hidden_states.shape[:-1]
                hd = self_attn.head_dim
                q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*input_shape, -1, hd * 2), 2, dim=-1)
                q_s = self_attn.q_norm(q_s).transpose(1, 2)
                k_s = self_attn.k_norm(self_attn.k_proj(hidden_states).view(*input_shape, -1, hd)).transpose(1, 2)
                cos, sin = position_embeddings
                q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
                logits = (torch.matmul(q_s[0, :, qs_r:qe_r, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                q_abs = torch.arange(qs_r, qe_r, device=logits.device).unsqueeze(1)
                k_abs = torch.arange(q_len, device=logits.device).unsqueeze(0)
                logits = logits.masked_fill(k_abs > q_abs, -1e9)
                probs = F.softmax(logits, dim=-1)[:, :, p_idx_t]
                cap_attn_qxp[l_idx] = probs.detach().cpu()
                return out_f
            return _w

        for l_idx, mod in full_layers:
            orig_full[l_idx] = mod.forward
            mod.forward = types.MethodType(_mw_full(l_idx, orig_full[l_idx]), mod)

        if need_gdn:
            def _mw_gdn(l_idx: int, orig_fn: Any):
                def _w(self_mod, hidden_states, *args, **kwargs):
                    cap_gdn_in[l_idx] = hidden_states.detach()
                    return orig_fn(hidden_states, *args, **kwargs)
                return _w
            for l_idx, mod in gdn_layers:
                orig_gdn[l_idx] = mod.forward
                mod.forward = types.MethodType(_mw_gdn(l_idx, orig_gdn[l_idx]), mod)

        out_m = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
        last_q_resid = out_m.last_hidden_state[0, -1].detach().to(torch.float16).cpu()

        for l_idx, mod in full_layers:
            mod.forward = orig_full[l_idx]
        if need_gdn:
            for l_idx, mod in gdn_layers:
                mod.forward = orig_gdn[l_idx]

        qxp = torch.cat([cap_attn_qxp[l] for l in full_indices], dim=0)
        raw_qmax = qxp.max(dim=1).values
        norm_qmax = raw_qmax / raw_qmax.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        gdn_qmax_energy = None
        if need_gdn:
            gdn_per_layer = []
            q_pos_list = list(range(qs_r, qe_r))
            for l_idx, mod in gdn_layers:
                q_s, k_s, v_s, g_s, b_s = extract_gdn_qkvgb_from_module(mod, cap_gdn_in[l_idx])
                c_all, v_norm = compute_gdn_exact_q_to_p_weights(q_s, k_s, v_s, g_s, b_s, q_positions=q_pos_list, p_indices=p_idx_t)
                energy = c_all.abs().max(dim=1).values * v_norm
                gdn_per_layer.append(energy.detach().cpu())
            gdn_qmax_energy = torch.cat(gdn_per_layer, dim=0)
            gdn_qmax_energy = gdn_qmax_energy / gdn_qmax_energy.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        if bridge_answers is not None:
            br = bridge_answers[i].strip().lower()
            if br:
                y_tok = torch.zeros(l1 + l2, dtype=torch.float32)
                for off_base, p_txt, csl in ((0, p1_txt, p1_csl), (l1, p2_txt, p2_csl)):
                    pl = p_txt.lower()
                    pos = pl.find(br)
                    while pos != -1:
                        end_pos = pos + len(br)
                        for ti_l, (cs, ce) in enumerate(csl):
                            if ce > pos and cs < end_pos:
                                y_tok[off_base + ti_l] = 1.0
                        pos = pl.find(br, pos + 1)
                if y_tok.sum().item() > 0:
                    x_attn_tr.append(norm_qmax.T.to(torch.float16))
                    if gdn_qmax_energy is not None:
                        x_gdn_tr.append(gdn_qmax_energy.T.to(torch.float16))
                    y_tr.append(y_tok)

        if hm_attn is not None:
            a_1d = apply_head_logistic_np(norm_qmax, hm_attn)
            eval_attn.append([a_1d[:l1].astype(np.float32), a_1d[l1:].astype(np.float32)])
        cs_all.append([p1_csl, p2_csl])

        if need_p0:
            pass0_items[i] = {
                "attn_qxp_unnorm": qxp.to(torch.float16),
                "raw_q_to_p_mass": qxp.sum(dim=-1).to(torch.float16),
                "gdn_qmax_energy": gdn_qmax_energy.to(torch.float16) if gdn_qmax_energy is not None else None,
                "last_q_resid": last_q_resid,
                "l1": l1,
                "l2": l2,
                "cs_p1": p1_csl,
                "cs_p2": p2_csl,
                "q_csl": q_csl,
            }

        if (i + 1) % 250 == 0 or (i + 1) == n:
            dt = time.time() - t0
            print(f"  [{tag}] {i + 1}/{n} ({dt:.1f}s | {1000.0 * dt / (i + 1):.1f} ms/q)", flush=True)

    return {
        "x_attn_tr": x_attn_tr,
        "x_gdn_tr": x_gdn_tr,
        "y_tr": y_tr,
        "eval_attn": eval_attn,
        "cs": cs_all,
        "pass0": pass0_items,
    }


@torch.inference_mode()
def run_a2_thinking_dose(
    model_tag: str,
    model: Any,
    tok: Any,
    model_id: str,
    hm_attn: Dict[str, Any],
    cell_2w: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    t_all = time.time()
    meta, bp, bm25, p1_all = cell_2w["meta"], cell_2w["bp"], cell_2w["bm25"], cell_2w["p1_all"]
    user_hdr, asst_hdr, _ = _get_chat_parts(tok, model_id)
    full_layers, _ = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    stop_ids = _get_stop_ids(tok)

    ks = [0, 8, 16, 32, 64]
    if model_tag in ("qwen35_4b", "qwen35_9b"):
        ks.append(128)

    n_main = 500
    or_500 = extract_oracle_additions_multi(meta[:n_main], bp, p1_all[:n_main])
    or_200 = extract_oracle_additions_multi(meta[:200], bp, p1_all[:200])

    max_k = max(ks)
    print(f"[A2 {model_tag}] Generating sampled branch thoughts (max_k={max_k}, T=0.6, top_p=0.95) on N={n_main}...", flush=True)
    torch.manual_seed(42)
    old_pad = tok.padding_side
    tok.padding_side = "left"

    thought_cue = f"\nLet's identify the missing bridge entity step by step:{asst_hdr}"
    thought_ids_all: List[List[int]] = []
    for s_idx, e_idx, mk in ([(0, 200, max_k), (200, n_main, 64)] if max_k == 128 else [(0, n_main, 64)]):
        prompts_br = [
            f"{user_hdr}{FEWSHOT_D2B}Reference passages:\n[1] {bp[p1_all[i][0]]}\n[2] {bp[p1_all[i][1]]}\n\nQuestion: {meta[i]['question']}{thought_cue}"
            for i in range(s_idx, e_idx)
        ]
        for b0 in range(0, len(prompts_br), 24):
            chunk = prompts_br[b0 : b0 + 24]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
            inp = enc["input_ids"].to(device)
            am = enc["attention_mask"].to(device)
            gen = model.generate(
                input_ids=inp,
                attention_mask=am,
                max_new_tokens=mk,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            gen_new = gen[:, inp.shape[1]:]
            for bi in range(gen_new.shape[0]):
                tids: List[int] = []
                for t in gen_new[bi].tolist():
                    if t in (tok.eos_token_id, tok.pad_token_id):
                        break
                    tids.append(int(t))
                thought_ids_all.append(tids)
    tok.padding_side = old_pad

    results_by_k: Dict[str, Any] = {}
    for k in ks:
        n_eval = 200 if k == 128 else n_main
        p2_k: List[List[int]] = []
        ms_list: List[float] = []
        actual_k_lens: List[int] = []
        t_k = time.time()

        for i in range(n_eval):
            q = str(meta[i]["question"])
            j0, j1 = int(p1_all[i][0]), int(p1_all[i][1])
            p1_txt, p2_txt = bp[j0], bp[j1]
            pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:\n[1] "
            mid = "\n[2] "
            prefix_q = pre + p1_txt + mid + p2_txt + f"\n\nQuestion: {q}"
            p1_cs, p1_ce = len(pre), len(pre) + len(p1_txt)
            p2_cs, p2_ce = p1_ce + len(mid), p1_ce + len(mid) + len(p2_txt)
            q_cs = p2_ce + len("\n\nQuestion: ")

            enc = tok(prefix_q, add_special_tokens=False, return_offsets_mapping=True)
            ids_base, offs = enc["input_ids"], enc["offset_mapping"]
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
                q_tidx = [len(ids_base) - 1]

            if k == 0:
                ids = ids_base
                rs, re_ = q_tidx[0], q_tidx[-1] + 1
                actual_k_lens.append(0)
            else:
                th_toks = thought_ids_all[i][:k]
                cue_ids = tok.encode(thought_cue, add_special_tokens=False)
                rs = len(ids_base) + len(cue_ids)
                ids = ids_base + cue_ids + th_toks
                re_ = len(ids) if th_toks else rs
                if re_ <= rs:
                    rs, re_ = q_tidx[0], q_tidx[-1] + 1
                actual_k_lens.append(len(th_toks))

            l1, l2 = len(p1_tidx), len(p2_tidx)
            p_idx_t = torch.tensor(p1_tidx + p2_tidx, dtype=torch.long, device=device)

            cap: Dict[int, torch.Tensor] = {}
            orig_f = {}

            def _mw(l_idx: int, orig_fn: Any):
                def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    out_f = orig_fn(
                        hidden_states, position_embeddings, attention_mask=attention_mask,
                        cache=cache, **kwargs
                    )
                    _, q_len, _ = hidden_states.shape
                    input_shape = hidden_states.shape[:-1]
                    hd = self_attn.head_dim
                    q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*input_shape, -1, hd * 2), 2, dim=-1)
                    q_s = self_attn.q_norm(q_s).transpose(1, 2)
                    k_s = self_attn.k_norm(self_attn.k_proj(hidden_states).view(*input_shape, -1, hd)).transpose(1, 2)
                    cos, sin = position_embeddings
                    q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                    k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
                    logits = (torch.matmul(q_s[0, :, rs:re_, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                    q_abs = torch.arange(rs, re_, device=logits.device).unsqueeze(1)
                    k_abs = torch.arange(q_len, device=logits.device).unsqueeze(0)
                    logits = logits.masked_fill(k_abs > q_abs, -1e9)
                    cap[l_idx] = F.softmax(logits, dim=-1)[:, :, p_idx_t].max(dim=1).values.detach().cpu()
                    return out_f
                return _w

            if i < 50:
                torch.cuda.synchronize(device)
                t_i0 = time.perf_counter()
            for l_idx, mod in full_layers:
                orig_f[l_idx] = mod.forward
                mod.forward = types.MethodType(_mw(l_idx, orig_f[l_idx]), mod)
            _ = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
            for l_idx, mod in full_layers:
                mod.forward = orig_f[l_idx]
            if i < 50:
                torch.cuda.synchronize(device)
                ms_list.append(1000.0 * (time.perf_counter() - t_i0))

            r_qm = torch.cat([cap[l] for l in full_indices], dim=0)
            r_qm = r_qm / r_qm.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            a_1d = apply_head_logistic_np(r_qm, hm_attn)
            kept, _, _ = _extract_adasparse_kept(
                q, [p1_txt, p2_txt], [p1_csl, p2_csl], [a_1d[:l1], a_1d[l1:]], bm25,
                k_max=int(ADA_CFG["k_max"]), alpha_mass=float(ADA_CFG["alpha_mass"]), tau_rel=float(ADA_CFG["tau_rel"]),
            )
            p2_k.append(bm25.search_weighted_topk(_terms_from_kept(q, kept, beta=float(ADA_CFG["beta_sparse"])), k=2, exclude=[j0, j1]))

        gen_total_ms = round(float(np.mean(ms_list)), 1)
        if k > 0:
            dec_times = []
            for ti_m in range(20):
                p_str = f"{user_hdr}{FEWSHOT_D2B}Reference passages:\n[1] {bp[p1_all[ti_m][0]]}\n[2] {bp[p1_all[ti_m][1]]}\n\nQuestion: {meta[ti_m]['question']}{thought_cue}"
                inp_t = torch.tensor([tok.encode(p_str, add_special_tokens=False)], dtype=torch.long, device=device)
                torch.cuda.synchronize(device)
                td0 = time.perf_counter()
                _ = model.generate(input_ids=inp_t, max_new_tokens=k, do_sample=True, temperature=0.6, top_p=0.95, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                torch.cuda.synchronize(device)
                dec_times.append(1000.0 * (time.perf_counter() - td0))
            gen_total_ms = round(float(np.mean(dec_times)), 1)

        or_use = or_200 if n_eval == 200 else or_500
        sc = score_arm_multi(meta[:n_eval], p1_all[:n_eval], p2_k, [f"a2_k{k}"] * n_eval, or_use["mention_in_p1"])
        results_by_k[f"k_{k}"] = {
            "k": k,
            "n": n_eval,
            "mean_thought_toks": round(float(np.mean(actual_k_lens)), 1),
            "chain_full_pct": sc["chain_full_pct"],
            "chain_hits": sc["chain_hits"],
            "read_prefill_ms": round(float(np.mean(ms_list)), 1),
            "total_branch_ms_bs1": gen_total_ms,
        }
        print(
            f"  [A2 {model_tag} k={k:3d}] (N={n_eval}, {time.time()-t_k:.1f}s) Chain={sc['chain_full_pct']:.2f}% | "
            f"avg_toks={results_by_k[f'k_{k}']['mean_thought_toks']} | branch_ms={results_by_k[f'k_{k}']['total_branch_ms_bs1']}",
            flush=True,
        )

    k0_hits = results_by_k["k_0"]["chain_hits"]
    tango_vs_k0 = {}
    for k in ks:
        if k == 0:
            continue
        n_e = results_by_k[f"k_{k}"]["n"]
        tango_vs_k0[f"k_{k}_vs_k_0"] = paired_binary_noninferiority(k0_hits[:n_e], results_by_k[f"k_{k}"]["chain_hits"], margin_pp=0.0)

    return {"by_k": results_by_k, "tango_vs_k0": tango_vs_k0, "elapsed_s": round(time.time() - t_all, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_tag", type=str, required=True, choices=list(ALL_QWEN35_TAGS))
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    ensure_dirs()
    t_all = time.time()
    device = torch.device(args.device)

    print(f"\n================ BATCH 1 PASS 0 + A1 + A2: {args.model_tag} ================", flush=True)
    model, tok, model_id = load_qwen35_model(args.model_tag, device)
    full_layers, gdn_layers = get_qwen35_layers(model)
    print(f"[{args.model_tag}] Loaded: {len(full_layers)} FullAttn layers, {len(gdn_layers)} GDN layers", flush=True)

    tr_feat_p = CACHE_P2 / f"train400_features_{args.model_tag}.pt"
    try:
        bundled_ckpt_p: Optional[Path] = resolve_weight_path(
            args.model_tag, verify_sha256=(args.model_tag == "qwen35_4b")
        )
    except FileNotFoundError:
        bundled_ckpt_p = None
    hm_ckpt_p = bundled_ckpt_p if bundled_ckpt_p is not None else (CACHE_P2 / f"head_weights_{args.model_tag}_400.pt")

    if tr_feat_p.exists() and hm_ckpt_p.exists():
        hm_attn = torch.load(hm_ckpt_p, map_location="cpu", weights_only=False)
        print(f"[{args.model_tag}] Loaded cached train400 features & head weights from {hm_ckpt_p}", flush=True)
    else:
        tr_rows, tr_pairs, tr_bridges = load_musique_train_400()
        ext_tr = extract_qwen35_pass0_and_attn(
            model, tok, model_id,
            [r["question"] for r in tr_rows], tr_pairs, device,
            bridge_answers=tr_bridges,
            capture_gdn_indices=set(range(len(tr_rows))),
            tag=f"Train400_{args.model_tag}",
        )
        torch.save({"x_attn": ext_tr["x_attn_tr"], "x_gdn": ext_tr["x_gdn_tr"], "y": ext_tr["y_tr"]}, tr_feat_p)
        if hm_ckpt_p.exists():
            hm_attn = torch.load(hm_ckpt_p, map_location="cpu", weights_only=False)
        else:
            hm_attn = fit_head_logistic([x.float() for x in ext_tr["x_attn_tr"]], ext_tr["y_tr"], l2_wd=0.05, use_log=True, device=device)
            torch.save(hm_attn, hm_ckpt_p)
        print(f"[{args.model_tag}] Saved train400 ({len(ext_tr['y_tr'])}/400 pos) -> {tr_feat_p}", flush=True)
        del ext_tr

    a1_cells: Dict[str, Any] = {}
    cell_2w_loaded = None

    for cname in ("2wiki", "musique", "hotpotqa"):
        cell = load_dataset_cell(cname)
        if cname == "2wiki":
            cell_2w_loaded = cell
        meta, bp, bm25, p1_all = cell["meta"], cell["bp"], cell["bm25"], cell["p1_all"]

        ext_idx = list(range(len(meta))) if cname == "musique" else cell["eval_idx"]
        panel_local_set = {ext_idx.index(gi) for gi in cell["panel_idx"]}
        if cname == "musique":
            panel_local_set |= {ext_idx.index(gi) for gi in cell["tune_idx"]}

        sub_meta = [meta[i] for i in ext_idx]
        sub_p1 = [p1_all[i] for i in ext_idx]
        sub_q = [str(m["question"]) for m in sub_meta]
        sub_pairs = [(bp[p1[0]], bp[p1[1]]) for p1 in sub_p1]

        ext = extract_qwen35_pass0_and_attn(
            model, tok, model_id, sub_q, sub_pairs, device,
            hm_attn=hm_attn,
            capture_gdn_indices=panel_local_set,
            save_pass0_indices=panel_local_set,
            tag=f"Pass0_{args.model_tag}_{cname}",
        )

        eval_local = [ext_idx.index(gi) for gi in cell["eval_idx"]]
        ev_meta = [sub_meta[li] for li in eval_local]
        ev_p1 = [sub_p1[li] for li in eval_local]
        ev_q = [sub_q[li] for li in eval_local]
        n_ev = len(ev_meta)
        or_d = extract_oracle_additions_multi(ev_meta, bp, ev_p1)

        gb_prompts = [_build_bridge_prompt(ev_q[i], [bp[ev_p1[i][0]], bp[ev_p1[i][1]]], few_shot=True) for i in range(n_ev)]
        gb, gbp, gbg, _, _ = batched_greedy_decode_with_margin(model, tok, gb_prompts, model_id, device, batch_size=24, max_new_tokens=20)
        gb = [x.strip(" .,:;\"'") for x in gb]

        gq_prompts = [_build_search_query_prompt(ev_q[i], [bp[ev_p1[i][0]], bp[ev_p1[i][1]]]) for i in range(n_ev)]
        gq, gqp, gqg, _, _ = batched_greedy_decode_with_margin(model, tok, gq_prompts, model_id, device, batch_size=24, max_new_tokens=32)
        gq = [re.sub(r"^(search\s*query|query)\s*:\s*", "", x, flags=re.IGNORECASE).strip(" .,:;\"'") for x in gq]

        p2_w1 = [bm25.search_text_topk(f"{ev_q[i]} {bp[ev_p1[i][0]]}", k=2, exclude=ev_p1[i]) for i in range(n_ev)]
        p2_tfidf = [bm25.search_weighted_topk(build_classic_tfidf_prf_terms(ev_q[i], [bp[ev_p1[i][0]], bp[ev_p1[i][1]]], bm25, beta_sparse=6.0, k_max=8), k=2, exclude=ev_p1[i]) for i in range(n_ev)]
        p2_gb4 = [bm25.search_weighted_topk(build_weighted_added_bm25_terms(ev_q[i], gb[i], mode="per_term", weight_val=4.0), k=2, exclude=ev_p1[i]) for i in range(n_ev)]
        p2_gq4 = [bm25.search_weighted_topk(build_weighted_added_bm25_terms(ev_q[i], gq[i], mode="per_term", weight_val=4.0), k=2, exclude=ev_p1[i]) for i in range(n_ev)]
        p2_or = [bm25.search_text_topk(f"{ev_q[i]} {or_d['span_added'][i]}", k=2, exclude=ev_p1[i]) for i in range(n_ev)]

        ev_attn_list = [ext["eval_attn"][li] for li in eval_local]
        ev_cs_list = [ext["cs"][li] for li in eval_local]

        p2_ada, p2_glr, p2_ds, p2_shuf = [], [], [], []
        ada_words_per_q: List[List[Tuple[str, float]]] = []
        bm25_ada_top10_scores: List[List[float]] = []

        for i in range(n_ev):
            q = ev_q[i]
            pids = ev_p1[i]
            ptxts = [bp[pids[0]], bp[pids[1]]]
            sp = decode_glr_text_span_multi(ptxts, ev_cs_list[i], ev_attn_list[i], **GLR_BM25)
            res_glr = search_bm25_topL_scores(bm25, [(t, float(c)) for t, c in Counter(_bm25_tok(f"{q} {sp}")).items()], L=50, exclude=pids)
            p2_glr.append([d for d, _ in res_glr[:2]] if len(res_glr) >= 2 else bm25.search_text_topk(q, k=2, exclude=pids))

            kept, _, _ = _extract_adasparse_kept(q, ptxts, ev_cs_list[i], ev_attn_list[i], bm25, k_max=8)
            ada_words_per_q.append([(w, round(6.0 * float(p), 4)) for w, p in kept])
            res_ada = search_bm25_topL_scores(bm25, _terms_from_kept(q, kept, beta=6.0), L=50, exclude=pids)
            bm25_ada_top10_scores.append([round(float(sc), 4) for _, sc in res_ada[:10]])
            p2_a = [d for d, _ in res_ada[:2]] if len(res_ada) >= 2 else bm25.search_text_topk(q, k=2, exclude=pids)
            p2_ada.append(p2_a)

            ds_sc, _, _ = fuse_shafer76_ds_with_rel(res_glr, res_ada, tau=2.0)
            p2_ds.append([d for d, _ in ds_sc[:2]] if len(ds_sc) >= 2 else p2_a)

            s_l = _shuffle_attn_list(ev_attn_list, i)
            ks, _, _ = _extract_adasparse_kept(q, ptxts, ev_cs_list[i], s_l, bm25, k_max=8)
            p2_shuf.append(bm25.search_weighted_topk(_terms_from_kept(q, ks, beta=6.0), k=2, exclude=pids))

        p2_lookup = {
            "whole_top1": p2_w1,
            "ctrl_tfidf_prf_k8": p2_tfidf,
            "control_shuffled_ada8": p2_shuf,
            "gen_bridge_3shot_w4": p2_gb4,
            "gen_query_w4": p2_gq4,
            "primary_glr_span": p2_glr,
            "primary_adasparse_k8": p2_ada,
            "sec_shafer76_ds_span_ada8": p2_ds,
            "oracle_span": p2_or,
        }
        arms = {
            aname: score_arm_multi(ev_meta, ev_p1, p2l, [aname] * n_ev, or_d["mention_in_p1"])
            for aname, p2l in p2_lookup.items()
        }
        arms["gen_bridge_3shot_w4"]["added_texts"] = gb
        arms["gen_query_w4"]["added_texts"] = gq
        arms["gen_bridge_3shot_w4"]["malformed_pct"] = round(100.0 * float(np.mean([_is_malformed_query(x) for x in gb])), 2)
        arms["gen_query_w4"]["malformed_pct"] = round(100.0 * float(np.mean([_is_malformed_query(x) for x in gq])), 2)
        arms["primary_adasparse_k8"]["p2_picks"] = p2_ada
        arms["primary_adasparse_k8"]["ada8_words_weights"] = ada_words_per_q

        em_arms = ["whole_top1", "gen_bridge_3shot_w4", "gen_query_w4", "primary_adasparse_k8", "sec_shafer76_ds_span_ada8", "control_shuffled_ada8", "oracle_span"]
        for aname in em_arms:
            qa_prompts = [build_qa_prompt("D2b", ev_q[i], [bp[j] for j in (ev_p1[i] + p2_lookup[aname][i])]) for i in range(n_ev)]
            preds, _, _, min_m, f_ent = batched_greedy_decode_with_margin(model, tok, qa_prompts, model_id, device, batch_size=24, max_new_tokens=20)
            em_h = [int(compute_em_and_f1(preds[i], ev_meta[i].get("aliases") or [ev_meta[i]["answer"]])[0]) for i in range(n_ev)]
            arms[aname]["e2e_em_pct"] = round(100.0 * float(np.mean(em_h)), 3)
            arms[aname]["em_hits"] = em_h
            arms[aname]["preds"] = preds
            arms[aname]["min_token_margins"] = min_m
            arms[aname]["first_token_entropies"] = f_ent
            ch = arms[aname]["chain_hits"]
            ch_idx = [i for i in range(n_ev) if ch[i] == 1]
            arms[aname]["em_given_chain_pct"] = round(100.0 * float(np.mean([em_h[i] for i in ch_idx])), 2) if ch_idx else 0.0

        best_write_key = "gen_query_w4" if arms["gen_query_w4"]["chain_full_pct"] >= arms["gen_bridge_3shot_w4"]["chain_full_pct"] else "gen_bridge_3shot_w4"
        best_write_em_key = "gen_query_w4" if arms["gen_query_w4"]["e2e_em_pct"] >= arms["gen_bridge_3shot_w4"]["e2e_em_pct"] else "gen_bridge_3shot_w4"
        tango = {
            "read_vs_best_write_chain": paired_binary_noninferiority(arms[best_write_key]["chain_hits"], arms["primary_adasparse_k8"]["chain_hits"], margin_pp=0.0),
            "read_vs_best_write_em": paired_binary_noninferiority(arms[best_write_em_key]["em_hits"], arms["primary_adasparse_k8"]["em_hits"], margin_pp=0.0),
            "read_vs_gb4_chain": paired_binary_noninferiority(arms["gen_bridge_3shot_w4"]["chain_hits"], arms["primary_adasparse_k8"]["chain_hits"], margin_pp=0.0),
            "read_vs_gq4_chain": paired_binary_noninferiority(arms["gen_query_w4"]["chain_hits"], arms["primary_adasparse_k8"]["chain_hits"], margin_pp=0.0),
            "read_vs_whole1_chain": paired_binary_noninferiority(arms["whole_top1"]["chain_hits"], arms["primary_adasparse_k8"]["chain_hits"], margin_pp=0.0),
        }

        p0_save = {
            "model_tag": args.model_tag,
            "cell": cname,
            "ext_global_indices": ext_idx,
            "panel_global_indices": cell["panel_idx"],
            "tune_global_indices": cell["tune_idx"],
            "items_by_global_idx": {ext_idx[li]: v for li, v in ext["pass0"].items()},
            "eval_ada8_chain_hits": {cell["eval_idx"][i]: arms["primary_adasparse_k8"]["chain_hits"][i] for i in range(n_ev)},
            "eval_ada8_em_hits": {cell["eval_idx"][i]: arms["primary_adasparse_k8"]["em_hits"][i] for i in range(n_ev)},
            "eval_ada8_min_margins": {cell["eval_idx"][i]: arms["primary_adasparse_k8"]["min_token_margins"][i] for i in range(n_ev)},
            "eval_ada8_first_ent": {cell["eval_idx"][i]: arms["primary_adasparse_k8"]["first_token_entropies"][i] for i in range(n_ev)},
            "eval_ada8_bm25_top10": {cell["eval_idx"][i]: bm25_ada_top10_scores[i] for i in range(n_ev)},
            "eval_ada8_p2_picks": {cell["eval_idx"][i]: p2_ada[i] for i in range(n_ev)},
            "eval_ada8_preds": {cell["eval_idx"][i]: arms["primary_adasparse_k8"]["preds"][i] for i in range(n_ev)},
            "eval_gq4_texts": {cell["eval_idx"][i]: gq[i] for i in range(n_ev)},
            "eval_gb4_texts": {cell["eval_idx"][i]: gb[i] for i in range(n_ev)},
            "eval_gq4_chain_hits": {cell["eval_idx"][i]: arms["gen_query_w4"]["chain_hits"][i] for i in range(n_ev)},
            "eval_gq4_em_hits": {cell["eval_idx"][i]: arms["gen_query_w4"]["em_hits"][i] for i in range(n_ev)},
        }
        p0_path = CACHE_P2 / f"pass0_{args.model_tag}_{cname}.pt"
        torch.save(p0_save, p0_path)

        a1_cells[cname] = {
            "n_eval": n_ev,
            "best_write_key": best_write_key,
            "arms": arms,
            "tango": tango,
        }
        c_rw = tango["read_vs_best_write_chain"]
        print(
            f"[A1 {args.model_tag:11s} {cname:8s}] W1={arms['whole_top1']['chain_full_pct']:.2f}%/{arms['whole_top1']['e2e_em_pct']:.2f}% | "
            f"Shuf={arms['control_shuffled_ada8']['chain_full_pct']:.2f}% | "
            f"GB4={arms['gen_bridge_3shot_w4']['chain_full_pct']:.2f}%/{arms['gen_bridge_3shot_w4']['e2e_em_pct']:.2f}% (malf={arms['gen_bridge_3shot_w4']['malformed_pct']}%) | "
            f"GQ4={arms['gen_query_w4']['chain_full_pct']:.2f}%/{arms['gen_query_w4']['e2e_em_pct']:.2f}% (malf={arms['gen_query_w4']['malformed_pct']}%) | "
            f"READ={arms['primary_adasparse_k8']['chain_full_pct']:.2f}%/{arms['primary_adasparse_k8']['e2e_em_pct']:.2f}% (EM|ch={arms['primary_adasparse_k8']['em_given_chain_pct']}%) | "
            f"Read-BestWrite={c_rw['diff_pp']:+.2f} {c_rw['tango_95_ci_pp']} | Or={arms['oracle_span']['chain_full_pct']:.2f}%",
            flush=True,
        )
        del ext
        gc.collect()

    a2_out = run_a2_thinking_dose(args.model_tag, model, tok, model_id, hm_attn, cell_2w_loaded, device)

    out_json = RESULTS_P2 / f"exp_a1_a2_{args.model_tag}.json"
    out_obj = {
        "experiment": "Phase2_Batch1_Pass0_A1_A2",
        "model_tag": args.model_tag,
        "model_id": model_id,
        "n_full_layers": len(full_layers),
        "n_gdn_layers": len(gdn_layers),
        "a1_cells": a1_cells,
        "a2_thinking_dose_2wiki": a2_out,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    out_json.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\n[DONE PASS0+A1+A2: {args.model_tag}] Saved {out_json} in {out_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
