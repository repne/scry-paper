from __future__ import annotations

import argparse
import gc
import json
import math
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

from scry.frozen_study.retrieval.prompts import FEWSHOT_D2B, build_qa_prompt, compute_em_and_f1
from scry.frozen_study.retrieval.bm25 import bm25_tokenize as _bm25_tok
from scry.frozen_study.prefill.cache import restore_hybrid_cache, snapshot_hybrid_cache
from scry.frozen_study.prefill.cache import greedy_decode_bs1_cached as _greedy_decode_bare_lm
from scry.frozen_study.prefill.probes import apply_head_logistic_np, fit_head_logistic
from scry.frozen_study.retrieval.adasparse import extract_adasparse_kept as _extract_adasparse_kept, terms_from_kept as _terms_from_kept
from scry.frozen_study.retrieval.bm25 import STOPWORDS, search_bm25_topL_scores
from scry.frozen_study.retrieval.glr import GLR_BM25
from scry.frozen_study.retrieval.bm25 import build_weighted_added_bm25_terms
from scry.frozen_study.retrieval.glr import decode_glr_text_span_multi
from scry.frozen_study.retrieval.prompts import extract_oracle_additions_multi
from scry.frozen_study.retrieval.prompts import score_arm_multi
from scry.frozen_study.prefill.cache import get_chat_parts as _get_chat_parts, get_stop_ids as _get_stop_ids
from scry.frozen_study.retrieval.adasparse import ADA_CFG
from scry.frozen_study.retrieval.fusion import fuse_shafer76_ds_with_rel
from scry.frozen_study.experiments.common import (
    ALL_QWEN35_TAGS,
    CACHE_P2,
    QWEN4B_HEAD_CKPT,
    RESULTS_P2,
    batched_greedy_decode_with_margin,
    ensure_dirs,
    get_qwen35_layers,
    load_dataset_cell,
    load_musique_train_400,
    load_qwen35_model,
)
from scry.frozen_study.experiments.phase2.exp_batch1_pass0_a1_a2 import extract_qwen35_pass0_and_attn
from scry.frozen_study.stats.noninferiority import paired_binary_noninferiority


def _set_gdn_decay_kappa(model: Any, orig_a_logs: Dict[int, torch.Tensor], kappa: float) -> None:
    _, gdn_layers = get_qwen35_layers(model)
    shift = math.log(kappa)
    for l_idx, mod in gdn_layers:
        with torch.no_grad():
            mod.A_log.copy_(orig_a_logs[l_idx] + shift)


def _snapshot_a_logs(model: Any) -> Dict[int, torch.Tensor]:
    _, gdn_layers = get_qwen35_layers(model)
    return {l_idx: mod.A_log.detach().clone() for l_idx, mod in gdn_layers}


def run_a4_decay_dial(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    cell = load_dataset_cell("2wiki")
    meta, bp, bm25, p1_all = cell["meta"][:500], cell["bp"], cell["bm25"], cell["p1_all"][:500]
    n = len(meta)
    qs = [str(m["question"]) for m in meta]
    pairs = [(bp[p1[0]], bp[p1[1]]) for p1 in p1_all]
    or_d = extract_oracle_additions_multi(meta, bp, p1_all)

    tr_rows, tr_pairs, tr_bridges = load_musique_train_400()
    hm_frozen = torch.load(QWEN4B_HEAD_CKPT, map_location="cpu", weights_only=False)

    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    orig_a_logs = _snapshot_a_logs(model)

    out_k: Dict[str, Any] = {}
    for kappa in (0.5, 1.0, 2.0):
        _set_gdn_decay_kappa(model, orig_a_logs, kappa)
        if kappa == 1.0:
            hm_refit = hm_frozen
        else:
            ext_tr = extract_qwen35_pass0_and_attn(
                model, tok, model_id, [r["question"] for r in tr_rows], tr_pairs, device,
                bridge_answers=tr_bridges, tag=f"A4_tr_k{kappa}",
            )
            hm_refit = fit_head_logistic([x.float() for x in ext_tr["x_attn_tr"]], ext_tr["y_tr"], l2_wd=0.05, use_log=True, device=device)

        ext_ev = extract_qwen35_pass0_and_attn(
            model, tok, model_id, qs, pairs, device, hm_attn=hm_frozen, tag=f"A4_ev_k{kappa}",
        )
        ext_ev_refit = ext_ev if kappa == 1.0 else extract_qwen35_pass0_and_attn(
            model, tok, model_id, qs, pairs, device, hm_attn=hm_refit, tag=f"A4_ev_refit_k{kappa}",
        )

        rec: Dict[str, Any] = {}
        modes = (("frozen_weights", ext_ev),) if kappa == 1.0 else (("frozen_weights", ext_ev), ("refit_weights", ext_ev_refit))
        for mode_name, ext_use in modes:
            p2_ada = []
            for i in range(n):
                pids = p1_all[i]
                kept, _, _ = _extract_adasparse_kept(qs[i], [bp[pids[0]], bp[pids[1]]], ext_use["cs"][i], ext_use["eval_attn"][i], bm25, k_max=8)
                p2_ada.append(bm25.search_weighted_topk(_terms_from_kept(qs[i], kept, beta=6.0), k=2, exclude=pids))
            sc = score_arm_multi(meta, p1_all, p2_ada, [f"a4_{kappa}_{mode_name}"] * n, or_d["mention_in_p1"])
            qa_prompts = [build_qa_prompt("D2b", qs[i], [bp[j] for j in (p1_all[i] + p2_ada[i])]) for i in range(n)]
            preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, qa_prompts, model_id, device, batch_size=24, max_new_tokens=20)
            em_h = [int(compute_em_and_f1(preds[i], meta[i].get("aliases") or [meta[i]["answer"]])[0]) for i in range(n)]
            sc["e2e_em_pct"] = round(100.0 * float(np.mean(em_h)), 3)
            sc["em_hits"] = em_h
            rec[mode_name] = sc
        if kappa == 1.0:
            rec["refit_weights"] = rec["frozen_weights"]
        out_k[f"kappa_{kappa}"] = rec
        print(
            f"[A4 kappa={kappa}] frozen={rec['frozen_weights']['chain_full_pct']:.2f}%/{rec['frozen_weights']['e2e_em_pct']:.2f}% | "
            f"refit={rec['refit_weights']['chain_full_pct']:.2f}%/{rec['refit_weights']['e2e_em_pct']:.2f}%",
            flush=True,
        )

    _set_gdn_decay_kappa(model, orig_a_logs, 1.0)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    base_ch = out_k["kappa_1.0"]["frozen_weights"]["chain_hits"]
    base_em = out_k["kappa_1.0"]["frozen_weights"]["em_hits"]
    tango = {}
    for kstr in ("kappa_0.5", "kappa_2.0"):
        for mode in ("frozen_weights", "refit_weights"):
            tango[f"{kstr}_{mode}_chain"] = paired_binary_noninferiority(base_ch, out_k[kstr][mode]["chain_hits"], margin_pp=0.0)
            tango[f"{kstr}_{mode}_em"] = paired_binary_noninferiority(base_em, out_k[kstr][mode]["em_hits"], margin_pp=0.0)

    res = {"experiment": "A4_Decay_Dial_4B_2Wiki500", "by_kappa": out_k, "tango_vs_k1": tango, "elapsed_s": round(time.time() - t0, 1)}
    (RESULTS_P2 / "exp_a4_decay_dial.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


@torch.inference_mode()
def run_b0_distractor_tax(device: torch.device, model_tags: Sequence[str] = ALL_QWEN35_TAGS) -> Dict[str, Any]:
    t0 = time.time()
    cell = load_dataset_cell("2wiki")
    meta, bp, bm25 = cell["meta"][:500], cell["bp"], cell["bm25"]
    n = len(meta)
    qs = [str(m["question"]) for m in meta]

    ctx_by_k: Dict[int, List[List[str]]] = {k: [] for k in (2, 4, 10, 20)}
    rng = np.random.default_rng(42)
    for i in range(n):
        g1, g2 = int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])
        dists = bm25.search_text_topk(qs[i], k=22, exclude=[g1, g2])
        for k in (2, 4, 10, 20):
            chosen = [g1, g2] + dists[: k - 2]
            perm = rng.permutation(len(chosen))
            ctx_by_k[k].append([bp[chosen[j]] for j in perm])

    out_m: Dict[str, Any] = {}
    for mtag in model_tags:
        model, tok, model_id = load_qwen35_model(mtag, device)
        out_m[mtag] = {}
        for k in (2, 4, 10, 20):
            bs = 16 if k <= 10 else 8
            prompts = [build_qa_prompt("D2b", qs[i], ctx_by_k[k][i]) for i in range(n)]
            preds, ptoks, _, _, _ = batched_greedy_decode_with_margin(model, tok, prompts, model_id, device, batch_size=bs, max_new_tokens=20)
            em_h = [int(compute_em_and_f1(preds[i], meta[i].get("aliases") or [meta[i]["answer"]])[0]) for i in range(n)]
            out_m[mtag][f"k_{k}"] = {
                "n_passages": k,
                "mean_prompt_toks": round(float(np.mean(ptoks)), 1),
                "em_pct": round(100.0 * float(np.mean(em_h)), 2),
                "em_hits": em_h,
            }
        b2 = out_m[mtag]["k_2"]["em_hits"]
        out_m[mtag]["tax_vs_k2"] = {
            f"k_{k}": paired_binary_noninferiority(b2, out_m[mtag][f"k_{k}"]["em_hits"], margin_pp=0.0)
            for k in (4, 10, 20)
        }
        print(
            f"[B0 {mtag:11s}] k2={out_m[mtag]['k_2']['em_pct']:.2f}% | k4={out_m[mtag]['k_4']['em_pct']:.2f}% | "
            f"k10={out_m[mtag]['k_10']['em_pct']:.2f}% | k20={out_m[mtag]['k_20']['em_pct']:.2f}%",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    res = {"experiment": "B0_Distractor_Tax_4Sizes_2Wiki500", "models": out_m, "elapsed_s": round(time.time() - t0, 1)}
    (RESULTS_P2 / "exp_b0_distractor_tax.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope_delta_on_keys(
    keys: torch.Tensor,
    delta_pos: torch.Tensor,
    rotary_emb: Any,
) -> torch.Tensor:
    # Qwen3.5 uses partial rotary embeddings; rotate only [:rot_dim] and pass [rot_dim:] through when compacting KV positions.
    inv_freq = rotary_emb.inv_freq.to(device=keys.device, dtype=torch.float32)
    rot_dim = inv_freq.shape[0] * 2
    freqs = torch.outer(delta_pos.float().to(keys.device), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[None, None, :, :]
    sin = emb.sin()[None, None, :, :]
    k_rot = keys[..., :rot_dim].float()
    k_pass = keys[..., rot_dim:]
    k_new = ((k_rot * cos) + (_rotate_half(k_rot) * sin)).to(keys.dtype)
    return torch.cat((k_new, k_pass), dim=-1) if k_pass.shape[-1] > 0 else k_new


@torch.inference_mode()
def run_b1_and_f2(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    cell = load_dataset_cell("2wiki")
    meta, bp, bm25 = cell["meta"][:500], cell["bp"], cell["bm25"]
    n = len(meta)
    qs = [str(m["question"]) for m in meta]

    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    hm_frozen = torch.load(QWEN4B_HEAD_CKPT, map_location="cpu", weights_only=False)
    full_layers, _ = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    user_hdr, asst_hdr, _ = _get_chat_parts(tok, model_id)
    stop_ids = _get_stop_ids(tok)
    orig_a_logs = _snapshot_a_logs(model)

    keep_fracs = [1.0, 0.5, 0.25, 0.10, 0.0]
    arms_b1: Dict[str, List[int]] = {
        "guided_1.0": [],
        "guided_0.5": [],
        "guided_0.25_gaps": [],
        "guided_0.25_compact": [],
        "guided_0.10": [],
        "state_only_0.0": [],
        "random_0.5": [],
        "random_0.25": [],
        "random_0.10": [],
        "inverted_0.5": [],
        "inverted_0.25": [],
        "inverted_0.10": [],
    }
    title_kept_fracs: Dict[str, List[float]] = {"guided_0.5": [], "guided_0.25": [], "guided_0.10": []}
    rng = np.random.default_rng(1234)

    def _eval_evicted_from_snap(
        cache: Any,
        snap: Any,
        snap_len: int,
        keep_mask_p: np.ndarray,
        p_tidx: List[int],
        q_str: str,
        compact_rope: bool = False,
    ) -> str:
        restore_hybrid_cache(cache, snap)
        drop_idx = [p_tidx[k] for k in range(len(p_tidx)) if not keep_mask_p[k]]
        keep_all = [pos for pos in range(snap_len) if pos not in set(drop_idx)]

        if compact_rope:
            keep_t = torch.tensor(keep_all, dtype=torch.long, device=device)
            new_pos = torch.arange(len(keep_all), dtype=torch.long, device=device)
            delta = new_pos - keep_t
            rotary_emb = model.model.rotary_emb
            for l_idx in full_indices:
                k_old = cache.layers[l_idx].keys[:, :, keep_t, :]
                v_old = cache.layers[l_idx].values[:, :, keep_t, :]
                cache.layers[l_idx].keys = _apply_rope_delta_on_keys(k_old, delta, rotary_emb)
                cache.layers[l_idx].values = v_old
            for lay in cache.layers:
                if hasattr(lay, "cumulative_length_linear"):
                    lay.cumulative_length_linear = torch.tensor(len(keep_all), dtype=torch.long, device=lay.cumulative_length_linear.device)
            cont_ids = tok.encode(f"\n\nQuestion: {q_str}\nAnswer:{asst_hdr}", add_special_tokens=False)
            c_pos = torch.arange(len(keep_all), len(keep_all) + len(cont_ids), device=device)
            out_c = model(
                input_ids=torch.tensor([cont_ids], dtype=torch.long, device=device),
                cache=cache,
                cache_position=c_pos,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            pred, _ = _greedy_decode_bare_lm(model, tok, out_c.logits[0, -1], cache, len(keep_all) + len(cont_ids), stop_ids, device, max_new=20)
            return pred

        drop_t = torch.tensor(drop_idx, dtype=torch.long, device=device) if drop_idx else None
        orig_fwds = {}
        if drop_t is not None and len(drop_t) > 0:
            def _mk_mask_hook(orig_fn: Any):
                def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    ql = hidden_states.shape[1]
                    if attention_mask is None:
                        klen = (cache.layers[self_attn.layer_idx].get_seq_length() + ql) if cache is not None else snap_len + ql
                        am = torch.ones((1, 1, ql, klen), dtype=torch.bool, device=hidden_states.device)
                        if ql > 1:
                            q_abs = torch.arange(klen - ql, klen, device=hidden_states.device).unsqueeze(1)
                            k_abs = torch.arange(klen, device=hidden_states.device).unsqueeze(0)
                            am = am & (k_abs <= q_abs)
                        am[:, :, :, drop_t] = False
                    elif attention_mask.dtype == torch.bool:
                        am = attention_mask.clone()
                        am[:, :, :, drop_t] = False
                    else:
                        am = attention_mask.clone()
                        am[:, :, :, drop_t] = torch.finfo(am.dtype).min
                    return orig_fn(
                        hidden_states, position_embeddings, attention_mask=am,
                        cache=cache, **kwargs
                    )
                return _w
            for l_idx, mod in full_layers:
                orig_fwds[l_idx] = mod.forward
                mod.forward = types.MethodType(_mk_mask_hook(orig_fwds[l_idx]), mod)

        cont_ids = tok.encode(f"\n\nQuestion: {q_str}\nAnswer:{asst_hdr}", add_special_tokens=False)
        out_c = model(
            input_ids=torch.tensor([cont_ids], dtype=torch.long, device=device),
            cache=cache,
            cache_position=torch.arange(snap_len, snap_len + len(cont_ids), device=device),
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        pred, _ = _greedy_decode_bare_lm(model, tok, out_c.logits[0, -1], cache, snap_len + len(cont_ids), stop_ids, device, max_new=20)
        for l_idx, mod in full_layers:
            if l_idx in orig_fwds:
                mod.forward = orig_fwds[l_idx]
        return pred

    print("[B1 4B] Running Eviction Curve (100%, 50%, 25% gaps+compact, 10%, 0%) on 2Wiki[:500]...", flush=True)
    t_b1 = time.time()
    for i in range(n):
        q = qs[i]
        aliases = meta[i].get("aliases") or [meta[i]["answer"]]
        g1, g2 = int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])
        d2 = bm25.search_text_topk(q, k=2, exclude=[g1, g2])
        pids4 = [g1, d2[0], g2, d2[1]]
        ptxts = [bp[pid] for pid in pids4]

        pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:"
        prefix_str = pre
        p_ranges: List[Tuple[int, int]] = []
        title_ranges: List[Tuple[int, int]] = []
        for idx_p, pt in enumerate(ptxts, start=1):
            hdr = f"\n[{idx_p}] "
            st = len(prefix_str) + len(hdr)
            prefix_str += hdr + pt
            en = len(prefix_str)
            p_ranges.append((st, en))
            sep = pt.find(":")
            title_ranges.append((st, st + (sep if 0 < sep <= 80 else min(40, len(pt)))))

        enc_pre = tok(prefix_str, add_special_tokens=False, return_offsets_mapping=True)
        ids_pre, offs_pre = enc_pre["input_ids"], enc_pre["offset_mapping"]
        p_tidx: List[int] = []
        is_title_tok: List[bool] = []
        for ti, (cs, ce) in enumerate(offs_pre):
            if ce <= cs:
                continue
            in_p = any(ce > ps and cs < pe for ps, pe in p_ranges)
            if in_p:
                p_tidx.append(ti)
                is_title_tok.append(any(ce > ts and cs < te for ts, te in title_ranges))
        snap_len = len(ids_pre)

        out_pre = model.model(input_ids=torch.tensor([ids_pre], dtype=torch.long, device=device), use_cache=True, return_dict=True)
        cache = getattr(out_pre, "cache", None) or out_pre.past_key_values
        snap = snapshot_hybrid_cache(cache)

        ids_br = tok.encode(f"\n\nQuestion: {q}", add_special_tokens=False)
        q_start_rel = len(tok.encode("\n\nQuestion:", add_special_tokens=False))
        qs_r, qe_r = min(q_start_rel, len(ids_br) - 1), len(ids_br)
        p_idx_t = torch.tensor(p_tidx, dtype=torch.long, device=device)
        cap: Dict[int, torch.Tensor] = {}
        orig_fwds = {}

        def _mw_read(l_idx: int, orig_fn: Any):
            def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                out_f = orig_fn(
                    hidden_states, position_embeddings, attention_mask=attention_mask,
                    cache=cache, **kwargs
                )
                input_shape = hidden_states.shape[:-1]
                hd = self_attn.head_dim
                q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*input_shape, -1, hd * 2), 2, dim=-1)
                q_s = self_attn.q_norm(q_s).transpose(1, 2)
                cos, sin = position_embeddings
                q_s, _ = apply_rotary_pos_emb(q_s, q_s, cos, sin)
                k_full = cache.layers[l_idx].keys
                k_rep = repeat_kv(k_full, self_attn.num_key_value_groups)
                logits = (torch.matmul(q_s[0, :, qs_r:qe_r, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                q_abs = torch.arange(snap_len + qs_r, snap_len + qe_r, device=logits.device).unsqueeze(1)
                k_abs = torch.arange(k_full.shape[2], device=logits.device).unsqueeze(0)
                logits = logits.masked_fill(k_abs > q_abs, -1e9)
                cap[l_idx] = F.softmax(logits, dim=-1)[:, :, p_idx_t].max(dim=1).values.detach().cpu()
                return out_f
            return _w

        for l_idx, mod in full_layers:
            orig_fwds[l_idx] = mod.forward
            mod.forward = types.MethodType(_mw_read(l_idx, orig_fwds[l_idx]), mod)
        _ = model.model(
            input_ids=torch.tensor([ids_br], dtype=torch.long, device=device),
            cache=cache,
            cache_position=torch.arange(snap_len, snap_len + len(ids_br), device=device),
            use_cache=True,
            return_dict=True,
        )
        for l_idx, mod in full_layers:
            mod.forward = orig_fwds[l_idx]

        r128 = torch.cat([cap[l] for l in full_indices], dim=0)
        r128 = r128 / r128.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        a_1d = apply_head_logistic_np(r128, hm_frozen)
        lp = len(p_tidx)
        order_desc = np.argsort(a_1d)[::-1]
        order_asc = order_desc[::-1]
        order_rand = rng.permutation(lp)
        t_arr = np.asarray(is_title_tok, dtype=bool)

        def _mask_top(order: np.ndarray, frac: float) -> np.ndarray:
            m = np.zeros(lp, dtype=bool)
            k_keep = int(round(frac * lp))
            if k_keep > 0:
                m[order[:k_keep]] = True
            return m

        for arm_name, mask_arr, compact in [
            ("guided_1.0", np.ones(lp, dtype=bool), False),
            ("guided_0.5", _mask_top(order_desc, 0.5), False),
            ("guided_0.25_gaps", _mask_top(order_desc, 0.25), False),
            ("guided_0.25_compact", _mask_top(order_desc, 0.25), True),
            ("guided_0.10", _mask_top(order_desc, 0.10), False),
            ("state_only_0.0", np.zeros(lp, dtype=bool), False),
            ("random_0.5", _mask_top(order_rand, 0.5), False),
            ("random_0.25", _mask_top(order_rand, 0.25), False),
            ("random_0.10", _mask_top(order_rand, 0.10), False),
            ("inverted_0.5", _mask_top(order_asc, 0.5), False),
            ("inverted_0.25", _mask_top(order_asc, 0.25), False),
            ("inverted_0.10", _mask_top(order_asc, 0.10), False),
        ]:
            pred = _eval_evicted_from_snap(cache, snap, snap_len, mask_arr, p_tidx, q, compact_rope=compact)
            arms_b1[arm_name].append(int(compute_em_and_f1(pred, aliases)[0]))
            if arm_name in ("guided_0.5", "guided_0.25_gaps", "guided_0.10") and t_arr.sum() > 0:
                tk_key = arm_name.replace("_gaps", "")
                title_kept_fracs[tk_key].append(float(mask_arr[t_arr].mean()))

        if (i + 1) % 100 == 0 or (i + 1) == n:
            print(
                f"  [B1 4B] {i+1}/{n} ({time.time()-t_b1:.1f}s) | "
                f"100%={100*np.mean(arms_b1['guided_1.0']):.1f}% | g25={100*np.mean(arms_b1['guided_0.25_gaps']):.1f}% "
                f"(comp={100*np.mean(arms_b1['guided_0.25_compact']):.1f}%) | r25={100*np.mean(arms_b1['random_0.25']):.1f}% | "
                f"0%(F2)={100*np.mean(arms_b1['state_only_0.0']):.1f}%",
                flush=True,
            )

    b1_summary = {k: {"em_pct": round(100.0 * float(np.mean(v)), 2), "em_hits": v} for k, v in arms_b1.items()}
    em_100 = b1_summary["guided_1.0"]["em_pct"]
    em_0 = b1_summary["state_only_0.0"]["em_pct"]
    headroom = round(em_100 - em_0, 2)
    b1_headroom_retention = {
        k: round(100.0 * (b1_summary[k]["em_pct"] - em_0) / max(0.01, headroom), 1)
        for k in arms_b1 if k not in ("guided_1.0", "state_only_0.0")
    }

    print("\n[F2 4B] Running State-Only Memory vs Length (2, 10, 40 passages; κ=1.0 and κ=0.5)...", flush=True)
    n_f2 = 250
    f2_res: Dict[str, Any] = {"n": n_f2, "by_kappa": {}}
    for kappa in (1.0, 0.5):
        _set_gdn_decay_kappa(model, orig_a_logs, kappa)
        nodoc_prompts = [f"{FEWSHOT_D2B}Question: {qs[i]}\nAnswer:" for i in range(n_f2)]
        nd_preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, nodoc_prompts, model_id, device, batch_size=24, max_new_tokens=20)
        nd_hits = [int(compute_em_and_f1(nd_preds[i], meta[i].get("aliases") or [meta[i]["answer"]])[0]) for i in range(n_f2)]
        nd_em = round(100.0 * float(np.mean(nd_hits)), 2)

        k_blk: Dict[str, Any] = {"no_doc_floor_em_pct": nd_em, "no_doc_hits": nd_hits, "by_len": {}}
        for npass in (2, 10, 40):
            full_hits, state_hits, doc_toks = [], [], []
            for i in range(n_f2):
                q = qs[i]
                aliases = meta[i].get("aliases") or [meta[i]["answer"]]
                g1, g2 = int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])
                dists = bm25.search_text_topk(q, k=max(0, npass - 2), exclude=[g1, g2])
                chosen = [g1] + dists[: max(0, (npass - 2) // 2)] + [g2] + dists[max(0, (npass - 2) // 2) : max(0, npass - 2)]
                pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:"
                prefix_str = pre
                p_start = len(pre)
                for idx_p, pid in enumerate(chosen, start=1):
                    prefix_str += f"\n[{idx_p}] {bp[pid]}"
                enc_pre = tok(prefix_str, add_special_tokens=False, return_offsets_mapping=True)
                ids_pre, offs_pre = enc_pre["input_ids"], enc_pre["offset_mapping"]
                p_tidx = [ti for ti, (cs, ce) in enumerate(offs_pre) if ce > p_start and ce > cs]
                doc_toks.append(len(p_tidx))
                snap_len = len(ids_pre)

                out_pre = model.model(input_ids=torch.tensor([ids_pre], dtype=torch.long, device=device), use_cache=True, return_dict=True)
                cache = getattr(out_pre, "cache", None) or out_pre.past_key_values
                snap = snapshot_hybrid_cache(cache)

                p_full = _eval_evicted_from_snap(cache, snap, snap_len, np.ones(len(p_tidx), dtype=bool), p_tidx, q, compact_rope=False)
                p_state = _eval_evicted_from_snap(cache, snap, snap_len, np.zeros(len(p_tidx), dtype=bool), p_tidx, q, compact_rope=False)
                full_hits.append(int(compute_em_and_f1(p_full, aliases)[0]))
                state_hits.append(int(compute_em_and_f1(p_state, aliases)[0]))

            f_em = round(100.0 * float(np.mean(full_hits)), 2)
            s_em = round(100.0 * float(np.mean(state_hits)), 2)
            ret = round(100.0 * (s_em - nd_em) / max(0.01, f_em - nd_em), 1)
            k_blk["by_len"][f"npass_{npass}"] = {
                "n_passages": npass,
                "mean_doc_toks": round(float(np.mean(doc_toks)), 1),
                "full_kv_em_pct": f_em,
                "state_only_em_pct": s_em,
                "retention_pct_of_openbook_gain": ret,
                "full_hits": full_hits,
                "state_hits": state_hits,
            }
            print(f"  [F2 kappa={kappa} npass={npass:2d}] doc_toks={np.mean(doc_toks):.0f} | floor={nd_em:.1f}% | full={f_em:.1f}% | state_only={s_em:.1f}% | retention={ret:.1f}%", flush=True)
        f2_res["by_kappa"][f"kappa_{kappa}"] = k_blk

    _set_gdn_decay_kappa(model, orig_a_logs, 1.0)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "experiment": "B1_Eviction_Curve_and_F2_StateOnly_Memory_4B",
        "b1": {
            "n": n,
            "headroom_100_minus_0_pp": headroom,
            "arms": b1_summary,
            "headroom_retention_pct": b1_headroom_retention,
            "title_kept_frac_mean": {k: round(float(np.mean(v)), 3) for k, v in title_kept_fracs.items()},
        },
        "f2": f2_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (RESULTS_P2 / "exp_b1_f2_eviction_state_only.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


@torch.inference_mode()
def run_b2_second_read(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    hm_frozen = torch.load(QWEN4B_HEAD_CKPT, map_location="cpu", weights_only=False)
    full_layers, _ = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    user_hdr, _, _ = _get_chat_parts(tok, model_id)

    out_cells: Dict[str, Any] = {}
    for cname in ("2wiki", "hotpotqa"):
        cell = load_dataset_cell(cname)
        p0_path = CACHE_P2 / f"pass0_qwen35_4b_{cname}.pt"
        p0 = torch.load(p0_path, map_location="cpu", weights_only=False)
        meta, bp, bm25, p1_all = cell["meta"][:500], cell["bp"], cell["bm25"], cell["p1_all"][:500]
        n = len(meta)
        or_d = extract_oracle_additions_multi(meta, bp, p1_all)

        depth_hits: Dict[str, Dict[int, List[int]]] = {
            a: {d: [] for d in (2, 5, 10, 20)}
            for a in ("ada8", "shafer_ds", "gb4", "gq4", "gq4_inview_only")
        }
        top10_ada_cands: List[List[int]] = []
        top10_gq4_cands: List[List[int]] = []

        for i in range(n):
            q = str(meta[i]["question"])
            pids = p1_all[i]
            ptxts = [bp[pids[0]], bp[pids[1]]]
            g1, g2 = int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])
            it = p0["items_by_global_idx"][i]
            raw_qm = it["attn_qxp_unnorm"].float().max(dim=1).values
            norm_qm = raw_qm / raw_qm.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            a_1d = apply_head_logistic_np(norm_qm, hm_frozen)
            l1 = it["l1"]
            a_pair = [a_1d[:l1], a_1d[l1:]]
            cs_pair = [it["cs_p1"], it["cs_p2"]]

            kept, _, _ = _extract_adasparse_kept(q, ptxts, cs_pair, a_pair, bm25, k_max=8)
            res_ada = search_bm25_topL_scores(bm25, _terms_from_kept(q, kept, beta=6.0), L=50, exclude=pids)
            sp_glr = decode_glr_text_span_multi(ptxts, cs_pair, a_pair, **GLR_BM25)
            res_glr = search_bm25_topL_scores(bm25, [(t, float(c)) for t, c in Counter(_bm25_tok(f"{q} {sp_glr}")).items()], L=50, exclude=pids)
            res_ds, _, _ = fuse_shafer76_ds_with_rel(res_glr, res_ada, tau=2.0)

            gb_txt = p0["eval_gb4_texts"][i]
            gq_txt = p0["eval_gq4_texts"][i]
            res_gb4 = search_bm25_topL_scores(bm25, build_weighted_added_bm25_terms(q, gb_txt, mode="per_term", weight_val=4.0), L=25, exclude=pids)
            res_gq4 = search_bm25_topL_scores(bm25, build_weighted_added_bm25_terms(q, gq_txt, mode="per_term", weight_val=4.0), L=25, exclude=pids)

            inview_vocab = set(_bm25_tok(q)) | set(_bm25_tok(ptxts[0])) | set(_bm25_tok(ptxts[1]))
            gq_inview = " ".join([t for t in _bm25_tok(gq_txt) if t in inview_vocab])
            res_gq_iv = search_bm25_topL_scores(bm25, build_weighted_added_bm25_terms(q, gq_inview, mode="per_term", weight_val=4.0), L=25, exclude=pids)

            top10_ada_cands.append([d for d, _ in res_ada[:10]])
            top10_gq4_cands.append([d for d, _ in res_gq4[:10]])

            for aname, rlist in [
                ("ada8", res_ada), ("shafer_ds", res_ds), ("gb4", res_gb4),
                ("gq4", res_gq4), ("gq4_inview_only", res_gq_iv),
            ]:
                ids_r = [d for d, _ in rlist]
                for dep in (2, 5, 10, 20):
                    u = set(pids) | set(ids_r[:dep])
                    depth_hits[aname][dep].append(int((g1 in u) and (g2 in u)))

        depth_summary = {
            a: {f"d_{d}": round(100.0 * float(np.mean(depth_hits[a][d])), 2) for d in (2, 5, 10, 20)}
            for a in depth_hits
        }
        print(f"[B2 DEPTH {cname}] {json.dumps(depth_summary)}", flush=True)

        hm_w_np = hm_frozen["w"].numpy().astype(np.float32)
        hm_mu_np = hm_frozen["mean"].numpy().astype(np.float32)
        hm_sd_np = np.maximum(hm_frozen["std"].numpy().astype(np.float32), 1e-6)
        hm_b_val = float(hm_frozen["b"])
        hm_use_log = bool(hm_frozen.get("use_log", True))

        def _score_cand_list(cands_per_q: List[List[int]], list_tag: str) -> Dict[str, Any]:
            p2_by_agg: Dict[str, List[List[int]]] = {k: [] for k in ("bm25_top2", "sum", "mean", "max", "logsumexp", "shuffled_sum")}
            ms_list: List[float] = []
            tok_list: List[int] = []
            rng_shuf = np.random.default_rng(777)

            for i in range(n):
                q = str(meta[i]["question"])
                pids = p1_all[i]
                cids = cands_per_q[i]
                if len(cids) < 2:
                    fb = bm25.search_text_topk(q, k=2, exclude=pids)
                    for k in p2_by_agg:
                        p2_by_agg[k].append(fb)
                    continue

                pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:\n[1] {bp[pids[0]]}\n[2] {bp[pids[1]]}\nCandidate passages:"
                full_str = pre
                cand_char_ranges: List[Tuple[int, int]] = []
                for ci, cid in enumerate(cids, start=1):
                    txt_c = bp[cid]
                    toks_c = txt_c.split()
                    snip = " ".join(toks_c[:52])
                    hdr = f"\n(C{ci}) "
                    st = len(full_str) + len(hdr)
                    full_str += hdr + snip
                    cand_char_ranges.append((st, len(full_str)))
                q_cs = len(full_str) + len("\n\nQuestion: ")
                full_str += f"\n\nQuestion: {q}"

                enc = tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
                ids, offs = enc["input_ids"], enc["offset_mapping"]
                tok_list.append(len(ids))
                cand_tidx: List[List[int]] = [[] for _ in cids]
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
                                break
                if not q_tidx:
                    q_tidx = [len(ids) - 1]
                qs_r, qe_r = q_tidx[0], q_tidx[-1] + 1
                flat_c_tidx = [t for sub in cand_tidx for t in sub]
                p_idx_t = torch.tensor(flat_c_tidx, dtype=torch.long, device=device)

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
                        logits = (torch.matmul(q_s[0, :, qs_r:qe_r, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                        q_abs = torch.arange(qs_r, qe_r, device=logits.device).unsqueeze(1)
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

                r128 = torch.cat([cap[l] for l in full_indices], dim=0)
                r128 = r128 / r128.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                a_flat = apply_head_logistic_np(r128, hm_frozen)
                x_np = r128.T.numpy().astype(np.float32)
                if hm_use_log:
                    x_np = np.log(np.clip(x_np, 1e-7, None))
                lin_flat = ((x_np - hm_mu_np) / hm_sd_np) @ hm_w_np + hm_b_val
                a_shuf = rng_shuf.permutation(a_flat)

                pos = 0
                sc_sum, sc_mean, sc_max, sc_lse, sc_shuf = [], [], [], [], []
                for sub in cand_tidx:
                    sl = a_flat[pos : pos + len(sub)]
                    sl_lin = lin_flat[pos : pos + len(sub)]
                    sl_sh = a_shuf[pos : pos + len(sub)]
                    pos += len(sub)
                    if len(sl) == 0:
                        sc_sum.append(0.0); sc_mean.append(0.0); sc_max.append(0.0); sc_lse.append(-1e9); sc_shuf.append(0.0)
                    else:
                        sc_sum.append(float(sl.sum()))
                        sc_mean.append(float(sl.mean()))
                        sc_max.append(float(sl.max()))
                        m_lg = float(sl_lin.max())
                        sc_lse.append(m_lg + float(np.log(np.exp(sl_lin - m_lg).sum())))
                        sc_shuf.append(float(sl_sh.sum()))

                p2_by_agg["bm25_top2"].append(cids[:2])
                for agg_k, vals in (("sum", sc_sum), ("mean", sc_mean), ("max", sc_max), ("logsumexp", sc_lse), ("shuffled_sum", sc_shuf)):
                    ord_c = np.argsort(vals)[::-1][:2]
                    p2_by_agg[agg_k].append([cids[int(k)] for k in ord_c])

            scored = {k: score_arm_multi(meta, p1_all, p2_by_agg[k], [k] * n, or_d["mention_in_p1"]) for k in p2_by_agg}
            for k in p2_by_agg:
                scored[k]["p2_picks"] = p2_by_agg[k]
            for em_k in ("bm25_top2", "sum", "logsumexp"):
                qa_prompts = [build_qa_prompt("D2b", str(meta[i]["question"]), [bp[j] for j in (p1_all[i] + p2_by_agg[em_k][i])]) for i in range(n)]
                preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, qa_prompts, model_id, device, batch_size=24, max_new_tokens=20)
                em_h = [int(compute_em_and_f1(preds[i], meta[i].get("aliases") or [meta[i]["answer"]])[0]) for i in range(n)]
                scored[em_k]["e2e_em_pct"] = round(100.0 * float(np.mean(em_h)), 2)
                scored[em_k]["em_hits"] = em_h

            tango = {
                k: paired_binary_noninferiority(scored["bm25_top2"]["chain_hits"], scored[k]["chain_hits"], margin_pp=0.0)
                for k in scored if k != "bm25_top2"
            }
            print(
                f"  [B2 RERANK {cname} {list_tag}] bm25={scored['bm25_top2']['chain_full_pct']:.2f}% (EM={scored['bm25_top2']['e2e_em_pct']:.1f}%) | "
                f"sum={scored['sum']['chain_full_pct']:.2f}% (EM={scored['sum']['e2e_em_pct']:.1f}%) | mean={scored['mean']['chain_full_pct']:.2f}% | "
                f"max={scored['max']['chain_full_pct']:.2f}% | lse={scored['logsumexp']['chain_full_pct']:.2f}% (EM={scored['logsumexp']['e2e_em_pct']:.1f}%) | "
                f"shuf={scored['shuffled_sum']['chain_full_pct']:.2f}% | ms={np.mean(ms_list):.1f} toks={np.mean(tok_list):.0f}",
                flush=True,
            )
            return {
                "arms": scored,
                "tango_vs_bm25": tango,
                "mean_full_read_ms": round(float(np.mean(ms_list)), 1),
                "mean_branch_toks": round(float(np.mean(tok_list)), 1),
            }

        out_cells[cname] = {
            "depth_curve": depth_summary,
            "rerank_ada8_top10": _score_cand_list(top10_ada_cands, "ada8_top10"),
            "rerank_gq4_top10": _score_cand_list(top10_gq4_cands, "gq4_top10"),
        }

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {"experiment": "B2_Second_Read_4B", "cells": out_cells, "elapsed_s": round(time.time() - t0, 1)}
    (RESULTS_P2 / "exp_b2_second_read.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["a4", "b0", "b1_f2", "b2"], choices=["a4", "b0", "b1_f2", "b2"])
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    ensure_dirs()
    device = torch.device(args.device)
    if "a4" in args.tasks:
        run_a4_decay_dial(device)
    if "b0" in args.tasks:
        run_b0_distractor_tax(device)
    if "b1_f2" in args.tasks:
        run_b1_and_f2(device)
    if "b2" in args.tasks:
        run_b2_second_read(device)


if __name__ == "__main__":
    main()
