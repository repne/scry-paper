from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
import types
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
from scry.frozen_study.retrieval.bm25 import STOPWORDS, bm25_word_idf
from scry.frozen_study.prefill.cache import get_chat_parts as _get_chat_parts, get_stop_ids as _get_stop_ids
from scry.frozen_study.experiments.common import (
    CACHE_P2,
    QWEN4B_HEAD_CKPT,
    RESULTS_P2,
    apply_head_model_any,
    compute_auroc,
    ensure_dirs,
    get_qwen35_layers,
    load_dataset_cell,
    load_qwen35_model,
)
from scry.frozen_study.experiments.phase2.exp_cpu_suite import _cv_l2_ridge_oof
from scry.frozen_study.stats.noninferiority import paired_binary_noninferiority

from scry.frozen_study.config import get_results_dir as _get_results_dir
RESULTS_P3 = _get_results_dir("phase3")


def _load_size_head_model(model_tag: str) -> Dict[str, Any]:
    from scry.frozen_study.config import resolve_weight_path
    p = resolve_weight_path(model_tag, verify_sha256=(model_tag == "qwen35_4b"))
    return torch.load(p, map_location="cpu", weights_only=False)


def _compute_word_overlap_token_scores(
    q: str,
    prefix_str: str,
    offs_pre: Sequence[Tuple[int, int]],
    p_tidx: Sequence[int],
    p_ranges: Sequence[Tuple[int, int]],
    bm25: Any,
) -> np.ndarray:
    q_words = {t for t in _bm25_tok(q) if t not in STOPWORDS}
    q_idf = {w: bm25_word_idf(bm25, w) for w in q_words}
    denom = max(1e-6, sum(q_idf.values()))

    char_sc = np.zeros(len(prefix_str), dtype=np.float32)
    for ps, pe in p_ranges:
        ptxt = prefix_str[ps:pe]
        p_words = set(_bm25_tok(ptxt))
        p_ov = sum(q_idf[w] for w in (q_words & p_words)) / denom
        cur = 0
        for sent in ptxt.split(". "):
            s_len = len(sent)
            s_words = set(_bm25_tok(sent))
            s_ov = sum(q_idf[w] for w in (q_words & s_words)) / denom
            char_sc[ps + cur : min(pe, ps + cur + s_len + 2)] = 0.35 * p_ov + 0.65 * s_ov
            cur += s_len + 2
        for m in re.finditer(r"[a-zA-Z0-9]+", ptxt):
            w = m.group(0).lower()
            if w in q_idf:
                char_sc[ps + m.start() : ps + m.end()] += 0.01 * float(q_idf[w]) / denom

    scores = np.zeros(len(p_tidx), dtype=np.float32)
    for k, ti in enumerate(p_tidx):
        cs, ce = offs_pre[ti]
        if ce > cs and cs < len(char_sc):
            scores[k] = float(char_sc[cs : min(ce, len(char_sc))].max())
    return scores


@torch.inference_mode()
def run_evict_denoise_20(
    device: torch.device,
    sizes: Sequence[str] = ("qwen35_4b", "qwen35_2b", "qwen35_0.8b"),
    n: int = 500,
) -> Dict[str, Any]:
    t0 = time.time()
    cell = load_dataset_cell("2wiki")
    meta, bp, bm25 = cell["meta"][:n], cell["bp"], cell["bm25"]
    p2_b0 = json.loads((RESULTS_P2 / "exp_b0_distractor_tax.json").read_text(encoding="utf-8"))

    rng_order = np.random.default_rng(42)
    k20_pids: List[List[int]] = []
    for i in range(n):
        q = str(meta[i]["question"])
        g1, g2 = int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])
        dists = bm25.search_text_topk(q, k=22, exclude=[g1, g2])
        for k_b0 in (2, 4, 10, 20):
            chosen = [g1, g2] + dists[: k_b0 - 2]
            perm = rng_order.permutation(len(chosen))
            if k_b0 == 20:
                k20_pids.append([chosen[int(j)] for j in perm])

    by_size: Dict[str, Any] = {}
    for mtag in sizes:
        ts = time.time()
        model, tok, model_id = load_qwen35_model(mtag, device)
        hm_size = _load_size_head_model(mtag)
        full_layers, _ = get_qwen35_layers(model)
        full_indices = [i for i, _ in full_layers]
        user_hdr, asst_hdr, _ = _get_chat_parts(tok, model_id)
        stop_ids = _get_stop_ids(tok)
        rng_rand = np.random.default_rng(42)

        arm_names = [
            "full_k20_100pct",
            "read_guided_50pct",
            "read_guided_25pct",
            "read_guided_10pct",
            "word_overlap_50pct",
            "word_overlap_25pct",
            "word_overlap_10pct",
            "random_25pct",
            "inverted_read_25pct",
        ]
        arms_em: Dict[str, List[int]] = {k: [] for k in arm_names}
        gold_kept_fracs: Dict[str, List[float]] = {
            k: [] for k in ("read_guided_50pct", "read_guided_25pct", "read_guided_10pct", "word_overlap_50pct", "word_overlap_25pct", "word_overlap_10pct")
        }

        def _eval_masked(cache: Any, snap: Any, snap_len: int, keep_mask_p: np.ndarray, p_tidx: List[int], q_str: str) -> str:
            restore_hybrid_cache(cache, snap)
            drop_idx = [p_tidx[k] for k in range(len(p_tidx)) if not keep_mask_p[k]]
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
                        return orig_fn(hidden_states, position_embeddings, attention_mask=am, cache=cache, **kwargs)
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

        for i in range(n):
            q = str(meta[i]["question"])
            aliases = meta[i].get("aliases") or [meta[i]["answer"]]
            g_set = {int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])}
            pids20 = k20_pids[i]

            pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:"
            prefix_str = pre
            p_ranges: List[Tuple[int, int]] = []
            gold_ranges: List[Tuple[int, int]] = []
            for idx_p, pid in enumerate(pids20, start=1):
                hdr = f"\n[{idx_p}] "
                st = len(prefix_str) + len(hdr)
                prefix_str += hdr + bp[pid]
                en = len(prefix_str)
                p_ranges.append((st, en))
                if pid in g_set:
                    gold_ranges.append((st, en))

            enc_pre = tok(prefix_str, add_special_tokens=False, return_offsets_mapping=True)
            ids_pre, offs_pre = enc_pre["input_ids"], enc_pre["offset_mapping"]
            p_tidx: List[int] = []
            is_gold_tok: List[bool] = []
            for ti, (cs, ce) in enumerate(offs_pre):
                if ce <= cs:
                    continue
                if any(ce > ps and cs < pe for ps, pe in p_ranges):
                    p_tidx.append(ti)
                    is_gold_tok.append(any(ce > gs and cs < ge for gs, ge in gold_ranges))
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
                    out_f = orig_fn(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
                    hd = self_attn.head_dim
                    q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*hidden_states.shape[:-1], -1, hd * 2), 2, dim=-1)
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

            rh = torch.cat([cap[l] for l in full_indices], dim=0)
            rh = rh / rh.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            a_read = apply_head_model_any(rh, hm_size)
            a_ov = _compute_word_overlap_token_scores(q, prefix_str, offs_pre, p_tidx, p_ranges, bm25)

            lp = len(p_tidx)
            ord_read = np.argsort(a_read)[::-1]
            ord_inv = ord_read[::-1]
            tie_noise = rng_rand.uniform(0.0, 1e-6, size=lp)
            ord_ov = np.argsort(a_ov + tie_noise)[::-1]
            ord_rand = rng_rand.permutation(lp)
            g_arr = np.asarray(is_gold_tok, dtype=bool)

            def _mk_m(order: np.ndarray, frac: float) -> np.ndarray:
                m = np.zeros(lp, dtype=bool)
                kk = int(round(frac * lp))
                if kk > 0:
                    m[order[:kk]] = True
                return m

            eval_plan = [
                ("full_k20_100pct", np.ones(lp, dtype=bool)),
                ("read_guided_50pct", _mk_m(ord_read, 0.50)),
                ("read_guided_25pct", _mk_m(ord_read, 0.25)),
                ("read_guided_10pct", _mk_m(ord_read, 0.10)),
                ("word_overlap_50pct", _mk_m(ord_ov, 0.50)),
                ("word_overlap_25pct", _mk_m(ord_ov, 0.25)),
                ("word_overlap_10pct", _mk_m(ord_ov, 0.10)),
                ("random_25pct", _mk_m(ord_rand, 0.25)),
                ("inverted_read_25pct", _mk_m(ord_inv, 0.25)),
            ]
            for aname, m_arr in eval_plan:
                pred = _eval_masked(cache, snap, snap_len, m_arr, p_tidx, q)
                arms_em[aname].append(int(compute_em_and_f1(pred, aliases)[0]))
                if aname in gold_kept_fracs and g_arr.sum() > 0:
                    gold_kept_fracs[aname].append(float(m_arr[g_arr].mean()))

            if (i + 1) % 100 == 0 or (i + 1) == n:
                print(
                    f"  [EVICT20 {mtag:11s}] {i+1}/{n} ({time.time()-ts:.0f}s) | "
                    f"k20_100={100*np.mean(arms_em['full_k20_100pct']):.1f}% | "
                    f"read(50/25/10)={100*np.mean(arms_em['read_guided_50pct']):.1f}/{100*np.mean(arms_em['read_guided_25pct']):.1f}/{100*np.mean(arms_em['read_guided_10pct']):.1f}% | "
                    f"ov(50/25/10)={100*np.mean(arms_em['word_overlap_50pct']):.1f}/{100*np.mean(arms_em['word_overlap_25pct']):.1f}/{100*np.mean(arms_em['word_overlap_10pct']):.1f}% | "
                    f"rand25={100*np.mean(arms_em['random_25pct']):.1f}%",
                    flush=True,
                )

        del model
        gc.collect()
        torch.cuda.empty_cache()

        b0_k2_em = float(p2_b0["models"][mtag]["k_2"]["em_pct"])
        b0_k20_em = float(p2_b0["models"][mtag]["k_20"]["em_pct"])
        tango = {
            "read50_vs_k20": paired_binary_noninferiority(arms_em["full_k20_100pct"], arms_em["read_guided_50pct"], margin_pp=0.0),
            "read25_vs_k20": paired_binary_noninferiority(arms_em["full_k20_100pct"], arms_em["read_guided_25pct"], margin_pp=0.0),
            "read10_vs_k20": paired_binary_noninferiority(arms_em["full_k20_100pct"], arms_em["read_guided_10pct"], margin_pp=0.0),
            "read25_vs_ov25": paired_binary_noninferiority(arms_em["word_overlap_25pct"], arms_em["read_guided_25pct"], margin_pp=0.0),
            "read10_vs_ov10": paired_binary_noninferiority(arms_em["word_overlap_10pct"], arms_em["read_guided_10pct"], margin_pp=0.0),
        }
        by_size[mtag] = {
            "b0_ref_k2_ceiling_em_pct": b0_k2_em,
            "b0_ref_k20_em_pct": b0_k20_em,
            "arms_em_pct": {k: round(100.0 * float(np.mean(v)), 2) for k, v in arms_em.items()},
            "gold_tok_kept_frac_mean": {k: round(float(np.mean(v)), 3) for k, v in gold_kept_fracs.items()},
            "tango": tango,
            "elapsed_s": round(time.time() - ts, 1),
        }

    out = {"experiment": "P3_Eviction_As_Denoising_k20", "n": n, "by_size": by_size, "elapsed_s": round(time.time() - t0, 1)}
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    (RESULTS_P3 / "exp_p3_evict_denoise_20.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


@torch.inference_mode()
def run_live_d2_router(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    full_layers, _ = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    user_hdr, _, _ = _get_chat_parts(tok, model_id)

    p2_b2 = json.loads((RESULTS_P2 / "exp_b2_second_read.json").read_text(encoding="utf-8"))
    d20_path = RESULTS_P3 / "exp_p3_b2_depth20_4b.json"
    p3_d20 = json.loads(d20_path.read_text(encoding="utf-8")) if d20_path.exists() else None

    out_cells: Dict[str, Any] = {}
    for cname in ("2wiki", "hotpotqa"):
        cell = load_dataset_cell(cname)
        p0 = torch.load(CACHE_P2 / f"pass0_qwen35_4b_{cname}.pt", map_location="cpu", weights_only=False)
        n = 500
        meta, bp, p1_all = cell["meta"][:n], cell["bp"], cell["p1_all"][:n]

        scalar_mass_all: List[float] = []
        head_mass_all: List[np.ndarray] = []
        qside_all: List[np.ndarray] = []
        resid_all: List[np.ndarray] = []
        overlap_all: List[np.ndarray] = []
        y_chain: List[int] = []
        y_em: List[int] = []
        gq4_chain: List[int] = []
        gq4_em: List[int] = []

        for i in range(n):
            q = str(meta[i]["question"])
            p1 = list(p1_all[i])
            p2 = list(p0["eval_ada8_p2_picks"][i])
            ctx_pids = p1 + p2
            ctx_txts = [bp[j] for j in ctx_pids]
            y_chain.append(int(p0["eval_ada8_chain_hits"][i]))
            y_em.append(int(p0["eval_ada8_em_hits"][i]))
            gq4_chain.append(int(p0["eval_gq4_chain_hits"][i]))
            gq4_em.append(int(p0["eval_gq4_em_hits"][i]))

            q_toks = {t for t in _bm25_tok(q) if t not in STOPWORDS}
            p_ovs = [len(q_toks & set(_bm25_tok(pt))) / max(1, len(q_toks)) for pt in ctx_txts]
            tot_ov = len(q_toks & set().union(*(set(_bm25_tok(pt)) for pt in ctx_txts))) / max(1, len(q_toks))
            overlap_all.append(np.array([tot_ov, min(p_ovs), max(p_ovs), float(np.mean(p_ovs))], dtype=np.float32))

            pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:"
            ctx_s = ""
            p_ranges = []
            for k_p, pt in enumerate(ctx_txts, start=1):
                hdr = f"\n[{k_p}] "
                st = len(pre) + len(ctx_s) + len(hdr)
                ctx_s += hdr + pt
                p_ranges.append((st, len(pre) + len(ctx_s)))
            q_cs = len(pre) + len(ctx_s) + len("\n\nQuestion: ")
            full_s = pre + ctx_s + f"\n\nQuestion: {q}"

            enc = tok(full_s, add_special_tokens=False, return_offsets_mapping=True)
            ids, offs = enc["input_ids"], enc["offset_mapping"]
            p_tidx, q_tidx = [], []
            for ti, (cs, ce) in enumerate(offs):
                if ce <= cs:
                    continue
                if any(ce > ps and cs < pe for ps, pe in p_ranges):
                    p_tidx.append(ti)
                elif ce > q_cs:
                    q_tidx.append(ti)
            if not q_tidx:
                q_tidx = [len(ids) - 1]
            rs, re_ = q_tidx[0], q_tidx[-1] + 1
            p_idx_t = torch.tensor(p_tidx, dtype=torch.long, device=device)

            cap_m: Dict[int, torch.Tensor] = {}
            orig_f = {}

            def _mw(l_idx: int, orig_fn: Any):
                def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    out_f = orig_fn(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
                    _, q_len, _ = hidden_states.shape
                    hd = self_attn.head_dim
                    q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*hidden_states.shape[:-1], -1, hd * 2), 2, dim=-1)
                    q_s = self_attn.q_norm(q_s).transpose(1, 2)
                    k_s = self_attn.k_norm(self_attn.k_proj(hidden_states).view(*hidden_states.shape[:-1], -1, hd)).transpose(1, 2)
                    cos, sin = position_embeddings
                    q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                    k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
                    logits = (torch.matmul(q_s[0, :, rs:re_, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                    q_abs = torch.arange(rs, re_, device=logits.device).unsqueeze(1)
                    k_abs = torch.arange(q_len, device=logits.device).unsqueeze(0)
                    logits = logits.masked_fill(k_abs > q_abs, -1e9)
                    cap_m[l_idx] = F.softmax(logits, dim=-1)[:, :, p_idx_t].sum(dim=-1).detach().cpu()
                    return out_f
                return _w

            for l_idx, mod in full_layers:
                orig_f[l_idx] = mod.forward
                mod.forward = types.MethodType(_mw(l_idx, orig_f[l_idx]), mod)
            out_m = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
            for l_idx, mod in full_layers:
                mod.forward = orig_f[l_idx]

            q_mass = torch.cat([cap_m[l] for l in full_indices], dim=0).float()
            scalar_mass_all.append(float(q_mass.mean().item()))
            head_mass_all.append(q_mass.mean(dim=-1).numpy())
            qside_all.append(np.concatenate([q_mass.min(dim=-1).values.numpy(), q_mass.std(dim=-1, unbiased=False).numpy()]))
            resid_all.append(out_m.last_hidden_state[0, -1].detach().float().cpu().numpy())

        yc = np.array(y_chain, dtype=np.int64)
        ye = np.array(y_em, dtype=np.int64)
        s_m = np.array(scalar_mass_all, dtype=np.float64)
        X_m = np.vstack(head_mass_all)
        X_q = np.vstack(qside_all)
        X_r = np.vstack(resid_all)
        X_ov = np.vstack(overlap_all)
        X_all = np.hstack([X_m, X_q, X_r])

        oof_ov_c, auc_ov_c = _cv_l2_ridge_oof(X_ov, yc, n_folds=5)
        oof_m_c, auc_m_c = _cv_l2_ridge_oof(X_m, yc, n_folds=5)
        oof_q_c, auc_q_c = _cv_l2_ridge_oof(X_q, yc, n_folds=5)
        oof_r_c, auc_r_c = _cv_l2_ridge_oof(X_r, yc, n_folds=5)
        oof_all_c, auc_all_c = _cv_l2_ridge_oof(X_all, yc, n_folds=5)

        oof_ov_e, auc_ov_e = _cv_l2_ridge_oof(X_ov, ye, n_folds=5)
        oof_m_e, auc_m_e = _cv_l2_ridge_oof(X_m, ye, n_folds=5)
        oof_all_e, auc_all_e = _cv_l2_ridge_oof(X_all, ye, n_folds=5)

        auroc_chain = {
            "word_overlap": auc_ov_c,
            "zero_param_scalar_mass": compute_auroc(yc, s_m),
            "per_head_mass_ridge": auc_m_c,
            "qside_read_ridge": auc_q_c,
            "last_q_resid_ridge": auc_r_c,
            "combined_prefill_probe": auc_all_c,
        }
        auroc_em = {
            "word_overlap": auc_ov_e,
            "zero_param_scalar_mass": compute_auroc(ye, s_m),
            "per_head_mass_ridge": auc_m_e,
            "combined_prefill_probe": auc_all_e,
        }

        b2_d10_ch = np.array(p2_b2["cells"][cname]["rerank_ada8_top10"]["arms"]["sum"]["chain_hits"], dtype=np.int64)
        b2_d10_em = np.array(p2_b2["cells"][cname]["rerank_ada8_top10"]["arms"]["sum"]["em_hits"], dtype=np.int64)
        esc_targets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            "b2_d10": (b2_d10_ch, b2_d10_em),
            "gq4": (np.array(gq4_chain, dtype=np.int64), np.array(gq4_em, dtype=np.int64)),
        }
        if p3_d20 is not None and cname in p3_d20["cells"]:
            esc_targets["b2_d20"] = (
                np.array(p3_d20["cells"][cname]["arms"]["sum"]["chain_hits"], dtype=np.int64),
                np.array(p3_d20["cells"][cname]["arms"]["sum"]["em_hits"], dtype=np.int64),
            )

        rng_r = np.random.default_rng(123)
        rand_ord = rng_r.permutation(n)
        routing_sim: Dict[str, Any] = {}
        for tname, (tgt_ch, tgt_em) in esc_targets.items():
            sim_t: Dict[str, Any] = {}
            for rname, rscores in [
                ("word_overlap", oof_ov_c),
                ("zero_param_scalar_mass", s_m),
                ("per_head_mass_ridge", oof_m_c),
                ("combined_prefill_probe", oof_all_c),
            ]:
                ord_asc = np.argsort(rscores)
                curve = {}
                for frac in (0.0, 0.2, 0.3, 0.4, 0.5, 1.0):
                    k_esc = int(round(frac * n))
                    esc_idx = ord_asc[:k_esc]
                    ch_cur = yc.copy(); em_cur = ye.copy()
                    ch_cur[esc_idx] = tgt_ch[esc_idx]; em_cur[esc_idx] = tgt_em[esc_idx]
                    curve[f"esc_{int(100*frac)}pct"] = {
                        "chain_pct": round(100.0 * float(ch_cur.mean()), 2),
                        "em_pct": round(100.0 * float(em_cur.mean()), 2),
                    }
                sim_t[rname] = curve
            r_curve, o_curve = {}, {}
            gain_em = tgt_em - ye
            ord_oracle = np.argsort(gain_em)[::-1]
            for frac in (0.0, 0.2, 0.3, 0.4, 0.5, 1.0):
                k_esc = int(round(frac * n))
                ch_r = yc.copy(); em_r = ye.copy()
                ch_r[rand_ord[:k_esc]] = tgt_ch[rand_ord[:k_esc]]; em_r[rand_ord[:k_esc]] = tgt_em[rand_ord[:k_esc]]
                r_curve[f"esc_{int(100*frac)}pct"] = {"chain_pct": round(100.0 * float(ch_r.mean()), 2), "em_pct": round(100.0 * float(em_r.mean()), 2)}
                ch_o = yc.copy(); em_o = ye.copy()
                ch_o[ord_oracle[:k_esc]] = tgt_ch[ord_oracle[:k_esc]]; em_o[ord_oracle[:k_esc]] = tgt_em[ord_oracle[:k_esc]]
                o_curve[f"esc_{int(100*frac)}pct"] = {"chain_pct": round(100.0 * float(ch_o.mean()), 2), "em_pct": round(100.0 * float(em_o.mean()), 2)}
            sim_t["random_routing"] = r_curve
            sim_t["oracle_em_routing"] = o_curve
            routing_sim[tname] = sim_t

        out_cells[cname] = {
            "n": n,
            "base_1stream": {"chain_pct": round(100.0 * float(yc.mean()), 2), "em_pct": round(100.0 * float(ye.mean()), 2)},
            "auroc_predict_chain_found": auroc_chain,
            "auroc_predict_em_correct": auroc_em,
            "routing_simulation": routing_sim,
        }
        print(
            f"[LIVE D2 ROUTER 4B {cname:8s}] AUROC(chain_found): scalar={auroc_chain['zero_param_scalar_mass']:.3f} | "
            f"head_ridge={auroc_chain['per_head_mass_ridge']:.3f} | comb={auroc_chain['combined_prefill_probe']:.3f} | "
            f"word_ov={auroc_chain['word_overlap']:.3f} || AUROC(EM): comb={auroc_em['combined_prefill_probe']:.3f} || "
            f"Route->B2_d10@50%: comb={routing_sim['b2_d10']['combined_prefill_probe']['esc_50pct']} vs rand={routing_sim['b2_d10']['random_routing']['esc_50pct']} vs always={routing_sim['b2_d10']['combined_prefill_probe']['esc_100pct']}",
            flush=True,
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {"experiment": "P3_Live_D2_Sufficiency_Router_4B", "cells": out_cells, "elapsed_s": round(time.time() - t0, 1)}
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    (RESULTS_P3 / "exp_p3_live_d2_router.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tasks",
        nargs="+",
        default=["evict_denoise_20", "live_d2_router"],
        choices=["evict_denoise_20", "live_d2_router"],
    )
    ap.add_argument("--sizes", nargs="+", default=["qwen35_4b", "qwen35_2b", "qwen35_0.8b"])
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    ensure_dirs()
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    for t in args.tasks:
        print(f"\n{'='*72}\nSTARTING {t}\n{'='*72}", flush=True)
        if t == "evict_denoise_20":
            run_evict_denoise_20(device, sizes=args.sizes)
        elif t == "live_d2_router":
            run_live_d2_router(device)


if __name__ == "__main__":
    main()
