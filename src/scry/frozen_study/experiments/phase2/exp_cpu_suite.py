from __future__ import annotations

import argparse
import json
import math
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from scry.frozen_study.retrieval.bm25 import bm25_tokenize as _bm25_tok
from scry.frozen_study.prefill.probes import apply_head_logistic_np, fit_head_logistic
from scry.frozen_study.retrieval.adasparse import extract_adasparse_kept as _extract_adasparse_kept, terms_from_kept as _terms_from_kept
from scry.frozen_study.retrieval.adasparse import build_classic_tfidf_prf_terms
from scry.frozen_study.retrieval.bm25 import STOPWORDS, bm25_word_idf
from scry.frozen_study.retrieval.bm25 import FastSparseBM25
from scry.frozen_study.retrieval.adasparse import shuffle_attn_list as _shuffle_attn_list
from scry.frozen_study.retrieval.bm25 import build_weighted_added_bm25_terms
from scry.frozen_study.retrieval.prompts import extract_oracle_additions_multi
from scry.frozen_study.retrieval.prompts import score_arm_multi
from scry.frozen_study.experiments.common import (
    ALL_QWEN35_TAGS,
    CACHE_P2,
    QWEN4B_HEAD_CKPT,
    RESULTS_P2,
    apply_head_model_any,
    compute_auroc,
    ensure_dirs,
    fit_head_listnet,
    load_dataset_cell,
)
from scry.frozen_study.stats.noninferiority import paired_binary_noninferiority


def run_a3_gdn_read(model_tags: Sequence[str] = ALL_QWEN35_TAGS) -> Dict[str, Any]:
    t0 = time.time()
    cells_loaded = {c: load_dataset_cell(c) for c in ("2wiki", "hotpotqa", "musique")}
    out: Dict[str, Any] = {"experiment": "A3_GDN_Layers_Read_CPU", "models": {}}

    for mtag in model_tags:
        tr_p = CACHE_P2 / f"train400_features_{mtag}.pt"
        if not tr_p.exists():
            print(f"[A3 SKIP] Missing {tr_p}", flush=True)
            continue
        tr = torch.load(tr_p, map_location="cpu", weights_only=False)
        x_a = [x.float() for x in tr["x_attn"]]
        x_g = [x.float() for x in tr["x_gdn"]]
        x_both = [torch.cat([a, g], dim=-1) for a, g in zip(x_a, x_g)]
        y_tr = tr["y"]

        hm_a = fit_head_logistic(x_a, y_tr, l2_wd=0.05, use_log=True, device=torch.device("cpu"))
        wd_g = 0.20 if x_g[0].shape[-1] > 400 else 0.10
        hm_g = fit_head_logistic(x_g, y_tr, l2_wd=wd_g, use_log=True, device=torch.device("cpu"))
        hm_b = fit_head_logistic(x_both, y_tr, l2_wd=wd_g, use_log=True, device=torch.device("cpu"))

        m_res: Dict[str, Any] = {
            "n_attn_heads": int(x_a[0].shape[-1]),
            "n_gdn_heads": int(x_g[0].shape[-1]),
            "cells": {},
        }
        for cname in ("2wiki", "hotpotqa", "musique"):
            p0_p = CACHE_P2 / f"pass0_{mtag}_{cname}.pt"
            if not p0_p.exists():
                continue
            p0 = torch.load(p0_p, map_location="cpu", weights_only=False)
            cell = cells_loaded[cname]
            p_idx = cell["panel_idx"]
            sub_meta = [cell["meta"][i] for i in p_idx]
            sub_p1 = [cell["p1_all"][i] for i in p_idx]
            bp, bm25 = cell["bp"], cell["bm25"]
            or_d = extract_oracle_additions_multi(sub_meta, bp, sub_p1)

            p2_map: Dict[str, List[List[int]]] = {k: [] for k in ("attn_only", "gdn_only", "attn_plus_gdn", "shuffled_gdn")}
            gdn_attn_lists: List[List[np.ndarray]] = []
            cs_lists: List[List[List[Tuple[int, int]]]] = []

            for gi in p_idx:
                it = p0["items_by_global_idx"][gi]
                l1 = it["l1"]
                raw_a = it["attn_qxp_unnorm"].float().max(dim=1).values
                norm_a = raw_a / raw_a.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                norm_g = it["gdn_qmax_energy"].float()
                norm_b = torch.cat([norm_a, norm_g], dim=0)

                q = str(cell["meta"][gi]["question"])
                pids = cell["p1_all"][gi]
                ptxts = [bp[pids[0]], bp[pids[1]]]
                cs_p = [it["cs_p1"], it["cs_p2"]]
                cs_lists.append(cs_p)

                for kname, feat, hm in (("attn_only", norm_a, hm_a), ("gdn_only", norm_g, hm_g), ("attn_plus_gdn", norm_b, hm_b)):
                    a1d = apply_head_logistic_np(feat, hm)
                    ap = [a1d[:l1], a1d[l1:]]
                    if kname == "gdn_only":
                        gdn_attn_lists.append(ap)
                    kept, _, _ = _extract_adasparse_kept(q, ptxts, cs_p, ap, bm25, k_max=8)
                    p2_map[kname].append(bm25.search_weighted_topk(_terms_from_kept(q, kept, beta=6.0), k=2, exclude=pids))

            for loc_i, gi in enumerate(p_idx):
                q = str(cell["meta"][gi]["question"])
                pids = cell["p1_all"][gi]
                ptxts = [bp[pids[0]], bp[pids[1]]]
                sl = _shuffle_attn_list(gdn_attn_lists, loc_i)
                kept_s, _, _ = _extract_adasparse_kept(q, ptxts, cs_lists[loc_i], sl, bm25, k_max=8)
                p2_map["shuffled_gdn"].append(bm25.search_weighted_topk(_terms_from_kept(q, kept_s, beta=6.0), k=2, exclude=pids))

            scored = {k: score_arm_multi(sub_meta, sub_p1, p2_map[k], [k] * len(sub_meta), or_d["mention_in_p1"]) for k in p2_map}
            tango = {
                "gdn_vs_attn": paired_binary_noninferiority(scored["attn_only"]["chain_hits"], scored["gdn_only"]["chain_hits"], margin_pp=0.0),
                "both_vs_attn": paired_binary_noninferiority(scored["attn_only"]["chain_hits"], scored["attn_plus_gdn"]["chain_hits"], margin_pp=0.0),
                "gdn_vs_shuf": paired_binary_noninferiority(scored["shuffled_gdn"]["chain_hits"], scored["gdn_only"]["chain_hits"], margin_pp=0.0),
            }
            m_res["cells"][cname] = {"arms": scored, "tango": tango}
            print(
                f"[A3 {mtag:11s} {cname:8s}] Attn={scored['attn_only']['chain_full_pct']:.2f}% | "
                f"GDN={scored['gdn_only']['chain_full_pct']:.2f}% ({tango['gdn_vs_attn']['diff_pp']:+.2f}) | "
                f"Both={scored['attn_plus_gdn']['chain_full_pct']:.2f}% ({tango['both_vs_attn']['diff_pp']:+.2f} {tango['both_vs_attn']['tango_95_ci_pp']}) | "
                f"ShufGDN={scored['shuffled_gdn']['chain_full_pct']:.2f}%",
                flush=True,
            )
        out["models"][mtag] = m_res

    out["elapsed_s"] = round(time.time() - t0, 1)
    (RESULTS_P2 / "exp_a3_gdn_read.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _bm25_df(bm25: FastSparseBM25, word: str) -> int:
    p = bm25.postings.get(word)
    return int(p[0].size) if p is not None else 0


def _salton_dv_proxy(bm25: FastSparseBM25, word: str) -> float:
    df = _bm25_df(bm25, word)
    if df <= 0 or bm25.n_docs <= 1:
        return 0.0
    frac = df / float(bm25.n_docs)
    if frac > 0.02:
        return 0.0
    return bm25_word_idf(bm25, word)


def _question_word_grounding_scores(
    q: str,
    q_csl: Sequence[Tuple[int, int]],
    qxp: torch.Tensor,
    w_head: np.ndarray,
) -> Dict[str, Tuple[float, float, float]]:
    pos_w = np.clip(w_head, 0.0, None)
    if pos_w.sum() <= 1e-8:
        pos_w = np.ones_like(w_head)
    pos_w = pos_w / pos_w.sum()
    w_t = torch.tensor(pos_w, dtype=torch.float32)[:, None, None]
    qxp_f = qxp.float()
    mat = (qxp_f * w_t).sum(dim=0)
    raw_mass_tok = mat.sum(dim=-1).numpy()

    p_row = mat / mat.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    p_col = mat / mat.sum(dim=-2, keepdim=True).clamp(min=1e-12)
    agree_tok = torch.sqrt((p_row * p_col).clamp(min=0.0)).sum(dim=-1).numpy()

    import re
    char_raw = np.zeros(len(q), dtype=np.float32)
    char_agr = np.zeros(len(q), dtype=np.float32)
    for ti, (cs, ce) in enumerate(q_csl):
        if ti >= len(raw_mass_tok):
            break
        cs_i, ce_i = max(0, int(cs)), min(len(q), int(ce))
        if ce_i > cs_i:
            char_raw[cs_i:ce_i] = np.maximum(char_raw[cs_i:ce_i], float(raw_mass_tok[ti]))
            char_agr[cs_i:ce_i] = np.maximum(char_agr[cs_i:ce_i], float(agree_tok[ti]))

    out: Dict[str, Tuple[float, float, float]] = {}
    for m in re.finditer(r"[a-zA-Z0-9]+", q):
        w = m.group(0).lower()
        if w in STOPWORDS or len(w) <= 1:
            continue
        rm = float(char_raw[m.start():m.end()].max())
        ag = float(char_agr[m.start():m.end()].max())
        if w not in out or rm > out[w][0]:
            out[w] = (rm, ag, rm)
    return out


def run_c1_question_side_read(model_tag: str = "qwen35_4b") -> Dict[str, Any]:
    t0 = time.time()
    from scry.frozen_study.config import resolve_weight_path
    hm = torch.load(resolve_weight_path(model_tag, verify_sha256=(model_tag == "qwen35_4b")), map_location="cpu", weights_only=False)
    w_head = hm["w"].numpy().astype(np.float32)

    cells_loaded = {c: load_dataset_cell(c) for c in ("musique", "2wiki", "hotpotqa")}
    p0_loaded = {c: torch.load(CACHE_P2 / f"pass0_{model_tag}_{c}.pt", map_location="cpu", weights_only=False) for c in ("musique", "2wiki", "hotpotqa")}

    bg_word_sum: Dict[str, float] = {}
    bg_word_cnt: Dict[str, int] = {}
    all_bg_vals: List[float] = []
    for gi in range(500):
        q_t = str(cells_loaded["musique"]["meta"][gi]["question"])
        it_t = p0_loaded["musique"]["items_by_global_idx"][gi]
        gm_t = _question_word_grounding_scores(q_t, it_t["q_csl"], it_t["attn_qxp_unnorm"], w_head)
        for wt_k, (rm_k, _, _) in gm_t.items():
            bg_word_sum[wt_k] = bg_word_sum.get(wt_k, 0.0) + rm_k
            bg_word_cnt[wt_k] = bg_word_cnt.get(wt_k, 0) + 1
            all_bg_vals.append(rm_k)
    bg_global_med = float(np.median(all_bg_vals)) if all_bg_vals else 0.1
    bg_word_mean = {k: (bg_word_sum[k] + bg_global_med) / (bg_word_cnt[k] + 1.0) for k in bg_word_sum}

    def _eval_c1_split(cname: str, indices: Sequence[int], gamma: float = 1.0) -> Dict[str, Any]:
        cell = cells_loaded[cname]
        p0 = p0_loaded[cname]
        bp, bm25 = cell["bp"], cell["bm25"]
        sub_meta = [cell["meta"][i] for i in indices]
        sub_p1 = [cell["p1_all"][i] for i in indices]
        or_d = extract_oracle_additions_multi(sub_meta, bp, sub_p1)

        gq_map = p0.get("eval_gq4_texts", {})
        has_gq = all(gi in gq_map for gi in indices)
        arm_names = [
            "baseline_ada8",
            "lexical_qmiss_2",
            "c1_raw_mass",
            "c1_rowcol_agree",
            "c1_dv_gated",
            "c1_bg_logodds",
            "c1_shuffled",
        ]
        if has_gq:
            arm_names.extend(["gq4_baseline", "gq4_plus_c1_raw_mass"])
        p2_map: Dict[str, List[List[int]]] = {a: [] for a in arm_names}
        raw_scores_list: List[Dict[str, Tuple[float, float, float]]] = []
        kept_list: List[List[Tuple[str, float]]] = []

        for gi in indices:
            q = str(cell["meta"][gi]["question"])
            pids = cell["p1_all"][gi]
            ptxts = [bp[pids[0]], bp[pids[1]]]
            it = p0["items_by_global_idx"][gi]
            l1 = it["l1"]
            raw_a = it["attn_qxp_unnorm"].float().max(dim=1).values
            norm_a = raw_a / raw_a.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            a1d = apply_head_logistic_np(norm_a, hm)
            kept, _, _ = _extract_adasparse_kept(q, ptxts, [it["cs_p1"], it["cs_p2"]], [a1d[:l1], a1d[l1:]], bm25, k_max=8)
            kept_list.append(kept)
            raw_scores_list.append(_question_word_grounding_scores(q, it["q_csl"], it["attn_qxp_unnorm"], w_head))

        for loc_i, gi in enumerate(indices):
            q = str(cell["meta"][gi]["question"])
            pids = cell["p1_all"][gi]
            ptxts = [bp[pids[0]], bp[pids[1]]]
            p1_vocab = set(_bm25_tok(ptxts[0])) | set(_bm25_tok(ptxts[1]))
            kept = kept_list[loc_i]
            gmap = raw_scores_list[loc_i]
            shuf_gmap = raw_scores_list[(loc_i + 1) % len(indices)]
            shuf_rm_vals = [v[0] for v in shuf_gmap.values()] or [0.1]
            shuf_rm_med = float(np.median(shuf_rm_vals))
            q_toks = _bm25_tok(q)

            def _build_q(mode: str) -> List[Tuple[str, float]]:
                tw: Dict[str, float] = {}
                rm_vals = [v[0] for v in gmap.values()] or [0.1]
                ag_vals = [v[1] for v in gmap.values()] or [0.1]
                rm_med = float(np.median(rm_vals))
                ag_med = float(np.median(ag_vals))
                for t in q_toks:
                    mult = 1.0
                    if mode == "lexical_qmiss_2":
                        mult = 2.0 if (t not in p1_vocab) else 1.0
                    elif mode in ("c1_raw_mass", "gq4_plus_c1_raw_mass") and t in gmap:
                        mult = 1.0 + gamma * (1.0 if gmap[t][0] < rm_med else 0.0)
                    elif mode == "c1_rowcol_agree" and t in gmap:
                        mult = 1.0 + gamma * (1.0 if gmap[t][1] < ag_med else 0.0)
                    elif mode == "c1_dv_gated" and t in gmap:
                        dv = _salton_dv_proxy(bm25, t)
                        if dv > 0.0 and gmap[t][0] < rm_med:
                            mult = 1.0 + gamma
                    elif mode == "c1_bg_logodds" and t in gmap:
                        bg_expected = bg_word_mean.get(t, bg_global_med)
                        rel_ratio = (gmap[t][0] + 1e-4) / (bg_expected + 1e-4)
                        mult = 1.0 + gamma * (1.0 if rel_ratio < 1.0 else 0.0)
                    elif mode == "c1_shuffled":
                        if t in gmap:
                            sv = list(shuf_gmap.values())
                            pick_s = sv[zlib.crc32(t.encode("utf-8")) % len(sv)][0] if sv else 0.0
                            mult = 1.0 + gamma * (1.0 if pick_s < shuf_rm_med else 0.0)
                    tw[t] = tw.get(t, 0.0) + mult
                if mode in ("gq4_baseline", "gq4_plus_c1_raw_mass"):
                    for w in _bm25_tok(str(gq_map[gi])):
                        tw[w] = tw.get(w, 0.0) + 4.0
                else:
                    for w, p in kept:
                        tw[w] = tw.get(w, 0.0) + 6.0 * float(p)
                return list(tw.items())

            for aname in arm_names:
                p2_map[aname].append(bm25.search_weighted_topk(_build_q(aname), k=2, exclude=pids))

        scored = {a: score_arm_multi(sub_meta, sub_p1, p2_map[a], [a] * len(sub_meta), or_d["mention_in_p1"]) for a in arm_names}
        tango = {a: paired_binary_noninferiority(scored["baseline_ada8"]["chain_hits"], scored[a]["chain_hits"], margin_pp=0.0) for a in arm_names if a != "baseline_ada8"}
        return {"arms": scored, "tango_vs_ada8": tango, "p2_picks": p2_map}

    best_g = 1.0
    best_sc = -1.0
    for g_try in (0.5, 1.0, 1.5):
        r_t = _eval_c1_split("musique", list(range(500)), gamma=g_try)
        top_c1 = max(r_t["arms"][a]["chain_full_pct"] for a in ("c1_raw_mass", "c1_rowcol_agree", "c1_dv_gated", "c1_bg_logodds"))
        if top_c1 > best_sc:
            best_sc, best_g = top_c1, g_try

    out_cells = {
        "musique_tune500": _eval_c1_split("musique", list(range(500)), gamma=best_g),
        "musique_panel500": _eval_c1_split("musique", list(range(500, 1000)), gamma=best_g),
        "2wiki_panel500": _eval_c1_split("2wiki", list(range(500)), gamma=best_g),
        "hotpotqa_panel500": _eval_c1_split("hotpotqa", list(range(500)), gamma=best_g),
    }
    for ck, blk in out_cells.items():
        print(
            f"[C1 {ck:18s}] base={blk['arms']['baseline_ada8']['chain_full_pct']:.2f}% | "
            f"lex2={blk['arms']['lexical_qmiss_2']['chain_full_pct']:.2f}% | "
            f"raw={blk['arms']['c1_raw_mass']['chain_full_pct']:.2f}% | "
            f"rc={blk['arms']['c1_rowcol_agree']['chain_full_pct']:.2f}% | "
            f"dv={blk['arms']['c1_dv_gated']['chain_full_pct']:.2f}% | "
            f"bg={blk['arms']['c1_bg_logodds']['chain_full_pct']:.2f}% | "
            f"shuf={blk['arms']['c1_shuffled']['chain_full_pct']:.2f}%",
            flush=True,
        )

    res = {"experiment": "C1_Question_Side_Read_CPU", "model_tag": model_tag, "frozen_gamma_musique500": best_g, "cells": out_cells, "elapsed_s": round(time.time() - t0, 1)}
    (RESULTS_P2 / "exp_c1_question_side_read.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def _dft_high_freq_energy(attn_qxp: torch.Tensor, f_cut: float = 0.2) -> np.ndarray:
    x = attn_qxp.float().max(dim=1).values.numpy()
    n = x.shape[1]
    if n < 4:
        return np.zeros(x.shape[0], dtype=np.float32)
    spec = np.fft.rfft(x, axis=-1)
    power = np.abs(spec) ** 2
    freqs = np.fft.rfftfreq(n)
    mask = (freqs >= f_cut)
    if not mask.any():
        mask[-1] = True
    tot_energy = np.sum(power, axis=-1).clip(min=1e-12)
    hf_ratio = np.sum(power[:, mask], axis=-1) / tot_energy
    return hf_ratio.astype(np.float32)


def _cv_l2_ridge_oof(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    groups: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    n = len(y)
    oof = np.zeros(n, dtype=np.float64)
    lambdas = np.logspace(-2, 5, 25)
    if groups is not None:
        uniq_g = np.unique(groups)
        g_to_fold = {int(g): idx % n_folds for idx, g in enumerate(uniq_g)}
        fold_ids = np.array([g_to_fold[int(g)] for g in groups], dtype=np.int64)
    else:
        fold_ids = np.arange(n, dtype=np.int64) % n_folds

    for fold in range(n_folds):
        val_mask = (fold_ids == fold)
        tr_mask = ~val_mask
        X_tr, y_tr = X[tr_mask], y[tr_mask].astype(np.float64)
        X_va = X[val_mask]
        mu = np.nanmean(X_tr, axis=0, keepdims=True)
        sd = np.nanstd(X_tr, axis=0, keepdims=True) + 1e-5
        X_tr_n = np.nan_to_num((X_tr - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
        X_va_n = np.nan_to_num((X_va - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
        y_mu = y_tr.mean()
        yc = y_tr - y_mu

        U, d, Vt = np.linalg.svd(X_tr_n, full_matrices=False)
        uty = U.T @ yc
        n_tr = len(yc)
        resid_perp = float(np.sum((yc - U @ uty) ** 2))
        best_lam, best_gcv = 100.0, 1e18
        for lam in lambdas:
            eff_df = 1.0 + float(np.sum(d ** 2 / (d ** 2 + n_tr * lam)))
            if eff_df >= n_tr - 1.0:
                continue
            shrink = (n_tr * lam) / (d ** 2 + n_tr * lam)
            num = (np.sum((shrink * uty) ** 2) + resid_perp) / n_tr
            denom = (1.0 - eff_df / n_tr) ** 2
            gcv = num / denom
            if gcv < best_gcv:
                best_gcv, best_lam = gcv, lam
        w = Vt.T @ ((d / (d ** 2 + n_tr * best_lam)) * uty)
        oof[val_mask] = X_va_n @ w + y_mu
    return oof, compute_auroc(y, oof)


def run_d1_confidence_and_cascade() -> Dict[str, Any]:
    t0 = time.time()
    out: Dict[str, Any] = {"experiment": "D1_Confidence_Probe_and_0.8B_to_9B_Cascade", "cells": {}}

    for cname in ("2wiki", "hotpotqa", "musique"):
        p_small = CACHE_P2 / f"pass0_qwen35_0.8b_{cname}.pt"
        p_large = CACHE_P2 / f"pass0_qwen35_9b_{cname}.pt"
        p_4b = CACHE_P2 / f"pass0_qwen35_4b_{cname}.pt"
        if not (p_small.exists() and p_large.exists()):
            print(f"[D1 SKIP {cname}] Missing pass0 for 0.8b or 9b", flush=True)
            continue

        d08 = torch.load(p_small, map_location="cpu", weights_only=False)
        d9 = torch.load(p_large, map_location="cpu", weights_only=False)
        panel_idx = d08["panel_global_indices"]
        n = len(panel_idx)

        y08 = np.array([d08["eval_ada8_em_hits"][gi] for gi in panel_idx], dtype=np.int64)
        y9 = np.array([d9["eval_ada8_em_hits"][gi] for gi in panel_idx], dtype=np.int64)
        y_upgrade = ((y9 == 1) & (y08 == 0)).astype(np.int64)

        def _extract_feature_blocks(d_p0: Dict[str, Any]) -> Dict[str, np.ndarray]:
            raw_mass_list, dft_list, resid_list, margin_list, bm25_peak_list = [], [], [], [], []
            for gi in panel_idx:
                it = d_p0["items_by_global_idx"][gi]
                rm = it["raw_q_to_p_mass"].float().mean(dim=-1).numpy()
                raw_mass_list.append(rm)
                dft_list.append(_dft_high_freq_energy(it["attn_qxp_unnorm"], f_cut=0.2))
                resid_list.append(it["last_q_resid"].float().numpy())
                margin_list.append([d_p0["eval_ada8_min_margins"][gi], -d_p0["eval_ada8_first_ent"][gi]])
                b10 = d_p0["eval_ada8_bm25_top10"][gi]
                peak = (b10[0] / (b10[1] + 1e-6)) if len(b10) >= 2 else 1.0
                ratio10 = (b10[0] / (b10[-1] + 1e-6)) if len(b10) >= 2 else 1.0
                bm25_peak_list.append([peak, ratio10, b10[0] if b10 else 0.0])
            F_rm = np.vstack(raw_mass_list)
            F_dft = np.vstack(dft_list)
            F_res = np.vstack(resid_list)
            F_mar = np.vstack(margin_list)
            F_bm = np.vstack(bm25_peak_list)
            return {
                "raw_attn_mass": F_rm,
                "dft_high_freq": F_dft,
                "last_q_resid": F_res,
                "min_tok_margin": F_mar,
                "bm25_peakedness": F_bm,
                "prefill_only_combined": np.hstack([F_rm, F_dft, F_res, F_bm]),
                "all_with_decode_margin": np.hstack([F_rm, F_dft, F_res, F_mar, F_bm]),
            }

        feats_08 = _extract_feature_blocks(d08)
        probe_aurocs_08_em = {}
        oof_08_em = {}
        probe_aurocs_upgrade = {}
        oof_upgrade = {}

        for fk, X in feats_08.items():
            o1, a1 = _cv_l2_ridge_oof(X, y08, n_folds=5)
            probe_aurocs_08_em[fk] = a1
            oof_08_em[fk] = o1
            o2, a2 = _cv_l2_ridge_oof(X, y_upgrade, n_folds=5)
            probe_aurocs_upgrade[fk] = a2
            oof_upgrade[fk] = o2

        def _sim_cascade(scores_esc: np.ndarray, budgets: Sequence[float]) -> Dict[str, float]:
            ord_esc = np.argsort(scores_esc)[::-1]
            res_b = {}
            for frac in budgets:
                k = int(round(frac * n))
                use9 = np.zeros(n, dtype=bool)
                if k > 0:
                    use9[ord_esc[:k]] = True
                em = np.where(use9, y9, y08).mean()
                res_b[f"esc_{int(round(100*frac))}pct"] = round(100.0 * float(em), 2)
            return res_b

        budgets = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0)
        rng = np.random.default_rng(42)
        cascades = {
            "upgrade_utility_prefill_only": _sim_cascade(oof_upgrade["prefill_only_combined"], budgets),
            "upgrade_utility_with_margin": _sim_cascade(oof_upgrade["all_with_decode_margin"], budgets),
            "least_confident_0.8b_prefill_only": _sim_cascade(-oof_08_em["prefill_only_combined"], budgets),
            "least_confident_0.8b_with_margin": _sim_cascade(-oof_08_em["all_with_decode_margin"], budgets),
            "least_confident_margin_only": _sim_cascade(-oof_08_em["min_tok_margin"], budgets),
            "random_routing": _sim_cascade(rng.random(n), budgets),
            "oracle_routing": _sim_cascade((y9 - y08).astype(np.float64), budgets),
        }

        probe_4b = {}
        oof_4b_prefill = None
        if p_4b.exists():
            d4 = torch.load(p_4b, map_location="cpu", weights_only=False)
            y4 = np.array([d4["eval_ada8_em_hits"][gi] for gi in panel_idx], dtype=np.int64)
            f4 = _extract_feature_blocks(d4)
            for fk, X in f4.items():
                o4, a4 = _cv_l2_ridge_oof(X, y4, n_folds=5)
                probe_4b[fk] = a4
                if fk == "prefill_only_combined":
                    oof_4b_prefill = [round(float(x), 5) for x in o4]

        out["cells"][cname] = {
            "n": n,
            "em_0.8b_pct": round(100.0 * float(y08.mean()), 2),
            "em_9b_pct": round(100.0 * float(y9.mean()), 2),
            "both_wrong_pct": round(100.0 * float(((y08 == 0) & (y9 == 0)).mean()), 2),
            "upgrade_recoverable_pct": round(100.0 * float(y_upgrade.mean()), 2),
            "probe_auroc_0.8b_em": probe_aurocs_08_em,
            "probe_auroc_upgrade_08_to_9": probe_aurocs_upgrade,
            "probe_auroc_4b_em": probe_4b,
            "cascades_08_to_9": cascades,
            "oof_4b_prefill_em_prob": oof_4b_prefill,
            "oof_08_upgrade_prefill": [round(float(x), 5) for x in oof_upgrade["prefill_only_combined"]],
        }
        print(
            f"[D1 {cname:8s}] 0.8B={out['cells'][cname]['em_0.8b_pct']:.1f}% -> 9B={out['cells'][cname]['em_9b_pct']:.1f}% "
            f"(both_wrong={out['cells'][cname]['both_wrong_pct']:.1f}%) | "
            f"4B AUROC(prefill={probe_4b.get('prefill_only_combined')}, +mar={probe_4b.get('all_with_decode_margin')}, dft={probe_4b.get('dft_high_freq')}, res={probe_4b.get('last_q_resid')}) | "
            f"Cascade@50%: upg_pre={cascades['upgrade_utility_prefill_only']['esc_50pct']}% upg_all={cascades['upgrade_utility_with_margin']['esc_50pct']}% vs rand={cascades['random_routing']['esc_50pct']}%",
            flush=True,
        )

    if len(out["cells"]) == 3:
        pool_X08: Dict[str, List[np.ndarray]] = {}
        pool_X4: Dict[str, List[np.ndarray]] = {}
        pool_y08, pool_y9, pool_y4 = [], [], []
        for cname in ("2wiki", "hotpotqa", "musique"):
            d08 = torch.load(CACHE_P2 / f"pass0_qwen35_0.8b_{cname}.pt", map_location="cpu", weights_only=False)
            d9 = torch.load(CACHE_P2 / f"pass0_qwen35_9b_{cname}.pt", map_location="cpu", weights_only=False)
            d4 = torch.load(CACHE_P2 / f"pass0_qwen35_4b_{cname}.pt", map_location="cpu", weights_only=False)
            pidx = d08["panel_global_indices"]
            pool_y08.append(np.array([d08["eval_ada8_em_hits"][gi] for gi in pidx], dtype=np.int64))
            pool_y9.append(np.array([d9["eval_ada8_em_hits"][gi] for gi in pidx], dtype=np.int64))
            pool_y4.append(np.array([d4["eval_ada8_em_hits"][gi] for gi in pidx], dtype=np.int64))
            for d_p0, store in ((d08, pool_X08), (d4, pool_X4)):
                rm_l, dft_l, res_l, mar_l, bm_l = [], [], [], [], []
                for gi in pidx:
                    it = d_p0["items_by_global_idx"][gi]
                    rm_l.append(it["raw_q_to_p_mass"].float().mean(dim=-1).numpy())
                    dft_l.append(_dft_high_freq_energy(it["attn_qxp_unnorm"], f_cut=0.2))
                    res_l.append(it["last_q_resid"].float().numpy())
                    mar_l.append([d_p0["eval_ada8_min_margins"][gi], -d_p0["eval_ada8_first_ent"][gi]])
                    b10 = d_p0["eval_ada8_bm25_top10"][gi]
                    bm_l.append([(b10[0] / (b10[1] + 1e-6)) if len(b10) >= 2 else 1.0, (b10[0] / (b10[-1] + 1e-6)) if len(b10) >= 2 else 1.0, b10[0] if b10 else 0.0])
                F_rm, F_dft, F_res, F_mar, F_bm = np.vstack(rm_l), np.vstack(dft_l), np.vstack(res_l), np.vstack(mar_l), np.vstack(bm_l)
                for k_f, arr in [
                    ("raw_attn_mass", F_rm), ("dft_high_freq", F_dft), ("last_q_resid", F_res),
                    ("min_tok_margin", F_mar), ("bm25_peakedness", F_bm),
                    ("prefill_only_combined", np.hstack([F_rm, F_dft, F_res, F_bm])),
                    ("all_with_decode_margin", np.hstack([F_rm, F_dft, F_res, F_mar, F_bm])),
                ]:
                    store.setdefault(k_f, []).append(arr)
        py08 = np.concatenate(pool_y08)
        py9 = np.concatenate(pool_y9)
        py4 = np.concatenate(pool_y4)
        py_upg = ((py9 == 1) & (py08 == 0)).astype(np.int64)
        p_auroc_08 = {k: _cv_l2_ridge_oof(np.vstack(v), py08, n_folds=5)[1] for k, v in pool_X08.items()}
        p_auroc_upg = {k: _cv_l2_ridge_oof(np.vstack(v), py_upg, n_folds=5)[1] for k, v in pool_X08.items()}
        p_auroc_4b = {k: _cv_l2_ridge_oof(np.vstack(v), py4, n_folds=5)[1] for k, v in pool_X4.items()}
        out["pooled_1500"] = {
            "n": int(len(py08)),
            "probe_auroc_0.8b_em": p_auroc_08,
            "probe_auroc_upgrade_08_to_9": p_auroc_upg,
            "probe_auroc_4b_em": p_auroc_4b,
        }
        print(
            f"[D1 POOLED N=1500] 4B AUROC(prefill={p_auroc_4b['prefill_only_combined']:.4f}, +mar={p_auroc_4b['all_with_decode_margin']:.4f}, res={p_auroc_4b['last_q_resid']:.4f}) | "
            f"0.8B->9B upg prefill={p_auroc_upg['prefill_only_combined']:.4f}",
            flush=True,
        )

    out["elapsed_s"] = round(time.time() - t0, 1)
    (RESULTS_P2 / "exp_d1_confidence_cascade.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_f6_bridge_cache() -> Dict[str, Any]:
    t0 = time.time()
    out: Dict[str, Any] = {"experiment": "F6_Bridge_Cache_CPU", "sets": {}}

    a1_4b_p = RESULTS_P2 / "exp_a1_a2_qwen35_4b.json"
    if not a1_4b_p.exists():
        print(f"[F6 SKIP] Missing {a1_4b_p}", flush=True)
        return out
    a1_4b = json.loads(a1_4b_p.read_text(encoding="utf-8"))

    for cname in ("2wiki", "hotpotqa", "musique"):
        if cname not in a1_4b["a1_cells"]:
            continue
        cell = load_dataset_cell(cname)
        eval_idx = cell["eval_idx"]
        meta = [cell["meta"][i] for i in eval_idx]
        p1_list = [cell["p1_all"][i] for i in eval_idx]
        bp, bm25 = cell["bp"], cell["bm25"]
        ada_words = a1_4b["a1_cells"][cname]["arms"]["primary_adasparse_k8"]["ada8_words_weights"]
        own_hits = a1_4b["a1_cells"][cname]["arms"]["primary_adasparse_k8"]["chain_hits"]

        p1_0_only_words: List[List[Tuple[str, float]]] = []
        for i in range(len(meta)):
            p1_0_vocab = set(_bm25_tok(bp[p1_list[i][0]]))
            p1_0_only_words.append([(w, wt) for w, wt in ada_words[i] if w in p1_0_vocab])

        cache_by_p1: Dict[int, Tuple[int, List[Tuple[str, float]], Tuple[int, int]]] = {}
        reuse_events: List[int] = []
        reuse_p2: List[List[int]] = []
        tfidf_p2: List[List[int]] = []
        shuf_p2: List[List[int]] = []
        own_reuse_hits: List[int] = []

        for i in range(len(meta)):
            p1_0 = int(p1_list[i][0])
            gpair = tuple(sorted(int(x) for x in meta[i]["gold_bank_pair"]))
            if p1_0 in cache_by_p1:
                src_i, cached_words, src_gpair = cache_by_p1[p1_0]
                if src_gpair != gpair:
                    reuse_events.append(i)
                    q = str(meta[i]["question"])
                    pids = p1_list[i]
                    tw_reuse: Dict[str, float] = {}
                    for t in _bm25_tok(q):
                        tw_reuse[t] = tw_reuse.get(t, 0.0) + 1.0
                    for w, wt in cached_words:
                        tw_reuse[w] = tw_reuse.get(w, 0.0) + float(wt)
                    reuse_p2.append(bm25.search_weighted_topk(list(tw_reuse.items()), k=2, exclude=pids))
                    tfidf_p2.append(bm25.search_weighted_topk(build_classic_tfidf_prf_terms(q, [bp[pids[0]]], bm25, beta_sparse=6.0, k_max=8), k=2, exclude=pids))
                    sh_words = p1_0_only_words[(i + 7) % len(meta)]
                    tw_sh: Dict[str, float] = {}
                    for t in _bm25_tok(q):
                        tw_sh[t] = tw_sh.get(t, 0.0) + 1.0
                    for w, wt in sh_words:
                        tw_sh[w] = tw_sh.get(w, 0.0) + float(wt)
                    shuf_p2.append(bm25.search_weighted_topk(list(tw_sh.items()), k=2, exclude=pids))
                    own_reuse_hits.append(int(own_hits[i]))
            else:
                cache_by_p1[p1_0] = (i, p1_0_only_words[i], gpair)

        n_re = len(reuse_events)
        if n_re > 0:
            r_meta = [meta[i] for i in reuse_events]
            r_p1 = [p1_list[i] for i in reuse_events]
            or_r = extract_oracle_additions_multi(r_meta, bp, r_p1)
            sc_re = score_arm_multi(r_meta, r_p1, reuse_p2, ["reuse"] * n_re, or_r["mention_in_p1"])
            sc_tf = score_arm_multi(r_meta, r_p1, tfidf_p2, ["tfidf_floor"] * n_re, or_r["mention_in_p1"])
            sc_sh = score_arm_multi(r_meta, r_p1, shuf_p2, ["shuf_unrel"] * n_re, or_r["mention_in_p1"])
            own_pct = round(100.0 * float(np.mean(own_reuse_hits)), 2)
            out["sets"][cname] = {
                "total_stream_questions": len(meta),
                "n_valid_reuse_events_diff_gold": n_re,
                "enough_events_ge_100": bool(n_re >= 100),
                "calls_saved_pct": round(100.0 * n_re / len(meta), 2),
                "own_read_chain_pct": own_pct,
                "cached_reuse_chain_pct": sc_re["chain_full_pct"],
                "same_passage_tfidf8_floor_pct": sc_tf["chain_full_pct"],
                "unrelated_shuffle_pct": sc_sh["chain_full_pct"],
                "tango_reuse_vs_tfidf_floor": paired_binary_noninferiority(sc_tf["chain_hits"], sc_re["chain_hits"], margin_pp=0.0),
                "tango_reuse_vs_own": paired_binary_noninferiority(own_reuse_hits, sc_re["chain_hits"], margin_pp=0.0),
            }
            print(
                f"[F6 {cname:8s}] reuse_events={n_re}/{len(meta)} | own={own_pct:.1f}% | "
                f"cached_reuse={sc_re['chain_full_pct']:.1f}% | tfidf_floor={sc_tf['chain_full_pct']:.1f}% | shuf={sc_sh['chain_full_pct']:.1f}%",
                flush=True,
            )
        else:
            out["sets"][cname] = {"total_stream_questions": len(meta), "n_valid_reuse_events_diff_gold": 0, "enough_events_ge_100": False}

    out["elapsed_s"] = round(time.time() - t0, 1)
    (RESULTS_P2 / "exp_f6_bridge_cache.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_g1_fit_size_curve() -> Dict[str, Any]:
    t0 = time.time()
    tr10k_p = CACHE_P2 / "g1_musique_train10k_qwen35_4b.pt"
    if not tr10k_p.exists():
        print(f"[G1 SKIP] Waiting for {tr10k_p} (extracted by exp_batch4_train_g2_g3.py --tasks g1_extract)", flush=True)
        return {"skipped": True}
    tr = torch.load(tr10k_p, map_location="cpu", weights_only=False)
    x_all = [x.float() for x in tr["x_attn"]]
    y_all = tr["y"]
    n_avail = len(y_all)
    sizes = [s for s in (400, 2000, 10000) if s <= n_avail]
    if n_avail not in sizes and n_avail > 400:
        sizes.append(n_avail)

    cells_loaded = {c: load_dataset_cell(c) for c in ("2wiki", "hotpotqa", "musique")}
    p0_loaded = {c: torch.load(CACHE_P2 / f"pass0_qwen35_4b_{c}.pt", map_location="cpu", weights_only=False) for c in ("2wiki", "hotpotqa", "musique")}

    out: Dict[str, Any] = {"experiment": "G1_Fit_Size_Curve_BCE_vs_ListNet_4B", "n_pos_available": n_avail, "by_size": {}}
    for sz in sizes:
        hm_bce = fit_head_logistic(x_all[:sz], y_all[:sz], l2_wd=0.05, use_log=True, device=torch.device("cpu"))
        hm_ln = fit_head_listnet(x_all[:sz], y_all[:sz], l2_wd=0.05, use_log=True, steps=200, device=torch.device("cpu"))
        sz_blk: Dict[str, Any] = {}
        for cname in ("2wiki", "hotpotqa", "musique"):
            cell = cells_loaded[cname]
            p0 = p0_loaded[cname]
            p_idx = cell["panel_idx"]
            sub_meta = [cell["meta"][i] for i in p_idx]
            sub_p1 = [cell["p1_all"][i] for i in p_idx]
            bp, bm25 = cell["bp"], cell["bm25"]
            or_d = extract_oracle_additions_multi(sub_meta, bp, sub_p1)
            c_res = {}
            for lname, hm in (("bce", hm_bce), ("listnet", hm_ln)):
                p2 = []
                for gi in p_idx:
                    it = p0["items_by_global_idx"][gi]
                    l1 = it["l1"]
                    raw_a = it["attn_qxp_unnorm"].float().max(dim=1).values
                    norm_a = raw_a / raw_a.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    a1d = apply_head_model_any(norm_a, hm)
                    q = str(cell["meta"][gi]["question"])
                    pids = cell["p1_all"][gi]
                    kept, _, _ = _extract_adasparse_kept(q, [bp[pids[0]], bp[pids[1]]], [it["cs_p1"], it["cs_p2"]], [a1d[:l1], a1d[l1:]], bm25, k_max=8)
                    p2.append(bm25.search_weighted_topk(_terms_from_kept(q, kept, beta=6.0), k=2, exclude=pids))
                c_res[lname] = score_arm_multi(sub_meta, sub_p1, p2, [f"g1_{sz}_{lname}"] * len(sub_meta), or_d["mention_in_p1"])
            c_res["tango_listnet_vs_bce"] = paired_binary_noninferiority(c_res["bce"]["chain_hits"], c_res["listnet"]["chain_hits"], margin_pp=0.0)
            sz_blk[cname] = c_res
        out["by_size"][f"n_{sz}"] = sz_blk
        print(
            f"[G1 N={sz:5d}] 2Wiki: BCE={sz_blk['2wiki']['bce']['chain_full_pct']:.2f}% LN={sz_blk['2wiki']['listnet']['chain_full_pct']:.2f}% | "
            f"Hotpot: BCE={sz_blk['hotpotqa']['bce']['chain_full_pct']:.2f}% LN={sz_blk['hotpotqa']['listnet']['chain_full_pct']:.2f}% | "
            f"MuSiQue: BCE={sz_blk['musique']['bce']['chain_full_pct']:.2f}% LN={sz_blk['musique']['listnet']['chain_full_pct']:.2f}%",
            flush=True,
        )

    out["elapsed_s"] = round(time.time() - t0, 1)
    (RESULTS_P2 / "exp_g1_fit_size_curve.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["a3", "c1", "d1", "f6", "g1"], choices=["a3", "c1", "d1", "f6", "g1"])
    args = ap.parse_args()
    ensure_dirs()
    if "a3" in args.tasks:
        run_a3_gdn_read()
    if "c1" in args.tasks:
        run_c1_question_side_read()
    if "d1" in args.tasks:
        run_d1_confidence_and_cascade()
    if "f6" in args.tasks:
        run_f6_bridge_cache()
    if "g1" in args.tasks:
        run_g1_fit_size_curve()


if __name__ == "__main__":
    main()
