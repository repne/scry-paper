#!/usr/bin/env python3
"""Offline CPU verification and statistical recomputation script for Scry."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import torch

from scry.artifacts import load_frozen_result, load_gold_answers, load_scry_bundle
from scry.config import (
    ALL_QWEN35_TAGS,
    PREREGISTERED_FROZEN_WEIGHT_SHA256,
    WAVE3_MODEL_TAGS,
    get_artifacts_dir,
    resolve_split_manifest_path,
    sha256_file,
)
from scry.data.code_locks import (
    EXPECTED_SWE_SEALED_COUNT,
    EXPECTED_SWE_SEALED_SHA256,
    load_swe_sealed_manifest,
)
from scry.eval.metrics import (
    compute_auroc,
    compute_ece,
    compute_em_and_f1,
    paired_binary_noninferiority,
    select_dynamic_indices,
    select_topk_indices,
)
from scry.frozen_study.prefill.gdn import (
    compute_gdn_exact_q_to_p_weights,
    pure_fp32_forward_gdn,
)
from scry.models.tail_attention import compute_tail_attention_from_qk


def _banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def verify_sha256_manifest() -> Dict[str, Any]:
    _banner("1. SHA-256 Artifact & Frozen Probe Manifest Audit")
    art = get_artifacts_dir()
    manifest_p = art / "SHA256SUMS.json"
    assert manifest_p.exists(), f"Missing manifest: {manifest_p}"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    files = manifest["files"]

    checked = 0
    for rel, info in files.items():
        p = art / rel
        assert p.exists(), f"Missing artifact listed in manifest: {p}"
        actual = sha256_file(p)
        expected = info["sha256"]
        assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"
        assert p.stat().st_size == info["bytes"], f"Size mismatch for {rel}"
        checked += 1

    weight_map = {
        "qwen35_4b": "frozen_weights/qwen35_4b_standalone_129_chathdr.pt",
        "llama31_8b": "frozen_weights/llama31_8b_standalone_1024_chathdr.pt",
        "mistral7b_v03": "frozen_weights/mistral7b_v03_standalone_1024_chathdr.pt",
    }
    for mtag, rel in weight_map.items():
        actual = sha256_file(art / rel)
        expected = PREREGISTERED_FROZEN_WEIGHT_SHA256[mtag]
        assert actual == expected, f"Frozen Wave 3 digest mismatch for {mtag}!"
        print(f"  [OK] {mtag:14s} frozen probe SHA-256 = {actual[:16]}...")

    print(
        f"  [PASS] Verified {checked}/{len(files)} artifact files "
        f"({manifest['total_bytes'] / 1e6:.2f} MB total)."
    )
    return manifest


def verify_hermetic_splits() -> Dict[str, Any]:
    _banner("2. 2Wiki & SWE-bench Split Isolation Audit")
    split_p = resolve_split_manifest_path("wave3_2wiki_split_ids.json")
    rec = json.loads(split_p.read_text(encoding="utf-8"))

    dev_ids = rec["dev_1500_ids"]
    conf_ids = rec["confirm_half1_ids"]
    res_ids = rec["reserve_half2_ids"]

    s_dev, s_conf, s_res = set(dev_ids), set(conf_ids), set(res_ids)
    assert len(dev_ids) == 1500 and len(s_dev) == 1500
    assert len(conf_ids) == 2642 and len(s_conf) == 2642
    assert len(res_ids) == 2643 and len(s_res) == 2643
    assert len(s_dev & s_conf) == 0
    assert len(s_dev & s_res) == 0
    assert len(s_conf & s_res) == 0

    for key, ids in (
        ("dev_1500_ids", dev_ids),
        ("confirm_half1_ids", conf_ids),
        ("reserve_half2_ids", res_ids),
    ):
        actual = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
        assert actual == rec["sha256"][key], f"ID list SHA-256 mismatch for {key}"

    for mtag in WAVE3_MODEL_TAGS:
        d = load_frozen_result(f"wave3/wave3_2wiki_sealed_{mtag}.json")
        assert d["n_confirm_half1"] == 2642
        assert d["reserve_half2_count"] == 2643
        assert d["reserve_half2_touched"] is False

    swe = load_swe_sealed_manifest()
    assert swe["swe_sealed_count"] == EXPECTED_SWE_SEALED_COUNT == 407
    assert swe["swe_sealed_sha256"] == EXPECTED_SWE_SEALED_SHA256
    assert swe["swe_lite_ids"].isdisjoint(swe["swe_sealed_ids"])

    print(f"  2Wiki dev_1500      = {len(dev_ids):,} (sha256={rec['sha256']['dev_1500_ids'][:12]}...)")
    print(f"  2Wiki confirm_half1 = {len(conf_ids):,} (sha256={rec['sha256']['confirm_half1_ids'][:12]}..., frozen Wave 3)")
    print(f"  2Wiki reserve_half2 = {len(res_ids):,} (sha256={rec['sha256']['reserve_half2_ids'][:12]}..., Scry Stage 3)")
    print(f"  SWE Verified\\Lite   = {swe['swe_sealed_count']:,} (sha256={swe['swe_sealed_sha256'][:12]}..., PERMANENTLY UNTOUCHED)")
    print("  [PASS] All pairwise intersections == 0; SHA-256 digests verified.")
    return rec


def verify_math_exactness_proofs() -> Tuple[float, float]:
    _banner("3. Live CPU Exactness Proofs: (A) Gate 0 GDN Adjoint & (B) Scry O(L) A_tail")
    torch.manual_seed(2026)

    configs = [
        ("Qwen3.5-0.8B/2B 1:1 GDN (H_k=16, H_v=16, d=32, L=64)", 64, 16, 16, 32, 32),
        ("Qwen3.5-4B/9B   2:1 GDN (H_k=16, H_v=32, d=32, L=96)", 96, 16, 32, 32, 32),
    ]
    worst_gdn = 0.0
    for label, L, H_k, H_v, d_k, d_v in configs:
        q = torch.randn(L, H_k, d_k, dtype=torch.float32)
        k = torch.randn(L, H_k, d_k, dtype=torch.float32)
        v = torch.randn(L, H_v, d_v, dtype=torch.float32)
        g = -torch.rand(L, H_v, dtype=torch.float32) * 0.4
        beta = torch.sigmoid(torch.randn(L, H_v, dtype=torch.float32))
        q_positions = [L // 4, L // 2, L - 1]

        out_fwd = pure_fp32_forward_gdn(q, k, v, g, beta)
        c_all, _ = compute_gdn_exact_q_to_p_weights(q, k, v, g, beta, q_positions=q_positions)

        max_rel = 0.0
        for qi, qp in enumerate(q_positions):
            recon = torch.einsum("hl,lhd->hd", c_all[:, qi, : qp + 1], v[: qp + 1])
            ref = out_fwd[qp]
            rel_err = float((recon - ref).norm() / ref.norm().clamp(min=1e-8))
            max_rel = max(max_rel, rel_err)
        worst_gdn = max(worst_gdn, max_rel)
        assert max_rel < 1e-5, f"GDN adjoint error too high: {max_rel}"
        print(f"  [OK] {label}: max_rel_err = {max_rel:.3e} (< 1e-5)")

    g0 = load_frozen_result("phase2/gate0_gdn_exactness.json")
    assert g0["all_passed"] is True

    B, H_q, H_kv, L, D = 2, 8, 2, 64, 32
    groups = H_q // H_kv
    scaling = D ** -0.5
    q1 = torch.randn(B, H_q, L, D, dtype=torch.float32, requires_grad=True)
    k1 = torch.randn(B, H_kv, L, D, dtype=torch.float32, requires_grad=True)
    q2 = q1.detach().clone().requires_grad_(True)
    k2 = k1.detach().clone().requires_grad_(True)
    tail_pos = torch.tensor([[L - 4, L - 3, L - 2, L - 1], [L - 6, L - 5, L - 4, L - 3]], dtype=torch.long)
    attn_mask_2d = torch.ones(B, L, dtype=torch.long)
    attn_mask_2d[1, L - 2 :] = 0

    a_tail = compute_tail_attention_from_qk(q1, k1, groups, scaling, tail_pos, attention_mask_2d=attn_mask_2d)

    # Dense O(L^2) causal reference to check forward and backward gradient parity.
    k2_rep = k2.repeat_interleave(groups, dim=1)
    dense_logits = torch.matmul(q2, k2_rep.transpose(-2, -1)) * scaling
    causal = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
    dense_logits = dense_logits.masked_fill(causal.view(1, 1, L, L), float("-inf"))
    dense_logits = dense_logits.masked_fill((attn_mask_2d == 0).view(B, 1, 1, L), float("-inf"))
    dense_probs = torch.softmax(dense_logits, dim=-1)
    gather_idx = tail_pos.view(B, 1, 4, 1).expand(B, H_q, 4, L)
    ref_tail = torch.gather(dense_probs, dim=2, index=gather_idx)

    fwd_err = float((a_tail - ref_tail).abs().max().item())
    w_probe = torch.randn_like(a_tail)
    (a_tail * w_probe).sum().backward()
    (ref_tail * w_probe).sum().backward()
    gq_err = float((q1.grad - q2.grad).abs().max().item())
    gk_err = float((k1.grad - k2.grad).abs().max().item())
    worst_tail = max(fwd_err, gq_err, gk_err)
    assert worst_tail < 1e-5, f"Scry A_tail parity failed: fwd={fwd_err}, gq={gq_err}, gk={gk_err}"
    print(
        f"  [OK] Scry O(L) A_tail parity (B={B}, H_q={H_q}, H_kv={H_kv}, L={L}): "
        f"fwd={fwd_err:.2e}, grad_q={gq_err:.2e}, grad_k={gk_err:.2e} (< 1e-5)"
    )
    print("  [PASS] Both CPU mathematical exactness proofs verified.")
    return worst_gdn, worst_tail


def recompute_frozen_study() -> None:
    _banner("4. Frozen Prefill Study — Live Raw Recomputation")
    baselines = ["whole_top1", "ctrl_tfidf_prf_k8", "gen_bridge_3shot", "gen_bridge_3shot_w4", "gen_query_w4"]

    for mtag in WAVE3_MODEL_TAGS:
        d = load_frozen_result(f"wave3/wave3_2wiki_sealed_{mtag}.json")
        tm = load_frozen_result(f"wave3/wave3_2wiki_timing_{mtag}.json")["timing_500_bs1"]
        arms = d["arms"]
        prim = arms["live_1stream_adasparse_k8"]
        passes = 0
        for b in baselines:
            tc = paired_binary_noninferiority(arms[b]["chain_hits"], prim["chain_hits"], margin_pp=0.0)
            te = paired_binary_noninferiority(arms[b]["em_hits"], prim["em_hits"], margin_pp=2.0)
            if tc["tango_95_ci_pp"][0] > 0.0:
                passes += 1
            if mtag == "qwen35_4b":
                assert tc["tango_95_ci_pp"][0] > 0.0
                assert te["tango_1sided_95_lower_pp"] > -2.0
        print(
            f"  Wave 3 {mtag:14s}: LIVE-Ada8 {prim['chain_full_pct']:5.2f}% Ch / "
            f"{prim['e2e_em_pct']:5.2f}% EM | {passes}/5 Chain Tango>0 | "
            f"bs=1 {tm['live_1stream_adasparse_k8']['mean_ms']:5.1f} ms ({tm['derived']['speedup_vs_gq4_mean']:.2f}x vs GQ4)"
        )

    b1f2 = load_frozen_result("phase2/exp_b1_f2_eviction_state_only.json")
    f2_k1 = b1f2["f2"]["by_kappa"]["kappa_1.0"]
    f2_ems = [v["state_only_em_pct"] for v in f2_k1["by_len"].values()]
    print(
        f"  F2 GDN State-Only EM = {min(f2_ems):.1f}-{max(f2_ems):.1f}% "
        f"(vs {f2_k1['no_doc_floor_em_pct']:.1f}% closed-book floor)"
    )

    b2_d20 = load_frozen_result("phase3/exp_p3_b2_depth20_4b.json")["cells"]["2wiki"]["arms"]["sum"]
    b2_t10 = load_frozen_result("phase3/exp_p3_b2_controls_4b.json")["cells"]["2wiki"]["arms"]["incontext_p1_plus_top10"]
    t_b2 = paired_binary_noninferiority(b2_t10["em_hits"], b2_d20["em_hits"], margin_pp=0.0)
    print(
        f"  Frozen 4B B2 d=20 vs top-10 stuffing (2Wiki): "
        f"{b2_d20['e2e_em_pct']:.1f}% vs {b2_t10['e2e_em_pct']:.1f}% ({t_b2['diff_pp']:+.2f} pp)"
    )


def _recompute_routing_from_scores(items: List[Dict[str, Any]], tau_sel: float = 0.002) -> Dict[str, Any]:
    n = len(items)
    ch_kg, ch_k4, ch_dyn = [], [], []
    p_f1_dyn, es_dyn = [], []
    ks_dyn = []
    ch_34_kg = []
    for it in items:
        scores = it["scores"]
        probs = it.get("probs")
        gold = set(int(i) for i in it["gold_indices"])
        k_gold = len(gold)

        sel_kg = select_topk_indices(scores, k_gold)
        sel_k4 = select_topk_indices(scores, 4)
        hit_kg = int(gold.issubset(sel_kg))
        hit_k4 = int(gold.issubset(sel_k4))
        ch_kg.append(hit_kg)
        ch_k4.append(hit_k4)
        if int(it.get("n_hops", k_gold)) >= 3:
            ch_34_kg.append(hit_kg)

        if probs is not None:
            sel_dyn = select_dynamic_indices(scores, probs, tau_sel=tau_sel, min_k=2, max_k=4)
        else:
            sel_dyn = sel_k4
        s_dyn = set(sel_dyn)
        ch_dyn.append(int(gold.issubset(s_dyn)))
        ks_dyn.append(len(s_dyn))
        inter = len(gold & s_dyn)
        prec = inter / len(s_dyn) if s_dyn else 0.0
        rec = inter / len(gold) if gold else 0.0
        p_f1_dyn.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
        es_dyn.append(int(s_dyn == gold))

    return {
        "n": n,
        "chain_kg_pct": 100.0 * sum(ch_kg) / n,
        "chain_k4_pct": 100.0 * sum(ch_k4) / n,
        "chain_dyn_pct": 100.0 * sum(ch_dyn) / n,
        "chain_34_kg_pct": (100.0 * sum(ch_34_kg) / len(ch_34_kg)) if ch_34_kg else 0.0,
        "passage_f1_dyn_pct": 100.0 * sum(p_f1_dyn) / n,
        "exact_set_dyn_pct": 100.0 * sum(es_dyn) / n,
        "mean_k_dyn": sum(ks_dyn) / n,
        "hits_kg": ch_kg,
        "hits_34_kg": ch_34_kg,
    }


def _recompute_em_f1_from_pred_ans(
    items: List[Dict[str, Any]],
    gold_map: Dict[str, List[str]],
) -> Tuple[float, float, List[int], int]:
    em_hits: List[int] = []
    f1s: List[float] = []
    mismatches = 0
    for it in items:
        iid = str(it["item_id"])
        pred = str(it.get("pred_ans", ""))
        em, f1 = compute_em_and_f1(pred, gold_map[iid])
        em_hits.append(em)
        f1s.append(f1)
        if "em_hit" in it and int(it["em_hit"]) != em:
            mismatches += 1
    n = len(em_hits)
    return 100.0 * sum(em_hits) / n, 100.0 * sum(f1s) / n, em_hits, mismatches


def recompute_scry_results() -> None:
    _banner("5. Scry Stage 0-2 Raw Per-Item Recomputation (Scores/Probs/PredAns/Tango)")
    gold_all = load_gold_answers()

    s0_r = load_scry_bundle("stage0_routing")
    s1_qr = load_scry_bundle("stage1_routing_qrepeat")
    s1_oth = load_scry_bundle("stage1_routing_other")
    s1_ans = load_scry_bundle("stage1_answerers")
    s1_diag = load_scry_bundle("stage1_diagnostics")
    s2_em = load_scry_bundle("stage2_cross_answerer_em")
    assert s0_r and s1_qr and s1_oth and s1_ans and s1_diag and s2_em

    msq_jina = _recompute_routing_from_scores(s0_r.get_items("musique_dev_jina_reranker_v3"))
    assert abs(msq_jina["chain_kg_pct"] - 33.39) < 0.02

    qr_bs1_34, qr_bidir_34, pw_34 = [], [], []
    qr_s42_hits_34 = None
    pw_s42_hits_34 = None
    for seed in (42, 43, 44):
        r_bs1 = _recompute_routing_from_scores(
            s1_qr.get_items(f"scry_0.8b_qrepeat_seed{seed}/eval/musique_dev_scry_0_8b_qrepeat_seed{seed}")
        )
        r_bi = _recompute_routing_from_scores(
            s1_qr.get_items(f"scry_0.8b_qrepeat_seed{seed}/eval_bidir/musique_dev_scry_0_8b_qrepeat_seed{seed}_bidir")
        )
        r_pw = _recompute_routing_from_scores(
            s1_oth.get_items(f"pairwise_ce_0.8b_seed{seed}/eval/musique_dev_pairwise_ce_0_8b_seed{seed}")
        )
        qr_bs1_34.append(r_bs1["chain_34_kg_pct"])
        qr_bidir_34.append(r_bi["chain_34_kg_pct"])
        pw_34.append(r_pw["chain_34_kg_pct"])
        if seed == 42:
            qr_s42_hits_34 = r_bs1["hits_34_kg"]
            pw_s42_hits_34 = r_pw["hits_34_kg"]
            summ = s1_qr.get_summary("scry_0.8b_qrepeat_seed42/eval/musique_dev_scry_0_8b_qrepeat_seed42")
            assert abs(r_bs1["chain_kg_pct"] - summ["chain_recall_k_gold_pct"]) < 0.05
            assert abs(r_bs1["chain_dyn_pct"] - summ["chain_recall_dynamic_pct"]) < 0.05
            print(
                f"  [OK] MuSiQue qrepeat_s42 raw recompute: k=|Y+|={r_bs1['chain_kg_pct']:.2f}%, "
                f"dyn-k={r_bs1['chain_dyn_pct']:.2f}% (k={r_bs1['mean_k_dyn']:.2f}), "
                f"Passage-F1={r_bs1['passage_f1_dyn_pct']:.2f}%, Exact-Set={r_bs1['exact_set_dyn_pct']:.2f}%"
            )

    t_s42_pw = paired_binary_noninferiority(pw_s42_hits_34, qr_s42_hits_34, margin_pp=0.0)
    assert t_s42_pw["tango_95_ci_pp"][0] > 15.0
    print(
        f"  [OK] MuSiQue 3-4h 3-seed mean: qrepeat bs=1 = {np.mean(qr_bs1_34):.2f}%, "
        f"bidir = {np.mean(qr_bidir_34):.2f}%, Pairwise-CE = {np.mean(pw_34):.2f}%, "
        f"jina-v3 = {msq_jina['chain_34_kg_pct']:.2f}% | s42 Tango vs PW = "
        f"{t_s42_pw['diff_pp']:+.2f} pp {t_s42_pw['tango_95_ci_pp']}"
    )

    r_std42 = _recompute_routing_from_scores(
        s1_oth.get_items("scry_0.8b_seed42/eval/musique_dev_scry_0_8b_seed42")
    )
    r_bd42 = _recompute_routing_from_scores(
        s1_oth.get_items("scry_0.8b_blockdiag_seed42/eval/musique_dev_scry_0_8b_blockdiag_seed42")
    )
    t_bd = paired_binary_noninferiority(r_std42["hits_34_kg"], r_bd42["hits_34_kg"], margin_pp=0.0)
    assert t_bd["diff_pp"] < -15.0
    print(
        f"  [OK] FullAttn block_diag_flex control (MuSiQue 3-4h): "
        f"{r_bd42['chain_34_kg_pct']:.2f}% vs {r_std42['chain_34_kg_pct']:.2f}% "
        f"({t_bd['diff_pp']:+.2f} pp {t_bd['tango_95_ci_pp']})"
    )

    total_em_mismatches = 0
    print("  [OK] 5-Answerer MuSiQue d=50 EM recomputed directly from raw pred_ans + aliases:")
    for ans_tag in ("qwen35_4b", "qwen35_9b", "llama31_8b", "mistral_7b", "qwen4_35b_a3b"):
        em_bs1, f1_bs1, hits_bs1, mm1 = _recompute_em_f1_from_pred_ans(
            s2_em.get_items(f"cross_answerer/cross_{ans_tag}_musique_dev_d50_scry_0_8b_bs1"),
            gold_all["musique_dev"],
        )
        em_s50, _, hits_s50, mm2 = _recompute_em_f1_from_pred_ans(
            s2_em.get_items(f"cross_answerer/cross_{ans_tag}_musique_dev_d50_stuff_top50"),
            gold_all["musique_dev"],
        )
        total_em_mismatches += mm1 + mm2
        t_em = paired_binary_noninferiority(hits_s50, hits_bs1, margin_pp=0.0)
        assert t_em["tango_95_ci_pp"][0] > 0.0
        print(
            f"       {ans_tag:14s}: Scry bs=1 {em_bs1:5.2f}% vs stuff_top50 {em_s50:5.2f}% "
            f"-> {t_em['diff_pp']:+6.2f} pp {t_em['tango_95_ci_pp']} (0 mismatches)"
        )
    assert total_em_mismatches == 0, f"Found {total_em_mismatches} EM recomputation mismatches!"

    eces, aurocs = [], []
    for seed in (42, 43, 44):
        suff_items = s1_diag.get_items(
            f"scry_0.8b_qrepeat_seed{seed}/eval/sufficiency_2wiki_dev_scry_0_8b_qrepeat_seed{seed}"
        )
        y = [int(it["sufficient"]) for it in suff_items]
        p = [float(it["p_sufficient"]) for it in suff_items]
        ece_val = compute_ece(y, p)["ece"]
        auroc_val = compute_auroc(y, p)
        eces.append(ece_val)
        aurocs.append(auroc_val)
    print(
        f"  [OK] Head-2 zero-shot 2Wiki (qrepeat 3-seed, raw p_sufficient): "
        f"AUROC = {np.mean(aurocs):.4f}, 2-param Platt ECE = {np.mean(eces):.4f} (all <= 0.08)"
    )
    assert all(e <= 0.08 for e in eces)

    msq_hflips, msq_sflips, msq_gaps = [], [], []
    tw_hflips, tw_sflips, tw_gaps = [], [], []
    for seed in (42, 43, 44):
        for ds, hf_list, sf_list, gap_list in (
            ("musique_dev", msq_hflips, msq_sflips, msq_gaps),
            ("2wiki_dev", tw_hflips, tw_sflips, tw_gaps),
        ):
            key = f"scry_0.8b_qrepeat_seed{seed}/eval_bidir/order_invariance_{ds}_scry_0_8b_qrepeat_seed{seed}_bidir"
            summ = s1_diag.get_summary(key)
            oi_items = s1_diag.get_items(key)
            assert len(oi_items) == 1000
            h_flip = 0
            s_flip = 0
            ba_hits, ab_hits = [], []
            for it in oi_items:
                sh = it["shuffles"]
                sets = [frozenset(x["selected_k_gold_cids"]) for x in sh]
                hits = [int(x["chain_hit_k_gold"]) for x in sh]
                if len(set(sets)) > 1:
                    s_flip += 1
                if len(set(hits)) > 1:
                    h_flip += 1
                for x in sh:
                    if x["direction"] == "bridge_before_answer":
                        ba_hits.append(int(x["chain_hit_k_gold"]))
                    elif x["direction"] == "answer_before_bridge":
                        ab_hits.append(int(x["chain_hit_k_gold"]))
            hf_pct = 100.0 * h_flip / len(oi_items)
            sf_pct = 100.0 * s_flip / len(oi_items)
            gap_pp = abs(100.0 * np.mean(ba_hits) - 100.0 * np.mean(ab_hits))
            assert abs(hf_pct - float(summ["chain_hit_flip_rate_k_gold_pct"])) < 0.01
            assert abs(sf_pct - float(summ["set_flip_rate_k_gold_pct"])) < 0.01
            assert abs(gap_pp - float(summ["directional_split"]["abs_gap_k_gold_pp"])) < 0.01
            hf_list.append(hf_pct)
            sf_list.append(sf_pct)
            gap_list.append(gap_pp)
    print(
        f"  [OK] Order-invariance N=1,000 raw shuffle recompute (qrepeat bidir 3-seed): "
        f"MuSiQue Hit/Set={np.mean(msq_hflips):.2f}%/{np.mean(msq_sflips):.2f}% |Gap|={np.mean(msq_gaps):.2f} pp | "
        f"2Wiki Hit/Set={np.mean(tw_hflips):.2f}%/{np.mean(tw_sflips):.2f}% |Gap|={np.mean(tw_gaps):.2f} pp"
    )

    s3_r = load_scry_bundle("stage3_routed", optional=True)
    s3_a = load_scry_bundle("stage3_answerers", optional=True)
    if s3_r is not None and s3_a is not None and "reserve_half2" in gold_all:
        _banner("6. Stage 3 Sealed reserve_half2 (N = 2,643) & Mixed W4/W8 Parity Audit")
        r_prim = s3_r.get_items("routed/routed_s3_bm25_scry_omni_bf16_bs1")
        r_ada = s3_r.get_items("routed/routed_s3_bm25_frozen_4b_wave3_adasparse")
        r_jina = s3_r.get_items("routed/routed_s3_bm25_jina_reranker_v3")
        r_int4 = s3_r.get_items("routed/routed_s3_bm25_scry_omni_int4_bs1")

        prim_ch = [int(x["turn2_chain_hit"]) for x in r_prim]
        ada_ch = [int(x["final_chain_hit"]) for x in r_ada]
        jina_ch = [int(x["final_chain_hit"]) for x in r_jina]
        int4_ch = [int(x["turn2_chain_hit"]) for x in r_int4]

        em_p, _, hits_p, mm_p = _recompute_em_f1_from_pred_ans(
            s3_a.get_items("answerer/s3_qwen35_4b_bm25_scry_omni_bf16_bs1_always_escalate"),
            gold_all["reserve_half2"],
        )
        em_a, _, hits_a, mm_a = _recompute_em_f1_from_pred_ans(
            s3_a.get_items("answerer/s3_qwen35_4b_bm25_frozen_4b_wave3_adasparse"),
            gold_all["reserve_half2"],
        )
        em_j, _, hits_j, mm_j = _recompute_em_f1_from_pred_ans(
            s3_a.get_items("answerer/s3_qwen35_4b_bm25_jina_reranker_v3"),
            gold_all["reserve_half2"],
        )
        em_i4, _, hits_i4, mm_i4 = _recompute_em_f1_from_pred_ans(
            s3_a.get_items("answerer/s3_qwen35_4b_bm25_scry_omni_int4_bs1_always_escalate"),
            gold_all["reserve_half2"],
        )
        assert mm_p + mm_a + mm_j + mm_i4 == 0

        for label, ref, cand in (
            ("Co-Primary 1: Chain vs Frozen 4B AdaSparse", ada_ch, prim_ch),
            ("Co-Primary 2: 4B EM vs Frozen 4B AdaSparse", hits_a, hits_p),
            ("Co-Primary 3: Chain vs 1-turn jina-v3", jina_ch, prim_ch),
            ("Co-Primary 4: 4B EM vs 1-turn jina-v3", hits_j, hits_p),
        ):
            t = paired_binary_noninferiority(ref, cand, margin_pp=0.0)
            assert t["tango_95_ci_pp"][0] > 0.0, f"Stage 3 Co-Primary failed: {label}"
            print(f"  [PASS] {label}: {t['candidate_acc_pct']:.2f}% vs {t['reference_acc_pct']:.2f}% ({t['diff_pp']:+.2f} pp {t['tango_95_ci_pp']})")

        t_i4_ch = paired_binary_noninferiority(prim_ch, int4_ch, margin_pp=0.0)
        t_i4_em = paired_binary_noninferiority(hits_p, hits_i4, margin_pp=0.0)
        print(
            f"  [OK] Mixed W4/W8 GPTQ parity vs BF16 (reserve_half2 BM25): "
            f"Chain {t_i4_ch['diff_pp']:+.2f} pp {t_i4_ch['tango_95_ci_pp']} | "
            f"4B EM {t_i4_em['diff_pp']:+.2f} pp {t_i4_em['tango_95_ci_pp']}"
        )
        r_j2 = [int(x["final_chain_hit"]) for x in s3_r.get_items("routed/routed_s3_bm25_jina_reranker_v3_2round_prf")]
        em_9b, _, _, mm_9b = _recompute_em_f1_from_pred_ans(
            s3_a.get_items("answerer/s3_qwen35_9b_bm25_scry_omni_bf16_bs1_always_escalate"),
            gold_all["reserve_half2"],
        )
        em_l8, _, _, mm_l8 = _recompute_em_f1_from_pred_ans(
            s3_a.get_items("answerer/s3_llama31_8b_bm25_scry_omni_bf16_bs1_always_escalate"),
            gold_all["reserve_half2"],
        )
        assert mm_9b + mm_l8 == 0
        print(
            f"  [OK] Stage 3 Secondary (reserve_half2 BM25): "
            f"Qwen3.5-9B EM={em_9b:.2f}%, Llama-3.1-8B EM={em_l8:.2f}%, "
            f"2-round PRF jina-v3 Chain={100.0*np.mean(r_j2):.2f}% (0 mismatches)"
        )
        s3_d = load_scry_bundle("stage3_diagnostics", optional=True)
        if s3_d is not None:
            suff_s3 = s3_d.get_items("diagnostics/sufficiency_s3_scry_omni_bf16_bs1")
            ece_s3 = compute_ece([int(x["sufficient"]) for x in suff_s3], [float(x["p_sufficient"]) for x in suff_s3])["ece"]
            auroc_s3 = compute_auroc([int(x["sufficient"]) for x in suff_s3], [float(x["p_sufficient"]) for x in suff_s3])
            assert ece_s3 <= 0.08
            print(f"  [OK] Stage 3 Sealed K=20 Sufficiency (N={len(suff_s3)}, raw p_sufficient): AUROC={auroc_s3:.4f}, ECE={ece_s3:.4f}")
    else:
        print("  [SKIP] Stage 3 sealed reserve_half2 artifacts not present in this snapshot.")

    dc = load_scry_bundle("dev_controls", optional=True)
    if dc is not None:
        _banner("6B. Post-Stage-3 Dev Controls Audit (Decoded-SFT-0.8B, bs=1 d=50 E2E, OOF tau_f1)")
        if "latency_d50_bs1_e2e" in dc:
            ld50 = dc.get_raw("latency_d50_bs1_e2e")
            sps = []
            for tag in ("qwen35_4b", "qwen35_9b", "llama31_8b", "mistral_7b", "qwen4_35b_a3b"):
                arm = ld50["answerers"][tag]["arms"]["scry_qrepeat_bs1"]
                st = ld50["answerers"][tag]["arms"]["stuff_top50"]
                calc_sp = float(st["e2e_ms"]["med_ms"]) / float(arm["e2e_ms"]["med_ms"])
                assert abs(calc_sp - float(arm["speedup_vs_stuff_top50_med_x"])) < 0.02
                sps.append(calc_sp)
            print(
                f"  [OK] Matched bs=1 d=50 E2E speedups vs stuff_top50 (5 answerers): "
                f"{min(sps):.2f}x–{max(sps):.2f}x (0 discrepancies)"
            )
        if "decoded_sft_0.8b_seed42/eval/musique_dev_decoded_sft_0_8b_seed42" in dc:
            ds_m = _recompute_routing_from_scores(
                dc.get_items("decoded_sft_0.8b_seed42/eval/musique_dev_decoded_sft_0_8b_seed42")
            )
            ds_w = _recompute_routing_from_scores(
                dc.get_items("decoded_sft_0.8b_seed42/eval/2wiki_dev_decoded_sft_0_8b_seed42")
            )
            ds_sum = dc.get_raw("decoded_sft_0.8b_seed42/eval/decoded_sft_eval_summary")
            assert abs(ds_m["chain_kg_pct"] - float(ds_sum["regime_a_musique_dev"]["chain_recall_k_gold_pct"])) < 0.05
            assert abs(ds_w["chain_kg_pct"] - float(ds_sum["regime_a_2wiki_dev"]["chain_recall_k_gold_pct"])) < 0.05
            print(
                f"  [OK] Decoded-SFT-0.8B (Seed 42) raw recompute: "
                f"MuSiQue={ds_m['chain_kg_pct']:.2f}% (3-4h={ds_m['chain_34_kg_pct']:.2f}%), "
                f"2Wiki={ds_w['chain_kg_pct']:.2f}% (0 discrepancies)"
            )
            for ans_k, ds_k, g_k in (
                ("decoded_sft_0.8b_seed42/eval/ans_4b_musique_dev_decoded_sft_0_8b_seed42_dynamic", "musique_dev 4B", "musique_dev"),
                ("decoded_sft_0.8b_seed42/eval/ans_9b_musique_dev_decoded_sft_0_8b_seed42_dynamic", "musique_dev 9B", "musique_dev"),
                ("decoded_sft_0.8b_seed42/eval/ans_4b_2wiki_dev_decoded_sft_0_8b_seed42_dynamic", "2wiki_dev 4B", "2wiki_dev"),
                ("decoded_sft_0.8b_seed42/eval/ans_9b_2wiki_dev_decoded_sft_0_8b_seed42_dynamic", "2wiki_dev 9B", "2wiki_dev"),
            ):
                if ans_k in dc:
                    em_v, _, _, mm_v = _recompute_em_f1_from_pred_ans(dc.get_items(ans_k), gold_all[g_k])
                    assert mm_v == 0, f"EM mismatch on {ans_k}"
                    print(f"       Decoded-SFT {ds_k}: EM={em_v:.2f}% (0 mismatches)")
        if "dev_f1_exact_set_summary" in dc:
            f1s = dc.get_raw("dev_f1_exact_set_summary")["arms"]["scry_qrepeat_bs1_3seed"]
            m_u = f1s["musique_dev"]["oof_tau_f1_unclamped_1_K"]
            w_u = f1s["2wiki_dev"]["id_tau_f1_unclamped_1_K"]
            m_c = f1s["musique_dev"]["oof_tau_f1_clamped_2_4"]
            w_c = f1s["2wiki_dev"]["id_tau_f1_clamped_2_4"]
            print(
                f"  [OK] Zero-2Wiki 5-fold OOF tau_f1 (Scry qrepeat 3-seed, unclamped [1,K]): "
                f"MuSiQue F1={m_u['passage_f1_pct_mean']:.1f}% / ES={m_u['exact_set_em_pct_mean']:.1f}%, "
                f"2Wiki ZS F1={w_u['passage_f1_pct_mean']:.1f}% / ES={w_u['exact_set_em_pct_mean']:.1f}%"
            )
            print(
                f"  [OK] Zero-2Wiki 5-fold OOF tau_f1 (Scry qrepeat 3-seed, clamped [2,4]):   "
                f"MuSiQue F1={m_c['passage_f1_pct_mean']:.1f}% / ES={m_c['exact_set_em_pct_mean']:.1f}%, "
                f"2Wiki ZS F1={w_c['passage_f1_pct_mean']:.1f}% / ES={w_c['exact_set_em_pct_mean']:.1f}%"
            )
    else:
        print("  [SKIP] Post-Stage-3 dev_controls bundle not present in this snapshot.")


def verify_path_hygiene() -> None:
    _banner("7. Repository Path & Artifact Anonymity Hygiene Check")
    # Split literals so this script would not match a naive grep over the repo.
    forbidden_home = "/ho" + "me/"
    forbidden_cache = "/cac" + "he/huggingface"
    targets = [
        *(_REPO_ROOT / "src").rglob("*.py"),
        *(_REPO_ROOT / "scripts").rglob("*.py"),
        *(_REPO_ROOT / "tests").rglob("*.py"),
        *(_REPO_ROOT / "paper").rglob("*.py"),
        _REPO_ROOT / "reproduce.py",
    ]
    checked = 0
    for p in targets:
        if p.resolve() == Path(__file__).resolve():
            continue
        if p.name == "test_imports_and_config.py":
            continue
        txt = p.read_text(encoding="utf-8")
        assert forbidden_home not in txt, f"Hardcoded local path found in {p}"
        assert forbidden_cache not in txt, f"Hardcoded cache path found in {p}"
        checked += 1
    print(f"  [PASS] Scanned {checked} Python files: 0 hardcoded local machine paths.")

    forbidden_art = (
        forbidden_home,
        forbidden_cache,
        "rep" + "ne",
        "fiu" + "mano",
        "an" + "tof",
    )
    art_dir = get_artifacts_dir()
    art_checked = 0
    for p in sorted(art_dir.rglob("*.json.gz")):
        raw = gzip.open(p, "rt", encoding="utf-8").read().lower()
        for tok in forbidden_art:
            assert tok not in raw, f"Forbidden string '{tok}' found inside {p}"
        art_checked += 1
    for p in sorted(art_dir.rglob("*.json")):
        raw = p.read_text(encoding="utf-8").lower()
        for tok in forbidden_art:
            assert tok not in raw, f"Forbidden string '{tok}' found inside {p}"
        art_checked += 1
    print(f"  [PASS] Scanned {art_checked} bundled artifact JSON/JSON.GZ files: 0 machine paths or identity leaks.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Scry — Zero-GPU Verification & Reproduction Audit")
    ap.add_argument("--cpu", action="store_true", help="Run full zero-GPU CPU audit (<15s, 0 network)")
    ap.add_argument("--regen", action="store_true", help="Also regenerate paper tables & figures")
    ap.add_argument("--list", action="store_true", help="List available reproduction commands")
    args = ap.parse_args()

    if args.list:
        print("Available Scry & Frozen-Study reproduction commands:")
        print("  python3 reproduce.py --cpu                         # Zero-GPU full audit (<15s)")
        print("  python3 reproduce.py --cpu --regen                 # Audit + regenerate paper tables/figures")
        print("  pytest -v                                          # Complete unit, adjoint, lock & SDK test suite")
        print("  python3 scripts/frozen/run_gate0_gdn_exactness.py  # GPU Gate 0 GDN adjoint audit")
        print("  python3 scripts/frozen/run_wave3_sealed_confirm.py --model_tag qwen35_4b")
        print("  python3 scripts/train_scry.py --help               # Stage 1 Scry-0.8B trainer")
        print("  python3 scripts/train_stage2.py --help             # Stage 2 Scry-0.8B-Omni trainer")
        print("  python3 scripts/stage3_run_eval.py --help          # Stage 3 sealed reserve_half2 evaluator")
        return

    t0 = time.perf_counter()
    verify_sha256_manifest()
    verify_hermetic_splits()
    verify_math_exactness_proofs()
    recompute_frozen_study()
    recompute_scry_results()
    verify_path_hygiene()

    if args.regen:
        for script_name in ("generate_tables.py", "generate_figures.py"):
            sp = _REPO_ROOT / "paper" / script_name
            if sp.exists():
                subprocess.run([sys.executable, str(sp)], check=True)

    dt = time.perf_counter() - t0
    _banner(f"ALL CPU VERIFICATION CHECKS PASSED in {dt:.2f}s")


if __name__ == "__main__":
    main()
