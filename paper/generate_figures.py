#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

_PAPER_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PAPER_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scry.artifacts import load_frozen_result, load_gold_answers, load_scry_bundle
from scry.config import ALL_QWEN35_TAGS
from scry.eval.metrics import compute_em_and_f1

FIG_DIR = _PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,  # TrueType outlines (no Type 3 bitmaps)
        "ps.fonttype": 42,
    }
)

C_NAVY = "#1B4F72"
C_TEAL = "#138D75"
C_ORANGE = "#D35400"
C_RED = "#B03A2E"
C_PURPLE = "#6C3483"
C_GRAY = "#5D6D7E"
C_LIGHT_GRAY = "#AAB7B8"


def _save(fig: plt.Figure, stem: str) -> None:
    # Omit CreationDate for reproducible PDF figure builds.
    fig.savefig(FIG_DIR / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200)
    plt.close(fig)


def make_fig1_hero_overview() -> None:
    s0_r = load_scry_bundle("stage0_routing")
    s1_d = load_scry_bundle("stage1_diagnostics")
    s2_c = load_scry_bundle("stage2_code_c2_diag")
    s3_r = load_scry_bundle("stage3_routed", optional=True)
    assert s0_r and s1_d and s2_c

    sizes = [0.8, 2.0, 4.0, 9.0]
    w2_read, w2_write = [], []
    for tag in ALL_QWEN35_TAGS:
        a1 = load_frozen_result(f"phase2/exp_a1_a2_{tag}.json")["a1_cells"]
        w2_read.append(a1["2wiki"]["arms"]["primary_adasparse_k8"]["chain_full_pct"])
        w2_write.append(a1["2wiki"]["arms"][a1["2wiki"]["best_write_key"]]["chain_full_pct"])

    frozen_4b_b2_bm25 = float(s0_r.get_summary("regime_b_bm25_qwen35_4b_frozen_b2")["final_chain_pct"])
    g2b_4b_bm25 = float(s0_r.get_summary("regime_b_bm25_qwen35_4b_g2b_qk_lora")["final_chain_pct"])
    s1_sum = s1_d.get_raw("stage1_summary")
    scry_rb_bm25 = float(np.mean([
        s1_sum["arms"][f"qrepeat_seed{s}"]["regime_b"]["bm25"]["turn2_always_chain_pct"]
        for s in (42, 43, 44)
    ]))
    scry_sealed_bm25 = (
        100.0 * float(np.mean([int(x["turn2_chain_hit"]) for x in s3_r.get_items("routed/routed_s3_bm25_scry_omni_bf16_bs1")]))
        if s3_r is not None
        else None
    )

    t2a = s2_c.get_raw("stage2_summary")["cross_answerer"]
    idx = {(v["answerer_tag"], v["dataset"], v["arm"]): v["summary"] for v in t2a.values()}
    models = [
        ("qwen35_4b", "Qwen3.5\n4B"),
        ("mistral_7b", "Mistral\n7B"),
        ("llama31_8b", "Llama-3.1\n8B"),
        ("qwen35_9b", "Qwen3.5\n9B"),
        ("qwen4_35b_a3b", "Qwen4\n35B-A3B"),
    ]
    d50_st = [idx[(m, "musique_dev_d50", "stuff_top50")]["e2e_em_pct"] for m, _ in models]
    d50_sc = [idx[(m, "musique_dev_d50", "scry_0_8b_bs1")]["e2e_em_pct"] for m, _ in models]
    rb_st = [idx[(m, "regime_b_bm25", "stuff_top20")]["e2e_em_pct"] for m, _ in models]
    rb_sc = [idx[(m, "regime_b_bm25", "scry_0_8b_bs1_always_escalate")]["e2e_em_pct"] for m, _ in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.85), gridspec_kw={"width_ratios": [1.0, 1.18]})

    ax1.axhspan(51.0, 92.0, color="#EBF5FB", alpha=0.40, zorder=0)
    ax1.axhline(51.0, color="#7F8C8D", ls=":", lw=0.9, alpha=0.75, zorder=1)
    ax1.text(10.6, 89.2, "K=20 two-round regime", ha="right", va="top", fontsize=6.6, style="italic", color="#2E4053")
    ax1.text(0.69, 49.4, "K=2 frozen probing (A1)", ha="left", va="top", fontsize=6.6, style="italic", color="#566573")
    ax1.plot(sizes, w2_read, "-o", color=C_NAVY, lw=2.0, ms=6, label="Frozen Prefill Read (A1 K=2, N=1.5K)")
    ax1.plot(sizes, w2_write, "--s", color=C_ORANGE, lw=1.8, ms=5.5, label="Frozen Best Decoded Write (A1 K=2, N=1.5K)")
    ax1.axhline(w2_write[-1], color=C_ORANGE, ls=":", lw=1.0, alpha=0.6)
    ax1.scatter([4.0], [frozen_4b_b2_bm25], marker="^", s=78, color=C_GRAY, edgecolor="black", lw=0.6, zorder=6,
                label=f"Frozen 4B B2 K=20 2-rd dev ({frozen_4b_b2_bm25:.1f}%)")
    ax1.scatter([4.0], [g2b_4b_bm25], marker="P", s=82, color=C_RED, edgecolor="black", lw=0.6, zorder=6,
                label=f"Qwen3.5-4B G2b LoRA K=20 2-rd dev ({g2b_4b_bm25:.1f}%)")
    ax1.scatter([0.8], [scry_rb_bm25], marker="*", s=220, color=C_TEAL, edgecolor="black", lw=0.7, zorder=7,
                label=f"Scry-0.8B K=20 2-rd dev ({scry_rb_bm25:.1f}%, 41.2 ms)")
    if scry_sealed_bm25 is not None:
        ax1.scatter([0.8], [scry_sealed_bm25], marker="D", s=62, color=C_PURPLE, edgecolor="black", lw=0.6, zorder=8,
                    label=f"Scry-0.8B-Omni sealed N=2,643 ({scry_sealed_bm25:.1f}%)")
    ax1.annotate(
        f"Like-for-like K=20 2-rd (dev):\n+{scry_rb_bm25 - frozen_4b_b2_bm25:.1f} pp vs. Frozen 4B B2\n+{scry_rb_bm25 - g2b_4b_bm25:.1f} pp vs. 4B G2b LoRA",
        xy=(0.8, scry_rb_bm25), xytext=(1.28, 72.5),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
        fontsize=6.9, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_TEAL, lw=0.6, alpha=0.92),
    )
    ax1.annotate(
        "Frozen 9B A1:\nWrite > Read",
        xy=(9.0, w2_write[-1] - 0.5), xytext=(5.2, 29.8),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1, connectionstyle="arc3,rad=-0.12"),
        fontsize=6.8, color=C_ORANGE,
    )
    ax1.set_xscale("log")
    ax1.set_xticks(sizes)
    ax1.set_xticklabels(["0.8B", "2B", "4B", "9B"])
    ax1.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax1.set_xlim(0.65, 11.2)
    ax1.set_ylim(2, 92)
    ax1.set_xlabel("Controller Parameter Scale (log scale)")
    ax1.set_ylabel("2Wiki Open-Corpus Chain Recall (%)")
    ax1.set_title("(A) Breaking the Frozen Prefill Wall at 0.8B")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=5.9, markerscale=0.68, labelspacing=0.35)

    x = np.arange(len(models))
    w = 0.20
    ax2.bar(x - 1.5 * w, d50_st, width=w, color=C_LIGHT_GRAY, edgecolor="#444", lw=0.5, label="d=50 Stuff Top-50")
    ax2.bar(x - 0.5 * w, d50_sc, width=w, color=C_NAVY, edgecolor="#222", lw=0.5, label="d=50 + Scry-0.8B (9.7–10.1x tok / 12.3x net)")
    ax2.bar(x + 0.5 * w, rb_st, width=w, color="#F5CBA7", edgecolor="#6E2C00", lw=0.5, label="~398.5K Stuff Top-20")
    ax2.bar(x + 1.5 * w, rb_sc, width=w, color=C_TEAL, edgecolor="#0B5345", lw=0.5, label="~398.5K + Scry-0.8B (2-rd, 41.2 ms solo)")

    for i in range(len(models)):
        ax2.text(x[i] - 0.5 * w, d50_sc[i] + 0.9, f"+{d50_sc[i] - d50_st[i]:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_NAVY)
        ax2.text(x[i] + 1.5 * w, rb_sc[i] + 0.9, f"+{rb_sc[i] - rb_st[i]:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_TEAL)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in models])
    ax2.set_ylim(0, 56)
    ax2.set_ylabel("Frozen Answerer Exact Match (%)")
    ax2.set_title("(B) Front-End Gain Across Five Frozen LLMs")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8, ncol=1)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig1_hero_overview")


def make_fig2_mechanism_order() -> None:
    s0_d = load_scry_bundle("stage0_diagnostics")
    s1_d = load_scry_bundle("stage1_diagnostics")
    assert s0_d and s1_d
    s1_arms = s1_d.get_raw("stage1_summary")["arms"]
    s0_oi = s0_d.get_raw("stage0_summary")["order_invariance"]

    def _vals(arm_key: str) -> List[float]:
        a = s1_arms[arm_key]
        m = a["regime_a"]["musique_dev"]["retrieval"]
        return [
            m["by_hop"]["2_hop"]["chain_recall_k_gold_pct"],
            m["by_hop"]["3_4_hop"]["chain_recall_k_gold_pct"],
            a["regime_a"]["2wiki_dev"]["retrieval"]["chain_recall_k_gold_pct"],
            a["regime_b"]["bm25"]["turn2_always_chain_pct"],
        ]

    cats = ["MuSiQue\n2-Hop", "MuSiQue\n3–4 Hop", "2Wiki\nZero-Shot", "~398.5K BM25\nOpen-Corpus"]
    v_pw = _vals("pairwise_seed42")
    v_bd = _vals("blockdiag_seed42")
    v_std = _vals("standard_seed42")
    v_qr = _vals("qrepeat_seed42")
    v_bi = _vals("qrepeat_bidir_seed42")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.75), gridspec_kw={"width_ratios": [1.15, 1.0]})

    x = np.arange(len(cats))
    w = 0.155
    series = [
        ("Pairwise-CE (no cross-cand; 1-rd open)", v_pw, C_LIGHT_GRAY),
        ("FullAttn block_diag_flex", v_bd, C_RED),
        ("Scry standard (bs=1)", v_std, C_ORANGE),
        ("Scry qrepeat (bs=1)", v_qr, C_NAVY),
        ("Scry qrepeat (bs=2 bidir)", v_bi, C_TEAL),
    ]
    for j, (lbl, vals, col) in enumerate(series):
        off = (j - 2) * w
        ax1.bar(x + off, vals, width=w, color=col, edgecolor="#222", lw=0.45, label=lbl)

    ax1.text(x[3] - 2 * w, v_pw[3] + 1.2, "1-rd", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#555")

    for i in range(len(cats)):
        diff = v_bd[i] - v_std[i]
        y_top = max(v_pw[i], v_bd[i], v_std[i]) + 2.8
        ax1.annotate(
            f"{diff:.1f} pp",
            xy=(x[i] - w, v_bd[i] + 0.6),
            xytext=(x[i] - 1.35 * w, y_top),
            ha="center",
            va="bottom",
            fontsize=6.6,
            fontweight="bold",
            color=C_RED,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=C_RED, lw=0.45, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=C_RED, lw=0.65),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Chain Recall (%)")
    ax1.set_title("(A) Blocking 6 FullAttn Layers Collapses Chaining (Seed 42)")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=6.6)

    def _s1_oi_mean(prefix: str, ds: str) -> tuple[float, float]:
        hfs = [s1_arms[f"{prefix}{s}"]["order_invariance"][ds]["chain_hit_flip_rate_k_gold_pct"] for s in (42, 43, 44)]
        gaps = [s1_arms[f"{prefix}{s}"]["order_invariance"][ds]["directional_split"]["abs_gap_k_gold_pp"] for s in (42, 43, 44)]
        return float(np.mean(hfs)), float(np.mean(gaps))

    oi_entries = [
        ("jina-v3\n(0.6B)", s0_oi["order_invariance_musique_dev_jina_reranker_v3"]["chain_hit_flip_rate_k_gold_pct"],
         s0_oi["order_invariance_musique_dev_jina_reranker_v3"]["directional_split"]["abs_gap_k_gold_pp"],
         s0_oi["order_invariance_2wiki_dev_jina_reranker_v3"]["directional_split"]["abs_gap_k_gold_pp"]),
        ("4B B2\n(frozen)", s0_oi["order_invariance_musique_dev_qwen35_4b_frozen_b2"]["chain_hit_flip_rate_k_gold_pct"],
         s0_oi["order_invariance_musique_dev_qwen35_4b_frozen_b2"]["directional_split"]["abs_gap_k_gold_pp"],
         s0_oi["order_invariance_2wiki_dev_qwen35_4b_frozen_b2"]["directional_split"]["abs_gap_k_gold_pp"]),
        ("Scry std\n(bs=1)", *_s1_oi_mean("standard_seed", "musique_dev"), _s1_oi_mean("standard_seed", "2wiki_dev")[1]),
        ("Scry qr\n(bs=1)", *_s1_oi_mean("qrepeat_seed", "musique_dev"), _s1_oi_mean("qrepeat_seed", "2wiki_dev")[1]),
        ("Scry qr\n(bidir)", *_s1_oi_mean("qrepeat_bidir_seed", "musique_dev"), _s1_oi_mean("qrepeat_bidir_seed", "2wiki_dev")[1]),
    ]
    xb = np.arange(len(oi_entries))
    wb = 0.25
    ax2.bar(xb - wb, [e[1] for e in oi_entries], width=wb, color=C_NAVY, edgecolor="#222", lw=0.45, label="MuSiQue 3-Shuffle Hit Flip (%)")
    ax2.bar(xb, [e[2] for e in oi_entries], width=wb, color=C_ORANGE, edgecolor="#222", lw=0.45, label="MuSiQue |B→A − A→B| Gap (pp)")
    ax2.bar(xb + wb, [e[3] for e in oi_entries], width=wb, color=C_TEAL, edgecolor="#222", lw=0.45, label="2Wiki |B→A − A→B| Gap (pp)")

    ax2.set_xticks(xb)
    ax2.set_xticklabels([e[0] for e in oi_entries])
    ax2.set_ylim(0, 42)
    ax2.set_ylabel("Instability (%) / Directional Gap (pp)")
    ax2.set_title("(B) Zero-Retraining bs=2 Bidir Cuts Order Bias")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig2_mechanism_order")


def make_fig3_transfer_pareto() -> None:
    s1_rb = load_scry_bundle("stage1_regime_b")
    s2_c = load_scry_bundle("stage2_code_c2_diag")
    dc = load_scry_bundle("dev_controls", optional=True)
    assert s1_rb and s2_c

    t2a = s2_c.get_raw("stage2_summary")["cross_answerer"]
    idx = {(v["answerer_tag"], v["dataset"], v["arm"]): v["summary"] for v in t2a.values()}

    ld50 = None
    if dc is not None and "latency_d50_bs1_e2e" in dc:
        ld50 = dc.get_raw("latency_d50_bs1_e2e")
    elif "latency_d50_bs1_e2e" in s2_c:
        ld50 = s2_c.get_raw("latency_d50_bs1_e2e")

    models = [
        ("qwen35_4b", "Qwen3.5-4B"),
        ("mistral_7b", "Mistral-7B"),
        ("llama31_8b", "Llama-3.1-8B"),
        ("qwen35_9b", "Qwen3.5-9B"),
        ("qwen4_35b_a3b", "Qwen4-35B"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.75), gridspec_kw={"width_ratios": [1.1, 1.0]})

    x = np.arange(len(models))
    w = 0.25
    em_st = [idx[(m, "musique_dev_d50", "stuff_top50")]["e2e_em_pct"] for m, _ in models]
    em_ji = [idx[(m, "musique_dev_d50", "jina_reranker_v3")]["e2e_em_pct"] for m, _ in models]
    em_sc = [idx[(m, "musique_dev_d50", "scry_0_8b_bs1")]["e2e_em_pct"] for m, _ in models]
    if ld50 is not None and "answerers" in ld50:
        spd_lbl = "bs=1"
        spd = [float(ld50["answerers"][m]["arms"]["scry_qrepeat_bs1"]["speedup_vs_stuff_top50_med_x"]) for m, _ in models]
        title_a = "(A) MuSiQue d=50 Transfer & Matched bs=1 Speedup"
    else:
        spd_lbl = "batch"
        spd = [idx[(m, "musique_dev_d50", "stuff_top50")]["mean_total_ms"] / idx[(m, "musique_dev_d50", "scry_0_8b_bs1")]["mean_total_ms"] for m, _ in models]
        title_a = "(A) MuSiQue d=50 Transfer & Batch-Amortized Speedup"

    ax1.bar(x - w, em_st, width=w, color=C_LIGHT_GRAY, edgecolor="#333", lw=0.45, label="Stuff Top-50 (6.6K toks)")
    ax1.bar(x, em_ji, width=w, color=C_ORANGE, edgecolor="#333", lw=0.45, label="jina-reranker-v3 (k=4)")
    ax1.bar(x + w, em_sc, width=w, color=C_NAVY, edgecolor="#222", lw=0.45, label="Scry-0.8B bs=1 (9.7–10.1x tok / 12.3x net)")
    for i in range(len(models)):
        spd_tag = "speedup" if spd_lbl == "bs=1" else f"{spd_lbl} spd"
        ax1.text(x[i] + w, em_sc[i] + 0.9, f"{spd[i]:.1f}x\n{spd_tag}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_NAVY)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in models], rotation=12)
    ax1.set_ylim(0, 58)
    ax1.set_ylabel("MuSiQue d=50 Exact Match (%)")
    ax1.set_title(title_a)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8)

    budgets = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    b_pct = [100.0 * b for b in budgets]
    bm_routed, bm_rand = [], []
    bg_routed, bg_rand = [], []
    for bi in range(len(budgets)):
        bm_routed.append(float(np.mean([
            s1_rb.get_summary(f"scry_0.8b_qrepeat_seed{s}/eval/regime_b_bm25_scry_0_8b_qrepeat_seed{s}")["routing_curve"]["curve"][bi]["routed_chain_pct"]
            for s in (42, 43, 44)
        ])))
        bm_rand.append(float(np.mean([
            s1_rb.get_summary(f"scry_0.8b_qrepeat_seed{s}/eval/regime_b_bm25_scry_0_8b_qrepeat_seed{s}")["routing_curve"]["curve"][bi]["random_expected_chain_pct"]
            for s in (42, 43, 44)
        ])))
        bg_routed.append(float(np.mean([
            s1_rb.get_summary(f"scry_0.8b_qrepeat_seed{s}/eval/regime_b_bge_m3_scry_0_8b_qrepeat_seed{s}")["routing_curve"]["curve"][bi]["routed_chain_pct"]
            for s in (42, 43, 44)
        ])))
        bg_rand.append(float(np.mean([
            s1_rb.get_summary(f"scry_0.8b_qrepeat_seed{s}/eval/regime_b_bge_m3_scry_0_8b_qrepeat_seed{s}")["routing_curve"]["curve"][bi]["random_expected_chain_pct"]
            for s in (42, 43, 44)
        ])))

    ax2.plot(b_pct, bm_routed, "-o", color=C_NAVY, lw=2.0, ms=4.5, label="BM25 + Scry Head-2 Routing")
    ax2.plot(b_pct, bm_rand, "--", color=C_NAVY, lw=1.2, alpha=0.55, label="BM25 Random Escalation")
    ax2.plot(b_pct, bg_routed, "-s", color=C_TEAL, lw=2.0, ms=4.5, label="BGE-M3 + Scry Head-2 Routing")
    ax2.plot(b_pct, bg_rand, "--", color=C_TEAL, lw=1.2, alpha=0.55, label="BGE-M3 Random Escalation")

    gain_bm = float(np.mean([
        s1_rb.get_summary(f"scry_0.8b_qrepeat_seed{s}/eval/regime_b_bm25_scry_0_8b_qrepeat_seed{s}")["routing_curve"]["curve"][5]["gain_vs_random_chain_pp"]
        for s in (42, 43, 44)
    ]))
    gain_bg = float(np.mean([
        s1_rb.get_summary(f"scry_0.8b_qrepeat_seed{s}/eval/regime_b_bge_m3_scry_0_8b_qrepeat_seed{s}")["routing_curve"]["curve"][5]["gain_vs_random_chain_pp"]
        for s in (42, 43, 44)
    ]))
    ax2.annotate(
        f"50% budget (Dev 3-Seed):\n+{gain_bm + 1e-6:.1f} pp (BM25)\n+{gain_bg + 1e-6:.1f} pp (BGE-M3)",
        xy=(50.0, bm_routed[5]), xytext=(55.0, 38.0),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.2),
        fontsize=7.3, fontweight="bold", color=C_NAVY,
    )
    ax2.scatter([100.0], [bm_routed[-1]], marker="*", s=160, color=C_ORANGE, edgecolor="black", lw=0.6, zorder=6)
    ax2.annotate("always-escalate\n(41.15 ms solo)", xy=(100.0, bm_routed[-1]), xytext=(63.0, bm_routed[-1] + 2.2),
                 fontsize=7.1, color=C_ORANGE, fontweight="bold")

    ax2.set_xlim(-2, 104)
    ax2.set_ylim(18, 78)
    ax2.set_xlabel("Turn-2 Escalation Budget (%)")
    ax2.set_ylabel("~398.5K Open-Corpus Chain Recall (%)")
    ax2.set_title("(B) Head-2 Sufficiency Escalation Curve (2Wiki Dev)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig3_transfer_pareto")


def make_fig4_appendix_hybrid_gdn() -> None:
    b1f2 = load_frozen_result("phase2/exp_b1_f2_eviction_state_only.json")["f2"]["by_kappa"]["kappa_1.0"]
    a3 = load_frozen_result("phase2/exp_a3_gdn_read.json")["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.5))

    lens = list(b1f2["by_len"].keys())
    toks = [b1f2["by_len"][k]["mean_doc_toks"] for k in lens]
    full_kv = [b1f2["by_len"][k]["full_kv_em_pct"] for k in lens]
    st_only = [b1f2["by_len"][k]["state_only_em_pct"] for k in lens]
    floor = b1f2["no_doc_floor_em_pct"]

    x1 = np.arange(len(lens))
    ax1.bar(x1 - 0.18, full_kv, width=0.35, color=C_NAVY, label="Full KV (25% FullAttn + 75% GDN)")
    ax1.bar(x1 + 0.18, st_only, width=0.35, color=C_RED, label="GDN State-Only (FullAttn KV zeroed)")
    ax1.axhline(floor, color=C_GRAY, ls="--", lw=1.2, label=f"No-Document Closed-Book Floor ({floor:.1f}%)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"{k}\n(~{int(round(t))} tok)" for k, t in zip(lens, toks)])
    ax1.set_ylim(0, 75)
    ax1.set_ylabel("Verbatim Lookup EM (%)")
    ax1.set_title("(A) F2: Verbatim Look-Back Lives Strictly in FullAttn")
    ax1.legend(loc="upper right", fontsize=7.2)

    x2 = np.arange(len(ALL_QWEN35_TAGS))
    w = 0.25
    gdn_only = [a3[t]["cells"]["2wiki"]["arms"]["gdn_only"]["chain_full_pct"] for t in ALL_QWEN35_TAGS]
    attn_only = [a3[t]["cells"]["2wiki"]["arms"]["attn_only"]["chain_full_pct"] for t in ALL_QWEN35_TAGS]
    both = [a3[t]["cells"]["2wiki"]["arms"]["attn_plus_gdn"]["chain_full_pct"] for t in ALL_QWEN35_TAGS]

    ax2.bar(x2 - w, gdn_only, width=w, color=C_ORANGE, label="GDN Adjoint Only")
    ax2.bar(x2, attn_only, width=w, color=C_NAVY, label="FullAttn Only")
    ax2.bar(x2 + w, both, width=w, color=C_TEAL, label="FullAttn + GDN Adjoint")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["0.8B", "2B", "4B", "9B"])
    ax2.set_ylim(0, 52)
    ax2.set_ylabel("2Wiki Chain Recall (%)")
    ax2.set_title("(B) A3: Exact Backward GDN Adjoint vs FullAttn (N=500)")
    ax2.legend(loc="upper left", fontsize=7.2)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig4_appendix_hybrid_gdn")


def make_readme_hero_sota() -> None:
    s0_r = load_scry_bundle("stage0_routing")
    s0_d = load_scry_bundle("stage0_diagnostics")
    s1_qr = load_scry_bundle("stage1_routing_qrepeat")
    s1_oth = load_scry_bundle("stage1_routing_other")
    s1_d = load_scry_bundle("stage1_diagnostics")
    dc = load_scry_bundle("dev_controls", optional=True)
    s3_r = load_scry_bundle("stage3_routed", optional=True)
    s3_a = load_scry_bundle("stage3_answerers", optional=True)
    gold = load_gold_answers()
    assert s0_r and s0_d and s1_qr and s1_oth and s1_d

    s0_lat = s0_d.get_raw("stage0_summary")["latency_ms"]
    s1_arms = s1_d.get_raw("stage1_summary")["arms"]

    def _s0_avg(arm_key: str) -> float:
        m = float(s0_r.get_summary(f"musique_dev_{arm_key}")["chain_recall_k_gold_pct"])
        w = float(s0_r.get_summary(f"2wiki_dev_{arm_key}")["chain_recall_k_gold_pct"])
        return 0.5 * (m + w)

    def _s1_3seed_avg(bundle: Any, tmpl: str, sub: str, suf: str) -> float:
        vals = []
        for s in (42, 43, 44):
            base = tmpl.format(s=s)
            arm = base.replace(".", "_") + suf
            m = float(bundle.get_summary(f"{base}/{sub}/musique_dev_{arm}")["chain_recall_k_gold_pct"])
            w = float(bundle.get_summary(f"{base}/{sub}/2wiki_dev_{arm}")["chain_recall_k_gold_pct"])
            vals.append(0.5 * (m + w))
        return float(np.mean(vals))

    bge_ms, bge_rec = float(s0_lat["bge_reranker_v2_m3_bs20_eager"]["med_ms"]), _s0_avg("bge_reranker_v2_m3")
    jina_ms, jina_rec = float(s0_lat["jina_reranker_v3_eager"]["med_ms"]), _s0_avg("jina_reranker_v3")
    b2_ms, b2_rec = float(s0_lat["frozen_4b_b2_eager"]["med_ms"]), _s0_avg("qwen35_4b_frozen_b2")
    dec4_ms, dec4_rec = float(s0_lat["decoded_listwise_4b_compiled"]["med_ms"]), _s0_avg("decoded_listwise_qwen3_5-4b_eager")
    pw_ms, pw_rec = float(s1_arms["pairwise_seed42"]["latency"]["eager"]["med_ms"]), _s1_3seed_avg(s1_oth, "pairwise_ce_0.8b_seed{s}", "eval", "")
    qr_ms, qr_rec = float(s1_arms["qrepeat_seed42"]["latency"]["eager"]["med_ms"]), _s1_3seed_avg(s1_qr, "scry_0.8b_qrepeat_seed{s}", "eval", "")
    bi_ms, bi_rec = float(s1_arms["qrepeat_bidir_seed42"]["latency"]["eager"]["med_ms"]), _s1_3seed_avg(s1_qr, "scry_0.8b_qrepeat_seed{s}", "eval_bidir", "_bidir")

    dsft_rec, dsft_eager_ms, dsft_comp_ms = None, None, None
    if dc is not None and "decoded_sft_0.8b_seed42/eval/decoded_sft_eval_summary" in dc:
        ds = dc.get_raw("decoded_sft_0.8b_seed42/eval/decoded_sft_eval_summary")
        dsft_rec = 0.5 * (
            float(ds["regime_a_musique_dev"]["chain_recall_k_gold_pct"])
            + float(ds["regime_a_2wiki_dev"]["chain_recall_k_gold_pct"])
        )
        if "decoded_sft_0.8b_seed42/latency_decoded_sft" in dc:
            la = dc.get_raw("decoded_sft_0.8b_seed42/latency_decoded_sft")["arms"]
            dsft_eager_ms = float(la["musique_d20_eager"]["summary"]["med_ms"])
            dsft_comp_ms = float(la["musique_d20_compiled"]["summary"]["med_ms"])

    assert s3_r and s3_a and "reserve_half2" in gold
    g_s3 = gold["reserve_half2"]

    def _s3_metrics(r_key: str, a_key: str, use_t2: bool = False) -> tuple[float, float]:
        hk = "turn2_chain_hit" if use_t2 else "final_chain_hit"
        ch = 100.0 * float(np.mean([int(x[hk]) for x in s3_r.get_items(f"routed/{r_key}")]))
        em = 100.0 * float(
            np.mean([compute_em_and_f1(str(x.get("pred_ans", "")), g_s3[str(x["item_id"])])[0] for x in s3_a.get_items(f"answerer/{a_key}")])
        )
        return ch, em

    sealed_bars = [
        ("Pairwise-CE-0.8B\n(1-round, matched)", *_s3_metrics("routed_s3_bm25_pairwise_ce_omni", "s3_qwen35_4b_bm25_pairwise_ce_omni"), False),
        ("jina-reranker-v3\n(1-round listwise)", *_s3_metrics("routed_s3_bm25_jina_reranker_v3", "s3_qwen35_4b_bm25_jina_reranker_v3"), False),
        ("jina-reranker-v3\n(2-round PRF, 56 ms)", *_s3_metrics("routed_s3_bm25_jina_reranker_v3_2round_prf", "s3_qwen35_4b_bm25_jina_reranker_v3_2round_prf"), False),
        ("Frozen Qwen3.5-4B\n(AdaSparse-IDF)", *_s3_metrics("routed_s3_bm25_frozen_4b_wave3_adasparse", "s3_qwen35_4b_bm25_frozen_4b_wave3_adasparse"), False),
        ("Scry-0.8B-Omni W4/W8\n(533 MiB GPTQ)", *_s3_metrics("routed_s3_bm25_scry_omni_int4_bs1", "s3_qwen35_4b_bm25_scry_omni_int4_bs1_always_escalate", use_t2=True), True),
        ("Scry-0.8B-Omni BF16\n(2-round, 41.2 ms)", *_s3_metrics("routed_s3_bm25_scry_omni_bf16_bs1", "s3_qwen35_4b_bm25_scry_omni_bf16_bs1_always_escalate", use_t2=True), True),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.1), facecolor="#FFFFFF", gridspec_kw={"width_ratios": [1.05, 1.0]}
    )

    ax1.set_xscale("log")
    ax1.set_xlim(11.5, 275)
    ax1.set_ylim(18, 86)

    ax1.scatter([bge_ms], [bge_rec], s=75, color=C_GRAY, marker="o", edgecolor="#222", lw=0.7, zorder=4)
    ax1.text(bge_ms * 1.11, bge_rec - 0.5, f"bge-reranker-v2-m3 (0.6B)\n{bge_ms:.1f} ms | {bge_rec:.1f}%",
             fontsize=7.5, color="#333", va="center", ha="left")

    ax1.scatter([jina_ms], [jina_rec], s=80, color=C_GRAY, marker="s", edgecolor="#222", lw=0.7, zorder=4)
    ax1.text(jina_ms * 1.11, jina_rec - 1.0, f"jina-reranker-v3 (0.6B)\n{jina_ms:.1f} ms | {jina_rec:.1f}%",
             fontsize=7.5, color="#333", va="top", ha="left")

    ax1.scatter([pw_ms], [pw_rec], s=75, color=C_GRAY, marker="D", edgecolor="#222", lw=0.7, zorder=4)
    ax1.text(pw_ms * 1.11, pw_rec + 1.2, f"Pairwise-CE-0.8B\n{pw_ms:.1f} ms | {pw_rec:.1f}%",
             fontsize=7.5, color="#333", va="bottom", ha="left")

    ax1.scatter([b2_ms], [b2_rec], s=82, color=C_GRAY, marker="^", edgecolor="#222", lw=0.7, zorder=4)
    ax1.text(b2_ms * 1.10, b2_rec - 0.3, f"Frozen 4B (B2)\n{b2_ms:.1f} ms | {b2_rec:.1f}%",
             fontsize=7.5, color="#333", va="center", ha="left")

    if dsft_rec is not None and dsft_eager_ms is not None and dsft_comp_ms is not None:
        ax1.plot([dsft_comp_ms, dsft_eager_ms], [dsft_rec, dsft_rec], color=C_ORANGE, lw=1.5, ls=":", zorder=3)
        ax1.scatter([dsft_comp_ms], [dsft_rec], s=85, color=C_ORANGE, marker="P", edgecolor="#222", lw=0.7, zorder=4)
        ax1.scatter([dsft_eager_ms], [dsft_rec], s=85, color=C_ORANGE, marker="P", edgecolor="#222", lw=0.7, zorder=4)
        mid_x = float(np.sqrt(dsft_comp_ms * dsft_eager_ms))
        ax1.text(mid_x, dsft_rec + 2.6,
                 f"Decoded-SFT-0.8B (matched)\n{dsft_comp_ms:.0f} ms compiled / {dsft_eager_ms:.0f} ms eager | {dsft_rec:.1f}%",
                 fontsize=7.4, color=C_ORANGE, fontweight="bold", ha="center", va="bottom")

    ax1.scatter([dec4_ms], [dec4_rec], s=82, color=C_RED, marker="v", edgecolor="#222", lw=0.7, zorder=4)
    ax1.text(dec4_ms * 0.96, dec4_rec - 2.8, f"Zero-Shot Decoded 4B\n{dec4_ms:.0f} ms compiled | {dec4_rec:.1f}%",
             fontsize=7.4, color=C_RED, ha="right", va="top")

    ax1.scatter([qr_ms], [qr_rec], s=220, color=C_TEAL, marker="*", edgecolor="#111", lw=0.8, zorder=6)
    ax1.annotate(
        f"Scry-0.8B (bs=1)\n{qr_ms:.1f} ms | {qr_rec:.1f}%",
        xy=(qr_ms, qr_rec), xytext=(qr_ms * 1.25, qr_rec - 4.0),
        arrowprops=dict(arrowstyle="-", color=C_TEAL, lw=0.9),
        fontsize=8.0, fontweight="bold", color=C_TEAL, ha="left", va="center",
    )

    ax1.scatter([bi_ms], [bi_rec], s=230, color=C_NAVY, marker="*", edgecolor="#111", lw=0.8, zorder=6)
    ax1.annotate(
        f"Scry-0.8B (bidir)\n{bi_ms:.1f} ms | {bi_rec:.1f}%",
        xy=(bi_ms, bi_rec), xytext=(bi_ms * 1.25, bi_rec + 2.8),
        arrowprops=dict(arrowstyle="-", color=C_NAVY, lw=0.9),
        fontsize=8.0, fontweight="bold", color=C_NAVY, ha="left", va="center",
    )

    ax1.set_xticks([15, 20, 30, 50, 70, 100, 180])
    ax1.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax1.set_xlabel("Single-Query Controller Latency (ms, log scale)")
    ax1.set_ylabel("Multi-Hop Chain Recall (%)\nMean of MuSiQue & Zero-Shot 2Wiki")
    ax1.set_title("(A) Single-Round Speed vs. Multi-Hop Recall (d = 20)")

    y = np.arange(len(sealed_bars))
    h = 0.35
    for idx_b, (lbl, ch, em, is_scry) in enumerate(sealed_bars):
        c_ch = C_NAVY if (is_scry and "BF16" in lbl) else (C_TEAL if is_scry else C_GRAY)
        c_em = "#7FB3D5" if (is_scry and "BF16" in lbl) else ("#76D7C4" if is_scry else C_LIGHT_GRAY)
        ec_b = "#111" if is_scry else "#444"
        lw_b = 0.8 if is_scry else 0.5
        ax2.barh(idx_b + h / 2, ch, height=h, color=c_ch, edgecolor=ec_b, lw=lw_b, zorder=3,
                 label="Chain Recall (%)" if idx_b == len(sealed_bars) - 1 else None)
        ax2.barh(idx_b - h / 2, em, height=h, color=c_em, edgecolor=ec_b, lw=lw_b, zorder=3,
                 label="Frozen Qwen3.5-4B EM (%)" if idx_b == len(sealed_bars) - 1 else None)
        fw = "bold" if is_scry else "normal"
        ax2.text(ch + 1.0, idx_b + h / 2, f"{ch:.1f}%", va="center", ha="left", fontsize=7.9, fontweight=fw, color="#111")
        ax2.text(em + 1.0, idx_b - h / 2, f"{em:.1f}% EM", va="center", ha="left", fontsize=7.4, fontweight=fw, color="#333")

    ax2.set_yticks(y)
    ax2.set_yticklabels([b[0] for b in sealed_bars], fontsize=7.9)
    for tick_lbl, b in zip(ax2.get_yticklabels(), sealed_bars):
        if b[3]:
            tick_lbl.set_fontweight("bold")

    ax2.set_xlim(0, 88)
    ax2.set_xlabel("Held-Out Test Score (%) on 398.5K-Passage 2Wiki Corpus")
    ax2.set_title("(B) Two-Round Open-Corpus Retrieval (N = 2,643)")
    ax2.grid(True, axis="x", alpha=0.28, ls="--")
    ax2.grid(False, axis="y")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.6)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "readme_hero_sota.png", dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    make_fig1_hero_overview()
    make_fig2_mechanism_order()
    make_fig3_transfer_pareto()
    make_fig4_appendix_hybrid_gdn()
    make_readme_hero_sota()
    print(f"Generated {len(list(FIG_DIR.glob('*.pdf')))} vector figures (PDF/SVG/PNG) + README hero PNG in {FIG_DIR}")


if __name__ == "__main__":
    main()
