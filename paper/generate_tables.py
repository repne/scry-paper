#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_PAPER_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PAPER_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scry.artifacts import load_frozen_result, load_gold_answers, load_scry_bundle
from scry.config import ALL_QWEN35_TAGS, WAVE3_MODEL_TAGS
from scry.eval.metrics import (
    compute_auroc,
    compute_ece,
    compute_em_and_f1,
    paired_binary_noninferiority,
    select_dynamic_indices,
    select_topk_indices,
)

TABLES_DIR = _PAPER_DIR / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def _fmt_pm(mean: float, std: float, dec: int = 1) -> str:
    return f"{mean:.{dec}f}$\\pm${std:.{dec}f}"


def _write_tex(name: str, body: str) -> None:
    (TABLES_DIR / name).write_text(body.strip() + "\n", encoding="utf-8")


def _recompute_em(items: List[Dict[str, Any]], gold_map: Dict[str, List[str]]) -> Tuple[float, List[int]]:
    hits = [compute_em_and_f1(str(it.get("pred_ans", "")), gold_map[str(it["item_id"])])[0] for it in items]
    return 100.0 * sum(hits) / len(hits), hits


def _recompute_routing(
    items: List[Dict[str, Any]],
    tau_sel: float = 0.002,
    use_stored_dynamic: bool = False,
) -> Dict[str, Any]:
    ch_kg, ch_k4, ch_dyn, ch_34 = [], [], [], []
    f1_dyn, es_dyn = [], []
    for it in items:
        scores = it["scores"]
        probs = it.get("probs")
        gold = set(int(i) for i in it["gold_indices"])
        sk = select_topk_indices(scores, len(gold))
        s4 = select_topk_indices(scores, 4)
        if use_stored_dynamic and it.get("selected_dynamic") is not None:
            sd = [int(i) for i in it["selected_dynamic"]]
        else:
            sd = select_dynamic_indices(scores, probs, tau_sel=tau_sel, min_k=2, max_k=4) if probs is not None else s4
        hkg = int(gold.issubset(sk))
        ch_kg.append(hkg)
        ch_k4.append(int(gold.issubset(s4)))
        ch_dyn.append(int(gold.issubset(sd)))
        if int(it.get("n_hops", len(gold))) >= 3:
            ch_34.append(hkg)
        s_set = set(sd)
        inter = len(gold & s_set)
        prec = inter / len(s_set) if s_set else 0.0
        rec = inter / len(gold) if gold else 0.0
        f1_dyn.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
        es_dyn.append(int(s_set == gold))
    n = len(items)
    return {
        "kg": 100.0 * sum(ch_kg) / n,
        "k4": 100.0 * sum(ch_k4) / n,
        "dyn": 100.0 * sum(ch_dyn) / n,
        "kg34": (100.0 * sum(ch_34) / len(ch_34)) if ch_34 else 0.0,
        "f1_dyn": 100.0 * sum(f1_dyn) / n,
        "es_dyn": 100.0 * sum(es_dyn) / n,
        "hits_kg": ch_kg,
        "hits_34": ch_34,
    }


def build_table1_regime_a(macros: Dict[str, str]) -> None:
    gold = load_gold_answers()
    s0_r = load_scry_bundle("stage0_routing")
    s0_a = load_scry_bundle("stage0_answerers")
    s0_d = load_scry_bundle("stage0_diagnostics")
    s1_qr = load_scry_bundle("stage1_routing_qrepeat")
    s1_oth = load_scry_bundle("stage1_routing_other")
    s1_a = load_scry_bundle("stage1_answerers")
    s1_d = load_scry_bundle("stage1_diagnostics")
    s2_om = load_scry_bundle("stage2_omni_qa")
    s2_c = load_scry_bundle("stage2_code_c2_diag")
    dc = load_scry_bundle("dev_controls", optional=True)
    assert s0_r and s0_a and s0_d and s1_qr and s1_oth and s1_a and s1_d and s2_om and s2_c

    s0_lat = s0_d.get_raw("stage0_summary")["latency_ms"]
    s1_arms = s1_d.get_raw("stage1_summary")["arms"]
    s2_lat = s2_c.get_raw("stage2_summary")["latency_d20_d50_ms"]

    def s0_row(label: str, arm_key: str, lat_str: str) -> str:
        msq = _recompute_routing(s0_r.get_items(f"musique_dev_{arm_key}"))
        tw = _recompute_routing(s0_r.get_items(f"2wiki_dev_{arm_key}"))
        hp = _recompute_routing(s0_r.get_items(f"hotpotqa_val_{arm_key}"))
        em4_m, _ = _recompute_em(s0_a.get_items(f"ans_4b_musique_dev_{arm_key}_k4"), gold["musique_dev"])
        em9_m, _ = _recompute_em(s0_a.get_items(f"ans_9b_musique_dev_{arm_key}_k4"), gold["musique_dev"])
        em4_w, _ = _recompute_em(s0_a.get_items(f"ans_4b_2wiki_dev_{arm_key}_k4"), gold["2wiki_dev"])
        em9_w, _ = _recompute_em(s0_a.get_items(f"ans_9b_2wiki_dev_{arm_key}_k4"), gold["2wiki_dev"])
        return (
            f"{label} & {msq['kg']:.1f} & {msq['kg34']:.1f} & {em4_m:.1f} / {em9_m:.1f} & "
            f"{tw['kg']:.1f} & {em4_w:.1f} / {em9_w:.1f} & {hp['kg']:.1f} & {lat_str} \\\\"
        )

    def s1_3seed_row(
        label: str,
        bundle: Any,
        dir_tmpl: str,
        sub: str,
        suffix: str,
        lat_ms: float,
        bold: bool = False,
    ) -> Tuple[str, Dict[str, float]]:
        m_all, m_34, m_e4, m_e9, w_all, w_e4, w_e9, h_all = [], [], [], [], [], [], [], []
        for s in (42, 43, 44):
            base = dir_tmpl.format(seed=s)
            arm = base.replace(".", "_") + suffix
            rm = _recompute_routing(bundle.get_items(f"{base}/{sub}/musique_dev_{arm}"))
            rw = _recompute_routing(bundle.get_items(f"{base}/{sub}/2wiki_dev_{arm}"))
            rh = _recompute_routing(bundle.get_items(f"{base}/{sub}/hotpotqa_val_{arm}"))
            e4m, _ = _recompute_em(s1_a.get_items(f"{base}/{sub}/musique_dev_{arm}_ans_qwen3_5_4b"), gold["musique_dev"])
            e9m, _ = _recompute_em(s1_a.get_items(f"{base}/{sub}/musique_dev_{arm}_ans_qwen3_5_9b"), gold["musique_dev"])
            e4w, _ = _recompute_em(s1_a.get_items(f"{base}/{sub}/2wiki_dev_{arm}_ans_qwen3_5_4b"), gold["2wiki_dev"])
            e9w, _ = _recompute_em(s1_a.get_items(f"{base}/{sub}/2wiki_dev_{arm}_ans_qwen3_5_9b"), gold["2wiki_dev"])
            m_all.append(rm["kg"]); m_34.append(rm["kg34"])
            m_e4.append(e4m); m_e9.append(e9m)
            w_all.append(rw["kg"]); w_e4.append(e4w); w_e9.append(e9w)
            h_all.append(rh["kg"])
        stats = {
            "m_all": float(np.mean(m_all)), "m_34": float(np.mean(m_34)),
            "m_e4": float(np.mean(m_e4)), "m_e9": float(np.mean(m_e9)),
            "w_all": float(np.mean(w_all)), "w_e4": float(np.mean(w_e4)),
            "w_e9": float(np.mean(w_e9)), "h_all": float(np.mean(h_all)),
        }
        b0, b1 = ("\\textbf{", "}") if bold else ("", "")
        row = (
            f"{b0}{label}{b1} & {b0}{stats['m_all']:.1f}{b1} & {b0}{stats['m_34']:.1f}{b1} & "
            f"{b0}{stats['m_e4']:.1f} / {stats['m_e9']:.1f}{b1} & {b0}{stats['w_all']:.1f}{b1} & "
            f"{b0}{stats['w_e4']:.1f} / {stats['w_e9']:.1f}{b1} & {b0}{stats['h_all']:.1f}{b1} & "
            f"{b0}{lat_ms:.1f}{b1} \\\\"
        )
        return row, stats

    rows = [
        s0_row("\\texttt{bge-reranker-v2-m3} (0.6B, bs=20)", "bge_reranker_v2_m3", f"{s0_lat['bge_reranker_v2_m3_bs20_eager']['med_ms']:.1f}"),
        s0_row("\\texttt{jina-reranker-v3} (0.6B, listwise)", "jina_reranker_v3", f"{s0_lat['jina_reranker_v3_eager']['med_ms']:.1f}"),
        s0_row("Frozen Qwen3.5-4B (B2)", "qwen35_4b_frozen_b2", f"{s0_lat['frozen_4b_b2_eager']['med_ms']:.1f}"),
        s0_row("Qwen3.5-4B G2b LoRA", "qwen35_4b_g2b_qk_lora", f"{s0_lat['converged_4b_g2b_eager']['med_ms']:.1f}"),
        s0_row("Zero-Shot Decoded Listwise 4B (comp.)", "decoded_listwise_qwen3_5-4b_eager", f"{s0_lat['decoded_listwise_4b_compiled']['med_ms']:.1f}"),
    ]

    e4m_s20, _ = _recompute_em(s0_a.get_items("ans_4b_musique_dev_stuff_top20"), gold["musique_dev"])
    e9m_s20, _ = _recompute_em(s0_a.get_items("ans_9b_musique_dev_stuff_top20"), gold["musique_dev"])
    e4w_s20, _ = _recompute_em(s0_a.get_items("ans_4b_2wiki_dev_stuff_top20"), gold["2wiki_dev"])
    e9w_s20, _ = _recompute_em(s0_a.get_items("ans_9b_2wiki_dev_stuff_top20"), gold["2wiki_dev"])
    e4m_or, _ = _recompute_em(s0_a.get_items("ans_4b_musique_dev_oracle"), gold["musique_dev"])
    e9m_or, _ = _recompute_em(s0_a.get_items("ans_9b_musique_dev_oracle"), gold["musique_dev"])
    e4w_or, _ = _recompute_em(s0_a.get_items("ans_4b_2wiki_dev_oracle"), gold["2wiki_dev"])
    e9w_or, _ = _recompute_em(s0_a.get_items("ans_9b_2wiki_dev_oracle"), gold["2wiki_dev"])
    rows.append(f"\\texttt{{stuff\\_top20}} (no routing) & -- & -- & {e4m_s20:.1f} / {e9m_s20:.1f} & -- & {e4w_s20:.1f} / {e9w_s20:.1f} & -- & -- \\\\")
    rows.append(f"Oracle gold passages & 100.0 & 100.0 & {e4m_or:.1f} / {e9m_or:.1f} & 100.0 & {e4w_or:.1f} / {e9w_or:.1f} & 100.0 & -- \\\\")
    rows.append("\\midrule")

    r_pw, st_pw = s1_3seed_row("Pairwise-CE-0.8B (3-seed, matched)", s1_oth, "pairwise_ce_0.8b_seed{seed}", "eval", "", s1_arms["pairwise_seed42"]["latency"]["eager"]["med_ms"])
    rows.append(r_pw)

    if dc is not None and "decoded_sft_0.8b_seed42/eval/decoded_sft_eval_summary" in dc:
        ds = dc.get_raw("decoded_sft_0.8b_seed42/eval/decoded_sft_eval_summary")
        rm = ds["regime_a_musique_dev"]
        rw = ds["regime_a_2wiki_dev"]
        rh = ds["regime_a_hotpotqa_val"]
        m_kg = float(rm["chain_recall_k_gold_pct"])
        m_34 = float(rm["by_hop"]["3_4_hop"]["chain_recall_k_gold_pct"])
        w_kg = float(rw["chain_recall_k_gold_pct"])
        h_kg = float(rh["chain_recall_k_gold_pct"])

        ans_map = ds.get("answerers") or {}
        ans_4b = next((v for k, v in ans_map.items() if "4b" in k.lower()), None)
        ans_9b = next((v for k, v in ans_map.items() if "9b" in k.lower()), None)

        def _fmt_em_pair(ds_key: str) -> Tuple[str, Optional[float], Optional[float]]:
            e4 = (ans_4b or {}).get("regime_a", {}).get(ds_key, {}).get("em_pct")
            e9 = (ans_9b or {}).get("regime_a", {}).get(ds_key, {}).get("em_pct")
            s4 = f"{float(e4):.1f}" if isinstance(e4, (int, float)) else "--"
            s9 = f"{float(e9):.1f}" if isinstance(e9, (int, float)) else "--"
            return (f"{s4} / {s9}" if (e4 is not None or e9 is not None) else "--"), e4, e9

        em_m_str, em_m4, em_m9 = _fmt_em_pair("musique_dev")
        em_w_str, em_w4, em_w9 = _fmt_em_pair("2wiki_dev")

        lat_rec = dc.get_raw("decoded_sft_0.8b_seed42/latency_decoded_sft") if "decoded_sft_0.8b_seed42/latency_decoded_sft" in dc else {}
        lat_arms = lat_rec.get("arms") or {}
        eager_ms = float(
            (lat_arms.get("musique_d20_eager") or lat_arms.get("d20_eager") or {}).get("summary", {}).get("med_ms")
            or rm.get("latency_ms", {}).get("med_ms", 0.0)
        )
        comp_ms = (lat_arms.get("musique_d20_compiled") or lat_arms.get("d20_compiled") or {}).get("summary", {}).get("med_ms")
        lat_cell = f"{eager_ms:.1f} / {float(comp_ms):.1f}" if isinstance(comp_ms, (int, float)) else f"{eager_ms:.1f}"
        rows.append(
            f"Decoded-SFT-0.8B (Seed 42, matched) & {m_kg:.1f} & {m_34:.1f} & "
            f"{em_m_str} & {w_kg:.1f} & {em_w_str} & {h_kg:.1f} & {lat_cell} \\\\"
        )
        rb_bm = ds.get("regime_b_bm25") or {}
        rb_bg = ds.get("regime_b_bge_m3") or {}
        macros["DsftMsqAll"] = f"{m_kg:.1f}\\%"
        macros["DsftMsqThreeFour"] = f"{m_34:.1f}\\%"
        macros["DsftTwoWikiAll"] = f"{w_kg:.1f}\\%"
        macros["DsftEagerMs"] = f"{eager_ms:.1f}"
        macros["DsftCompMs"] = f"{float(comp_ms):.1f}" if isinstance(comp_ms, (int, float)) else "--"
        qrepeat_d20_ms = float(s1_arms["qrepeat_seed42"]["latency"]["eager"]["med_ms"])
        macros["DsftSlowEagerX"] = f"{eager_ms / qrepeat_d20_ms:.1f}"
        macros["DsftSlowCompX"] = f"{float(comp_ms) / qrepeat_d20_ms:.1f}" if isinstance(comp_ms, (int, float)) else "--"
        macros["DsftBmChain"] = f"{float(rb_bm['turn2_always_escalate_chain_pct']):.1f}\\%" if "turn2_always_escalate_chain_pct" in rb_bm else "--"
        macros["DsftBgeChain"] = f"{float(rb_bg['turn2_always_escalate_chain_pct']):.1f}\\%" if "turn2_always_escalate_chain_pct" in rb_bg else "--"
    else:
        rows.append("Decoded-SFT-0.8B (Seed 42, matched) & -- & -- & -- & -- & -- & -- & -- \\\\")

    r_std, _ = s1_3seed_row("Scry-0.8B standard (3-seed, bs=1)", s1_oth, "scry_0.8b_seed{seed}", "eval", "", s1_arms["standard_seed42"]["latency"]["eager"]["med_ms"])
    r_qr, st_qr = s1_3seed_row("Scry-0.8B qrepeat (3-seed, bs=1)", s1_qr, "scry_0.8b_qrepeat_seed{seed}", "eval", "", s1_arms["qrepeat_seed42"]["latency"]["eager"]["med_ms"], bold=True)
    r_bi, st_bi = s1_3seed_row("Scry-0.8B qrepeat (3-seed, bidir)", s1_qr, "scry_0.8b_qrepeat_seed{seed}", "eval_bidir", "_bidir", s1_arms["qrepeat_bidir_seed42"]["latency"]["eager"]["med_ms"], bold=True)
    rows.extend([r_std, r_qr, r_bi])

    om_m = _recompute_routing(s2_om.get_items("scry_0.8b_omni_seed42/eval/musique_dev_scry_0_8b_omni_seed42"))
    om_w = _recompute_routing(s2_om.get_items("scry_0.8b_omni_seed42/eval/2wiki_dev_scry_0_8b_omni_seed42"))
    om_h = _recompute_routing(s2_om.get_items("scry_0.8b_omni_seed42/eval/hotpotqa_val_scry_0_8b_omni_seed42"))
    om_m4, _ = _recompute_em(s2_om.get_items("scry_0.8b_omni_seed42/eval/musique_dev_scry_0_8b_omni_seed42_ans_qwen3_5_4b"), gold["musique_dev"])
    om_m9, _ = _recompute_em(s2_om.get_items("scry_0.8b_omni_seed42/eval/musique_dev_scry_0_8b_omni_seed42_ans_qwen3_5_9b"), gold["musique_dev"])
    om_w4, _ = _recompute_em(s2_om.get_items("scry_0.8b_omni_seed42/eval/2wiki_dev_scry_0_8b_omni_seed42_ans_qwen3_5_4b"), gold["2wiki_dev"])
    om_w9, _ = _recompute_em(s2_om.get_items("scry_0.8b_omni_seed42/eval/2wiki_dev_scry_0_8b_omni_seed42_ans_qwen3_5_9b"), gold["2wiki_dev"])
    rows.append(
        f"Scry-0.8B-Omni (S42, QA+Code, bs=1) & {om_m['kg']:.1f} & {om_m['kg34']:.1f} & "
        f"{om_m4:.1f} / {om_m9:.1f} & {om_w['kg']:.1f} & {om_w4:.1f} / {om_w9:.1f} & "
        f"{om_h['kg']:.1f} & {s2_lat['scry_0_8b_omni_bs1_d20_eager']['med_ms']:.1f} \\\\"
    )

    panel_b_rows: List[str] = []
    if dc is not None and "dev_f1_exact_set_summary" in dc:
        arms_f1 = dc.get_raw("dev_f1_exact_set_summary")["arms"]

        def _f1_row(label: str, arm_key: str, m_mode: str, zs_mode: str, is_3seed: bool = False, bold: bool = False) -> str:
            a = arms_f1[arm_key]
            m_d = a["musique_dev"][m_mode]
            w_d = a["2wiki_dev"][zs_mode]
            h_d = a["hotpotqa_val"][zs_mode]
            suf = "_mean" if is_3seed else ""
            mf1, mes, mrc, mk = m_d[f"passage_f1_pct{suf}"], m_d[f"exact_set_em_pct{suf}"], m_d[f"chain_recall_pct{suf}"], m_d[f"mean_k{suf}"]
            wf1, wes, wrc = w_d[f"passage_f1_pct{suf}"], w_d[f"exact_set_em_pct{suf}"], w_d[f"chain_recall_pct{suf}"]
            hf1, hes, hrc = h_d[f"passage_f1_pct{suf}"], h_d[f"exact_set_em_pct{suf}"], h_d[f"chain_recall_pct{suf}"]
            b0, b1 = ("\\textbf{", "}") if bold else ("", "")
            return (
                f"{b0}{label}{b1} & {b0}{mf1:.1f}{b1} & {b0}{mes:.1f}{b1} & {b0}{mrc:.1f} ({mk:.1f}){b1} & "
                f"{b0}{wf1:.1f}{b1} & {b0}{wes:.1f} / {wrc:.1f}{b1} & {b0}{hf1:.1f} / {hes:.1f}{b1} & {b0}{hrc:.1f}{b1} \\\\"
            )

        panel_b_rows.extend([
            "\\midrule",
            "\\multicolumn{8}{l}{\\textit{Panel B: Dynamic-Set Selection without Oracle $|Y^+|$ (Passage F1, Exact-Set EM, and Dynamic Chain Recall \\%)}} \\\\",
            "Controller / Threshold & F1 & Exact & Rec. ($k$) & F1 & Exact / Rec. & HP F1 / Exact & HP Rec. \\\\",
            "\\midrule",
            _f1_row("Pairwise-CE-0.8B (3-seed, locked $\\tau$)", "pairwise_ce_3seed", "locked_tau_sel_clamped_2_4", "locked_tau_sel_clamped_2_4", is_3seed=True),
            _f1_row("Decoded-SFT-0.8B (S42, raw unclamped)", "decoded_sft_0_8b_seed42", "raw_unclamped", "raw_unclamped"),
            _f1_row("Decoded-SFT-0.8B (S42, clamped $[2,4]$)", "decoded_sft_0_8b_seed42", "clamped_2_4", "clamped_2_4"),
            _f1_row("Scry-0.8B qrepeat (3-seed, locked $\\tau{=}0.002$)", "scry_qrepeat_bs1_3seed", "locked_tau_sel_clamped_2_4", "locked_tau_sel_clamped_2_4", is_3seed=True),
            _f1_row("Scry-0.8B qrepeat (3-seed, OOF $\\tau_{f1}$)", "scry_qrepeat_bs1_3seed", "oof_tau_f1_clamped_2_4", "id_tau_f1_clamped_2_4", is_3seed=True, bold=True),
            _f1_row("Scry-0.8B bidir (3-seed, OOF $\\tau_{f1}$)", "scry_qrepeat_bidir_3seed", "oof_tau_f1_clamped_2_4", "id_tau_f1_clamped_2_4", is_3seed=True, bold=True),
        ])

    tex = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\caption{\\textbf{Single-round multi-hop selection on $20$-passage pools.} "
        "\\textbf{Panel A:} Fixed-cardinality ($k{=}|Y^+|$) Chain Recall (\\%) and downstream frozen \\texttt{Qwen3.5-4B/9B} Exact Match (\\%, feeding top-$4$ passages for baseline rankers, dynamic $k{\\in}[2,4]$ for \\texttt{Scry} [$\\bar{k}{=}3.4$] and \\texttt{Pairwise-CE} [$\\bar{k}{=}2.7$], and clamped decoded sets [$\\bar{k}{=}2.4$] for \\texttt{Decoded-SFT}; 3-seed means where noted, solo BF16 latency in ms). "
        "\\textbf{Panel B:} Dynamic-set Passage F1, Exact-Set EM, and Chain Recall without knowing $|Y^+|$.}\n"
        "\\label{tab:regime_a}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3.3pt}\n"
        "\\begin{tabular}{lccccccc}\n"
        "\\toprule\n"
        "Controller / Checkpoint & \\multicolumn{3}{c}{MuSiQue-dev ($N{=}2{,}417$)} & \\multicolumn{2}{c}{2Wiki ZS ($N{=}1{,}000$)} & Hotpot ZS & Lat. \\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-7}\n"
        "\\multicolumn{8}{l}{\\textit{Panel A: Fixed-Cardinality $k{=}|Y^+|$ Chain Recall and Downstream Frozen Answerer EM}} \\\\\n"
        " & All & 3--4h & 4B / 9B EM & All & 4B / 9B EM & ($N{=}500$) & (ms) \\\\\n"
        "\\midrule\n"
        + "\n".join(rows) + "\n"
        + ("\n".join(panel_b_rows) + "\n" if panel_b_rows else "")
        + "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    _write_tex("table1_regime_a.tex", tex)

    ld50 = None
    if dc is not None and "latency_d50_bs1_e2e" in dc:
        ld50 = dc.get_raw("latency_d50_bs1_e2e")
    elif "latency_d50_bs1_e2e" in s2_c:
        ld50 = s2_c.get_raw("latency_d50_bs1_e2e")
    if ld50 is not None and "answerers" in ld50:
        ans = ld50["answerers"]
        sp_qr = [float(ans[t]["arms"]["scry_qrepeat_bs1"]["speedup_vs_stuff_top50_med_x"]) for t in ("qwen35_4b", "qwen35_9b", "llama31_8b", "mistral_7b", "qwen4_35b_a3b")]
        sp_om = [float(ans[t]["arms"]["scry_omni_bs1"]["speedup_vs_stuff_top50_med_x"]) for t in ("qwen35_4b", "qwen35_9b", "llama31_8b", "mistral_7b", "qwen4_35b_a3b")]
        macros["BsOneSpeedMin"] = f"{min(sp_qr):.2f}"
        macros["BsOneSpeedMax"] = f"{max(sp_qr):.2f}"
        macros["BsOneSpeedFourB"] = f"{float(ans['qwen35_4b']['arms']['scry_qrepeat_bs1']['speedup_vs_stuff_top50_med_x']):.2f}"
        macros["BsOneSpeedNineB"] = f"{float(ans['qwen35_9b']['arms']['scry_qrepeat_bs1']['speedup_vs_stuff_top50_med_x']):.2f}"
        macros["BsOneSpeedLlama"] = f"{float(ans['llama31_8b']['arms']['scry_qrepeat_bs1']['speedup_vs_stuff_top50_med_x']):.2f}"
        macros["BsOneSpeedMistral"] = f"{float(ans['mistral_7b']['arms']['scry_qrepeat_bs1']['speedup_vs_stuff_top50_med_x']):.2f}"
        macros["BsOneSpeedMoE"] = f"{float(ans['qwen4_35b_a3b']['arms']['scry_qrepeat_bs1']['speedup_vs_stuff_top50_med_x']):.2f}"
        macros["BsOneSpeedOmniMin"] = f"{min(sp_om):.2f}"
        macros["BsOneSpeedOmniMax"] = f"{max(sp_om):.2f}"


def build_table2_regime_b_sealed(macros: Dict[str, str]) -> None:
    gold = load_gold_answers()
    s0_r = load_scry_bundle("stage0_routing")
    s0_a = load_scry_bundle("stage0_answerers")
    s1_rb = load_scry_bundle("stage1_regime_b")
    s1_a = load_scry_bundle("stage1_answerers")
    s2_om = load_scry_bundle("stage2_omni_qa")
    s3_r = load_scry_bundle("stage3_routed", optional=True)
    s3_a = load_scry_bundle("stage3_answerers", optional=True)
    dc = load_scry_bundle("dev_controls", optional=True)
    assert s0_r and s0_a and s1_rb and s1_a and s2_om

    def dev_s0(label: str, arm: str, bm25_only: bool = False) -> str:
        c_bm = s0_r.get_summary(f"regime_b_bm25_{arm}")["final_chain_pct"]
        e4_bm, _ = _recompute_em(s0_a.get_items(f"ans_4b_regime_b_bm25_{arm}_final"), gold["2wiki_dev"])
        e9_bm, _ = _recompute_em(s0_a.get_items(f"ans_9b_regime_b_bm25_{arm}_final"), gold["2wiki_dev"])
        if bm25_only:
            return f"{label} & {c_bm:.1f} & {e4_bm:.1f} / {e9_bm:.1f} & -- & -- \\\\"
        c_bg = s0_r.get_summary(f"regime_b_bge_m3_{arm}")["final_chain_pct"]
        e4_bg, _ = _recompute_em(s0_a.get_items(f"ans_4b_regime_b_bge_m3_{arm}_final"), gold["2wiki_dev"])
        e9_bg, _ = _recompute_em(s0_a.get_items(f"ans_9b_regime_b_bge_m3_{arm}_final"), gold["2wiki_dev"])
        return f"{label} & {c_bm:.1f} & {e4_bm:.1f} / {e9_bm:.1f} & {c_bg:.1f} & {e4_bg:.1f} / {e9_bg:.1f} \\\\"

    e4_s20_bm, _ = _recompute_em(s0_a.get_items("ans_4b_regime_b_bm25_stuff_top20"), gold["2wiki_dev"])
    e9_s20_bm, _ = _recompute_em(s0_a.get_items("ans_9b_regime_b_bm25_stuff_top20"), gold["2wiki_dev"])
    e4_s20_bg, _ = _recompute_em(s0_a.get_items("ans_4b_regime_b_bge_m3_stuff_top20"), gold["2wiki_dev"])
    e9_s20_bg, _ = _recompute_em(s0_a.get_items("ans_9b_regime_b_bge_m3_stuff_top20"), gold["2wiki_dev"])

    qr_bm_c, qr_bm_4, qr_bm_9, qr_bg_c, qr_bg_4, qr_bg_9 = [], [], [], [], [], []
    pw_bm_c, pw_bm_4, pw_bm_9, pw_bg_c, pw_bg_4, pw_bg_9 = [], [], [], [], [], []
    for s in (42, 43, 44):
        qr_bm_c.append(s1_rb.get_summary(f"scry_0.8b_qrepeat_seed{s}/eval/regime_b_bm25_scry_0_8b_qrepeat_seed{s}")["turn2_chain_pct"])
        qr_bg_c.append(s1_rb.get_summary(f"scry_0.8b_qrepeat_seed{s}/eval/regime_b_bge_m3_scry_0_8b_qrepeat_seed{s}")["turn2_chain_pct"])
        qr_bm_4.append(s1_a.get_summary(f"scry_0.8b_qrepeat_seed{s}/eval/regime_b_bm25_scry_0_8b_qrepeat_seed{s}_ans_qwen3_5_4b")["routing_curve"]["turn2_all_em_pct"])
        qr_bm_9.append(s1_a.get_summary(f"scry_0.8b_qrepeat_seed{s}/eval/regime_b_bm25_scry_0_8b_qrepeat_seed{s}_ans_qwen3_5_9b")["routing_curve"]["turn2_all_em_pct"])
        qr_bg_4.append(s1_a.get_summary(f"scry_0.8b_qrepeat_seed{s}/eval/regime_b_bge_m3_scry_0_8b_qrepeat_seed{s}_ans_qwen3_5_4b")["routing_curve"]["turn2_all_em_pct"])
        qr_bg_9.append(s1_a.get_summary(f"scry_0.8b_qrepeat_seed{s}/eval/regime_b_bge_m3_scry_0_8b_qrepeat_seed{s}_ans_qwen3_5_9b")["routing_curve"]["turn2_all_em_pct"])

        pw_bm_c.append(s1_rb.get_summary(f"pairwise_ce_0.8b_seed{s}/eval/regime_b_bm25_pairwise_ce_0_8b_seed{s}")["turn2_chain_pct"])
        pw_bg_c.append(s1_rb.get_summary(f"pairwise_ce_0.8b_seed{s}/eval/regime_b_bge_m3_pairwise_ce_0_8b_seed{s}")["turn2_chain_pct"])
        pw_bm_4.append(s1_a.get_summary(f"pairwise_ce_0.8b_seed{s}/eval/regime_b_bm25_pairwise_ce_0_8b_seed{s}_ans_qwen3_5_4b")["routing_curve"]["turn2_all_em_pct"])
        pw_bm_9.append(s1_a.get_summary(f"pairwise_ce_0.8b_seed{s}/eval/regime_b_bm25_pairwise_ce_0_8b_seed{s}_ans_qwen3_5_9b")["routing_curve"]["turn2_all_em_pct"])
        pw_bg_4.append(s1_a.get_summary(f"pairwise_ce_0.8b_seed{s}/eval/regime_b_bge_m3_pairwise_ce_0_8b_seed{s}_ans_qwen3_5_4b")["routing_curve"]["turn2_all_em_pct"])
        pw_bg_9.append(s1_a.get_summary(f"pairwise_ce_0.8b_seed{s}/eval/regime_b_bge_m3_pairwise_ce_0_8b_seed{s}_ans_qwen3_5_9b")["routing_curve"]["turn2_all_em_pct"])

    om_bm_c = s2_om.get_summary("scry_0.8b_omni_seed42/eval/regime_b_bm25_scry_0_8b_omni_seed42")["turn2_chain_pct"]
    om_bg_c = s2_om.get_summary("scry_0.8b_omni_seed42/eval/regime_b_bge_m3_scry_0_8b_omni_seed42")["turn2_chain_pct"]
    om_bm_4 = s2_om.get_summary("scry_0.8b_omni_seed42/eval/regime_b_bm25_scry_0_8b_omni_seed42_ans_qwen3_5_4b")["routing_curve"]["turn2_all_em_pct"]
    om_bm_9 = s2_om.get_summary("scry_0.8b_omni_seed42/eval/regime_b_bm25_scry_0_8b_omni_seed42_ans_qwen3_5_9b")["routing_curve"]["turn2_all_em_pct"]
    om_bg_4 = s2_om.get_summary("scry_0.8b_omni_seed42/eval/regime_b_bge_m3_scry_0_8b_omni_seed42_ans_qwen3_5_4b")["routing_curve"]["turn2_all_em_pct"]
    om_bg_9 = s2_om.get_summary("scry_0.8b_omni_seed42/eval/regime_b_bge_m3_scry_0_8b_omni_seed42_ans_qwen3_5_9b")["routing_curve"]["turn2_all_em_pct"]

    dsft_dev_row = None
    if dc is not None and "decoded_sft_0.8b_seed42/eval/decoded_sft_eval_summary" in dc:
        ds_s = dc.get_raw("decoded_sft_0.8b_seed42/eval/decoded_sft_eval_summary")
        rb_bm = ds_s.get("regime_b_bm25") or {}
        rb_bg = ds_s.get("regime_b_bge_m3") or {}
        ans_d = ds_s.get("answerers") or {}
        a4 = next((v for k, v in ans_d.items() if "4b" in k.lower()), {})
        a9 = next((v for k, v in ans_d.items() if "9b" in k.lower()), {})

        def _ds_em(ret: str) -> str:
            e4 = (a4.get("regime_b") or {}).get(ret, {}).get("always_escalate_em_pct")
            e9 = (a9.get("regime_b") or {}).get(ret, {}).get("always_escalate_em_pct")
            if isinstance(e4, (int, float)) and isinstance(e9, (int, float)):
                return f"{float(e4):.1f} / {float(e9):.1f}"
            return "--"

        c_bm = f"{float(rb_bm['turn2_always_escalate_chain_pct']):.1f}" if "turn2_always_escalate_chain_pct" in rb_bm else "--"
        c_bg = f"{float(rb_bg['turn2_always_escalate_chain_pct']):.1f}" if "turn2_always_escalate_chain_pct" in rb_bg else "--"
        dsft_dev_row = f"Decoded-SFT-0.8B (Seed 42, 2-round) & {c_bm} & {_ds_em('bm25')} & {c_bg} & {_ds_em('bge_m3')} \\\\"

    dev_rows = [
        f"\\texttt{{stuff\\_top20}} (1-round, no routing) & 24.5 & {e4_s20_bm:.1f} / {e9_s20_bm:.1f} & 31.5 & {e4_s20_bg:.1f} / {e9_s20_bg:.1f} \\\\",
        dev_s0("\\texttt{jina-reranker-v3} (1-round)", "jina_reranker_v3"),
        dev_s0("Frozen 4B AdaSparse-IDF (2-round)", "frozen_4b_wave3_adasparse", bm25_only=True),
        dev_s0("Frozen 4B B2 (2-round)", "qwen35_4b_frozen_b2"),
        dev_s0("Qwen3.5-4B G2b LoRA (2-round)", "qwen35_4b_g2b_qk_lora"),
        f"Pairwise-CE-0.8B (3-seed, 1-round, no bridge) & {np.mean(pw_bm_c):.1f} & {np.mean(pw_bm_4):.1f} / {np.mean(pw_bm_9):.1f} & {np.mean(pw_bg_c):.1f} & {np.mean(pw_bg_4):.1f} / {np.mean(pw_bg_9):.1f} \\\\",
        *([dsft_dev_row] if dsft_dev_row else []),
        f"Scry-0.8B qrepeat (3-seed, bs=1) & {np.mean(qr_bm_c):.1f} & {np.mean(qr_bm_4):.1f} / {np.mean(qr_bm_9):.1f} & {np.mean(qr_bg_c):.1f} & {np.mean(qr_bg_4):.1f} / {np.mean(qr_bg_9):.1f} \\\\",
        f"\\textbf{{Scry-0.8B-Omni (Seed 42, bs=1)}} & \\textbf{{{om_bm_c:.1f}}} & \\textbf{{{om_bm_4:.1f} / {om_bm_9:.1f}}} & \\textbf{{{om_bg_c:.1f}}} & \\textbf{{{om_bg_4:.1f} / {om_bg_9:.1f}}} \\\\",
    ]

    sealed_rows: List[str] = []
    if s3_r is not None and s3_a is not None and "reserve_half2" in gold:
        def _s3_line(label: str, r_bm: str, a4_bm: str, a9_bm: str, r_bg: Optional[str] = None, a4_bg: Optional[str] = None, a9_bg: Optional[str] = None, use_t2: bool = False, bold: bool = False) -> str:
            hit_k = "turn2_chain_hit" if use_t2 else "final_chain_hit"
            bm_c = 100.0 * np.mean([int(x[hit_k]) for x in s3_r.get_items(f"routed/{r_bm}")]) if r_bm else None
            e4_bm, _ = _recompute_em(s3_a.get_items(f"answerer/{a4_bm}"), gold["reserve_half2"])
            e9_bm, _ = _recompute_em(s3_a.get_items(f"answerer/{a9_bm}"), gold["reserve_half2"])
            b0, b1 = ("\\textbf{", "}") if bold else ("", "")
            bm_c_s = f"{b0}{bm_c:.1f}{b1}" if bm_c is not None else "--"
            if r_bg and a4_bg and a9_bg:
                bg_c = 100.0 * np.mean([int(x[hit_k]) for x in s3_r.get_items(f"routed/{r_bg}")])
                e4_bg, _ = _recompute_em(s3_a.get_items(f"answerer/{a4_bg}"), gold["reserve_half2"])
                e9_bg, _ = _recompute_em(s3_a.get_items(f"answerer/{a9_bg}"), gold["reserve_half2"])
                return f"{b0}{label}{b1} & {bm_c_s} & {b0}{e4_bm:.1f} / {e9_bm:.1f}{b1} & {b0}{bg_c:.1f}{b1} & {b0}{e4_bg:.1f} / {e9_bg:.1f}{b1} \\\\"
            return f"{b0}{label}{b1} & {bm_c_s} & {b0}{e4_bm:.1f} / {e9_bm:.1f}{b1} & -- & -- \\\\"

        sealed_rows.extend([
            _s3_line("Frozen 4B AdaSparse-IDF (2-round)", "routed_s3_bm25_frozen_4b_wave3_adasparse", "s3_qwen35_4b_bm25_frozen_4b_wave3_adasparse", "s3_qwen35_9b_bm25_frozen_4b_wave3_adasparse"),
            _s3_line("\\texttt{jina-reranker-v3} (1-round)", "routed_s3_bm25_jina_reranker_v3", "s3_qwen35_4b_bm25_jina_reranker_v3", "s3_qwen35_9b_bm25_jina_reranker_v3",
                     "routed_s3_bge_m3_jina_reranker_v3", "s3_qwen35_4b_bge_m3_jina_reranker_v3", "s3_qwen35_9b_bge_m3_jina_reranker_v3"),
            _s3_line("\\texttt{jina-reranker-v3} (2-round PRF)", "routed_s3_bm25_jina_reranker_v3_2round_prf", "s3_qwen35_4b_bm25_jina_reranker_v3_2round_prf", "s3_qwen35_9b_bm25_jina_reranker_v3_2round_prf"),
            _s3_line("Pairwise-CE-0.8B-Omni (1-round, no bridge)", "routed_s3_bm25_pairwise_ce_omni", "s3_qwen35_4b_bm25_pairwise_ce_omni", "s3_qwen35_9b_bm25_pairwise_ce_omni",
                     "routed_s3_bge_m3_pairwise_ce_omni", "s3_qwen35_4b_bge_m3_pairwise_ce_omni", "s3_qwen35_9b_bge_m3_pairwise_ce_omni"),
            _s3_line("Scry-0.8B-Omni BF16 (bs=1)", "routed_s3_bm25_scry_omni_bf16_bs1", "s3_qwen35_4b_bm25_scry_omni_bf16_bs1_always_escalate", "s3_qwen35_9b_bm25_scry_omni_bf16_bs1_always_escalate",
                     "routed_s3_bge_m3_scry_omni_bf16_bs1", "s3_qwen35_4b_bge_m3_scry_omni_bf16_bs1_always_escalate", "s3_qwen35_9b_bge_m3_scry_omni_bf16_bs1_always_escalate", use_t2=True, bold=True),
            _s3_line("Scry-0.8B-Omni Mixed W4/W8 (bs=1)", "routed_s3_bm25_scry_omni_int4_bs1", "s3_qwen35_4b_bm25_scry_omni_int4_bs1_always_escalate", "s3_qwen35_9b_bm25_scry_omni_int4_bs1_always_escalate",
                     "routed_s3_bge_m3_scry_omni_int4_bs1", "s3_qwen35_4b_bge_m3_scry_omni_int4_bs1_always_escalate", "s3_qwen35_9b_bge_m3_scry_omni_int4_bs1_always_escalate", use_t2=True),
            _s3_line("Scry-0.8B-Omni BF16 (bidir)", "routed_s3_bm25_scry_omni_bf16_bidir", "s3_qwen35_4b_bm25_scry_omni_bf16_bidir_always_escalate", "s3_qwen35_9b_bm25_scry_omni_bf16_bidir_always_escalate",
                     "routed_s3_bge_m3_scry_omni_bf16_bidir", "s3_qwen35_4b_bge_m3_scry_omni_bf16_bidir_always_escalate", "s3_qwen35_9b_bge_m3_scry_omni_bf16_bidir_always_escalate", use_t2=True),
        ])
        r_p = [int(x["turn2_chain_hit"]) for x in s3_r.get_items("routed/routed_s3_bm25_scry_omni_bf16_bs1")]
        r_a = [int(x["final_chain_hit"]) for x in s3_r.get_items("routed/routed_s3_bm25_frozen_4b_wave3_adasparse")]
        r_j = [int(x["final_chain_hit"]) for x in s3_r.get_items("routed/routed_s3_bm25_jina_reranker_v3")]
        r_j2 = [int(x["final_chain_hit"]) for x in s3_r.get_items("routed/routed_s3_bm25_jina_reranker_v3_2round_prf")]
        r_i4 = [int(x["turn2_chain_hit"]) for x in s3_r.get_items("routed/routed_s3_bm25_scry_omni_int4_bs1")]
        em_p, hp = _recompute_em(s3_a.get_items("answerer/s3_qwen35_4b_bm25_scry_omni_bf16_bs1_always_escalate"), gold["reserve_half2"])
        em_p9, _ = _recompute_em(s3_a.get_items("answerer/s3_qwen35_9b_bm25_scry_omni_bf16_bs1_always_escalate"), gold["reserve_half2"])
        em_pl, _ = _recompute_em(s3_a.get_items("answerer/s3_llama31_8b_bm25_scry_omni_bf16_bs1_always_escalate"), gold["reserve_half2"])
        em_a, ha = _recompute_em(s3_a.get_items("answerer/s3_qwen35_4b_bm25_frozen_4b_wave3_adasparse"), gold["reserve_half2"])
        em_j, hj = _recompute_em(s3_a.get_items("answerer/s3_qwen35_4b_bm25_jina_reranker_v3"), gold["reserve_half2"])
        em_j2, _ = _recompute_em(s3_a.get_items("answerer/s3_qwen35_4b_bm25_jina_reranker_v3_2round_prf"), gold["reserve_half2"])
        em_i4, hi4 = _recompute_em(s3_a.get_items("answerer/s3_qwen35_4b_bm25_scry_omni_int4_bs1_always_escalate"), gold["reserve_half2"])
        t_ca = paired_binary_noninferiority(r_a, r_p, margin_pp=0.0)
        t_ea = paired_binary_noninferiority(ha, hp, margin_pp=0.0)
        t_cj = paired_binary_noninferiority(r_j, r_p, margin_pp=0.0)
        t_ej = paired_binary_noninferiority(hj, hp, margin_pp=0.0)
        t_i4c = paired_binary_noninferiority(r_p, r_i4, margin_pp=0.0)
        t_i4e = paired_binary_noninferiority(hp, hi4, margin_pp=0.0)
        r_i4_k4 = [int(x["turn2_k4_chain_hit"]) for x in s3_r.get_items("routed/routed_s3_bm25_scry_omni_int4_bs1")]
        r_p_k4 = [int(x["turn2_k4_chain_hit"]) for x in s3_r.get_items("routed/routed_s3_bm25_scry_omni_bf16_bs1")]
        t_i4c_k4 = paired_binary_noninferiority(r_p_k4, r_i4_k4, margin_pp=0.0)
        lin_ch_vals = [100.0 * np.mean([int(x["turn2_chain_hit"]) for x in s3_r.get_items(f"routed/routed_s3_bm25_qrepeat_seed{s}_bs1")]) for s in (42, 43, 44)]
        lin_4_vals = [_recompute_em(s3_a.get_items(f"answerer/s3_qwen35_4b_bm25_qrepeat_seed{s}_bs1_always_escalate"), gold["reserve_half2"])[0] for s in (42, 43, 44)]
        macros["SealedOmniChain"] = f"{100.0*np.mean(r_p):.2f}\\%"
        macros["SealedOmniEmFour"] = f"{em_p:.2f}\\%"
        macros["SealedOmniEmNine"] = f"{em_p9:.2f}\\%"
        macros["SealedOmniEmLlama"] = f"{em_pl:.2f}\\%"
        macros["SealedWaveThreeChain"] = f"{100.0*np.mean(r_a):.2f}\\%"
        macros["SealedWaveThreeEmFour"] = f"{em_a:.2f}\\%"
        macros["SealedWaveThreeDiffCh"] = f"{t_ca['diff_pp']:+.2f}"
        macros["SealedWaveThreeCiCh"] = f"[{t_ca['tango_95_ci_pp'][0]:+.2f}, {t_ca['tango_95_ci_pp'][1]:+.2f}]"
        macros["SealedWaveThreeDiffEm"] = f"{t_ea['diff_pp']:+.2f}"
        macros["SealedWaveThreeCiEm"] = f"[{t_ea['tango_95_ci_pp'][0]:+.2f}, {t_ea['tango_95_ci_pp'][1]:+.2f}]"
        macros["SealedJinaChain"] = f"{100.0*np.mean(r_j):.2f}\\%"
        macros["SealedJinaEmFour"] = f"{em_j:.2f}\\%"
        macros["SealedJinaDiffCh"] = f"{t_cj['diff_pp']:+.2f}"
        macros["SealedJinaCiCh"] = f"[{t_cj['tango_95_ci_pp'][0]:+.2f}, {t_cj['tango_95_ci_pp'][1]:+.2f}]"
        macros["SealedJinaDiffEm"] = f"{t_ej['diff_pp']:+.2f}"
        macros["SealedJinaCiEm"] = f"[{t_ej['tango_95_ci_pp'][0]:+.2f}, {t_ej['tango_95_ci_pp'][1]:+.2f}]"
        macros["SealedJinaPrfChain"] = f"{100.0*np.mean(r_j2):.2f}\\%"
        macros["SealedJinaPrfDiffCh"] = f"{100.0*(np.mean(r_p)-np.mean(r_j2)):+.2f}"
        macros["SealedJinaPrfDiffEm"] = f"{em_p - em_j2:+.2f}"
        macros["SealedLineageMin"] = f"{min(lin_ch_vals):.2f}"
        macros["SealedLineageMax"] = f"{max(lin_ch_vals):.2f}"
        macros["SealedLineageMeanPm"] = f"{np.mean(lin_ch_vals):.2f}$\\pm${np.std(lin_ch_vals, ddof=1):.2f}\\%"
        macros["SealedLineageEmFourPm"] = f"{np.mean(lin_4_vals):.2f}$\\pm${np.std(lin_4_vals, ddof=1):.2f}\\%"
        macros["SealedIntFourDiffCh"] = f"{t_i4c['diff_pp']:+.2f}"
        macros["SealedIntFourCiCh"] = f"[{t_i4c['tango_95_ci_pp'][0]:+.2f}, {t_i4c['tango_95_ci_pp'][1]:+.2f}]"
        macros["SealedIntFourDiffChKFour"] = f"{t_i4c_k4['diff_pp']:+.2f}"
        macros["SealedIntFourDiffEm"] = f"{t_i4e['diff_pp']:+.2f}"
        macros["SealedIntFourCiEm"] = f"[{t_i4e['tango_95_ci_pp'][0]:+.2f}, {t_i4e['tango_95_ci_pp'][1]:+.2f}]"
        alw_d, k4_d, gat_d = [], [], []
        for bank in ("bm25", "bge_m3"):
            for mode in ("bs1", "bidir"):
                bf_it = s3_r.get_items(f"routed/routed_s3_{bank}_scry_omni_bf16_{mode}")
                i4_it = s3_r.get_items(f"routed/routed_s3_{bank}_scry_omni_int4_{mode}")
                alw_d.append(100.0 * (np.mean([int(x["turn2_chain_hit"]) for x in i4_it]) - np.mean([int(x["turn2_chain_hit"]) for x in bf_it])))
                k4_d.append(100.0 * (np.mean([int(x["turn2_k4_chain_hit"]) for x in i4_it]) - np.mean([int(x["turn2_k4_chain_hit"]) for x in bf_it])))
                gat_d.append(100.0 * (np.mean([int(x["final_chain_hit"]) for x in i4_it]) - np.mean([int(x["final_chain_hit"]) for x in bf_it])))
        macros["SealedIntFourAlwaysRange"] = f"[{min(alw_d):+.2f}, {max(alw_d):+.2f}]"
        macros["SealedIntFourKFourRange"] = f"[{min(k4_d):+.2f}, {max(k4_d):+.2f}]"
        macros["SealedIntFourGatedRange"] = f"[{min(gat_d):+.2f}, {max(gat_d):+.2f}]"
    else:
        sealed_rows.append("\\multicolumn{5}{c}{\\textit{Sealed reserve\\_half2 confirmation artifacts unavailable in this snapshot}} \\\\")

    tex = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\caption{\\textbf{Two-round open-corpus retrieval over the $398.5$K-passage \\texttt{2Wiki} corpus.} "
        "Top: development split ($N{=}1{,}000$). Bottom: held-out test split (\\texttt{reserve\\_half2}, $N{=}2{,}643$). "
        "Two-round \\texttt{Scry} runs with \\texttt{always-escalate} ($41.15$\\,ms solo for two passes plus $2.17$\\,ms BM25, compressing answerer prompts $3.7\\times$ on BM25 and $5.2\\times$ on BGE-M3 relative to \\texttt{stuff\\_top20}).}\n"
        "\\label{tab:regime_b_sealed}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        "\\begin{tabular}{lcccc}\n"
        "\\toprule\n"
        "Controller / Operating Point & \\multicolumn{2}{c}{BM25 First Stage} & \\multicolumn{2}{c}{BGE-M3 First Stage} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
        " & Chain (\\%) & 4B / 9B EM (\\%) & Chain (\\%) & 4B / 9B EM (\\%) \\\\\n"
        "\\midrule\n"
        "\\multicolumn{5}{l}{\\textit{Panel A: Development Split (\\texttt{2Wiki[500:1500]}, $N{=}1{,}000$)}} \\\\\n"
        + "\n".join(dev_rows) + "\n"
        "\\midrule\n"
        "\\multicolumn{5}{l}{\\textit{Panel B: Held-Out Test Split (\\texttt{reserve\\_half2}, $N{=}2{,}643$)}} \\\\\n"
        + "\n".join(sealed_rows) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    _write_tex("table2_regime_b_sealed.tex", tex)


def build_table3_scope_boundaries() -> None:
    s2_c = load_scry_bundle("stage2_code_c2_diag")
    assert s2_c
    summ = s2_c.get_raw("stage2_summary")
    code = summ["code_routing"]
    c2 = summ["c2_specificity"]
    lat = summ["latency_d20_d50_ms"]

    rb_std = code["repobench_r_test"]["standard"]
    rb_ali = code["repobench_r_test"]["aliased"]
    sw_std = code["swebench_lite"]["standard"]
    sw_ali = code["swebench_lite"]["aliased"]

    code_arms = [
        ("Last-2 BM25", "last2_bm25", "--", "--"),
        ("\\texttt{bge-m3}", "bge_m3", "--", "--"),
        ("\\texttt{jina-reranker-v3} (ZS)", "jina_reranker_v3", "--", "--"),
        ("Pairwise-CE-0.8B-Omni", "pairwise_ce_0_8b", f"{lat['pairwise_ce_0_8b_omni_repobench_eager']['med_ms']:.1f}", f"{lat['pairwise_ce_0_8b_omni_swebench_eager']['med_ms']:.1f}"),
        ("Scry-0.8B-Omni (bs=1)", "scry_0_8b_bs1", f"{lat['scry_0_8b_omni_bs1_repobench_eager']['med_ms']:.1f}", f"{lat['scry_0_8b_omni_bs1_swebench_eager']['med_ms']:.1f}"),
        ("Scry-0.8B-Omni (bidir)", "scry_0_8b_bidir", f"{lat['scry_0_8b_omni_bidir_repobench_eager']['med_ms']:.1f}", f"{lat['scry_0_8b_omni_bidir_swebench_eager']['med_ms']:.1f}"),
    ]
    c_rows = []
    for label, k, l_rb, l_sw in code_arms:
        c_rows.append(
            f"{label} & {rb_std[k]['top1_pct']:.1f} / {rb_ali[k]['top1_pct']:.1f} & {rb_std[k]['hit3_pct']:.1f} & {l_rb} & "
            f"{sw_std[k]['top1_pct']:.1f} / {sw_ali[k]['top1_pct']:.1f} & {sw_std[k]['hit3_pct']:.1f} / {sw_ali[k]['hit3_pct']:.1f} & {l_sw} \\\\"
        )

    c2_rows = []
    for label, k in (
        ("Frozen Qwen3.5-0.8B (null-draft 48h)", "frozen_qwen35_0_8b"),
        ("Scry-0.8B-Omni backbone (null-draft 48h)", "scry_0_8b_backbone_c2"),
        ("Scry-0.8B-Omni ($w$-weighted 48h)", "scry_0_8b_w_weighted_c2"),
        ("Pairwise-CE-0.8B-Omni (argmin)", "pairwise_ce_0_8b"),
        ("\\texttt{jina-reranker-v3} (argmin)", "jina_reranker_v3"),
    ):
        r = c2[k]
        c2_rows.append(
            f"{label} & \\multicolumn{{2}}{{c}}{{{r['omission_acc_pct']:.1f}\\%}} & "
            f"\\multicolumn{{2}}{{c}}{{{r['contradiction_acc_pct']:.1f}\\%}} & "
            f"\\multicolumn{{2}}{{c}}{{{r['overall_acc_pct']:.1f}\\%}} \\\\"
        )

    tex = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        "\\caption{\\textbf{Code retrieval and specification-checking evaluations (\\texttt{Scry-0.8B-Omni}, Seed 42).} "
        "Top: single-hop code retrieval on \\texttt{RepoBench-R} ($N{=}500$) and zero-shot $500$-token hunk localization on \\texttt{SWE-bench\\_Lite} ($N{=}300$, standard / aliased file paths). "
        "Bottom: zero-shot omission and contradiction probing ($N{=}300$) before and after full fine-tuning.}\n"
        "\\label{tab:scope_boundaries}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{lcccccc}\n"
        "\\toprule\n"
        "Model / Arm & \\multicolumn{3}{c}{RepoBench-R ($N{=}500$, $|Y^+|{=}1$)} & \\multicolumn{3}{c}{SWE-bench\\_Lite ZS ($N{=}300$)} \\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
        " & Top-1 Std/Ali & Hit@3 & ms & Top-1 Std/Ali & Hit@3 Std/Ali & ms \\\\\n"
        "\\midrule\n"
        + "\n".join(c_rows) + "\n"
        "\\midrule\n"
        "\\textit{C2 Spec Checking ($N{=}300$)} & \\multicolumn{2}{c}{Omissions} & \\multicolumn{2}{c}{Contradictions} & \\multicolumn{2}{c}{Overall} \\\\\n"
        "\\midrule\n"
        + "\n".join(c2_rows) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    _write_tex("table3_scope_boundaries.tex", tex)


def build_appendix_tables() -> None:
    w3_rows = []
    arm_labels = [
        ("whole\\_top1", "whole_top1"),
        ("TF-IDF PRF ($K{=}8$)", "ctrl_tfidf_prf_k8"),
        ("Gen3 (2-pass)", "gen_bridge_3shot"),
        ("GB-w4 (2-pass)", "gen_bridge_3shot_w4"),
        ("GQ4 (2-pass)", "gen_query_w4"),
        ("\\textbf{LIVE-Ada8 (1-stream)}", "live_1stream_adasparse_k8"),
        ("DS(Span+Ada8) (1-stream)", "sec_shafer76_ds_span_ada8"),
        ("DS(Ada8+GQ4) (2-pass)", "sec_shafer76_ds_ada8_gq4"),
    ]
    w3_data = {m: load_frozen_result(f"wave3/wave3_2wiki_sealed_{m}.json") for m in WAVE3_MODEL_TAGS}
    w3_tm = {m: load_frozen_result(f"wave3/wave3_2wiki_timing_{m}.json")["timing_500_bs1"] for m in WAVE3_MODEL_TAGS}
    for label, key in arm_labels:
        cols = []
        for m in WAVE3_MODEL_TAGS:
            a = w3_data[m]["arms"][key]
            cols.append(f"{a['chain_full_pct']:.2f} / {a['e2e_em_pct']:.2f}")
        w3_rows.append(f"{label} & " + " & ".join(cols) + " \\\\")
    w3_rows.append("\\midrule")
    w3_rows.append(
        "Isolated $bs{=}1$ mean latency (vs. GQ4) & "
        + " & ".join(
            f"{w3_tm[m]['live_1stream_adasparse_k8']['mean_ms']:.1f}\\,ms ({w3_tm[m]['derived']['speedup_vs_gq4_mean']:.2f}$\\times$)"
            for m in WAVE3_MODEL_TAGS
        )
        + " \\\\"
    )
    _write_tex(
        "app_a_wave3.tex",
        "\\begin{table}[h]\n\\centering\n"
        "\\caption{\\textbf{Frozen single-stream attention probing on \\texttt{2Wiki} (\\texttt{confirm\\_half1}, $N{=}2{,}642$, $398.5$K corpus).} "
        "Chain Recall / downstream Exact Match (\\%) across three frozen model families.}\n"
        "\\label{tab:app_wave3}\n\\scriptsize\n"
        "\\begin{tabular}{lccc}\n\\toprule\n"
        "Arm (Chain / EM \\%) & Qwen3.5-4B & Llama-3.1-8B & Mistral-7B-v0.3 \\\\\n\\midrule\n"
        + "\n".join(w3_rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )

    d2 = load_frozen_result("phase3/exp_p3_d2_4sizes.json")["by_size"]
    e1 = load_frozen_result("phase3/exp_p3_e1_4sizes.json")["by_size"]
    c2 = load_frozen_result("phase3/exp_p3_c2_fewshot.json")["by_size"]
    a1 = {t: load_frozen_result(f"phase2/exp_a1_a2_{t}.json")["a1_cells"] for t in ALL_QWEN35_TAGS}
    b_rows = []
    for t, short in zip(ALL_QWEN35_TAGS, ("0.8B", "2B", "4B", "9B")):
        w2r = a1[t]["2wiki"]["arms"]["primary_adasparse_k8"]["chain_full_pct"]
        w2w = a1[t]["2wiki"]["arms"][a1[t]["2wiki"]["best_write_key"]]["chain_full_pct"]
        hpr = a1[t]["hotpotqa"]["arms"]["primary_adasparse_k8"]["chain_full_pct"]
        hpw = a1[t]["hotpotqa"]["arms"][a1[t]["hotpotqa"]["best_write_key"]]["chain_full_pct"]
        msqr = a1[t]["musique"]["arms"]["primary_adasparse_k8"]["chain_full_pct"]
        msqw = a1[t]["musique"]["arms"][a1[t]["musique"]["best_write_key"]]["chain_full_pct"]
        e1h = e1[t]["all_issues"]["hit_at_3_pct"]
        d2a = d2[t]["tasks"]["hop2_missing_1_vs_both_2"]["auroc"]
        c2o_r = c2[t]["read_attn_qmax_cal_p2"]["omission_acc_pct"]
        c2o_d = c2[t]["decoded_2shot_greedy"]["omission_acc_pct"]
        c2c_r = c2[t]["read_attn_qmax_cal_p2"]["contradiction_acc_pct"]
        c2c_d = c2[t]["decoded_2shot_greedy"]["contradiction_acc_pct"]
        b_rows.append(
            f"Qwen3.5-{short} & {w2r:.1f} / {w2w:.1f} & {hpr:.1f} / {hpw:.1f} & {msqr:.1f} / {msqw:.1f} & "
            f"{e1h['wiki_weights_no_refit']:.1f} / {e1h['decoded']:.1f} & "
            f"{d2a['per_head_mass_ridge']:.3f} / {d2a['decoded_yes_no_0shot']:.3f} & "
            f"{c2o_r:.1f} / {c2o_d:.1f} & {c2c_r:.1f} / {c2c_d:.1f} \\\\"
        )
    _write_tex(
        "app_b_scaling.tex",
        "\\begin{table}[h]\n\\centering\n"
        "\\caption{\\textbf{Frozen Read-vs-Write scaling law across Qwen3.5 0.8B--9B.} "
        "Each cell reports Prefill Read / Best Decoded Write: A1 Chain Recall (\\%, 2Wiki $N{=}1{,}500$, HotpotQA $N{=}500$, MuSiQue $N{=}752$), "
        "E1 SWE-bench Hit@3 (\\%, $N{=}707$), D2 Sufficiency AUROC, and C2 Omissions / Contradictions (\\%).}\n"
        "\\label{tab:app_scaling}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{lccccccc}\n\\toprule\n"
        "Size & 2Wiki & Hotpot & MuSiQue & SWE Hit@3 & D2 AUROC & C2 Omit & C2 Contr. \\\\\n\\midrule\n"
        + "\n".join(b_rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )

    b1f2 = load_frozen_result("phase2/exp_b1_f2_eviction_state_only.json")["f2"]["by_kappa"]["kappa_1.0"]
    a3 = load_frozen_result("phase2/exp_a3_gdn_read.json")["models"]
    c_rows = []
    for lk, lv in b1f2["by_len"].items():
        lk_tex = lk.replace("_", "\\_")
        c_rows.append(
            f"F2 State-Only ({lk_tex}, {lv['mean_doc_toks']:.0f} tok) & Full-KV: {lv['full_kv_em_pct']:.1f}\\% & "
            f"GDN-only: {lv['state_only_em_pct']:.1f}\\% & Retention: {lv['retention_pct_of_openbook_gain']:+.1f}\\% \\\\"
        )
    c_rows.append("\\midrule")
    for t, short in zip(ALL_QWEN35_TAGS, ("0.8B", "2B", "4B", "9B")):
        arms = a3[t]["cells"]["2wiki"]["arms"]
        t_sh = paired_binary_noninferiority(arms["shuffled_gdn"]["chain_hits"], arms["gdn_only"]["chain_hits"], margin_pp=0.0)
        t_bo = paired_binary_noninferiority(arms["attn_only"]["chain_hits"], arms["attn_plus_gdn"]["chain_hits"], margin_pp=0.0)
        c_rows.append(
            f"A3 GDN Adjoint (Qwen3.5-{short}, 2Wiki) & GDN vs. Shuf: {t_sh['diff_pp']:+.1f}\\,pp & "
            f"Attn+GDN vs. Attn: {t_bo['diff_pp']:+.1f}\\,pp & 95\\% CI: [{t_bo['tango_95_ci_pp'][0]:+.1f}, {t_bo['tango_95_ci_pp'][1]:+.1f}] \\\\"
        )
    _write_tex(
        "app_c_hybrid_gdn.tex",
        "\\begin{table}[h]\n\\centering\n"
        "\\caption{\\textbf{Hybrid 3:1 GDN:FullAttn state--pointer mechanics.} "
        "Top: F2 state-only verbatim memory (4B, $N{=}250$, closed-book no-doc floor $4.0\\%$ EM). "
        "Bottom: A3 exact backward GDN scattering adjoint ($N{=}500$ 2Wiki).}\n"
        "\\label{tab:app_gdn}\n\\scriptsize\n"
        "\\begin{tabular}{llll}\n\\toprule\nExperiment / Slice & Metric 1 & Metric 2 & Diagnostic \\\\\n\\midrule\n"
        + "\n".join(c_rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )

    s2_c = load_scry_bundle("stage2_code_c2_diag")
    assert s2_c
    t2a = s2_c.get_raw("stage2_summary")["cross_answerer"]
    idx = {(v["answerer_tag"], v["dataset"], v["arm"]): v["summary"] for v in t2a.values()}
    e_rows = []
    for tag, pretty in (
        ("qwen35_4b", "Qwen3.5-4B"),
        ("qwen35_9b", "Qwen3.5-9B"),
        ("llama31_8b", "Llama-3.1-8B"),
        ("mistral_7b", "Mistral-7B-v0.3"),
        ("qwen4_35b_a3b", "Qwen4-35B-A3B MoE"),
    ):
        d50_bs1 = idx[(tag, "musique_dev_d50", "scry_0_8b_bs1")]
        d50_bi = idx[(tag, "musique_dev_d50", "scry_0_8b_bidir")]
        d50_st = idx[(tag, "musique_dev_d50", "stuff_top50")]
        d50_ji = idx[(tag, "musique_dev_d50", "jina_reranker_v3")]
        rb_bs1 = idx[(tag, "regime_b_bm25", "scry_0_8b_bs1_always_escalate")]
        rb_st = idx[(tag, "regime_b_bm25", "stuff_top20")]
        sp_bs1 = d50_st["mean_total_ms"] / d50_bs1["mean_total_ms"]
        e_rows.append(
            f"{pretty} & {d50_st['e2e_em_pct']:.1f} & {d50_ji['e2e_em_pct']:.1f} & {d50_bs1['e2e_em_pct']:.1f} / {d50_bi['e2e_em_pct']:.1f} & "
            f"{d50_bs1['e2e_em_pct'] - d50_st['e2e_em_pct']:+.1f} & {d50_bs1['net_passage_token_compression_vs_stuffing_x']:.1f}$\\times$ & {sp_bs1:.1f}$\\times$ & "
            f"{rb_st['e2e_em_pct']:.1f} $\\to$ {rb_bs1['e2e_em_pct']:.1f} ({rb_bs1['e2e_em_pct'] - rb_st['e2e_em_pct']:+.1f}) \\\\"
        )
    _write_tex(
        "app_e_transfer.tex",
        "\\begin{table}[h]\n\\centering\n"
        "\\caption{\\textbf{Front-end transfer across five frozen answering LLMs (\\texttt{Scry-0.8B}, Seed 42).} "
        "Left: \\texttt{MuSiQue} $d{=}50$ ($N{=}2{,}417$) EM (\\%), passage token compression vs.\\ \\texttt{stuff\\_top50}, and batched pipeline speedup. "
        "Right: two-round $398.5$K BM25 open-corpus EM (\\%, \\texttt{stuff\\_top20} $\\to$ \\texttt{Scry bs=1}).}\n"
        "\\label{tab:app_transfer}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{lccccccc}\n\\toprule\n"
        "Frozen Answerer & Top-50 & Jina-v3 & Scry bs1/bi & $\\Delta$ vs 50 & Net Tok & Batch Spd & Open-Corpus EM \\\\\n\\midrule\n"
        + "\n".join(e_rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )

    s1_d = load_scry_bundle("stage1_diagnostics")
    assert s1_d
    s1_arms = s1_d.get_raw("stage1_summary")["arms"]
    cal_rows = []
    for arm_key, pretty in (
        ("standard_seed42", "Scry standard S42"),
        ("standard_seed43", "Scry standard S43"),
        ("standard_seed44", "Scry standard S44"),
        ("qrepeat_seed42", "Scry qrepeat S42 (bs=1)"),
        ("qrepeat_seed43", "Scry qrepeat S43 (bs=1)"),
        ("qrepeat_seed44", "Scry qrepeat S44 (bs=1)"),
        ("ablation1a_seed42", "Ablation 1A S42"),
        ("mix_hp20k_seed42", "Mix +20K Hotpot S42"),
        ("blockdiag_seed42", "FullAttn block\\_diag\\_flex S42"),
    ):
        sf = s1_arms[arm_key]["sufficiency"]
        pl = sf["id_fitted_platt_vs_t_only_on_2wiki"]
        oof_ece = s1_arms[arm_key]["calibration_closures"]["oof_musique_dev"]["sufficiency_oof"]["platt_2param"]["ece"]
        cal_rows.append(
            f"{pretty} & {sf['musique_dev']['auroc']:.4f} & {sf['2wiki_dev']['auroc']:.4f} & "
            f"{pl['t_only']['ece_2wiki']:.4f} & {pl['platt_2param']['ece_2wiki']:.4f} & "
            f"{oof_ece:.4f} \\\\"
        )
    _write_tex(
        "app_e_calibration.tex",
        "\\begin{table}[h]\n\\centering\n"
        "\\caption{\\textbf{Head-2 sufficiency calibration ($K{=}20$ pools).} "
        "Fitting a two-parameter Platt scaler on \\texttt{MuSiQue-dev} curbs worst-seed cross-dataset logit drift (e.g., \\texttt{standard S44}: $0.1206 \\to 0.0647$) while remaining comparable on average for \\texttt{qrepeat} ($0.0602$ vs.\\ $0.0599$ $T$-only mean).}\n"
        "\\label{tab:app_cal}\n\\scriptsize\n"
        "\\begin{tabular}{lccccc}\n\\toprule\n"
        "Checkpoint & ID AUROC & ZS 2Wiki AUROC & 2Wiki ECE ($T$-only) & 2Wiki ECE (2-p Platt) & 5-Fold OOF ECE \\\\\n\\midrule\n"
        + "\n".join(cal_rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )

    s1_qr = load_scry_bundle("stage1_routing_qrepeat")
    s1_oth = load_scry_bundle("stage1_routing_other")
    assert s1_qr and s1_oth
    ps_rows = []
    for lbl, bndl, tmpl, sub, suf in (
        ("Pairwise-CE-0.8B (3-seed)", s1_oth, "pairwise_ce_0.8b_seed{s}", "eval", ""),
        ("Scry-0.8B standard (3-seed)", s1_oth, "scry_0.8b_seed{s}", "eval", ""),
        ("Scry-0.8B qrepeat bs=1 (3-seed)", s1_qr, "scry_0.8b_qrepeat_seed{s}", "eval", ""),
        ("Scry-0.8B qrepeat bidir (3-seed)", s1_qr, "scry_0.8b_qrepeat_seed{s}", "eval_bidir", "_bidir"),
    ):
        m_all, m_34, m_f1, m_es, w_all, h_all = [], [], [], [], [], []
        for s in (42, 43, 44):
            base = tmpl.format(s=s)
            arm = base.replace(".", "_") + suf
            msq_key = f"{base}/{sub}/musique_dev_{arm}"
            locked_tau = float(bndl.get_raw(msq_key).get("tau_sel", 0.002))
            rm = _recompute_routing(bndl.get_items(msq_key), tau_sel=locked_tau, use_stored_dynamic=True)
            rw = _recompute_routing(bndl.get_items(f"{base}/{sub}/2wiki_dev_{arm}"), tau_sel=locked_tau, use_stored_dynamic=True)
            rh = _recompute_routing(bndl.get_items(f"{base}/{sub}/hotpotqa_val_{arm}"), tau_sel=locked_tau, use_stored_dynamic=True)
            m_all.append(rm["kg"]); m_34.append(rm["kg34"])
            m_f1.append(rm["f1_dyn"]); m_es.append(rm["es_dyn"])
            w_all.append(rw["kg"]); h_all.append(rh["kg"])
        ps_rows.append(
            f"{lbl} & {_fmt_pm(*_mean_std(m_all))} & {_fmt_pm(*_mean_std(m_34))} & "
            f"{_fmt_pm(*_mean_std(m_f1))} & {_fmt_pm(*_mean_std(m_es))} & "
            f"{_fmt_pm(*_mean_std(w_all))} & {_fmt_pm(*_mean_std(h_all))} \\\\"
        )
    _write_tex(
        "app_e_per_seed.tex",
        "\\begin{table}[h]\n\\centering\n"
        "\\caption{\\textbf{Stage-1 3-seed mean $\\pm$ sample std (Seeds 42--44) and locked-$\\tau_{\\text{sel}}$ Passage F1 / Exact-Set EM on MuSiQue.} "
        "Recomputed directly from raw per-item scores and probabilities at each checkpoint's calibrated $\\tau_{\\text{sel}}$ ($0.05$ for \\texttt{Pairwise-CE} and \\texttt{standard}; $0.0020\\text{--}0.0023$ for \\texttt{qrepeat}), matching Table~\\ref{tab:regime_a} Panel~B.}\n"
        "\\label{tab:app_per_seed}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{lcccccc}\n\\toprule\n"
        "Model (3-Seed) & MuSiQue All & MuSiQue 3--4h & Passage F1 & Exact-Set & 2Wiki ZS & Hotpot ZS \\\\\n\\midrule\n"
        + "\n".join(ps_rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )

    s3_r = load_scry_bundle("stage3_routed", optional=True)
    s3_a = load_scry_bundle("stage3_answerers", optional=True)
    s3_d = load_scry_bundle("stage3_diagnostics", optional=True)
    gold = load_gold_answers()
    if s3_r is not None and s3_a is not None and s3_d is not None and "reserve_half2" in gold:
        g_s3 = gold["reserve_half2"]
        s3_rows = []
        for bank, b_lbl in (("bm25", "BM25"), ("bge_m3", "BGE-M3")):
            for mode, m_lbl in (("bs1", "bs=1"), ("bidir", "bidir")):
                r_bf = [int(x["turn2_chain_hit"]) for x in s3_r.get_items(f"routed/routed_s3_{bank}_scry_omni_bf16_{mode}")]
                r_i4 = [int(x["turn2_chain_hit"]) for x in s3_r.get_items(f"routed/routed_s3_{bank}_scry_omni_int4_{mode}")]
                e4_bf, _ = _recompute_em(s3_a.get_items(f"answerer/s3_qwen35_4b_{bank}_scry_omni_bf16_{mode}_always_escalate"), g_s3)
                e4_i4, _ = _recompute_em(s3_a.get_items(f"answerer/s3_qwen35_4b_{bank}_scry_omni_int4_{mode}_always_escalate"), g_s3)
                e9_bf, _ = _recompute_em(s3_a.get_items(f"answerer/s3_qwen35_9b_{bank}_scry_omni_bf16_{mode}_always_escalate"), g_s3)
                e9_i4, _ = _recompute_em(s3_a.get_items(f"answerer/s3_qwen35_9b_{bank}_scry_omni_int4_{mode}_always_escalate"), g_s3)
                el_bf, _ = _recompute_em(s3_a.get_items(f"answerer/s3_llama31_8b_{bank}_scry_omni_bf16_{mode}_always_escalate"), g_s3)
                el_i4, _ = _recompute_em(s3_a.get_items(f"answerer/s3_llama31_8b_{bank}_scry_omni_int4_{mode}_always_escalate"), g_s3)
                ch_bf, ch_i4 = 100.0 * np.mean(r_bf), 100.0 * np.mean(r_i4)
                s3_rows.append(
                    f"{b_lbl} {m_lbl} (BF16 / W4W8) & {ch_bf:.2f} / {ch_i4:.2f} & {ch_i4 - ch_bf:+.2f} & "
                    f"{e4_bf:.2f} / {e4_i4:.2f} & {e9_bf:.2f} / {e9_i4:.2f} & {el_bf:.2f} / {el_i4:.2f} \\\\"
                )
        lin_ch, lin_4, lin_9, lin_l = [], [], [], []
        for s in (42, 43, 44):
            lin_ch.append(100.0 * np.mean([int(x["turn2_chain_hit"]) for x in s3_r.get_items(f"routed/routed_s3_bm25_qrepeat_seed{s}_bs1")]))
            lin_4.append(_recompute_em(s3_a.get_items(f"answerer/s3_qwen35_4b_bm25_qrepeat_seed{s}_bs1_always_escalate"), g_s3)[0])
            lin_9.append(_recompute_em(s3_a.get_items(f"answerer/s3_qwen35_9b_bm25_qrepeat_seed{s}_bs1_always_escalate"), g_s3)[0])
            lin_l.append(_recompute_em(s3_a.get_items(f"answerer/s3_llama31_8b_bm25_qrepeat_seed{s}_bs1_always_escalate"), g_s3)[0])
        s3_rows.append("\\midrule")
        s3_rows.append(
            f"Stage-1 qrepeat 3-seed (BM25 bs=1) & {_fmt_pm(*_mean_std(lin_ch), 2)} & -- & "
            f"{_fmt_pm(*_mean_std(lin_4), 2)} & {_fmt_pm(*_mean_std(lin_9), 2)} & {_fmt_pm(*_mean_std(lin_l), 2)} \\\\"
        )
        oi_bi = s3_d.get_summary("diagnostics/order_invariance_s3_scry_omni_bf16_bidir")
        oi_i4 = s3_d.get_summary("diagnostics/order_invariance_s3_scry_omni_int4_bidir")
        sf_bs1 = s3_d.get_summary("diagnostics/sufficiency_s3_scry_omni_bf16_bs1")
        sf_i4 = s3_d.get_summary("diagnostics/sufficiency_s3_scry_omni_int4_bs1")
        sf_bi = s3_d.get_summary("diagnostics/sufficiency_s3_scry_omni_bf16_bidir")
        sf_bi4 = s3_d.get_summary("diagnostics/sufficiency_s3_scry_omni_int4_bidir")
        _write_tex(
            "app_e_stage3.tex",
            "\\begin{table}[h]\n\\centering\n"
            "\\caption{\\textbf{Held-out \\texttt{2Wiki} test split (\\texttt{reserve\\_half2}, $N{=}2{,}643$): BF16 vs.\\ Mixed W4/W8 GPTQ and 3-seed Stage-1 comparison.} "
            f"Bidirectional order-invariance: BF16 / W4W8 Hit Flip {oi_bi['hit_flip_rate_pct']:.2f}\\% / {oi_i4['hit_flip_rate_pct']:.2f}\\%, "
            f"$|\\text{{Gap}}|$ {oi_bi['abs_directional_gap_pp']:.2f} / {oi_i4['abs_directional_gap_pp']:.2f}\\,pp; "
            f"$K{{=}}20$ sufficiency (BF16 / W4W8): $bs{{=}}1$ AUROC {sf_bs1['auroc']:.4f} / {sf_i4['auroc']:.4f}, Platt ECE {sf_bs1['ece']:.4f} / {sf_i4['ece']:.4f}; "
            f"\\texttt{{bidir}} AUROC {sf_bi['auroc']:.4f} / {sf_bi4['auroc']:.4f}, Platt ECE {sf_bi['ece']:.4f} / {sf_bi4['ece']:.4f}.}}\n"
            "\\label{tab:app_stage3}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n"
            "\\begin{tabular}{lccccc}\n\\toprule\n"
            "Test Arm ($N{=}2{,}643$, always-escalate) & Chain (\\%) & $\\Delta$ Ch & Qwen3.5-4B EM & Qwen3.5-9B EM & Llama-3.1-8B EM \\\\\n\\midrule\n"
            + "\n".join(s3_rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        )


def main() -> None:
    macros: Dict[str, str] = {}
    build_table1_regime_a(macros)
    build_table2_regime_b_sealed(macros)
    build_table3_scope_boundaries()
    build_appendix_tables()

    macro_lines = [
        "% Auto-generated by paper/generate_tables.py; do not edit by hand",
        *[f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())],
    ]
    _write_tex("macros.tex", "\n".join(macro_lines))
    print(f"Generated {len(list(TABLES_DIR.glob('*.tex')))} LaTeX table/macro files in {TABLES_DIR}")


if __name__ == "__main__":
    main()
