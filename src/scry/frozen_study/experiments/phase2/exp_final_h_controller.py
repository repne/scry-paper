from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np

from scry.frozen_study.retrieval.prompts import extract_oracle_additions_multi, score_arm_multi
from scry.frozen_study.experiments.common import RESULTS_P2, ensure_dirs, load_dataset_cell
from scry.frozen_study.stats.noninferiority import paired_binary_noninferiority


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="H: Combined Controller Realizable Simulation (CPU)")
    ap.parse_args()
    ensure_dirs()
    t0 = time.time()
    p_c1 = RESULTS_P2 / "exp_c1_question_side_read.json"
    p_b2 = RESULTS_P2 / "exp_b2_second_read.json"
    p_d1 = RESULTS_P2 / "exp_d1_confidence_cascade.json"
    p_a1 = RESULTS_P2 / "exp_a1_a2_qwen35_4b.json"

    if not (p_c1.exists() and p_b2.exists() and p_a1.exists() and p_d1.exists()):
        print("[H SKIP] Waiting for exp_a1_a2_qwen35_4b, exp_c1, exp_d1, and exp_b2 results!", flush=True)
        return

    c1 = json.loads(p_c1.read_text(encoding="utf-8"))
    b2 = json.loads(p_b2.read_text(encoding="utf-8"))
    d1 = json.loads(p_d1.read_text(encoding="utf-8"))
    a1 = json.loads(p_a1.read_text(encoding="utf-8"))

    c1_tune = c1["cells"]["musique_tune500"]["arms"]
    best_c1_arm = max(
        ("c1_raw_mass", "c1_rowcol_agree", "c1_dv_gated", "c1_bg_logodds"),
        key=lambda k: c1_tune[k]["chain_full_pct"],
    )
    b2_agg_fixed = "sum"

    out: Dict[str, Any] = {
        "experiment": "H_Combined_Controller_Realizable_Simulation_CPU",
        "selected_c1_arm_from_musique500": best_c1_arm,
        "fixed_b2_agg": b2_agg_fixed,
        "cells": {},
    }

    for cname in ("2wiki", "hotpotqa"):
        cell = load_dataset_cell(cname)
        sub_meta = cell["meta"][:500]
        sub_p1 = cell["p1_all"][:500]
        bp = cell["bp"]
        or_d = extract_oracle_additions_multi(sub_meta, bp, sub_p1)

        c1_key = f"{cname}_panel500"
        h_base = np.array(c1["cells"][c1_key]["arms"]["baseline_ada8"]["chain_hits"], dtype=np.int64)
        h_c1 = np.array(c1["cells"][c1_key]["arms"][best_c1_arm]["chain_hits"], dtype=np.int64)
        h_ds = np.array(a1["a1_cells"][cname]["arms"]["sec_shafer76_ds_span_ada8"]["chain_hits"][:500], dtype=np.int64)
        h_gq4 = np.array(a1["a1_cells"][cname]["arms"]["gen_query_w4"]["chain_hits"][:500], dtype=np.int64)

        b2_ada_arms = b2["cells"][cname]["rerank_ada8_top10"]["arms"]
        h_b2 = np.array(b2_ada_arms[b2_agg_fixed]["chain_hits"], dtype=np.int64)

        c1_picks = c1["cells"][c1_key]["p2_picks"][best_c1_arm]
        b2_picks = b2_ada_arms[b2_agg_fixed]["p2_picks"]
        fused_p2: List[List[int]] = []
        for i in range(500):
            pair: List[int] = []
            for cand in (b2_picks[i][:1] + c1_picks[i][:1] + b2_picks[i][1:] + c1_picks[i][1:]):
                if cand not in pair:
                    pair.append(cand)
                if len(pair) == 2:
                    break
            fused_p2.append(pair)
        sc_fused = score_arm_multi(sub_meta, sub_p1, fused_p2, ["c1_b2_rankfuse"] * 500, or_d["mention_in_p1"])
        h_fused = np.array(sc_fused["chain_hits"], dtype=np.int64)

        d1_conf = np.array(d1["cells"][cname]["oof_4b_prefill_em_prob"], dtype=np.float64)
        esc_ord = np.argsort(d1_conf)

        def _route_hits(base_h: np.ndarray, esc_h: np.ndarray, frac: float) -> np.ndarray:
            k = int(round(frac * len(base_h)))
            use_esc = np.zeros(len(base_h), dtype=bool)
            if k > 0:
                use_esc[esc_ord[:k]] = True
            return np.where(use_esc, esc_h, base_h)

        h_ctrl_25 = _route_hits(h_b2, h_gq4, 0.25)
        h_ctrl_50 = _route_hits(h_b2, h_gq4, 0.50)

        em_base = np.array(a1["a1_cells"][cname]["arms"]["primary_adasparse_k8"]["em_hits"][:500], dtype=np.int64)
        em_b2 = np.array(b2_ada_arms[b2_agg_fixed]["em_hits"][:500], dtype=np.int64)
        em_gq4 = np.array(a1["a1_cells"][cname]["arms"]["gen_query_w4"]["em_hits"][:500], dtype=np.int64)
        em_ctrl_25 = _route_hits(em_b2, em_gq4, 0.25)
        em_ctrl_50 = _route_hits(em_b2, em_gq4, 0.50)

        oracle_1stream = np.maximum.reduce([h_base, h_c1, h_ds, h_b2])
        oracle_all = np.maximum(oracle_1stream, h_gq4)
        oracle_em_all = np.maximum.reduce([em_base, em_b2, em_gq4])

        best_single_name, best_single_hits = max(
            [("base_ada8", h_base), (f"c1_{best_c1_arm}", h_c1), ("shafer_ds", h_ds), (f"b2_{b2_agg_fixed}", h_b2)],
            key=lambda kv: float(kv[1].mean()),
        )

        out["cells"][cname] = {
            "n": len(h_base),
            "best_single_1stream": best_single_name,
            "chain_pct": {
                "base_ada8": round(100.0 * float(h_base.mean()), 2),
                f"c1_{best_c1_arm}": round(100.0 * float(h_c1.mean()), 2),
                "shafer_ds": round(100.0 * float(h_ds.mean()), 2),
                f"b2_{b2_agg_fixed}": round(100.0 * float(h_b2.mean()), 2),
                "gq4_2pass": round(100.0 * float(h_gq4.mean()), 2),
                "realizable_1stream_c1_b2_rankfuse": round(100.0 * float(h_fused.mean()), 2),
                "realizable_d1_esc25_b2_to_gq4": round(100.0 * float(h_ctrl_25.mean()), 2),
                "realizable_d1_esc50_b2_to_gq4": round(100.0 * float(h_ctrl_50.mean()), 2),
                "oracle_1stream_ceiling": round(100.0 * float(oracle_1stream.mean()), 2),
                "oracle_all_with_gq4_ceiling": round(100.0 * float(oracle_all.mean()), 2),
            },
            "em_pct": {
                "base_ada8": round(100.0 * float(em_base.mean()), 2),
                f"b2_{b2_agg_fixed}": round(100.0 * float(em_b2.mean()), 2),
                "gq4_2pass": round(100.0 * float(em_gq4.mean()), 2),
                "realizable_d1_esc25_b2_to_gq4": round(100.0 * float(em_ctrl_25.mean()), 2),
                "realizable_d1_esc50_b2_to_gq4": round(100.0 * float(em_ctrl_50.mean()), 2),
                "oracle_em_ceiling": round(100.0 * float(oracle_em_all.mean()), 2),
            },
            "tango_rankfuse_vs_best_single": paired_binary_noninferiority(best_single_hits.tolist(), h_fused.tolist(), margin_pp=0.0),
            "tango_ctrl25_vs_best_single": paired_binary_noninferiority(best_single_hits.tolist(), h_ctrl_25.tolist(), margin_pp=0.0),
            "tango_ctrl25_em_vs_base": paired_binary_noninferiority(em_base.tolist(), em_ctrl_25.tolist(), margin_pp=0.0),
            "overlap_matrix_unique_wins_over_base": {
                "c1_only": int(((h_c1 == 1) & (h_base == 0)).sum()),
                "b2_only": int(((h_b2 == 1) & (h_base == 0)).sum()),
                "ds_only": int(((h_ds == 1) & (h_base == 0)).sum()),
                "gq4_only": int(((h_gq4 == 1) & (h_base == 0)).sum()),
            },
        }
        print(f"[H {cname:8s}] Chain={json.dumps(out['cells'][cname]['chain_pct'])} | EM={json.dumps(out['cells'][cname]['em_pct'])}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    (RESULTS_P2 / "exp_h_combined_controller.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
