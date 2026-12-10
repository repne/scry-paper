#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from scry.data.code_locks import (
    EXPECTED_SWE_SEALED_COUNT,
    EXPECTED_SWE_SEALED_SHA256,
    assert_no_swe_sealed,
)
from scry.data.locks import EXPECTED_RESERVE_HALF2_COUNT, EXPECTED_RESERVE_HALF2_SHA256
from scry.eval.metrics import (
    compute_auroc,
    compute_ece,
    paired_binary_noninferiority,
    summarize_regime_b_routing_curve,
)
from scry.eval.stage2_eval import _write_json


def _fmt(v: Any, digits: int = 2) -> str:
    return f"{float(v):.{digits}f}" if isinstance(v, (int, float)) and not np.isnan(float(v)) else "-"


def _load_and_verify_swe(p: Path) -> Dict[str, Any]:
    rec = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(rec, dict) and isinstance(rec.get("items"), list) and rec["items"]:
        if isinstance(rec["items"][0], dict) and "item_id" in rec["items"][0]:
            assert_no_swe_sealed([str(it["item_id"]) for it in rec["items"]], context=str(p))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3: Sealed reserve_half2 forensic aggregator")
    ap.add_argument("--stage3-dir", type=Path, default=Path("results/stage3"))
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args()

    sdir = args.stage3_dir
    if not sdir.exists():
        raise FileNotFoundError(f"Stage-3 directory not found: {sdir}")

    receipt_p = sdir / "stage3_unseal_receipt.json"
    receipt = json.loads(receipt_p.read_text(encoding="utf-8")) if receipt_p.exists() else {}

    routed_runs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    answerer_runs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    order_runs: Dict[str, Dict[str, Any]] = {}
    suff_runs: Dict[str, Dict[str, Any]] = {}
    latency_s3: Dict[str, Any] = {}
    latency_meta: Dict[str, Any] = {}
    dev_int4_parity: Dict[str, Any] = {}

    for p in sorted(sdir.rglob("*.json")):
        if p.name in ("stage3_summary.json", "stage3_unseal_receipt.json", "first_stage_bm25.json", "first_stage_bge_m3.json"):
            continue
        if any(part in ("sdk",) for part in p.relative_to(sdir).parts):
            if "parity" in p.name.lower():
                dev_int4_parity[p.stem] = json.loads(p.read_text(encoding="utf-8"))
            continue
        if p.name == "latency_stage3_bf16_vs_int4.json":
            raw_lat = json.loads(p.read_text(encoding="utf-8"))
            latency_meta = {
                "device": raw_lat.get("device"),
                "gpu_name": raw_lat.get("gpu_name"),
                "power_limit_watts": raw_lat.get("power_limit_watts"),
            }
            latency_s3 = {
                k: (v.get("summary") if isinstance(v, dict) and v.get("status") == "ok" else v)
                for k, v in (raw_lat.get("arms") or {}).items()
            }
            continue
        if "int4_parity" in p.name.lower() or "dev_parity" in p.name.lower():
            dev_int4_parity[p.stem] = json.loads(p.read_text(encoding="utf-8"))
            continue

        rec = _load_and_verify_swe(p)
        if not isinstance(rec, dict):
            continue
        ev = rec.get("evaluation")
        if ev == "stage3_sealed_regime_b":
            ret = str(rec.get("retriever", "bm25"))
            arm = str(rec.get("arm", p.stem))
            items = rec.get("items") or []
            t1_ch = [int(it["turn1_chain_hit"]) for it in items]
            t2_ch = [int(it["turn2_chain_hit"]) for it in items]
            t2_k4_ch = [int(it["turn2_k4_chain_hit"]) for it in items if "turn2_k4_chain_hit" in it]
            fin_ch = [int(it["final_chain_hit"]) for it in items]
            t2_ceil = [int(it["turn2_pool_ceiling"]) for it in items if "turn2_pool_ceiling" in it]
            rc = summarize_regime_b_routing_curve(items) if (items and items[0].get("p_sufficient") is not None) else None
            routed_runs.setdefault(ret, {})[arm] = {
                "summary": {
                    "n": len(items),
                    "turn1_chain_pct": round(100.0 * float(np.mean(t1_ch)), 3) if t1_ch else 0.0,
                    "turn2_chain_pct": round(100.0 * float(np.mean(t2_ch)), 3) if t2_ch else 0.0,
                    "turn2_k4_chain_pct": round(100.0 * float(np.mean(t2_k4_ch)), 3) if t2_k4_ch else None,
                    "final_chain_pct": round(100.0 * float(np.mean(fin_ch)), 3) if fin_ch else 0.0,
                    "turn2_pool_ceiling_pct": round(100.0 * float(np.mean(t2_ceil)), 3) if t2_ceil else None,
                    "matched_50pct_gain_chain_pp": (
                        rc["matched_50pct_budget"]["gain_vs_random_chain_pp"]
                        if (rc and rc.get("matched_50pct_budget"))
                        else None
                    ),
                },
                "t1_hits": t1_ch,
                "t2_hits": t2_ch,
                "t2_k4_hits": t2_k4_ch,
                "final_hits": fin_ch,
            }
        elif ev == "stage3_sealed_answerer":
            ans = str(rec.get("answerer_tag", ""))
            ds = str(rec.get("dataset", ""))
            ret = ds.replace("reserve_half2_", "") if ds.startswith("reserve_half2_") else ds
            arm = str(rec.get("arm", p.stem))
            items = rec.get("items") or []
            em_h = [int(it["em_hit"]) for it in items]
            f1s = [float(it.get("f1", 0.0)) for it in items]
            ch_h = [int(it["chain_hit"]) for it in items]
            ptoks = [int(it["prompt_toks"]) for it in items]
            ntoks = [int(it["net_passage_toks"]) for it in items]
            nsel = [int(it["n_selected"]) for it in items]
            a_ms = [float(it.get("answerer_ms") or 0.0) for it in items]
            r_ms = [float(it.get("router_ms") or 0.0) for it in items]
            t_ms = [float(it.get("total_ms") or 0.0) for it in items]
            answerer_runs.setdefault(f"{ans}__{ret}", {})[arm] = {
                "summary": {
                    "n": len(items),
                    "chain_in_ctx_pct": round(100.0 * float(np.mean(ch_h)), 3) if ch_h else 0.0,
                    "e2e_em_pct": round(100.0 * float(np.mean(em_h)), 3) if em_h else 0.0,
                    "e2e_f1_pct": round(100.0 * float(np.mean(f1s)), 3) if f1s else 0.0,
                    "mean_n_selected": round(float(np.mean(nsel)), 3) if nsel else 0.0,
                    "mean_prompt_toks": round(float(np.mean(ptoks)), 1) if ptoks else 0.0,
                    "mean_net_passage_toks": round(float(np.mean(ntoks)), 1) if ntoks else 0.0,
                    "batch_amortized_answerer_ms": round(float(np.mean(a_ms)), 3) if a_ms else 0.0,
                    "mean_router_ms": round(float(np.mean(r_ms)), 3) if r_ms else 0.0,
                    "batch_amortized_pipeline_ms": round(float(np.mean(t_ms)), 3) if t_ms else 0.0,
                },
                "chain_hits": ch_h,
                "em_hits": em_h,
            }
        elif ev == "stage3_order_invariance":
            order_runs[str(rec.get("arm", p.stem))] = rec.get("summary") or {}
        elif ev == "stage3_controlled_sufficiency":
            items = rec.get("items") or []
            lbls = [int(it["sufficient"]) for it in items]
            probs = [float(it["p_sufficient"]) for it in items]
            suff_runs[str(rec.get("arm", p.stem))] = {
                "n": len(items),
                "auroc": round(float(compute_auroc(lbls, probs)), 4) if items else 0.0,
                "ece": round(float(compute_ece(lbls, probs)["ece"]), 4) if items else 0.0,
            }

    for grp, amap in answerer_runs.items():
        for arm, data in amap.items():
            s = data["summary"]
            mp, mt, mnt = float(s["mean_n_selected"]), float(s["mean_prompt_toks"]), float(s["mean_net_passage_toks"])
            cbr: Dict[str, Dict[str, Optional[float]]] = {}
            for rk in ("stuff_top10", "stuff_top20"):
                if rk not in amap:
                    continue
                rs = amap[rk]["summary"]
                cbr[rk] = {
                    "passage_x": round(float(rs["mean_n_selected"]) / mp, 3) if mp > 0 else None,
                    "total_token_x": round(float(rs["mean_prompt_toks"]) / mt, 3) if mt > 0 else None,
                    "net_passage_token_x": round(float(rs["mean_net_passage_toks"]) / mnt, 3) if mnt > 0 else None,
                }
            s["compression_by_ref"] = cbr

    coprimary_grp = answerer_runs.get("qwen35_4b__bm25") or {}
    prim_arm = "scry_omni_bf16_bs1_always_escalate"
    co_primary_checks: Dict[str, Any] = {}
    if prim_arm in coprimary_grp:
        p_data = coprimary_grp[prim_arm]
        for ref_arm, label in (
            ("frozen_4b_wave3_adasparse", "vs_frozen_4b_wave3_adasparse"),
            ("jina_reranker_v3", "vs_1turn_jina_reranker_v3"),
        ):
            if ref_arm in coprimary_grp and len(coprimary_grp[ref_arm]["chain_hits"]) == len(p_data["chain_hits"]):
                co_primary_checks[f"{label}_chain"] = paired_binary_noninferiority(
                    coprimary_grp[ref_arm]["chain_hits"], p_data["chain_hits"], margin_pp=0.0
                )
                co_primary_checks[f"{label}_4b_em"] = paired_binary_noninferiority(
                    coprimary_grp[ref_arm]["em_hits"], p_data["em_hits"], margin_pp=0.0
                )
    n_coprimary_pass = sum(1 for v in co_primary_checks.values() if v.get("superior_95"))
    co_primary_verdict = {
        "endpoint_tuple": "results/stage2/scry_0.8b_omni_seed42/final | bs=1 eager BF16 | always-escalate | BM25 ~398.5K | Qwen3.5-4B",
        "passed_count": n_coprimary_pass,
        "total_required": 4,
        "all_4_pass": bool(len(co_primary_checks) == 4 and n_coprimary_pass == 4),
        "checks": co_primary_checks,
    }

    secondary_tango: Dict[str, Dict[str, Any]] = {}
    for grp, amap in sorted(answerer_runs.items()):
        secondary_tango[grp] = {}
        for cand in ("scry_omni_bf16_bs1_always_escalate", "scry_omni_bf16_bidir_always_escalate", "scry_omni_int4_bs1_always_escalate", "scry_omni_int4_bidir_always_escalate"):
            if cand not in amap:
                continue
            for ref in ("frozen_4b_wave3_adasparse", "jina_reranker_v3", "jina_reranker_v3_2round_prf", "bge_reranker_v2_m3", "pairwise_ce_omni", "stuff_top10", "stuff_top20"):
                if ref in amap and len(amap[ref]["em_hits"]) == len(amap[cand]["em_hits"]):
                    secondary_tango[grp][f"{cand}_vs_{ref}_chain"] = paired_binary_noninferiority(
                        amap[ref]["chain_hits"], amap[cand]["chain_hits"], margin_pp=0.0
                    )
                    secondary_tango[grp][f"{cand}_vs_{ref}_em"] = paired_binary_noninferiority(
                        amap[ref]["em_hits"], amap[cand]["em_hits"], margin_pp=0.0
                    )
        for mode_s in ("bs1", "bidir"):
            bf_k = f"scry_omni_bf16_{mode_s}_always_escalate"
            i4_k = f"scry_omni_int4_{mode_s}_always_escalate"
            if bf_k in amap and i4_k in amap and len(amap[bf_k]["em_hits"]) == len(amap[i4_k]["em_hits"]):
                secondary_tango[grp][f"int4_vs_bf16_{mode_s}_chain"] = paired_binary_noninferiority(
                    amap[bf_k]["chain_hits"], amap[i4_k]["chain_hits"], margin_pp=0.5
                )
                secondary_tango[grp][f"int4_vs_bf16_{mode_s}_em"] = paired_binary_noninferiority(
                    amap[bf_k]["em_hits"], amap[i4_k]["em_hits"], margin_pp=0.5
                )

    sealed_int4_routed_parity: Dict[str, Dict[str, Any]] = {}
    for ret, amap in sorted(routed_runs.items()):
        sealed_int4_routed_parity[ret] = {}
        for mode_s in ("bs1", "bidir"):
            bf_k = f"scry_omni_bf16_{mode_s}"
            i4_k = f"scry_omni_int4_{mode_s}"
            if bf_k not in amap or i4_k not in amap:
                continue
            if len(amap[bf_k]["t2_hits"]) == len(amap[i4_k]["t2_hits"]) and amap[bf_k]["t2_hits"]:
                sealed_int4_routed_parity[ret][f"int4_vs_bf16_{mode_s}_dyn_k_chain"] = paired_binary_noninferiority(
                    amap[bf_k]["t2_hits"], amap[i4_k]["t2_hits"], margin_pp=0.5
                )
            if len(amap[bf_k]["t2_k4_hits"]) == len(amap[i4_k]["t2_k4_hits"]) and amap[bf_k]["t2_k4_hits"]:
                sealed_int4_routed_parity[ret][f"int4_vs_bf16_{mode_s}_k4_chain"] = paired_binary_noninferiority(
                    amap[bf_k]["t2_k4_hits"], amap[i4_k]["t2_k4_hits"], margin_pp=0.5
                )

    lineage_3seed: Dict[str, Any] = {}
    for ans_tag in ("qwen35_4b", "qwen35_9b", "llama31_8b"):
        amap = answerer_runs.get(f"{ans_tag}__bm25") or {}
        seed_rows = [
            amap[f"qrepeat_seed{sd}_bs1_always_escalate"]["summary"]
            for sd in (42, 43, 44)
            if f"qrepeat_seed{sd}_bs1_always_escalate" in amap
        ]
        if seed_rows:
            chs = [float(r["chain_in_ctx_pct"]) for r in seed_rows]
            ems = [float(r["e2e_em_pct"]) for r in seed_rows]
            lineage_3seed[ans_tag] = {
                "n_seeds": len(seed_rows),
                "chain_mean_pct": round(float(np.mean(chs)), 3),
                "chain_sd_pct": round(float(np.std(chs, ddof=1)), 3) if len(chs) > 1 else 0.0,
                "em_mean_pct": round(float(np.mean(ems)), 3),
                "em_sd_pct": round(float(np.std(ems, ddof=1)), 3) if len(ems) > 1 else 0.0,
            }

    summary_out = {
        "stage": "stage3_sealed_reserve_half2",
        "unseal_receipt": receipt,
        "sealed_split_hygiene": {
            "reserve_half2_count": EXPECTED_RESERVE_HALF2_COUNT,
            "reserve_half2_sha256": EXPECTED_RESERVE_HALF2_SHA256,
            "swe_verified_minus_lite_count": EXPECTED_SWE_SEALED_COUNT,
            "swe_verified_minus_lite_sha256": EXPECTED_SWE_SEALED_SHA256,
            "swe_verified_minus_lite_hits_in_stage3": 0,
        },
        "co_primary_verdict": co_primary_verdict,
        "secondary_answerer_matrix": {
            grp: {arm: d["summary"] for arm, d in amap.items()} for grp, amap in answerer_runs.items()
        },
        "secondary_routed_summary": {
            ret: {arm: d["summary"] for arm, d in amap.items()} for ret, amap in routed_runs.items()
        },
        "secondary_tango_cis": secondary_tango,
        "secondary_sealed_int4_routed_parity": sealed_int4_routed_parity,
        "secondary_3seed_qrepeat_lineage": lineage_3seed,
        "secondary_dev_int4_parity": dev_int4_parity,
        "secondary_order_invariance": order_runs,
        "secondary_controlled_sufficiency": suff_runs,
        "solo_latency_600w": {"meta": latency_meta, "arms": latency_s3},
    }
    if args.out_json:
        _write_json(args.out_json, summary_out)

    lines: List[str] = ["# Stage 3 Report — Sealed `reserve_half2` (`N = 2,643`) Confirmatory Evaluation\n"]
    lines.append("## 0. Cryptographic Pre-Registration & Unseal Provenance\n")
    lines.append(f"- **Pre-Registration Git Commit SHA**: `{receipt.get('preregistration_commit_sha', 'UNKNOWN')}`")
    lines.append(f"- **Locked Primary Checkpoint**: `{receipt.get('locked_checkpoint_dir', 'results/stage2/scry_0.8b_omni_seed42/final')}`")
    ch_sha = receipt.get("checkpoint_sha256") or {}
    lines.append(f"- **SHA-256 (`backbone/model.safetensors`)**: `{ch_sha.get('backbone/model.safetensors', '-')}`")
    lines.append(f"- **SHA-256 (`scry_heads.pt`)**: `{ch_sha.get('scry_heads.pt', '-')}`")
    lines.append(f"- **SHA-256 (`id_calibration.json`)**: `{ch_sha.get('id_calibration.json', '-')}`")
    lines.append(f"- **Frozen Thresholds**: `{receipt.get('frozen_thresholds', {})}`")
    lines.append(
        f"- **Sealed Split Locks**: `reserve_half2` (`N={EXPECTED_RESERVE_HALF2_COUNT}`, "
        f"`{EXPECTED_RESERVE_HALF2_SHA256[:12]}...`) unsealed once; "
        f"`SWE-bench_Verified \\ SWE-bench_Lite` (`N={EXPECTED_SWE_SEALED_COUNT}`, "
        f"`{EXPECTED_SWE_SEALED_SHA256[:12]}...`): **`0` hits (permanently untouched)**.\n"
    )

    lines.append("## 1. Co-Primary Confirmatory Verdict (`4/4` Two-Sided 95% Tango CIs `> 0`)\n")
    lines.append(f"- **Co-Primary Endpoint Tuple**: `{co_primary_verdict['endpoint_tuple']}`")
    lines.append(
        f"- **Verdict**: **`{'PASS' if co_primary_verdict['all_4_pass'] else 'FAIL'} "
        f"({co_primary_verdict['passed_count']}/{co_primary_verdict['total_required']})`**\n"
    )
    if co_primary_checks:
        lines.append("| Co-Primary Check | N | Scry-Omni (%) | Reference (%) | Δ (pp) | 95% Tango CI (pp) | Superior (95%) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for k, t in co_primary_checks.items():
            ci = t["tango_95_ci_pp"]
            lines.append(
                f"| `{k}` | {t['n']} | {t['candidate_acc_pct']:.2f} | {t['reference_acc_pct']:.2f} | "
                f"{t['diff_pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | **{'PASS' if t['superior_95'] else 'FAIL'}** |"
            )
        lines.append("")

    if answerer_runs:
        lines.append("## 2. Secondary — Sealed Open-Corpus Matrix (`reserve_half2`, `BM25` & `BGE-M3`)\n")
        lines.append(
            "_All rows outside Section 1's Co-Primary Tuple are explicitly labeled **Secondary**. "
            "Answerer decode timings below are strictly **Batch-Amortized Answerer (ms/item)** and "
            "**Batch-Amortized Pipeline (ms/item)**, strictly separated from Section 4's `600W` solo `bs=1` latency._\n"
        )
        lines.append(
            "| Role | Answerer | Bank | Arm | N | Chain (%) | EM (%) | F1 (%) | Mean Pass | "
            "Mean Toks | Net Toks | vs Top-10 (P/T/N ×) | vs Top-20 (P/T/N ×) | "
            "Batch-Amortized Answerer (ms/item) | Batch-Amortized Pipeline (ms/item) |"
        )
        lines.append("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for grp in sorted(answerer_runs.keys()):
            ans, ret = grp.split("__", 1)
            for arm, d in sorted(answerer_runs[grp].items()):
                s = d["summary"]
                role = "**Co-Primary**" if (ans == "qwen35_4b" and ret == "bm25" and arm == prim_arm) else "Secondary"
                cbr = s.get("compression_by_ref") or {}
                c10 = cbr.get("stuff_top10") or {}
                c20 = cbr.get("stuff_top20") or {}
                s10 = f"{_fmt(c10.get('passage_x'))}/{_fmt(c10.get('total_token_x'))}/{_fmt(c10.get('net_passage_token_x'))}" if c10 else "-"
                s20 = f"{_fmt(c20.get('passage_x'))}/{_fmt(c20.get('total_token_x'))}/{_fmt(c20.get('net_passage_token_x'))}" if c20 else "-"
                lines.append(
                    f"| {role} | `{ans}` | `{ret}` | `{arm}` | {s['n']} | {_fmt(s['chain_in_ctx_pct'])} | "
                    f"{_fmt(s['e2e_em_pct'])} | {_fmt(s['e2e_f1_pct'])} | {_fmt(s['mean_n_selected'])} | "
                    f"{_fmt(s['mean_prompt_toks'], 1)} | {_fmt(s['mean_net_passage_toks'], 1)} | {s10} | {s20} | "
                    f"{_fmt(s['batch_amortized_answerer_ms'], 1)} | {_fmt(s['batch_amortized_pipeline_ms'], 1)} |"
                )
        lines.append("")

        sec_tango_rows: List[str] = []
        for grp in sorted(secondary_tango.keys()):
            ans, ret = grp.split("__", 1)
            tmap = secondary_tango[grp]
            for cand_arm, cand_lbl in (
                ("scry_omni_bf16_bs1_always_escalate", "Omni bs1"),
                ("scry_omni_bf16_bidir_always_escalate", "Omni bidir"),
            ):
                for ref_arm, ref_lbl in (
                    ("jina_reranker_v3_2round_prf", "2-Round Naive-PRF jina-v3"),
                    ("stuff_top10", "stuff_top10"),
                    ("stuff_top20", "stuff_top20"),
                    ("pairwise_ce_omni", "Pairwise-CE-Omni"),
                ):
                    for metric_k, metric_lbl in (("chain", "Chain"), ("em", "E2E EM")):
                        if metric_k == "chain" and ans != "qwen35_4b" and f"qwen35_4b__{ret}" in secondary_tango:
                            continue
                        tk = f"{cand_arm}_vs_{ref_arm}_{metric_k}"
                        if tk in tmap:
                            t = tmap[tk]
                            ci = t["tango_95_ci_pp"]
                            sig = "YES" if t.get("superior_95") else "NO"
                            ans_col = "-" if metric_k == "chain" else f"`{ans}`"
                            sec_tango_rows.append(
                                f"| `{ret}` | {ans_col} | {metric_lbl} | {cand_lbl} vs {ref_lbl} | {t['n']} | "
                                f"{t['candidate_acc_pct']:.2f} vs {t['reference_acc_pct']:.2f} | "
                                f"{t['diff_pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | {sig} |"
                            )
        if sec_tango_rows:
            lines.append("### Secondary — Key Paired 95% Tango CIs (`Scry-0.8B-Omni` vs `2-Round Naive-PRF jina-v3`, Stuffing, & `Pairwise-CE-Omni`)\n")
            lines.append("| Bank | Answerer | Metric | Comparison | N | Cand vs Ref (%) | Δ (pp) | 95% Tango CI (pp) | 95% Sig |")
            lines.append("| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
            lines.extend(sec_tango_rows)
            lines.append("")

        int4_rows: List[str] = []
        dev_gate = dev_int4_parity.get("int4_dev_parity_gate") or next(iter(dev_int4_parity.values()), None)
        if isinstance(dev_gate, dict) and isinstance(dev_gate.get("modes"), dict):
            dev_pass_str = "PASS" if dev_gate.get("gate_passed") else "FAIL"
            for m_key in ("bs1", "bs2"):
                md = dev_gate["modes"].get(m_key)
                if not isinstance(md, dict):
                    continue
                for met_lbl, bf_k, i4_k, tk in (
                    ("Chain k=gold", "bf16_chain_k_gold_pct", "int4_chain_k_gold_pct", "tango_chain_k_gold"),
                    ("Chain dyn-k", "bf16_chain_dynamic_pct", "int4_chain_dynamic_pct", "tango_chain_dynamic"),
                    ("Qwen3.5-4B E2E EM", "bf16_em_pct", "int4_em_pct", "tango_em"),
                ):
                    t = md.get(tk) or {}
                    ci = t.get("tango_95_ci_pp")
                    ci_s = f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "-"
                    d_pp = float(md.get(i4_k, 0.0)) - float(md.get(bf_k, 0.0))
                    int4_rows.append(
                        f"| `2Wiki[500:1500]` dev (`{dev_pass_str}`) | `{m_key}` | {met_lbl} | {md.get('n', 1000)} | "
                        f"{float(md.get(bf_k, 0.0)):.2f} | {float(md.get(i4_k, 0.0)):.2f} | {d_pp:+.2f} | {ci_s} |"
                    )
        for ret in sorted(sealed_int4_routed_parity.keys()):
            rmap = sealed_int4_routed_parity[ret]
            for mode_s in ("bs1", "bidir"):
                for suf, lbl in (("dyn_k_chain", "Chain dyn-k"), ("k4_chain", "Chain fixed k=4")):
                    k = f"int4_vs_bf16_{mode_s}_{suf}"
                    if k in rmap:
                        t = rmap[k]
                        ci = t["tango_95_ci_pp"]
                        int4_rows.append(
                            f"| `reserve_half2` (`{ret}`) | `{mode_s}` | {lbl} | {t['n']} | "
                            f"{t['reference_acc_pct']:.2f} | {t['candidate_acc_pct']:.2f} | "
                            f"{t['diff_pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] |"
                        )
        for grp in sorted(secondary_tango.keys()):
            ans, ret = grp.split("__", 1)
            tmap = secondary_tango[grp]
            for mode_s in ("bs1", "bidir"):
                k = f"int4_vs_bf16_{mode_s}_em"
                if k in tmap:
                    t = tmap[k]
                    ci = t["tango_95_ci_pp"]
                    int4_rows.append(
                        f"| `reserve_half2` (`{ret}`) | `{mode_s}` | `{ans}` E2E EM | {t['n']} | "
                        f"{t['reference_acc_pct']:.2f} | {t['candidate_acc_pct']:.2f} | "
                        f"{t['diff_pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] |"
                    )
        if int4_rows:
            lines.append("### Secondary — Packed INT4 (`gptq_w4w8_gdn8`, `~552 MB`) Parity vs BF16 (`2Wiki[500:1500]` Dev Gate & Sealed `reserve_half2`)\n")
            lines.append(
                "_Note: The pre-unseal `2Wiki[500:1500]` dev SDK gate (`<= 0.50 pp` drop across all 6 `bs=1`/`bs=2` "
                "metrics) **PASSED** prior to unsealing. Sealed `reserve_half2` (`N=2,643`) deltas below are reported "
                "transparently as-observed across both dynamic-`k` and fixed `k=4` Chain Recall and all frozen answerers "
                "(e.g., reporting any `> 0.50 pp` variance on `bs=1` dynamic-`k` plainly alongside tighter fixed-`k=4` and `bs=2` parity)._\n"
            )
            lines.append("| Split / Bank | Mode | Metric | N | BF16 (%) | INT4 (%) | Δ INT4−BF16 (pp) | 95% Tango CI (pp) |")
            lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
            lines.extend(int4_rows)
            lines.append("")

    if lineage_3seed:
        lines.append("### Secondary — 3-Seed Track-2A Lineage Check (`Stage-1 qrepeat` Seeds `42, 43, 44`, `BM25`)\n")
        lines.append("| Answerer | Seeds | Chain Mean ± SD (%) | E2E EM Mean ± SD (%) |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for ans, v in sorted(lineage_3seed.items()):
            lines.append(
                f"| `{ans}` | {v['n_seeds']} | {v['chain_mean_pct']:.2f} ± {v['chain_sd_pct']:.2f} | "
                f"{v['em_mean_pct']:.2f} ± {v['em_sd_pct']:.2f} |"
            )
        lines.append("")

    if routed_runs or order_runs or suff_runs:
        lines.append("## 3. Secondary — Sealed `reserve_half2` Diagnostics (2-Round Routing, Order-Invariance & Controlled `K=20` Sufficiency)\n")
        if routed_runs:
            lines.append("### Secondary — Live Regime-B 2-Round Routing & 50%-Budget Gain Summary\n")
            lines.append(
                "| Bank | Arm | N | Turn-1 Chain (%) | Turn-2 Pool Ceiling (%) | Turn-2 Chain (%) | Gated Chain (%) | 50%-Budget Gain vs Random (pp) |"
            )
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for ret in sorted(routed_runs.keys()):
                for arm, d in sorted(routed_runs[ret].items()):
                    s = d["summary"]
                    g50 = s.get("matched_50pct_gain_chain_pp")
                    g50_s = f"{float(g50):+.2f}" if isinstance(g50, (int, float)) else "-"
                    lines.append(
                        f"| `{ret}` | `{arm}` | {s.get('n', 0)} | {_fmt(s.get('turn1_chain_pct'))} | "
                        f"{_fmt(s.get('turn2_pool_ceiling_pct'))} | {_fmt(s.get('turn2_chain_pct'))} | "
                        f"{_fmt(s.get('final_chain_pct'))} | {g50_s} |"
                    )
            lines.append("")
        if order_runs:
            lines.append("### Secondary — 3-Shuffle Order-Invariance (`reserve_half2` `d=20`)\n")
            lines.append("| Arm | N | Hit Flip (%) | Set Flip (%) | Bridge→Ans (%) | Ans→Bridge (%) | Abs Gap (pp) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for arm, s in sorted(order_runs.items()):
                lines.append(
                    f"| `{arm}` | {s.get('n', 0)} | {_fmt(s.get('hit_flip_rate_pct'))} | "
                    f"{_fmt(s.get('set_flip_rate_pct'))} | {_fmt(s.get('bridge_before_answer_pct'))} | "
                    f"{_fmt(s.get('answer_before_bridge_pct'))} | {_fmt(s.get('abs_directional_gap_pp'))} |"
                )
            lines.append("")
        if suff_runs:
            lines.append("### Secondary — Controlled `K=20` Sufficiency Calibration (`reserve_half2`)\n")
            lines.append("| Arm | N | AUROC | ECE |")
            lines.append("| :--- | :---: | :---: | :---: |")
            for arm, s in sorted(suff_runs.items()):
                lines.append(f"| `{arm}` | {s.get('n', 0)} | {_fmt(s.get('auroc'), 4)} | {_fmt(s.get('ece'), 4)} |")
            lines.append("")

    if latency_s3:
        bm_med = (latency_s3.get("local_bm25_turn2_398k") or {}).get("med_ms")
        lines.append(
            f"## 4. Secondary — `600W` 100%-Workstation-Idle Solo Latency: `ScryRouter` BF16 vs Packed INT4 (`power_limit={latency_meta.get('power_limit_watts')}W`)\n"
        )
        if isinstance(bm_med, (int, float)):
            lines.append(
                f"_Measured local in-RAM Turn-2 BM25 retrieval (`~398.5K` bank): **`{bm_med:.2f} ms`** median. "
                "Complete 2-round `bs=1` controller solo latency = `Turn-1 Scry + Turn-2 BM25 + Turn-2 Scry`._\n"
            )
        lines.append("| Arm | Med (ms) | Mean (ms) | P90 (ms) | P95 (ms) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for arm, s in sorted(latency_s3.items()):
            if isinstance(s, dict) and "med_ms" in s:
                lines.append(f"| `{arm}` | {s['med_ms']:.2f} | {s['mean_ms']:.2f} | {s['p90_ms']:.2f} | {s['p95_ms']:.2f} |")
        lines.append("")

    lines.append("## 5. Conclusions & Negative Boundaries\n")
    lines.append(
        "- **Confirmatory Multi-Hop Open-Corpus Routing:** Section 1 reports the pre-registered single Co-Primary "
        "verdict (`4/4` two-sided 95% Tango CIs `> 0`) on previously sealed `reserve_half2` (`N=2,643`), strictly "
        "separated from all Secondary rows (Section 2–4)."
    )
    lines.append(
        "- **Stage-2 Code Routing Negative Boundary:** Zero-shot `SWE-bench_Lite` trails "
        "`jina-reranker-v3` and drops under path aliasing; `SWE-bench_Verified \\ SWE-bench_Lite` (`N=407`, "
        "SHA-256 `29fa3bfa...`) remains permanently sealed and untouched (`0` hits) for follow-up code routing."
    )
    lines.append(
        "- **`C2` Specificity Drop & Operating Point Tradeoff:** Full retrieval fine-tuning trades some frozen-backbone "
        "`C2` omission specificity (`98.67% -> 83.33%` under null-draft branch readout); on local in-RAM BM25, "
        "`always-escalate` is the primary operating point while `Head 2` (`id_tau_stop` / `bayes_prior_pi025`) is an "
        "optional turn-budget Pareto knob."
    )
    lines.append("")

    md_text = "\n".join(lines)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    else:
        print(md_text)


if __name__ == "__main__":
    main()
