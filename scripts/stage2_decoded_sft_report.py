#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from scry.data.code_locks import (
    EXPECTED_RESERVE_HALF2_COUNT,
    EXPECTED_RESERVE_HALF2_SHA256,
    EXPECTED_SWE_SEALED_COUNT,
    EXPECTED_SWE_SEALED_SHA256,
    assert_stage2_locks,
)
from scry.eval.metrics import (
    compute_auroc,
    compute_ece,
    paired_binary_noninferiority,
    summarize_regime_a_records,
    summarize_regime_b_routing_curve,
)
from scry.eval.stage2_eval import _write_json


def _fmt(v: Any, digits: int = 2) -> str:
    return f"{float(v):.{digits}f}" if isinstance(v, (int, float)) and not np.isnan(float(v)) else "-"


def _load_verified_json(p: Path) -> Dict[str, Any]:
    rec = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(rec, dict) and isinstance(rec.get("items"), list) and rec["items"]:
        if isinstance(rec["items"][0], dict) and "item_id" in rec["items"][0]:
            assert_stage2_locks([str(it["item_id"]) for it in rec["items"]], context=str(p))
    return rec


def _find_json(base_dir: Path, prefix: str, want_ans: Optional[str] = None, subdir: str = "eval") -> Optional[Path]:
    for d in (base_dir / subdir, base_dir):
        if not d.is_dir():
            continue
        if want_ans is None:
            for p in sorted(d.glob(f"{prefix}*.json")):
                if "_ans_" in p.name or p.name.startswith("ans_"):
                    continue
                return p
        else:
            for pat in (f"{prefix}*_ans_*{want_ans}*.json", f"ans_{want_ans}_{prefix}*.json"):
                matches = sorted(d.glob(pat))
                if matches:
                    return matches[0]
    return None


def _extract_regime_a(base_dir: Path, ds: str, subdir: str = "eval") -> Optional[Dict[str, Any]]:
    p_ret = _find_json(base_dir, f"{ds}_", want_ans=None, subdir=subdir)
    if p_ret is None:
        return None
    rec = _load_verified_json(p_ret)
    items = rec.get("items") or []
    s = summarize_regime_a_records(items)
    pv = [int(bool(it["parse_valid"])) for it in items if "parse_valid" in it]
    gt = [int(it["gen_tokens"]) for it in items if "gen_tokens" in it]
    out: Dict[str, Any] = {
        "summary": s,
        "k_gold_hits": [int(it["chain_hit_k_gold"]) for it in items],
        "k4_hits": [int(it["chain_hit_k4"]) for it in items],
        "dyn_hits": [int(it["chain_hit_dynamic"]) for it in items],
        "parse_valid_pct": round(100.0 * float(np.mean(pv)), 2) if pv else None,
        "mean_gen_tokens": round(float(np.mean(gt)), 2) if gt else None,
        "em": {},
    }
    for ans_k, pat in (("4b", "4b"), ("9b", "9b")):
        pa = _find_json(base_dir, f"{ds}_", want_ans=pat, subdir=subdir)
        if pa is not None:
            ra = _load_verified_json(pa)
            ai = ra.get("items") or []
            eh = [int(it["em_hit"]) for it in ai if "em_hit" in it]
            if eh:
                out["em"][ans_k] = {
                    "em_pct": round(100.0 * float(np.mean(eh)), 3),
                    "em_hits": eh,
                }
    return out


def _extract_regime_b(base_dir: Path, ret: str, subdir: str = "eval") -> Optional[Dict[str, Any]]:
    p_ret = _find_json(base_dir, f"regime_b_{ret}_", want_ans=None, subdir=subdir)
    if p_ret is None:
        return None
    rec = _load_verified_json(p_ret)
    items = rec.get("items") or []
    t1 = [int(it["turn1_chain_hit"]) for it in items]
    t2 = [int(it["turn2_chain_hit"]) for it in items]
    fin = [int(it["final_chain_hit"]) for it in items]
    rc = summarize_regime_b_routing_curve(items) if (items and items[0].get("p_sufficient") is not None) else None
    out: Dict[str, Any] = {
        "n": len(items),
        "turn1_chain_pct": round(100.0 * float(np.mean(t1)), 3) if t1 else 0.0,
        "turn2_chain_pct": round(100.0 * float(np.mean(t2)), 3) if t2 else 0.0,
        "final_chain_pct": round(100.0 * float(np.mean(fin)), 3) if fin else 0.0,
        "escalation_rate_pct": round(100.0 * float(np.mean([int(bool(it.get("escalated_at_tau_stop", False))) for it in items])), 2),
        "matched_50pct_gain_pp": rc["matched_50pct_budget"]["gain_vs_random_chain_pp"] if (rc and rc.get("matched_50pct_budget")) else None,
        "t2_hits": t2,
        "final_hits": fin,
        "em": {},
    }
    for ans_k, pat in (("4b", "4b"), ("9b", "9b")):
        pa = _find_json(base_dir, f"regime_b_{ret}_", want_ans=pat, subdir=subdir)
        if pa is not None:
            ra = _load_verified_json(pa)
            ai = ra.get("items") or []
            t2e = [int(it["turn2_em_hit"]) for it in ai if "turn2_em_hit" in it]
            fe = [
                int(it["final_em_hit"] if "final_em_hit" in it else it["binary_stop_em_hit"])
                for it in ai
                if ("final_em_hit" in it or "binary_stop_em_hit" in it)
            ]
            out["em"][ans_k] = {
                "turn2_em_pct": round(100.0 * float(np.mean(t2e)), 3) if t2e else None,
                "final_em_pct": round(100.0 * float(np.mean(fe)), 3) if fe else None,
                "t2_em_hits": t2e,
                "final_em_hits": fe,
            }
    return out


def _extract_diag(base_dir: Path, subdir: str = "eval") -> Dict[str, Any]:
    out: Dict[str, Any] = {"sufficiency": {}, "order_invariance": {}}
    for ds in ("musique_dev", "2wiki_dev"):
        ps = _find_json(base_dir, f"sufficiency_{ds}_", want_ans=None, subdir=subdir)
        if ps is not None:
            r = _load_verified_json(ps)
            its = r.get("items") or []
            lbls = [int(it["sufficient"]) for it in its]
            probs = [float(it["p_sufficient"]) for it in its]
            out["sufficiency"][ds] = {
                "n": len(its),
                "auroc": round(float(compute_auroc(lbls, probs)), 4) if its else 0.0,
                "ece": round(float(compute_ece(lbls, probs)["ece"]), 4) if its else 0.0,
            }
        po = _find_json(base_dir, f"order_invariance_{ds}_", want_ans=None, subdir=subdir)
        if po is not None:
            r = _load_verified_json(po)
            out["order_invariance"][ds] = r.get("summary") or {}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Post-Stage-3 Decoded-SFT Control, Task-2 E2E & Task-3 F1 Report")
    ap.add_argument("--decoded-sft-dir", type=Path, default=Path("results/stage2/decoded_sft_0.8b_seed42"))
    ap.add_argument("--qrepeat-dir", type=Path, default=Path("results/stage1/scry_0.8b_qrepeat_seed42"))
    ap.add_argument("--omni-dir", type=Path, default=Path("results/stage2/scry_0.8b_omni_seed42"))
    ap.add_argument("--latency-d50-e2e", type=Path, default=Path("results/stage2/latency_d50_bs1_e2e.json"))
    ap.add_argument("--latency-stage2-solo", type=Path, default=Path("results/stage2/latency_stage2_d20_d50.json"))
    ap.add_argument("--f1-summary", type=Path, default=Path("results/stage2/dev_f1_exact_set_summary.json"))
    ap.add_argument("--out-md", type=Path, default=Path("results/stage2/DECODED_SFT_CONTROL_REPORT.md"))
    ap.add_argument("--out-json", type=Path, default=Path("results/stage2/decoded_sft_control_summary.json"))
    args = ap.parse_args()

    dsft_train_p = args.decoded_sft_dir / "train_summary.json"
    dsft_train = json.loads(dsft_train_p.read_text(encoding="utf-8")) if dsft_train_p.exists() else {}
    qr_train_p = args.qrepeat_dir / "train_summary.json"
    qr_train = json.loads(qr_train_p.read_text(encoding="utf-8")) if qr_train_p.exists() else {}

    arm_dirs = [
        ("decoded_sft_0_8b_seed42", args.decoded_sft_dir, "eval"),
        ("scry_qrepeat_bs1_seed42", args.qrepeat_dir, "eval"),
        ("scry_qrepeat_bidir_seed42", args.qrepeat_dir, "eval_bidir"),
        ("scry_omni_bs1_seed42", args.omni_dir, "eval"),
        ("scry_omni_bidir_seed42", args.omni_dir, "eval_bidir"),
    ]

    reg_a: Dict[str, Dict[str, Any]] = {}
    reg_b: Dict[str, Dict[str, Any]] = {}
    diags: Dict[str, Dict[str, Any]] = {}
    for tag, dpath, sub in arm_dirs:
        if not dpath.exists():
            continue
        for ds in ("musique_dev", "2wiki_dev", "hotpotqa_val"):
            r = _extract_regime_a(dpath, ds, subdir=sub)
            if r is not None:
                reg_a.setdefault(ds, {})[tag] = r
        for ret in ("bm25", "bge_m3"):
            r = _extract_regime_b(dpath, ret, subdir=sub)
            if r is not None:
                reg_b.setdefault(ret, {})[tag] = r
        dg = _extract_diag(dpath, subdir=sub)
        if dg["sufficiency"] or dg["order_invariance"]:
            diags[tag] = dg

    tango_vs_dsft: Dict[str, Any] = {}
    for ds, amap in reg_a.items():
        if "decoded_sft_0_8b_seed42" not in amap:
            continue
        ref = amap["decoded_sft_0_8b_seed42"]
        for cand_tag in ("scry_qrepeat_bs1_seed42", "scry_qrepeat_bidir_seed42", "scry_omni_bs1_seed42", "scry_omni_bidir_seed42"):
            if cand_tag not in amap:
                continue
            c = amap[cand_tag]
            for mk, hk in (("k_gold", "k_gold_hits"), ("k4", "k4_hits"), ("dyn_k", "dyn_hits")):
                if len(c[hk]) == len(ref[hk]) and ref[hk]:
                    tango_vs_dsft[f"regA_{ds}__{cand_tag}_vs_dsft_{mk}"] = paired_binary_noninferiority(
                        ref[hk], c[hk], margin_pp=0.0
                    )
            for ak in ("4b", "9b"):
                if ak in c["em"] and ak in ref["em"] and len(c["em"][ak]["em_hits"]) == len(ref["em"][ak]["em_hits"]):
                    tango_vs_dsft[f"regA_{ds}__{cand_tag}_vs_dsft_{ak}_em"] = paired_binary_noninferiority(
                        ref["em"][ak]["em_hits"], c["em"][ak]["em_hits"], margin_pp=0.0
                    )

    for ret, amap in reg_b.items():
        if "decoded_sft_0_8b_seed42" not in amap:
            continue
        ref = amap["decoded_sft_0_8b_seed42"]
        for cand_tag in ("scry_qrepeat_bs1_seed42", "scry_qrepeat_bidir_seed42", "scry_omni_bs1_seed42", "scry_omni_bidir_seed42"):
            if cand_tag not in amap:
                continue
            c = amap[cand_tag]
            if len(c["t2_hits"]) == len(ref["t2_hits"]) and ref["t2_hits"]:
                tango_vs_dsft[f"regB_{ret}__{cand_tag}_vs_dsft_always_chain"] = paired_binary_noninferiority(
                    ref["t2_hits"], c["t2_hits"], margin_pp=0.0
                )
            if len(c["final_hits"]) == len(ref["final_hits"]) and ref["final_hits"]:
                tango_vs_dsft[f"regB_{ret}__{cand_tag}_vs_dsft_gated_chain"] = paired_binary_noninferiority(
                    ref["final_hits"], c["final_hits"], margin_pp=0.0
                )
            for ak in ("4b", "9b"):
                if ak in c["em"] and ak in ref["em"]:
                    if len(c["em"][ak]["t2_em_hits"]) == len(ref["em"][ak]["t2_em_hits"]) and ref["em"][ak]["t2_em_hits"]:
                        tango_vs_dsft[f"regB_{ret}__{cand_tag}_vs_dsft_always_{ak}_em"] = paired_binary_noninferiority(
                            ref["em"][ak]["t2_em_hits"], c["em"][ak]["t2_em_hits"], margin_pp=0.0
                        )
                    if len(c["em"][ak]["final_em_hits"]) == len(ref["em"][ak]["final_em_hits"]) and ref["em"][ak]["final_em_hits"]:
                        tango_vs_dsft[f"regB_{ret}__{cand_tag}_vs_dsft_gated_{ak}_em"] = paired_binary_noninferiority(
                            ref["em"][ak]["final_em_hits"], c["em"][ak]["final_em_hits"], margin_pp=0.0
                        )

    dsft_lat_cands = sorted(list(args.decoded_sft_dir.glob("*latency*.json")) + list((args.decoded_sft_dir / "eval").glob("*latency*.json")))
    dsft_lat = json.loads(dsft_lat_cands[0].read_text(encoding="utf-8")) if dsft_lat_cands else {}
    s1_lat_p = args.qrepeat_dir / "eval" / "latency_scry_0_8b_qrepeat_seed42.json"
    s1_lat = json.loads(s1_lat_p.read_text(encoding="utf-8")) if s1_lat_p.exists() else {}
    s2_solo_lat = json.loads(args.latency_stage2_solo.read_text(encoding="utf-8")) if args.latency_stage2_solo.exists() else {}
    e2e_d50 = json.loads(args.latency_d50_e2e.read_text(encoding="utf-8")) if args.latency_d50_e2e.exists() else {}
    f1_data = json.loads(args.f1_summary.read_text(encoding="utf-8")) if args.f1_summary.exists() else {}

    summary_out = {
        "report": "post_stage3_decoded_sft_control_and_e2e_f1",
        "dev_only_lock_hygiene": {
            "reserve_half2_count": EXPECTED_RESERVE_HALF2_COUNT,
            "reserve_half2_sha256": EXPECTED_RESERVE_HALF2_SHA256,
            "reserve_half2_hits": 0,
            "swe_verified_minus_lite_count": EXPECTED_SWE_SEALED_COUNT,
            "swe_verified_minus_lite_sha256": EXPECTED_SWE_SEALED_SHA256,
            "swe_verified_minus_lite_hits": 0,
        },
        "schedule_parity": {
            "decoded_sft_schedule_sha256": dsft_train.get("schedule_sha256"),
            "scry_qrepeat_schedule_sha256": qr_train.get("schedule_sha256"),
            "exact_match": bool(
                dsft_train.get("schedule_sha256")
                and dsft_train.get("schedule_sha256") == qr_train.get("schedule_sha256")
            ),
        },
        "tango_vs_decoded_sft": tango_vs_dsft,
        "diagnostics": diags,
        "decoded_sft_latency": dsft_lat,
        "task2_d50_bs1_e2e": e2e_d50,
        "task3_f1_exact_set": f1_data,
    }
    _write_json(args.out_json, summary_out)

    lines: List[str] = ["# Post-Stage-3 Control Report — `Decoded-SFT-0.8B`, Matched `bs=1` `d=50` E2E Latency, & Zero-`2Wiki` Passage F1\n"]
    lines.append("## 0. Dev-Only Cryptographic Lock & Schedule Parity\n")
    lines.append(
        f"- **Sealed Split Locks:** `reserve_half2` (`N={EXPECTED_RESERVE_HALF2_COUNT}`, `{EXPECTED_RESERVE_HALF2_SHA256[:12]}...`): "
        f"**`0` hits**; `SWE-bench_Verified \\ SWE-bench_Lite` (`N={EXPECTED_SWE_SEALED_COUNT}`, `{EXPECTED_SWE_SEALED_SHA256[:12]}...`): "
        "**`0` hits**."
    )
    lines.append(
        f"- **Matched Schedule Parity (`N=23,938`):** `Decoded-SFT-0.8B` `schedule_sha256 = {dsft_train.get('schedule_sha256', '-')}` "
        f"vs `Scry-0.8B qrepeat_seed42` `{qr_train.get('schedule_sha256', '-')}` "
        f"(Exact Match: **`{summary_out['schedule_parity']['exact_match']}`**).\n"
    )

    lines.append("## 1. Task 1 — `Decoded-SFT-0.8B` Matched Zero-Decode Control vs `Scry-0.8B`\n")
    if reg_a:
        lines.append("### 1a. Regime A (`d=20`) Chain Recall, Frozen `4B`/`9B` E2E EM, & Decode Hygiene\n")
        lines.append("| Dataset | Arm | N | k=gold (%) | 3–4h k=gold (%) | k=4 (%) | dyn-k (%) | 4B EM (%) | 9B EM (%) | Parse Valid (%) | Mean Gen Toks |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for ds in ("musique_dev", "2wiki_dev", "hotpotqa_val"):
            for tag, d in sorted((reg_a.get(ds) or {}).items()):
                s = d["summary"]
                h34 = (s.get("by_hop") or {}).get("3_4_hop", {}).get("chain_recall_k_gold_pct")
                em4 = (d["em"].get("4b") or {}).get("em_pct")
                em9 = (d["em"].get("9b") or {}).get("em_pct")
                lines.append(
                    f"| `{ds}` | `{tag}` | {s.get('n', 0)} | {_fmt(s.get('chain_recall_k_gold_pct'))} | "
                    f"{_fmt(h34)} | {_fmt(s.get('chain_recall_k4_pct'))} | {_fmt(s.get('chain_recall_dynamic_pct'))} | "
                    f"{_fmt(em4)} | {_fmt(em9)} | {_fmt(d.get('parse_valid_pct'))} | {_fmt(d.get('mean_gen_tokens'))} |"
                )
        lines.append("")

    if reg_b:
        lines.append("### 1b. Regime B (`398.4K` `2Wiki[500:1500]`) 2-Round Routing, Binary Stop-Gate, & `4B`/`9B` EM\n")
        lines.append("| Bank | Arm | N | Turn-1 (%) | Always-Esc (%) | Gated (%) | Esc Rate (%) | 50%-Budget Gain (pp) | 4B Always / Gated EM (%) | 9B Always / Gated EM (%) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for ret in ("bm25", "bge_m3"):
            for tag, d in sorted((reg_b.get(ret) or {}).items()):
                g50 = f"{d['matched_50pct_gain_pp']:+.2f}" if isinstance(d.get("matched_50pct_gain_pp"), (int, float)) else "-"
                e4 = d["em"].get("4b") or {}
                e9 = d["em"].get("9b") or {}
                s4 = f"{_fmt(e4.get('turn2_em_pct'))} / {_fmt(e4.get('final_em_pct'))}" if e4 else "-"
                s9 = f"{_fmt(e9.get('turn2_em_pct'))} / {_fmt(e9.get('final_em_pct'))}" if e9 else "-"
                lines.append(
                    f"| `{ret}` | `{tag}` | {d['n']} | {_fmt(d['turn1_chain_pct'])} | {_fmt(d['turn2_chain_pct'])} | "
                    f"{_fmt(d['final_chain_pct'])} | {_fmt(d['escalation_rate_pct'])} | {g50} | {s4} | {s9} |"
                )
        lines.append("")

    if tango_vs_dsft:
        lines.append("### 1c. Paired Two-Sided 95% Tango CIs (`Scry-0.8B` vs `Decoded-SFT-0.8B`)\n")
        lines.append("| Comparison | N | Scry (%) | Decoded-SFT (%) | Δ (pp) | 95% Tango CI (pp) | 95% Sig |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for k, t in sorted(tango_vs_dsft.items()):
            ci = t["tango_95_ci_pp"]
            lines.append(
                f"| `{k}` | {t['n']} | {t['candidate_acc_pct']:.2f} | {t['reference_acc_pct']:.2f} | "
                f"{t['diff_pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | {'YES' if t.get('superior_95') else 'NO'} |"
            )
        lines.append("")

    if diags:
        def _fmt_oi(oi: Dict[str, Any]) -> str:
            hf = oi.get("chain_hit_flip_rate_k_gold_pct", oi.get("hit_flip_rate_pct"))
            ag = (oi.get("directional_split") or {}).get("abs_gap_k_gold_pp", oi.get("abs_directional_gap_pp"))
            if hf is None and ag is None:
                return "-"
            return f"{_fmt(hf)}% / {_fmt(ag)} pp"

        lines.append("### 1d. Diagnostics — Controlled `K=20` Sufficiency & 3-Shuffle Order-Invariance\n")
        lines.append("| Arm | MuSiQue AUROC / ECE | 2Wiki AUROC / ECE | MuSiQue Hit-Flip / Abs Gap | 2Wiki Hit-Flip / Abs Gap |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for tag, dg in sorted(diags.items()):
            sm = dg["sufficiency"].get("musique_dev") or {}
            sw = dg["sufficiency"].get("2wiki_dev") or {}
            om = dg["order_invariance"].get("musique_dev") or {}
            ow = dg["order_invariance"].get("2wiki_dev") or {}
            lines.append(
                f"| `{tag}` | {_fmt(sm.get('auroc'), 4)} / {_fmt(sm.get('ece'), 4)} | "
                f"{_fmt(sw.get('auroc'), 4)} / {_fmt(sw.get('ece'), 4)} | "
                f"{_fmt_oi(om)} | {_fmt_oi(ow)} |"
            )
        lines.append("")

    if dsft_lat or s2_solo_lat or s1_lat:
        lines.append("### 1e. `600.00 W` Solo `bs=1` Controller Latency Pareto (`d=20` & `d=50`)\n")
        lines.append("| Arm | Pool | Runtime | Med (ms) | Mean (ms) | P90 (ms) | Mean Decoded Toks |")
        lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: |")
        for k, v in sorted((dsft_lat.get("arms") or {}).items()):
            sm = v.get("summary") if isinstance(v, dict) else None
            if isinstance(sm, dict) and "med_ms" in sm:
                pool_d = str(v.get("pool_depth") or v.get("dataset") or "-").replace("musique_", "")
                rt = str(v.get("runtime") or v.get("mode") or "-")
                lines.append(
                    f"| `decoded_sft_{k}` | `{pool_d}` | `{rt}` | "
                    f"{sm['med_ms']:.2f} | {sm['mean_ms']:.2f} | {sm['p90_ms']:.2f} | {_fmt(v.get('mean_gen_tokens'))} |"
                )
        if isinstance(s1_lat.get("compiled"), dict) and "med_ms" in s1_lat["compiled"]:
            sm = s1_lat["compiled"]
            lines.append(
                f"| `scry_0_8b_qrepeat_bs1_d20_compiled` | `d20` | `{s1_lat.get('compile_mode_used', 'compiled')}` | "
                f"{sm['med_ms']:.2f} | {sm['mean_ms']:.2f} | {sm['p90_ms']:.2f} | 0.00 |"
            )
        for k in (
            "scry_0_8b_bs1_d20_eager",
            "scry_0_8b_bs1_d50_eager",
            "scry_0_8b_bidir_d20_eager",
            "scry_0_8b_bidir_d50_eager",
            "scry_0_8b_omni_bs1_d20_eager",
            "scry_0_8b_omni_bs1_d50_eager",
            "pairwise_ce_0_8b_d20_eager",
            "pairwise_ce_0_8b_d50_eager",
        ):
            v = (s2_solo_lat.get("arms") or {}).get(k)
            if isinstance(v, dict) and isinstance(v.get("summary"), dict):
                sm = v["summary"]
                lines.append(
                    f"| `{k}` | `{v.get('pool_depth', '-')}` | `{v.get('runtime', 'eager_bf16')}` | "
                    f"{sm['med_ms']:.2f} | {sm['mean_ms']:.2f} | {sm['p90_ms']:.2f} | 0.00 |"
                )
        lines.append("")

    if e2e_d50.get("answerers"):
        lines.append(f"## 2. Task 2 — Matched Single-Query `bs=1` vs `bs=1` `d=50` E2E Latency (`600.00 W`, `n={e2e_d50.get('n_bench', 100)}`)\n")
        lines.append("| Answerer | Arm | Mean Toks | Router Med (ms) | Answerer Med (ms) | E2E Med (ms) | E2E Mean (ms) | E2E P90 (ms) | Speedup vs `stuff_top50` (Med / Mean ×) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for ans_tag, arec in sorted(e2e_d50["answerers"].items()):
            for arm_k in ("stuff_top50", "scry_qrepeat_bs1", "scry_omni_bs1"):
                a = (arec.get("arms") or {}).get(arm_k)
                if not a:
                    continue
                sp = (
                    f"{_fmt(a.get('speedup_vs_stuff_top50_med_x'))}× / {_fmt(a.get('speedup_vs_stuff_top50_mean_x'))}×"
                    if arm_k != "stuff_top50"
                    else "1.00× / 1.00×"
                )
                lines.append(
                    f"| `{ans_tag}` | `{arm_k}` | {_fmt(a.get('mean_prompt_toks'), 1)} | "
                    f"{_fmt(a['router_ms']['med_ms'])} | {_fmt(a['answerer_ms']['med_ms'])} | "
                    f"{_fmt(a['e2e_ms']['med_ms'])} | {_fmt(a['e2e_ms']['mean_ms'])} | {_fmt(a['e2e_ms']['p90_ms'])} | {sp} |"
                )
        lines.append("")

    if f1_data.get("arms"):
        lines.append("## 3. Task 3 — Zero-`2Wiki` Passage F1 & Exact-Set EM (Locked `tau_sel` + ID 5-Fold OOF `tau_f1`)\n")
        lines.append("| Dataset | Arm | Threshold Mode | Passage F1 (%) | Exact-Set EM (%) | Chain Recall (%) | Mean k | 3–4h F1 (%) | 3–4h Exact-Set (%) |")
        lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        f1_arms = f1_data["arms"]
        show_arms = [
            "scry_qrepeat_bs1_3seed",
            "scry_qrepeat_bidir_3seed",
            "scry_omni_bs1_seed42",
            "scry_omni_bidir_seed42",
            "pairwise_ce_3seed",
            "pairwise_ce_omni_seed42",
            "decoded_sft_0_8b_seed42",
        ]
        for ds in ("musique_dev", "2wiki_dev", "hotpotqa_val"):
            for arm_k in show_arms:
                if arm_k not in f1_arms or ds not in f1_arms[arm_k]:
                    continue
                ds_map = f1_arms[arm_k][ds]
                is_3s = arm_k.endswith("_3seed")
                for mode_k, m in ds_map.items():
                    if not isinstance(m, dict):
                        continue
                    if is_3s:
                        h34 = (m.get("by_hop") or {}).get("3_4_hop") or {}
                        f1_s = f"{_fmt(m.get('passage_f1_pct_mean'))} ± {_fmt(m.get('passage_f1_pct_sd'))}"
                        ex_s = f"{_fmt(m.get('exact_set_em_pct_mean'))} ± {_fmt(m.get('exact_set_em_pct_sd'))}"
                        ch_s = f"{_fmt(m.get('chain_recall_pct_mean'))} ± {_fmt(m.get('chain_recall_pct_sd'))}"
                        mk_s = f"{_fmt(m.get('mean_k_mean'))}"
                        h34_f1 = f"{_fmt(h34.get('passage_f1_pct_mean'))} ± {_fmt(h34.get('passage_f1_pct_sd'))}" if h34 else "-"
                        h34_ex = f"{_fmt(h34.get('exact_set_em_pct_mean'))} ± {_fmt(h34.get('exact_set_em_pct_sd'))}" if h34 else "-"
                    else:
                        h34 = (m.get("by_hop") or {}).get("3_4_hop") or {}
                        f1_s = _fmt(m.get("passage_f1_pct"))
                        ex_s = _fmt(m.get("exact_set_em_pct"))
                        ch_s = _fmt(m.get("chain_recall_pct"))
                        mk_s = _fmt(m.get("mean_k"))
                        h34_f1 = _fmt(h34.get("passage_f1_pct")) if h34 else "-"
                        h34_ex = _fmt(h34.get("exact_set_em_pct")) if h34 else "-"
                    lines.append(f"| `{ds}` | `{arm_k}` | `{mode_k}` | {f1_s} | {ex_s} | {ch_s} | {mk_s} | {h34_f1} | {h34_ex} |")
        lines.append("")

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Control Report Complete] Wrote -> {args.out_md} ({len(lines)} lines) & {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
