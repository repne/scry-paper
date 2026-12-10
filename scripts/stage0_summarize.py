#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scry.data.locks import assert_no_reserve_half2
from scry.data.pools import (
    get_hotpotqa_train_titles,
    load_2wiki_dev_500_1500,
    load_hotpotqa_val_500,
    load_musique_pools,
)
from scry.eval.metrics import (
    compute_final_hop_hit,
    compute_fractional_gold_recall,
    paired_binary_noninferiority,
    summarize_order_invariance,
    summarize_regime_a_records,
)


def _load_json(p: Path) -> Dict[str, Any]:
    rec = json.loads(p.read_text(encoding="utf-8"))
    if "items" in rec and rec["items"]:
        assert_no_reserve_half2([str(it.get("item_id", "")) for it in rec["items"]], context=p.name)
    return rec


def _load_regime_a_hop_lookup() -> Dict[Tuple[str, str], List[int]]:
    lookup: Dict[Tuple[str, str], List[int]] = {}
    hp_titles = get_hotpotqa_train_titles(seed=42, n_items=20000)
    pools = [
        ("musique_dev", load_musique_pools(split="validation", seed=42, target_k=20)),
        ("hotpotqa_val", load_hotpotqa_val_500(seed=42, target_k=20)),
        ("2wiki_dev", load_2wiki_dev_500_1500(seed=42, target_k=20, hotpot_train_titles=hp_titles)),
    ]
    for ds_name, items in pools:
        for it in items:
            lookup[(ds_name, str(it["item_id"]))] = [int(x) for x in (it.get("gold_hop_order") or [])]
    return lookup


def backfill_regime_a_directory(sdir: Path) -> int:
    hop_lookup = _load_regime_a_hop_lookup()
    updated_files = 0

    for p in sorted(sdir.glob("*.json")):
        if p.name.startswith(("stage0_summary", "order_invariance_", "regime_b_", "latency_")):
            continue
        rec = _load_json(p)
        if rec.get("regime") != "A" or not rec.get("items"):
            continue
        ds = str(rec.get("dataset", ""))
        if ds not in ("musique_dev", "hotpotqa_val", "2wiki_dev"):
            continue

        items = rec["items"]
        for it in items:
            iid = str(it.get("item_id", ""))
            expected_hop = hop_lookup.get((ds, iid))
            if expected_hop is not None:
                if "gold_hop_order" not in it or not it["gold_hop_order"]:
                    it["gold_hop_order"] = list(expected_hop)
                elif [int(x) for x in it["gold_hop_order"]] != expected_hop:
                    raise ValueError(
                        f"gold_hop_order mismatch in {p.name} item {iid}: "
                        f"file={it['gold_hop_order']} vs pool={expected_hop}"
                    )
            g_idx = [int(x) for x in (it.get("gold_indices") or [])]
            g_hop = [int(x) for x in (it.get("gold_hop_order") or [])]

            sel_kg = it.get("selected_k_gold", it.get("selected_indices", it.get("selected_dynamic", [])))
            sel_k4 = it.get("selected_k4", it.get("selected_indices", it.get("selected_dynamic", [])))
            sel_dyn = it.get("selected_dynamic", it.get("selected_indices", []))

            it["fractional_gold_recall_k_gold"] = round(compute_fractional_gold_recall(sel_kg, g_idx), 6)
            it["fractional_gold_recall_k4"] = round(compute_fractional_gold_recall(sel_k4, g_idx), 6)
            it["fractional_gold_recall_dynamic"] = round(compute_fractional_gold_recall(sel_dyn, g_idx), 6)
            it["final_hop_hit_k_gold"] = compute_final_hop_hit(sel_kg, g_hop)
            it["final_hop_hit_k4"] = compute_final_hop_hit(sel_k4, g_hop)
            it["final_hop_hit_dynamic"] = compute_final_hop_hit(sel_dyn, g_hop)

        rec["summary"] = summarize_regime_a_records(items)
        p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        updated_files += 1

    print(f"[stage0_summarize] Backfilled {updated_files} Regime A JSON file(s) in {sdir}", flush=True)
    return updated_files


def _fmt_opt(val: Any) -> str:
    return f"{float(val):.2f}" if isinstance(val, (int, float)) else "-"


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0: Recompute summary tables & Tango CIs from raw JSONs")
    ap.add_argument("--stage0-dir", type=Path, default=Path("results/stage0"))
    ap.add_argument(
        "--backfill-regime-a-items",
        action="store_true",
        help="Non-destructively enrich existing Regime A JSONs in --stage0-dir with gold_hop_order & partial-chain hits",
    )
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args()

    sdir = args.stage0_dir
    if not sdir.exists():
        raise FileNotFoundError(f"Stage-0 directory not found: {sdir}")

    if args.backfill_regime_a_items:
        backfill_regime_a_directory(sdir)

    regime_a: Dict[str, Dict[str, Any]] = {}
    regime_b: Dict[str, Dict[str, Any]] = {}
    answerer_em: Dict[str, Dict[str, Any]] = {}
    first_stage: Dict[str, Any] = {}
    order_inv: Dict[str, Any] = {}
    latency: Dict[str, Any] = {}

    for p in sorted(sdir.glob("*.json")):
        if p.name.startswith("stage0_summary"):
            continue
        rec = _load_json(p)
        if p.name.startswith("regime_b_first_stage_"):
            first_stage[p.stem] = {
                "retriever": rec.get("retriever"),
                "n_items": rec.get("n_items"),
                "ceiling_top20_pct": rec.get("ceiling_top20_pct"),
                "ceiling_top50_pct": rec.get("ceiling_top50_pct"),
            }
        elif p.name == "latency_stage0.json":
            latency = {
                k: (v.get("summary") if isinstance(v, dict) and v.get("status") == "ok" else v)
                for k, v in (rec.get("arms") or {}).items()
            }
        elif p.name.startswith("order_invariance_"):
            order_inv[p.stem] = summarize_order_invariance(rec.get("items", []))
        elif p.name.startswith("ans_"):
            items = rec.get("items", [])
            em_hits = [int(it["em_hit"]) for it in items if "em_hit" in it]
            f1s = [float(it.get("f1", 0.0)) for it in items if "em_hit" in it]
            ptoks = [int(it["prompt_toks"]) for it in items if "prompt_toks" in it]
            summary_recomp = dict(rec.get("summary") or {})
            if em_hits:
                summary_recomp["n"] = len(em_hits)
                summary_recomp["e2e_em_pct"] = round(100.0 * float(np.mean(em_hits)), 3)
                summary_recomp["e2e_f1_pct"] = round(100.0 * float(np.mean(f1s)), 3)
                summary_recomp["mean_prompt_toks"] = round(float(np.mean(ptoks)), 1) if ptoks else 0.0
            answerer_em[p.stem] = {
                "dataset": str(rec.get("dataset") or f"regime_b_{rec.get('retriever', '')}"),
                "regime": str(rec.get("regime", "")),
                "base_arm": str(rec.get("base_arm", "")),
                "answerer_tag": str(rec.get("answerer_tag", "")),
                "summary": summary_recomp,
                "em_hits": em_hits,
            }
        elif rec.get("regime") == "A":
            ds = str(rec.get("dataset", ""))
            arm = str(rec.get("arm", p.stem))
            recomp = summarize_regime_a_records(rec.get("items", []))
            regime_a.setdefault(ds, {})[arm] = {
                "summary": recomp,
                "k_gold_hits": [int(it["chain_hit_k_gold"]) for it in rec.get("items", [])],
                "k4_hits": [int(it["chain_hit_k4"]) for it in rec.get("items", [])],
            }
        elif rec.get("regime") == "B":
            ret = str(rec.get("retriever", "bm25"))
            arm = str(rec.get("arm", p.stem))
            items = rec.get("items", [])
            t1_hits = [int(it["turn1_chain_hit"]) for it in items if "turn1_chain_hit" in it]
            fin_hits = [int(it["final_chain_hit"]) for it in items if "final_chain_hit" in it]
            em_hits = [int(it["final_em_hit"]) for it in items if "final_em_hit" in it]
            ptoks = [int(it["final_prompt_toks"]) for it in items if "final_prompt_toks" in it]
            recomp_b = dict(rec.get("summary") or {})
            if fin_hits:
                recomp_b["n"] = len(fin_hits)
                recomp_b["final_chain_pct"] = round(100.0 * float(np.mean(fin_hits)), 3)
            if t1_hits:
                recomp_b["turn1_chain_pct"] = round(100.0 * float(np.mean(t1_hits)), 3)
            if em_hits:
                recomp_b["final_e2e_em_pct"] = round(100.0 * float(np.mean(em_hits)), 3)
            if ptoks:
                recomp_b["mean_final_prompt_toks"] = round(float(np.mean(ptoks)), 1)
            regime_b.setdefault(ret, {})[arm] = {
                "arm": arm,
                "retriever": ret,
                "protocol": rec.get("protocol", "standard"),
                "summary": recomp_b,
                "final_chain_hits": fin_hits,
                "final_em_hits": em_hits,
            }

    tango_regime_a: Dict[str, Dict[str, Any]] = {}
    for ds, arms_map in regime_a.items():
        tango_regime_a[ds] = {}
        for ref_arm in ("bm25", "bge_reranker_v2_m3", "jina_reranker_v3"):
            if ref_arm not in arms_map:
                continue
            ref_kg = arms_map[ref_arm]["k_gold_hits"]
            ref_k4 = arms_map[ref_arm]["k4_hits"]
            for arm, data in arms_map.items():
                if arm == ref_arm or len(data["k_gold_hits"]) != len(ref_kg):
                    continue
                tango_regime_a[ds][f"{arm}_vs_{ref_arm}_k_gold"] = paired_binary_noninferiority(ref_kg, data["k_gold_hits"])
                tango_regime_a[ds][f"{arm}_vs_{ref_arm}_k4"] = paired_binary_noninferiority(ref_k4, data["k4_hits"])

    tango_regime_b: Dict[str, Dict[str, Any]] = {}
    for ret, arms_map in regime_b.items():
        tango_regime_b[ret] = {}
        for ref_arm in ("bm25", "bge_reranker_v2_m3", "jina_reranker_v3", "frozen_4b_wave3_adasparse"):
            if ref_arm not in arms_map:
                continue
            ref_ch = arms_map[ref_arm]["final_chain_hits"]
            for arm, data in arms_map.items():
                if arm == ref_arm or not ref_ch or len(data["final_chain_hits"]) != len(ref_ch):
                    continue
                tango_regime_b[ret][f"{arm}_vs_{ref_arm}_chain"] = paired_binary_noninferiority(ref_ch, data["final_chain_hits"])

    tango_answerer_em: Dict[str, Dict[str, Any]] = {}
    by_ans_ds: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for _, d in answerer_em.items():
        grp = f"ans_{d['answerer_tag']}__{d['dataset']}"
        by_ans_ds.setdefault(grp, {})[d["base_arm"]] = d
    for grp, arms_map in by_ans_ds.items():
        tango_answerer_em[grp] = {}
        for ref_arm in (
            "stuff_top10",
            "stuff_top20",
            "oracle",
            "frozen_4b_wave3_adasparse_final",
            "jina_reranker_v3_k4",
            "jina_reranker_v3_final",
        ):
            if ref_arm not in arms_map:
                continue
            ref_em = arms_map[ref_arm]["em_hits"]
            for arm, data in arms_map.items():
                if arm == ref_arm or not ref_em or len(data["em_hits"]) != len(ref_em):
                    continue
                tango_answerer_em[grp][f"{arm}_vs_{ref_arm}_em"] = paired_binary_noninferiority(ref_em, data["em_hits"])

    summary_out = {
        "first_stage_ceilings": first_stage,
        "regime_a": {ds: {a: d["summary"] for a, d in m.items()} for ds, m in regime_a.items()},
        "tango_regime_a": tango_regime_a,
        "regime_b": {ret: {a: d["summary"] for a, d in m.items()} for ret, m in regime_b.items()},
        "tango_regime_b": tango_regime_b,
        "answerer_em": {k: {kk: vv for kk, vv in d.items() if kk != "em_hits"} for k, d in answerer_em.items()},
        "tango_answerer_em": tango_answerer_em,
        "order_invariance": order_inv,
        "latency_ms": latency,
    }

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")

    lines: List[str] = ["# Stage 0 Baseline Scorecard (Recomputed from Raw Per-Item JSONs)\n"]
    if first_stage:
        lines.append("## 1. Regime B First-Stage Ceilings (`2Wiki[500:1500]`, 398.4K Bank)\n")
        lines.append("| Retriever | N | Top-20 Chain Ceiling (%) | Top-50 Chain Ceiling (%) |")
        lines.append("| :--- | :---: | :---: | :---: |")
        for _, v in first_stage.items():
            lines.append(
                f"| `{v['retriever']}` | {v['n_items']} | {v['ceiling_top20_pct']:.2f} | {v['ceiling_top50_pct']:.2f} |"
            )
        lines.append("")

    if regime_a:
        lines.append("## 2. Regime A Unrooted `d=20` Chain, Fractional-Gold, & Final-Hop Recall\n")
        for ds, arms_map in regime_a.items():
            lines.append(f"### Dataset: `{ds}`\n")
            lines.append(
                "| Arm | N | Chain k=|Y+| (%) | Chain k=4 (%) | Frac Gold k=|Y+| (%) | Frac Gold k=4 (%) | "
                "Final-Hop k=|Y+| (%) | Final-Hop k=4 (%) | 3-4 Hop Chain k=|Y+| (%) | 2Wiki Disjoint k=|Y+| (%) |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for arm, d in arms_map.items():
                s = d["summary"]
                h34 = (s.get("by_hop") or {}).get("3_4_hop", {}).get("chain_recall_k_gold_pct", None)
                disj = (s.get("title_disjoint_hotpot_subset") or {}).get("chain_recall_k_gold_pct", None)
                lines.append(
                    f"| `{arm}` | {s['n']} | {_fmt_opt(s.get('chain_recall_k_gold_pct'))} | "
                    f"{_fmt_opt(s.get('chain_recall_k4_pct'))} | "
                    f"{_fmt_opt(s.get('fractional_gold_recall_k_gold_pct'))} | "
                    f"{_fmt_opt(s.get('fractional_gold_recall_k4_pct'))} | "
                    f"{_fmt_opt(s.get('final_hop_recall_k_gold_pct'))} | "
                    f"{_fmt_opt(s.get('final_hop_recall_k4_pct'))} | "
                    f"{_fmt_opt(h34)} | {_fmt_opt(disj)} |"
                )
            lines.append("")

            has_34 = any("3_4_hop" in (d["summary"].get("by_hop") or {}) for d in arms_map.values())
            if has_34:
                lines.append(f"#### `{ds}` — 3–4 Hop Partial-Chain & Final-Hop Breakdown\n")
                lines.append(
                    "| Arm | N (3–4 Hop) | Chain k=|Y+| (%) | Chain k=4 (%) | "
                    "Frac Gold k=|Y+| (%) | Frac Gold k=4 (%) | Final-Hop k=|Y+| (%) | Final-Hop k=4 (%) |"
                )
                lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
                for arm, d in arms_map.items():
                    h34_d = (d["summary"].get("by_hop") or {}).get("3_4_hop")
                    if not h34_d:
                        continue
                    lines.append(
                        f"| `{arm}` | {h34_d['n']} | {_fmt_opt(h34_d.get('chain_recall_k_gold_pct'))} | "
                        f"{_fmt_opt(h34_d.get('chain_recall_k4_pct'))} | "
                        f"{_fmt_opt(h34_d.get('fractional_gold_recall_k_gold_pct'))} | "
                        f"{_fmt_opt(h34_d.get('fractional_gold_recall_k4_pct'))} | "
                        f"{_fmt_opt(h34_d.get('final_hop_recall_k_gold_pct'))} | "
                        f"{_fmt_opt(h34_d.get('final_hop_recall_k4_pct'))} |"
                    )
                lines.append("")

    if regime_b:
        lines.append("## 3. Regime B Open-Corpus `2Wiki[500:1500]` (398.4K Bank)\n")
        for ret, arms_map in regime_b.items():
            lines.append(f"### First-Stage Retriever: `{ret}`\n")
            lines.append("| Arm | N | Turn-1 Chain (%) | Final Chain (%) | E2E EM (%) | Mean Prompt Toks |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
            for arm, d in arms_map.items():
                s = d["summary"]
                mtoks = s.get("mean_final_prompt_toks")
                toks_s = f"{float(mtoks):.1f}" if isinstance(mtoks, (int, float)) else "-"
                lines.append(
                    f"| `{arm}` | {s.get('n', 0)} | {_fmt_opt(s.get('turn1_chain_pct'))} | "
                    f"{_fmt_opt(s.get('final_chain_pct'))} | {_fmt_opt(s.get('final_e2e_em_pct'))} | "
                    f"{toks_s} |"
                )
            lines.append("")

    if answerer_em:
        lines.append("## 4. Frozen Answerer E2E EM & Context Token Compression\n")
        lines.append("| Run | Answerer | Regime | Dataset | EM (%) | F1 (%) | Mean Prompt Toks |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for k, d in sorted(answerer_em.items()):
            s = d["summary"]
            lines.append(
                f"| `{k}` | `{d['answerer_tag']}` | {d['regime']} | `{d['dataset']}` | {s['e2e_em_pct']:.2f} | "
                f"{s['e2e_f1_pct']:.2f} | {s['mean_prompt_toks']:.1f} |"
            )
        lines.append("")

    if order_inv:
        lines.append("## 5. Order-Invariance Diagnostics (3-Shuffle Flip Rate & Directional Recall Split)\n")
        lines.append("| Arm | N | Set Flip k=|Y+| (%) | Set Flip k=4 (%) | Bridge→Ans (%) | Ans→Bridge (%) | Abs Gap (pp) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for k, s in sorted(order_inv.items()):
            ds = s.get("directional_split") or {}
            lines.append(
                f"| `{k}` | {s.get('n_items', 0)} | {s.get('set_flip_rate_k_gold_pct', 0.0):.2f} | "
                f"{s.get('set_flip_rate_k4_pct', 0.0):.2f} | {ds.get('bridge_before_answer_k_gold_pct', 0.0):.2f} | "
                f"{ds.get('answer_before_bridge_k_gold_pct', 0.0):.2f} | {ds.get('abs_gap_k_gold_pp', 0.0):.2f} |"
            )
        lines.append("")

    if latency:
        lines.append("## 6. Solo Clean-GPU Latency (`d=20`, `ms`)\n")
        lines.append("| Arm | Med (ms) | Mean (ms) | P90 (ms) | P95 (ms) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for arm, s in latency.items():
            if isinstance(s, dict) and "med_ms" in s:
                lines.append(
                    f"| `{arm}` | {s['med_ms']:.2f} | {s['mean_ms']:.2f} | {s['p90_ms']:.2f} | {s['p95_ms']:.2f} |"
                )
            else:
                lines.append(f"| `{arm}` | ERROR | - | - | - |")
        lines.append("")

    md_text = "\n".join(lines)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    else:
        print(md_text)


if __name__ == "__main__":
    main()
