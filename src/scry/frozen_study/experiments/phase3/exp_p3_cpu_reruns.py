from __future__ import annotations

import gzip
import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from transformers import AutoTokenizer

from scry.frozen_study.prefill.probes import fit_head_logistic
from scry.frozen_study.retrieval.adasparse import extract_adasparse_kept as _extract_adasparse_kept, terms_from_kept as _terms_from_kept
from scry.frozen_study.retrieval.bm25 import FastSparseBM25
from scry.frozen_study.retrieval.prompts import extract_oracle_additions_multi
from scry.frozen_study.retrieval.prompts import score_arm_multi
from scry.frozen_study.experiments.common import (
    ALL_QWEN35_TAGS,
    CACHE_P2,
    QWEN35_MODELS,
    QWEN4B_HEAD_CKPT,
    apply_head_model_any,
    fit_head_listnet,
    load_dataset_cell,
)
from scry.frozen_study.stats.noninferiority import paired_binary_noninferiority

from scry.frozen_study.experiments.common import resolve_repobench_gz

from scry.frozen_study.config import get_results_dir as _get_results_dir
RESULTS_P3 = _get_results_dir("phase3")


def run_g1_std400_rerun() -> Dict[str, Any]:
    t0 = time.time()
    print("=== G1 RERUN: STANDARD-400 LISTNET VS FROZEN PIPELINE WEIGHTS ===", flush=True)
    cells = {c: load_dataset_cell(c) for c in ("2wiki", "hotpotqa", "musique")}
    out: Dict[str, Any] = {
        "experiment": "G1_Rerun_Standard400_ListNet_vs_FrozenWeights",
        "by_model": {},
    }

    for mtag in ALL_QWEN35_TAGS:
        tr_path = CACHE_P2 / f"train400_features_{mtag}.pt"
        tr = torch.load(tr_path, map_location="cpu", weights_only=False)
        x_list = [x.float() for x in tr["x_attn"]]
        y_list = tr["y"]
        from scry.frozen_study.config import resolve_weight_path
        hm_path = resolve_weight_path(mtag, verify_sha256=(mtag == "qwen35_4b"))
        hm_frozen = torch.load(hm_path, map_location="cpu", weights_only=False)
        hm_bce = fit_head_logistic(x_list, y_list, l2_wd=0.05, use_log=True, device=torch.device("cpu"))
        hm_ln = fit_head_listnet(x_list, y_list, l2_wd=0.05, use_log=True, steps=200, device=torch.device("cpu"))

        m_blk: Dict[str, Any] = {"n_train_items": len(y_list), "cells": {}}
        for cname in ("2wiki", "hotpotqa", "musique"):
            cell = cells[cname]
            p0 = torch.load(CACHE_P2 / f"pass0_{mtag}_{cname}.pt", map_location="cpu", weights_only=False)
            p_idx = cell["panel_idx"]
            sub_meta = [cell["meta"][i] for i in p_idx]
            sub_p1 = [cell["p1_all"][i] for i in p_idx]
            bp, bm25 = cell["bp"], cell["bm25"]
            or_d = extract_oracle_additions_multi(sub_meta, bp, sub_p1)

            c_res: Dict[str, Any] = {}
            for lname, hm in (("frozen_pipeline", hm_frozen), ("std400_bce", hm_bce), ("std400_listnet", hm_ln)):
                p2 = []
                for gi in p_idx:
                    it = p0["items_by_global_idx"][gi]
                    l1 = it["l1"]
                    raw_a = it["attn_qxp_unnorm"].float().max(dim=1).values
                    norm_a = raw_a / raw_a.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    a1d = apply_head_model_any(norm_a, hm)
                    q = str(cell["meta"][gi]["question"])
                    pids = cell["p1_all"][gi]
                    kept, _, _ = _extract_adasparse_kept(
                        q, [bp[pids[0]], bp[pids[1]]], [it["cs_p1"], it["cs_p2"]], [a1d[:l1], a1d[l1:]], bm25, k_max=8
                    )
                    p2.append(bm25.search_weighted_topk(_terms_from_kept(q, kept, beta=6.0), k=2, exclude=pids))
                c_res[lname] = score_arm_multi(sub_meta, sub_p1, p2, [f"{mtag}_{lname}"] * len(sub_meta), or_d["mention_in_p1"])

            t_ln_fr = paired_binary_noninferiority(c_res["frozen_pipeline"]["chain_hits"], c_res["std400_listnet"]["chain_hits"], margin_pp=0.0)
            t_ln_bce = paired_binary_noninferiority(c_res["std400_bce"]["chain_hits"], c_res["std400_listnet"]["chain_hits"], margin_pp=0.0)
            m_blk["cells"][cname] = {
                "frozen_pipeline_pct": c_res["frozen_pipeline"]["chain_full_pct"],
                "std400_bce_pct": c_res["std400_bce"]["chain_full_pct"],
                "std400_listnet_pct": c_res["std400_listnet"]["chain_full_pct"],
                "tango_ln_vs_frozen": t_ln_fr,
                "tango_ln_vs_bce": t_ln_bce,
            }
            print(
                f"  [{mtag:11s} {cname:8s}] frozen={c_res['frozen_pipeline']['chain_full_pct']:.2f}% | "
                f"std400_bce={c_res['std400_bce']['chain_full_pct']:.2f}% | "
                f"std400_ln={c_res['std400_listnet']['chain_full_pct']:.2f}% | "
                f"LN-frozen={t_ln_fr['diff_pp']:+.2f}pp {t_ln_fr['tango_95_ci_pp']}",
                flush=True,
            )
        out["by_model"][mtag] = m_blk

    out["elapsed_s"] = round(time.time() - t0, 1)
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    (RESULTS_P3 / "rerun_g1_std400_listnet.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_e2_last2_control() -> Dict[str, Any]:
    t0 = time.time()
    print("\n=== E2 CONTROL: LAST-K-LINES-ONLY BM25 ===", flush=True)
    from scry.frozen_study.config import is_offline_mode, resolve_model_id

    gz_path = resolve_repobench_gz()
    with gzip.open(gz_path, "rb") as f:
        rb = pickle.load(f)
    tok_ref = AutoTokenizer.from_pretrained(resolve_model_id("qwen35_4b"), local_files_only=is_offline_mode())
    items = []
    for diff in ("easy", "hard"):
        taken = 0
        for ex in rb["test"][diff]:
            imp = str(ex.get("import_statement", ""))
            code = str(ex.get("code", ""))
            code_full = (imp + "\n" + code).lstrip("\n")
            if code_full and not code_full.endswith("\n"):
                code_full += "\n"
            if len(tok_ref.encode(code_full, add_special_tokens=False)) < 24:
                continue
            items.append({
                "code": code,
                "context": [str(c) for c in ex.get("context", [])],
                "gold_idx": int(ex["golden_snippet_index"]),
            })
            taken += 1
            if taken >= 250:
                break

    res: Dict[str, Any] = {"experiment": "E2_LastK_Lines_Only_BM25_Control", "n_items": len(items), "arms": {}}
    for k_ln in (1, 2, 3, 5):
        t1s, mrrs, h3s = [], [], []
        for it in items:
            lines = [ln for ln in it["code"].splitlines() if ln.strip()]
            q_txt = "\n".join(lines[-k_ln:])
            idx = FastSparseBM25(list(it["context"]))
            ranked = idx.search_text_topk(q_txt, k=len(it["context"])) or list(range(len(it["context"])))
            t1s.append(int(ranked[0] == it["gold_idx"]))
            rp = ranked.index(it["gold_idx"]) + 1 if it["gold_idx"] in ranked else len(it["context"]) + 1
            mrrs.append(1.0 / float(rp))
            h3s.append(int(rp <= 3))
        key = f"last{k_ln}_bm25"
        res["arms"][key] = {
            "top1_pct": round(100.0 * float(np.mean(t1s)), 2),
            "mrr": round(float(np.mean(mrrs)), 4),
            "hit3_pct": round(100.0 * float(np.mean(h3s)), 2),
        }
        print(f"  {key}: {res['arms'][key]}", flush=True)

    res["elapsed_s"] = round(time.time() - t0, 1)
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    (RESULTS_P3 / "rerun_e2_last2_control.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Phase 3 CPU reruns (G1 std-400 ListNet & E2 last-k-lines BM25)")
    ap.add_argument("--tasks", nargs="+", default=["g1", "e2"], choices=["g1", "e2"])
    args = ap.parse_args()
    if "g1" in args.tasks:
        run_g1_std400_rerun()
    if "e2" in args.tasks:
        run_e2_last2_control()


if __name__ == "__main__":
    main()
