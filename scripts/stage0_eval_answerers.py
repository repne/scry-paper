#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scry.data.bm25 import score_pool_bm25
from scry.data.locks import assert_no_reserve_half2, assert_pool_no_reserve_half2
from scry.data.open_corpus import (
    get_2wiki_dev_slice,
    get_data_cache_dir,
    load_2wiki_dev_open_corpus_bank,
)
from scry.data.pools import (
    get_hotpotqa_train_titles,
    load_2wiki_dev_500_1500,
    load_hotpotqa_val_500,
    load_musique_pools,
)
from scry.eval.answerer import evaluate_answerer_on_selections, load_frozen_answerer
from scry.eval.metrics import select_topk_indices, summarize_regime_a_records

ANSWERER_TAGS: Dict[str, str] = {
    "4b": "Qwen/Qwen3.5-4B",
    "9b": "Qwen/Qwen3.5-9B",
}


def _load_regime_a_dataset(name: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    if name == "musique_dev":
        items = load_musique_pools(split="validation", seed=42, target_k=20)
    elif name == "hotpotqa_val":
        items = load_hotpotqa_val_500(seed=42, target_k=20)
    elif name == "2wiki_dev":
        hp_titles = get_hotpotqa_train_titles(seed=42, n_items=20000)
        items = load_2wiki_dev_500_1500(seed=42, target_k=20, hotpot_train_titles=hp_titles)
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return items[:limit] if limit else items


def _score_and_save_regime_a_arm(
    model: Any,
    tok: Any,
    model_id: str,
    ans_tag: str,
    dataset_name: str,
    arm_name: str,
    items: Sequence[Dict[str, Any]],
    selected_indices_list: Sequence[Sequence[int]],
    device: torch.device,
    batch_size: int,
    save_path: Path,
) -> Dict[str, Any]:
    assert_pool_no_reserve_half2(items, context=f"stage0_ans:{dataset_name}:{arm_name}")
    t0 = time.time()
    passages_list = [
        [str(it["candidates"][i]["formatted"]) for i in sel]
        for it, sel in zip(items, selected_indices_list)
    ]
    ans_rows = evaluate_answerer_on_selections(
        model=model,
        tok=tok,
        model_id=model_id,
        questions=[str(it["question"]) for it in items],
        aliases_list=[list(it.get("aliases") or [it["answer"]]) for it in items],
        selected_passages_list=passages_list,
        device=device,
        batch_size=batch_size,
    )
    records: List[Dict[str, Any]] = []
    for it, sel, ar in zip(items, selected_indices_list, ans_rows):
        g_set = set(int(x) for x in it["gold_indices"])
        s_set = set(int(x) for x in sel)
        ch = int(bool(g_set) and g_set.issubset(s_set))
        rec: Dict[str, Any] = {
            "item_id": str(it["item_id"]),
            "dataset": str(it["dataset"]),
            "n_hops": int(it["n_hops"]),
            "gold_indices": [int(x) for x in it["gold_indices"]],
            "gold_hop_order": [int(x) for x in (it.get("gold_hop_order") or [])],
            "selected_indices": [int(x) for x in sel],
            "selected_dynamic": [int(x) for x in sel],
            "chain_hit_k_gold": ch,
            "chain_hit_k4": ch,
            "chain_hit_dynamic": ch,
            **ar,
        }
        if "title_disjoint_hotpot" in (it.get("meta") or {}):
            rec["title_disjoint_hotpot"] = bool(it["meta"]["title_disjoint_hotpot"])
        records.append(rec)

    summary = summarize_regime_a_records(records)
    payload = {
        "arm": f"{arm_name}_ans_{ans_tag}",
        "base_arm": arm_name,
        "regime": "A",
        "dataset": dataset_name,
        "answerer_model_id": model_id,
        "answerer_tag": ans_tag,
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"  [ANS {ans_tag} | {dataset_name:12s} | {arm_name:24s}] "
        f"EM={summary['e2e_em_pct']:.2f}% | F1={summary['e2e_f1_pct']:.2f}% | "
        f"toks={summary['mean_prompt_toks']:.0f} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return payload


def _score_and_save_regime_b_arm(
    model: Any,
    tok: Any,
    model_id: str,
    ans_tag: str,
    retriever_name: str,
    arm_name: str,
    meta: Sequence[Dict[str, Any]],
    bp: Sequence[str],
    selected_pids_list: Sequence[Sequence[int]],
    device: torch.device,
    batch_size: int,
    save_path: Path,
) -> Dict[str, Any]:
    assert_no_reserve_half2([str(m["item_id"]) for m in meta], context=f"stage0_ans_regB:{retriever_name}:{arm_name}")
    t0 = time.time()
    passages_list = [[bp[int(pid)] for pid in pids] for pids in selected_pids_list]
    ans_rows = evaluate_answerer_on_selections(
        model=model,
        tok=tok,
        model_id=model_id,
        questions=[str(m["question"]) for m in meta],
        aliases_list=[list(m.get("aliases") or [m["answer"]]) for m in meta],
        selected_passages_list=passages_list,
        device=device,
        batch_size=batch_size,
    )
    records: List[Dict[str, Any]] = []
    for m, pids, ar in zip(meta, selected_pids_list, ans_rows):
        g1, g2 = int(m["gold_bank_pair"][0]), int(m["gold_bank_pair"][1])
        s = set(int(x) for x in pids)
        records.append(
            {
                "item_id": str(m["item_id"]),
                "gold_bank_pair": [g1, g2],
                "selected_pids": [int(x) for x in pids],
                "chain_hit": int(g1 in s and g2 in s),
                **ar,
            }
        )
    summary = {
        "n": len(records),
        "retriever": retriever_name,
        "chain_in_ctx_pct": round(100.0 * float(np.mean([r["chain_hit"] for r in records])), 3),
        "e2e_em_pct": round(100.0 * float(np.mean([r["em_hit"] for r in records])), 3),
        "e2e_f1_pct": round(100.0 * float(np.mean([r["f1"] for r in records])), 3),
        "mean_prompt_toks": round(float(np.mean([r["prompt_toks"] for r in records])), 1),
        "mean_n_passages": round(float(np.mean([len(r["selected_pids"]) for r in records])), 2),
    }
    payload = {
        "arm": f"{arm_name}_ans_{ans_tag}",
        "base_arm": arm_name,
        "regime": "B",
        "retriever": retriever_name,
        "answerer_model_id": model_id,
        "answerer_tag": ans_tag,
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"  [ANS {ans_tag} | RegB-{retriever_name:6s} | {arm_name:24s}] "
        f"Chain={summary['chain_in_ctx_pct']:.2f}% | EM={summary['e2e_em_pct']:.2f}% | "
        f"toks={summary['mean_prompt_toks']:.0f} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0: Frozen 4B/9B Oracle, Stuffing, & Reranker E2E EM")
    ap.add_argument("--answerer", choices=["4b", "9b"], required=True)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--datasets", nargs="+", default=["musique_dev", "hotpotqa_val", "2wiki_dev", "regime_b_bm25", "regime_b_bge_m3"])
    ap.add_argument(
        "--reranker-arms",
        nargs="*",
        default=[
            "bm25",
            "bge_m3",
            "bge_reranker_v2_m3",
            "jina_reranker_v3",
            "qwen35_4b_frozen_b2",
            "qwen35_4b_g2b_qk_lora",
            "frozen_4b_wave3_adasparse",
            "decoded_listwise_qwen3_5-0_8b_eager",
            "decoded_listwise_qwen3_5-0_8b_compiled",
            "decoded_listwise_qwen3_5-4b_eager",
            "decoded_listwise_qwen3_5-4b_compiled",
        ],
    )
    ap.add_argument(
        "--auto-discover-arms",
        action="store_true",
        default=True,
        help="Also auto-discover any additional `<dataset>_<arm>.json` files in `--out-dir`",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("results/stage0"))
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    model_id = ANSWERER_TAGS[args.answerer]
    device = torch.device(args.device)
    print(f"[Loading Frozen Answerer] {model_id} on {device}", flush=True)
    model, tok = load_frozen_answerer(model_id, device=device)

    oc_dir = get_data_cache_dir("open_corpus")
    bank_pkg = None

    for ds in args.datasets:
        if ds in ("musique_dev", "hotpotqa_val", "2wiki_dev"):
            items = _load_regime_a_dataset(ds, limit=args.limit)

            p_or = args.out_dir / f"ans_{args.answerer}_{ds}_oracle.json"
            if not p_or.exists() or args.force:
                sel_or = [list(it["gold_hop_order"]) or list(it["gold_indices"]) for it in items]
                _score_and_save_regime_a_arm(model, tok, model_id, args.answerer, ds, "oracle", items, sel_or, device, args.batch_size, p_or)

            bm_orders = [
                select_topk_indices(score_pool_bm25(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]]), k=len(it["candidates"]))
                for it in items
            ]
            for k_stuff in (10, 20):
                p_st = args.out_dir / f"ans_{args.answerer}_{ds}_stuff_top{k_stuff}.json"
                if not p_st.exists() or args.force:
                    bs_eff = max(2, args.batch_size // (2 if k_stuff == 10 else 4))
                    _score_and_save_regime_a_arm(
                        model, tok, model_id, args.answerer, ds, f"stuff_top{k_stuff}",
                        items, [o[:k_stuff] for o in bm_orders], device, bs_eff, p_st
                    )

            arms_to_score = list(args.reranker_arms)
            if args.auto_discover_arms and args.out_dir.exists():
                prefix = f"{ds}_"
                for cand_p in sorted(args.out_dir.glob(f"{prefix}*.json")):
                    arm_cand = cand_p.stem[len(prefix) :]
                    if arm_cand not in arms_to_score:
                        arms_to_score.append(arm_cand)
            for arm in arms_to_score:
                sel_json = args.out_dir / f"{ds}_{arm}.json"
                if not sel_json.exists():
                    continue
                p_em = args.out_dir / f"ans_{args.answerer}_{ds}_{arm}_k4.json"
                if p_em.exists() and not args.force:
                    continue
                rec = json.loads(sel_json.read_text(encoding="utf-8"))
                if not rec.get("items") or "selected_k4" not in rec["items"][0]:
                    continue
                sel_k4 = [r["selected_k4"] for r in rec["items"][: len(items)]]
                _score_and_save_regime_a_arm(model, tok, model_id, args.answerer, ds, f"{arm}_k4", items, sel_k4, device, args.batch_size, p_em)

        elif ds in ("regime_b_bm25", "regime_b_bge_m3"):
            ret = "bm25" if ds == "regime_b_bm25" else "bge_m3"
            fs_path = oc_dir / f"2wiki_500_1500_{ret}_top50.json"
            if not fs_path.exists():
                print(f"  [SKIP] {fs_path} not found yet.", flush=True)
                continue
            if bank_pkg is None:
                bank_pkg = load_2wiki_dev_open_corpus_bank()
            bp = bank_pkg["bank_passages"]
            fs_rec = json.loads(fs_path.read_text(encoding="utf-8"))
            top50 = fs_rec["top50_ids"][: args.limit] if args.limit else fs_rec["top50_ids"]
            meta = get_2wiki_dev_slice(bank_pkg, start=500, end=500 + len(top50))

            p_or = args.out_dir / f"ans_{args.answerer}_{ds}_oracle.json"
            if not p_or.exists() or args.force:
                _score_and_save_regime_b_arm(
                    model, tok, model_id, args.answerer, ret, "oracle", meta, bp,
                    [list(m["gold_bank_pair"]) for m in meta], device, args.batch_size, p_or
                )

            for k_stuff in (4, 10, 20):
                p_st = args.out_dir / f"ans_{args.answerer}_{ds}_stuff_top{k_stuff}.json"
                if not p_st.exists() or args.force:
                    bs_eff = max(2, args.batch_size // (1 if k_stuff <= 4 else (2 if k_stuff == 10 else 4)))
                    _score_and_save_regime_b_arm(
                        model, tok, model_id, args.answerer, ret, f"stuff_top{k_stuff}", meta, bp,
                        [row[:k_stuff] for row in top50], device, bs_eff, p_st
                    )

            arms_to_score = list(args.reranker_arms)
            if args.auto_discover_arms and args.out_dir.exists():
                prefix = f"{ds}_"
                for cand_p in sorted(args.out_dir.glob(f"{prefix}*.json")):
                    arm_cand = cand_p.stem[len(prefix) :]
                    if arm_cand not in arms_to_score:
                        arms_to_score.append(arm_cand)
            for arm in arms_to_score:
                sel_json = args.out_dir / f"{ds}_{arm}.json"
                if not sel_json.exists():
                    continue
                p_em = args.out_dir / f"ans_{args.answerer}_{ds}_{arm}_final.json"
                if p_em.exists() and not args.force:
                    continue
                rec = json.loads(sel_json.read_text(encoding="utf-8"))
                if not rec.get("items"):
                    continue
                sel_pids = [
                    (r["final_selected_pids"] if "final_selected_pids" in r else r["turn1_k4_pids"])
                    for r in rec["items"][: len(meta)]
                ]
                _score_and_save_regime_b_arm(model, tok, model_id, args.answerer, ret, f"{arm}_final", meta, bp, sel_pids, device, args.batch_size, p_em)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
