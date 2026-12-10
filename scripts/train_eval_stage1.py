#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scry.data.bm25 import FastSparseBM25
from scry.data.open_corpus import (
    DenseBGEM3Index,
    build_or_load_2wiki_cal_bge_top50,
    build_or_load_2wiki_cal_bm25_top50,
    get_2wiki_cal_slice,
    get_2wiki_dev_slice,
    get_data_cache_dir,
    load_2wiki_dev_open_corpus_bank,
)
from scry.data.pools import (
    build_controlled_sufficiency_eval_pool,
    get_hotpotqa_train_titles,
    load_2wiki_dev_500_1500,
    load_hotpotqa_val_500,
    load_musique_pools,
)
from scry.eval.answerer import evaluate_answerer_on_selections, load_frozen_answerer
from scry.eval.baselines import BGEM3PoolPredictor
from scry.eval.harness import (
    benchmark_solo_latency as harness_benchmark_solo_latency,
    evaluate_controlled_sufficiency as harness_evaluate_controlled_sufficiency,
    evaluate_order_invariance as harness_evaluate_order_invariance,
    evaluate_regime_a as harness_evaluate_regime_a,
    evaluate_regime_b_open_corpus as harness_evaluate_regime_b_open_corpus,
)
from scry.eval.metrics import (
    summarize_regime_a_records,
    summarize_regime_b_routing_curve,
)
from scry.models.pairwise_ce import PairwiseCEModel
from scry.models.scry_model import ScryModel
from scry.train.calibration import (
    calibrate_pairwise_ce_on_id_dev,
    calibrate_scry_on_id_dev,
    calibrate_tau_sel,
    calibrate_tau_stop,
    compute_auroc,
    evaluate_regime_b_operating_points,
    run_oof_musique_calibration,
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _load_or_init_summary(
    summary_path: Path,
    run_all: bool,
    arm: str,
    model_type: str,
    checkpoint_dir: str,
) -> Dict[str, Any]:
    if not run_all and summary_path.exists():
        summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
        summary.setdefault("arm", arm)
        summary.setdefault("model_type", model_type)
        summary.setdefault("checkpoint_dir", str(checkpoint_dir))
        return summary
    return {
        "arm": arm,
        "model_type": model_type,
        "checkpoint_dir": str(checkpoint_dir),
    }


def _answerer_tag(model_id: str) -> str:
    short = Path(model_id).name.lower()
    return short.replace(".", "_").replace("-", "_")


class CompiledControllerAdapter:
    def __init__(
        self,
        model: Any,
        use_compiled: bool = False,
        name: Optional[str] = None,
        bidir_ensemble: bool = False,
    ) -> None:
        self.model = model
        self.use_compiled = bool(use_compiled)
        self.bidir_ensemble = bool(bidir_ensemble)
        self.name = name or getattr(model, "name", type(model).__name__)

    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[FastSparseBM25] = None,
    ) -> Dict[str, Any]:
        if isinstance(self.model, ScryModel):
            return self.model.predict_pool(
                question,
                candidates,
                bm25=bm25,
                use_compiled=self.use_compiled,
                bidir_ensemble=self.bidir_ensemble,
            )
        return self.model.predict_pool(question, candidates, bm25=bm25)


def evaluate_regime_a_dataset(
    model: Any,
    items: Sequence[Dict[str, Any]],
    dataset_name: str,
    tau_sel: float = 0.5,
    use_compiled: bool = False,
    bidir_ensemble: bool = False,
    save_path: Optional[Path] = None,
    answerer_model: Any = None,
    answerer_tok: Any = None,
    answerer_model_id: str = "",
    answerer_device: Optional[torch.device] = None,
    answerer_use_mode: str = "dynamic",
) -> Dict[str, Any]:
    del dataset_name
    predictor = CompiledControllerAdapter(
        model, use_compiled=use_compiled, bidir_ensemble=bidir_ensemble
    )
    return harness_evaluate_regime_a(
        predictor=predictor,
        items=items,
        save_path=save_path,
        tau_sel=tau_sel,
        answerer_model=answerer_model,
        answerer_tok=answerer_tok,
        answerer_model_id=answerer_model_id,
        answerer_device=answerer_device,
        answerer_use_mode=answerer_use_mode,
    )


def evaluate_order_invariance(
    model: Any,
    items: Sequence[Dict[str, Any]],
    seeds: Sequence[int] = (101, 202, 303),
    use_compiled: bool = False,
    bidir_ensemble: bool = False,
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    predictor = CompiledControllerAdapter(
        model, use_compiled=use_compiled, bidir_ensemble=bidir_ensemble
    )
    return harness_evaluate_order_invariance(
        predictor=predictor,
        items=items,
        save_path=save_path,
        seeds=seeds,
    )


def evaluate_controlled_sufficiency(
    model: ScryModel,
    suff_items: Sequence[Dict[str, Any]],
    dataset_name: str,
    use_compiled: bool = False,
    bidir_ensemble: bool = False,
    already_controlled: bool = True,
    seed: int = 12345,
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    del dataset_name
    predictor = CompiledControllerAdapter(
        model, use_compiled=use_compiled, bidir_ensemble=bidir_ensemble
    )
    return harness_evaluate_controlled_sufficiency(
        predictor=predictor,
        items=suff_items,
        save_path=save_path,
        seed=seed,
        already_controlled=already_controlled,
    )


def _load_first_stage_top50(
    retriever_name: str,
    bank_pkg: Dict[str, Any],
    bm25: FastSparseBM25,
    limit: Optional[int] = None,
) -> List[List[int]]:
    oc_dir = get_data_cache_dir("open_corpus")
    fs_path = oc_dir / f"2wiki_500_1500_{retriever_name}_top50.json"
    if fs_path.exists():
        fs_rec = json.loads(fs_path.read_text(encoding="utf-8"))
        top50 = [list(map(int, row)) for row in fs_rec["top50_ids"]]
        return top50[:limit] if limit is not None else top50
    if retriever_name == "bm25":
        meta = get_2wiki_dev_slice(bank_pkg, start=500, end=1500)
        if limit is not None:
            meta = meta[:limit]
        return [bm25.search_text_topk(str(m["question"]), k=50) for m in meta]
    raise FileNotFoundError(
        f"Missing first-stage cache {fs_path}. Run scripts/stage0_build_indices.py --build-bge-index first."
    )


def evaluate_regime_b_open_corpus(
    model: Any,
    retriever_mode: str = "bm25",
    dense_index_path: Optional[Path] = None,
    max_items: Optional[int] = None,
    tau_sel: float = 0.5,
    tau_stop: float = 0.5,
    use_compiled: bool = False,
    bidir_ensemble: bool = False,
    save_path: Optional[Path] = None,
    bank_pkg: Optional[Dict[str, Any]] = None,
    bm25: Optional[FastSparseBM25] = None,
    answerer_model: Any = None,
    answerer_tok: Any = None,
    answerer_model_id: str = "",
    answerer_device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    if bank_pkg is None:
        bank_pkg = load_2wiki_dev_open_corpus_bank()
    if bm25 is None:
        bm25 = FastSparseBM25(bank_pkg["bank_passages"], verbose=False)

    top50 = _load_first_stage_top50(retriever_mode, bank_pkg=bank_pkg, bm25=bm25, limit=max_items)
    dense_idx: Optional[DenseBGEM3Index] = None
    bge_enc: Optional[BGEM3PoolPredictor] = None
    if retriever_mode == "bge_m3":
        oc_dir = get_data_cache_dir("open_corpus")
        emb_p = dense_index_path if dense_index_path is not None else (oc_dir / "2wiki_dev_bank_bge_m3_fp16.npy")
        dense_idx = DenseBGEM3Index(emb_p, device=str(model.device))
        bge_enc = BGEM3PoolPredictor(device=str(model.device))

    predictor = CompiledControllerAdapter(
        model, use_compiled=use_compiled, bidir_ensemble=bidir_ensemble
    )
    try:
        return harness_evaluate_regime_b_open_corpus(
            predictor=predictor,
            bank_pkg=bank_pkg,
            first_stage_top50=top50,
            retriever_name=retriever_mode,
            bm25=bm25,
            dense_index=dense_idx,
            bge_encoder=bge_enc,
            save_path=save_path,
            slice_start=500,
            slice_end=500 + len(top50),
            k_turn1=20,
            k_turn2=20,
            tau_sel=tau_sel,
            tau_stop=tau_stop,
            answerer_model=answerer_model,
            answerer_tok=answerer_tok,
            answerer_model_id=answerer_model_id,
            answerer_device=answerer_device,
        )
    finally:
        if bge_enc is not None:
            del bge_enc
        if dense_idx is not None:
            del dense_idx


def score_regime_a_with_answerer(
    base_payload: Dict[str, Any],
    pool_items: Sequence[Dict[str, Any]],
    ans_model: Any,
    ans_tok: Any,
    ans_model_id: str,
    device: torch.device,
    use_mode: str = "dynamic",
    batch_size: int = 16,
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    by_id = {str(it["item_id"]): it for it in pool_items}
    records = copy.deepcopy(base_payload["items"])
    key_map = {"dynamic": "selected_dynamic", "k4": "selected_k4", "k_gold": "selected_k_gold"}
    sel_key = key_map[use_mode]

    qs: List[str] = []
    aliases: List[List[str]] = []
    sel_passages: List[List[str]] = []
    for rec in records:
        src = by_id[str(rec["item_id"])]
        cands = src["candidates"]
        qs.append(str(src["question"]))
        aliases.append(list(src.get("aliases") or [src["answer"]]))
        sel_passages.append([str(cands[int(i)]["formatted"]) for i in rec[sel_key]])

    ans_rows = evaluate_answerer_on_selections(
        model=ans_model,
        tok=ans_tok,
        model_id=ans_model_id,
        questions=qs,
        aliases_list=aliases,
        selected_passages_list=sel_passages,
        device=device,
        batch_size=batch_size,
    )
    for rec, ar in zip(records, ans_rows):
        rec.update(ar)

    payload = {
        **base_payload,
        "answerer_model_id": ans_model_id,
        "answerer_use_mode": use_mode,
        "summary": summarize_regime_a_records(records),
        "items": records,
    }
    if save_path is not None:
        _write_json(save_path, payload)
    return payload


def score_regime_b_with_answerer(
    base_payload: Dict[str, Any],
    bank_pkg: Dict[str, Any],
    ans_model: Any,
    ans_tok: Any,
    ans_model_id: str,
    device: torch.device,
    batch_size: int = 16,
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    sl_start, sl_end = int(base_payload["slice"][0]), int(base_payload["slice"][1])
    meta = get_2wiki_dev_slice(bank_pkg, start=sl_start, end=sl_end)
    by_id = {str(m["item_id"]): m for m in meta}
    bp = bank_pkg["bank_passages"]
    records = copy.deepcopy(base_payload["items"])

    qs: List[str] = []
    aliases: List[List[str]] = []
    t1_passages: List[List[str]] = []
    t2_passages: List[List[str]] = []
    for rec in records:
        m = by_id[str(rec["item_id"])]
        qs.append(str(m["question"]))
        aliases.append(list(m.get("aliases") or [m["answer"]]))
        t1_passages.append([bp[int(pid)] for pid in rec["turn1_selected_pids"]])
        t2_passages.append([bp[int(pid)] for pid in rec["turn2_selected_pids"]])

    ans1 = evaluate_answerer_on_selections(
        ans_model, ans_tok, ans_model_id, qs, aliases, t1_passages, device, batch_size=batch_size
    )
    ans2 = evaluate_answerer_on_selections(
        ans_model, ans_tok, ans_model_id, qs, aliases, t2_passages, device, batch_size=batch_size
    )
    for rec, a1, a2 in zip(records, ans1, ans2):
        rec["turn1_em_hit"] = a1["em_hit"]
        rec["turn1_f1"] = a1["f1"]
        rec["turn1_prompt_toks"] = a1["prompt_toks"]
        rec["turn1_pred_ans"] = a1["pred_ans"]
        rec["turn2_em_hit"] = a2["em_hit"]
        rec["turn2_f1"] = a2["f1"]
        rec["turn2_prompt_toks"] = a2["prompt_toks"]
        rec["turn2_pred_ans"] = a2["pred_ans"]
        esc = bool(rec["escalated_at_tau_stop"])
        rec["final_em_hit"] = a2["em_hit"] if esc else a1["em_hit"]
        rec["final_prompt_toks"] = a2["prompt_toks"] if esc else a1["prompt_toks"]

    routing_summary = summarize_regime_b_routing_curve(records)
    new_sum = dict(base_payload["summary"])
    new_sum["routing_curve"] = routing_summary
    new_sum["final_e2e_em_pct"] = round(100.0 * float(np.mean([r["final_em_hit"] for r in records])), 3)
    new_sum["mean_final_prompt_toks"] = round(float(np.mean([r["final_prompt_toks"] for r in records])), 1)

    payload = {
        **base_payload,
        "answerer_model_id": ans_model_id,
        "summary": new_sum,
        "items": records,
    }
    if save_path is not None:
        _write_json(save_path, payload)
    return payload


def benchmark_solo_latency(
    model: Any,
    items: Sequence[Dict[str, Any]],
    n_warmup: int = 10,
    n_bench: int = 100,
    compile_mode: str = "reduce-overhead",
    bidir_ensemble: bool = False,
    _force_compile: bool = False,
) -> Dict[str, Any]:
    dev = model.device
    use_bidir = bool(bidir_ensemble) and isinstance(model, ScryModel)
    is_scry = isinstance(model, ScryModel)
    is_ce = isinstance(model, PairwiseCEModel)
    bs_val = (2 if use_bidir else 1) if is_scry else 20

    def _step_eager(it: Dict[str, Any]) -> Dict[str, Any]:
        cands = [str(c["formatted"]) for c in it["candidates"]]
        if is_scry:
            return model.predict_pool(
                str(it["question"]), cands, use_compiled=False, bidir_ensemble=use_bidir
            )
        return model.predict_pool(str(it["question"]), cands, use_compiled=False)

    eager_res = harness_benchmark_solo_latency(
        _step_eager, items, warmup=n_warmup, n_bench=n_bench, device=dev
    )
    out: Dict[str, Any] = {
        "batch_size": bs_val,
        "bidir_ensemble": use_bidir,
        "eager": eager_res["summary"],
        "eager_raw_ms": eager_res["latencies_ms"],
    }

    if (is_scry or is_ce) and (dev.type == "cuda" or _force_compile):
        n_avail = len(items)
        bench_slice = [items[i % n_avail] for i in range(n_warmup + n_bench)] if n_avail > 0 else []
        if is_scry:
            seen_buckets = sorted(
                {
                    model._select_bucket_len(
                        len(
                            model.packer.pack_inference(
                                str(it["question"]), [str(c["formatted"]) for c in it["candidates"]]
                            ).input_ids
                        )
                    )
                    for it in bench_slice
                }
            )

            def _step_compiled(it: Dict[str, Any]) -> Dict[str, Any]:
                cands = [str(c["formatted"]) for c in it["candidates"]]
                return model.predict_pool(
                    str(it["question"]), cands, use_compiled=True, bidir_ensemble=use_bidir
                )

        else:
            seen_buckets = sorted(
                {
                    model._select_bucket_len(
                        int(
                            model.pack_pairs(
                                str(it["question"]), [str(c["formatted"]) for c in it["candidates"]]
                            )[0].shape[1]
                        )
                    )
                    for it in bench_slice
                }
            )

            def _step_compiled(it: Dict[str, Any]) -> Dict[str, Any]:
                cands = [str(c["formatted"]) for c in it["candidates"]]
                return model.predict_pool(
                    str(it["question"]), cands, pair_batch_size=20, use_compiled=True
                )

        modes_to_try = [compile_mode] if compile_mode == "default" else [compile_mode, "default"]
        used_mode = compile_mode
        compiled_res = None
        last_err: Optional[Exception] = None
        for try_mode in modes_to_try:
            try:
                model.disable_compiled_inference()
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                if is_scry:
                    model.compile_for_inference(mode=try_mode, batch_sizes=(bs_val,))
                    model.warmup_compiled_buckets(seen_buckets, batch_size=bs_val, n_iters=3)
                else:
                    model.compile_for_inference(mode=try_mode)
                    model.warmup_compiled_buckets(seen_buckets, pair_batch_size=20, n_iters=3)
                compiled_res = harness_benchmark_solo_latency(
                    _step_compiled, items, warmup=n_warmup, n_bench=n_bench, device=dev
                )
                used_mode = try_mode
                break
            except RuntimeError as exc:
                last_err = exc
                print(
                    f"  [WARN] torch.compile(mode={try_mode!r}) failed ({exc!r}); falling back...",
                    flush=True,
                )
                model.disable_compiled_inference()
                if hasattr(torch, "_dynamo"):
                    torch._dynamo.reset()
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
        model.disable_compiled_inference()
        if compiled_res is None and last_err is not None:
            raise last_err
        out["compile_mode_used"] = used_mode
        out["warmed_buckets"] = seen_buckets
        out["compiled"] = compiled_res["summary"]
        out["compiled_raw_ms"] = compiled_res["latencies_ms"]
    return out


def _find_saved_json(out_dir: Path, prefix: str, arm_name: str, require_ans: Optional[str] = None) -> Optional[Path]:
    if require_ans:
        exact = out_dir / f"{prefix}_{arm_name}_ans_{require_ans}.json"
        if exact.exists():
            return exact
        cands = sorted(p for p in out_dir.glob(f"{prefix}_*_ans_{require_ans}.json") if p.is_file())
        return cands[0] if cands else None

    exact = out_dir / f"{prefix}_{arm_name}.json"
    if exact.exists():
        return exact
    cands = sorted(
        p for p in out_dir.glob(f"{prefix}_*.json") if p.is_file() and "_ans_" not in p.name
    )
    return cands[0] if cands else None


def run_calibration_closures(
    model: Any,
    out_dir: Path,
    tau_stop_id: float,
    use_compiled: bool = False,
    bidir_ensemble: bool = False,
    max_cal_items: Optional[int] = None,
    bank_pkg: Optional[Dict[str, Any]] = None,
    bm25_bank: Optional[FastSparseBM25] = None,
) -> Dict[str, Any]:
    from scry.eval.metrics import (
        compute_chain_recall,
        compute_final_hop_hit,
        compute_fractional_gold_recall,
        select_dynamic_indices,
        summarize_regime_a_records,
    )

    arm = getattr(model, "name", "unknown")
    closures: Dict[str, Any] = {"arm": arm}

    msq_ra_p = _find_saved_json(out_dir, "musique_dev", arm)
    msq_suff_p = _find_saved_json(out_dir, "sufficiency_musique_dev", arm)
    msq_ra_items = json.loads(msq_ra_p.read_text(encoding="utf-8")).get("items", []) if msq_ra_p else []
    msq_suff_items = json.loads(msq_suff_p.read_text(encoding="utf-8")).get("items", []) if msq_suff_p else []

    if msq_ra_items:
        has_probs = [r for r in msq_ra_items if r.get("probs") is not None]
        if has_probs:
            unclipped = calibrate_tau_sel(
                [r["scores"] for r in has_probs],
                [r["probs"] for r in has_probs],
                [r["gold_indices"] for r in has_probs],
                min_k=model.config.min_dynamic_k,
                max_k=model.config.max_dynamic_k,
            )
            tau_unclipped = float(unclipped["tau_sel"])
            re_eval_a: Dict[str, Any] = {}
            for ds in ("musique_dev", "hotpotqa_val", "2wiki_dev"):
                p_ds = _find_saved_json(out_dir, ds, arm)
                if not p_ds:
                    continue
                ds_items = json.loads(p_ds.read_text(encoding="utf-8")).get("items", [])
                updated = []
                for r in ds_items:
                    rc = dict(r)
                    if r.get("probs") is not None:
                        sel_d = select_dynamic_indices(
                            r["scores"], r["probs"], tau_sel=tau_unclipped, min_k=2, max_k=4
                        )
                        rc["selected_dynamic"] = sel_d
                        rc["chain_hit_dynamic"] = compute_chain_recall(sel_d, r["gold_indices"])
                        rc["fractional_gold_recall_dynamic"] = round(
                            compute_fractional_gold_recall(sel_d, r["gold_indices"]), 6
                        )
                        rc["final_hop_hit_dynamic"] = compute_final_hop_hit(
                            sel_d, r.get("gold_hop_order") or []
                        )
                    updated.append(rc)
                re_eval_a[ds] = summarize_regime_a_records(updated)
            closures["unclipped_tau_sel"] = {
                "calibration": unclipped,
                "regime_a_reeval": re_eval_a,
            }

    saved_temp = float(model.heads.suff_temperature.detach().cpu().item()) if isinstance(model, ScryModel) else 1.0
    saved_bias = float(model.heads.suff_bias.detach().cpu().item()) if isinstance(model, ScryModel) else 0.0
    if msq_ra_items or msq_suff_items:
        closures["oof_musique_dev"] = run_oof_musique_calibration(
            regime_a_items=msq_ra_items or None,
            suff_items=msq_suff_items or None,
            saved_temperature=saved_temp,
            saved_bias=saved_bias,
            n_folds=5,
            seed=42,
            min_k=model.config.min_dynamic_k,
            max_k=model.config.max_dynamic_k,
        )

    if isinstance(model, ScryModel):
        if bank_pkg is None:
            bank_pkg = load_2wiki_dev_open_corpus_bank()
        cal_meta = get_2wiki_cal_slice(bank_pkg, start=0, end=500)
        if max_cal_items is not None:
            cal_meta = cal_meta[: int(max_cal_items)]
        bp: Sequence[str] = bank_pkg["bank_passages"]

        regb_closures: Dict[str, Any] = {}
        for ret in ("bm25", "bge_m3"):
            base_p = _find_saved_json(out_dir, f"regime_b_{ret}", arm)
            if base_p is None:
                continue
            if ret == "bm25":
                cal_fs = build_or_load_2wiki_cal_bm25_top50(pkg=bank_pkg, bm25=bm25_bank)
            else:
                cal_fs = build_or_load_2wiki_cal_bge_top50(pkg=bank_pkg, device=str(model.device))
            cal_top50 = cal_fs["top50_ids"][: len(cal_meta)]

            cal_p_suff: List[float] = []
            cal_y_chain: List[int] = []
            cal_y_pool: List[int] = []
            for m, t50 in zip(cal_meta, cal_top50):
                g1, g2 = int(m["gold_bank_pair"][0]), int(m["gold_bank_pair"][1])
                t1_pids = [int(x) for x in t50[:20]]
                t1_texts = [bp[pid] for pid in t1_pids]
                pred = model.predict_pool(
                    str(m["question"]),
                    t1_texts,
                    bm25=bm25_bank,
                    use_compiled=use_compiled,
                    bidir_ensemble=bidir_ensemble,
                )
                sel_local = pred["selected_dynamic"]
                sel_pids = {t1_pids[j] for j in sel_local}
                cal_p_suff.append(float(pred["p_sufficient"]))
                cal_y_chain.append(int(g1 in sel_pids and g2 in sel_pids))
                cal_y_pool.append(int(g1 in set(t1_pids) and g2 in set(t1_pids)))

            cal_chain_fit = calibrate_tau_stop(cal_p_suff, cal_y_chain)
            cal_pool_fit = calibrate_tau_stop(cal_p_suff, cal_y_pool)
            tau_live = float(cal_chain_fit["tau_stop"])

            base_items = json.loads(base_p.read_text(encoding="utf-8")).get("items", [])
            op_entry: Dict[str, Any] = {
                "cal_slice": f"2Wiki[0:{len(cal_meta)}]",
                "cal_n": len(cal_meta),
                "cal_pi_chain": round(float(np.mean(cal_y_chain)), 4) if cal_y_chain else 0.0,
                "cal_pi_pool": round(float(np.mean(cal_y_pool)), 4) if cal_y_pool else 0.0,
                "cal_auroc_chain": round(compute_auroc(cal_y_chain, cal_p_suff), 4),
                "cal_auroc_pool": round(compute_auroc(cal_y_pool, cal_p_suff), 4),
                "tau_stop_live_chain": cal_chain_fit,
                "tau_stop_live_pool": cal_pool_fit,
                "base_operating_points": evaluate_regime_b_operating_points(
                    base_items, tau_stop_id=tau_stop_id, tau_stop_live=tau_live, pi_live=0.25, pi_cal=0.50
                ),
                "answerer_operating_points": {},
            }
            for ans_tag in ("qwen3_5_4b", "qwen3_5_9b"):
                ans_p = _find_saved_json(out_dir, f"regime_b_{ret}", arm, require_ans=ans_tag)
                if ans_p is not None:
                    ans_items = json.loads(ans_p.read_text(encoding="utf-8")).get("items", [])
                    op_entry["answerer_operating_points"][ans_tag] = evaluate_regime_b_operating_points(
                        ans_items, tau_stop_id=tau_stop_id, tau_stop_live=tau_live, pi_live=0.25, pi_cal=0.50
                    )
            regb_closures[ret] = op_entry
        closures["regime_b_live_and_bayes"] = regb_closures

    _write_json(out_dir / f"calibration_closures_{arm}.json", closures)
    return closures


def render_stage1_arm_markdown(summary: Dict[str, Any]) -> str:
    lines: List[str] = [f"# Stage-1 Evaluation Summary: `{summary.get('arm', 'unknown')}`", ""]

    ra_rows = []
    for ds_key in ("musique_dev", "hotpotqa_val", "2wiki_dev"):
        s = summary.get(f"regime_a_{ds_key}")
        if not s:
            continue
        ra_rows.append((ds_key, s))
        if ds_key == "musique_dev":
            by_hop = s.get("by_hop") or {}
            for hkey in ("2_hop", "3_hop", "4_hop", "3_4_hop"):
                if hkey in by_hop:
                    ra_rows.append((f"  {ds_key}/{hkey}", by_hop[hkey]))
        if ds_key == "2wiki_dev" and "title_disjoint_hotpot_subset" in s:
            ra_rows.append(("  2wiki_dev/title_disjoint_hotpot", s["title_disjoint_hotpot_subset"]))

    if ra_rows:
        lines.append("## Regime A — Listwise Multi-Hop Set Selection")
        lines.append(
            "| Dataset / Slice | N | Chain `k=|Y+|` | Chain `k=4` | Chain `dyn` | Mean `k` | "
            "Frac Gold `k=|Y+|` | Frac Gold `k=4` | Final-Hop `k=|Y+|` | Final-Hop `k=4` |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for label, s in ra_rows:
            fh_kg = s.get("final_hop_recall_k_gold_pct")
            fh_k4 = s.get("final_hop_recall_k4_pct")
            lines.append(
                f"| {label} | {s.get('n', 0)} | "
                f"{s.get('chain_recall_k_gold_pct', 0.0):.2f}% | "
                f"{s.get('chain_recall_k4_pct', 0.0):.2f}% | "
                f"{s.get('chain_recall_dynamic_pct', 0.0):.2f}% | "
                f"{s.get('mean_dynamic_k', 0.0):.2f} | "
                f"{s.get('fractional_gold_recall_k_gold_pct', 0.0):.2f}% | "
                f"{s.get('fractional_gold_recall_k4_pct', 0.0):.2f}% | "
                f"{(f'{fh_kg:.2f}%' if fh_kg is not None else '—')} | "
                f"{(f'{fh_k4:.2f}%' if fh_k4 is not None else '—')} |"
            )
        lines.append("")

    ans_keys = sorted(k for k in summary if "_ans_" in k)
    if ans_keys:
        lines.append("## Frozen Answerer E2E EM (`Qwen3.5-4B` / `Qwen3.5-9B`)")
        lines.append("| Evaluation Slice | N | E2E EM | Mean Prompt Toks | Final Chain / Budget-50% Gain |")
        lines.append("| :--- | ---: | ---: | ---: | :--- |")
        for ak in ans_keys:
            s = summary[ak]
            if ak.startswith("regime_a_"):
                lines.append(
                    f"| {ak} | {s.get('n', 0)} | {s.get('e2e_em_pct', 0.0):.2f}% | "
                    f"{s.get('mean_prompt_toks', 0.0):.1f} | "
                    f"Chain dyn={s.get('chain_recall_dynamic_pct', 0.0):.2f}% |"
                )
            else:
                m50 = (s.get("routing_curve") or {}).get("matched_50pct_budget") or {}
                gain_ch = m50.get("gain_vs_random_chain_pp")
                gain_em = m50.get("gain_vs_random_em_pp")
                lines.append(
                    f"| {ak} | {s.get('n', 0)} | {s.get('final_e2e_em_pct', 0.0):.2f}% | "
                    f"{s.get('mean_final_prompt_toks', 0.0):.1f} | "
                    f"Final={s.get('final_chain_pct', 0.0):.2f}% "
                    f"(50% gain ch={gain_ch:+.2f}pp, em={gain_em:+.2f}pp) |"
                    if (gain_ch is not None and gain_em is not None)
                    else f"| {ak} | {s.get('n', 0)} | {s.get('final_e2e_em_pct', 0.0):.2f}% | "
                    f"{s.get('mean_final_prompt_toks', 0.0):.1f} | Final={s.get('final_chain_pct', 0.0):.2f}% |"
                )
        lines.append("")

    suff_keys = [k for k in ("sufficiency_musique_dev", "sufficiency_2wiki_dev") if k in summary]
    if suff_keys:
        lines.append("## Controlled `K=20` Sufficiency (`Head 2`)")
        lines.append("| Dataset | N | AUROC | ECE | Brier | Acc@0.5 |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for sk in suff_keys:
            s = summary[sk]
            lines.append(
                f"| {sk} | {s.get('n', 0)} | {s.get('auroc', 0.0):.4f} | "
                f"{s.get('ece', 0.0):.4f} | {s.get('brier', 0.0):.4f} | {s.get('acc_at_05_pct', 0.0):.2f}% |"
            )
        lines.append("")

    oi_keys = [k for k in ("order_invariance_musique_dev", "order_invariance_2wiki_dev") if k in summary]
    if oi_keys:
        lines.append("## Order-Invariance Diagnostic (3 Shuffles: `101, 202, 303`)")
        lines.append("| Dataset | N | Hit Flip `k=|Y+|` | Set Flip `k=|Y+|` | `bridge→ans` | `ans→bridge` | `|Gap|` |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for ok in oi_keys:
            s = summary[ok]
            ds = s.get("directional_split") or {}
            lines.append(
                f"| {ok} | {s.get('n_items', 0)} | "
                f"{s.get('chain_hit_flip_rate_k_gold_pct', 0.0):.2f}% | "
                f"{s.get('set_flip_rate_k_gold_pct', 0.0):.2f}% | "
                f"{ds.get('bridge_before_answer_k_gold_pct', 0.0):.2f}% | "
                f"{ds.get('answer_before_bridge_k_gold_pct', 0.0):.2f}% | "
                f"{ds.get('abs_gap_k_gold_pp', 0.0):.2f} pp |"
            )
        lines.append("")

    rb_keys = [k for k in ("regime_b_bm25", "regime_b_bge_m3") if k in summary]
    if rb_keys:
        lines.append("## Regime B — `398.4K` Open-Corpus 2-Round RAG (`2Wiki[500:1500]`)")
        lines.append("| Retriever | N | T1 Chain | T2 All Chain | Final Chain | Esc Rate | 50%-Budget Gain vs Random |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for rk in rb_keys:
            s = summary[rk]
            m50 = (s.get("routing_curve") or {}).get("matched_50pct_budget") or {}
            gain = m50.get("gain_vs_random_chain_pp", 0.0)
            lines.append(
                f"| {rk} | {s.get('n', 0)} | {s.get('turn1_chain_pct', 0.0):.2f}% | "
                f"{s.get('turn2_chain_pct', 0.0):.2f}% | {s.get('final_chain_pct', 0.0):.2f}% | "
                f"{s.get('escalation_rate_pct', 0.0):.2f}% | {gain:+.2f} pp |"
            )
        lines.append("")

    if "latency_benchmark" in summary:
        lat_d = summary["latency_benchmark"]
        bs_lbl = lat_d.get("batch_size", 1)
        lines.append(f"## Isolated Solo `bs={bs_lbl}` Latency")
        lines.append("| Mode | N | Median (ms) | Mean (ms) | p90 (ms) | p95 (ms) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for mode, stats in lat_d.items():
            if not isinstance(stats, dict) or "med_ms" not in stats:
                continue
            lines.append(
                f"| {mode} | {stats.get('n', 0)} | {stats.get('med_ms', 0.0):.2f} | "
                f"{stats.get('mean_ms', 0.0):.2f} | {stats.get('p90_ms', 0.0):.2f} | {stats.get('p95_ms', 0.0):.2f} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate trained Scry or Pairwise-CE checkpoint for Stage 1.")
    p.add_argument("--model-type", type=str, required=True, choices=["scry", "pairwise_ce"])
    p.add_argument("--checkpoint-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--arm-name", type=str, default=None, help="Optional arm tag written to per-item JSONs.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--recalibrate-id-dev", action="store_true")
    p.add_argument("--run-regime-a", action="store_true")
    p.add_argument("--run-order-invariance", action="store_true")
    p.add_argument("--order-n", type=int, default=300)
    p.add_argument("--run-sufficiency", action="store_true")
    p.add_argument("--run-regime-b-bm25", action="store_true")
    p.add_argument("--run-regime-b-bge", action="store_true")
    p.add_argument("--dense-index-path", type=str, default=None)
    p.add_argument("--run-latency", "--bench-latency", dest="run_latency", action="store_true")
    p.add_argument(
        "--bench-latency-only",
        action="store_true",
        help="Run ONLY solo latency (bs=1 eager+compiled for Scry; bs=20 for Pairwise-CE) and merge into existing stage1_eval_summary.json.",
    )
    p.add_argument("--latency-warmup", type=int, default=10)
    p.add_argument("--latency-n-bench", type=int, default=100)
    p.add_argument("--run-all", action="store_true")
    p.add_argument(
        "--eval-answerer-model",
        type=str,
        default=None,
        help="Single frozen answerer HF ID (deprecated alias for --eval-answerer-models).",
    )
    p.add_argument(
        "--eval-answerer-models",
        nargs="+",
        default=None,
        help="One or more frozen answerer HF IDs (e.g. Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B).",
    )
    p.add_argument("--answerer-use-mode", type=str, default="dynamic", choices=["dynamic", "k4", "k_gold"])
    p.add_argument("--answerer-batch-size", type=int, default=16)
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--use-compiled", action="store_true")
    p.add_argument(
        "--bidir-ensemble",
        action="store_true",
        help="Zero-retraining bs=2 forward+reversed ensemble for exact candidate reversal symmetry.",
    )
    p.add_argument(
        "--run-calibration-closures",
        action="store_true",
        help="Run Stage-1 Closure Item 3 (unclipped 0.002..0.95 tau_sel, 5-fold OOF MuSiQue-dev, 2Wiki[:500] live + Bayes pi_live=0.25) and merge into stage1_eval_summary.json.",
    )
    p.add_argument("--cal-closures-max-items", type=int, default=None)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.model_type == "scry":
        model: Any = ScryModel.from_checkpoint(args.checkpoint_dir, dtype=dtype, device=device)
        tau_sel = float(model.heads.tau_sel.detach().cpu().item())
        tau_stop = float(model.heads.tau_stop.detach().cpu().item())
        if args.bidir_ensemble:
            model.bidir_ensemble = True
    else:
        model = PairwiseCEModel.from_checkpoint(args.checkpoint_dir, dtype=dtype, device=device)
        tau_sel = float(model.tau_sel.detach().cpu().item())
        tau_stop = 0.5

    if args.arm_name:
        model.name = args.arm_name
    elif args.bidir_ensemble and isinstance(model, ScryModel):
        model.name = f"{model.name}_bidir"

    use_bidir = bool(args.bidir_ensemble) and isinstance(model, ScryModel)

    summary_path = out_dir / "stage1_eval_summary.json"
    summary = _load_or_init_summary(
        summary_path=summary_path,
        run_all=bool(args.run_all),
        arm=model.name,
        model_type=args.model_type,
        checkpoint_dir=str(args.checkpoint_dir),
    )

    msq_dev = load_musique_pools(split="validation", seed=42, target_k=20)
    msq_dev_eval = msq_dev[: args.max_items] if args.max_items is not None else msq_dev

    if args.bench_latency_only:
        if isinstance(model, ScryModel):
            model.disable_compiled_inference()
        lat = benchmark_solo_latency(
            model,
            msq_dev_eval,
            n_warmup=args.latency_warmup,
            n_bench=args.latency_n_bench,
            bidir_ensemble=use_bidir,
        )
        lat_key = "latency_benchmark_bidir" if use_bidir else "latency_benchmark"
        _write_json(out_dir / f"latency_{model.name}.json", lat)
        summary[lat_key] = {k: v for k, v in lat.items() if not k.endswith("_raw_ms")}
        _write_json(summary_path, summary)
        (out_dir / "stage1_eval_summary.md").write_text(
            render_stage1_arm_markdown(summary), encoding="utf-8"
        )
        print(json.dumps(summary[lat_key], indent=2), flush=True)
        return 0

    if args.recalibrate_id_dev:
        ckpt_dir = Path(args.checkpoint_dir)
        if isinstance(model, ScryModel):
            msq_suff = build_controlled_sufficiency_eval_pool(msq_dev, seed=12345, target_k=20)
            cal = calibrate_scry_on_id_dev(model, msq_dev, msq_suff, max_items=args.max_items)
            tau_sel = float(model.heads.tau_sel.detach().cpu().item())
            tau_stop = float(model.heads.tau_stop.detach().cpu().item())
            torch.save(model.heads.state_dict(), ckpt_dir / "scry_heads.pt")
        else:
            cal = calibrate_pairwise_ce_on_id_dev(model, msq_dev, max_items=args.max_items)
            tau_sel = float(model.tau_sel.detach().cpu().item())
            head_state = {
                "score_head": model.score_head.state_dict(),
                "alpha_0": model.alpha_0.detach().cpu(),
                "alpha_1": model.alpha_1.detach().cpu(),
                "beta_0": model.beta_0.detach().cpu(),
                "tau_sel": model.tau_sel.detach().cpu(),
            }
            torch.save(head_state, ckpt_dir / "pairwise_ce_head.pt")
        _write_json(ckpt_dir / "id_calibration.json", cal)
        _write_json(out_dir / "id_calibration.json", cal)
        summary["id_calibration"] = cal

    if args.use_compiled and isinstance(model, ScryModel) and device.type == "cuda":
        bs_target = 2 if use_bidir else 1
        model.compile_for_inference(mode="reduce-overhead", batch_sizes=(bs_target,))

    run_a = args.run_all or args.run_regime_a
    run_ord = args.run_all or args.run_order_invariance
    run_suff = (args.run_all or args.run_sufficiency) and isinstance(model, ScryModel)
    run_b_bm25 = args.run_all or args.run_regime_b_bm25
    oc_dir = get_data_cache_dir("open_corpus")
    default_bge_emb = oc_dir / "2wiki_dev_bank_bge_m3_fp16.npy"
    bge_path = (
        Path(args.dense_index_path)
        if args.dense_index_path
        else (default_bge_emb if default_bge_emb.exists() else None)
    )
    run_b_bge = args.run_regime_b_bge or (args.run_all and bge_path is not None)
    run_lat = args.run_all or args.run_latency

    answerer_models: List[str] = []
    if args.eval_answerer_models:
        answerer_models.extend(args.eval_answerer_models)
    if args.eval_answerer_model and args.eval_answerer_model not in answerer_models:
        answerer_models.append(args.eval_answerer_model)

    twiki_dev = None
    if run_a or run_suff or run_ord:
        hp_titles = get_hotpotqa_train_titles(seed=42, n_items=20000)
        twiki_dev = load_2wiki_dev_500_1500(seed=42, target_k=20, hotpot_train_titles=hp_titles)
        if args.max_items is not None:
            twiki_dev = twiki_dev[: args.max_items]

    regime_a_payloads: Dict[str, Dict[str, Any]] = {}
    regime_a_pools: Dict[str, List[Dict[str, Any]]] = {}
    if run_a:
        hp_val = load_hotpotqa_val_500(seed=42, target_k=20)
        if args.max_items is not None:
            hp_val = hp_val[: args.max_items]
        for ds_name, ds_items in [
            ("musique_dev", msq_dev_eval),
            ("hotpotqa_val", hp_val),
            ("2wiki_dev", twiki_dev),
        ]:
            res = evaluate_regime_a_dataset(
                model,
                ds_items,
                ds_name,
                tau_sel=tau_sel,
                use_compiled=args.use_compiled,
                bidir_ensemble=use_bidir,
                save_path=out_dir / f"{ds_name}_{model.name}.json",
            )
            regime_a_payloads[ds_name] = res
            regime_a_pools[ds_name] = list(ds_items)
            summary[f"regime_a_{ds_name}"] = res["summary"]

    if run_ord:
        for ds_name, ds_items in [("musique_dev", msq_dev_eval), ("2wiki_dev", twiki_dev)]:
            ord_res = evaluate_order_invariance(
                model,
                ds_items[: args.order_n],
                seeds=(101, 202, 303),
                use_compiled=args.use_compiled,
                bidir_ensemble=use_bidir,
                save_path=out_dir / f"order_invariance_{ds_name}_{model.name}.json",
            )
            summary[f"order_invariance_{ds_name}"] = ord_res["summary"]

    if run_suff and isinstance(model, ScryModel):
        for ds_name, ds_items in [("musique_dev", msq_dev_eval), ("2wiki_dev", twiki_dev)]:
            sres = evaluate_controlled_sufficiency(
                model,
                ds_items,
                ds_name,
                use_compiled=args.use_compiled,
                bidir_ensemble=use_bidir,
                already_controlled=False,
                seed=12345,
                save_path=out_dir / f"sufficiency_{ds_name}_{model.name}.json",
            )
            summary[f"sufficiency_{ds_name}"] = sres["summary"]

    bank_pkg = None
    bm25_bank = None
    if run_b_bm25 or run_b_bge or args.run_calibration_closures:
        bank_pkg = load_2wiki_dev_open_corpus_bank()
        bm25_bank = FastSparseBM25(bank_pkg["bank_passages"], verbose=False)

    regime_b_payloads: Dict[str, Dict[str, Any]] = {}
    if run_b_bm25:
        b_bm25 = evaluate_regime_b_open_corpus(
            model,
            retriever_mode="bm25",
            max_items=args.max_items,
            tau_sel=tau_sel,
            tau_stop=tau_stop,
            use_compiled=args.use_compiled,
            bidir_ensemble=use_bidir,
            save_path=out_dir / f"regime_b_bm25_{model.name}.json",
            bank_pkg=bank_pkg,
            bm25=bm25_bank,
        )
        regime_b_payloads["bm25"] = b_bm25
        summary["regime_b_bm25"] = b_bm25["summary"]

    if run_b_bge:
        b_bge = evaluate_regime_b_open_corpus(
            model,
            retriever_mode="bge_m3",
            dense_index_path=bge_path,
            max_items=args.max_items,
            tau_sel=tau_sel,
            tau_stop=tau_stop,
            use_compiled=args.use_compiled,
            bidir_ensemble=use_bidir,
            save_path=out_dir / f"regime_b_bge_m3_{model.name}.json",
            bank_pkg=bank_pkg,
            bm25=bm25_bank,
        )
        regime_b_payloads["bge_m3"] = b_bge
        summary["regime_b_bge_m3"] = b_bge["summary"]

    if run_lat:
        if isinstance(model, ScryModel):
            model.disable_compiled_inference()
        lat = benchmark_solo_latency(
            model,
            msq_dev_eval,
            n_warmup=args.latency_warmup,
            n_bench=args.latency_n_bench,
            bidir_ensemble=use_bidir,
        )
        lat_key = "latency_benchmark_bidir" if use_bidir else "latency_benchmark"
        _write_json(out_dir / f"latency_{model.name}.json", lat)
        summary[lat_key] = {k: v for k, v in lat.items() if not k.endswith("_raw_ms")}

    moved_router_to_cpu = False
    if answerer_models and (regime_a_payloads or regime_b_payloads):
        model.to("cpu")
        moved_router_to_cpu = True
        if device.type == "cuda":
            torch.cuda.empty_cache()

        for ans_id in answerer_models:
            atag = _answerer_tag(ans_id)
            ans_model, ans_tok = load_frozen_answerer(ans_id, device=device, dtype=dtype)
            try:
                for ds_name, base_p in regime_a_payloads.items():
                    enriched = score_regime_a_with_answerer(
                        base_payload=base_p,
                        pool_items=regime_a_pools[ds_name],
                        ans_model=ans_model,
                        ans_tok=ans_tok,
                        ans_model_id=ans_id,
                        device=device,
                        use_mode=args.answerer_use_mode,
                        batch_size=args.answerer_batch_size,
                        save_path=out_dir / f"{ds_name}_{model.name}_ans_{atag}.json",
                    )
                    summary[f"regime_a_{ds_name}_ans_{atag}"] = enriched["summary"]

                for ret_name, base_b in regime_b_payloads.items():
                    assert bank_pkg is not None
                    enriched_b = score_regime_b_with_answerer(
                        base_payload=base_b,
                        bank_pkg=bank_pkg,
                        ans_model=ans_model,
                        ans_tok=ans_tok,
                        ans_model_id=ans_id,
                        device=device,
                        batch_size=args.answerer_batch_size,
                        save_path=out_dir / f"regime_b_{ret_name}_{model.name}_ans_{atag}.json",
                    )
                    summary[f"regime_b_{ret_name}_ans_{atag}"] = enriched_b["summary"]
            finally:
                del ans_model, ans_tok
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    if args.run_calibration_closures:
        if moved_router_to_cpu:
            model.to(device)
        cal_closures = run_calibration_closures(
            model=model,
            out_dir=out_dir,
            tau_stop_id=tau_stop,
            use_compiled=args.use_compiled,
            bidir_ensemble=use_bidir,
            max_cal_items=args.cal_closures_max_items,
            bank_pkg=bank_pkg,
            bm25_bank=bm25_bank,
        )
        summary["calibration_closures"] = cal_closures

    _write_json(out_dir / "stage1_eval_summary.json", summary)
    (out_dir / "stage1_eval_summary.md").write_text(
        render_stage1_arm_markdown(summary), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
