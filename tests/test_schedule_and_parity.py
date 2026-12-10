from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from scry.data.locks import (
    EXPECTED_RESERVE_HALF2_COUNT,
    EXPECTED_RESERVE_HALF2_SHA256,
    ReserveHalf2LockError,
    assert_no_reserve_half2,
    get_reserve_half2_ids,
    load_split_manifest,
)
from scry.models.pairwise_ce import PairwiseCEConfig, PairwiseCEModel
from scry.models.scry_model import ScryConfig, ScryModel
from scry.models.tokens import ScryInputPacker, collate_packed_pools
from scry.train.schedule import (
    assert_constant_k,
    assert_no_reserve_half2_in_items,
    iter_deterministic_batches,
    schedule_fingerprint,
)
from scry.train.trainer import TrainConfig, train_pairwise_ce, train_scry
from tests.conftest import MockOffsetTokenizer, make_synthetic_k20_pool, make_tiny_qwen35_lm


def test_constant_k20_invariant_across_all_dropout_modes() -> None:
    modes = ["full", "drop_1_hop", "drop_all_gold", "1hop_pos", "1hop_neg"]
    items = [make_synthetic_k20_pool(f"it_{i}", dropout_mode=m, k=20) for i, m in enumerate(modes)]
    assert_constant_k(items, expected_k=20)

    bad_items = copy.deepcopy(items)
    bad_items[2]["candidates"].pop()
    with pytest.raises(ValueError, match="Constant-K=20 invariant violated"):
        assert_constant_k(bad_items, expected_k=20)


def test_per_step_candidate_permutation_preserves_gold_hops_and_bridge_spans() -> None:
    tok = MockOffsetTokenizer(vocab_size=256)
    packer = ScryInputPacker(tok, sentinel_ids=(252, 253, 254, 255))
    item = make_synthetic_k20_pool("perm_0", dropout_mode="full", k=20, n_hops=3)

    seen_perms = set()
    for step in range(8):
        packed = packer.pack_training_item(item, rng=random.Random(100 + step), permute=True)
        seen_perms.add(tuple(packed.perm))
        assert len(packed.cand_token_spans) == 20
        assert packed.gold_mask is not None
        assert sum(packed.gold_mask) == 3

        assert packed.gold_hop_order is not None and len(packed.gold_hop_order) == 3
        for hop_idx, new_c in enumerate(packed.gold_hop_order):
            orig_c = packed.perm[new_c]
            assert item["candidates"][orig_c]["hop_idx"] == hop_idx
            assert packed.gold_mask[new_c] == 1

        assert packed.has_bridge_span is True
        assert packed.bridge_token_labels is not None
        batch = collate_packed_pools([packed], pad_token_id=0)
        b_lbl = batch["bridge_token_labels"][0]
        c_mask = batch["cand_token_mask"][0]
        assert float(b_lbl[~c_mask].sum().item()) == 0.0
        hop0_new = packed.gold_hop_order[0]
        s0, e0 = packed.cand_token_spans[hop0_new]
        pos_idxs = torch.nonzero(b_lbl > 0.5, as_tuple=False).squeeze(-1).tolist()
        assert len(pos_idxs) >= 1
        assert all(s0 <= idx < e0 for idx in pos_idxs)

    assert len(seen_perms) > 1, "Per-step permutation should vary across steps"


def test_reserve_half2_hard_sha256_lock_cannot_be_bypassed() -> None:
    manifest = load_split_manifest()
    assert manifest["sha256"]["reserve_half2_ids"] == EXPECTED_RESERVE_HALF2_SHA256
    assert manifest["sha256"]["reserve_half2_ids"].startswith("764c8d83")
    reserve_ids = get_reserve_half2_ids()
    assert len(reserve_ids) == EXPECTED_RESERVE_HALF2_COUNT == 2643

    safe_pool = [make_synthetic_k20_pool("safe_train_0", dropout_mode="full", k=20)]
    assert_no_reserve_half2_in_items(safe_pool)

    sealed_id = next(iter(reserve_ids))
    tainted_pool = [make_synthetic_k20_pool(sealed_id, dropout_mode="full", k=20)]
    with pytest.raises(ReserveHalf2LockError):
        assert_no_reserve_half2([sealed_id], context="unit_test")
    with pytest.raises(ReserveHalf2LockError):
        assert_no_reserve_half2_in_items(tainted_pool)


def test_exact_schedule_parity_and_trainer_e2e_across_seeds(tmp_path: Path) -> None:
    modes = ["full", "drop_1_hop", "drop_all_gold", "1hop_pos", "1hop_neg"]
    items = [make_synthetic_k20_pool(f"p_{i}", dropout_mode=modes[i % len(modes)], k=20) for i in range(12)]

    fps = {}
    for seed in (42, 43, 44):
        batches_a = [
            (ep, st, [x["item_id"] for x in b])
            for ep, st, b in iter_deterministic_batches(items, seed=seed, epochs=1, batch_size=2)
        ]
        batches_b = [
            (ep, st, [x["item_id"] for x in b])
            for ep, st, b in iter_deterministic_batches(items, seed=seed, epochs=1, batch_size=2)
        ]
        assert batches_a == batches_b
        fp1 = schedule_fingerprint(items, seed=seed, epochs=1, batch_size=2)
        fp2 = schedule_fingerprint(items, seed=seed, epochs=1, batch_size=2)
        assert fp1 == fp2
        fps[seed] = fp1
    assert len(set(fps.values())) == 3, "Different seeds must produce distinct schedule orderings"

    tok = MockOffsetTokenizer(vocab_size=256)
    lm1 = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, hidden_size=32, intermediate_size=64)
    lm2 = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, hidden_size=32, intermediate_size=64)

    scry_model = ScryModel(
        lm1, tok, ScryConfig(model_id="tiny", attn_implementation="eager", sentinel_ids=(252, 253, 254, 255))
    )
    ce_model = PairwiseCEModel(
        lm2, tok, PairwiseCEConfig(model_id="tiny", attn_implementation="eager", sentinel_ids=(252, 253, 254, 255))
    )

    tcfg = TrainConfig(
        seed=42,
        epochs=1,
        micro_batch_size=2,
        grad_accum_steps=2,
        log_every=1,
        max_steps=2,
        expected_k=20,
        pair_batch_size=20,
    )
    sum_scry = train_scry(scry_model, items, tmp_path / "scry_run", tcfg)
    sum_ce = train_pairwise_ce(ce_model, items, tmp_path / "ce_run", tcfg)

    assert sum_scry["schedule_sha256"] == sum_ce["schedule_sha256"]
    assert sum_scry["opt_steps"] == sum_ce["opt_steps"] == 2
    assert sum_scry["last_log"]["grad_norm_w"] > 0.0
    assert sum_scry["last_log"]["grad_norm_l0"] > 0.0
    assert sum_scry["last_log"]["grad_norm_last"] > 0.0
    assert (tmp_path / "scry_run" / "final" / "scry_heads.pt").exists()
    assert (tmp_path / "ce_run" / "final" / "pairwise_ce_head.pt").exists()


def test_pairwise_ce_candidate_independence_and_api_contract() -> None:
    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, hidden_size=32, intermediate_size=64)
    ce = PairwiseCEModel(
        lm, tok, PairwiseCEConfig(model_id="tiny", attn_implementation="eager", sentinel_ids=(252, 253, 254, 255))
    )
    ce.eval()

    item = make_synthetic_k20_pool("ce_indep", dropout_mode="full", k=20)
    cands_a = [c["formatted"] for c in item["candidates"]]
    cands_b = list(cands_a)
    cands_b[1] = "Doc1: Completely different unrelated passage text replacing candidate 1."

    pred_a = ce.predict_pool(item["question"], cands_a, pair_batch_size=20)
    pred_b = ce.predict_pool(item["question"], cands_b, pair_batch_size=20)

    assert len(pred_a["scores"]) == 20
    assert len(pred_a["probs"]) == 20
    assert 2 <= len(pred_a["selected_dynamic"]) <= 4
    assert pred_a["p_sufficient"] is None
    assert pred_a["bridge_terms"] == []
    assert pred_a["spans"] == []

    assert abs(pred_a["scores"][0] - pred_b["scores"][0]) < 1e-5
    assert abs(pred_a["scores"][1] - pred_b["scores"][1]) > 1e-4


def test_stage1_eval_helpers_and_cli_parsers_integrate_with_scry_eval() -> None:
    from scripts.train_eval_stage1 import (
        build_parser as build_eval_parser,
        evaluate_controlled_sufficiency,
        evaluate_order_invariance,
        evaluate_regime_a_dataset,
    )
    from scripts.train_pairwise_ce import build_parser as build_ce_parser
    from scripts.train_scry import build_parser as build_scry_parser

    s_args = build_scry_parser().parse_args(
        [
            "--output-dir",
            "/tmp/scry_test",
            "--seed",
            "43",
            "--ablation-1a-layer-staged",
            "--mix-hotpot-20k",
            "--order-mode",
            "block_diag_flex",
        ]
    )
    assert s_args.seed == 43
    assert s_args.ablation_1a_layer_staged is True
    assert s_args.mix_hotpot_20k is True
    assert s_args.order_mode == "block_diag_flex"

    ce_args = build_ce_parser().parse_args(["--output-dir", "/tmp/ce_test", "--seed", "43", "--mix-hotpot-20k"])
    assert ce_args.seed == 43 and ce_args.mix_hotpot_20k is True

    ev_args = build_eval_parser().parse_args(
        ["--model-type", "scry", "--checkpoint-dir", "/tmp/ckpt", "--output-dir", "/tmp/out", "--run-all"]
    )
    assert ev_args.model_type == "scry" and ev_args.run_all is True

    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, hidden_size=32, intermediate_size=64)
    model = ScryModel(
        lm, tok, ScryConfig(model_id="tiny", attn_implementation="eager", sentinel_ids=(252, 253, 254, 255))
    )
    items = [
        make_synthetic_k20_pool("ev_0", dropout_mode="full", k=20, n_hops=2),
        make_synthetic_k20_pool("ev_1", dropout_mode="full", k=20, n_hops=3),
    ]
    suff_items = [
        make_synthetic_k20_pool("sf_0", dropout_mode="full", k=20, n_hops=2),
        make_synthetic_k20_pool("sf_1", dropout_mode="drop_1_hop", k=20, n_hops=2),
        make_synthetic_k20_pool("sf_2", dropout_mode="drop_all_gold", k=20, n_hops=2),
    ]

    ra = evaluate_regime_a_dataset(model, items, "synthetic_dev")
    assert ra["summary"]["n"] == 2
    assert "items" in ra and len(ra["items"]) == 2
    assert "chain_recall_k_gold_pct" in ra["summary"]
    assert "title_disjoint_hotpot_subset" in ra["summary"]

    oi = evaluate_order_invariance(model, items, seeds=(101, 202, 303))
    assert oi["summary"]["n_items"] == 2
    assert oi["summary"]["n_shuffles"] == 3
    assert oi["seeds"] == [101, 202, 303]
    assert "items" in oi
    assert "directional_split" in oi["summary"]

    sf = evaluate_controlled_sufficiency(model, suff_items, "synthetic_suff", already_controlled=True)
    assert sf["summary"]["n"] == 3
    assert "items" in sf
    assert sf["summary"]["auroc"] is not None
    assert sf["summary"]["ece"] is not None

    from scry.eval.harness import evaluate_regime_a

    h_out = evaluate_regime_a(model, items, log_every=0)
    assert h_out["summary"]["n"] == 2
    assert "chain_recall_k_gold_pct" in h_out["summary"]
    assert "fractional_gold_recall_k_gold_pct" in h_out["summary"]
    assert "final_hop_recall_k_gold_pct" in h_out["summary"]
    for rec, src in zip(h_out["items"], items):
        assert rec["gold_hop_order"] == src["gold_hop_order"]
        assert "fractional_gold_recall_k_gold" in rec
        assert "final_hop_hit_k_gold" in rec

    from scripts.train_eval_stage1 import render_stage1_arm_markdown

    ev_multi = build_eval_parser().parse_args(
        [
            "--model-type",
            "scry",
            "--checkpoint-dir",
            "/tmp/ckpt",
            "--output-dir",
            "/tmp/out",
            "--run-all",
            "--eval-answerer-models",
            "Qwen/Qwen3.5-4B",
            "Qwen/Qwen3.5-9B",
        ]
    )
    assert ev_multi.eval_answerer_models == ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"]
    md = render_stage1_arm_markdown(
        {
            "arm": "scry_test",
            "regime_a_musique_dev": ra["summary"],
            "order_invariance_musique_dev": oi["summary"],
            "sufficiency_musique_dev": sf["summary"],
        }
    )
    assert "Frac Gold `k=|Y+|`" in md and "Final-Hop `k=|Y+|`" in md


def test_addition1_partial_chain_and_final_hop_recall_exactness() -> None:
    from scry.eval.harness import evaluate_regime_a
    from scry.eval.metrics import (
        compute_final_hop_hit,
        compute_fractional_gold_recall,
        summarize_regime_a_records,
    )

    assert compute_fractional_gold_recall([0, 2], [0, 1]) == pytest.approx(0.5)
    assert compute_fractional_gold_recall([0, 1, 5], [0, 1, 2, 3]) == pytest.approx(0.5)
    assert compute_fractional_gold_recall([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)
    assert compute_fractional_gold_recall([4, 5], [0, 1]) == pytest.approx(0.0)
    assert compute_final_hop_hit([0, 2], [0, 1, 2]) == 1
    assert compute_final_hop_hit([0, 1], [0, 1, 2]) == 0
    assert compute_final_hop_hit([0, 1], []) is None

    it2 = make_synthetic_k20_pool("m2", dropout_mode="full", k=20, n_hops=2)
    it3 = make_synthetic_k20_pool("m3", dropout_mode="full", k=20, n_hops=3)
    it4 = make_synthetic_k20_pool("m4", dropout_mode="full", k=20, n_hops=3)
    it4["n_hops"] = 4
    it4["gold_indices"] = [0, 1, 2, 3]
    it4["gold_hop_order"] = [0, 1, 2, 3]
    it4["candidates"][3]["is_gold"] = True
    it4["candidates"][3]["hop_idx"] = 3
    it4["meta"]["title_disjoint_hotpot"] = False

    class _ScriptedPredictor:
        name = "scripted_partial_chain"

        def __init__(self) -> None:
            self._call = 0

        def predict_pool(self, question, candidates, bm25=None):
            del question, bm25
            k = len(candidates)
            scores = [-10.0] * k
            if self._call == 0:
                for idx, sc in [(0, 10.0), (1, 9.0), (5, 2.0), (6, 1.0)]:
                    scores[idx] = sc
                sel_dyn = [0, 1]
            elif self._call == 1:
                for idx, sc in [(0, 10.0), (2, 9.0), (9, 8.0), (1, 7.0)]:
                    scores[idx] = sc
                sel_dyn = [0, 2]
            else:
                for idx, sc in [(0, 10.0), (1, 9.0), (8, 8.0), (9, 7.0)]:
                    scores[idx] = sc
                sel_dyn = [0, 1, 8]
            self._call += 1
            return {
                "scores": scores,
                "probs": None,
                "selected_dynamic": sel_dyn,
                "p_sufficient": None,
                "bridge_terms": [],
                "spans": [],
            }

    out = evaluate_regime_a(_ScriptedPredictor(), [it2, it3, it4], log_every=0)
    assert len(out["items"]) == 3
    assert out["items"][0]["gold_hop_order"] == [0, 1]
    assert out["items"][1]["gold_hop_order"] == [0, 1, 2]
    assert out["items"][2]["gold_hop_order"] == [0, 1, 2, 3]

    recomp = summarize_regime_a_records(out["items"])
    assert recomp == out["summary"]

    s = out["summary"]
    assert s["chain_recall_k_gold_pct"] == pytest.approx(33.333, abs=1e-3)
    assert s["fractional_gold_recall_k_gold_pct"] == pytest.approx(72.222, abs=1e-3)
    assert s["final_hop_recall_k_gold_pct"] == pytest.approx(66.667, abs=1e-3)
    assert s["chain_recall_k4_pct"] == pytest.approx(66.667, abs=1e-3)
    assert s["fractional_gold_recall_k4_pct"] == pytest.approx(83.333, abs=1e-3)
    assert s["final_hop_recall_k4_pct"] == pytest.approx(66.667, abs=1e-3)
    assert s["fractional_gold_recall_dynamic_pct"] == pytest.approx(72.222, abs=1e-3)
    assert s["final_hop_recall_dynamic_pct"] == pytest.approx(66.667, abs=1e-3)

    assert s["by_hop"]["2_hop"]["fractional_gold_recall_k_gold_pct"] == pytest.approx(100.0, abs=1e-3)
    assert s["by_hop"]["3_hop"]["fractional_gold_recall_k_gold_pct"] == pytest.approx(66.667, abs=1e-3)
    assert s["by_hop"]["3_hop"]["final_hop_recall_k_gold_pct"] == pytest.approx(100.0, abs=1e-3)
    assert s["by_hop"]["4_hop"]["fractional_gold_recall_k_gold_pct"] == pytest.approx(50.0, abs=1e-3)
    assert s["by_hop"]["4_hop"]["final_hop_recall_k_gold_pct"] == pytest.approx(0.0, abs=1e-3)
    assert s["by_hop"]["3_4_hop"]["fractional_gold_recall_k_gold_pct"] == pytest.approx(58.333, abs=1e-3)
    assert s["by_hop"]["3_4_hop"]["final_hop_recall_k_gold_pct"] == pytest.approx(50.0, abs=1e-3)
    assert s["title_disjoint_hotpot_subset"]["n"] == 2
    assert s["title_disjoint_hotpot_subset"]["final_hop_recall_k_gold_pct"] == pytest.approx(100.0, abs=1e-3)


def test_fix1_regime_b_turn2_recovers_rank5_to_20_gold_hop2_without_duplicating_keep_t1() -> None:
    from scry.data.bm25 import FastSparseBM25
    from scry.eval.harness import evaluate_regime_b_open_corpus

    bank_passages = [f"Doc{i}: generic unrelated filler topic alpha {i}" for i in range(30)]
    bank_passages[0] = "HopOne: AlphaLab founder moved to zorblaxian city."
    bank_passages[12] = "HopTwo: zorblaxian city is the capital of Kryptonopolis province."
    bm25 = FastSparseBM25(bank_passages, verbose=False)

    bank_pkg = {
        "bank_passages": bank_passages,
        "meta": [
            {
                "item_id": "safe_regb_fix1_0",
                "question": "What province contains the city where AlphaLab founder moved?",
                "answer": "Kryptonopolis",
                "aliases": ["Kryptonopolis"],
                "hop1_title": "HopOne",
                "hop2_title": "HopTwo",
                "gold_bank_pair": [0, 12],
            }
        ],
    }
    first_stage_top50 = [list(range(25))]

    class _TwoRoundBridgePredictor:
        name = "scripted_fix1_bridge"

        def __init__(self) -> None:
            self.seen_pools: List[List[str]] = []

        def predict_pool(self, question, candidates, bm25=None):
            del question, bm25
            self.seen_pools.append(list(candidates))
            if len(self.seen_pools) == 1:
                scores = [10.0, 9.0, 8.0, 7.0] + [0.0] * (len(candidates) - 4)
                return {
                    "scores": scores,
                    "probs": [0.9, 0.8, 0.7, 0.6] + [0.05] * (len(candidates) - 4),
                    "selected_dynamic": [0, 1, 2, 3],
                    "p_sufficient": 0.1,
                    "bridge_terms": [("zorblaxian", 1.0)],
                    "spans": [],
                }
            scores = [
                10.0 if ("HopOne:" in c or "HopTwo:" in c) else 0.0
                for c in candidates
            ]
            top2 = sorted(range(len(candidates)), key=lambda idx: scores[idx], reverse=True)[:2]
            return {
                "scores": scores,
                "probs": [0.95 if i in top2 else 0.05 for i in range(len(candidates))],
                "selected_dynamic": top2,
                "p_sufficient": 0.95,
                "bridge_terms": [],
                "spans": [],
            }

    pred_bm25 = _TwoRoundBridgePredictor()
    res_bm25 = evaluate_regime_b_open_corpus(
        predictor=pred_bm25,
        bank_pkg=bank_pkg,
        first_stage_top50=first_stage_top50,
        retriever_name="bm25",
        bm25=bm25,
        slice_start=0,
        slice_end=1,
        k_turn1=20,
        k_turn2=20,
        log_every=0,
    )
    rec_bm25 = res_bm25["items"][0]
    assert rec_bm25["turn1_chain_hit"] == 0
    assert rec_bm25["turn2_pool_ceiling"] == 1
    assert rec_bm25["turn2_chain_hit"] == 1
    assert rec_bm25["final_chain_hit"] == 1
    assert len(pred_bm25.seen_pools) == 2
    assert len(pred_bm25.seen_pools[1]) == 20
    assert len(set(pred_bm25.seen_pools[1])) == 20
    assert bank_passages[12] in pred_bm25.seen_pools[1]

    observed_excludes: List[List[int]] = []

    class _MockDenseIndex:
        def search_vectors_topk(self, query_vecs, k=20, exclude=None):
            del query_vecs
            ex = list(exclude[0]) if exclude else []
            observed_excludes.append(ex)
            ex_set = set(ex)
            ranked = [12] + [i for i in range(30) if i != 12]
            kept = [pid for pid in ranked if pid not in ex_set][:k]
            return [kept], [[1.0] * len(kept)]

    class _MockBGEEncoder:
        def encode_texts(self, texts, batch_size=1):
            del batch_size
            return np.ones((len(texts), 4), dtype=np.float32)

    pred_bge = _TwoRoundBridgePredictor()
    res_bge = evaluate_regime_b_open_corpus(
        predictor=pred_bge,
        bank_pkg=bank_pkg,
        first_stage_top50=first_stage_top50,
        retriever_name="bge_m3",
        bm25=bm25,
        dense_index=_MockDenseIndex(),
        bge_encoder=_MockBGEEncoder(),
        slice_start=0,
        slice_end=1,
        k_turn1=20,
        k_turn2=20,
        log_every=0,
    )
    assert observed_excludes == [[0, 1, 2, 3]], f"Expected exclude=[keep_t1], got {observed_excludes}"
    rec_bge = res_bge["items"][0]
    assert rec_bge["turn1_chain_hit"] == 0
    assert rec_bge["turn2_pool_ceiling"] == 1
    assert rec_bge["turn2_chain_hit"] == 1
    assert rec_bge["final_chain_hit"] == 1
    assert len(pred_bge.seen_pools[1]) == 20 and len(set(pred_bge.seen_pools[1])) == 20


def test_bench_latency_cli_flags_and_partial_summary_merge(tmp_path: Path) -> None:
    import json
    from scripts.train_eval_stage1 import _load_or_init_summary, build_parser as build_eval_parser

    a1 = build_eval_parser().parse_args(
        ["--model-type", "scry", "--checkpoint-dir", "/tmp/c", "--output-dir", "/tmp/o", "--bench-latency"]
    )
    assert a1.run_latency is True and a1.bench_latency_only is False

    a2 = build_eval_parser().parse_args(
        [
            "--model-type",
            "pairwise_ce",
            "--checkpoint-dir",
            "/tmp/c",
            "--output-dir",
            "/tmp/o",
            "--bench-latency-only",
            "--latency-warmup",
            "5",
            "--latency-n-bench",
            "50",
        ]
    )
    assert a2.bench_latency_only is True and a2.latency_warmup == 5 and a2.latency_n_bench == 50

    s_path = tmp_path / "stage1_eval_summary.json"
    existing = {
        "arm": "scry_seed42",
        "model_type": "scry",
        "checkpoint_dir": "/tmp/c",
        "regime_a_musique_dev": {"n": 2417, "chain_recall_k_gold_pct": 61.6},
        "order_invariance_musique_dev": {"n_items": 300},
        "sufficiency_2wiki_dev": {"auroc": 0.9112, "ece": 0.0632},
    }
    s_path.write_text(json.dumps(existing), encoding="utf-8")

    merged = _load_or_init_summary(s_path, run_all=False, arm="scry_seed42", model_type="scry", checkpoint_dir="/tmp/c")
    merged["regime_b_bm25"] = {"final_chain_pct": 52.0}
    assert merged["regime_a_musique_dev"] == existing["regime_a_musique_dev"]
    assert merged["order_invariance_musique_dev"] == existing["order_invariance_musique_dev"]
    assert merged["sufficiency_2wiki_dev"] == existing["sufficiency_2wiki_dev"]
    assert merged["regime_b_bm25"]["final_chain_pct"] == 52.0

    fresh = _load_or_init_summary(s_path, run_all=True, arm="scry_seed42", model_type="scry", checkpoint_dir="/tmp/c")
    assert "regime_a_musique_dev" not in fresh

    a3 = build_eval_parser().parse_args(
        [
            "--model-type",
            "scry",
            "--checkpoint-dir",
            "/tmp/c",
            "--output-dir",
            "/tmp/o",
            "--bidir-ensemble",
            "--run-calibration-closures",
        ]
    )
    assert a3.bidir_ensemble is True and a3.run_calibration_closures is True


def test_stage1_closure_item3_unclipped_tau_sel_5fold_oof_and_bayes_prior() -> None:
    from scry.data.open_corpus import get_2wiki_cal_slice, get_2wiki_dev_slice, load_2wiki_dev_open_corpus_bank
    from scry.train.calibration import (
        DEFAULT_TAU_SEL_GRID,
        calibrate_tau_sel,
        compute_bayes_prior_probs,
        evaluate_regime_b_operating_points,
        recover_raw_suff_logits,
        run_oof_musique_calibration,
    )

    assert float(DEFAULT_TAU_SEL_GRID[0]) == pytest.approx(0.002, rel=1e-6)
    assert float(DEFAULT_TAU_SEL_GRID[-1]) == pytest.approx(0.95, rel=1e-6)
    assert np.all(np.diff(DEFAULT_TAU_SEL_GRID) > 0)
    sc_list = [[3.0, 2.5, 1.5, -1.0, -2.0] for _ in range(20)]
    pr_list = [[0.8, 0.6, 0.02, 0.003, 0.001] for _ in range(20)]
    gd_list = [[0, 1, 2] for _ in range(20)]
    cal_u = calibrate_tau_sel(sc_list, pr_list, gd_list, min_k=2, max_k=4)
    assert 0.003 <= cal_u["tau_sel"] < 0.02
    assert cal_u["chain_recall"] == pytest.approx(1.0)
    assert cal_u["mean_k"] == pytest.approx(3.0)

    rng = np.random.default_rng(7)
    n_syn = 150
    z_true = rng.normal(0.0, 2.0, size=n_syn)
    y_suff = (rng.uniform(size=n_syn) < (1.0 / (1.0 + np.exp(-z_true)))).astype(int)
    raw_z = 2.5 * z_true - 1.4
    saved_T, saved_b = 2.3, 0.0
    p_saved = 1.0 / (1.0 + np.exp(-(raw_z + saved_b) / saved_T))

    suff_recs = [{"item_id": f"s_{i}", "sufficient": int(y_suff[i]), "p_sufficient": float(p_saved[i])} for i in range(n_syn)]
    recov = recover_raw_suff_logits(suff_recs, saved_temperature=saved_T, saved_bias=saved_b)
    np.testing.assert_allclose(recov, raw_z, atol=1e-4, rtol=1e-4)

    ra_recs = [
        {
            "item_id": f"r_{i}",
            "n_hops": 3,
            "gold_indices": [0, 1, 2],
            "gold_hop_order": [0, 1, 2],
            "scores": [3.0, 2.5, 1.5, -1.0, -2.0],
            "probs": [0.8, 0.6, 0.02, 0.003, 0.001],
            "selected_k_gold": [0, 1, 2],
            "selected_k4": [0, 1, 2, 3],
            "selected_dynamic": [0, 1],
            "chain_hit_k_gold": 1,
            "chain_hit_k4": 1,
            "chain_hit_dynamic": 0,
        }
        for i in range(n_syn)
    ]
    oof = run_oof_musique_calibration(
        regime_a_items=ra_recs,
        suff_items=suff_recs,
        saved_temperature=saved_T,
        saved_bias=saved_b,
        n_folds=5,
        seed=42,
    )
    assert oof["dynamic_k_oof"]["n"] == n_syn
    assert len(oof["dynamic_k_oof"]["fold_tau_sel"]) == 5
    assert all(t < 0.02 for t in oof["dynamic_k_oof"]["fold_tau_sel"])
    assert oof["dynamic_k_oof"]["summary"]["chain_recall_dynamic_pct"] == pytest.approx(100.0)
    assert oof["sufficiency_oof"]["platt_2param"]["ece"] < oof["sufficiency_oof"]["temp_only_1param"]["ece"]
    assert oof["sufficiency_oof"]["platt_2param"]["nll"] < oof["sufficiency_oof"]["temp_only_1param"]["nll"]

    p_b = compute_bayes_prior_probs([0.5, 0.75], pi_live=0.25, pi_cal=0.50)
    np.testing.assert_allclose(p_b, [0.25, 0.50], atol=1e-12)

    regb_recs = [
        {"p_sufficient": 0.10, "turn1_chain_hit": 0, "turn2_chain_hit": 1, "turn1_em_hit": 0, "turn2_em_hit": 1, "turn1_prompt_toks": 400, "turn2_prompt_toks": 500},
        {"p_sufficient": 0.60, "turn1_chain_hit": 0, "turn2_chain_hit": 1, "turn1_em_hit": 0, "turn2_em_hit": 1, "turn1_prompt_toks": 400, "turn2_prompt_toks": 500},
        {"p_sufficient": 0.90, "turn1_chain_hit": 1, "turn2_chain_hit": 1, "turn1_em_hit": 1, "turn2_em_hit": 1, "turn1_prompt_toks": 400, "turn2_prompt_toks": 500},
        {"p_sufficient": 0.95, "turn1_chain_hit": 1, "turn2_chain_hit": 0, "turn1_em_hit": 1, "turn2_em_hit": 0, "turn1_prompt_toks": 400, "turn2_prompt_toks": 500},
    ]
    ops = evaluate_regime_b_operating_points(regb_recs, tau_stop_id=0.50, tau_stop_live=0.70, pi_live=0.25, pi_cal=0.50)
    pts = ops["operating_points"]
    assert pts["id_tau_stop_50_50"]["escalation_rate_pct"] == pytest.approx(25.0)
    assert pts["id_tau_stop_50_50"]["chain_recall_pct"] == pytest.approx(75.0)
    assert pts["bayes_prior_pi025"]["escalation_rate_pct"] == pytest.approx(50.0)
    assert pts["bayes_prior_pi025"]["chain_recall_pct"] == pytest.approx(100.0)
    assert pts["bayes_prior_pi025"]["e2e_em_pct"] == pytest.approx(100.0)
    assert pts["live_2wiki_cal_tau_stop"]["escalation_rate_pct"] == pytest.approx(50.0)
    assert pts["live_2wiki_cal_tau_stop"]["chain_recall_pct"] == pytest.approx(100.0)
    assert pts["always_escalate"]["escalation_rate_pct"] == pytest.approx(100.0)
    assert pts["always_escalate"]["chain_recall_pct"] == pytest.approx(75.0)

    from scry.data.locks import get_dev_1500_ids

    dev_1500 = get_dev_1500_ids()
    cal_ids = set(dev_1500[:500])
    dev_ids = set(dev_1500[500:1500])
    res_ids = get_reserve_half2_ids()
    assert len(cal_ids) == 500 and len(dev_ids) == 1000
    assert not (cal_ids & dev_ids)
    assert not (cal_ids & res_ids)


def test_real_stage1_schedule_zero_overlap_and_constant_k20() -> None:
    from scry.data.locks import assert_no_id_overlap, assert_zero_gold_paragraph_overlap
    from scry.data.pools import load_musique_pools
    from scry.train.schedule import load_stage1_training_schedule

    try:
        msq_dev = load_musique_pools(split="validation", seed=42, target_k=20)
        sched_a = load_stage1_training_schedule(seed=42, mix_hotpot_20k=False, expected_k=20)
        sched_b = load_stage1_training_schedule(seed=42, mix_hotpot_20k=False, expected_k=20)
    except Exception:
        pytest.skip("Local MuSiQue HF dataset cache unavailable in offline CPU environment")
    assert len(sched_a) == len(sched_b) == 23938
    assert_constant_k(sched_a, expected_k=20)
    assert_no_reserve_half2_in_items(sched_a)
    assert_no_id_overlap(
        [it["item_id"] for it in sched_a],
        [it["item_id"] for it in msq_dev],
        label_a="stage1_train_seed42",
        label_b="musique_dev",
    )
    assert_zero_gold_paragraph_overlap(sched_a, msq_dev, context="test_stage1_vs_msq_dev")

    fp_scry = schedule_fingerprint(sched_a, seed=42, epochs=1, batch_size=1)
    fp_ce = schedule_fingerprint(sched_b, seed=42, epochs=1, batch_size=1)
    assert fp_scry == fp_ce
