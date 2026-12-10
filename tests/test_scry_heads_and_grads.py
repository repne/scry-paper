from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from scry.models.decoders import decode_glr_spans_per_candidate, extract_adasparse_kept
from scry.models.heads import compute_multi_positive_set_loss, pool_candidates_top_m
from scry.models.scry_model import ScryConfig, ScryModel
from scry.models.tokens import (
    SENTINEL_ID_LIST,
    collate_packed_pools,
    validate_sentinel_ids,
)
from scry.train.calibration import (
    calibrate_tau_sel,
    calibrate_tau_stop,
    compute_auroc,
    compute_ece,
    fit_temperature_scaling,
)
from tests.conftest import MockOffsetTokenizer, make_synthetic_k20_pool, make_tiny_qwen35_lm


def _build_tiny_scry(
    num_layers: int = 24,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    order_mode: str = "standard",
    ablation_1a: bool = False,
) -> ScryModel:
    vocab_size = 256
    lm = make_tiny_qwen35_lm(
        num_hidden_layers=num_layers,
        full_attn_every=4,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=16,
        vocab_size=vocab_size,
        attn_implementation="eager",
    )
    tok = MockOffsetTokenizer(vocab_size=vocab_size)
    cfg = ScryConfig(
        model_id="tiny-qwen35",
        order_mode=order_mode,
        ablation_1a_layer_staged=ablation_1a,
        attn_implementation="eager",
        sentinel_ids=(252, 253, 254, 255),
    )
    return ScryModel(lm, tok, cfg, init_sentinels=True)


def test_real_qwen35_sentinel_zero_resize_and_no_collision() -> None:
    from transformers import AutoConfig, AutoTokenizer
    from scry.config import resolve_model_id

    for model_tag, expected_full_layers, expected_hq in [
        ("qwen35_0.8b", [3, 7, 11, 15, 19, 23], 8),
        ("qwen35_4b", [3, 7, 11, 15, 19, 23, 27, 31], 16),
    ]:
        model_id = resolve_model_id(model_tag)
        try:
            cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
            tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        except Exception:
            pytest.skip(f"Local HF snapshot for {model_id} not cached in this environment")
        tc = getattr(cfg, "text_config", cfg)
        assert int(tc.vocab_size) == 248320
        full_idxs = [i for i, lt in enumerate(tc.layer_types) if lt == "full_attention"]
        assert full_idxs == expected_full_layers
        assert int(tc.num_attention_heads) == expected_hq
        ids = validate_sentinel_ids(int(tc.vocab_size), tokenizer=tok, sentinel_ids=SENTINEL_ID_LIST)
        assert ids == (248300, 248301, 248302, 248303)
        for tid in ids:
            assert 248058 <= tid <= 248319
            assert tid not in tok.added_tokens_decoder


def test_config_driven_08b_and_4b_head_counts_and_no_grad_ckpt() -> None:
    m08 = _build_tiny_scry(num_layers=24, num_heads=8, num_kv_heads=2)
    assert m08.collector.full_layer_indices == [3, 7, 11, 15, 19, 23]
    assert m08.collector.total_heads == 48
    assert m08.heads.w.shape == (48,)
    assert m08.backbone.gradient_checkpointing is False
    assert m08.lm.get_input_embeddings().weight.shape[0] == 256

    m4 = _build_tiny_scry(num_layers=32, num_heads=16, num_kv_heads=4)
    assert m4.collector.full_layer_indices == [3, 7, 11, 15, 19, 23, 27, 31]
    assert m4.collector.total_heads == 128
    assert m4.heads.w.shape == (128,)
    assert m4.backbone.gradient_checkpointing is False


@pytest.mark.parametrize("active_head", ["head1", "head2", "head3", "joint"])
def test_nonzero_gradients_into_s_t_and_all_24_backbone_layers(active_head: str) -> None:
    model = _build_tiny_scry(num_layers=24, num_heads=8, num_kv_heads=2)
    model.train()

    items = [
        make_synthetic_k20_pool("g_full", dropout_mode="full", k=20, n_hops=2),
        make_synthetic_k20_pool("g_drop1", dropout_mode="drop_1_hop", k=20, n_hops=2),
    ]
    packed = [model.packer.pack_training_item(it, permute=False) for it in items]
    batch = collate_packed_pools(packed, pad_token_id=model.pad_token_id)
    assert bool(batch["has_bridge_span"].all())

    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        cand_token_mask=batch["cand_token_mask"],
        tail_positions=batch["tail_positions"],
        cand_spans=batch["cand_spans"],
        cand_valid_mask=batch["cand_valid_mask"],
        gold_mask=batch["gold_mask"],
        gold_hop_orders=batch["gold_hop_orders"],
        sufficient=batch["sufficient"],
        bridge_token_labels=batch["bridge_token_labels"],
        has_bridge_span=batch["has_bridge_span"],
    )
    out["s_t"].retain_grad()

    loss_map = {
        "head1": out["loss_head1"],
        "head2": out["loss_head2"],
        "head3": out["loss_head3"],
        "joint": out["loss"],
    }
    loss = loss_map[active_head]
    assert torch.isfinite(loss)
    loss.backward()

    assert out["s_t"].grad is not None
    assert float(out["s_t"].grad.abs().sum().item()) > 0.0
    assert model.heads.w.grad is not None
    assert float(model.heads.w.grad.abs().sum().item()) > 0.0

    emb_grad = model.lm.get_input_embeddings().weight.grad
    assert emb_grad is not None and float(emb_grad.abs().sum().item()) > 0.0
    for layer_idx, layer in enumerate(model.backbone.layers):
        layer_gnorm = sum(
            float(p.grad.abs().sum().item()) for p in layer.parameters() if p.grad is not None
        )
        assert layer_gnorm > 0.0, f"Zero gradient at layer {layer_idx} for {active_head}"


def test_multi_positive_listnet_has_zero_inter_gold_suppression() -> None:
    scores_a = torch.tensor([[10.0, 1.0, 0.5, -0.5, 0.0]], requires_grad=True)
    scores_b = torch.tensor([[2.0, 1.0, 0.5, -0.5, 0.0]], requires_grad=True)
    gold = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0]])
    valid = torch.ones((1, 5), dtype=torch.bool)

    _, l_list_a, _ = compute_multi_positive_set_loss(scores_a, gold, valid, margin_weight=0.0)
    _, l_list_b, _ = compute_multi_positive_set_loss(scores_b, gold, valid, margin_weight=0.0)
    l_list_a.backward()
    l_list_b.backward()

    assert abs(float(scores_a.grad[0, 1]) - float(scores_b.grad[0, 1])) < 1e-6
    assert float(scores_a.grad[0, 0]) < 0.0
    assert float(scores_a.grad[0, 1]) < 0.0
    assert (scores_a.grad[0, 2:] > 0.0).all()


def test_top_m_pooling_handles_short_and_empty_candidates() -> None:
    s_t = torch.arange(20, dtype=torch.float32).unsqueeze(0)
    spans = [[(0, 1), (1, 4), (4, 12), (12, 20), (20, 20)]]
    pooled = pool_candidates_top_m(s_t, spans, top_m=8, tau=1.0)
    assert pooled.shape == (1, 5)
    assert torch.isfinite(pooled).all()
    assert float(pooled[0, 4]) == -1e4
    assert float(pooled[0, 3]) > float(pooled[0, 2]) > float(pooled[0, 1]) > float(pooled[0, 0])


@pytest.mark.parametrize("order_mode", ["standard", "query_prefix_repeat", "block_diag_flex"])
def test_order_modes_and_ablation_1a_forward_backward(order_mode: str) -> None:
    model = _build_tiny_scry(
        num_layers=12, num_heads=8, num_kv_heads=2, order_mode=order_mode, ablation_1a=True
    )
    model.train()
    item = make_synthetic_k20_pool("ord_0", dropout_mode="full", k=20, n_hops=3)
    packed = model.packer.pack_training_item(item, permute=False)
    batch = collate_packed_pools([packed], pad_token_id=model.pad_token_id)

    if order_mode == "query_prefix_repeat":
        first_cand_start = packed.cand_token_spans[0][0]
        assert first_cand_start > 0
        assert not bool(batch["cand_token_mask"][0, :first_cand_start].any())

    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        cand_token_mask=batch["cand_token_mask"],
        tail_positions=batch["tail_positions"],
        cand_spans=batch["cand_spans"],
        cand_valid_mask=batch["cand_valid_mask"],
        token_to_cand=batch["token_to_cand"],
        query_starts=batch["query_starts"],
        gold_mask=batch["gold_mask"],
        gold_hop_orders=batch["gold_hop_orders"],
        sufficient=batch["sufficient"],
        bridge_token_labels=batch["bridge_token_labels"],
        has_bridge_span=batch["has_bridge_span"],
        order_mode=order_mode,
    )
    assert torch.isfinite(out["loss"])
    assert float(out["loss_ablation_1a"].item()) > 0.0
    out["loss"].backward()
    for sw in model.heads.stage_w:
        assert sw.grad is not None and float(sw.grad.abs().sum().item()) > 0.0


def test_predict_pool_adasparse_glr_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = _build_tiny_scry(num_layers=8, num_heads=8, num_kv_heads=2)
    item = make_synthetic_k20_pool("pred_0", dropout_mode="full", k=20, n_hops=2)
    cands = [c["formatted"] for c in item["candidates"]]

    pred = model.predict_pool(item["question"], cands, use_compiled=False)
    assert len(pred["scores"]) == 20
    assert len(pred["probs"]) == 20
    assert all(0.0 <= p <= 1.0 for p in pred["probs"])
    assert 2 <= len(pred["selected_dynamic"]) <= 4
    assert 0.0 <= pred["p_sufficient"] <= 1.0
    assert isinstance(pred["stop_search"], bool)
    assert isinstance(pred["bridge_terms"], list) and len(pred["bridge_terms"]) <= 8
    if pred["bridge_terms"]:
        assert abs(sum(wt for _, wt in pred["bridge_terms"]) - 1.0) < 1e-5
    assert isinstance(pred["spans"], list) and len(pred["spans"]) >= 1
    assert pred["latency_ms"] >= 0.0

    p_texts = ["Doc0: The founder moved to Zorblax rapidly."]
    cs_list = [[(0, 5), (6, 9), (10, 17), (18, 23), (24, 26), (27, 34), (35, 43)]]
    attn_list = [np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.94, 0.01], dtype=np.float32)]
    kept, _, _ = extract_adasparse_kept("Where did the founder move?", p_texts, cs_list, attn_list, bm25=None)
    assert kept and kept[0][0] == "zorblax"
    assert all(w != "founder" for w, _ in kept)
    spans = decode_glr_spans_per_candidate(p_texts, cs_list, attn_list, cand_indices=[0])
    assert spans and "Zorblax" in spans[0]["text"]

    model.heads.suff_temperature.fill_(1.73)
    model.heads.tau_stop.fill_(0.62)
    model.heads.tau_sel.fill_(0.41)
    pred_cal = model.predict_pool(item["question"], cands, use_compiled=False)
    ckpt_dir = model.save_checkpoint(tmp_path / "scry_ckpt")

    from transformers import AutoModelForCausalLM

    lm_reloaded = AutoModelForCausalLM.from_pretrained(str(ckpt_dir / "backbone"), local_files_only=True)
    reloaded = ScryModel(lm_reloaded, model.tokenizer, model.config, init_sentinels=False)
    reloaded.heads.load_state_dict(torch.load(ckpt_dir / "scry_heads.pt", map_location="cpu", weights_only=True))
    pred2 = reloaded.predict_pool(item["question"], cands, use_compiled=False)
    np.testing.assert_allclose(pred_cal["scores"], pred2["scores"], atol=1e-5, rtol=1e-5)
    assert abs(pred_cal["p_sufficient"] - pred2["p_sufficient"]) < 1e-6
    assert abs(float(reloaded.heads.suff_temperature.item()) - 1.73) < 1e-6


def test_id_calibration_temperature_scaling_and_thresholds() -> None:
    rng = np.random.default_rng(42)
    z_true = rng.normal(0.0, 2.0, size=400)
    p_true = 1.0 / (1.0 + np.exp(-z_true))
    labels = (rng.uniform(size=400) < p_true).astype(np.int64)
    overconf_shifted = 3.0 * z_true - 1.5
    cal = fit_temperature_scaling(overconf_shifted, labels, fit_bias=True)
    assert cal["auroc"] > 0.80
    assert cal["temperature"] > 1.8
    assert cal["bias"] > 0.5
    assert cal["nll_after"] < cal["temp_only_nll_after"] < cal["nll_before"]
    assert cal["ece_after"] < cal["temp_only_ece_after"]

    cal_t_only = fit_temperature_scaling(overconf_shifted, labels, fit_bias=False)
    assert cal_t_only["bias"] == 0.0 and cal_t_only["bias_post"] == 0.0
    assert abs(cal_t_only["temperature"] - cal["temp_only_temperature"]) < 1e-6

    probs = 1.0 / (1.0 + np.exp(-(overconf_shifted + cal["bias"]) / cal["temperature"]))
    assert 0.0 <= compute_ece(labels, probs) <= 1.0
    assert abs(compute_auroc(labels, probs) - cal["auroc"]) < 1e-6
    stop = calibrate_tau_stop(probs, labels)
    assert 0.05 <= stop["tau_stop"] <= 0.95 and stop["balanced_acc"] > 0.72

    sel = calibrate_tau_sel(
        scores_list=[[3.0, 2.5, 0.1, -1.0, -2.0]],
        probs_list=[[0.9, 0.8, 0.2, 0.1, 0.05]],
        gold_indices_list=[[0, 1]],
    )
    assert sel["chain_recall"] == 1.0
    assert sel["mean_k"] == 2.0

    from scry.train.calibration import calibrate_scry_on_id_dev

    with torch.inference_mode():
        cal_inf = fit_temperature_scaling(overconf_shifted, labels)
    assert abs(cal_inf["temperature"] - cal["temperature"]) < 1e-6
    assert abs(cal_inf["bias"] - cal["bias"]) < 1e-6

    tiny_model = _build_tiny_scry(num_layers=4, num_heads=8, num_kv_heads=2)
    dev_items = [make_synthetic_k20_pool("cal_dev_0", dropout_mode="full", k=20)]
    suff_items = [
        make_synthetic_k20_pool("cal_sf_0", dropout_mode="full", k=20),
        make_synthetic_k20_pool("cal_sf_1", dropout_mode="drop_1_hop", k=20),
    ]
    cal_full = calibrate_scry_on_id_dev(tiny_model, dev_items, suff_dev_items=suff_items)
    assert "temperature" in cal_full["suff_temperature_calibration"]
    assert "bias" in cal_full["suff_temperature_calibration"]
    assert float(tiny_model.heads.suff_temperature.item()) > 0.0
    assert abs(float(tiny_model.heads.suff_bias.item()) - float(cal_full["suff_temperature_calibration"]["bias"])) < 1e-6


def test_legacy_stage1_t_only_checkpoint_loads_with_zero_suff_bias(tmp_path: Path) -> None:
    model = _build_tiny_scry(num_layers=4, num_heads=8, num_kv_heads=2)
    model.heads.suff_temperature.fill_(2.3658)
    model.heads.suff_bias.fill_(0.0)
    model.heads.tau_stop.fill_(0.399)
    item = make_synthetic_k20_pool("legacy_0", dropout_mode="full", k=20)
    cands = [c["formatted"] for c in item["candidates"]]
    pred_orig = model.predict_pool(item["question"], cands, use_compiled=False)

    ckpt_dir = model.save_checkpoint(tmp_path / "legacy_ckpt")
    heads_sd = torch.load(ckpt_dir / "scry_heads.pt", map_location="cpu", weights_only=True)
    heads_sd.pop("suff_bias", None)
    assert "suff_bias" not in heads_sd
    torch.save(heads_sd, ckpt_dir / "scry_heads.pt")

    from transformers import AutoModelForCausalLM

    loaded_sd = torch.load(ckpt_dir / "scry_heads.pt", map_location="cpu", weights_only=True)
    loaded_sd.setdefault("suff_bias", torch.tensor(0.0, dtype=torch.float32))
    lm_re = AutoModelForCausalLM.from_pretrained(str(ckpt_dir / "backbone"), local_files_only=True)
    reloaded = ScryModel(lm_re, model.tokenizer, model.config, init_sentinels=False)
    reloaded.heads.load_state_dict(loaded_sd)
    assert float(reloaded.heads.suff_bias.item()) == 0.0
    pred_re = reloaded.predict_pool(item["question"], cands, use_compiled=False)
    assert abs(pred_orig["p_sufficient"] - pred_re["p_sufficient"]) < 1e-6
    reloaded.heads.suff_bias.fill_(1.2)
    pred_shifted = reloaded.predict_pool(item["question"], cands, use_compiled=False)
    expected_p = float(torch.sigmoid(torch.tensor((pred_re["suff_logit"] + 1.2) / 2.3658)).item())
    assert abs(pred_shifted["p_sufficient"] - expected_p) < 1e-6


def test_compiled_core_zero_dynamo_graph_breaks_and_head3_adasparse_isolation() -> None:
    for mode in ("standard", "block_diag_flex"):
        model = _build_tiny_scry(num_layers=4, num_heads=8, num_kv_heads=2, order_mode=mode)
        model.eval()
        item = make_synthetic_k20_pool("dyn_0", dropout_mode="full", k=20)
        pk = model.packer.pack_inference(item["question"], [c["formatted"] for c in item["candidates"]])
        b = collate_packed_pools([pk], pad_token_id=model.pad_token_id)

        if mode == "block_diag_flex":
            def _fn(ids, am, tp, cm, t2c, qst):
                r, h, _ = model._run_backbone_core(
                    ids, am, tp, cm, token_to_cand=t2c, query_starts=qst, order_mode=mode, pass_mask_directly=True
                )
                return r, h

            exp = torch._dynamo.explain(_fn)(
                b["input_ids"], b["attention_mask"], b["tail_positions"], b["cand_token_mask"], b["token_to_cand"], b["query_starts"]
            )
        else:
            def _fn(ids, am, tp, cm):
                r, h, _ = model._run_backbone_core(
                    ids, am, tp, cm, order_mode=mode, pass_mask_directly=True
                )
                return r, h

            exp = torch._dynamo.explain(_fn)(
                b["input_ids"], b["attention_mask"], b["tail_positions"], b["cand_token_mask"]
            )
        assert exp.graph_count == 1 and exp.graph_break_count == 0, f"Unexpected Dynamo break for {mode}: {exp.break_reasons}"

    model = _build_tiny_scry(num_layers=4, num_heads=8, num_kv_heads=2)
    model.eval()
    item = make_synthetic_k20_pool("ada_iso", dropout_mode="full", k=20)
    cands = [c["formatted"] for c in item["candidates"]]
    pred_base = model.predict_pool(item["question"], cands, use_compiled=False)
    sel_set = set(pred_base["selected_dynamic"])
    cands_polluted = [
        txt if idx in sel_set else f"Doc{idx}: rejectwordxyz rejectwordxyz rejectwordxyz {idx}"
        for idx, txt in enumerate(cands)
    ]
    pred_polluted = model.predict_pool(item["question"], cands_polluted, use_compiled=False)
    if set(pred_polluted["selected_dynamic"]) == sel_set:
        assert all(w != "rejectwordxyz" for w, _ in pred_polluted["bridge_terms"])

    with torch.no_grad():
        model.heads.span_log_scale.fill_(3.0)
    pred_sharp = model.predict_pool(item["question"], cands, use_compiled=False)
    assert pred_sharp["bridge_terms"] != pred_base["bridge_terms"]


@pytest.mark.parametrize("order_mode", ["standard", "query_prefix_repeat"])
def test_bidir_ensemble_bs2_exact_reversal_symmetry_and_zero_dynamo_breaks(order_mode: str) -> None:
    model = _build_tiny_scry(num_layers=4, num_heads=8, num_kv_heads=2, order_mode=order_mode)
    model.eval()
    model.heads.suff_temperature.fill_(2.15)
    model.heads.suff_bias.fill_(0.45)

    item = make_synthetic_k20_pool("bidir_0", dropout_mode="full", k=20, n_hops=2)
    cands_fwd = [c["formatted"] for c in item["candidates"]]
    cands_rev = list(reversed(cands_fwd))

    p_fwd = model.predict_pool(item["question"], cands_fwd, use_compiled=False, bidir_ensemble=True)
    p_rev = model.predict_pool(item["question"], cands_rev, use_compiled=False, bidir_ensemble=True)

    np.testing.assert_allclose(p_fwd["scores"], list(reversed(p_rev["scores"])), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(p_fwd["probs"], list(reversed(p_rev["probs"])), atol=1e-5, rtol=1e-5)
    assert abs(p_fwd["suff_logit"] - p_rev["suff_logit"]) < 1e-5
    assert abs(p_fwd["p_sufficient"] - p_rev["p_sufficient"]) < 1e-5
    assert 2 <= len(p_fwd["selected_dynamic"]) <= 4
    mapped_rev_sel = sorted(len(cands_fwd) - 1 - i for i in p_rev["selected_dynamic"])
    assert sorted(p_fwd["selected_dynamic"]) == mapped_rev_sel

    pk_fwd = model.packer.pack_inference(item["question"], cands_fwd, perm=list(range(20)))
    pk_rev = model.packer.pack_inference(item["question"], cands_fwd, perm=list(range(19, -1, -1)))
    b2 = collate_packed_pools([pk_fwd, pk_rev], pad_token_id=model.pad_token_id)
    assert b2["input_ids"].shape[0] == 2

    def _core_bs2(ids, am, tp, cm):
        r, h, _ = model._run_backbone_core(
            ids, am, tp, cm, order_mode=order_mode, pass_mask_directly=True
        )
        return r, h

    exp = torch._dynamo.explain(_core_bs2)(
        b2["input_ids"], b2["attention_mask"], b2["tail_positions"], b2["cand_token_mask"]
    )
    assert exp.graph_count == 1 and exp.graph_break_count == 0, f"bs=2 Dynamo breaks: {exp.break_reasons}"

    model.compile_for_inference(mode="default", batch_sizes=(1, 2))
    assert int(torch._dynamo.config.cache_size_limit) >= 64
    assert int(torch._dynamo.config.accumulated_cache_size_limit) >= 256
    assert 1 in model._compiled_cores and 2 in model._compiled_cores
    assert model._compiled_cores[1] is not model._compiled_cores[2]
    model.disable_compiled_inference()
    assert len(model._compiled_cores) == 0


def test_pairwise_ce_compiled_core_zero_dynamo_breaks_and_bucket_select() -> None:
    from scry.models.pairwise_ce import PairwiseCEConfig, PairwiseCEModel

    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, hidden_size=32, intermediate_size=64, attn_implementation="sdpa")
    ce = PairwiseCEModel(
        lm, tok, PairwiseCEConfig(model_id="tiny-ce", attn_implementation="sdpa", sentinel_ids=(252, 253, 254, 255))
    )
    ce.eval()
    assert ce._select_bucket_len(100) == 128
    assert ce._select_bucket_len(260) == 384

    item = make_synthetic_k20_pool("ce_comp", dropout_mode="full", k=20)
    ids, am, lp = ce.pack_pairs(item["question"], [c["formatted"] for c in item["candidates"]])
    exp = torch._dynamo.explain(ce._score_chunk_core)(ids, am, lp)
    assert exp.graph_count == 1 and exp.graph_break_count == 0, f"PairwiseCE Dynamo breaks: {exp.break_reasons}"

    ce.compile_for_inference(mode="default")
    assert ce._compiled_core is not None
    assert int(torch._dynamo.config.cache_size_limit) >= 64
    ce.disable_compiled_inference()
    assert ce._compiled_core is None


def test_warmup_compiled_buckets_eager_prewarm_gc_restore_and_mode_fallback() -> None:
    import gc
    from scripts.train_eval_stage1 import benchmark_solo_latency

    model = _build_tiny_scry(num_layers=4, num_heads=8, num_kv_heads=2, order_mode="query_prefix_repeat")
    model.eval()

    events = []
    orig_core = model._run_backbone_core

    def _spy_core(*args, **kwargs):
        events.append(("eager", int(args[0].shape[1]), gc.isenabled()))
        return orig_core(*args, **kwargs)

    def _failing_compiled(*args):
        events.append(("compiled_fail", int(args[0].shape[1]), gc.isenabled()))
        raise RuntimeError("CUDA error: operation not permitted when stream is capturing")

    model._run_backbone_core = _spy_core  # type: ignore[method-assign]
    model._compiled_cores[1] = _failing_compiled

    gc_before = gc.isenabled()
    gc.enable()
    with pytest.raises(RuntimeError, match="stream is capturing"):
        model.warmup_compiled_buckets([32], batch_size=1, n_iters=2)
    assert events == [("eager", 32, True), ("compiled_fail", 32, False)]
    assert gc.isenabled() is True
    if not gc_before:
        gc.disable()

    model._run_backbone_core = orig_core  # type: ignore[method-assign]
    model.disable_compiled_inference()

    orig_compile = model.compile_for_inference

    def _fake_compile(mode: str = "reduce-overhead", buckets=(512, 1024), batch_sizes=(1,)):
        if mode == "reduce-overhead":
            model._compile_buckets = tuple(sorted(int(b) for b in buckets))
            model._compile_mode = mode
            model._compiled_cores = {int(b): _failing_compiled for b in batch_sizes}
            return model
        model._compile_buckets = tuple(sorted(int(b) for b in buckets))
        model._compile_mode = mode

        def _ok_compiled(ids, am, tp, cm):
            r, h, _ = orig_core(
                ids, am, tp, cm, order_mode=model.config.order_mode, pass_mask_directly=True
            )
            return r, h

        model._compiled_cores = {int(b): _ok_compiled for b in batch_sizes}
        return model

    model.compile_for_inference = _fake_compile  # type: ignore[method-assign]
    item = make_synthetic_k20_pool("lat_fb", dropout_mode="full", k=20)
    res = benchmark_solo_latency(
        model,
        [item],
        n_warmup=1,
        n_bench=2,
        compile_mode="reduce-overhead",
        _force_compile=True,
    )
    assert res["compile_mode_used"] == "default"
    assert len(res["compiled_raw_ms"]) == 2
    assert res["compiled"]["med_ms"] >= 0.0
    if hasattr(torch, "AcceleratorError"):
        assert issubclass(torch.AcceleratorError, RuntimeError)
    model.compile_for_inference = orig_compile  # type: ignore[method-assign]
