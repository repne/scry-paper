from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import torch.nn as nn

from scry.data.code_locks import (
    EXPECTED_SWE_SEALED_COUNT,
    EXPECTED_SWE_SEALED_SHA256,
    SWESealedLockError,
    assert_no_swe_sealed,
    get_swe_sealed_ids,
)
from scry.eval.answerer import (
    _PROMPT_MEMO,
    batched_greedy_decode,
    clear_prompt_memo,
    evaluate_answerer_on_selections,
)
from scry.eval.harness import evaluate_regime_a
from scry.models.scry_model import ScryConfig, ScryModel
from scry.sdk import (
    DEFAULT_INT4_GROUP_SIZE,
    DEFAULT_QUANT_PRESET,
    PackedInt4Embedding,
    PackedInt4Linear,
    PackedInt8Linear,
    ScryRouter,
    classify_linear_precision,
    compute_module_storage_bytes,
    dequantize_int4_asym,
    quantize_scry_model_int4,
    quantize_tensor_gptq_int4_asym,
    quantize_tensor_int4_asym,
)
from scripts.train_export_int4 import (
    DEFAULT_LOCKED_STAGE2_CKPT,
    EXPECTED_FROZEN_THRESHOLDS,
    sha256_file,
    verify_locked_stage2_checkpoint,
)
from tests.conftest import MockOffsetTokenizer, make_synthetic_k20_pool, make_tiny_qwen35_lm


def test_packed_int4_quantization_compression_fidelity_and_exact_sentinels() -> None:
    torch.manual_seed(42)
    lin = nn.Linear(1024, 1024, bias=False).to(dtype=torch.bfloat16)
    bf16_bytes = lin.weight.numel() * lin.weight.element_size()
    q_lin = PackedInt4Linear.from_linear(lin, group_size=DEFAULT_INT4_GROUP_SIZE)
    q_stats = compute_module_storage_bytes(q_lin)

    assert q_lin.qweight.dtype == torch.uint8
    assert q_lin.scales.dtype == torch.bfloat16
    assert q_lin.zeros.dtype == torch.bfloat16
    assert q_stats["total_bytes"] < bf16_bytes
    compression = bf16_bytes / q_stats["total_bytes"]
    assert compression == pytest.approx(3.2, abs=0.05), f"Unexpected INT4 compression ratio {compression:.3f}x"

    w_ref = lin.weight.detach().float()
    w_deq = q_lin.dequantize_weight(dtype=torch.bfloat16).float()
    cos_sim = float(torch.nn.functional.cosine_similarity(w_ref.flatten(), w_deq.flatten(), dim=0).item())
    assert cos_sim > 0.995, f"INT4 weight cosine similarity too low: {cos_sim:.5f}"

    x = torch.randn(2, 16, 1024, dtype=torch.bfloat16)
    y_ref = lin(x).float()
    y_q = q_lin(x).float()
    y_cos = float(torch.nn.functional.cosine_similarity(y_ref.flatten(), y_q.flatten(), dim=0).item())
    assert y_cos > 0.994, f"INT4 linear output cosine similarity too low: {y_cos:.5f}"

    emb = nn.Embedding(512, 128).to(dtype=torch.bfloat16)
    sentinel_ids = (508, 509, 510, 511)
    q_emb = PackedInt4Embedding.from_embedding(emb, group_size=32, sentinel_ids=sentinel_ids)
    emb_bytes = emb.weight.numel() * emb.weight.element_size()
    q_emb_stats = compute_module_storage_bytes(q_emb)
    assert emb_bytes / q_emb_stats["total_bytes"] > 2.9

    test_ids = torch.tensor([[1, 42, 199, 508, 509, 510, 511]], dtype=torch.long)
    e_ref = emb(test_ids)
    e_q = q_emb(test_ids)
    assert torch.equal(e_ref[0, 3:], e_q[0, 3:]), "Sentinel embeddings must suffer ZERO quantization error"
    ns_cos = float(
        torch.nn.functional.cosine_similarity(e_ref[0, :3].float().flatten(), e_q[0, :3].float().flatten(), dim=0).item()
    )
    assert ns_cos > 0.995

    qw, sc, zr, eff_g = quantize_tensor_int4_asym(w_ref, group_size=32)
    assert eff_g == 32
    w_rt = dequantize_int4_asym(qw, sc, zr, out_dtype=torch.bfloat16)
    assert w_rt.shape == w_ref.shape and w_rt.dtype == torch.bfloat16


def test_scry_router_sdk_bf16_and_int4_dual_modes_operating_points_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(123)
    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(
        num_hidden_layers=4,
        full_attn_every=4,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        attn_implementation="sdpa",
    )
    orig_inv_freq = lm.model.rotary_emb.inv_freq.detach().clone()
    lm = lm.to(dtype=torch.bfloat16)
    lm.model.rotary_emb.register_buffer("inv_freq", orig_inv_freq, persistent=False)
    lm.model.rotary_emb.register_buffer("original_inv_freq", orig_inv_freq.clone(), persistent=False)
    cfg = ScryConfig(
        model_id="tiny-sdk",
        order_mode="query_prefix_repeat",
        attn_implementation="sdpa",
        max_cand_tokens=256,
        max_query_tokens=512,
        sentinel_ids=(252, 253, 254, 255),
    )
    model = ScryModel(lm, tok, cfg, init_sentinels=True)
    with torch.no_grad():
        model.heads.tau_sel.fill_(0.002)
        model.heads.tau_stop.fill_(0.408163)
        model.heads.suff_temperature.fill_(2.682589)
        model.heads.suff_bias.fill_(1.723857)

    router_bf16 = ScryRouter.from_model(model, quantization="none", mode="fast")
    bf16_mem = router_bf16.memory_footprint_mb()
    assert router_bf16.quantization == "none"
    assert router_bf16.mode == "fast"

    item = make_synthetic_k20_pool("sdk_item_0", dropout_mode="full", k=20, n_hops=2)
    cands_fwd = [c["formatted"] for c in item["candidates"]]
    cands_rev = list(reversed(cands_fwd))

    r_id = router_bf16.route(item["question"], cands_fwd, operating_point="id_tau_stop")
    r_bayes = router_bf16.route(item["question"], cands_fwd, operating_point="bayes_prior_pi025")
    r_always = router_bf16.route(item["question"], cands_fwd, operating_point="always_escalate")

    for r in (r_id, r_bayes, r_always):
        assert len(r["scores"]) == 20 and len(r["probs"]) == 20
        assert 2 <= len(r["selected_indices"]) <= 4
        assert r["selected_indices"] == r["selected_dynamic"]
        assert len(r["selected_texts"]) == len(r["selected_indices"])
        assert isinstance(r["bridge_terms"], list)
        assert isinstance(r["spans"], list)
        assert r["latency_ms"] >= 0.0
        assert r["mode"] == "fast" and r["quantization"] == "none"

    assert r_always["stop_search"] is False and r_always["sufficient"] is False
    if 0.01 < r_id["p_sufficient"] < 0.99:
        assert r_bayes["p_sufficient_operating"] < r_id["p_sufficient_operating"]

    r_bi_fwd = router_bf16.route(item["question"], cands_fwd, mode="order_invariant")
    r_bi_rev = router_bf16.route(item["question"], cands_rev, mode="order_invariant")
    assert r_bi_fwd["mode"] == "order_invariant"
    np.testing.assert_allclose(r_bi_fwd["scores"], list(reversed(r_bi_rev["scores"])), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(r_bi_fwd["probs"], list(reversed(r_bi_rev["probs"])), atol=1e-5, rtol=1e-5)
    assert abs(r_bi_fwd["p_sufficient"] - r_bi_rev["p_sufficient"]) < 1e-5

    int4_dir = tmp_path / "scry_sdk_int4"
    router_bf16.export_int4(int4_dir, group_size=32, extra_manifest={"test": True})
    assert (int4_dir / "quantized_backbone.safetensors").is_file()
    assert (int4_dir / "quant_config.json").is_file()
    assert (int4_dir / "sdk_manifest.json").is_file()
    assert not (int4_dir / "backbone" / "model.safetensors").exists()

    with pytest.raises(ValueError, match="packed INT4 SDK export"):
        ScryRouter.from_pretrained(int4_dir, quantization="none", tokenizer=tok)

    router_int4 = ScryRouter.from_pretrained(int4_dir, quantization="int4", mode="fast", tokenizer=tok)
    int4_mem = router_int4.memory_footprint_mb()
    assert int4_mem["total_bytes"] < bf16_mem["total_bytes"], (
        f"INT4 ({int4_mem['total_mb']} MB) must be smaller than BF16 ({bf16_mem['total_mb']} MB)"
    )
    assert router_int4.quantization == "int4"
    assert router_int4.tau_sel == pytest.approx(0.002, abs=1e-6)
    assert router_int4.tau_stop == pytest.approx(0.408163, abs=1e-5)

    r_q4_fast = router_int4.route(item["question"], cands_fwd, mode="fast")
    assert len(r_q4_fast["scores"]) == 20
    assert all(np.isfinite(r_q4_fast["scores"]))
    assert r_q4_fast["quantization"] == "int4"
    bf_arr = np.asarray(r_id["scores"], dtype=np.float64)
    q4_arr = np.asarray(r_q4_fast["scores"], dtype=np.float64)
    mae = float(np.mean(np.abs(bf_arr - q4_arr)))
    assert mae < 0.25, f"Unexpectedly large BF16 vs INT4 score MAE: {mae:.4f}"

    r_q4_fwd = router_int4.route(item["question"], cands_fwd, mode="order_invariant")
    r_q4_rev = router_int4.route(item["question"], cands_rev, mode="order_invariant")
    np.testing.assert_allclose(r_q4_fwd["scores"], list(reversed(r_q4_rev["scores"])), atol=1e-5, rtol=1e-5)
    assert abs(r_q4_fwd["p_sufficient"] - r_q4_rev["p_sufficient"]) < 1e-5

    reg_a = evaluate_regime_a(
        predictor=router_int4,
        items=[item],
        save_path=tmp_path / "int4_reg_a.json",
        tau_sel=router_int4.tau_sel,
    )
    assert reg_a["summary"]["n"] == 1
    assert len(reg_a["items"]) == 1


def test_train_export_int4_locked_sha256_and_threshold_tamper_rejection(tmp_path: Path) -> None:
    ckpt = tmp_path / "mock_locked"
    (ckpt / "backbone").mkdir(parents=True)
    bb_file = ckpt / "backbone" / "model.safetensors"
    bb_file.write_bytes(b"mock-safetensors-payload-v1")

    heads_file = ckpt / "scry_heads.pt"
    torch.save(
        {
            "tau_sel": torch.tensor(EXPECTED_FROZEN_THRESHOLDS["tau_sel"]),
            "tau_stop": torch.tensor(EXPECTED_FROZEN_THRESHOLDS["tau_stop"]),
            "suff_temperature": torch.tensor(EXPECTED_FROZEN_THRESHOLDS["suff_temperature"]),
            "suff_bias": torch.tensor(EXPECTED_FROZEN_THRESHOLDS["suff_bias"]),
        },
        heads_file,
    )
    cal_payload = {
        "tau_sel_calibration": {"tau_sel": EXPECTED_FROZEN_THRESHOLDS["tau_sel"]},
        "tau_stop_calibration": {"tau_stop": EXPECTED_FROZEN_THRESHOLDS["tau_stop"]},
        "suff_temperature_calibration": {
            "temperature": EXPECTED_FROZEN_THRESHOLDS["suff_temperature"],
            "bias": EXPECTED_FROZEN_THRESHOLDS["suff_bias"],
        },
        "bayes_prior_pi025_tau_stop_equiv": EXPECTED_FROZEN_THRESHOLDS["bayes_tau_stop_equiv"],
        "zero_2wiki_calibration": True,
    }
    cal_file = ckpt / "id_calibration.json"
    cal_file.write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")
    cfg_file = ckpt / "scry_config.json"
    cfg_file.write_text(json.dumps({"order_mode": "query_prefix_repeat"}), encoding="utf-8")

    bb_sha = sha256_file(bb_file)
    hd_sha = sha256_file(heads_file)
    cal_sha = sha256_file(cal_file)

    receipt = verify_locked_stage2_checkpoint(
        ckpt,
        expected_backbone_sha256=bb_sha,
        expected_heads_sha256=hd_sha,
        expected_id_cal_sha256=cal_sha,
    )
    assert receipt["backbone_safetensors_sha256"] == bb_sha
    assert receipt["zero_2wiki_calibration"] is True

    with pytest.raises(ValueError, match="backbone SHA-256 mismatch"):
        verify_locked_stage2_checkpoint(
            ckpt,
            expected_backbone_sha256="0" * 64,
            expected_heads_sha256=hd_sha,
            expected_id_cal_sha256=cal_sha,
        )

    with pytest.raises(ValueError, match="scry_heads.pt SHA-256 mismatch"):
        verify_locked_stage2_checkpoint(
            ckpt,
            expected_backbone_sha256=bb_sha,
            expected_heads_sha256="0" * 64,
            expected_id_cal_sha256=cal_sha,
        )

    with pytest.raises(ValueError, match="id_calibration.json SHA-256 mismatch"):
        verify_locked_stage2_checkpoint(
            ckpt,
            expected_backbone_sha256=bb_sha,
            expected_heads_sha256=hd_sha,
            expected_id_cal_sha256="0" * 64,
        )

    tampered_thr = dict(EXPECTED_FROZEN_THRESHOLDS)
    tampered_thr["tau_stop"] = 0.50
    with pytest.raises(ValueError, match="Locked threshold mismatch"):
        verify_locked_stage2_checkpoint(
            ckpt,
            expected_backbone_sha256=bb_sha,
            expected_heads_sha256=hd_sha,
            expected_id_cal_sha256=cal_sha,
            expected_thresholds=tampered_thr,
        )

    cfg_file.write_text(json.dumps({"order_mode": "standard"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Locked order_mode mismatch"):
        verify_locked_stage2_checkpoint(
            ckpt,
            expected_backbone_sha256=bb_sha,
            expected_heads_sha256=hd_sha,
            expected_id_cal_sha256=cal_sha,
        )

    real_ckpt = Path(DEFAULT_LOCKED_STAGE2_CKPT)
    if real_ckpt.is_dir():
        real_receipt = verify_locked_stage2_checkpoint(real_ckpt)
        assert real_receipt["order_mode"] == "query_prefix_repeat"
        assert real_receipt["tau_sel"] == pytest.approx(0.002, abs=1e-6)


def test_prompt_memo_replays_true_measured_item_ms_on_cache_hit() -> None:
    clear_prompt_memo()

    class _MockChatTokenizer:
        eos_token_id = 2
        pad_token_id = 0
        unk_token_id = 1

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kwargs):
            return f"<user>{msgs[0]['content']}<asst>"

        def convert_tokens_to_ids(self, tok_str: str) -> int:
            return self.unk_token_id

        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            return [3 + (ord(ch) % 20) for ch in text[:32]] or [3]

        def __call__(self, texts: List[str], add_special_tokens: bool = False) -> Dict[str, Any]:
            return {"input_ids": [self.encode(t) for t in texts]}

        def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
            return "Paris" if ids else ""

    class _MockGreedyLM:
        def __init__(self) -> None:
            self.forward_calls = 0

        def __call__(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
            self.forward_calls += 1
            bsz = int(input_ids.shape[0])
            logits = torch.full((bsz, 1, 32), -10.0)
            if self.forward_calls % 2 == 1:
                logits[:, 0, 7] = 10.0
            else:
                logits[:, 0, 2] = 10.0
            return SimpleNamespace(logits=logits, past_key_values=("mock_kv",))

    lm = _MockGreedyLM()
    tok = _MockChatTokenizer()
    prompts = ["Question: Capital of France?\nAnswer:", "Question: Capital of Spain?\nAnswer:"]

    preds1, pt1, gt1, ms1 = batched_greedy_decode(
        model=lm,
        tok=tok,
        prompts=prompts,
        model_id="mock/qwen-4b",
        device=torch.device("cpu"),
        batch_size=2,
        max_new_tokens=4,
        return_latencies=True,
    )
    calls_after_uncached = lm.forward_calls
    assert calls_after_uncached > 0
    assert preds1 == ["Paris", "Paris"]
    assert all(m > 0.0 for m in ms1), f"Expected positive uncached latencies, got {ms1}"
    assert len(_PROMPT_MEMO) == 2
    for val in _PROMPT_MEMO.values():
        assert len(val) == 4 and val[3] > 0.0

    preds2, pt2, gt2, ms2 = batched_greedy_decode(
        model=lm,
        tok=tok,
        prompts=prompts,
        model_id="mock/qwen-4b",
        device=torch.device("cpu"),
        batch_size=2,
        max_new_tokens=4,
        return_latencies=True,
    )
    assert lm.forward_calls == calls_after_uncached, "Second call must be served 100% from _PROMPT_MEMO"
    assert preds2 == preds1 and pt2 == pt1 and gt2 == gt1
    assert ms2 == ms1 and all(m > 0.0 for m in ms2)

    rows_a = evaluate_answerer_on_selections(
        model=lm,
        tok=tok,
        model_id="mock/qwen-4b",
        questions=["Capital of France?"],
        aliases_list=[["Paris"]],
        selected_passages_list=[["France capital is Paris."]],
        device=torch.device("cpu"),
        batch_size=1,
        max_new_tokens=4,
    )
    calls_mid = lm.forward_calls
    rows_b = evaluate_answerer_on_selections(
        model=lm,
        tok=tok,
        model_id="mock/qwen-4b",
        questions=["Capital of France?"],
        aliases_list=[["Paris"]],
        selected_passages_list=[["France capital is Paris."]],
        device=torch.device("cpu"),
        batch_size=1,
        max_new_tokens=4,
    )
    assert lm.forward_calls == calls_mid
    assert rows_a[0]["em_hit"] == 1 and rows_b[0]["em_hit"] == 1
    assert rows_a[0]["answerer_ms"] > 0.0
    assert rows_b[0]["answerer_ms"] == rows_a[0]["answerer_ms"]
    clear_prompt_memo()


def test_swe_sealed_407_permanently_locked_and_sdk_has_zero_sealed_access() -> None:
    swe_ids = get_swe_sealed_ids()
    assert len(swe_ids) == EXPECTED_SWE_SEALED_COUNT == 407
    assert EXPECTED_SWE_SEALED_SHA256.startswith("29fa3bfa")
    with pytest.raises(SWESealedLockError):
        assert_no_swe_sealed([next(iter(swe_ids))], context="stage3_sdk_lock_check")

    from scry.config import get_repo_root

    repo_root = get_repo_root()
    for path in (
        repo_root / "src" / "scry" / "sdk" / "quantization.py",
        repo_root / "src" / "scry" / "sdk" / "router.py",
        repo_root / "scripts" / "train_export_int4.py",
        repo_root / "src" / "scry" / "data" / "stage3_unseal.py",
    ):
        txt = path.read_text(encoding="utf-8")
        assert "unseal_swe" not in txt.lower()
        if path.name != "stage3_unseal.py":
            assert "unseal_stage3_reserve_half2" not in txt
        else:
            assert "assert_no_swe_sealed" in txt


def test_stage3_unseal_gate_tamper_rejection_and_top_level_sdk_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scry
    import scry.data.stage3_unseal as su

    assert scry.ScryRouter is ScryRouter

    real_ckpt = su.REPO_ROOT / DEFAULT_LOCKED_STAGE2_CKPT
    if real_ckpt.is_dir():
        receipt = su.verify_stage3_lock(check_git_prereg=True)
        assert len(str(receipt["preregistration_commit_sha"])) in (40, 64)
        assert receipt["reserve_half2_count"] == 2643
        assert receipt["swe_verified_minus_lite_count"] == 407
        assert receipt["swe_verified_minus_lite_sealed_and_untouched"] is True

    with pytest.raises(su.Stage3UnsealError, match="checkpoint path mismatch"):
        su.unseal_stage3_reserve_half2(ckpt_dir=tmp_path / "wrong_ckpt", check_git_prereg=False)

    if real_ckpt.is_dir():
        for rel_key in ("backbone/model.safetensors", "scry_heads.pt", "id_calibration.json"):
            bad_hashes = dict(su.EXPECTED_LOCKED_SHA256)
            orig_h = bad_hashes[rel_key]
            bad_hashes[rel_key] = ("0" if orig_h[0] != "0" else "1") + orig_h[1:]
            monkeypatch.setattr(su, "EXPECTED_LOCKED_SHA256", bad_hashes)
            with pytest.raises(su.Stage3UnsealError, match="SHA-256 tamper/mismatch"):
                su.unseal_stage3_reserve_half2(check_git_prereg=False)
            monkeypatch.undo()

        for thr_key, bad_val in (
            ("tau_sel", 0.05),
            ("tau_stop", 0.50),
            ("bayes_prior_pi025_tau_stop_equiv", 0.75),
            ("suff_temperature", 1.0),
            ("suff_bias", 0.0),
            ("order_mode", "standard"),
        ):
            bad_thr = dict(su.EXPECTED_LOCKED_THRESHOLDS)
            bad_thr[thr_key] = bad_val
            monkeypatch.setattr(su, "EXPECTED_LOCKED_THRESHOLDS", bad_thr)
            with pytest.raises(su.Stage3UnsealError, match="mismatch"):
                su.unseal_stage3_reserve_half2(check_git_prereg=False)
            monkeypatch.undo()

    with pytest.raises(su.Stage3UnsealError, match="pre-registration|not tracked"):
        su._check_git_preregistration(tmp_path)

    import subprocess

    sha256_repo = tmp_path / "sha256_repo"
    (sha256_repo / "docs").mkdir(parents=True)
    (sha256_repo / "pyproject.toml").write_text("[project]\nname = 'scry'\n", encoding="utf-8")
    (sha256_repo / "docs" / "REPRODUCTION.md").write_text("# Repro\n", encoding="utf-8")
    subprocess.run(["git", "init", "--object-format=sha256"], cwd=str(sha256_repo), check=True, capture_output=True)
    subprocess.run(
        ["git", "add", "pyproject.toml", "docs/REPRODUCTION.md"],
        cwd=str(sha256_repo),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-m",
            "init",
        ],
        cwd=str(sha256_repo),
        check=True,
        capture_output=True,
    )
    sha256_head = su._check_git_preregistration(sha256_repo)
    assert len(sha256_head) == 64


def test_gptq_cholesky_beats_rtn_on_outlier_activations_and_mixed_w4w8_plan() -> None:
    torch.manual_seed(7)
    out_f, in_f = 128, 256
    base_z = torch.randn(512, 64)
    mix = torch.randn(64, in_f) / (64.0 ** 0.5)
    X = base_z @ mix + 0.15 * torch.randn(512, in_f)
    X[:, ::32] *= 15.0
    H = (2.0 / float(X.shape[0])) * (X.T @ X)

    W = torch.randn(out_f, in_f) * 0.05
    Y_ref = X @ W.T

    qw_rtn, sc_rtn, zr_rtn, g_rtn = quantize_tensor_int4_asym(W, group_size=32)
    W_rtn = dequantize_int4_asym(qw_rtn, sc_rtn, zr_rtn, out_dtype=torch.float32, use_triton=False)
    mse_rtn = float(((Y_ref - X @ W_rtn.T) ** 2).mean().item())

    qw_gptq, sc_gptq, zr_gptq, g_gptq = quantize_tensor_gptq_int4_asym(W, hessian=H, group_size=32)
    W_gptq = dequantize_int4_asym(qw_gptq, sc_gptq, zr_gptq, out_dtype=torch.float32, use_triton=False)
    mse_gptq = float(((Y_ref - X @ W_gptq.T) ** 2).mean().item())

    assert g_rtn == g_gptq == 32
    assert qw_gptq.shape == qw_rtn.shape and qw_gptq.dtype == torch.uint8
    assert mse_gptq < 0.70 * mse_rtn, (
        f"GPTQ must substantially reduce activation-weighted output MSE vs RTN "
        f"(gptq={mse_gptq:.6f} vs rtn={mse_rtn:.6f})"
    )

    lin = nn.Linear(256, 128, bias=False).to(dtype=torch.bfloat16)
    q8 = PackedInt8Linear.from_linear(lin)
    w8_deq = q8.dequantize_weight(dtype=torch.float32)
    cos8 = float(torch.nn.functional.cosine_similarity(lin.weight.float().flatten(), w8_deq.flatten(), dim=0).item())
    assert cos8 > 0.9998
    assert compute_module_storage_bytes(q8)["total_bytes"] < (lin.weight.numel() * 2) * 0.52

    assert DEFAULT_QUANT_PRESET == "gptq_w4w8"
    big = nn.Linear(1024, 1024, bias=False)
    small_gate = nn.Linear(1024, 16, bias=False)
    assert classify_linear_precision("layers.3.self_attn.q_proj", big, "gptq_w4w8") == "bf16"
    assert classify_linear_precision("layers.3.self_attn.k_proj", big, "gptq_w4w8") == "bf16"
    assert classify_linear_precision("layers.0.linear_attn.in_proj_a", small_gate, "gptq_w4w8") == "bf16"
    assert classify_linear_precision("layers.0.linear_attn.in_proj_b", small_gate, "gptq_w4w8") == "bf16"
    assert classify_linear_precision("layers.3.self_attn.v_proj", big, "gptq_w4w8") == "int8"
    assert classify_linear_precision("layers.3.self_attn.o_proj", big, "gptq_w4w8") == "int8"
    assert classify_linear_precision("layers.0.linear_attn.out_proj", big, "gptq_w4w8") == "int8"
    assert classify_linear_precision("layers.0.mlp.down_proj", big, "gptq_w4w8") == "int4"
    assert classify_linear_precision("layers.0.mlp.gate_proj", big, "gptq_w4w8") == "int4"
    assert classify_linear_precision("layers.0.linear_attn.in_proj_qkv", big, "gptq_w4w8") == "int4"
    assert classify_linear_precision("layers.0.linear_attn.in_proj_z", big, "gptq_w4w8") == "int4"
    assert classify_linear_precision("layers.0.linear_attn.in_proj_qkv", big, "gptq_w4w8_gdn8") == "int8"


def test_gptq_w4w8_e2e_calibration_export_and_meta_reload_parity(tmp_path: Path) -> None:
    torch.manual_seed(99)
    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(
        num_hidden_layers=4,
        full_attn_every=4,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        attn_implementation="sdpa",
    )
    orig_inv_freq = lm.model.rotary_emb.inv_freq.detach().clone()
    lm = lm.to(dtype=torch.bfloat16)
    lm.model.rotary_emb.register_buffer("inv_freq", orig_inv_freq, persistent=False)
    lm.model.rotary_emb.register_buffer("original_inv_freq", orig_inv_freq.clone(), persistent=False)
    cfg = ScryConfig(
        model_id="tiny-gptq-w4w8",
        order_mode="query_prefix_repeat",
        attn_implementation="sdpa",
        max_cand_tokens=256,
        max_query_tokens=512,
        sentinel_ids=(252, 253, 254, 255),
    )
    model = ScryModel(lm, tok, cfg, init_sentinels=True)
    cal_items = [make_synthetic_k20_pool(f"msq_cal_{i}", dropout_mode="full", k=20) for i in range(3)]
    eval_item = make_synthetic_k20_pool("msq_eval_0", dropout_mode="full", k=20)
    cands = [c["formatted"] for c in eval_item["candidates"]]

    bf16_pred = model.predict_pool(eval_item["question"], cands, use_compiled=False, bidir_ensemble=False)

    qmeta = quantize_scry_model_int4(
        model,
        group_size=32,
        quant_preset="gptq_w4w8",
        min_linear_features=32,
        cal_items=cal_items,
        gptq_max_cal_items=3,
    )
    assert qmeta["gptq_calibrated"] is True
    assert qmeta["n_gptq_calibrated_linears"] == qmeta["n_quantized_int4_linears"] > 0
    assert qmeta["n_quantized_int8_linears"] > 0
    assert isinstance(model.backbone.layers[3].self_attn.q_proj, nn.Linear)
    assert isinstance(model.backbone.layers[3].self_attn.k_proj, nn.Linear)
    assert isinstance(model.backbone.layers[3].self_attn.o_proj, PackedInt8Linear)
    assert isinstance(model.backbone.layers[0].linear_attn.out_proj, PackedInt8Linear)
    assert isinstance(model.backbone.layers[0].mlp.down_proj, PackedInt4Linear)

    router_mem = ScryRouter(model=model, quantization="int4", mode="fast", quant_meta=qmeta)
    in_mem_pred = router_mem.route(eval_item["question"], cands, mode="fast")

    out_dir = tmp_path / "gptq_w4w8_sdk"
    router_mem.export_int4(out_dir, extra_manifest={"preset": "gptq_w4w8"})

    router_re = ScryRouter.from_pretrained(out_dir, quantization="int4", mode="fast", tokenizer=tok)
    assert torch.equal(
        router_re.model.backbone.rotary_emb.inv_freq,
        model.backbone.rotary_emb.inv_freq,
    ), "Reloaded INT4 rotary_emb.inv_freq must be bit-identical to original HF RoPE!"
    re_pred = router_re.route(eval_item["question"], cands, mode="fast")
    np.testing.assert_allclose(re_pred["scores"], in_mem_pred["scores"], atol=1e-5, rtol=1e-5)
    assert abs(re_pred["p_sufficient"] - in_mem_pred["p_sufficient"]) < 1e-5
    mae = float(np.mean(np.abs(np.asarray(bf16_pred["scores"]) - np.asarray(re_pred["scores"]))))
    assert mae < 0.15, f"Unexpectedly large GPTQ W4W8 vs BF16 MAE: {mae:.4f}"
