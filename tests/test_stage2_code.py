from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch

from scry.data.code_locks import (
    EXPECTED_SWE_SEALED_COUNT,
    EXPECTED_SWE_SEALED_SHA256,
    CodeDataLeakageError,
    SWESealedLockError,
    assert_no_excluded_train_repos,
    assert_no_swe_sealed,
    assert_pool_stage2_locks,
    assert_stage2_locks,
    get_swe_sealed_ids,
)
from scry.data.locks import (
    EXPECTED_RESERVE_HALF2_COUNT,
    EXPECTED_RESERVE_HALF2_SHA256,
    ReserveHalf2LockError,
    get_reserve_half2_ids,
)
from scry.data.stage2_code import (
    alias_candidates_by_slot,
    alias_pool_paths,
    apply_path_dropout_to_candidates,
)
from scry.models.pairwise_ce import PairwiseCEConfig, PairwiseCEModel
from scry.models.scry_model import ScryConfig, ScryModel
from scry.models.tokens import collate_packed_pools
from scripts.train_stage2 import (
    CANONICAL_STAGE2_ORDER_MODE,
    DEFAULT_STAGE2_PAIRWISE_INIT,
    DEFAULT_STAGE2_SCRY_INIT,
    STAGE2_CALIBRATION_POLICY,
    Stage2TrainConfig,
    apply_stage2_token_limits,
    assert_zero_hotpot_and_2wiki_in_stage2_items,
    build_parser,
    is_code_pool_item,
    main as train_stage2_main,
    prepare_stage2_training_item,
    resolve_stage2_init_checkpoint,
    train_stage2_pairwise_ce,
    train_stage2_scry,
    validate_stage2_scry_order_mode,
)
from tests.conftest import MockOffsetTokenizer, make_synthetic_k20_pool, make_tiny_qwen35_lm


def _make_synthetic_code_pool(
    item_id: str = "rb_0",
    repo_name: str = "psf/requests",
    k: int = 20,
    gold_idx: int = 3,
) -> Dict[str, Any]:
    candidates: List[Dict[str, Any]] = []
    for i in range(k):
        fpath = f"requests/auth_helper_{i}.py" if i == gold_idx else f"requests/module_{i}.py"
        if i == gold_idx:
            body = "def compute_hmac_digest(secret_key, payload):\n    return secret_key + payload"
        else:
            body = f"def unrelated_helper_{i}(val):\n    return val * {i + 2}"
        candidates.append(
            {
                "cid": f"{item_id}_c{i}",
                "title": fpath,
                "text": body,
                "formatted": f"# Path: {fpath}\n{body}",
                "is_gold": i == gold_idx,
                "hop_idx": 0 if i == gold_idx else None,
            }
        )
    return {
        "item_id": item_id,
        "dataset": "repobench_r_train",
        "question": "# File: requests/sessions.py\nfrom requests.auth_helper_3 import compute_hmac_digest\nres = compute_hmac_digest(k, p)",
        "answer": "compute_hmac_digest",
        "aliases": ["compute_hmac_digest"],
        "n_hops": 1,
        "candidates": candidates,
        "gold_indices": [gold_idx],
        "gold_hop_order": [gold_idx],
        "sufficient": 1,
        "dropout_mode": "full",
        "bridge_answers": [],
        "bridge_spans": [],
        "meta": {"domain": "code", "repo_name": repo_name, "difficulty": "hard"},
    }


def test_stage2_fail_closed_locks_swe_407_and_reserve_half2_2643() -> None:
    swe_ids = get_swe_sealed_ids()
    res_ids = get_reserve_half2_ids()
    assert len(swe_ids) == EXPECTED_SWE_SEALED_COUNT == 407
    assert EXPECTED_SWE_SEALED_SHA256.startswith("29fa3bfa")
    assert len(res_ids) == EXPECTED_RESERVE_HALF2_COUNT == 2643
    assert EXPECTED_RESERVE_HALF2_SHA256.startswith("764c8d83")

    safe_pool = [_make_synthetic_code_pool("safe_code_0"), make_synthetic_k20_pool("safe_qa_0")]
    assert_pool_stage2_locks(safe_pool, context="unit_safe")

    sealed_swe = next(iter(swe_ids))
    with pytest.raises(SWESealedLockError):
        assert_no_swe_sealed([sealed_swe], context="unit_swe")
    with pytest.raises(SWESealedLockError):
        assert_stage2_locks([sealed_swe], context="unit_swe_combined")
    with pytest.raises(SWESealedLockError):
        assert_pool_stage2_locks([_make_synthetic_code_pool(sealed_swe)], context="unit_swe_pool")

    sealed_res = next(iter(res_ids))
    with pytest.raises(ReserveHalf2LockError):
        assert_stage2_locks([sealed_res], context="unit_res_combined")
    with pytest.raises(ReserveHalf2LockError):
        assert_pool_stage2_locks([make_synthetic_k20_pool(sealed_res)], context="unit_res_pool")


def test_mwaskom_seaborn_strictly_excluded_from_stage2_train() -> None:
    safe_code = [_make_synthetic_code_pool("rb_safe_1", repo_name="psf/requests")]
    assert_no_excluded_train_repos(safe_code, context="unit_safe_repo")

    bad_repo = [_make_synthetic_code_pool("rb_bad_1", repo_name="mwaskom/seaborn")]
    with pytest.raises(CodeDataLeakageError):
        assert_no_excluded_train_repos(bad_repo, context="unit_bad_seaborn")

    bad_short = [_make_synthetic_code_pool("rb_bad_2", repo_name="seaborn")]
    with pytest.raises(CodeDataLeakageError):
        assert_no_excluded_train_repos(bad_short, context="unit_bad_seaborn_short")


def test_path_dropout_augmentation_and_aliased_path_stress_invariants() -> None:
    code_it = _make_synthetic_code_pool("rb_drop", k=20, gold_idx=3)
    qa_it = make_synthetic_k20_pool("qa_nodrop", dropout_mode="full", k=20)
    assert is_code_pool_item(code_it) is True
    assert is_code_pool_item(qa_it) is False

    seen_gold_slots = set()
    for step in range(10):
        proc, dropped = prepare_stage2_training_item(
            code_it, rng=random.Random(1000 + step), permute=True, path_dropout_prob=1.0
        )
        assert dropped is True
        assert "# File:" not in proc["question"]
        assert "requests/sessions.py" not in proc["question"]
        assert len(proc["candidates"]) == 20
        for slot_i, c in enumerate(proc["candidates"]):
            expected_alias = f"mod_{slot_i + 1:02d}.py"
            assert c["title"] == expected_alias
            assert c["formatted"].startswith(f"# Path: {expected_alias}\n")
            assert "auth_helper_3" not in c["title"]
        assert len(proc["gold_indices"]) == 1
        g_slot = proc["gold_indices"][0]
        seen_gold_slots.add(g_slot)
        assert "compute_hmac_digest" in proc["candidates"][g_slot]["text"]
        assert proc["gold_hop_order"] == [g_slot]
    assert len(seen_gold_slots) > 1, "Gold slot must move across random permutations"

    proc_qa, dropped_qa = prepare_stage2_training_item(
        qa_it, rng=random.Random(42), permute=True, path_dropout_prob=1.0
    )
    assert dropped_qa is False
    assert all(not c["title"].startswith("mod_") for c in proc_qa["candidates"])

    n_drop = sum(
        1
        for i in range(200)
        if prepare_stage2_training_item(code_it, rng=random.Random(5000 + i), permute=True, path_dropout_prob=0.4)[1]
    )
    assert 55 <= n_drop <= 105, f"Unexpected path-dropout count {n_drop}/200 for prob=0.4"

    aliased = alias_pool_paths(code_it)
    assert aliased["meta"]["aliased_paths"] is True
    assert [c["title"] for c in aliased["candidates"][:3]] == ["mod_01.py", "mod_02.py", "mod_03.py"]
    dropped_cands = apply_path_dropout_to_candidates(code_it["candidates"], prob=1.0, rng=random.Random(7))
    assert [c["title"] for c in dropped_cands] == [c["title"] for c in alias_candidates_by_slot(code_it["candidates"])]


def test_bucketed_cudagraph_padding_and_dynamo_support_for_d50_6k_tokens() -> None:
    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(
        num_hidden_layers=4,
        full_attn_every=4,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        attn_implementation="sdpa",
    )
    cfg = ScryConfig(
        model_id="tiny-d50",
        attn_implementation="sdpa",
        max_cand_tokens=160,
        max_query_tokens=64,
        sentinel_ids=(252, 253, 254, 255),
    )
    model = ScryModel(lm, tok, cfg, init_sentinels=True)
    model.eval()

    assert model._select_bucket_len(5900) == 6144
    assert model._select_bucket_len(6144) == 6144
    assert model._select_bucket_len(6500) == 8192
    assert model._select_bucket_len(9000) == 9216

    cands_50 = [
        f"Doc{i}: " + " ".join(f"tok{i}_{w}" for w in range(114))
        for i in range(50)
    ]
    q = "Which document connects tok3_10 to tok17_42 across fifty candidates?"
    packed = model.packer.pack_inference(q, cands_50)
    seq_len = len(packed.input_ids)
    assert 5800 <= seq_len <= 6144, f"Expected L ~ 5.9K-6.1K for d=50, got {seq_len}"
    bucket_len = model._select_bucket_len(seq_len)
    assert bucket_len == 6144

    cands_50_short = [f"Doc{i}: alpha beta gamma delta_{i}" for i in range(50)]
    pk_s = model.packer.pack_inference(q, cands_50_short)
    batch = collate_packed_pools([pk_s], pad_token_id=model.pad_token_id)
    pad_n = model._select_bucket_len(batch["input_ids"].shape[1]) - batch["input_ids"].shape[1]
    ids = torch.nn.functional.pad(batch["input_ids"], (0, pad_n), value=model.pad_token_id)
    am = torch.nn.functional.pad(batch["attention_mask"], (0, pad_n), value=0)
    cm = torch.nn.functional.pad(batch["cand_token_mask"], (0, pad_n), value=False)

    def _static_d50(i, a, tp, c):
        r, h, _ = model._run_backbone_core(i, a, tp, c, order_mode="standard", pass_mask_directly=True)
        return r, h

    exp = torch._dynamo.explain(_static_d50)(ids, am, batch["tail_positions"], cm)
    assert exp.graph_count == 1 and exp.graph_break_count == 0, f"Dynamo breaks: {exp.break_reasons}"

    pred = model.predict_pool(q, cands_50_short, use_compiled=False)
    assert len(pred["scores"]) == 50
    assert len(pred["probs"]) == 50
    assert 2 <= len(pred["selected_dynamic"]) <= 4


def test_stage2_unified_train_scry_and_pairwise_ce_parity_and_aliased_eval(tmp_path: Path) -> None:
    args = build_parser().parse_args(
        [
            "--model-type",
            "scry",
            "--output-dir",
            str(tmp_path / "cli_out"),
            "--path-dropout-prob",
            "0.4",
            "--seed",
            "42",
        ]
    )
    assert args.model_type == "scry" and args.path_dropout_prob == pytest.approx(0.4)

    mixed_items = [
        make_synthetic_k20_pool("qa_0", dropout_mode="full", k=20),
        _make_synthetic_code_pool("rb_0", repo_name="psf/requests", k=20, gold_idx=2),
        make_synthetic_k20_pool("qa_1", dropout_mode="drop_1_hop", k=20),
        _make_synthetic_code_pool("rb_1", repo_name="pallets/flask", k=20, gold_idx=5),
    ]

    tok = MockOffsetTokenizer(vocab_size=256)
    lm1 = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, hidden_size=32, intermediate_size=64)
    lm2 = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, hidden_size=32, intermediate_size=64)

    scry_m = ScryModel(
        lm1, tok, ScryConfig(model_id="tiny-s2", attn_implementation="eager", sentinel_ids=(252, 253, 254, 255))
    )
    ce_m = PairwiseCEModel(
        lm2, tok, PairwiseCEConfig(model_id="tiny-s2", attn_implementation="eager", sentinel_ids=(252, 253, 254, 255))
    )

    cfg = Stage2TrainConfig(
        seed=42,
        epochs=1,
        micro_batch_size=2,
        grad_accum_steps=1,
        log_every=1,
        max_steps=2,
        expected_k=20,
        pair_batch_size=20,
        path_dropout_prob=0.5,
    )
    sum_scry = train_stage2_scry(scry_m, mixed_items, tmp_path / "s2_scry", cfg)
    sum_ce = train_stage2_pairwise_ce(ce_m, mixed_items, tmp_path / "s2_ce", cfg)

    assert sum_scry["schedule_sha256"] == sum_ce["schedule_sha256"]
    assert sum_scry["n_code_seen"] == sum_ce["n_code_seen"] == 2
    assert sum_scry["n_path_dropped"] == sum_ce["n_path_dropped"]
    assert sum_scry["last_log"]["grad_norm_w"] > 0.0
    assert sum_scry["last_log"]["grad_norm_l0"] > 0.0

    std_item = _make_synthetic_code_pool("eval_code_0", k=20, gold_idx=4)
    aliased_item = alias_pool_paths(std_item)
    for m in (scry_m, ce_m):
        p_std = m.predict_pool(std_item["question"], [c["formatted"] for c in std_item["candidates"]])
        p_ali = m.predict_pool(aliased_item["question"], [c["formatted"] for c in aliased_item["candidates"]])
        assert len(p_std["scores"]) == len(p_ali["scores"]) == 20
        assert all(torch.isfinite(torch.tensor(p_ali["scores"])))


def test_stage2_warm_start_max_query_tokens_512_preserves_cursor_tail(tmp_path: Path) -> None:
    import json
    from transformers import AutoModelForCausalLM

    cli_args = build_parser().parse_args(["--model-type", "scry", "--output-dir", str(tmp_path / "o")])
    assert cli_args.max_query_tokens == 512

    tok = MockOffsetTokenizer(vocab_size=256)
    long_code_q = " ".join(f"imp_line_{i}" for i in range(280)) + " " + " ".join(f"tail_var_{j}" for j in range(38)) + " CURSOR_END_TOKEN"
    cursor_tid = tok.encode("CURSOR_END_TOKEN", add_special_tokens=False)[0]

    lm_s = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, hidden_size=32, intermediate_size=64)
    scry_s1 = ScryModel(
        lm_s,
        tok,
        ScryConfig(
            model_id="tiny-s1",
            max_query_tokens=128,
            max_cand_tokens=256,
            attn_implementation="eager",
            sentinel_ids=(252, 253, 254, 255),
        ),
    )
    pk_before = scry_s1.packer.pack_inference(long_code_q, ["Doc0: short body"])
    assert len(pk_before.input_ids) == 3 + len(scry_s1.packer.q_sep_ids) + 128 + 4
    assert pk_before.input_ids[-5] != cursor_tid

    s1_ckpt = scry_s1.save_checkpoint(tmp_path / "stage1_scry")
    lm_s_re = AutoModelForCausalLM.from_pretrained(str(s1_ckpt / "backbone"), local_files_only=True)
    with open(s1_ckpt / "scry_config.json", "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    raw_cfg.pop("extra_meta", None)
    raw_cfg["sentinel_ids"] = tuple(raw_cfg["sentinel_ids"])
    scry_s2 = ScryModel(lm_s_re, tok, ScryConfig(**raw_cfg), init_sentinels=False)
    assert scry_s2.config.max_query_tokens == 128 and scry_s2.packer.max_query_tokens == 128

    apply_stage2_token_limits(scry_s2, max_query_tokens=512, max_cand_tokens=256)
    assert scry_s2.config.max_query_tokens == 512 and scry_s2.packer.max_query_tokens == 512
    pk_after = scry_s2.packer.pack_inference(long_code_q, ["Doc0: short body"])
    assert len(pk_after.input_ids) == 3 + len(scry_s2.packer.q_sep_ids) + 319 + 4
    assert pk_after.input_ids[-5] == cursor_tid, "Cursor tail token must survive at max_query_tokens=512"

    s2_ckpt = scry_s2.save_checkpoint(tmp_path / "stage2_scry")
    saved_s2_cfg = json.loads((s2_ckpt / "scry_config.json").read_text(encoding="utf-8"))
    assert saved_s2_cfg["max_query_tokens"] == 512

    lm_c = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, hidden_size=32, intermediate_size=64)
    ce_s1 = PairwiseCEModel(
        lm_c,
        tok,
        PairwiseCEConfig(
            model_id="tiny-s1",
            max_query_tokens=128,
            max_cand_tokens=256,
            attn_implementation="eager",
            sentinel_ids=(252, 253, 254, 255),
        ),
    )
    ids_before, _, _ = ce_s1.pack_pairs(long_code_q, ["Doc0: short body"])
    assert int(ids_before.shape[1]) == 3 + len(ce_s1._q_sep_ids) + 128 + 1
    assert int(ids_before[0, -2].item()) != cursor_tid

    apply_stage2_token_limits(ce_s1, max_query_tokens=512, max_cand_tokens=256)
    assert ce_s1.config.max_query_tokens == 512
    ids_after, _, _ = ce_s1.pack_pairs(long_code_q, ["Doc0: short body"])
    assert int(ids_after.shape[1]) == 3 + len(ce_s1._q_sep_ids) + 319 + 1
    assert int(ids_after[0, -2].item()) == cursor_tid
    ce_ckpt = ce_s1.save_checkpoint(tmp_path / "stage2_ce")
    saved_ce_cfg = json.loads((ce_ckpt / "pairwise_ce_config.json").read_text(encoding="utf-8"))
    assert saved_ce_cfg["max_query_tokens"] == 512


def test_locked_stage1_to_stage2_handoff_rules(tmp_path: Path) -> None:
    import ast

    assert CANONICAL_STAGE2_ORDER_MODE == "query_prefix_repeat"
    assert DEFAULT_STAGE2_SCRY_INIT == "results/stage1/scry_0.8b_qrepeat_seed42/final"
    assert DEFAULT_STAGE2_PAIRWISE_INIT == "results/stage1/pairwise_ce_0.8b_seed42/final"
    assert resolve_stage2_init_checkpoint("scry", "canonical") == DEFAULT_STAGE2_SCRY_INIT
    assert resolve_stage2_init_checkpoint("pairwise_ce", "canonical") == DEFAULT_STAGE2_PAIRWISE_INIT

    default_args = build_parser().parse_args(["--model-type", "scry", "--output-dir", str(tmp_path / "s2")])
    assert default_args.order_mode == "query_prefix_repeat"
    assert default_args.mix_hotpot_20k is False
    assert default_args.allow_hotpot_mix_ablation is False

    tok = MockOffsetTokenizer(vocab_size=256)
    lm_q = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, hidden_size=32, intermediate_size=64)
    scry_q = ScryModel(
        lm_q, tok, ScryConfig(model_id="t", order_mode="query_prefix_repeat", attn_implementation="eager", sentinel_ids=(252, 253, 254, 255))
    )
    validate_stage2_scry_order_mode(scry_q, "query_prefix_repeat")
    with pytest.raises(ValueError, match="Stage-2 order_mode mismatch"):
        validate_stage2_scry_order_mode(scry_q, "standard")

    lm_std = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, hidden_size=32, intermediate_size=64)
    scry_std = ScryModel(
        lm_std, tok, ScryConfig(model_id="t", order_mode="standard", attn_implementation="eager", sentinel_ids=(252, 253, 254, 255))
    )
    with pytest.raises(ValueError, match="Stage-2 order_mode mismatch"):
        validate_stage2_scry_order_mode(scry_std, "query_prefix_repeat")

    safe_s2 = [make_synthetic_k20_pool("msq_0", dropout_mode="full", k=20), _make_synthetic_code_pool("rb_0")]
    assert_zero_hotpot_and_2wiki_in_stage2_items(safe_s2, allow_hotpot=False)

    hp_item = make_synthetic_k20_pool("hp_0", dropout_mode="full", k=20)
    hp_item["dataset"] = "hotpotqa_train"
    with pytest.raises(ValueError, match="Forbidden HotpotQA item"):
        assert_zero_hotpot_and_2wiki_in_stage2_items([hp_item], allow_hotpot=False)

    tw_item = make_synthetic_k20_pool("tw_0", dropout_mode="full", k=20)
    tw_item["dataset"] = "2wiki_dev"
    with pytest.raises(ValueError, match="Forbidden 2Wiki item"):
        assert_zero_hotpot_and_2wiki_in_stage2_items([tw_item], allow_hotpot=True)

    with pytest.raises(ValueError, match="strictly MuSiQue \\+ Code"):
        train_stage2_main(["--model-type", "scry", "--output-dir", str(tmp_path / "bad_hp"), "--mix-hotpot-20k"])

    from scry.config import get_repo_root

    assert STAGE2_CALIBRATION_POLICY == "zero_2wiki_id_musique_platt_and_bayes_pi025"
    src_text = (get_repo_root() / "scripts" / "train_stage2.py").read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    imported_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name)
    assert not any("2wiki" in name.lower() for name in imported_names), f"Unexpected 2Wiki import: {imported_names}"


def test_stage2_d50_eager_bf16_bs1_and_bs2_bidir_exact_reversal_symmetry() -> None:
    import numpy as np

    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(
        num_hidden_layers=4,
        full_attn_every=4,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        attn_implementation="sdpa",
    ).to(dtype=torch.bfloat16)
    cfg = ScryConfig(
        model_id="tiny-d50-bf16",
        order_mode="query_prefix_repeat",
        attn_implementation="sdpa",
        max_cand_tokens=256,
        max_query_tokens=512,
        sentinel_ids=(252, 253, 254, 255),
    )
    model = ScryModel(lm, tok, cfg, init_sentinels=True)
    model.eval()
    with torch.no_grad():
        model.heads.suff_temperature.fill_(1.85)
        model.heads.suff_bias.fill_(-0.35)
        model.heads.tau_sel.fill_(0.002)

    assert next(model.backbone.parameters()).dtype == torch.bfloat16
    assert model.heads.w.dtype == torch.float32
    assert len(model._compiled_cores) == 0

    cands_50_fwd = [f"Doc{i}: alpha_{i} bridge_{i % 7} gamma_{i} delta_{i}" for i in range(50)]
    cands_50_rev = list(reversed(cands_50_fwd))
    q = "Which documents connect alpha_3 to gamma_27 across a fifty candidate pool?"

    p_bs1 = model.predict_pool(q, cands_50_fwd, use_compiled=False, bidir_ensemble=False)
    assert len(p_bs1["scores"]) == 50
    assert len(p_bs1["probs"]) == 50
    assert all(np.isfinite(p_bs1["scores"]))
    assert all(0.0 <= float(p) <= 1.0 for p in p_bs1["probs"])
    assert 2 <= len(p_bs1["selected_dynamic"]) <= 4
    assert 0.0 <= float(p_bs1["p_sufficient"]) <= 1.0

    p_fwd = model.predict_pool(q, cands_50_fwd, use_compiled=False, bidir_ensemble=True)
    p_rev = model.predict_pool(q, cands_50_rev, use_compiled=False, bidir_ensemble=True)
    assert len(p_fwd["scores"]) == 50 and len(p_rev["scores"]) == 50
    np.testing.assert_allclose(p_fwd["scores"], list(reversed(p_rev["scores"])), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(p_fwd["probs"], list(reversed(p_rev["probs"])), atol=1e-5, rtol=1e-5)
    assert abs(float(p_fwd["suff_logit"]) - float(p_rev["suff_logit"])) < 1e-5
    assert abs(float(p_fwd["p_sufficient"]) - float(p_rev["p_sufficient"])) < 1e-5
    assert 2 <= len(p_fwd["selected_dynamic"]) <= 4
    mapped_rev_sel = sorted(len(cands_50_fwd) - 1 - int(i) for i in p_rev["selected_dynamic"])
    assert sorted(int(i) for i in p_fwd["selected_dynamic"]) == mapped_rev_sel


def test_stage2_omni_checkpoints_compatible_with_train_eval_stage1_dual_modes(tmp_path: Path) -> None:
    from scripts.train_eval_stage1 import (
        build_parser as build_eval_parser,
        evaluate_regime_a_dataset,
    )

    eval_args = build_eval_parser().parse_args(
        ["--model-type", "scry", "--checkpoint-dir", str(tmp_path), "--output-dir", str(tmp_path)]
    )
    assert eval_args.dtype == "bfloat16"
    assert eval_args.use_compiled is False
    assert eval_args.bidir_ensemble is False

    tok = MockOffsetTokenizer(vocab_size=256)
    lm_s = make_tiny_qwen35_lm(
        num_hidden_layers=4, full_attn_every=4, hidden_size=32, intermediate_size=64
    ).to(dtype=torch.bfloat16)
    scry_omni = ScryModel(
        lm_s,
        tok,
        ScryConfig(
            model_id="tiny-scry-omni",
            order_mode="query_prefix_repeat",
            max_cand_tokens=256,
            max_query_tokens=512,
            attn_implementation="sdpa",
            sentinel_ids=(252, 253, 254, 255),
        ),
    )
    scry_omni.eval()
    with torch.no_grad():
        scry_omni.heads.suff_temperature.fill_(1.6)
        scry_omni.heads.suff_bias.fill_(-0.2)
        scry_omni.heads.tau_sel.fill_(0.002)

    lm_c = make_tiny_qwen35_lm(
        num_hidden_layers=4, full_attn_every=4, hidden_size=32, intermediate_size=64
    ).to(dtype=torch.bfloat16)
    ce_omni = PairwiseCEModel(
        lm_c,
        tok,
        PairwiseCEConfig(
            model_id="tiny-ce-omni",
            max_cand_tokens=256,
            max_query_tokens=512,
            attn_implementation="sdpa",
            sentinel_ids=(252, 253, 254, 255),
        ),
    )
    ce_omni.eval()

    qa_items = [
        make_synthetic_k20_pool("qa_nr_0", dropout_mode="full", k=20, n_hops=2),
        make_synthetic_k20_pool("qa_nr_1", dropout_mode="full", k=20, n_hops=3),
    ]

    res_bs1 = evaluate_regime_a_dataset(
        scry_omni,
        qa_items,
        dataset_name="musique_dev",
        tau_sel=float(scry_omni.heads.tau_sel.item()),
        use_compiled=False,
        bidir_ensemble=False,
        save_path=tmp_path / "scry_omni_bs1.json",
    )
    assert res_bs1["summary"]["n"] == 2
    assert len(res_bs1["items"]) == 2

    res_bs2 = evaluate_regime_a_dataset(
        scry_omni,
        qa_items,
        dataset_name="2wiki_dev",
        tau_sel=float(scry_omni.heads.tau_sel.item()),
        use_compiled=False,
        bidir_ensemble=True,
        save_path=tmp_path / "scry_omni_bs2.json",
    )
    assert res_bs2["summary"]["n"] == 2
    assert len(res_bs2["items"]) == 2

    res_ce = evaluate_regime_a_dataset(
        ce_omni,
        qa_items,
        dataset_name="hotpotqa_val",
        tau_sel=float(ce_omni.tau_sel.item()),
        use_compiled=False,
        bidir_ensemble=False,
        save_path=tmp_path / "ce_omni.json",
    )
    assert res_ce["summary"]["n"] == 2
    assert len(res_ce["items"]) == 2
