from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from scry.data.code_locks import SWESealedLockError, get_swe_sealed_ids
from scry.data.locks import ReserveHalf2LockError, get_reserve_half2_ids
from scry.models.decoded_sft import (
    DecodedSFTConfig,
    DecodedSFTPredictor,
    build_decoded_sft_training_example,
    compute_bpe_yes_no_prob,
    extract_bridge_terms_from_text,
    format_decoded_sft_prompt,
    get_decoded_sft_stop_ids,
    get_yes_no_bpe_token_ids,
    parse_decoded_sft_output,
)
from scry.models.tokens import ScryInputPacker
from scry.train.decoded_sft_trainer import (
    DecodedSFTTrainConfig,
    collate_decoded_sft_batch,
    compute_masked_sft_ce_loss,
    train_decoded_sft,
)
from scry.train.schedule import (
    load_stage1_training_schedule,
    per_step_permutation_rng,
    schedule_fingerprint,
)
from scripts.train_eval_decoded_sft import (
    EXPECTED_SEED42_SCHEDULE_PREFIX,
    build_parser as build_decoded_sft_parser,
)
from tests.conftest import MockOffsetTokenizer, make_synthetic_k20_pool, make_tiny_qwen35_lm


def test_decoded_sft_prompt_truncation_and_exact_scry_permutation_parity() -> None:
    tok = MockOffsetTokenizer(vocab_size=256)
    item = make_synthetic_k20_pool("perm_0", dropout_mode="full", k=20, n_hops=3)
    item["candidates"][0]["formatted"] = "HugeTitle: " + " ".join(f"bigw_{i}" for i in range(600))
    item["question"] = " ".join(f"qtok_{i}" for i in range(200))

    prompt = format_decoded_sft_prompt(
        tok=tok,
        question=item["question"],
        candidates=item["candidates"],
        max_cand_tokens=256,
        max_query_tokens=128,
    )
    for i in range(1, 21):
        assert f"[{i}] " in prompt
    assert prompt.count("Question:") == 2
    assert "bigw_500" not in prompt, "Candidate 0 must be truncated at max_cand_tokens=256"
    assert "qtok_180" not in prompt, "Question must be truncated at max_query_tokens=128"

    packer = ScryInputPacker(tok, sentinel_ids=(252, 253, 254, 255), order_mode="query_prefix_repeat")
    rng_scry = per_step_permutation_rng(seed=42, epoch=0, global_micro_step=17)
    rng_sft = per_step_permutation_rng(seed=42, epoch=0, global_micro_step=17)
    pk = packer.pack_training_item(item, rng=rng_scry, permute=True)
    ex = build_decoded_sft_training_example(tok, item, rng=rng_sft, permute=True)
    assert ex["perm"] == pk.perm
    assert ex["inv_perm"] == pk.inv_perm
    assert ex["selected_1idx"] == [g + 1 for g in pk.gold_hop_order]
    assert len(ex["input_ids"]) == len(ex["labels"])
    assert all(lbl == -100 for lbl in ex["labels"][: ex["prompt_len"]])
    assert all(lbl != -100 for lbl in ex["labels"][ex["prompt_len"] :])


def test_decoded_sft_grounded_bridge_target_has_zero_next_title_leakage() -> None:
    tok = MockOffsetTokenizer(vocab_size=256)
    item = make_synthetic_k20_pool("br_0", dropout_mode="drop_1_hop", k=20, n_hops=3)
    item["candidates"][0]["formatted"] = "Doc0: The bridge entity Marie Curie discovered radium."
    item["candidates"][1]["formatted"] = "Doc1: Radium was isolated in Paris."
    item["gold_indices"] = [0, 1]
    item["gold_hop_order"] = [1, 0]
    item["sufficient"] = 0
    item["bridge_answers"] = ["UNGROUNDED_SECRET_NEXT_TITLE"]
    item["bridge_spans"] = [
        {
            "cand_idx": 0,
            "hop_idx": 0,
            "answer": "Marie Curie",
            "next_title": "UNGROUNDED_SECRET_NEXT_TITLE",
            "target_terms": ["marie", "curie", "UNGROUNDED_SECRET_NEXT_TITLE"],
        },
        {
            "cand_idx": 0,
            "hop_idx": 1,
            "answer": "marie curie",
            "next_title": "ANOTHER_UNGROUNDED_TITLE",
        },
        {
            "cand_idx": 1,
            "hop_idx": 2,
            "answer": "",
            "target_terms": ["Paris", "NOT_IN_CANDIDATES"],
        },
        {
            "cand_idx": 1,
            "hop_idx": 3,
            "answer": "OFF_POOL_HALLUCINATION",
        },
    ]

    ex = build_decoded_sft_training_example(tok, item, permute=False)
    assert ex["target_text"] == "Selected: [2, 1]\nSufficient: no\nBridge: Marie Curie, Paris"
    assert "UNGROUNDED_SECRET_NEXT_TITLE" not in ex["target_text"]
    assert "NOT_IN_CANDIDATES" not in ex["target_text"]
    assert "OFF_POOL_HALLUCINATION" not in ex["target_text"]

    item_empty = make_synthetic_k20_pool("br_empty", dropout_mode="drop_all_gold", k=20, n_hops=2)
    item_empty["bridge_spans"] = []
    ex_e = build_decoded_sft_training_example(tok, item_empty, permute=False)
    assert ex_e["target_text"] == "Selected: []\nSufficient: no\nBridge: none"


def test_guard1_selected_line_only_parser_and_bm25_backfill() -> None:
    item = make_synthetic_k20_pool("parse_0", dropout_mode="full", k=20, n_hops=2)
    cands = [c["formatted"] for c in item["candidates"]]

    raw_out = (
        "Selected: [12, 4, 12, 99]\n"
        "Sufficient: no\n"
        "Bridge: 1998, World Cup 2, Apollo 11"
    )
    parsed = parse_decoded_sft_output(raw_out, item["question"], cands)
    assert parsed["parse_valid"] is True
    assert parsed["decoded_selected"] == [11, 3]
    assert parsed["selected_dynamic"] == [11, 3]
    assert parsed["decoded_sufficient"] == 0
    assert parsed["scores"][11] == 20.0
    assert parsed["scores"][3] == 19.0
    assert len(set(parsed["scores"])) == 20
    assert all(w not in ("none", "the", "of") for w, _ in parsed["bridge_terms"])
    assert math.isclose(sum(w for _, w in parsed["bridge_terms"]), 1.0, rel_tol=1e-6)

    parsed_one = parse_decoded_sft_output("Selected: [7]\nSufficient: yes\nBridge: none", item["question"], cands)
    assert parsed_one["decoded_selected"] == [6]
    assert len(parsed_one["selected_dynamic"]) == 2
    assert parsed_one["selected_dynamic"][0] == 6
    assert parsed_one["decoded_sufficient"] == 1
    assert parsed_one["bridge_terms"] == []
    assert extract_bridge_terms_from_text("none") == []


def test_guard2_real_qwen35_bpe_yes_no_variants_and_eos_never_stops_on_newline() -> None:
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", trust_remote_code=True, local_files_only=True)
    except Exception as exc:
        pytest.skip(f"Local Qwen3.5-0.8B tokenizer cache unavailable offline: {exc}")
    stop_ids = get_decoded_sft_stop_ids(tok)
    nl_ids = tok.encode("\n", add_special_tokens=False)
    assert len(stop_ids) >= 1
    assert all(nid not in stop_ids for nid in nl_ids), "Decoded-SFT must NEVER stop on newline \\n!"

    yes_ids, no_ids = get_yes_no_bpe_token_ids(tok)
    assert len(yes_ids) >= 2 and len(no_ids) >= 2, f"Expected multi-variant BPE yes/no IDs: {yes_ids}, {no_ids}"
    assert set(yes_ids).isdisjoint(set(no_ids))

    sp_yes_id = tok.encode(" yes", add_special_tokens=False)[0]
    sp_no_id = tok.encode(" no", add_special_tokens=False)[0]
    logits = torch.full((int(tok.vocab_size),), -20.0)
    logits[sp_yes_id] = 2.0
    logits[sp_no_id] = 0.0
    p_s = compute_bpe_yes_no_prob(logits, yes_ids, no_ids)
    expected = math.exp(2.0) / (math.exp(2.0) + 1.0)
    assert p_s == pytest.approx(expected, abs=1e-4)

    target_tokens = tok.encode("Selected: [3, 9]\nSufficient: yes\nBridge: none", add_special_tokens=False)
    eos_id = int(next(iter(stop_ids)))
    script = list(target_tokens) + [eos_id]

    class _ScriptedLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.step = 0

        def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
            vocab_n = max(int(tok.vocab_size), max(script) + 1, 248320)
            logits = torch.full((1, 1, vocab_n), -20.0)
            tok_id = script[min(self.step, len(script) - 1)]
            logits[0, 0, tok_id] = 4.0
            if tok_id == sp_yes_id:
                logits[0, 0, sp_no_id] = 2.0
            self.step += 1
            return SimpleNamespace(logits=logits, past_key_values=("kv",))

    pred_model = DecodedSFTPredictor(
        model=_ScriptedLM(),
        tokenizer=tok,
        config=DecodedSFTConfig(max_new_tokens=48),
        device="cpu",
    )
    item = make_synthetic_k20_pool("bpe_0", dropout_mode="full", k=20)
    out = pred_model.predict_pool(item["question"], [c["formatted"] for c in item["candidates"]])
    assert out["parse_valid"] is True
    assert out["decoded_selected"] == [2, 8]
    assert out["decoded_sufficient"] == 1
    assert out["p_sufficient_from_bpe"] is True
    assert out["p_sufficient"] == pytest.approx(math.exp(4.0) / (math.exp(4.0) + math.exp(2.0)), abs=1e-4)
    assert out["gen_tokens"] == len(target_tokens)


def test_masked_ce_exact_equivalence_trainer_e2e_and_locks(tmp_path: Path) -> None:
    torch.manual_seed(42)
    tok = MockOffsetTokenizer(vocab_size=256)
    lm = make_tiny_qwen35_lm(num_hidden_layers=4, full_attn_every=4, hidden_size=32, intermediate_size=64)

    items = [
        make_synthetic_k20_pool("sft_0", dropout_mode="full", k=20, n_hops=2),
        make_synthetic_k20_pool("sft_1", dropout_mode="drop_1_hop", k=20, n_hops=3),
    ]
    ex0 = build_decoded_sft_training_example(tok, items[0], permute=False)
    batch = collate_decoded_sft_batch([ex0], pad_token_id=0)

    loss_fast, n_valid = compute_masked_sft_ce_loss(
        lm, batch["input_ids"], batch["attention_mask"], batch["labels"]
    )
    full_logits = lm(input_ids=batch["input_ids"], use_cache=False, return_dict=True).logits
    loss_ref = F.cross_entropy(
        full_logits[:, :-1, :].float().reshape(-1, full_logits.shape[-1]),
        batch["labels"][:, 1:].reshape(-1),
        ignore_index=-100,
    )
    assert n_valid == ex0["target_len"]
    assert float(loss_fast.item()) == pytest.approx(float(loss_ref.item()), abs=1e-5)

    cfg = DecodedSFTTrainConfig(
        seed=42, epochs=1, micro_batch_size=1, grad_accum_steps=2, log_every=1, max_steps=1
    )
    mcfg = DecodedSFTConfig(model_id="tiny-sft", attn_implementation="eager")
    with pytest.raises(ValueError, match="Schedule SHA-256 parity mismatch"):
        train_decoded_sft(
            lm, tok, items, tmp_path / "bad_sha", cfg, mcfg, expected_schedule_sha_prefix="deadbeef"
        )

    summary = train_decoded_sft(lm, tok, items, tmp_path / "ok_run", cfg, mcfg)
    assert summary["opt_steps"] == 1
    assert summary["last_log"]["grad_norm_l0"] > 0.0
    assert summary["last_log"]["grad_norm_last"] > 0.0
    assert (Path(summary["checkpoint_dir"]) / "decoded_sft_config.json").is_file()

    bad_res = make_synthetic_k20_pool(next(iter(get_reserve_half2_ids())), k=20)
    with pytest.raises(ReserveHalf2LockError):
        train_decoded_sft(lm, tok, [bad_res], tmp_path / "bad_res", cfg, mcfg)
    bad_swe = make_synthetic_k20_pool(next(iter(get_swe_sealed_ids())), k=20)
    with pytest.raises(SWESealedLockError):
        train_decoded_sft(lm, tok, [bad_swe], tmp_path / "bad_swe", cfg, mcfg)

    try:
        real_sched = load_stage1_training_schedule(seed=42, mix_hotpot_20k=False, expected_k=20)
    except (ImportError, FileNotFoundError, ConnectionError, OSError):
        real_sched = None
    if real_sched is not None:
        assert len(real_sched) == 23938
        real_sha = schedule_fingerprint(real_sched, seed=42, epochs=1, batch_size=1)
        assert real_sha.startswith(EXPECTED_SEED42_SCHEDULE_PREFIX)

    cli = build_decoded_sft_parser().parse_args(["--train", "--eval-dev", "--bench-latency"])
    assert cli.train and cli.eval_dev and cli.bench_latency and cli.lr == pytest.approx(2e-5)
    repo_root = Path(__file__).resolve().parents[1]
    for src_p in (
        repo_root / "src" / "scry" / "models" / "decoded_sft.py",
        repo_root / "src" / "scry" / "train" / "decoded_sft_trainer.py",
        repo_root / "scripts" / "train_eval_decoded_sft.py",
    ):
        txt = src_p.read_text(encoding="utf-8")
        assert "unseal_stage3_reserve_half2" not in txt
        assert "unseal_swe" not in txt.lower()
