from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from scry.data.locks import (
    assert_constant_pool_size,
    assert_no_id_overlap,
    assert_pool_no_reserve_half2,
    assert_zero_gold_paragraph_overlap,
    extract_gold_paragraph_fingerprints,
)
from scry.data.open_corpus import get_data_cache_dir
from scry.data.pools import (
    _build_corpus_and_bm25_from_items,
    apply_constant_k_hop_dropout,
    build_musique_1hop_calibration,
    load_hotpotqa_train_20k,
    load_musique_pools,
)


def schedule_digest(items: Sequence[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for it in items:
        rec = f"{it['item_id']}|{it['dropout_mode']}|{it['gold_indices']}|{it['sufficient']}\n"
        h.update(rec.encode("utf-8"))
    return h.hexdigest()


def build_stage1_training_schedule(
    seed: int = 42,
    mix_hotpot_20k: bool = False,
    n_1hop_calibration: int = 4000,
    target_k: int = 20,
    cache_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    cdir = Path(cache_dir) if cache_dir else get_data_cache_dir("schedules")
    tag = "mix_hp20k" if mix_hotpot_20k else "musique_only"
    cpath = cdir / f"stage1_schedule_{tag}_1hop{n_1hop_calibration}_k{target_k}_seed{seed}.json"

    msq_dev = load_musique_pools(split="validation", seed=42, target_k=target_k)
    if cpath.exists():
        items = json.loads(cpath.read_text(encoding="utf-8"))
        assert_pool_no_reserve_half2(items, context=f"stage1_schedule:{tag}:seed{seed}")
        assert_constant_pool_size(items, expected_k=target_k, context=f"stage1_schedule:{tag}:seed{seed}")
        assert_no_id_overlap(
            [it["item_id"] for it in items],
            [it["item_id"] for it in msq_dev],
            label_a="stage1_train",
            label_b="musique_dev",
        )
        assert_zero_gold_paragraph_overlap(items, msq_dev, context=f"stage1_schedule:{tag}:seed{seed}_vs_msq_dev")
        return items

    msq_train = load_musique_pools(split="train", seed=42, target_k=target_k)
    _, dev_gold_texts = extract_gold_paragraph_fingerprints(msq_dev)

    msq_corpus, msq_bm25 = _build_corpus_and_bm25_from_items(msq_train, only_distractors=True)

    msq_dropped = apply_constant_k_hop_dropout(
        items=msq_train,
        backfill_bm25=msq_bm25,
        backfill_corpus=msq_corpus,
        seed=seed,
        p_full=0.50,
        p_drop1=0.35,
        p_dropall=0.15,
        target_k=target_k,
        forbidden_texts=dev_gold_texts,
    )

    cal_1hop = build_musique_1hop_calibration(
        musique_train_items=msq_train,
        musique_dev_items=msq_dev,
        n_items=n_1hop_calibration,
        seed=seed,
        target_k=target_k,
        backfill_corpus=msq_corpus,
        backfill_bm25=msq_bm25,
    )

    combined: List[Dict[str, Any]] = list(msq_dropped) + list(cal_1hop)

    if mix_hotpot_20k:
        hp_train_raw, _ = load_hotpotqa_train_20k(seed=42, n_items=20000, target_k=target_k)
        dev_gold_pairs, _ = extract_gold_paragraph_fingerprints(msq_dev)
        hp_train = []
        for it in hp_train_raw:
            it_pairs, it_texts = extract_gold_paragraph_fingerprints([it])
            if (it_pairs & dev_gold_pairs) or (it_texts & dev_gold_texts):
                continue
            hp_train.append(it)
        hp_corpus, hp_bm25 = _build_corpus_and_bm25_from_items(hp_train, only_distractors=True)
        hp_dropped = apply_constant_k_hop_dropout(
            items=hp_train,
            backfill_bm25=hp_bm25,
            backfill_corpus=hp_corpus,
            seed=seed + 3001,
            p_full=0.50,
            p_drop1=0.35,
            p_dropall=0.15,
            target_k=target_k,
            forbidden_texts=dev_gold_texts,
        )
        combined.extend(hp_dropped)

    rng = random.Random(seed)
    rng.shuffle(combined)

    assert_pool_no_reserve_half2(combined, context=f"stage1_schedule:{tag}:seed{seed}")
    assert_constant_pool_size(combined, expected_k=target_k, context=f"stage1_schedule:{tag}:seed{seed}")
    assert_no_id_overlap(
        [it["item_id"] for it in combined],
        [it["item_id"] for it in msq_dev],
        label_a="stage1_train",
        label_b="musique_dev",
    )
    assert_zero_gold_paragraph_overlap(
        combined, msq_dev, context=f"stage1_schedule:{tag}:seed{seed}_vs_msq_dev"
    )

    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(combined), encoding="utf-8")
    return combined


def summarize_schedule(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "n_total": len(items),
        "by_dataset": dict(Counter(it["dataset"] for it in items)),
        "by_dropout_mode": dict(Counter(it["dropout_mode"] for it in items)),
        "by_sufficient": dict(Counter(int(it["sufficient"]) for it in items)),
        "by_n_hops": dict(Counter(int(it["n_hops"]) for it in items)),
        "pool_sizes": dict(Counter(len(it["candidates"]) for it in items)),
        "digest_sha256": schedule_digest(items),
    }
