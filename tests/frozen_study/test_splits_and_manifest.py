from __future__ import annotations

import hashlib
import json

import torch

from scry.frozen_study.config import (
    BUNDLED_WEIGHT_FILES,
    PREREGISTERED_WEIGHT_SHA256,
    WAVE3_MODEL_TAGS,
    get_artifacts_dir,
    get_results_dir,
    load_json_artifact,
    resolve_split_manifest_path,
    resolve_weight_path,
    sha256_file,
)
from scry.frozen_study.prefill.probes import load_verified_head_weights


def test_sha256_manifest_and_file_size_limit() -> None:
    art = get_artifacts_dir()
    manifest = json.loads((art / "SHA256SUMS.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    assert len(files) >= 50

    for rel, info in files.items():
        p = art / rel
        assert p.exists(), f"Missing artifact: {rel}"
        assert p.stat().st_size == info["bytes"]
        assert p.stat().st_size < 15 * 1024 * 1024, f"Artifact exceeds 15 MB GitHub limit: {rel}"
        assert sha256_file(p) == info["sha256"], f"SHA-256 mismatch on {rel}"


def test_bundled_frozen_probes_load_and_match_dimensions() -> None:
    expected_heads = {
        "qwen35_0.8b": 48,
        "qwen35_2b": 48,
        "qwen35_4b": 128,
        "qwen35_9b": 128,
        "llama31_8b": 1024,
        "mistral7b_v03": 1024,
    }
    for mtag, exp_h in expected_heads.items():
        p = resolve_weight_path(mtag, verify_sha256=True)
        assert p.name == BUNDLED_WEIGHT_FILES[mtag]
        hm, digest = load_verified_head_weights(mtag, verify_sha256=True)
        if mtag in PREREGISTERED_WEIGHT_SHA256:
            assert digest == PREREGISTERED_WEIGHT_SHA256[mtag]
        assert int(hm["w"].numel()) == exp_h


def test_hermetic_wave3_split_disjointness() -> None:
    split_p = resolve_split_manifest_path("wave3_2wiki_split_ids.json")
    rec = json.loads(split_p.read_text(encoding="utf-8"))
    dev = rec["dev_1500_ids"]
    conf = rec["confirm_half1_ids"]
    res = rec["reserve_half2_ids"]

    assert len(dev) == 1500 and len(set(dev)) == 1500
    assert len(conf) == 2642 and len(set(conf)) == 2642
    assert len(res) == 2643 and len(set(res)) == 2643
    assert set(dev).isdisjoint(conf)
    assert set(dev).isdisjoint(res)
    assert set(conf).isdisjoint(res)

    for k, ids in (("dev_1500_ids", dev), ("confirm_half1_ids", conf), ("reserve_half2_ids", res)):
        assert hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest() == rec["sha256"][k]

    for mtag in WAVE3_MODEL_TAGS:
        d = load_json_artifact(get_results_dir("wave3") / f"wave3_2wiki_sealed_{mtag}.json")
        assert d["reserve_half2_touched"] is False
        assert d["n_confirm_half1"] == 2642
        assert d["reserve_half2_count"] == 2643
