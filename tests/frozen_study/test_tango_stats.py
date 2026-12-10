from __future__ import annotations

import json

import numpy as np
import pytest

from scry.frozen_study.config import get_results_dir, load_json_artifact
from scry.frozen_study.stats.noninferiority import (
    compute_auroc,
    invert_tango_bound,
    paired_binary_noninferiority,
    paired_nll_noninferiority,
    tango_score_z,
)


def test_tango_symmetry_and_monotonicity() -> None:
    n, b10, b01 = 500, 30, 55
    z_pos = tango_score_z(n, b10, b01, 0.02)
    z_neg = tango_score_z(n, b01, b10, -0.02)
    assert z_pos == pytest.approx(-z_neg, abs=1e-9)

    zs = [tango_score_z(n, b10, b01, d) for d in (-0.1, 0.0, 0.05, 0.1)]
    assert zs == sorted(zs, reverse=True)

    lo = invert_tango_bound(n, b10, b01, +1.959963984540054)
    hi = invert_tango_bound(n, b10, b01, -1.959963984540054)
    assert lo < (b01 - b10) / n < hi


def test_paired_binary_noninferiority_decisions() -> None:
    ref = [1] * 40 + [0] * 60
    cand_better = [1] * 40 + [1] * 25 + [0] * 35
    res = paired_binary_noninferiority(ref, cand_better, margin_pp=2.0)
    assert res["diff_pp"] == pytest.approx(25.0, abs=1e-3)
    assert res["tango_95_ci_pp"][0] > 0.0
    assert res["noninferior_at_margin"] is True

    res_eq = paired_binary_noninferiority(ref, ref, margin_pp=3.0)
    assert res_eq["diff_pp"] == 0.0
    assert res_eq["b10_losses"] == 0 and res_eq["b01_gains"] == 0
    assert res_eq["tango_95_ci_pp"][0] == pytest.approx(-res_eq["tango_95_ci_pp"][1], abs=1e-3)


def test_paired_nll_noninferiority() -> None:
    ref = [2.0, 2.1, 1.9, 2.05, 1.95] * 20
    cand = [x + 0.001 for x in ref]
    w = [100] * len(ref)
    out = paired_nll_noninferiority(ref, cand, w, margin_nats=0.010)
    assert out["delta_nll_nats"] == pytest.approx(0.001, abs=1e-6)
    assert out["noninferior_at_margin"] is True


def test_compute_auroc_exact_and_ties() -> None:
    assert compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert compute_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert compute_auroc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert compute_auroc([1, 1, 1], [0.1, 0.2, 0.3]) == 0.5


def test_wave3_qwen4b_primary_endpoint_recomputation() -> None:
    d = load_json_artifact(get_results_dir("wave3") / "wave3_2wiki_sealed_qwen35_4b.json")
    prim = d["arms"]["live_1stream_adasparse_k8"]
    for base in ("whole_top1", "ctrl_tfidf_prf_k8", "gen_bridge_3shot", "gen_bridge_3shot_w4", "gen_query_w4"):
        tc = paired_binary_noninferiority(d["arms"][base]["chain_hits"], prim["chain_hits"], margin_pp=0.0)
        assert tc["tango_95_ci_pp"][0] > 0.0
        assert tc["diff_pp"] == pytest.approx(d["tango_chain_vs_prim"][base]["diff_pp"], abs=1e-3)
