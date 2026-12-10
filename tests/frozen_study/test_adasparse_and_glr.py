from __future__ import annotations

import numpy as np
import pytest

from scry.frozen_study.retrieval.adasparse import (
    build_adasparse_pruned_bm25_terms,
    build_classic_tfidf_prf_terms,
    extract_adasparse_kept,
)
from scry.frozen_study.retrieval.bm25 import FastSparseBM25, search_bm25_topL_scores
from scry.frozen_study.retrieval.fusion import fuse_shafer76_ds_with_rel
from scry.frozen_study.retrieval.glr import (
    decode_glr_text_span_multi,
    decode_glr_viterbi_span_1d,
    decode_glr_viterbi_span_multi,
    extract_word_snapped_span,
)
from scry.frozen_study.retrieval.prompts import (
    build_bridge_prompt,
    build_qa_prompt,
    build_search_query_prompt,
    compute_em_and_f1,
)


def _char_spans_for_words(text: str) -> list[tuple[int, int]]:
    spans = []
    i = 0
    for tok in text.split(" "):
        start = text.index(tok, i)
        spans.append((start, start + len(tok)))
        i = start + len(tok)
    return spans


def test_bm25_search_and_exclude() -> None:
    docs = [
        "Christopher Nolan directed Inception in 2010.",
        "Edinburgh is the capital of Scotland.",
        "Alexander Graham Bell was born in Edinburgh Scotland.",
        "James Cameron directed Titanic and married Suzy Amis.",
    ]
    bm25 = FastSparseBM25(docs, verbose=False)
    top = bm25.search_text_topk("Edinburgh capital Scotland", k=2)
    assert top[0] == 1
    top_ex = bm25.search_text_topk("Edinburgh capital Scotland", k=2, exclude=[1])
    assert 1 not in top_ex
    assert top_ex[0] == 2


def test_glr_viterbi_recovers_injected_span() -> None:
    p1 = "The movie Inception was filmed in several countries by director Christopher Nolan in London"
    p2 = "Some unrelated filler sentence about mountains rivers lakes and valleys"
    cs1 = _char_spans_for_words(p1)
    cs2 = _char_spans_for_words(p2)

    a1 = np.full(len(cs1), 0.01, dtype=np.float32)
    a1[10] = 0.45
    a1[11] = 0.40
    a2 = np.full(len(cs2), 0.01, dtype=np.float32)

    bp, ba, bb, score = decode_glr_viterbi_span_multi([a1, a2], tau0=1.5, beta_open=0.5, beta_len=0.05, max_span_len=6)
    assert bp == 0
    assert (ba, bb) == (10, 11)
    assert score > 0.0

    span = decode_glr_text_span_multi([p1, p2], [cs1, cs2], [a1, a2])
    assert span == "Christopher Nolan"

    lp = max(len(a1), len(a2))
    scores = np.full(2 * lp, -10.0, dtype=np.float64)
    mask = np.zeros(2 * lp, dtype=bool)
    scores[: len(a1)] = np.log(a1)
    mask[: len(a1)] = True
    scores[lp : lp + len(a2)] = np.log(a2)
    mask[lp : lp + len(a2)] = True
    p1d, a1d, b1d, _ = decode_glr_viterbi_span_1d(scores, mask, lp=lp)
    assert (p1d, a1d, b1d) == (0, 10, 11)
    assert extract_word_snapped_span(p1, cs1, a1d, b1d) == "Christopher Nolan"


def test_adasparse_and_tfidf_controls() -> None:
    docs = [
        "Inception is a 2010 film directed by Christopher Nolan.",
        "Christopher Nolan was born in Westminster London.",
        "Paris is the capital of France.",
        "Vienna is the capital of Austria.",
    ]
    bm25 = FastSparseBM25(docs, verbose=False)
    q = "Where was the director of Inception born?"
    cs0 = _char_spans_for_words(docs[0])
    attn0 = np.full(len(cs0), 0.01, dtype=np.float32)
    attn0[6] = 0.50
    attn0[7] = 0.45

    kept, _, h_norm = extract_adasparse_kept(q, [docs[0]], [cs0], [attn0], bm25, k_max=8)
    kept_words = [w for w, _ in kept]
    assert "christopher" in kept_words and "nolan" in kept_words
    assert "inception" not in kept_words
    assert len(kept) <= 8
    assert sum(p for _, p in kept) == pytest.approx(1.0, abs=1e-6)
    assert 0.0 <= h_norm <= 1.0

    tw_ada = build_adasparse_pruned_bm25_terms(q, [docs[0]], [cs0], [attn0], bm25)
    assert bm25.search_weighted_topk(tw_ada, k=1, exclude=[0])[0] == 1

    tw_tfidf = build_classic_tfidf_prf_terms(q, [docs[0]], bm25, beta_sparse=6.0, k_max=8)
    assert len(tw_tfidf) > 0


def test_shafer_ds_fusion_and_em_prompts() -> None:
    res1 = [(10, 12.0), (20, 8.0), (30, 2.0)]
    res2 = [(20, 11.0), (10, 10.5), (40, 1.0)]
    fused, r1, r2 = fuse_shafer76_ds_with_rel(res1, res2, tau=2.0)
    assert 0.05 <= r1 <= 0.95
    assert 0.05 <= r2 <= 0.95
    assert fused[0][0] in (10, 20)

    em, f1 = compute_em_and_f1("Answer: The Edinburgh.", ["Edinburgh"])
    assert em == 1 and f1 == 1.0
    em2, f12 = compute_em_and_f1("Christopher Nolan", ["Nolan"])
    assert em2 == 0 and f12 == pytest.approx(2.0 / 3.0, abs=1e-6)

    assert "Reference passages:" in build_qa_prompt("D2b", "Who?", ["P1"])
    assert "Intermediate entity:" in build_bridge_prompt("Who?", ["P1"])
    assert "Search query:" in build_search_query_prompt("Who?", ["P1"])
