from __future__ import annotations

import copy
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from scry.data.bm25 import STOPWORDS, FastSparseBM25, bm25_tokenize
from scry.data.locks import (
    assert_constant_pool_size,
    assert_no_id_overlap,
    assert_no_reserve_half2,
    assert_pool_no_reserve_half2,
    assert_zero_gold_paragraph_overlap,
    extract_gold_paragraph_fingerprints,
)
from scry.data.open_corpus import (
    format_passage,
    get_2wiki_dev_slice,
    get_data_cache_dir,
    load_2wiki_dev_open_corpus_bank,
    norm_title,
)


def _deterministic_rng(seed: int, key: str) -> random.Random:
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def _norm_para_key(title: str, text: str) -> Tuple[str, str]:
    t = re.sub(r"\s+", " ", str(title or "").strip().lower())
    b = re.sub(r"\s+", " ", str(text or "").strip().lower())
    return t, b


def _extract_target_terms(text: str) -> List[str]:
    terms = [t for t in bm25_tokenize(text) if t not in STOPWORDS and len(t) > 1]
    return list(dict.fromkeys(terms))


def _find_span_offsets(formatted_passage: str, mention: str) -> Tuple[int, int]:
    m_clean = str(mention or "").strip()
    if len(m_clean) < 2:
        return -1, -1
    low_p = formatted_passage.lower()
    low_m = m_clean.lower()
    pos = low_p.find(low_m)
    if pos < 0:
        m_noparen = re.sub(r"\s*\([^)]*\)\s*$", "", m_clean).strip()
        if len(m_noparen) >= 3 and m_noparen.lower() != low_m:
            pos = low_p.find(m_noparen.lower())
            if pos >= 0:
                m_clean = m_noparen
    if pos < 0:
        return -1, -1
    return int(pos), int(pos + len(m_clean))


def _recompute_bridge_spans(
    candidates: Sequence[Dict[str, Any]],
    hop_bridge_info: Sequence[Tuple[int, str, str]],
) -> List[Dict[str, Any]]:
    hop_to_cidx: Dict[int, int] = {}
    for ci, c in enumerate(candidates):
        if c.get("is_gold") and c.get("hop_idx") is not None:
            hop_to_cidx[int(c["hop_idx"])] = ci

    spans: List[Dict[str, Any]] = []
    for hop_idx, b_ans, next_title in hop_bridge_info:
        if hop_idx not in hop_to_cidx:
            continue
        ci = hop_to_cidx[hop_idx]
        fmt = str(candidates[ci]["formatted"])
        cs, ce = _find_span_offsets(fmt, b_ans)
        if cs < 0 and next_title:
            cs, ce = _find_span_offsets(fmt, next_title)
        t_terms = _extract_target_terms(f"{b_ans} {next_title}")
        spans.append(
            {
                "cand_idx": int(ci),
                "hop_idx": int(hop_idx),
                "answer": str(b_ans),
                "char_start": int(cs),
                "char_end": int(ce),
                "target_terms": t_terms,
            }
        )
    return spans


def _finalize_item(
    item_id: str,
    dataset: str,
    question: str,
    answer: str,
    aliases: Sequence[str],
    n_hops: int,
    candidates: List[Dict[str, Any]],
    hop_bridge_info: Sequence[Tuple[int, str, str]],
    dropout_mode: str = "full",
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    gold_indices = [i for i, c in enumerate(candidates) if c.get("is_gold")]
    gold_with_hop = [
        (int(c["hop_idx"]), i)
        for i, c in enumerate(candidates)
        if c.get("is_gold") and c.get("hop_idx") is not None
    ]
    gold_with_hop.sort(key=lambda x: x[0])
    gold_hop_order = [i for _, i in gold_with_hop]
    sufficient = 1 if len(gold_indices) == int(n_hops) and int(n_hops) > 0 else 0
    bridge_answers = [str(b_ans) for _, b_ans, _ in hop_bridge_info if str(b_ans).strip()]
    bridge_spans = _recompute_bridge_spans(candidates, hop_bridge_info)
    out_meta = dict(meta or {})
    out_meta["_hop_bridge_info"] = [[int(h), str(a), str(nt)] for h, a, nt in hop_bridge_info]
    return {
        "item_id": str(item_id),
        "dataset": str(dataset),
        "question": str(question).strip(),
        "answer": str(answer).strip(),
        "aliases": list(dict.fromkeys([str(answer).strip()] + [str(a).strip() for a in aliases if str(a).strip()])),
        "n_hops": int(n_hops),
        "candidates": candidates,
        "gold_indices": gold_indices,
        "gold_hop_order": gold_hop_order,
        "sufficient": int(sufficient),
        "dropout_mode": str(dropout_mode),
        "bridge_answers": bridge_answers,
        "bridge_spans": bridge_spans,
        "meta": out_meta,
    }


def _select_backfill_distractors(
    question: str,
    need: int,
    existing_keys: Set[Tuple[str, str]],
    forbidden_titles: Set[str],
    forbidden_texts: Set[str],
    bm25: FastSparseBM25,
    corpus: Sequence[Dict[str, str]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    if need <= 0:
        return []
    top_ids = bm25.search_text_topk(question, k=min(len(corpus), max(60, need * 12)))
    picked: List[Dict[str, Any]] = []
    for doc_id in top_ids:
        if len(picked) >= need:
            break
        c = corpus[doc_id]
        t, txt = c["title"], c["text"]
        k_pair = _norm_para_key(t, txt)
        nt = norm_title(t)
        if k_pair in existing_keys:
            continue
        if nt and nt in forbidden_titles:
            continue
        if k_pair[1] in forbidden_texts:
            continue
        existing_keys.add(k_pair)
        picked.append(
            {
                "cid": f"bm25_{doc_id}",
                "title": t,
                "text": txt,
                "formatted": format_passage(t, txt),
                "is_gold": False,
                "hop_idx": None,
            }
        )
    attempts = 0
    while len(picked) < need and attempts < len(corpus):
        doc_id = rng.randrange(len(corpus))
        attempts += 1
        c = corpus[doc_id]
        t, txt = c["title"], c["text"]
        k_pair = _norm_para_key(t, txt)
        nt = norm_title(t)
        if k_pair in existing_keys or (nt and nt in forbidden_titles) or (k_pair[1] in forbidden_texts):
            continue
        existing_keys.add(k_pair)
        picked.append(
            {
                "cid": f"bm25_fb_{doc_id}",
                "title": t,
                "text": txt,
                "formatted": format_passage(t, txt),
                "is_gold": False,
                "hop_idx": None,
            }
        )
    return picked


def _build_corpus_and_bm25_from_items(
    items: Sequence[Dict[str, Any]],
    only_distractors: bool = False,
) -> Tuple[List[Dict[str, str]], FastSparseBM25]:
    seen: Set[Tuple[str, str]] = set()
    corpus: List[Dict[str, str]] = []
    formatted_docs: List[str] = []
    for it in items:
        for c in it["candidates"]:
            if only_distractors and c.get("is_gold"):
                continue
            k = _norm_para_key(c["title"], c["text"])
            if k not in seen:
                seen.add(k)
                corpus.append({"title": c["title"], "text": c["text"]})
                formatted_docs.append(c["formatted"])
    return corpus, FastSparseBM25(formatted_docs, verbose=False)


def load_musique_pools(
    split: str = "validation",
    seed: int = 42,
    target_k: int = 20,
    cache_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    assert split in ("train", "validation"), f"Unsupported MuSiQue split: {split}"
    cdir = Path(cache_dir) if cache_dir else get_data_cache_dir("pools")
    cpath = cdir / f"musique_{split}_k{target_k}_seed{seed}.json"
    if cpath.exists():
        items = json.loads(cpath.read_text(encoding="utf-8"))
        assert_pool_no_reserve_half2(items, context=f"musique_{split}_cached")
        assert_constant_pool_size(items, expected_k=target_k, context=f"musique_{split}_cached")
        return items

    from datasets import load_dataset

    ds = load_dataset("dgslibisey/MuSiQue")[split]
    dataset_name = "musique_train" if split == "train" else "musique_dev"

    need_pad_any = any(len(r.get("paragraphs") or []) < target_k for r in ds)
    pad_corpus: List[Dict[str, str]] = []
    pad_bm25: Optional[FastSparseBM25] = None
    if need_pad_any:
        seen_p: Set[Tuple[str, str]] = set()
        pad_docs: List[str] = []
        for r in ds:
            for p in r.get("paragraphs") or []:
                if p.get("is_supporting"):
                    continue
                t, txt = str(p["title"]).strip(), str(p["paragraph_text"]).strip()
                k = _norm_para_key(t, txt)
                if k not in seen_p:
                    seen_p.add(k)
                    pad_corpus.append({"title": t, "text": txt})
                    pad_docs.append(format_passage(t, txt))
        pad_bm25 = FastSparseBM25(pad_docs, verbose=False)

    items: List[Dict[str, Any]] = []
    for row in ds:
        if not row.get("answerable", True):
            continue
        iid = str(row["id"])
        paras = row.get("paragraphs") or []
        decomp = row.get("question_decomposition") or []
        n_hops = len(decomp)
        if n_hops < 2:
            continue

        para_idx_to_hop: Dict[int, int] = {}
        hop_titles: Dict[int, str] = {}
        for h_idx, step in enumerate(decomp):
            p_sup = step.get("paragraph_support_idx")
            if p_sup is not None:
                p_sup_int = int(p_sup)
                para_idx_to_hop[p_sup_int] = h_idx
                if 0 <= p_sup_int < len(paras):
                    hop_titles[h_idx] = str(paras[p_sup_int]["title"]).strip()

        hop_bridge_info: List[Tuple[int, str, str]] = []
        for h_idx in range(n_hops - 1):
            b_ans = str(decomp[h_idx].get("answer", "")).strip()
            nxt_t = hop_titles.get(h_idx + 1, "")
            hop_bridge_info.append((h_idx, b_ans, nxt_t))

        cands: List[Dict[str, Any]] = []
        existing_keys: Set[Tuple[str, str]] = set()
        gold_titles: Set[str] = set()
        for p in paras:
            p_idx = int(p["idx"])
            t = str(p["title"]).strip()
            txt = str(p["paragraph_text"]).strip()
            is_gold = bool(p.get("is_supporting", False)) or (p_idx in para_idx_to_hop)
            hop_idx = para_idx_to_hop.get(p_idx)
            if is_gold:
                gold_titles.add(norm_title(t))
            existing_keys.add(_norm_para_key(t, txt))
            cands.append(
                {
                    "cid": f"{iid}_p{p_idx}",
                    "title": t,
                    "text": txt,
                    "formatted": format_passage(t, txt),
                    "is_gold": is_gold,
                    "hop_idx": hop_idx,
                }
            )

        rng = _deterministic_rng(seed, iid)
        if len(cands) < target_k:
            assert pad_bm25 is not None
            extra = _select_backfill_distractors(
                question=str(row["question"]),
                need=target_k - len(cands),
                existing_keys=existing_keys,
                forbidden_titles=gold_titles,
                forbidden_texts=set(),
                bm25=pad_bm25,
                corpus=pad_corpus,
                rng=rng,
            )
            cands.extend(extra)
        elif len(cands) > target_k:
            golds = [c for c in cands if c["is_gold"]]
            dists = [c for c in cands if not c["is_gold"]]
            cands = golds + dists[: max(0, target_k - len(golds))]

        rng.shuffle(cands)

        extra_meta: Dict[str, Any] = {}
        if split == "train" and len(decomp) >= 1:
            d0 = decomp[0]
            extra_meta["hop0_question"] = str(d0.get("question", "")).strip()
            extra_meta["hop0_answer"] = str(d0.get("answer", "")).strip()

        items.append(
            _finalize_item(
                item_id=iid,
                dataset=dataset_name,
                question=str(row["question"]),
                answer=str(row["answer"]),
                aliases=list(row.get("answer_aliases") or []),
                n_hops=n_hops,
                candidates=cands,
                hop_bridge_info=hop_bridge_info,
                dropout_mode="full",
                meta=extra_meta,
            )
        )

    assert_pool_no_reserve_half2(items, context=f"musique_{split}")
    assert_constant_pool_size(items, expected_k=target_k, context=f"musique_{split}")
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(items), encoding="utf-8")
    return items


def _clean_subquestion(q: str) -> str:
    q = str(q).strip()
    if ">>" in q:
        parts = [p.strip() for p in q.split(">>", 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            return f"What is {parts[1]} of {parts[0]}?"
    if q and not q.endswith("?"):
        q = q + "?"
    return q


def build_musique_1hop_calibration(
    musique_train_items: Sequence[Dict[str, Any]],
    musique_dev_items: Sequence[Dict[str, Any]],
    n_items: int = 4000,
    seed: int = 42,
    target_k: int = 20,
    backfill_corpus: Optional[Sequence[Dict[str, str]]] = None,
    backfill_bm25: Optional[FastSparseBM25] = None,
) -> List[Dict[str, Any]]:
    dev_gold_pairs, dev_gold_texts = extract_gold_paragraph_fingerprints(musique_dev_items)

    if backfill_corpus is None or backfill_bm25 is None:
        backfill_corpus, backfill_bm25 = _build_corpus_and_bm25_from_items(
            musique_train_items, only_distractors=True
        )

    natural_cands: List[Dict[str, Any]] = []
    kb_cands: List[Dict[str, Any]] = []
    for it in musique_train_items:
        q0_raw = str((it.get("meta") or {}).get("hop0_question", "")).strip()
        a0 = str((it.get("meta") or {}).get("hop0_answer", "")).strip()
        if not q0_raw or not a0 or "#" in q0_raw:
            continue
        if not it.get("gold_hop_order"):
            continue
        hop0_c = it["candidates"][it["gold_hop_order"][0]]
        kp = _norm_para_key(hop0_c["title"], hop0_c["text"])
        if kp in dev_gold_pairs or kp[1] in dev_gold_texts:
            continue
        if ">>" not in q0_raw:
            natural_cands.append(it)
        else:
            kb_cands.append(it)

    rng_sel = random.Random(seed + 10007)
    rng_sel.shuffle(natural_cands)
    rng_sel.shuffle(kb_cands)
    ordered_src = (natural_cands + kb_cands)[:n_items]
    if len(ordered_src) < n_items:
        raise RuntimeError(
            f"Only {len(ordered_src)} eligible MuSiQue-train 1-hop items found (requested {n_items})"
        )

    n_pos = n_items // 2
    out_items: List[Dict[str, Any]] = []
    for idx, src in enumerate(ordered_src):
        is_positive = idx < n_pos
        q0 = _clean_subquestion(str(src["meta"]["hop0_question"]))
        a0 = str(src["meta"]["hop0_answer"]).strip()
        hop0_idx = int(src["gold_hop_order"][0])
        hop0_c = copy.deepcopy(src["candidates"][hop0_idx])
        hop0_c["is_gold"] = True
        hop0_c["hop_idx"] = 0

        non_golds = [copy.deepcopy(c) for c in src["candidates"] if not c.get("is_gold")]
        for ng in non_golds:
            ng["is_gold"] = False
            ng["hop_idx"] = None

        gold_titles = {norm_title(c["title"]) for c in src["candidates"] if c.get("is_gold")}
        existing_keys = {_norm_para_key(c["title"], c["text"]) for c in non_golds}
        existing_keys.add(_norm_para_key(hop0_c["title"], hop0_c["text"]))

        iid = f"msq1hop_{'pos' if is_positive else 'neg'}_{src['item_id']}"
        rng = _deterministic_rng(seed, iid)

        if is_positive:
            cands = [hop0_c] + non_golds[: target_k - 1]
            mode = "1hop_pos"
        else:
            cands = list(non_golds[: target_k])
            mode = "1hop_neg"

        if len(cands) < target_k:
            extra = _select_backfill_distractors(
                question=q0,
                need=target_k - len(cands),
                existing_keys=existing_keys,
                forbidden_titles=gold_titles,
                forbidden_texts=dev_gold_texts,
                bm25=backfill_bm25,
                corpus=backfill_corpus,
                rng=rng,
            )
            cands.extend(extra)

        cands = cands[:target_k]
        rng.shuffle(cands)
        out_items.append(
            _finalize_item(
                item_id=iid,
                dataset="musique_1hop_train",
                question=q0,
                answer=a0,
                aliases=[a0],
                n_hops=1,
                candidates=cands,
                hop_bridge_info=[],
                dropout_mode=mode,
                meta={"source_musique_id": src["item_id"]},
            )
        )

    assert_pool_no_reserve_half2(out_items, context="musique_1hop_calibration")
    assert_constant_pool_size(out_items, expected_k=target_k, context="musique_1hop_calibration")
    assert_zero_gold_paragraph_overlap(
        out_items, musique_dev_items, context="musique_1hop_calibration_vs_musique_dev"
    )
    return out_items


def apply_constant_k_hop_dropout(
    items: Sequence[Dict[str, Any]],
    backfill_bm25: FastSparseBM25,
    backfill_corpus: Sequence[Dict[str, str]],
    seed: int = 42,
    p_full: float = 0.50,
    p_drop1: float = 0.35,
    p_dropall: float = 0.15,
    target_k: int = 20,
    forbidden_texts: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    assert abs((p_full + p_drop1 + p_dropall) - 1.0) < 1e-6
    forb_txt = forbidden_texts or set()
    out: List[Dict[str, Any]] = []

    for it in items:
        iid = str(it["item_id"])
        rng = _deterministic_rng(seed, f"dropout:{iid}")
        u = rng.random()
        if u < p_full:
            mode = "full"
        elif u < p_full + p_drop1:
            mode = "drop_1_hop"
        else:
            mode = "drop_all_gold"

        raw_bridge = (it.get("meta") or {}).get("_hop_bridge_info") or []
        hop_bridge_info = [(int(h), str(a), str(nt)) for h, a, nt in raw_bridge]
        cands = [copy.deepcopy(c) for c in it["candidates"]]
        gold_idxs = [i for i, c in enumerate(cands) if c.get("is_gold")]
        gold_titles = {norm_title(cands[i]["title"]) for i in gold_idxs}
        existing_keys = {_norm_para_key(c["title"], c["text"]) for c in cands}

        dropped_hops: List[int] = []
        if mode == "full" or not gold_idxs:
            kept_cands = cands
        elif mode == "drop_1_hop":
            drop_i = rng.choice(gold_idxs)
            if cands[drop_i].get("hop_idx") is not None:
                dropped_hops.append(int(cands[drop_i]["hop_idx"]))
            kept_cands = [c for i, c in enumerate(cands) if i != drop_i]
        else:
            for gi in gold_idxs:
                if cands[gi].get("hop_idx") is not None:
                    dropped_hops.append(int(cands[gi]["hop_idx"]))
            kept_cands = [c for c in cands if not c.get("is_gold")]

        # Backfill dropped gold passages with hard BM25 distractors so pool cardinality never leaks sufficiency.
        need = target_k - len(kept_cands)
        if need > 0:
            extra = _select_backfill_distractors(
                question=str(it["question"]),
                need=need,
                existing_keys=existing_keys,
                forbidden_titles=gold_titles,
                forbidden_texts=forb_txt,
                bm25=backfill_bm25,
                corpus=backfill_corpus,
                rng=rng,
            )
            kept_cands.extend(extra)

        kept_cands = kept_cands[:target_k]
        rng.shuffle(kept_cands)
        meta_copy = dict(it.get("meta") or {})
        meta_copy["dropped_hops"] = dropped_hops
        out.append(
            _finalize_item(
                item_id=iid,
                dataset=str(it["dataset"]),
                question=str(it["question"]),
                answer=str(it["answer"]),
                aliases=list(it.get("aliases") or []),
                n_hops=int(it["n_hops"]),
                candidates=kept_cands,
                hop_bridge_info=hop_bridge_info,
                dropout_mode=mode,
                meta=meta_copy,
            )
        )

    assert_pool_no_reserve_half2(out, context="hop_dropout")
    assert_constant_pool_size(out, expected_k=target_k, context="hop_dropout")
    return out


def build_controlled_sufficiency_eval_pool(
    items: Sequence[Dict[str, Any]],
    seed: int = 12345,
    target_k: int = 20,
) -> List[Dict[str, Any]]:
    assert_pool_no_reserve_half2(items, context="controlled_suff_eval_input")
    corpus, bm25 = _build_corpus_and_bm25_from_items(items, only_distractors=True)
    return apply_constant_k_hop_dropout(
        items=items,
        backfill_bm25=bm25,
        backfill_corpus=corpus,
        seed=seed,
        p_full=0.50,
        p_drop1=0.35,
        p_dropall=0.15,
        target_k=target_k,
    )


def _infer_2hop_order(
    q_str: str,
    t_a: str,
    txt_a: str,
    t_b: str,
    txt_b: str,
) -> Tuple[str, str, str, str, bool]:
    q_norm = norm_title(q_str)
    a_in_q = bool(norm_title(t_a) and norm_title(t_a) in q_norm)
    b_in_q = bool(norm_title(t_b) and norm_title(t_b) in q_norm)
    a_in_b = bool(norm_title(t_a) and norm_title(t_a) in norm_title(txt_b))
    b_in_a = bool(norm_title(t_b) and norm_title(t_b) in norm_title(txt_a))
    if b_in_q and not a_in_q:
        return t_b, txt_b, t_a, txt_a, a_in_b
    if a_in_q and not b_in_q:
        return t_a, txt_a, t_b, txt_b, b_in_a
    if a_in_b and not b_in_a:
        return t_b, txt_b, t_a, txt_a, True
    return t_a, txt_a, t_b, txt_b, b_in_a


def _build_hotpot_pools_from_rows(
    rows: Sequence[Dict[str, Any]],
    corpus: Sequence[Dict[str, str]],
    bm25: FastSparseBM25,
    dataset_name: str,
    seed: int = 42,
    target_k: int = 20,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for ex in rows:
        iid = str(ex["id"])
        q_str = str(ex["question"]).strip()
        ctx = ex["context"]
        t_to_txt = {str(t).strip(): " ".join(s).strip() for t, s in zip(ctx["title"], ctx["sentences"])}
        sf_titles = [str(t).strip() for t in dict.fromkeys(ex["supporting_facts"]["title"]) if str(t).strip() in t_to_txt]
        if len(sf_titles) < 2:
            continue

        t1, txt1, t2, txt2, is_verb = _infer_2hop_order(
            q_str, sf_titles[0], t_to_txt[sf_titles[0]], sf_titles[1], t_to_txt[sf_titles[1]]
        )
        ordered_gold_titles = [t1, t2] + [t for t in sf_titles[2:] if t not in (t1, t2)]
        gold_title_to_hop = {t: h for h, t in enumerate(ordered_gold_titles)}
        gold_norm_set = {norm_title(t) for t in ordered_gold_titles}

        cands: List[Dict[str, Any]] = []
        existing_keys: Set[Tuple[str, str]] = set()
        for t, txt in t_to_txt.items():
            is_g = t in gold_title_to_hop
            existing_keys.add(_norm_para_key(t, txt))
            cands.append(
                {
                    "cid": f"{iid}_{norm_title(t)[:32]}",
                    "title": t,
                    "text": txt,
                    "formatted": format_passage(t, txt),
                    "is_gold": is_g,
                    "hop_idx": gold_title_to_hop.get(t),
                }
            )

        rng = _deterministic_rng(seed, iid)
        need = target_k - len(cands)
        if need > 0:
            extra = _select_backfill_distractors(
                question=q_str,
                need=need,
                existing_keys=existing_keys,
                forbidden_titles=gold_norm_set,
                forbidden_texts=set(),
                bm25=bm25,
                corpus=corpus,
                rng=rng,
            )
            cands.extend(extra)
        cands = cands[:target_k]
        rng.shuffle(cands)

        hop_bridge_info = [(0, t2, t2)] if ex.get("type") == "bridge" else []
        items.append(
            _finalize_item(
                item_id=iid,
                dataset=dataset_name,
                question=q_str,
                answer=str(ex["answer"]).strip(),
                aliases=[str(ex["answer"]).strip()],
                n_hops=len(ordered_gold_titles),
                candidates=cands,
                hop_bridge_info=hop_bridge_info,
                dropout_mode="full",
                meta={"question_type": str(ex.get("type", "")), "is_verbatim_bridge": bool(is_verb)},
            )
        )
    assert_pool_no_reserve_half2(items, context=dataset_name)
    assert_constant_pool_size(items, expected_k=target_k, context=dataset_name)
    return items


def load_hotpotqa_val_500(
    seed: int = 42,
    target_k: int = 20,
    cache_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    cdir = Path(cache_dir) if cache_dir else get_data_cache_dir("pools")
    cpath = cdir / f"hotpotqa_val500_k{target_k}_seed{seed}.json"
    if cpath.exists():
        items = json.loads(cpath.read_text(encoding="utf-8"))
        assert_pool_no_reserve_half2(items, context="hotpotqa_val500_cached")
        assert_constant_pool_size(items, expected_k=target_k, context="hotpotqa_val500_cached")
        return items

    from datasets import load_dataset

    ds_val = load_dataset("hotpotqa/hotpot_qa", "distractor")["validation"]
    seen: Set[Tuple[str, str]] = set()
    corpus: List[Dict[str, str]] = []
    docs: List[str] = []
    for ex in ds_val:
        ctx = ex["context"]
        for t, s in zip(ctx["title"], ctx["sentences"]):
            ts, txts = str(t).strip(), " ".join(s).strip()
            k = _norm_para_key(ts, txts)
            if k not in seen:
                seen.add(k)
                corpus.append({"title": ts, "text": txts})
                docs.append(format_passage(ts, txts))
    bm25 = FastSparseBM25(docs, verbose=False)
    rows = [ds_val[i] for i in range(min(500, len(ds_val)))]
    items = _build_hotpot_pools_from_rows(
        rows=rows,
        corpus=corpus,
        bm25=bm25,
        dataset_name="hotpotqa_val",
        seed=seed,
        target_k=target_k,
    )
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(items), encoding="utf-8")
    return items


def load_hotpotqa_train_20k(
    seed: int = 42,
    n_items: int = 20000,
    target_k: int = 20,
    cache_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Set[str]]:
    cdir = Path(cache_dir) if cache_dir else get_data_cache_dir("pools")
    cpath = cdir / f"hotpotqa_train_{n_items}_k{target_k}_seed{seed}.json"
    tpath = cdir / f"hotpotqa_train_{n_items}_titles_seed{seed}.json"
    if cpath.exists() and tpath.exists():
        items = json.loads(cpath.read_text(encoding="utf-8"))
        titles = set(json.loads(tpath.read_text(encoding="utf-8")))
        assert_pool_no_reserve_half2(items, context="hotpotqa_train_20k_cached")
        assert_constant_pool_size(items, expected_k=target_k, context="hotpotqa_train_20k_cached")
        return items, titles

    from datasets import load_dataset

    ds_tr = load_dataset("hotpotqa/hotpot_qa", "distractor")["train"]
    bridge_idx: List[int] = []
    comp_idx: List[int] = []
    for i, ex in enumerate(ds_tr):
        ctx_titles = set(ex["context"]["title"])
        sf_titles = list(dict.fromkeys(ex["supporting_facts"]["title"]))
        if len(sf_titles) < 2 or not all(t in ctx_titles for t in sf_titles[:2]):
            continue
        if ex.get("type") == "comparison":
            comp_idx.append(i)
        else:
            bridge_idx.append(i)

    rng = random.Random(seed)
    rng.shuffle(bridge_idx)
    rng.shuffle(comp_idx)
    n_comp = min(len(comp_idx), n_items // 4)
    n_bridge = min(len(bridge_idx), n_items - n_comp)
    chosen_idx = sorted(bridge_idx[:n_bridge] + comp_idx[:n_comp])
    rows = [ds_tr[i] for i in chosen_idx]

    seen: Set[Tuple[str, str]] = set()
    corpus: List[Dict[str, str]] = []
    docs: List[str] = []
    train_titles: Set[str] = set()
    for ex in rows:
        ctx = ex["context"]
        for t, s in zip(ctx["title"], ctx["sentences"]):
            ts, txts = str(t).strip(), " ".join(s).strip()
            nt = norm_title(ts)
            if nt:
                train_titles.add(nt)
            k = _norm_para_key(ts, txts)
            if k not in seen:
                seen.add(k)
                corpus.append({"title": ts, "text": txts})
                docs.append(format_passage(ts, txts))
    bm25 = FastSparseBM25(docs, verbose=False)

    items = _build_hotpot_pools_from_rows(
        rows=rows,
        corpus=corpus,
        bm25=bm25,
        dataset_name="hotpotqa_train",
        seed=seed,
        target_k=target_k,
    )
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(items), encoding="utf-8")
    tpath.write_text(json.dumps(sorted(train_titles)), encoding="utf-8")
    return items, train_titles


def get_hotpotqa_train_titles(
    seed: int = 42,
    n_items: int = 20000,
    cache_dir: Optional[Path] = None,
) -> Set[str]:
    cdir = Path(cache_dir) if cache_dir else get_data_cache_dir("pools")
    tpath = cdir / f"hotpotqa_train_{n_items}_titles_seed{seed}.json"
    if tpath.exists():
        return set(json.loads(tpath.read_text(encoding="utf-8")))
    _, titles = load_hotpotqa_train_20k(seed=seed, n_items=n_items, cache_dir=cdir)
    return titles


def load_2wiki_dev_500_1500(
    seed: int = 42,
    target_k: int = 20,
    hotpot_train_titles: Optional[Set[str]] = None,
    cache_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    cdir = Path(cache_dir) if cache_dir else get_data_cache_dir("pools")
    cpath = cdir / f"2wiki_dev_500_1500_k{target_k}_seed{seed}.json"

    if hotpot_train_titles is None:
        hotpot_train_titles = get_hotpotqa_train_titles(seed=42, n_items=20000, cache_dir=cdir)

    if cpath.exists():
        items = json.loads(cpath.read_text(encoding="utf-8"))
        assert_pool_no_reserve_half2(items, context="2wiki_dev_500_1500_cached")
        assert_constant_pool_size(items, expected_k=target_k, context="2wiki_dev_500_1500_cached")
        for it in items:
            g_titles = [norm_title(it["candidates"][gi]["title"]) for gi in it["gold_indices"]]
            it["meta"]["title_disjoint_hotpot"] = all(t not in hotpot_train_titles for t in g_titles if t)
        return items

    from datasets import load_dataset

    bank_pkg = load_2wiki_dev_open_corpus_bank()
    meta_slice = get_2wiki_dev_slice(bank_pkg, start=500, end=1500)
    target_ids = [str(m["item_id"]) for m in meta_slice]
    assert_no_reserve_half2(target_ids, context="2wiki_dev_500_1500_target_ids")
    target_id_order = {iid: idx for idx, iid in enumerate(target_ids)}

    ds_val = load_dataset("framolfese/2WikiMultihopQA")["validation"]
    raw_by_idx: Dict[int, Dict[str, Any]] = {}
    for ex in ds_val:
        iid = str(ex["id"])
        if iid in target_id_order:
            raw_by_idx[target_id_order[iid]] = ex
    if len(raw_by_idx) != len(target_ids):
        raise RuntimeError(f"Expected {len(target_ids)} 2Wiki dev rows, found {len(raw_by_idx)}")

    bp: List[str] = bank_pkg["bank_passages"]
    bm25 = FastSparseBM25(bp, verbose=False)
    bank_corpus = [
        {
            "title": (p.split(":", 1)[0].strip() if ":" in p else ""),
            "text": (p.split(":", 1)[1].strip() if ":" in p else p),
        }
        for p in bp
    ]

    items: List[Dict[str, Any]] = []
    for idx in range(len(target_ids)):
        ex = raw_by_idx[idx]
        m = meta_slice[idx]
        iid = str(m["item_id"])
        q_str = str(m["question"]).strip()
        ctx = ex["context"]
        t_to_txt = {str(t).strip(): " ".join(s).strip() for t, s in zip(ctx["title"], ctx["sentences"])}

        t1, t2 = str(m["hop1_title"]).strip(), str(m["hop2_title"]).strip()
        gold_title_to_hop = {t1: 0, t2: 1}
        gold_norm_set = {norm_title(t1), norm_title(t2)}

        cands: List[Dict[str, Any]] = []
        existing_keys: Set[Tuple[str, str]] = set()
        for t, txt in t_to_txt.items():
            is_g = t in gold_title_to_hop
            existing_keys.add(_norm_para_key(t, txt))
            cands.append(
                {
                    "cid": f"{iid}_{norm_title(t)[:32]}",
                    "title": t,
                    "text": txt,
                    "formatted": format_passage(t, txt),
                    "is_gold": is_g,
                    "hop_idx": gold_title_to_hop.get(t),
                }
            )

        rng = _deterministic_rng(seed, iid)
        need = target_k - len(cands)
        if need > 0:
            extra = _select_backfill_distractors(
                question=q_str,
                need=need,
                existing_keys=existing_keys,
                forbidden_titles=gold_norm_set,
                forbidden_texts=set(),
                bm25=bm25,
                corpus=bank_corpus,
                rng=rng,
            )
            cands.extend(extra)
        cands = cands[:target_k]
        rng.shuffle(cands)

        disjoint_hotpot = all(nt not in hotpot_train_titles for nt in gold_norm_set if nt)
        hop_bridge_info = [(0, str(m.get("bridge_answer", t2)), t2)]
        items.append(
            _finalize_item(
                item_id=iid,
                dataset="2wiki_dev",
                question=q_str,
                answer=str(m["answer"]),
                aliases=list(m.get("aliases") or [m["answer"]]),
                n_hops=2,
                candidates=cands,
                hop_bridge_info=hop_bridge_info,
                dropout_mode="full",
                meta={
                    "question_type": str(ex.get("type", "")),
                    "hop1_title": t1,
                    "hop2_title": t2,
                    "gold_bank_pair": list(m["gold_bank_pair"]),
                    "title_disjoint_hotpot": bool(disjoint_hotpot),
                },
            )
        )

    assert_pool_no_reserve_half2(items, context="2wiki_dev_500_1500")
    assert_constant_pool_size(items, expected_k=target_k, context="2wiki_dev_500_1500")
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(items), encoding="utf-8")
    return items
