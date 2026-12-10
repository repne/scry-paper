from __future__ import annotations

import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from scry.frozen_study.config import get_data_cache_dir, get_results_dir, load_hf_dataset
from scry.frozen_study.retrieval.bm25 import FastSparseBM25
from scry.frozen_study.retrieval.prompts import (
    classify_answer_type,
    format_passage,
    norm_title,
)


def sha256_id_list(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _extract_passage_title(formatted_passage: str) -> str:
    if ":" in formatted_passage:
        return formatted_passage.split(":", 1)[0].strip()
    return formatted_passage.split("\n", 1)[0].strip()


def _load_dev_1500_2wiki_ids() -> List[str]:
    split_json = get_results_dir("wave3") / "wave3_2wiki_split_ids.json"
    if split_json.exists():
        rec = json.loads(split_json.read_text(encoding="utf-8"))
        return list(rec["dev_1500_ids"])
    raise FileNotFoundError(f"Wave 3 split ID manifest missing: {split_json}")


def build_or_load_wave3_confirm_bank(
    split_ids_json: Optional[Path] = None,
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    split_p = split_ids_json or (get_results_dir("wave3") / "wave3_2wiki_split_ids.json")
    bank_p = cache_path or (get_data_cache_dir("banks") / "wave3_2wiki_confirm_half1_bank.pt")

    if bank_p.exists() and split_p.exists():
        pkg = torch.load(bank_p, map_location="cpu", weights_only=False)
        split_rec = json.loads(split_p.read_text(encoding="utf-8"))
        c_ids = [m["item_id"] for m in pkg["meta"]]
        assert set(c_ids) == set(split_rec["confirm_half1_ids"]), "Cached confirm IDs mismatch split JSON!"
        assert len(set(c_ids) & set(split_rec["reserve_half2_ids"])) == 0, "LEAK: reserve_half2 IDs in confirm!"
        assert len(set(c_ids) & set(split_rec["dev_1500_ids"])) == 0, "LEAK: dev_1500 IDs in confirm!"
        return pkg

    t0 = time.time()
    dev_ids_list = _load_dev_1500_2wiki_ids()
    dev_id_set = set(dev_ids_list)

    w2_hf = load_hf_dataset("framolfese/2WikiMultihopQA")
    ds_val = w2_hf["validation"]
    want_types = {"compositional", "inference"}

    eligible_meta_only: List[Tuple[str, int, str]] = []
    dev_type_counts: Counter = Counter()
    for ridx in range(len(ds_val)):
        ex = ds_val[ridx]
        iid = str(ex["id"])
        qtype = str(ex.get("type", ""))
        if iid in dev_id_set:
            dev_type_counts[qtype] += 1
            continue
        if qtype not in want_types:
            continue
        sf_titles = list(dict.fromkeys(ex["supporting_facts"]["title"]))
        ctx_titles = set(ex["context"]["title"])
        if len(sf_titles) != 2 or sf_titles[0] not in ctx_titles or sf_titles[1] not in ctx_titles:
            continue
        eligible_meta_only.append((iid, ridx, qtype))

    eligible_meta_only.sort(key=lambda tup: hashlib.sha256(tup[0].encode("utf-8")).hexdigest())
    half_n = len(eligible_meta_only) // 2
    confirm_tuples = eligible_meta_only[:half_n]
    reserve_tuples = eligible_meta_only[half_n:]

    confirm_ids = [t[0] for t in confirm_tuples]
    reserve_ids = [t[0] for t in reserve_tuples]
    confirm_id_set = set(confirm_ids)
    reserve_id_set = set(reserve_ids)

    assert len(confirm_id_set) == len(confirm_ids)
    assert len(reserve_id_set) == len(reserve_ids)
    assert len(confirm_id_set & reserve_id_set) == 0
    assert len(confirm_id_set & dev_id_set) == 0
    assert len(reserve_id_set & dev_id_set) == 0

    confirm_type_counts = dict(Counter(t[2] for t in confirm_tuples))
    reserve_type_counts = dict(Counter(t[2] for t in reserve_tuples))

    if not split_p.exists():
        split_record = {
            "rule": (
                "Sort eligible unseen framolfese/2WikiMultihopQA['validation'] rows "
                "(type in {'compositional','inference'}, 2 valid supporting_facts titles, not in dev_1500_ids) "
                "ascending by sha256(item_id); confirm_half1 = [:N//2], reserve_half2 = [N//2:]."
            ),
            "counts": {
                "dev_1500": len(dev_ids_list),
                "dev_1500_by_type": dict(dev_type_counts),
                "total_unseen_eligible": len(eligible_meta_only),
                "confirm_half1": len(confirm_ids),
                "confirm_half1_by_type": confirm_type_counts,
                "reserve_half2": len(reserve_ids),
                "reserve_half2_by_type": reserve_type_counts,
            },
            "sha256": {
                "dev_1500_ids": sha256_id_list(dev_ids_list),
                "confirm_half1_ids": sha256_id_list(confirm_ids),
                "reserve_half2_ids": sha256_id_list(reserve_ids),
            },
            "dev_1500_ids": dev_ids_list,
            "confirm_half1_ids": confirm_ids,
            "reserve_half2_ids": reserve_ids,
        }
        split_p.parent.mkdir(parents=True, exist_ok=True)
        split_p.write_text(json.dumps(split_record, indent=2), encoding="utf-8")

    confirm_row_indices = [t[1] for t in confirm_tuples]
    ds_confirm_only = ds_val.select(confirm_row_indices)
    del ds_val, reserve_tuples, eligible_meta_only

    bank_passages: List[str] = []
    passage_norm_titles: List[str] = []
    seen_pairs: Dict[Tuple[str, str], int] = {}

    def _add(t: str, txt: str) -> int:
        k = (t.strip(), " ".join(txt.strip().split()))
        if k not in seen_pairs:
            seen_pairs[k] = len(bank_passages)
            bank_passages.append(format_passage(k[0], k[1]))
            passage_norm_titles.append(norm_title(k[0]))
        return seen_pairs[k]

    meta_out: List[Dict[str, Any]] = []
    hard_distractors: List[Tuple[str, str]] = []
    gold_norm_titles: set = set()

    for i in range(len(ds_confirm_only)):
        ex = ds_confirm_only[i]
        iid = str(ex["id"])
        assert iid in confirm_id_set and iid not in reserve_id_set
        ctx = ex["context"]
        t_to_txt = {t: " ".join(s) for t, s in zip(ctx["title"], ctx["sentences"])}
        sf_titles = list(dict.fromkeys(ex["supporting_facts"]["title"]))
        q_str = str(ex["question"]).strip()
        q_norm = norm_title(q_str)
        t_a, t_b = sf_titles[0], sf_titles[1]
        txt_a, txt_b = t_to_txt[t_a], t_to_txt[t_b]
        a_in_q = bool(norm_title(t_a) and norm_title(t_a) in q_norm)
        b_in_q = bool(norm_title(t_b) and norm_title(t_b) in q_norm)
        a_in_b = bool(norm_title(t_a) and norm_title(t_a) in norm_title(txt_b))
        b_in_a = bool(norm_title(t_b) and norm_title(t_b) in norm_title(txt_a))
        if b_in_q and not a_in_q:
            t1, txt1, t2, txt2, is_verb = t_b, txt_b, t_a, txt_a, a_in_b
        elif a_in_q and not b_in_q:
            t1, txt1, t2, txt2, is_verb = t_a, txt_a, t_b, txt_b, b_in_a
        elif a_in_b and not b_in_a:
            t1, txt1, t2, txt2, is_verb = t_b, txt_b, t_a, txt_a, True
        else:
            t1, txt1, t2, txt2, is_verb = t_a, txt_a, t_b, txt_b, b_in_a

        g1, g2 = _add(t1, txt1), _add(t2, txt2)
        gold_norm_titles.add(norm_title(t1))
        gold_norm_titles.add(norm_title(t2))
        for t, txt in t_to_txt.items():
            if t not in (t1, t2):
                hard_distractors.append((t, txt))

        ans = str(ex["answer"]).strip()
        meta_out.append(
            {
                "item_id": iid,
                "question_type": str(ex["type"]),
                "question": q_str,
                "answer": ans,
                "aliases": [ans],
                "answer_type": classify_answer_type(ans),
                "bridge_answer": t2,
                "hop1_title": t1,
                "hop2_title": t2,
                "is_verbatim_bridge": bool(is_verb),
                "gold_bank_pair": [g1, g2],
            }
        )

    for t, txt in hard_distractors:
        _add(t, txt)
    confirm_context_len = len(bank_passages)

    ds_train = w2_hf["train"]
    dup_title_from_train = 0
    for ex in ds_train:
        ctx = ex["context"]
        for t, sents in zip(ctx["title"], ctx["sentences"]):
            txt = " ".join(sents)
            k = (t.strip(), " ".join(txt.strip().split()))
            if k not in seen_pairs:
                seen_pairs[k] = len(bank_passages)
                bank_passages.append(format_passage(k[0], k[1]))
                nt = norm_title(k[0])
                passage_norm_titles.append(nt)
                if nt in gold_norm_titles:
                    dup_title_from_train += 1

    pkg = {
        "meta": meta_out,
        "bank_passages": bank_passages,
        "passage_norm_titles": passage_norm_titles,
        "confirm_context_len": confirm_context_len,
        "train_added_passages": len(bank_passages) - confirm_context_len,
        "train_passages_sharing_confirm_gold_norm_title": dup_title_from_train,
        "confirm_type_counts": confirm_type_counts,
        "reserve_half2_count": len(reserve_ids),
        "reserve_half2_touched": False,
    }
    bank_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pkg, bank_p)
    print(
        f"[WAVE 3 BANK BUILT] {bank_p} in {time.time() - t0:.1f}s | "
        f"N={len(meta_out)} | Bank={len(bank_passages):,} | reserve_half2={len(reserve_ids)} UNTOUCHED",
        flush=True,
    )
    return pkg


def build_or_load_native_2wiki_dev_bank(cache_path: Optional[Path] = None) -> Dict[str, Any]:
    bank_p = cache_path or (get_data_cache_dir("banks") / "2wiki_native_dev_bank.pt")
    if bank_p.exists():
        return torch.load(bank_p, map_location="cpu", weights_only=False)

    dev_ids_list = _load_dev_1500_2wiki_ids()
    dev_id_order = {iid: idx for idx, iid in enumerate(dev_ids_list)}

    w2_hf = load_hf_dataset("framolfese/2WikiMultihopQA")
    ds_val = w2_hf["validation"]
    selected_rows: List[Tuple[int, Dict[str, Any]]] = []
    for ex in ds_val:
        iid = str(ex["id"])
        if iid in dev_id_order:
            selected_rows.append((dev_id_order[iid], ex))
    selected_rows.sort(key=lambda x: x[0])

    bank_passages: List[str] = []
    seen_exact: Dict[str, int] = {}

    def _add(t: str, txt: str) -> int:
        fp = format_passage(t, txt)
        if fp not in seen_exact:
            seen_exact[fp] = len(bank_passages)
            bank_passages.append(fp)
        return seen_exact[fp]

    meta: List[Dict[str, Any]] = []
    hard_distractors: List[Tuple[str, str]] = []
    for _, ex in selected_rows:
        ctx = ex["context"]
        t_to_txt = {t: " ".join(s) for t, s in zip(ctx["title"], ctx["sentences"])}
        sf_titles = list(dict.fromkeys(ex["supporting_facts"]["title"]))
        q_str = str(ex["question"]).strip()
        q_norm = norm_title(q_str)
        t_a, t_b = sf_titles[0], sf_titles[1]
        txt_a, txt_b = t_to_txt[t_a], t_to_txt[t_b]
        a_in_q = bool(norm_title(t_a) and norm_title(t_a) in q_norm)
        b_in_q = bool(norm_title(t_b) and norm_title(t_b) in q_norm)
        a_in_b = bool(norm_title(t_a) and norm_title(t_a) in norm_title(txt_b))
        b_in_a = bool(norm_title(t_b) and norm_title(t_b) in norm_title(txt_a))
        if b_in_q and not a_in_q:
            t1, txt1, t2, txt2, is_verb = t_b, txt_b, t_a, txt_a, a_in_b
        elif a_in_q and not b_in_q:
            t1, txt1, t2, txt2, is_verb = t_a, txt_a, t_b, txt_b, b_in_a
        elif a_in_b and not b_in_a:
            t1, txt1, t2, txt2, is_verb = t_b, txt_b, t_a, txt_a, True
        else:
            t1, txt1, t2, txt2, is_verb = t_a, txt_a, t_b, txt_b, b_in_a
        g1, g2 = _add(t1, txt1), _add(t2, txt2)
        for t, txt in t_to_txt.items():
            if t not in (t1, t2):
                hard_distractors.append((t, txt))
        ans = str(ex["answer"]).strip()
        meta.append(
            {
                "item_id": str(ex["id"]),
                "question_type": str(ex["type"]),
                "question": q_str,
                "answer": ans,
                "aliases": [ans],
                "answer_type": classify_answer_type(ans),
                "bridge_answer": t2,
                "hop1_title": t1,
                "hop2_title": t2,
                "is_verbatim_bridge": bool(is_verb),
                "gold_bank_pair": [g1, g2],
            }
        )

    for t, txt in hard_distractors:
        _add(t, txt)
    base_len = len(bank_passages)

    for ex in w2_hf["train"]:
        ctx = ex["context"]
        for t, s in zip(ctx["title"], ctx["sentences"]):
            _add(t, " ".join(s))

    passage_norm_titles = [norm_title(_extract_passage_title(p)) for p in bank_passages]
    pkg = {
        "meta": meta,
        "bank_passages": bank_passages,
        "passage_norm_titles": passage_norm_titles,
        "base_12k_len": base_len,
        "total_bank_len": len(bank_passages),
    }
    bank_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pkg, bank_p)
    return pkg


def build_or_load_hotpotqa_bank(cache_path: Optional[Path] = None, seed: int = 20260601) -> Tuple[List[Dict[str, Any]], List[str]]:
    _ = seed
    bank_p = cache_path or (get_data_cache_dir("banks") / "hotpotqa_full_bank.pt")
    if bank_p.exists():
        d = torch.load(bank_p, map_location="cpu", weights_only=False)
        return d["meta"], d["bank_passages"]

    ds_all = load_hf_dataset("hotpotqa/hotpot_qa", "distractor")
    ds_val = ds_all["validation"]
    bridge_rows = []
    for ex in ds_val:
        if ex.get("type") != "bridge":
            continue
        ctx = ex["context"]
        t_to_txt = {t: " ".join(s) for t, s in zip(ctx["title"], ctx["sentences"])}
        sf_titles = list(dict.fromkeys(ex["supporting_facts"]["title"]))
        if len(sf_titles) == 2 and sf_titles[0] in t_to_txt and sf_titles[1] in t_to_txt:
            bridge_rows.append(ex)

    reserve_rows = bridge_rows[3000:]

    bank_map: Dict[Tuple[str, str], int] = {}
    bank_passages: List[str] = []
    hard_distractors: List[Tuple[str, str]] = []

    def _add(t: str, txt: str) -> int:
        k = (t.strip(), " ".join(txt.strip().split()))
        idx = bank_map.get(k)
        if idx is None:
            idx = len(bank_passages)
            bank_map[k] = idx
            bank_passages.append(format_passage(k[0], k[1]))
        return idx

    meta: List[Dict[str, Any]] = []
    for ex in reserve_rows:
        ctx = ex["context"]
        t_to_txt = {t: " ".join(s) for t, s in zip(ctx["title"], ctx["sentences"])}
        sf_titles = list(dict.fromkeys(ex["supporting_facts"]["title"]))
        q_str = str(ex["question"]).strip()
        q_norm = norm_title(q_str)
        t_a, t_b = sf_titles[0], sf_titles[1]
        txt_a, txt_b = t_to_txt[t_a], t_to_txt[t_b]
        a_in_q = bool(norm_title(t_a) and norm_title(t_a) in q_norm)
        b_in_q = bool(norm_title(t_b) and norm_title(t_b) in q_norm)
        a_in_b = bool(norm_title(t_a) and norm_title(t_a) in norm_title(txt_b))
        b_in_a = bool(norm_title(t_b) and norm_title(t_b) in norm_title(txt_a))
        if b_in_q and not a_in_q:
            t1, txt1, t2, txt2, is_verb = t_b, txt_b, t_a, txt_a, a_in_b
        elif a_in_q and not b_in_q:
            t1, txt1, t2, txt2, is_verb = t_a, txt_a, t_b, txt_b, b_in_a
        elif a_in_b and not b_in_a:
            t1, txt1, t2, txt2, is_verb = t_b, txt_b, t_a, txt_a, True
        else:
            t1, txt1, t2, txt2, is_verb = t_a, txt_a, t_b, txt_b, b_in_a
        g1, g2 = _add(t1, txt1), _add(t2, txt2)
        hard_distractors.extend((t, txt) for t, txt in t_to_txt.items() if t not in (t1, t2))
        ans = str(ex["answer"]).strip()
        meta.append(
            {
                "item_id": str(ex["id"]),
                "question": q_str,
                "answer": ans,
                "aliases": [ans],
                "answer_type": classify_answer_type(ans),
                "bridge_answer": t2,
                "hop1_title": t1,
                "hop2_title": t2,
                "is_verbatim_bridge": bool(is_verb),
                "gold_bank_pair": [g1, g2],
            }
        )

    for t, txt in hard_distractors:
        _add(t, txt)
    u1_count = len(bank_passages)

    for split_name in ("validation", "train"):
        for ex in ds_all[split_name]:
            ctx = ex["context"]
            for t, s in zip(ctx["title"], ctx["sentences"]):
                _add(t, " ".join(s))

    bank_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "bank_passages": bank_passages, "u1_count": u1_count}, bank_p)
    return meta, bank_passages


def _parse_musique_2hop_row(ex: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    decomp = ex.get("question_decomposition", [])
    if len(decomp) != 2:
        return None
    paras = ex.get("paragraphs", [])
    i1 = decomp[0].get("paragraph_support_idx")
    i2 = decomp[1].get("paragraph_support_idx")
    if i1 is None or i2 is None or i1 == i2 or i1 >= len(paras) or i2 >= len(paras):
        return None
    p1, p2 = paras[i1], paras[i2]
    t1, txt1 = str(p1["title"]), str(p1["paragraph_text"])
    t2, txt2 = str(p2["title"]), str(p2["paragraph_text"])
    is_verb = bool(norm_title(t2) and norm_title(t2) in norm_title(txt1))
    hard_distractors = [
        (str(paras[j]["title"]), str(paras[j]["paragraph_text"]))
        for j in range(len(paras))
        if j not in (i1, i2)
    ]
    ans = str(ex["answer"])
    aliases = list(dict.fromkeys([ans] + [str(a) for a in (ex.get("answer_aliases") or []) if str(a).strip()]))
    return {
        "item_id": str(ex["id"]),
        "question": str(ex["question"]),
        "answer": ans,
        "aliases": aliases,
        "answer_type": classify_answer_type(ans),
        "hop1_title": t1,
        "hop1_text": txt1,
        "hop2_title": t2,
        "hop2_text": txt2,
        "bridge_answer": str(decomp[0].get("answer", "")),
        "is_verbatim_bridge": is_verb,
        "hard_distractors": hard_distractors,
    }


def build_or_load_musique_bank(cache_path: Optional[Path] = None, min_bank_passages: int = 12000) -> Dict[str, Any]:
    bank_p = cache_path or (get_data_cache_dir("banks") / "musique_val_bank.pt")
    if bank_p.exists():
        return torch.load(bank_p, map_location="cpu", weights_only=False)

    ds = load_hf_dataset("dgslibisey/MuSiQue")
    bank_map: Dict[Tuple[str, str], int] = {}
    bank_passages: List[str] = []

    def _add(t: str, txt: str) -> int:
        key = (t.strip(), " ".join(txt.strip().split()))
        if key not in bank_map:
            bank_map[key] = len(bank_passages)
            bank_passages.append(format_passage(key[0], key[1]))
        return bank_map[key]

    parsed_chains: List[Dict[str, Any]] = []
    test_meta: List[Dict[str, Any]] = []
    for ex in ds["validation"]:
        ch = _parse_musique_2hop_row(ex)
        if ch is None:
            continue
        g1 = _add(ch["hop1_title"], ch["hop1_text"])
        g2 = _add(ch["hop2_title"], ch["hop2_text"])
        parsed_chains.append(ch)
        test_meta.append(
            {
                "item_id": ch["item_id"],
                "question": ch["question"],
                "answer": ch["answer"],
                "aliases": ch["aliases"],
                "answer_type": ch["answer_type"],
                "bridge_answer": ch["bridge_answer"],
                "hop1_title": ch["hop1_title"],
                "hop2_title": ch["hop2_title"],
                "is_verbatim_bridge": ch["is_verbatim_bridge"],
                "gold_bank_pair": [g1, g2],
            }
        )

    for ch in parsed_chains:
        for t, txt in ch["hard_distractors"]:
            _add(t, txt)
    for ex in ds["validation"]:
        for p in ex.get("paragraphs", []):
            _add(str(p["title"]), str(p["paragraph_text"]))

    if min_bank_passages > 0 and len(bank_passages) > min_bank_passages:
        max_gold_idx = max(max(m["gold_bank_pair"]) for m in test_meta) + 1 if test_meta else 0
        keep_n = max(min_bank_passages, max_gold_idx)
        bank_passages = bank_passages[:keep_n]

    pkg = {"test_meta": test_meta, "bank_passages": bank_passages}
    bank_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pkg, bank_p)
    return pkg


def load_dataset_cell(cell: str) -> Dict[str, Any]:
    p1_cache_p = get_data_cache_dir("phase2") / f"hop1_picks_{cell}.pt"
    p1_cache_p.parent.mkdir(parents=True, exist_ok=True)

    if cell == "2wiki":
        pkg = build_or_load_native_2wiki_dev_bank()
        meta, bp = pkg["meta"], pkg["bank_passages"]
        p_norm_titles = pkg["passage_norm_titles"]
        panel_idx = list(range(min(500, len(meta))))
        eval_idx = list(range(len(meta)))
    elif cell == "hotpotqa":
        meta, bp = build_or_load_hotpotqa_bank()
        p_norm_titles = None
        panel_idx = list(range(min(500, len(meta))))
        eval_idx = list(range(min(500, len(meta))))
    elif cell == "musique":
        te = build_or_load_musique_bank()
        meta, bp = te["test_meta"], te["bank_passages"]
        p_norm_titles = None
        panel_idx = list(range(500, min(1000, len(meta))))
        eval_idx = list(range(500, len(meta)))
    else:
        raise ValueError(f"Unknown cell: {cell!r}")

    bm25 = FastSparseBM25(bp)
    if p1_cache_p.exists():
        p4_all = torch.load(p1_cache_p, map_location="cpu", weights_only=False)
    else:
        p4_all = [bm25.search_text_topk(m["question"], k=4) for m in meta]
        torch.save(p4_all, p1_cache_p)

    return {
        "cell": cell,
        "meta": meta,
        "bp": bp,
        "p_norm_titles": p_norm_titles,
        "bm25": bm25,
        "p4_all": p4_all,
        "p1_all": [row[:2] for row in p4_all],
        "panel_idx": panel_idx,
        "eval_idx": eval_idx,
        "tune_idx": list(range(500)) if cell == "musique" else [],
    }


def load_musique_train_400(
    n_items: int = 400,
    n_train: int = 10000,
    n_dev: int = 1000,
    seed: int = 20260601,
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]], List[str]]:
    ds_train = load_hf_dataset("dgslibisey/MuSiQue")["train"]
    train_all: List[Dict[str, Any]] = []
    for ex in ds_train:
        ch = _parse_musique_2hop_row(ex)
        if ch is not None:
            train_all.append(ch)

    rng = random.Random(seed)
    rng.shuffle(train_all)
    dev_chains = train_all[2000 : 2000 + n_dev]
    train_chains = train_all[2000 + n_dev : 2000 + n_dev + n_train]

    tr_dev_map: Dict[str, int] = {}
    tr_bp: List[str] = []

    def _reg_td(p: str) -> int:
        if p not in tr_dev_map:
            tr_dev_map[p] = len(tr_bp)
            tr_bp.append(p)
        return tr_dev_map[p]

    def _pack_chains(chains: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for c in chains:
            g1 = _reg_td(format_passage(c["hop1_title"], c["hop1_text"]))
            g2 = _reg_td(format_passage(c["hop2_title"], c["hop2_text"]))
            d_ids = [_reg_td(format_passage(t, txt)) for t, txt in c["hard_distractors"][:2]]
            rows.append(
                {
                    "item_id": c["item_id"],
                    "question": c["question"],
                    "answer": c["answer"],
                    "aliases": c["aliases"],
                    "bridge_answer": c["bridge_answer"],
                    "hop2_title": c["hop2_title"],
                    "is_verbatim_bridge": c["is_verbatim_bridge"],
                    "cand_pids": [g1, g2] + d_ids,
                }
            )
        return rows

    train_rows_raw = _pack_chains(train_chains)
    dev_rows_raw = _pack_chains(dev_chains)
    all_rows = train_rows_raw + dev_rows_raw

    n_tot = len(all_rows)
    parent = list(range(n_tot))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    pid_owner: Dict[int, int] = {}
    for idx, r in enumerate(all_rows):
        for pid in r["cand_pids"][:2]:
            if pid in pid_owner:
                _union(idx, pid_owner[pid])
            else:
                pid_owner[pid] = idx

    comps: Dict[int, List[int]] = {}
    for idx in range(n_tot):
        comps.setdefault(_find(idx), []).append(idx)

    comp_list = list(comps.values())
    rng_uf = random.Random(seed)
    rng_uf.shuffle(comp_list)
    comp_list.sort(key=len)

    dev_idx: List[int] = []
    train_idx: List[int] = []
    for comp in comp_list:
        if len(dev_idx) < n_dev:
            dev_idx.extend(comp)
        else:
            train_idx.extend(comp)

    tr_rows = [all_rows[idx] for idx in train_idx[:n_items]]
    tr_bm25 = FastSparseBM25(tr_bp)
    tr_pairs = [
        (tr_bp[p1[0]], tr_bp[p1[1]])
        for p1 in (tr_bm25.search_text_topk(r["question"], k=2) for r in tr_rows)
    ]
    tr_bridges = [str(r.get("bridge_answer", "")) for r in tr_rows]
    return tr_rows, tr_pairs, tr_bridges
