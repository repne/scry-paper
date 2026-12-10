from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from scry.data.adasparse import ADA_CFG, terms_from_kept
from scry.data.bm25 import FastSparseBM25, search_bm25_topL_scores
from scry.data.locks import (
    assert_no_id_overlap,
    assert_no_reserve_half2,
    get_dev_1500_ids,
    get_reserve_half2_ids,
)

from scry.config import get_data_cache_dir as _cfg_get_data_cache_dir

DEFAULT_RBW_DEV_BANK = _cfg_get_data_cache_dir("banks") / "2wiki_native_dev_bank.pt"
DEFAULT_SCRY_DATA_CACHE = _cfg_get_data_cache_dir()


def get_data_cache_dir(subdir: Optional[str] = None) -> Path:
    out = _cfg_get_data_cache_dir(subdir)
    out.mkdir(parents=True, exist_ok=True)
    return out


def norm_title(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(s).lower())).strip()


def format_passage(title: str, text: str) -> str:
    t = str(title).strip()
    body = " ".join(str(text).strip().split())
    return f"{t}: {body}" if t else body


def extract_passage_title(formatted_passage: str) -> str:
    if ":" in formatted_passage:
        return formatted_passage.split(":", 1)[0].strip()
    return formatted_passage.split("\n", 1)[0].strip()


def classify_answer_type(answer: str) -> str:
    s = str(answer).strip().lower()
    if s in ("yes", "no"):
        return "yes_no"
    if re.search(r"\d", s):
        return "number_or_date"
    return "entity_or_other"


def load_2wiki_dev_open_corpus_bank(
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    dev_ids = get_dev_1500_ids()
    assert_no_reserve_half2(dev_ids, context="2wiki_dev_1500_manifest")

    candidate_paths: List[Path] = []
    if cache_path is not None:
        candidate_paths.append(Path(cache_path))
    scry_bank_p = get_data_cache_dir("banks") / "2wiki_native_dev_bank.pt"
    candidate_paths.append(scry_bank_p)
    if DEFAULT_RBW_DEV_BANK.exists():
        candidate_paths.append(DEFAULT_RBW_DEV_BANK)

    for p in candidate_paths:
        if p.exists():
            pkg = torch.load(p, map_location="cpu", weights_only=False)
            meta_ids = [str(m["item_id"]) for m in pkg["meta"]]
            assert_no_reserve_half2(meta_ids, context=f"2wiki_dev_bank:{p}")
            if meta_ids != dev_ids:
                raise RuntimeError(f"2Wiki dev bank meta IDs mismatch dev_1500_ids at {p}")
            return pkg

    from datasets import load_dataset

    t0 = time.time()
    locked_reserve = get_reserve_half2_ids()
    dev_id_order = {iid: idx for idx, iid in enumerate(dev_ids)}

    w2_hf = load_dataset("framolfese/2WikiMultihopQA")
    ds_val = w2_hf["validation"]
    selected_rows: List[Tuple[int, Dict[str, Any]]] = []
    for ex in ds_val:
        iid = str(ex["id"])
        if iid in locked_reserve:
            continue
        if iid in dev_id_order:
            selected_rows.append((dev_id_order[iid], ex))
    selected_rows.sort(key=lambda x: x[0])

    assert_no_reserve_half2([str(ex["id"]) for _, ex in selected_rows], context="2wiki_dev_rebuild")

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
        # Infer Hop-1 anchor vs Hop-2 target from title presence in the question and cross-paragraph mentions.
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

    passage_norm_titles = [norm_title(extract_passage_title(p)) for p in bank_passages]
    pkg = {
        "meta": meta,
        "bank_passages": bank_passages,
        "passage_norm_titles": passage_norm_titles,
        "base_12k_len": base_len,
        "total_bank_len": len(bank_passages),
    }
    target_p = Path(cache_path) if cache_path is not None else scry_bank_p
    target_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pkg, target_p)
    print(
        f"[2Wiki Open-Corpus Bank] Built {len(bank_passages):,} passages for {len(meta)} dev items "
        f"in {time.time() - t0:.1f}s -> {target_p}",
        flush=True,
    )
    return pkg


def get_2wiki_dev_slice(
    pkg: Dict[str, Any],
    start: int = 500,
    end: int = 1500,
) -> List[Dict[str, Any]]:
    sl = list(pkg["meta"][start:end])
    assert_no_reserve_half2([str(m["item_id"]) for m in sl], context=f"2wiki_dev[{start}:{end}]")
    return sl


def get_2wiki_cal_slice(
    pkg: Dict[str, Any],
    start: int = 0,
    end: int = 500,
) -> List[Dict[str, Any]]:
    if not (0 <= int(start) < int(end) <= 500):
        raise ValueError(f"2Wiki calibration slice must satisfy 0 <= start < end <= 500, got [{start}:{end}]")
    cal_sl = list(pkg["meta"][int(start) : int(end)])
    dev_sl = get_2wiki_dev_slice(pkg, start=500, end=1500)
    cal_ids = [str(m["item_id"]) for m in cal_sl]
    dev_ids = [str(m["item_id"]) for m in dev_sl]
    assert_no_reserve_half2(cal_ids, context=f"2wiki_cal[{start}:{end}]")
    assert_no_id_overlap(cal_ids, dev_ids, label_a=f"2wiki_cal[{start}:{end}]", label_b="2wiki_dev[500:1500]")
    return cal_sl


class DenseBGEM3Index:
    def __init__(
        self,
        embeddings_path: Path,
        device: Optional[str] = None,
        chunk_size: int = 65536,
    ):
        self.embeddings_path = Path(embeddings_path)
        if not self.embeddings_path.exists():
            raise FileNotFoundError(
                f"BGE-M3 bank embeddings not found at {self.embeddings_path}. "
                "Run `scripts/stage0_build_indices.py` on GPU first."
            )
        self.chunk_size = int(chunk_size)
        if self.embeddings_path.suffix == ".npy":
            self._mmap = np.load(self.embeddings_path, mmap_mode="r")
            self.n_docs, self.dim = int(self._mmap.shape[0]), int(self._mmap.shape[1])
            self._gpu_tensor: Optional[torch.Tensor] = None
        else:
            t = torch.load(self.embeddings_path, map_location="cpu", weights_only=False)
            if isinstance(t, dict) and "embeddings" in t:
                t = t["embeddings"]
            self._mmap = t.numpy() if torch.is_tensor(t) else np.asarray(t)
            self.n_docs, self.dim = int(self._mmap.shape[0]), int(self._mmap.shape[1])
            self._gpu_tensor = None

        self.device = torch.device(device) if device else torch.device("cpu")
        if self.device.type == "cuda":
            self._gpu_tensor = torch.from_numpy(np.array(self._mmap, dtype=np.float16, copy=True)).to(self.device)

    @torch.inference_mode()
    def search_vectors_topk(
        self,
        query_vecs: np.ndarray,
        k: int = 50,
        exclude: Optional[Sequence[Sequence[int]]] = None,
    ) -> Tuple[List[List[int]], List[List[float]]]:
        q = np.asarray(query_vecs, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        norms = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.maximum(norms, 1e-12)
        n_q = q.shape[0]
        k_eff = min(int(k), self.n_docs)
        extra = max((len(ex) for ex in exclude), default=0) if exclude is not None else 0
        k_fetch = min(self.n_docs, k_eff + extra)

        if self._gpu_tensor is not None:
            q_t = torch.from_numpy(q).to(device=self.device, dtype=torch.float16)
            scores_all = torch.matmul(q_t, self._gpu_tensor.T).float()
            if exclude is not None:
                for qi, ex in enumerate(exclude):
                    if ex:
                        ex_t = torch.tensor(list(ex), dtype=torch.long, device=self.device)
                        scores_all[qi, ex_t] = -1e9
            vals, idxs = torch.topk(scores_all, k=k_eff, dim=-1, largest=True, sorted=True)
            return idxs.cpu().tolist(), vals.cpu().tolist()

        top_ids_out: List[List[int]] = []
        top_sc_out: List[List[float]] = []
        best_sc = np.full((n_q, k_fetch), -1e9, dtype=np.float32)
        best_id = np.full((n_q, k_fetch), -1, dtype=np.int64)
        for st in range(0, self.n_docs, self.chunk_size):
            ed = min(self.n_docs, st + self.chunk_size)
            block = np.asarray(self._mmap[st:ed], dtype=np.float32)
            sc = q @ block.T
            c_k = min(k_fetch, ed - st)
            part = np.argpartition(sc, -c_k, axis=1)[:, -c_k:]
            row_idx = np.arange(n_q)[:, None]
            part_sc = sc[row_idx, part]
            part_id = part + st

            merged_sc = np.concatenate([best_sc, part_sc], axis=1)
            merged_id = np.concatenate([best_id, part_id], axis=1)
            m_part = np.argpartition(merged_sc, -k_fetch, axis=1)[:, -k_fetch:]
            best_sc = merged_sc[row_idx, m_part]
            best_id = merged_id[row_idx, m_part]

        for qi in range(n_q):
            ex_set = set(int(x) for x in exclude[qi]) if (exclude is not None and exclude[qi]) else set()
            pairs = [
                (int(best_id[qi, j]), float(best_sc[qi, j]))
                for j in range(k_fetch)
                if int(best_id[qi, j]) >= 0 and int(best_id[qi, j]) not in ex_set
            ]
            pairs.sort(key=lambda x: (-x[1], x[0]))
            pairs = pairs[:k_eff]
            top_ids_out.append([d for d, _ in pairs])
            top_sc_out.append([s for _, s in pairs])
        return top_ids_out, top_sc_out


def format_turn2_dense_query(
    question: str,
    bridge_terms: Sequence[Tuple[str, float]],
    max_terms: int = 8,
) -> str:
    if not bridge_terms:
        return question
    ordered = sorted(bridge_terms, key=lambda x: (-float(x[1]), str(x[0])))[:max_terms]
    added = " ".join(w for w, wt in ordered if str(w).strip() and float(wt) > 0.0)
    return f"{question} {added}".strip() if added else question


def run_turn2_bm25_union(
    question: str,
    turn1_pids: Sequence[int],
    bridge_terms: Sequence[Tuple[str, float]],
    bm25: FastSparseBM25,
    k_turn2: int = 20,
    beta_sparse: float = float(ADA_CFG["beta_sparse"]),
) -> Tuple[List[int], List[int]]:
    t1_list = [int(x) for x in turn1_pids]
    if bridge_terms:
        tot_w = sum(max(0.0, float(w)) for _, w in bridge_terms)
        if tot_w > 1.5:
            tw = terms_from_kept(question, [(str(t), float(w)) for t, w in bridge_terms], beta=1.0)
        else:
            norm_kept = [(str(t), float(w) / max(tot_w, 1e-12)) for t, w in bridge_terms if float(w) > 0.0]
            tw = terms_from_kept(question, norm_kept, beta=beta_sparse)
        res = search_bm25_topL_scores(bm25, tw, L=k_turn2, exclude=t1_list)
        t2_list = [d for d, _ in res[:k_turn2]]
    else:
        t2_list = bm25.search_text_topk(question, k=k_turn2, exclude=t1_list)

    seen = set(t1_list)
    union_list = list(t1_list)
    for d in t2_list:
        if d not in seen:
            seen.add(d)
            union_list.append(d)
    return t2_list, union_list


def save_first_stage_cache(
    path: Path,
    meta: Sequence[Dict[str, Any]],
    top50_ids: Sequence[Sequence[int]],
    retriever_name: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    assert_no_reserve_half2([str(m["item_id"]) for m in meta], context=f"first_stage_cache:{retriever_name}")
    rec: Dict[str, Any] = {
        "retriever": retriever_name,
        "n_items": len(meta),
        "item_ids": [str(m["item_id"]) for m in meta],
        "top50_ids": [[int(x) for x in row[:50]] for row in top50_ids],
    }
    ceil20 = []
    ceil50 = []
    for m, row in zip(meta, top50_ids):
        g1, g2 = int(m["gold_bank_pair"][0]), int(m["gold_bank_pair"][1])
        s20 = set(int(x) for x in row[:20])
        s50 = set(int(x) for x in row[:50])
        ceil20.append(int(g1 in s20 and g2 in s20))
        ceil50.append(int(g1 in s50 and g2 in s50))
    rec["ceiling_top20_pct"] = round(100.0 * float(np.mean(ceil20)), 3) if ceil20 else 0.0
    rec["ceiling_top50_pct"] = round(100.0 * float(np.mean(ceil50)), 3) if ceil50 else 0.0
    rec["ceiling_top20_hits"] = ceil20
    rec["ceiling_top50_hits"] = ceil50
    if extra:
        rec["extra"] = extra
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return path


def build_or_load_2wiki_cal_bm25_top50(
    pkg: Optional[Dict[str, Any]] = None,
    bm25: Optional[FastSparseBM25] = None,
    cache_path: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    bank_pkg = pkg if pkg is not None else load_2wiki_dev_open_corpus_bank()
    cal_meta = get_2wiki_cal_slice(bank_pkg, start=0, end=500)
    cal_ids = [str(m["item_id"]) for m in cal_meta]

    oc_dir = get_data_cache_dir("open_corpus")
    out_p = Path(cache_path) if cache_path is not None else (oc_dir / "2wiki_0_500_bm25_top50.json")
    if out_p.exists() and not force:
        rec = json.loads(out_p.read_text(encoding="utf-8"))
        assert_no_reserve_half2(rec.get("item_ids") or [], context="2wiki_0_500_bm25_cached")
        if list(rec.get("item_ids") or []) == cal_ids:
            return rec

    bp: Sequence[str] = bank_pkg["bank_passages"]
    bm = bm25 if bm25 is not None else FastSparseBM25(bp, verbose=False)
    top50 = [bm.search_text_topk(str(m["question"]), k=50) for m in cal_meta]
    save_first_stage_cache(
        out_p,
        meta=cal_meta,
        top50_ids=top50,
        retriever_name="bm25",
        extra={"bank_size": len(bp), "slice": [0, 500]},
    )
    return json.loads(out_p.read_text(encoding="utf-8"))


def build_or_load_2wiki_cal_bge_top50(
    pkg: Optional[Dict[str, Any]] = None,
    bge_encoder: Optional[Any] = None,
    device: str = "cpu",
    embeddings_path: Optional[Path] = None,
    cache_path: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    bank_pkg = pkg if pkg is not None else load_2wiki_dev_open_corpus_bank()
    cal_meta = get_2wiki_cal_slice(bank_pkg, start=0, end=500)
    cal_ids = [str(m["item_id"]) for m in cal_meta]

    oc_dir = get_data_cache_dir("open_corpus")
    out_p = Path(cache_path) if cache_path is not None else (oc_dir / "2wiki_0_500_bge_m3_top50.json")
    if out_p.exists() and not force:
        rec = json.loads(out_p.read_text(encoding="utf-8"))
        assert_no_reserve_half2(rec.get("item_ids") or [], context="2wiki_0_500_bge_cached")
        if list(rec.get("item_ids") or []) == cal_ids:
            return rec

    emb_p = Path(embeddings_path) if embeddings_path is not None else (oc_dir / "2wiki_dev_bank_bge_m3_fp16.npy")
    enc = bge_encoder
    owns_enc = False
    if enc is None:
        from scry.eval.baselines import BGEM3PoolPredictor

        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        enc = BGEM3PoolPredictor(device=device, dtype=dtype, max_length=256)
        owns_enc = True

    q_vecs = enc.encode_texts([str(m["question"]) for m in cal_meta], batch_size=64, max_length=256)
    if owns_enc:
        del enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    dense_idx = DenseBGEM3Index(emb_p, device=device)
    top50, _ = dense_idx.search_vectors_topk(q_vecs, k=50)
    save_first_stage_cache(
        out_p,
        meta=cal_meta,
        top50_ids=top50,
        retriever_name="bge_m3",
        extra={"bank_size": len(bank_pkg["bank_passages"]), "slice": [0, 500], "embeddings_path": str(emb_p)},
    )
    return json.loads(out_p.read_text(encoding="utf-8"))
