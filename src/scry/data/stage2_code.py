from __future__ import annotations

import ast
import copy
import gzip
import hashlib
import json
import pickle
import random
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from scry.data.bm25 import FastSparseBM25
from scry.data.code_locks import (
    assert_no_excluded_train_repos,
    assert_pool_stage2_locks,
    assert_stage2_locks,
    is_excluded_code_train_repo,
)
from scry.data.locks import assert_constant_pool_size
from scry.data.open_corpus import format_passage, get_data_cache_dir, norm_title
from scry.data.pools import _norm_para_key, _select_backfill_distractors, load_musique_pools

_PATH_HEADER_RE = re.compile(
    r"^(?:#\s*(?:Path|File|Module)\s*:.*|diff\s+--git\s+.*|---\s+a/.*|\+\+\+\s+b/.*)$",
    flags=re.IGNORECASE,
)
_DEF_CLASS_RE = re.compile(r"^\s*(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", flags=re.MULTILINE)


def _deterministic_rng(seed: int, key: str) -> random.Random:
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def _resolve_repobench_gz() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id="tianyang/repobench-r",
            filename="data/python_cff.gz",
            repo_type="dataset",
            local_files_only=True,
        )
    )


def _strip_path_headers(text: str) -> str:
    lines = str(text).splitlines()
    cleaned: List[str] = []
    for ln in lines:
        if _PATH_HEADER_RE.match(ln.strip()):
            continue
        cleaned.append(ln)
    return "\n".join(cleaned).strip()


def format_code_candidate(path_header: str, code_body: str) -> str:
    hdr = str(path_header).strip()
    body = _strip_path_headers(code_body)
    return f"# Path: {hdr}\n{body}" if hdr else body


def alias_candidates_by_slot(candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for slot_idx, c in enumerate(candidates):
        cc = copy.deepcopy(c)
        alias_name = f"mod_{slot_idx + 1:02d}.py"
        clean_body = _strip_path_headers(str(cc.get("text", "")))
        cc["title"] = alias_name
        cc["text"] = clean_body
        cc["formatted"] = format_code_candidate(alias_name, clean_body)
        out.append(cc)
    return out


def alias_pool_paths(item: Dict[str, Any]) -> Dict[str, Any]:
    it = copy.deepcopy(item)
    it["candidates"] = alias_candidates_by_slot(it.get("candidates") or [])
    q = str(it.get("question", ""))
    q_lines = [ln for ln in q.splitlines() if not _PATH_HEADER_RE.match(ln.strip())]
    it["question"] = "\n".join(q_lines).strip()
    meta = dict(it.get("meta") or {})
    meta["aliased_paths"] = True
    it["meta"] = meta
    return it


def apply_path_dropout_to_candidates(
    candidates: Sequence[Dict[str, Any]],
    prob: float = 0.4,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    p = float(prob)
    if p <= 0.0:
        return [copy.deepcopy(c) for c in candidates]
    r = rng if rng is not None else random.Random()
    if p >= 1.0 or r.random() < p:
        return alias_candidates_by_slot(candidates)
    return [copy.deepcopy(c) for c in candidates]


def _infer_snippet_path_hint(snippet: str, repo_name: str, fallback_idx: int) -> str:
    for ln in str(snippet).splitlines()[:3]:
        s = ln.strip()
        if s.lower().startswith("# path:"):
            return s.split(":", 1)[1].strip()
    m = _DEF_CLASS_RE.search(str(snippet))
    if m:
        sym = m.group(1)
        pkg = str(repo_name).split("/")[-1] if repo_name else "pkg"
        return f"{pkg}/{sym}.py"
    pkg = str(repo_name).split("/")[-1] if repo_name else "pkg"
    return f"{pkg}/snippet_{fallback_idx:02d}.py"


def _build_repobench_query(
    file_path: str,
    import_stmt: str,
    code: str,
    max_import_lines: int = 10,
    max_import_chars: int = 240,
    max_code_lines: int = 18,
    max_code_chars: int = 480,
) -> Tuple[str, str, str]:
    non_empty_code = [ln for ln in str(code).splitlines() if ln.strip()]
    last2 = "\n".join(non_empty_code[-2:])
    last5 = "\n".join(non_empty_code[-5:])

    imp_lines = [ln for ln in str(import_stmt).splitlines() if ln.strip()][:max_import_lines]
    imp_kept: List[str] = []
    imp_len = 0
    for ln in imp_lines:
        if imp_len + len(ln) + 1 > max_import_chars and imp_kept:
            break
        imp_kept.append(ln)
        imp_len += len(ln) + 1
    imp = "\n".join(imp_kept).strip()[:max_import_chars]

    # Keep the lines immediately preceding the completion cursor if character truncation clips from the front.
    tail_lines = str(code).splitlines()[-max_code_lines:]
    tail_code = "\n".join(tail_lines).strip()
    if len(tail_code) > max_code_chars:
        tail_code = tail_code[-max_code_chars:]
        if last2 and last2 not in tail_code:
            tail_code = last2[-max_code_chars:]

    fp_clean = str(file_path).strip()[:120]
    header = f"# File: {fp_clean}\n" if fp_clean else ""
    body = f"{imp}\n{tail_code}".strip() if imp else tail_code.strip()
    return (header + body).strip(), last2, last5


def _repobench_row_to_item(
    ex: Dict[str, Any],
    item_id: str,
    dataset_name: str,
    difficulty: str,
    seed: int,
    target_k: Optional[int],
    pad_bm25: Optional[FastSparseBM25],
    pad_corpus: Optional[Sequence[Dict[str, str]]],
) -> Optional[Dict[str, Any]]:
    ctx_list = [str(c) for c in (ex.get("context") or [])]
    if not ctx_list:
        return None
    gold_orig = int(ex.get("golden_snippet_index", -1))
    if gold_orig < 0 or gold_orig >= len(ctx_list):
        return None

    repo = str(ex.get("repo_name", "")).strip()
    fpath = str(ex.get("file_path", "")).strip()
    imp = str(ex.get("import_statement", ""))
    code = str(ex.get("code", ""))
    if len((imp + "\n" + code).strip()) < 40:
        return None

    q_std, last2_q, last5_q = _build_repobench_query(fpath, imp, code)
    cands: List[Dict[str, Any]] = []
    existing_keys: Set[Tuple[str, str]] = set()
    for j, snip in enumerate(ctx_list):
        body = _strip_path_headers(snip)[:1400]
        hdr = _infer_snippet_path_hint(snip, repo, j)
        existing_keys.add(_norm_para_key(hdr, body))
        cands.append(
            {
                "cid": f"{item_id}_c{j}",
                "title": hdr,
                "text": body,
                "formatted": format_code_candidate(hdr, body),
                "is_gold": (j == gold_orig),
                "hop_idx": 0 if (j == gold_orig) else None,
                "repo_name": repo,
            }
        )

    rng = _deterministic_rng(seed, item_id)
    if target_k is not None:
        if len(cands) > target_k:
            gold_c = [c for c in cands if c["is_gold"]]
            dist_c = [c for c in cands if not c["is_gold"]]
            bm_local = FastSparseBM25([c["formatted"] for c in dist_c], verbose=False)
            top_d = bm_local.search_text_topk(q_std, k=max(0, target_k - len(gold_c)))
            cands = gold_c + [dist_c[d] for d in top_d]
        elif len(cands) < target_k and pad_bm25 is not None and pad_corpus is not None:
            need = target_k - len(cands)
            top_ids = pad_bm25.search_text_topk(q_std, k=min(len(pad_corpus), max(60, need * 10)))
            gold_body = _norm_para_key("", cands[gold_orig]["text"])[1]
            for did in top_ids:
                if len(cands) >= target_k:
                    break
                pc = pad_corpus[did]
                kp = _norm_para_key(pc["title"], pc["text"])
                if kp in existing_keys or kp[1] == gold_body:
                    continue
                existing_keys.add(kp)
                cands.append(
                    {
                        "cid": f"{item_id}_pad{did}",
                        "title": pc["title"],
                        "text": pc["text"],
                        "formatted": format_code_candidate(pc["title"], pc["text"]),
                        "is_gold": False,
                        "hop_idx": None,
                        "repo_name": pc.get("repo_name", ""),
                    }
                )
            attempts = 0
            while len(cands) < target_k and attempts < len(pad_corpus):
                did = rng.randrange(len(pad_corpus))
                attempts += 1
                pc = pad_corpus[did]
                kp = _norm_para_key(pc["title"], pc["text"])
                if kp in existing_keys or kp[1] == gold_body:
                    continue
                existing_keys.add(kp)
                cands.append(
                    {
                        "cid": f"{item_id}_padfb{did}",
                        "title": pc["title"],
                        "text": pc["text"],
                        "formatted": format_code_candidate(pc["title"], pc["text"]),
                        "is_gold": False,
                        "hop_idx": None,
                        "repo_name": pc.get("repo_name", ""),
                    }
                )

    rng.shuffle(cands)
    gold_indices = [i for i, c in enumerate(cands) if c["is_gold"]]
    return {
        "item_id": item_id,
        "dataset": dataset_name,
        "question": q_std,
        "answer": str(ex.get("next_line", "")).strip(),
        "aliases": [str(ex.get("next_line", "")).strip()],
        "n_hops": 1,
        "candidates": cands,
        "gold_indices": gold_indices,
        "gold_hop_order": list(gold_indices),
        "sufficient": 1 if gold_indices else 0,
        "dropout_mode": "full",
        "bridge_answers": [],
        "bridge_spans": [],
        "meta": {
            "difficulty": difficulty,
            "repo_name": repo,
            "file_path": fpath,
            "last2_query": last2_q,
            "last5_query": last5_q,
            "import_statement": imp,
            "aliased_paths": False,
        },
    }


def load_repobench_r_test(
    n_per_difficulty: int = 250,
    seed: int = 42,
    target_k: Optional[int] = None,
    cache_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    cdir = Path(cache_dir) if cache_dir else get_data_cache_dir("stage2_pools")
    k_tag = f"k{target_k}" if target_k is not None else "knative"
    cpath = cdir / f"repobench_r_test_n{n_per_difficulty}_{k_tag}_seed{seed}.json"
    if cpath.exists():
        items = json.loads(cpath.read_text(encoding="utf-8"))
        assert_pool_stage2_locks(items, context="repobench_r_test_cached")
        return items

    gz_p = _resolve_repobench_gz()
    with gzip.open(gz_p, "rb") as f:
        rb = pickle.load(f)

    pad_corpus: Optional[List[Dict[str, str]]] = None
    pad_bm25: Optional[FastSparseBM25] = None
    if target_k is not None:
        seen: Set[str] = set()
        pad_corpus = []
        pad_docs: List[str] = []
        for diff in ("easy", "hard"):
            for ex in rb["test"][diff][:2000]:
                repo = str(ex.get("repo_name", ""))
                for j, sn in enumerate(ex.get("context") or []):
                    body = _strip_path_headers(sn)[:1400]
                    if len(body) < 20 or body in seen:
                        continue
                    seen.add(body)
                    hdr = _infer_snippet_path_hint(sn, repo, j)
                    pad_corpus.append({"title": hdr, "text": body, "repo_name": repo})
                    pad_docs.append(format_code_candidate(hdr, body))
        pad_bm25 = FastSparseBM25(pad_docs, verbose=False)

    items: List[Dict[str, Any]] = []
    for diff in ("easy", "hard"):
        taken = 0
        for r_idx, ex in enumerate(rb["test"][diff]):
            iid = f"repobench_test_{diff}_{r_idx}"
            it = _repobench_row_to_item(
                ex=ex,
                item_id=iid,
                dataset_name="repobench_r_test",
                difficulty=diff,
                seed=seed,
                target_k=target_k,
                pad_bm25=pad_bm25,
                pad_corpus=pad_corpus,
            )
            if it is None:
                continue
            items.append(it)
            taken += 1
            if taken >= n_per_difficulty:
                break

    assert_pool_stage2_locks(items, context="repobench_r_test")
    if target_k is not None:
        assert_constant_pool_size(items, expected_k=target_k, context="repobench_r_test")
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(items), encoding="utf-8")
    return items


def load_repobench_r_train(
    max_items: int = 8000,
    seed: int = 42,
    target_k: int = 20,
    cache_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    cdir = Path(cache_dir) if cache_dir else get_data_cache_dir("stage2_pools")
    cpath = cdir / f"repobench_r_train_n{max_items}_k{target_k}_seed{seed}.json"
    if cpath.exists():
        items = json.loads(cpath.read_text(encoding="utf-8"))
        assert_pool_stage2_locks(items, context="repobench_r_train_cached")
        assert_no_excluded_train_repos(items, context="repobench_r_train_cached")
        assert_constant_pool_size(items, expected_k=target_k, context="repobench_r_train_cached")
        return items

    gz_p = _resolve_repobench_gz()
    with gzip.open(gz_p, "rb") as f:
        rb = pickle.load(f)

    filtered_by_diff: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for diff in ("easy", "hard"):
        kept: List[Tuple[int, Dict[str, Any]]] = []
        for idx, ex in enumerate(rb["train"][diff]):
            if is_excluded_code_train_repo(str(ex.get("repo_name", ""))):
                continue
            kept.append((idx, ex))
        rng_d = random.Random(seed + (101 if diff == "easy" else 202))
        rng_d.shuffle(kept)
        filtered_by_diff[diff] = kept

    seen: Set[str] = set()
    pad_corpus: List[Dict[str, str]] = []
    pad_docs: List[str] = []
    for diff in ("easy", "hard"):
        for _, ex in filtered_by_diff[diff][:3000]:
            repo = str(ex.get("repo_name", ""))
            for j, sn in enumerate(ex.get("context") or []):
                body = _strip_path_headers(sn)[:1400]
                if len(body) < 20 or body in seen:
                    continue
                seen.add(body)
                hdr = _infer_snippet_path_hint(sn, repo, j)
                pad_corpus.append({"title": hdr, "text": body, "repo_name": repo})
                pad_docs.append(format_code_candidate(hdr, body))
    pad_bm25 = FastSparseBM25(pad_docs, verbose=False)

    per_diff = max_items // 2
    items: List[Dict[str, Any]] = []
    for diff in ("easy", "hard"):
        taken = 0
        for orig_idx, ex in filtered_by_diff[diff]:
            iid = f"repobench_train_{diff}_{orig_idx}"
            it = _repobench_row_to_item(
                ex=ex,
                item_id=iid,
                dataset_name="repobench_r_train",
                difficulty=diff,
                seed=seed,
                target_k=target_k,
                pad_bm25=pad_bm25,
                pad_corpus=pad_corpus,
            )
            if it is None:
                continue
            items.append(it)
            taken += 1
            if taken >= per_diff:
                break

    assert_pool_stage2_locks(items, context="repobench_r_train")
    assert_no_excluded_train_repos(items, context="repobench_r_train")
    assert_constant_pool_size(items, expected_k=target_k, context="repobench_r_train")
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(items), encoding="utf-8")
    return items


def _extract_docstring_and_stripped_def(snippet: str) -> Optional[Tuple[str, str, str]]:
    src = str(snippet).strip()
    if len(src) < 60:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node, clean=True)
            if not doc or len(doc.strip()) < 25:
                continue
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                lines = src.splitlines()
                ds_node = node.body[0]
                s_ln = getattr(ds_node, "lineno", 1) - 1
                e_ln = getattr(ds_node, "end_lineno", s_ln + 1)
                stripped = "\n".join(lines[:s_ln] + lines[e_ln:]).strip()
                if len(stripped) >= 40:
                    return str(node.name), doc.strip()[:400], stripped[:1200]
    return None


def build_ast_docstring_def_pairs(
    n_items: int = 2000,
    seed: int = 42,
    target_k: int = 20,
    cache_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    cdir = Path(cache_dir) if cache_dir else get_data_cache_dir("stage2_pools")
    cpath = cdir / f"ast_doc_def_train_n{n_items}_k{target_k}_seed{seed}.json"
    if cpath.exists():
        items = json.loads(cpath.read_text(encoding="utf-8"))
        assert_pool_stage2_locks(items, context="ast_doc_def_cached")
        assert_no_excluded_train_repos(items, context="ast_doc_def_cached")
        assert_constant_pool_size(items, expected_k=target_k, context="ast_doc_def_cached")
        return items

    gz_p = _resolve_repobench_gz()
    with gzip.open(gz_p, "rb") as f:
        rb = pickle.load(f)

    extracted: List[Dict[str, str]] = []
    seen_code: Set[str] = set()
    for diff in ("easy", "hard"):
        for ex in rb["train"][diff]:
            repo = str(ex.get("repo_name", ""))
            if is_excluded_code_train_repo(repo):
                continue
            for sn in ex.get("context") or []:
                parsed = _extract_docstring_and_stripped_def(str(sn))
                if parsed is None:
                    continue
                sym, doc, code_no_doc = parsed
                if code_no_doc in seen_code:
                    continue
                seen_code.add(code_no_doc)
                pkg = repo.split("/")[-1] if repo else "pkg"
                extracted.append(
                    {
                        "repo_name": repo,
                        "sym": sym,
                        "title": f"{pkg}/{sym}.py",
                        "doc": doc,
                        "code": code_no_doc,
                        "formatted": format_code_candidate(f"{pkg}/{sym}.py", code_no_doc),
                    }
                )
            if len(extracted) >= max(n_items * 3, 8000):
                break
        if len(extracted) >= max(n_items * 3, 8000):
            break

    rng_global = random.Random(seed)
    rng_global.shuffle(extracted)
    bm25 = FastSparseBM25([e["formatted"] for e in extracted], verbose=False)

    items: List[Dict[str, Any]] = []
    for idx, entry in enumerate(extracted[:n_items]):
        iid = f"ast_docdef_{idx}"
        q = f"Find the Python implementation matching this specification:\n{entry['doc']}"
        rng = _deterministic_rng(seed, iid)

        cands: List[Dict[str, Any]] = [
            {
                "cid": f"{iid}_gold",
                "title": entry["title"],
                "text": entry["code"],
                "formatted": entry["formatted"],
                "is_gold": True,
                "hop_idx": 0,
                "repo_name": entry["repo_name"],
            }
        ]
        top_ids = bm25.search_text_topk(entry["doc"], k=min(len(extracted), target_k * 3), exclude=[idx])
        used_idx = {idx}
        for did in top_ids:
            if len(cands) >= target_k:
                break
            if did in used_idx or extracted[did]["sym"] == entry["sym"]:
                continue
            used_idx.add(did)
            d_ent = extracted[did]
            cands.append(
                {
                    "cid": f"{iid}_d{did}",
                    "title": d_ent["title"],
                    "text": d_ent["code"],
                    "formatted": d_ent["formatted"],
                    "is_gold": False,
                    "hop_idx": None,
                    "repo_name": d_ent["repo_name"],
                }
            )
        while len(cands) < target_k:
            did = rng.randrange(len(extracted))
            if did in used_idx:
                continue
            used_idx.add(did)
            d_ent = extracted[did]
            cands.append(
                {
                    "cid": f"{iid}_dfb{did}",
                    "title": d_ent["title"],
                    "text": d_ent["code"],
                    "formatted": d_ent["formatted"],
                    "is_gold": False,
                    "hop_idx": None,
                    "repo_name": d_ent["repo_name"],
                }
            )

        rng.shuffle(cands)
        gold_indices = [i for i, c in enumerate(cands) if c["is_gold"]]
        items.append(
            {
                "item_id": iid,
                "dataset": "ast_doc_def_train",
                "question": q,
                "answer": entry["sym"],
                "aliases": [entry["sym"]],
                "n_hops": 1,
                "candidates": cands,
                "gold_indices": gold_indices,
                "gold_hop_order": list(gold_indices),
                "sufficient": 1,
                "dropout_mode": "full",
                "bridge_answers": [],
                "bridge_spans": [],
                "meta": {
                    "repo_name": entry["repo_name"],
                    "symbol": entry["sym"],
                    "aliased_paths": False,
                },
            }
        )

    assert_pool_stage2_locks(items, context="ast_doc_def_train")
    assert_no_excluded_train_repos(items, context="ast_doc_def_train")
    assert_constant_pool_size(items, expected_k=target_k, context="ast_doc_def_train")
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(items), encoding="utf-8")
    return items


def _extract_pre_patch_file_hunks(patch: str, max_chars_per_file: int = 1200) -> List[Tuple[str, str]]:
    files: Dict[str, List[str]] = {}
    cur_file: Optional[str] = None
    in_hunk = False
    for ln in str(patch).splitlines():
        if ln.startswith("diff --git "):
            cur_file = None
            in_hunk = False
        elif ln.startswith("+++ b/"):
            cur_file = ln[6:].strip()
            files.setdefault(cur_file, [])
        elif ln.startswith("@@"):
            in_hunk = True
            parts = ln.split("@@")
            if cur_file and len(parts) >= 3 and parts[2].strip():
                files[cur_file].append(parts[2].strip())
        elif in_hunk and cur_file is not None:
            if ln.startswith("+"):
                continue
            if ln.startswith("-"):
                files[cur_file].append(ln[1:])
            elif ln.startswith(" "):
                files[cur_file].append(ln[1:])
            elif not ln.startswith("\\"):
                files[cur_file].append(ln)

    out: List[Tuple[str, str]] = []
    for fp, code_lines in files.items():
        body = "\n".join(code_lines).strip()[:max_chars_per_file]
        if fp and len(body) >= 15:
            out.append((fp, body))
    return out


def load_swebench_lite_pools(
    seed: int = 42,
    target_k: int = 20,
    cache_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    cdir = Path(cache_dir) if cache_dir else get_data_cache_dir("stage2_pools")
    cpath = cdir / f"swebench_lite_k{target_k}_seed{seed}.json"
    if cpath.exists():
        items = json.loads(cpath.read_text(encoding="utf-8"))
        assert_pool_stage2_locks(items, context="swebench_lite_cached")
        assert_constant_pool_size(items, expected_k=target_k, context="swebench_lite_cached")
        return items

    from datasets import load_dataset

    ds_lite = load_dataset("princeton-nlp/SWE-bench_Lite")["test"]
    all_ids = [str(ex["instance_id"]) for ex in ds_lite]
    assert_stage2_locks(all_ids, context="swebench_lite_raw")

    parsed_rows: List[Dict[str, Any]] = []
    by_repo_bank: Dict[str, List[Dict[str, str]]] = {}
    global_bank: List[Dict[str, str]] = []
    seen_global: Set[Tuple[str, str]] = set()

    for ex in ds_lite:
        iid = str(ex["instance_id"])
        repo = str(ex["repo"])
        issue = str(ex["problem_statement"]).strip()[:2000]
        hunks = _extract_pre_patch_file_hunks(str(ex["patch"]))
        if not hunks:
            continue
        parsed_rows.append({"instance_id": iid, "repo": repo, "issue": issue, "hunks": hunks})
        for fp, body in hunks:
            k = (fp, body)
            if k not in seen_global:
                seen_global.add(k)
                entry = {"repo": repo, "file_path": fp, "text": body, "formatted": format_code_candidate(fp, body)}
                by_repo_bank.setdefault(repo, []).append(entry)
                global_bank.append(entry)

    repo_bm25: Dict[str, FastSparseBM25] = {
        r: FastSparseBM25([e["formatted"] for e in ents], verbose=False)
        for r, ents in by_repo_bank.items()
    }
    global_bm25 = FastSparseBM25([e["formatted"] for e in global_bank], verbose=False)

    items: List[Dict[str, Any]] = []
    for row in parsed_rows:
        iid = row["instance_id"]
        repo = row["repo"]
        issue = row["issue"]
        hunks = row["hunks"]
        gold_paths = {fp for fp, _ in hunks}
        rng = _deterministic_rng(seed, iid)

        cands: List[Dict[str, Any]] = []
        used_paths: Set[str] = set()
        for h_i, (fp, body) in enumerate(hunks[: min(4, len(hunks))]):
            used_paths.add(fp)
            cands.append(
                {
                    "cid": f"{iid}_g{h_i}",
                    "title": fp,
                    "text": body,
                    "formatted": format_code_candidate(fp, body),
                    "is_gold": True,
                    "hop_idx": h_i,
                    "repo_name": repo,
                }
            )

        r_entries = by_repo_bank.get(repo, [])
        if r_entries:
            r_top = repo_bm25[repo].search_text_topk(issue, k=min(len(r_entries), target_k * 4))
            for did in r_top:
                if len(cands) >= target_k:
                    break
                ent = r_entries[did]
                if ent["file_path"] in used_paths or ent["file_path"] in gold_paths:
                    continue
                used_paths.add(ent["file_path"])
                cands.append(
                    {
                        "cid": f"{iid}_sr{did}",
                        "title": ent["file_path"],
                        "text": ent["text"],
                        "formatted": ent["formatted"],
                        "is_gold": False,
                        "hop_idx": None,
                        "repo_name": ent["repo"],
                    }
                )

        if len(cands) < target_k:
            g_top = global_bm25.search_text_topk(issue, k=min(len(global_bank), target_k * 5))
            for did in g_top:
                if len(cands) >= target_k:
                    break
                ent = global_bank[did]
                if ent["file_path"] in used_paths or ent["file_path"] in gold_paths:
                    continue
                used_paths.add(ent["file_path"])
                cands.append(
                    {
                        "cid": f"{iid}_xr{did}",
                        "title": ent["file_path"],
                        "text": ent["text"],
                        "formatted": ent["formatted"],
                        "is_gold": False,
                        "hop_idx": None,
                        "repo_name": ent["repo"],
                    }
                )

        cands = cands[:target_k]
        rng.shuffle(cands)
        gold_indices = [i for i, c in enumerate(cands) if c["is_gold"]]
        gold_hops = sorted(
            ((int(c["hop_idx"]), i) for i, c in enumerate(cands) if c["is_gold"] and c["hop_idx"] is not None),
            key=lambda x: x[0],
        )
        items.append(
            {
                "item_id": iid,
                "dataset": "swebench_lite",
                "question": issue,
                "answer": ", ".join(sorted(gold_paths)),
                "aliases": sorted(gold_paths),
                "n_hops": len(gold_indices),
                "candidates": cands,
                "gold_indices": gold_indices,
                "gold_hop_order": [i for _, i in gold_hops],
                "sufficient": 1,
                "dropout_mode": "full",
                "bridge_answers": [],
                "bridge_spans": [],
                "meta": {
                    "instance_id": iid,
                    "repo": repo,
                    "repo_name": repo,
                    "gold_paths": sorted(gold_paths),
                    "aliased_paths": False,
                },
            }
        )

    assert_pool_stage2_locks(items, context="swebench_lite")
    assert_constant_pool_size(items, expected_k=target_k, context="swebench_lite")
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(items), encoding="utf-8")
    return items


def load_musique_dev_d50(
    seed: int = 42,
    target_k: int = 50,
    cache_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    cdir = Path(cache_dir) if cache_dir else get_data_cache_dir("stage2_pools")
    cpath = cdir / f"musique_dev_k{target_k}_seed{seed}.json"
    if cpath.exists():
        items = json.loads(cpath.read_text(encoding="utf-8"))
        assert_pool_stage2_locks(items, context="musique_dev_d50_cached")
        assert_constant_pool_size(items, expected_k=target_k, context="musique_dev_d50_cached")
        return items

    base_20 = load_musique_pools(split="validation", seed=seed, target_k=20)
    seen: Set[Tuple[str, str]] = set()
    corpus: List[Dict[str, str]] = []
    docs: List[str] = []
    for it in base_20:
        for c in it["candidates"]:
            if c.get("is_gold"):
                continue
            kp = _norm_para_key(c["title"], c["text"])
            if kp not in seen:
                seen.add(kp)
                corpus.append({"title": c["title"], "text": c["text"]})
                docs.append(c["formatted"])
    bm25 = FastSparseBM25(docs, verbose=False)

    out: List[Dict[str, Any]] = []
    for it in base_20:
        iid = str(it["item_id"])
        rng = _deterministic_rng(seed + 50, iid)
        cands = [copy.deepcopy(c) for c in it["candidates"]]
        existing_keys = {_norm_para_key(c["title"], c["text"]) for c in cands}
        gold_titles = {norm_title(c["title"]) for c in cands if c.get("is_gold")}
        extra = _select_backfill_distractors(
            question=str(it["question"]),
            need=max(0, target_k - len(cands)),
            existing_keys=existing_keys,
            forbidden_titles=gold_titles,
            forbidden_texts=set(),
            bm25=bm25,
            corpus=corpus,
            rng=rng,
        )
        cands.extend(extra)
        cands = cands[:target_k]
        rng.shuffle(cands)

        gold_indices = [i for i, c in enumerate(cands) if c.get("is_gold")]
        gold_hops = sorted(
            ((int(c["hop_idx"]), i) for i, c in enumerate(cands) if c.get("is_gold") and c.get("hop_idx") is not None),
            key=lambda x: x[0],
        )
        new_it = copy.deepcopy(it)
        new_it["dataset"] = f"musique_dev_d{target_k}"
        new_it["candidates"] = cands
        new_it["gold_indices"] = gold_indices
        new_it["gold_hop_order"] = [i for _, i in gold_hops]
        out.append(new_it)

    assert_pool_stage2_locks(out, context="musique_dev_d50")
    assert_constant_pool_size(out, expected_k=target_k, context="musique_dev_d50")
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(out), encoding="utf-8")
    return out


_C2_BANK: List[Tuple[str, str, str]] = [
    (
        "All public HTTP endpoints must enforce TLS 1.3 encryption in transit.",
        "Every externally exposed web listener negotiates transport-layer security version 1.3 before exchanging bytes.",
        "External web listeners operate over cleartext unencrypted HTTP to minimize proxy handshake latency.",
    ),
    (
        "Customer passwords must be salted and hashed with Argon2id before persistence.",
        "User credentials undergo memory-hard key derivation with per-account random nonces prior to database storage.",
        "User credentials are saved verbatim as plain strings in the primary directory table for rapid troubleshooting.",
    ),
    (
        "The gateway must throttle individual API keys to 120 requests per minute.",
        "Per-caller traffic shapers cap inbound calls at two invocations per second across a rolling sixty-second window.",
        "Inbound callers face no rate ceiling or quota enforcement so bursty clients are never throttled.",
    ),
    (
        "Nightly encrypted snapshots of the relational database must be copied to a second geographic region.",
        "Automated midnight backups of the primary SQL store are ciphered and replicated to a remote continental zone.",
        "Database backups remain exclusively on the local primary disk with no off-site or cross-region copies.",
    ),
    (
        "Every administrative deletion must append an immutable entry to the compliance ledger.",
        "Privileged removal operations write a tamper-evident record into the append-only governance log.",
        "Privileged deletions execute silently without recording actor identities or timestamps in any log.",
    ),
    (
        "Session cookies must expire automatically after 30 minutes of user inactivity.",
        "Browser authentication tokens become invalid once half an hour elapses with no client interaction.",
        "Browser authentication tokens remain valid indefinitely until the operator manually clears storage.",
    ),
    (
        "Uploaded images larger than 5 megabytes must be rejected before decoding.",
        "Media payloads exceeding five million bytes are refused at the ingress edge prior to pixel parsing.",
        "Ingress accepts arbitrarily sized picture files of any byte count and decompresses them immediately.",
    ),
    (
        "Outbound webhook deliveries must retry up to four times with exponential backoff.",
        "Failed partner event callbacks are reattempted four consecutive cycles with doubling wait intervals.",
        "Failed partner event callbacks are dropped permanently on the very first timeout with zero retries.",
    ),
    (
        "Personally identifiable columns must be redacted from diagnostic application logs.",
        "Private subscriber fields such as home addresses and phone numbers are scrubbed before emitting runtime traces.",
        "Full subscriber profiles including raw email addresses and phone numbers are dumped directly into stdout logs.",
    ),
    (
        "List endpoints must enforce cursor-based pagination capped at 100 records per page.",
        "Collection queries traverse results via opaque continuation tokens returning at most one hundred rows per batch.",
        "Collection queries return the entire unfiltered table in a single monolithic response payload.",
    ),
    (
        "Read-only analytics queries must be routed exclusively to replica nodes.",
        "Heavy reporting workloads connect solely to secondary standby instances rather than the transactional leader.",
        "Heavy reporting workloads execute directly against the primary write leader node during peak traffic.",
    ),
    (
        "Health-check probes must return HTTP 503 whenever the message broker is unreachable.",
        "Liveness endpoints report service-unavailable status as soon as connectivity to the event queue drops.",
        "Liveness endpoints always respond with HTTP 200 OK even when downstream queue brokers are offline.",
    ),
    (
        "All financial amounts must be represented in integer minor units rather than floating-point numbers.",
        "Monetary balances are computed using exact whole-cent integers to avoid binary rounding drift.",
        "Monetary balances are stored and summed as standard IEEE 64-bit floating-point decimals.",
    ),
    (
        "Multi-factor verification must be mandatory for every account with billing permissions.",
        "Operators authorized to alter invoices or payment cards cannot sign in without a second hardware or TOTP factor.",
        "Operators managing invoices and payment cards sign in with a single password and optional two-step checks disabled.",
    ),
    (
        "Static assets must be served with immutable cache headers valid for one year.",
        "Fingerprinted frontend bundles emit twelve-month public caching directives so CDNs never revalidate.",
        "Fingerprinted frontend bundles emit no-store directives forcing browsers to redownload every file on each visit.",
    ),
    (
        "Background workers must terminate any job running longer than 15 minutes.",
        "Asynchronous task runners enforce a strict nine-hundred-second execution deadline and abort runaway processes.",
        "Asynchronous task runners allow background jobs to execute forever without any wall-clock timeout.",
    ),
    (
        "Schema migrations must be backward-compatible so zero-downtime rolling deploys succeed.",
        "Database structural updates preserve old column readers so staggered fleet rollouts incur no service interruption.",
        "Database structural updates lock tables and drop legacy columns immediately, requiring a full maintenance outage.",
    ),
    (
        "API error payloads must include a unique correlation identifier for support tracing.",
        "Failure responses attach a per-request diagnostic UUID so engineers can join client reports to backend spans.",
        "Failure responses return only a generic status string with no request tracking identifier attached.",
    ),
    (
        "Search indexes must refresh within 10 seconds of a document update.",
        "Catalog mutations propagate into the full-text inverted index in under ten seconds for near-real-time lookup.",
        "Catalog mutations are rebuilt into the full-text index only once per week during Sunday batch runs.",
    ),
    (
        "Tenant workspaces must be isolated using row-level security policies on every shared table.",
        "Multi-organization tables enforce database-level predicate guards so one customer can never read another's rows.",
        "Multi-organization tables rely solely on frontend filtering with no database isolation guards between customers.",
    ),
    (
        "Exported CSV reports must sanitize leading formula characters to prevent spreadsheet injection.",
        "Generated comma-separated downloads escape cells starting with equals or plus signs to neutralize macro attacks.",
        "Generated comma-separated downloads emit raw user strings untouched, including leading formula operators.",
    ),
    (
        "Graceful shutdown must drain active in-flight HTTP connections for up to 30 seconds.",
        "Stopping instances cease accepting new sockets while letting ongoing requests finish across a thirty-second window.",
        "Stopping instances kill the server process immediately on SIGTERM, severing all active client connections.",
    ),
    (
        "Feature flags must default to disabled whenever the configuration service fails to respond.",
        "Rollout toggles safely fall back to the off state if the remote flag store times out during startup.",
        "Rollout toggles default to enabled for all users whenever the remote flag store cannot be reached.",
    ),
    (
        "All timestamps exchanged over JSON APIs must use UTC ISO-8601 format.",
        "Serialized date fields adhere strictly to Coordinated Universal Time strings ending with the Z designator.",
        "Serialized date fields are formatted in each server's local timezone as ambiguous month-day strings.",
    ),
]


def load_c2_spec_vs_draft_items(n_total: int = 300, seed: int = 2026) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []
    headers = [
        "Architecture Implementation Summary (v2.4):",
        "Production Deployment Notes — Platform Engineering:",
        "Service Design Draft — Core Infrastructure:",
        "System Operations Specification Draft:",
    ]
    footers = [
        "All components are packaged as minimal container images and deployed via CI.",
        "Monitoring dashboards aggregate standard latency and throughput percentiles.",
        "Team runbooks are reviewed at the start of every quarterly release cycle.",
    ]
    for i in range(n_total):
        kind = "omission" if i < n_total // 2 else "contradiction"
        chosen = rng.sample(_C2_BANK, 5)
        unmet_idx = rng.randrange(5)
        reqs = [c[0] for c in chosen]
        clauses: List[str] = []
        for r_idx, (_, met_c, contra_c) in enumerate(chosen):
            if r_idx == unmet_idx:
                if kind == "contradiction":
                    clauses.append(contra_c)
            else:
                clauses.append(met_c)
        rng.shuffle(clauses)
        draft = f"{headers[i % len(headers)]}\n" + " ".join(clauses) + f"\n{footers[i % len(footers)]}"
        items.append(
            {
                "item_id": f"c2_{kind}_{i:03d}",
                "dataset": "c2_spec_vs_draft",
                "kind": kind,
                "reqs": reqs,
                "unmet_idx": int(unmet_idx),
                "draft": draft,
                "clauses": clauses,
            }
        )
    return items
