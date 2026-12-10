from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from scry.data.bm25 import FastSparseBM25
from scry.data.code_locks import (
    EXPECTED_SWE_SEALED_COUNT,
    EXPECTED_SWE_SEALED_SHA256,
    assert_no_swe_sealed,
    load_swe_sealed_manifest,
)
from scry.data.locks import (
    EXPECTED_RESERVE_HALF2_COUNT,
    EXPECTED_RESERVE_HALF2_SHA256,
    load_split_manifest,
    sha256_id_list,
)
from scry.data.open_corpus import (
    classify_answer_type,
    extract_passage_title,
    format_passage,
    get_data_cache_dir,
    norm_title,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
STAGE3_LOCKED_CKPT_REL = Path("results/stage2/scry_0.8b_omni_seed42/final")

EXPECTED_LOCKED_SHA256: Dict[str, str] = {
    "backbone/model.safetensors": "7e37a9f88f658936bb41edf6f8c8be72599638d5ec4e87b67c5589e2c5db17cc",
    "scry_heads.pt": "e95fa867b944d74f95eb35132e98f2ddf7ca22550e86c6da41ef760f028641c8",
    "id_calibration.json": "f98ca97f2c178a12c6502adf3e88a2035acfeb79f1120b80f339f57527765dba",
}

EXPECTED_LOCKED_THRESHOLDS: Dict[str, Any] = {
    "order_mode": "query_prefix_repeat",
    "tau_sel": 0.002,
    "tau_stop": 0.408163,
    "bayes_prior_pi025_tau_stop_equiv": 0.674157,
    "suff_temperature": 2.682589,
    "suff_bias": 1.723857,
    "adasparse_k": 8,
}

PREREG_TRACKED_FILES: Tuple[str, ...] = ("pyproject.toml", "docs/REPRODUCTION.md")


class Stage3UnsealError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    p = Path(path)
    if not p.is_file():
        raise Stage3UnsealError(f"Required locked artifact missing: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, p)


def _check_git_preregistration(repo_root: Path) -> str:
    try:
        for rel in PREREG_TRACKED_FILES:
            r_track = subprocess.run(
                ["git", "ls-files", "--error-unmatch", rel],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            if r_track.returncode != 0:
                raise Stage3UnsealError(
                    f"Pre-registration file {rel!r} is not tracked in git under {repo_root}"
                )
        r_stat = subprocess.run(
            ["git", "status", "--porcelain", "--", *PREREG_TRACKED_FILES],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        if r_stat.stdout.strip():
            raise Stage3UnsealError(
                f"Pre-registration files have uncommitted modifications:\n{r_stat.stdout.strip()}"
            )
        r_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        sha = r_sha.stdout.strip()
        if len(sha) not in (40, 64) or any(c not in "0123456789abcdef" for c in sha.lower()):
            raise Stage3UnsealError(f"Unexpected git HEAD SHA: {sha!r}")
        return sha
    except Stage3UnsealError:
        raise
    except Exception as exc:
        raise Stage3UnsealError(f"Git pre-registration check failed: {exc}") from exc


def verify_stage3_lock(
    ckpt_dir: Path | str = STAGE3_LOCKED_CKPT_REL,
    repo_root: Optional[Path] = None,
    require_canonical_path: bool = True,
    check_git_prereg: bool = True,
    receipt_path: Optional[Path] = None,
    atol: float = 1e-5,
) -> Dict[str, Any]:
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    raw_p = Path(ckpt_dir)
    resolved_ckpt = raw_p.resolve() if raw_p.is_absolute() else (root / raw_p).resolve()

    if require_canonical_path:
        canonical = (root / STAGE3_LOCKED_CKPT_REL).resolve()
        if resolved_ckpt != canonical:
            raise Stage3UnsealError(
                f"Stage-3 checkpoint path mismatch: expected canonical {canonical}, got {resolved_ckpt}"
            )

    if not resolved_ckpt.is_dir():
        raise Stage3UnsealError(f"Stage-3 locked checkpoint directory not found: {resolved_ckpt}")

    actual_hashes: Dict[str, str] = {}
    for rel, expected_sha in EXPECTED_LOCKED_SHA256.items():
        actual_sha = sha256_file(resolved_ckpt / rel)
        actual_hashes[rel] = actual_sha
        if actual_sha != expected_sha:
            raise Stage3UnsealError(
                f"Stage-3 SHA-256 tamper/mismatch for {rel}: expected {expected_sha}, got {actual_sha}"
            )

    cfg_p = resolved_ckpt / "scry_config.json"
    if not cfg_p.is_file():
        raise Stage3UnsealError(f"Missing scry_config.json in {resolved_ckpt}")
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    if str(cfg.get("order_mode", "")) != EXPECTED_LOCKED_THRESHOLDS["order_mode"]:
        raise Stage3UnsealError(
            f"order_mode mismatch: expected {EXPECTED_LOCKED_THRESHOLDS['order_mode']!r}, got {cfg.get('order_mode')!r}"
        )

    cal = json.loads((resolved_ckpt / "id_calibration.json").read_text(encoding="utf-8"))
    if not bool(cal.get("zero_2wiki_calibration", False)):
        raise Stage3UnsealError("id_calibration.json missing zero_2wiki_calibration=True")

    heads_sd = torch.load(resolved_ckpt / "scry_heads.pt", map_location="cpu", weights_only=True)

    def _head_scalar(key: str) -> float:
        if key not in heads_sd:
            raise Stage3UnsealError(f"Missing tensor {key!r} in scry_heads.pt")
        v = heads_sd[key]
        return float(v.detach().cpu().item() if torch.is_tensor(v) else v)

    actual_thresholds: Dict[str, Any] = {
        "order_mode": str(cfg["order_mode"]),
        "tau_sel": _head_scalar("tau_sel"),
        "tau_stop": _head_scalar("tau_stop"),
        "bayes_prior_pi025_tau_stop_equiv": float(cal["bayes_prior_pi025_tau_stop_equiv"]),
        "suff_temperature": _head_scalar("suff_temperature"),
        "suff_bias": _head_scalar("suff_bias"),
        "adasparse_k": 8,
    }
    for k in ("tau_sel", "tau_stop", "bayes_prior_pi025_tau_stop_equiv", "suff_temperature", "suff_bias"):
        exp_v = float(EXPECTED_LOCKED_THRESHOLDS[k])
        act_v = float(actual_thresholds[k])
        if abs(act_v - exp_v) > atol:
            raise Stage3UnsealError(
                f"Frozen threshold mismatch for {k}: expected {exp_v:.6f}, got {act_v:.6f} (atol={atol})"
            )

    w2_manifest = load_split_manifest()
    if len(w2_manifest["reserve_half2_ids"]) != EXPECTED_RESERVE_HALF2_COUNT:
        raise Stage3UnsealError(
            f"reserve_half2 count mismatch: expected {EXPECTED_RESERVE_HALF2_COUNT}, got {len(w2_manifest['reserve_half2_ids'])}"
        )
    if w2_manifest["sha256"]["reserve_half2_ids"] != EXPECTED_RESERVE_HALF2_SHA256:
        raise Stage3UnsealError(
            f"reserve_half2 SHA-256 mismatch: expected {EXPECTED_RESERVE_HALF2_SHA256}, got {w2_manifest['sha256']['reserve_half2_ids']}"
        )

    swe_manifest = load_swe_sealed_manifest()
    if (
        int(swe_manifest["swe_sealed_count"]) != EXPECTED_SWE_SEALED_COUNT
        or str(swe_manifest["swe_sealed_sha256"]) != EXPECTED_SWE_SEALED_SHA256
    ):
        raise Stage3UnsealError("SWE-bench_Verified \\ SWE-bench_Lite sealed lock verification failed!")

    prereg_sha = _check_git_preregistration(root) if check_git_prereg else None

    receipt: Dict[str, Any] = {
        "stage": "stage3_sealed_reserve_half2",
        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "preregistration_commit_sha": prereg_sha,
        "locked_checkpoint_dir": str(resolved_ckpt),
        "checkpoint_sha256": actual_hashes,
        "frozen_thresholds": {
            k: (round(v, 6) if isinstance(v, float) else v) for k, v in actual_thresholds.items()
        },
        "reserve_half2_count": EXPECTED_RESERVE_HALF2_COUNT,
        "reserve_half2_sha256": EXPECTED_RESERVE_HALF2_SHA256,
        "swe_verified_minus_lite_count": EXPECTED_SWE_SEALED_COUNT,
        "swe_verified_minus_lite_sha256": EXPECTED_SWE_SEALED_SHA256,
        "swe_verified_minus_lite_sealed_and_untouched": True,
    }
    if receipt_path is not None and not Path(receipt_path).exists():
        _atomic_write_json(Path(receipt_path), receipt)
    return receipt


def unseal_stage3_reserve_half2(
    ckpt_dir: Path | str = STAGE3_LOCKED_CKPT_REL,
    cache_path: Optional[Path] = None,
    receipt_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    check_git_prereg: bool = True,
) -> Dict[str, Any]:
    receipt = verify_stage3_lock(
        ckpt_dir=ckpt_dir,
        repo_root=repo_root,
        require_canonical_path=True,
        check_git_prereg=check_git_prereg,
        receipt_path=receipt_path,
    )
    w2_manifest = load_split_manifest()
    reserve_ids: List[str] = list(w2_manifest["reserve_half2_ids"])
    reserve_id_set = set(reserve_ids)
    dev_id_set = set(w2_manifest["dev_1500_ids"])
    confirm_id_set = set(w2_manifest["confirm_half1_ids"])
    assert_no_swe_sealed(reserve_ids, context="stage3_unseal_reserve_half2_manifest")

    bank_p = Path(cache_path) if cache_path is not None else (
        get_data_cache_dir("stage3_sealed") / "reserve_half2_open_corpus_bank.pt"
    )
    if bank_p.exists():
        pkg = torch.load(bank_p, map_location="cpu", weights_only=False)
        meta_ids = [str(m["item_id"]) for m in pkg["meta"]]
        if len(meta_ids) != EXPECTED_RESERVE_HALF2_COUNT or sha256_id_list(meta_ids) != EXPECTED_RESERVE_HALF2_SHA256:
            raise Stage3UnsealError(f"Cached reserve_half2 bank IDs mismatch SHA-256 at {bank_p}")
        assert_no_swe_sealed(meta_ids, context=f"stage3_reserve_half2_bank:{bank_p}")
        pkg["unseal_receipt"] = receipt
        return pkg

    from datasets import load_dataset

    t0 = time.time()
    w2_hf = load_dataset("framolfese/2WikiMultihopQA")
    ds_val = w2_hf["validation"]
    id_to_pos = {iid: idx for idx, iid in enumerate(reserve_ids)}

    selected_rows: List[Tuple[int, Dict[str, Any]]] = []
    for ridx in range(len(ds_val)):
        ex = ds_val[ridx]
        iid = str(ex["id"])
        if iid in id_to_pos:
            if iid in dev_id_set or iid in confirm_id_set:
                raise Stage3UnsealError(f"Split overlap detected for {iid}")
            selected_rows.append((id_to_pos[iid], ex))
    selected_rows.sort(key=lambda tup: tup[0])

    if len(selected_rows) != EXPECTED_RESERVE_HALF2_COUNT:
        raise Stage3UnsealError(
            f"Expected {EXPECTED_RESERVE_HALF2_COUNT} reserve_half2 rows in 2Wiki validation, found {len(selected_rows)}"
        )

    bank_passages: List[str] = []
    passage_norm_titles: List[str] = []
    seen_pairs: Dict[Tuple[str, str], int] = {}

    def _add(t: str, txt: str) -> int:
        k = (str(t).strip(), " ".join(str(txt).strip().split()))
        if k not in seen_pairs:
            seen_pairs[k] = len(bank_passages)
            bank_passages.append(format_passage(k[0], k[1]))
            passage_norm_titles.append(norm_title(k[0]))
        return seen_pairs[k]

    meta_out: List[Dict[str, Any]] = []
    hard_distractors: List[Tuple[str, str]] = []
    gold_norm_titles: set[str] = set()
    type_counts: Counter[str] = Counter()

    for _, ex in selected_rows:
        iid = str(ex["id"])
        assert iid in reserve_id_set
        qtype = str(ex.get("type", ""))
        type_counts[qtype] += 1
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
        native_distractors: List[Tuple[str, str]] = []
        for t, txt in t_to_txt.items():
            if t not in (t1, t2):
                hard_distractors.append((t, txt))
                native_distractors.append((t, txt))

        ans = str(ex["answer"]).strip()
        meta_out.append(
            {
                "item_id": iid,
                "question_type": qtype,
                "question": q_str,
                "answer": ans,
                "aliases": [ans],
                "answer_type": classify_answer_type(ans),
                "bridge_answer": t2,
                "hop1_title": t1,
                "hop2_title": t2,
                "is_verbatim_bridge": bool(is_verb),
                "gold_bank_pair": [g1, g2],
                "native_distractor_titles": [t for t, _ in native_distractors],
            }
        )

    for t, txt in hard_distractors:
        _add(t, txt)
    reserve_context_len = len(bank_passages)

    ds_train = w2_hf["train"]
    dup_title_from_train = 0
    for ex in ds_train:
        ctx = ex["context"]
        for t, sents in zip(ctx["title"], ctx["sentences"]):
            txt = " ".join(sents)
            k = (str(t).strip(), " ".join(str(txt).strip().split()))
            if k not in seen_pairs:
                seen_pairs[k] = len(bank_passages)
                bank_passages.append(format_passage(k[0], k[1]))
                nt = norm_title(k[0])
                passage_norm_titles.append(nt)
                if nt in gold_norm_titles:
                    dup_title_from_train += 1

    final_ids = [str(m["item_id"]) for m in meta_out]
    if sha256_id_list(final_ids) != EXPECTED_RESERVE_HALF2_SHA256:
        raise Stage3UnsealError("Built reserve_half2 meta IDs failed SHA-256 verification!")
    for m in meta_out:
        g1, g2 = int(m["gold_bank_pair"][0]), int(m["gold_bank_pair"][1])
        if not (0 <= g1 < len(bank_passages) and 0 <= g2 < len(bank_passages) and g1 != g2):
            raise Stage3UnsealError(f"Invalid gold_bank_pair for {m['item_id']}: {(g1, g2)}")
    assert_no_swe_sealed(final_ids, context="stage3_reserve_half2_bank_built")

    pkg = {
        "meta": meta_out,
        "bank_passages": bank_passages,
        "passage_norm_titles": passage_norm_titles,
        "reserve_context_len": reserve_context_len,
        "train_added_passages": len(bank_passages) - reserve_context_len,
        "train_passages_sharing_reserve_gold_norm_title": dup_title_from_train,
        "reserve_type_counts": dict(type_counts),
        "reserve_half2_count": len(meta_out),
        "reserve_half2_sha256": EXPECTED_RESERVE_HALF2_SHA256,
        "unseal_receipt": receipt,
    }
    bank_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = bank_p.with_name(f".{bank_p.name}.tmp.{os.getpid()}")
    torch.save(pkg, tmp_p)
    os.replace(tmp_p, bank_p)
    print(
        f"[STAGE 3 RESERVE_HALF2 BANK BUILT] {bank_p} in {time.time() - t0:.1f}s | "
        f"N={len(meta_out)} (2643/2643 gold pairs) | Bank={len(bank_passages):,} | SWE-sealed=407 UNTOUCHED",
        flush=True,
    )
    return pkg


def build_reserve_half2_unrooted_d20_pools(
    ckpt_dir: Path | str = STAGE3_LOCKED_CKPT_REL,
    bank_pkg: Optional[Dict[str, Any]] = None,
    bm25: Optional[FastSparseBM25] = None,
    seed: int = 42,
    target_k: int = 20,
    receipt_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    check_git_prereg: bool = True,
) -> List[Dict[str, Any]]:
    verify_stage3_lock(
        ckpt_dir=ckpt_dir,
        repo_root=repo_root,
        require_canonical_path=True,
        check_git_prereg=check_git_prereg,
        receipt_path=receipt_path,
    )
    cache_p = get_data_cache_dir("stage3_sealed") / f"reserve_half2_d{target_k}_seed{seed}.json"
    if cache_p.exists():
        items = json.loads(cache_p.read_text(encoding="utf-8"))
        ids = [str(it["item_id"]) for it in items]
        if len(ids) != EXPECTED_RESERVE_HALF2_COUNT or sha256_id_list(ids) != EXPECTED_RESERVE_HALF2_SHA256:
            raise Stage3UnsealError(f"Cached reserve_half2 d=20 pools SHA-256 mismatch at {cache_p}")
        assert_no_swe_sealed(ids, context=f"stage3_reserve_half2_d20:{cache_p}")
        return items

    if bank_pkg is None:
        bank_pkg = unseal_stage3_reserve_half2(
            ckpt_dir=ckpt_dir, receipt_path=receipt_path, repo_root=repo_root, check_git_prereg=check_git_prereg
        )
    bp: Sequence[str] = bank_pkg["bank_passages"]
    meta: Sequence[Dict[str, Any]] = bank_pkg["meta"]
    if bm25 is None:
        bm25 = FastSparseBM25(bp, verbose=False)

    from datasets import load_dataset

    w2_val = load_dataset("framolfese/2WikiMultihopQA")["validation"]
    id_to_row: Dict[str, Dict[str, Any]] = {}
    want_set = {str(m["item_id"]) for m in meta}
    for ex in w2_val:
        iid = str(ex["id"])
        if iid in want_set:
            id_to_row[iid] = ex

    rng = random.Random(int(seed))
    items_out: List[Dict[str, Any]] = []
    for m in meta:
        iid = str(m["item_id"])
        q_str = str(m["question"])
        ex = id_to_row[iid]
        ctx = ex["context"]
        t1, t2 = str(m["hop1_title"]), str(m["hop2_title"])
        t_to_txt = {t: " ".join(s) for t, s in zip(ctx["title"], ctx["sentences"])}
        gold_norm = {norm_title(t1), norm_title(t2)}

        raw_cands: List[Dict[str, Any]] = []
        seen_fmt: set[str] = set()
        for hop_idx, gt in enumerate((t1, t2)):
            txt = t_to_txt.get(gt, "")
            fp = format_passage(gt, txt)
            seen_fmt.add(fp)
            raw_cands.append(
                {
                    "title": gt,
                    "text": txt,
                    "formatted": fp,
                    "is_gold": True,
                    "hop_idx": hop_idx,
                    "source": "native_gold",
                }
            )
        for t, txt in t_to_txt.items():
            if t in (t1, t2):
                continue
            fp = format_passage(t, txt)
            if fp in seen_fmt:
                continue
            seen_fmt.add(fp)
            raw_cands.append(
                {
                    "title": t,
                    "text": txt,
                    "formatted": fp,
                    "is_gold": False,
                    "hop_idx": None,
                    "source": "native_distractor",
                }
            )
            if len(raw_cands) >= target_k:
                break

        if len(raw_cands) < target_k:
            hits = bm25.search_text_topk(q_str, k=target_k * 3)
            for pid in hits:
                fp = str(bp[int(pid)])
                if fp in seen_fmt:
                    continue
                pt = extract_passage_title(fp)
                if norm_title(pt) in gold_norm:
                    continue
                seen_fmt.add(fp)
                body = fp.split(":", 1)[1].strip() if ":" in fp else fp
                raw_cands.append(
                    {
                        "title": pt,
                        "text": body,
                        "formatted": fp,
                        "is_gold": False,
                        "hop_idx": None,
                        "source": "bm25_hard_distractor",
                    }
                )
                if len(raw_cands) >= target_k:
                    break

        perm = list(range(len(raw_cands)))
        rng.shuffle(perm)
        shuffled = [raw_cands[j] for j in perm]
        gold_indices = [idx for idx, c in enumerate(shuffled) if c["is_gold"]]
        hop_pairs = sorted((int(c["hop_idx"]), idx) for idx, c in enumerate(shuffled) if c["is_gold"])
        gold_hop_order = [idx for _, idx in hop_pairs]

        items_out.append(
            {
                "item_id": iid,
                "dataset": "2wiki_reserve_half2",
                "question": q_str,
                "answer": str(m["answer"]),
                "aliases": list(m.get("aliases") or [m["answer"]]),
                "n_hops": 2,
                "candidates": shuffled,
                "gold_indices": gold_indices,
                "gold_hop_order": gold_hop_order,
                "bridge_entities": [t2],
                "sufficient": 1,
                "meta": {
                    "question_type": str(m.get("question_type", "")),
                    "answer_type": str(m.get("answer_type", "")),
                    "is_verbatim_bridge": bool(m.get("is_verbatim_bridge", False)),
                },
            }
        )

    assert_no_swe_sealed([it["item_id"] for it in items_out], context="stage3_reserve_half2_d20_built")
    _atomic_write_json(cache_p, items_out)
    return items_out


def build_reserve_half2_controlled_sufficiency_pools(
    d20_items: Sequence[Dict[str, Any]],
    seed: int = 12345,
    target_k: int = 20,
) -> List[Dict[str, Any]]:
    from scry.data.pools import build_controlled_sufficiency_eval_pool

    assert_no_swe_sealed([str(it["item_id"]) for it in d20_items], context="stage3_reserve_half2_suff_input")
    cache_p = get_data_cache_dir("stage3_sealed") / f"reserve_half2_controlled_suff_k{target_k}_seed{seed}.json"
    if cache_p.exists():
        ctrl = json.loads(cache_p.read_text(encoding="utf-8"))
        assert_no_swe_sealed([str(it["item_id"]) for it in ctrl], context=f"stage3_reserve_half2_suff:{cache_p}")
        return ctrl

    rng = random.Random(int(seed))
    global_distractors: List[Dict[str, Any]] = []
    for it in d20_items:
        for c in it["candidates"]:
            if not c.get("is_gold"):
                global_distractors.append(c)

    out: List[Dict[str, Any]] = []
    for it in d20_items:
        u = rng.random()
        cands = [dict(c) for c in it["candidates"]]
        gold_pos = [i for i, c in enumerate(cands) if c.get("is_gold")]
        gold_titles = {norm_title(c.get("title", "")) for c in cands if c.get("is_gold")}
        existing_fmt = {str(c["formatted"]) for c in cands}

        def _pick_replacement() -> Dict[str, Any]:
            for _ in range(50):
                cand = global_distractors[rng.randrange(len(global_distractors))]
                if str(cand["formatted"]) not in existing_fmt and norm_title(cand.get("title", "")) not in gold_titles:
                    existing_fmt.add(str(cand["formatted"]))
                    rep = dict(cand)
                    rep["is_gold"] = False
                    rep["hop_idx"] = None
                    rep["source"] = "controlled_suff_backfill"
                    return rep
            rep = dict(global_distractors[0])
            rep["is_gold"] = False
            rep["hop_idx"] = None
            return rep

        if u < 0.50:
            mode = "full"
            suff = 1
        elif u < 0.85:
            mode = "drop_one_gold"
            suff = 0
            drop_i = rng.choice(gold_pos)
            cands[drop_i] = _pick_replacement()
        else:
            mode = "drop_all_gold"
            suff = 0
            for gi in gold_pos:
                cands[gi] = _pick_replacement()

        assert len(cands) == target_k
        new_gold = [i for i, c in enumerate(cands) if c.get("is_gold")]
        out.append(
            {
                "item_id": str(it["item_id"]),
                "dataset": "2wiki_reserve_half2_suff",
                "question": str(it["question"]),
                "answer": str(it["answer"]),
                "aliases": list(it.get("aliases") or [it["answer"]]),
                "n_hops": int(it["n_hops"]),
                "candidates": cands,
                "gold_indices": new_gold,
                "gold_hop_order": new_gold,
                "sufficient": suff,
                "dropout_mode": mode,
            }
        )
    assert_no_swe_sealed([it["item_id"] for it in out], context="stage3_reserve_half2_suff_built")
    _atomic_write_json(cache_p, out)
    return out
