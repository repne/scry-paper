from __future__ import annotations

import copy
import json
import os
import time
import types
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from scry.data.bm25 import STOPWORDS, bm25_tokenize, score_pool_bm25
from scry.data.code_locks import assert_pool_stage2_locks, assert_stage2_locks
from scry.data.stage2_code import alias_pool_paths
from scry.eval.answerer import (
    _batch_tokenize_exact,
    build_qa_prompt,
    clear_prompt_memo,
    evaluate_answerer_on_selections,
    get_chat_parts,
    is_offline_mode,
    load_frozen_answerer,
)
from scry.eval.harness import ControllerPredictor
from scry.eval.metrics import (
    compute_em_and_f1,
    paired_binary_noninferiority,
    select_topk_indices,
    summarize_latency_ms,
)


def _write_json(path: Optional[Path], payload: Dict[str, Any]) -> None:
    if path is None:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, p)


class DualModeScryAdapter:
    def __init__(
        self,
        model: Any,
        bidir_ensemble: bool = False,
        use_compiled: bool = False,
        name: Optional[str] = None,
    ):
        self.model = model
        self.bidir_ensemble = bool(bidir_ensemble)
        self.use_compiled = bool(use_compiled)
        self.name = name or ("scry_0_8b_bidir" if self.bidir_ensemble else "scry_0_8b_bs1")
        self.config = getattr(model, "config", None)
        self.packer = getattr(model, "packer", None)

    @property
    def tau_sel(self) -> float:
        heads = getattr(self.model, "heads", None)
        if heads is not None and hasattr(heads, "tau_sel"):
            t = heads.tau_sel
            return float(t.detach().cpu().item() if torch.is_tensor(t) else t)
        if hasattr(self.model, "tau_sel"):
            t = self.model.tau_sel
            return float(t.detach().cpu().item() if torch.is_tensor(t) else t)
        return 0.5

    @property
    def tau_stop(self) -> float:
        heads = getattr(self.model, "heads", None)
        if heads is not None and hasattr(heads, "tau_stop"):
            t = heads.tau_stop
            return float(t.detach().cpu().item() if torch.is_tensor(t) else t)
        if hasattr(self.model, "tau_stop"):
            t = self.model.tau_stop
            return float(t.detach().cpu().item() if torch.is_tensor(t) else t)
        return 0.5

    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[Any] = None,
    ) -> Dict[str, Any]:
        return self.model.predict_pool(
            question,
            candidates,
            bm25=bm25,
            use_compiled=self.use_compiled,
            bidir_ensemble=self.bidir_ensemble,
        )


def get_router_thresholds(router: Any) -> Tuple[float, float]:
    tau_sel = 0.5
    tau_stop = 0.5
    for obj in (router, getattr(router, "model", None), getattr(router, "heads", None), getattr(getattr(router, "model", None), "heads", None)):
        if obj is None:
            continue
        if hasattr(obj, "tau_sel"):
            v = getattr(obj, "tau_sel")
            if v is not None:
                tau_sel = float(v.detach().cpu().item() if torch.is_tensor(v) else v)
                break
    for obj in (router, getattr(router, "model", None), getattr(router, "heads", None), getattr(getattr(router, "model", None), "heads", None)):
        if obj is None:
            continue
        if hasattr(obj, "tau_stop"):
            v = getattr(obj, "tau_stop")
            if v is not None:
                tau_stop = float(v.detach().cpu().item() if torch.is_tensor(v) else v)
                break
    return tau_sel, tau_stop


def load_stage2_router_checkpoint(
    arm: str,
    ckpt_path: Path,
    device: str = "cuda:0",
    min_query_tokens: int = 512,
    compiled: bool = False,
    bidir_ensemble: Optional[bool] = None,
) -> Any:
    dev = torch.device(device)
    if arm in ("scry_0_8b", "scry_0_8b_bs1", "scry_0_8b_bidir"):
        from scry.models.scry_model import ScryModel

        model = ScryModel.from_checkpoint(ckpt_path, device=dev, local_files_only=True)
        q_lim = max(int(getattr(model.config, "max_query_tokens", 128)), int(min_query_tokens))
        model.config.max_query_tokens = q_lim
        if hasattr(model, "packer") and hasattr(model.packer, "max_query_tokens"):
            model.packer.max_query_tokens = q_lim
        use_bidir = (arm == "scry_0_8b_bidir") if bidir_ensemble is None else bool(bidir_ensemble)
        model.bidir_ensemble = use_bidir
        if compiled:
            model.compile_for_inference(batch_sizes=(2 if use_bidir else 1,))
        canonical_name = arm if arm in ("scry_0_8b_bs1", "scry_0_8b_bidir") else (
            "scry_0_8b_bidir" if use_bidir else "scry_0_8b"
        )
        model.name = canonical_name
        return DualModeScryAdapter(model, bidir_ensemble=use_bidir, use_compiled=compiled, name=canonical_name)

    if arm == "pairwise_ce_0_8b":
        from scry.models.pairwise_ce import PairwiseCEModel

        model = PairwiseCEModel.from_checkpoint(ckpt_path, device=dev, local_files_only=True)
        model.name = "pairwise_ce_0_8b"
        q_lim = max(int(getattr(model.config, "max_query_tokens", 128)), int(min_query_tokens))
        model.config.max_query_tokens = q_lim
        return model

    raise ValueError(f"Unsupported Stage-2 router arm: {arm}")


class Last2BM25CodePredictor:
    name = "last2_bm25"

    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[Any] = None,
        last2_query: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        q_use = str(last2_query) if (last2_query is not None and str(last2_query).strip()) else str(question)
        scores = score_pool_bm25(q_use, candidates)
        ms = 1000.0 * (time.perf_counter() - t0)
        return {
            "scores": scores,
            "probs": None,
            "selected_dynamic": None,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": ms,
        }


class WordOverlapC2Predictor:
    name = "word_overlap"

    def score_requirements(self, draft: str, reqs: Sequence[str], clauses: Sequence[str]) -> List[float]:
        dw = {w for w in bm25_tokenize(draft) if w not in STOPWORDS and len(w) > 2}
        scores: List[float] = []
        for r in reqs:
            rw = {w for w in bm25_tokenize(r) if w not in STOPWORDS and len(w) > 2}
            scores.append(float(len(rw & dw)) / float(len(rw)) if rw else 0.0)
        return scores


def _clone_cache_val(v: Any) -> Any:
    if torch.is_tensor(v):
        return v.clone()
    if isinstance(v, dict):
        return {k: (t.clone() if torch.is_tensor(t) else copy.deepcopy(t)) for k, t in v.items()}
    return copy.deepcopy(v)


class FrozenQwen08BC2Predictor:
    name = "frozen_qwen35_0_8b"

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-0.8B",
        device: str = "cuda:0",
        local_files_only: Optional[bool] = None,
        tokenizer_id: Optional[str] = None,
        chat_model_id: Optional[str] = None,
        name: Optional[str] = None,
        head_weights: Optional[torch.Tensor] = None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

        self.model_id = str(model_id)
        self.tokenizer_id = str(tokenizer_id) if tokenizer_id is not None else self.model_id
        self.chat_model_id = str(chat_model_id) if chat_model_id is not None else self.model_id
        if name is not None:
            self.name = str(name)
        self.device = torch.device(device)
        offline = is_offline_mode() if local_files_only is None else bool(local_files_only)
        self.tok = AutoTokenizer.from_pretrained(self.tokenizer_id, trust_remote_code=True, local_files_only=offline)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                self.model_id, dtype=torch.bfloat16, trust_remote_code=True, local_files_only=offline
            )
            .to(self.device)
            .eval()
        )
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = True
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.user_hdr, _, _ = get_chat_parts(self.tok, self.chat_model_id)
        self.full_layers = [
            (i, l.self_attn)
            for i, l in enumerate(self.model.model.layers)
            if isinstance(getattr(l, "self_attn", None), Qwen3_5Attention)
        ]
        self.head_weights: Optional[torch.Tensor] = None
        if head_weights is not None:
            hw = head_weights.detach().float().cpu().reshape(-1)
            self.head_weights = hw / hw.sum().clamp(min=1e-12)
        self._null_qmax_cache: Dict[str, float] = {}
        self._null_state: Optional[Tuple[Any, List[Dict[str, Any]], int, torch.Tensor]] = None

    @classmethod
    def from_scry_checkpoint(
        cls,
        ckpt_path: Path,
        device: str = "cuda:0",
        name: Optional[str] = None,
        use_learned_head_weights: bool = False,
    ) -> "FrozenQwen08BC2Predictor":
        ckpt_dir = Path(ckpt_path)
        backbone_dir = ckpt_dir / "backbone" if (ckpt_dir / "backbone").is_dir() else ckpt_dir
        if not (backbone_dir / "config.json").exists():
            raise FileNotFoundError(f"Scry backbone directory missing config.json: {backbone_dir}")
        chat_model_id = "Qwen/Qwen3.5-0.8B"
        cfg_p = ckpt_dir / "scry_config.json"
        if cfg_p.exists():
            try:
                cfg_data = json.loads(cfg_p.read_text(encoding="utf-8"))
                if cfg_data.get("model_id"):
                    chat_model_id = str(cfg_data["model_id"])
            except Exception:
                pass
        tok_dir = ckpt_dir / "tokenizer"
        tokenizer_id = str(tok_dir) if tok_dir.is_dir() else chat_model_id
        head_weights: Optional[torch.Tensor] = None
        if use_learned_head_weights:
            heads_p = ckpt_dir / "scry_heads.pt"
            if not heads_p.exists():
                raise FileNotFoundError(f"scry_heads.pt required for use_learned_head_weights=True: {heads_p}")
            sd = torch.load(heads_p, map_location="cpu", weights_only=True)
            if "w" not in sd:
                raise KeyError(f"'w' missing from {heads_p}")
            head_weights = F.softmax(sd["w"].detach().float().reshape(-1), dim=0)
        resolved_name = name or ("scry_0_8b_w_weighted_c2" if use_learned_head_weights else "scry_0_8b_backbone_c2")
        return cls(
            model_id=str(backbone_dir),
            device=device,
            local_files_only=True,
            tokenizer_id=tokenizer_id,
            chat_model_id=chat_model_id,
            name=resolved_name,
            head_weights=head_weights,
        )

    def _snapshot(self, cache: Any) -> List[Dict[str, Any]]:
        return [{k: _clone_cache_val(v) for k, v in lay.__dict__.items()} for lay in cache.layers]

    def _restore(self, cache: Any, snap: List[Dict[str, Any]]) -> None:
        for lay, st in zip(cache.layers, snap):
            for k, v in st.items():
                setattr(lay, k, _clone_cache_val(v))

    @torch.inference_mode()
    def _ensure_null_draft(self) -> Tuple[Any, List[Dict[str, Any]], int, torch.Tensor]:
        if self._null_state is not None:
            return self._null_state
        pre = f"{self.user_hdr}Draft specification:\n"
        nd_str = pre + "This placeholder memo summarizes routine operational status across general internal services."
        enc = self.tok(nd_str, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        nd_tidx = [ti for ti, (cs, ce) in enumerate(enc["offset_mapping"]) if ce > len(pre) and ce > cs]
        nd_idx_t = torch.tensor(nd_tidx, dtype=torch.long, device=self.device)
        out = self.model.model(
            input_ids=torch.tensor([ids], dtype=torch.long, device=self.device),
            use_cache=True,
            return_dict=True,
        )
        cache = getattr(out, "cache", None) or out.past_key_values
        snap = self._snapshot(cache)
        self._null_state = (cache, snap, len(ids), nd_idx_t)
        return self._null_state

    @torch.inference_mode()
    def _score_req_branch(
        self, cache_obj: Any, snap_obj: List[Dict[str, Any]], s_len: int, d_idx_t: torch.Tensor, req_txt: str
    ) -> float:
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

        self._restore(cache_obj, snap_obj)
        br_str = f"\n\nRequirement: {req_txt}"
        ids_br = self.tok.encode(br_str, add_special_tokens=False)
        q_s_rel = min(len(self.tok.encode("\n\nRequirement:", add_special_tokens=False)), len(ids_br) - 1)
        q_e_rel = len(ids_br)
        cap_head_qmax: List[torch.Tensor] = []
        orig_fwds: Dict[int, Any] = {}

        def _mw(l_idx: int, orig_fn: Any):
            def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                out_f = orig_fn(
                    hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs
                )
                inp_sh = hidden_states.shape[:-1]
                hd = self_attn.head_dim
                q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*inp_sh, -1, hd * 2), 2, dim=-1)
                q_s = self_attn.q_norm(q_s).transpose(1, 2)
                cos, sin = position_embeddings
                q_s, _ = apply_rotary_pos_emb(q_s, q_s, cos, sin)
                k_full = cache_obj.layers[l_idx].keys
                k_rep = repeat_kv(k_full, self_attn.num_key_value_groups)
                logits = (torch.matmul(q_s[0, :, q_s_rel:q_e_rel, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                q_abs = torch.arange(s_len + q_s_rel, s_len + q_e_rel, device=logits.device).unsqueeze(1)
                k_abs = torch.arange(k_full.shape[2], device=logits.device).unsqueeze(0)
                logits = logits.masked_fill(k_abs > q_abs, -1e9)
                probs = F.softmax(logits, dim=-1)[:, :, d_idx_t]
                cap_head_qmax.append(probs.max(dim=-1).values.mean(dim=-1).detach().float().cpu())
                return out_f

            return _w

        try:
            for l_idx, mod in self.full_layers:
                orig_fwds[l_idx] = mod.forward
                mod.forward = types.MethodType(_mw(l_idx, orig_fwds[l_idx]), mod)
            _ = self.model.model(
                input_ids=torch.tensor([ids_br], dtype=torch.long, device=self.device),
                cache=cache_obj,
                cache_position=torch.arange(s_len, s_len + len(ids_br), device=self.device),
                use_cache=True,
                return_dict=True,
            )
        finally:
            for l_idx, mod in self.full_layers:
                if l_idx in orig_fwds:
                    mod.forward = orig_fwds[l_idx]
        if not cap_head_qmax:
            return 0.0
        head_vec = torch.cat(cap_head_qmax, dim=0)
        if self.head_weights is not None:
            if head_vec.numel() != self.head_weights.numel():
                raise ValueError(
                    f"Head count mismatch: captured {head_vec.numel()} heads vs {self.head_weights.numel()} weights"
                )
            return float((head_vec * self.head_weights).sum().item())
        return float(head_vec.mean().item())

    @torch.inference_mode()
    def score_requirements(self, draft: str, reqs: Sequence[str], clauses: Sequence[str]) -> List[float]:
        nd_cache, nd_snap, nd_len, nd_idx_t = self._ensure_null_draft()
        for r in reqs:
            if r not in self._null_qmax_cache:
                self._null_qmax_cache[r] = self._score_req_branch(nd_cache, nd_snap, nd_len, nd_idx_t, r)

        pre_head = f"{self.user_hdr}Draft specification:\n"
        enc_d = self.tok(pre_head + draft, add_special_tokens=False, return_offsets_mapping=True)
        ids_d = enc_d["input_ids"]
        d_tidx = [ti for ti, (cs, ce) in enumerate(enc_d["offset_mapping"]) if ce > len(pre_head) and ce > cs]
        d_idx_t = torch.tensor(d_tidx, dtype=torch.long, device=self.device)
        out_d = self.model.model(
            input_ids=torch.tensor([ids_d], dtype=torch.long, device=self.device),
            use_cache=True,
            return_dict=True,
        )
        cache_d = getattr(out_d, "cache", None) or out_d.past_key_values
        snap_d = self._snapshot(cache_d)
        return [
            self._score_req_branch(cache_d, snap_d, len(ids_d), d_idx_t, r) - self._null_qmax_cache[r]
            for r in reqs
        ]


def summarize_code_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}

    def _agg(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        m = len(sub)
        if m == 0:
            return {"n": 0}
        out: Dict[str, Any] = {
            "n": m,
            "top1_pct": round(100.0 * float(np.mean([int(r["top1_hit"]) for r in sub])), 3),
            "hit3_pct": round(100.0 * float(np.mean([int(r["hit3_hit"]) for r in sub])), 3),
            "mrr": round(float(np.mean([float(r["mrr"]) for r in sub])), 4),
        }
        lats = [float(r["latency_ms"]) for r in sub if r.get("latency_ms") is not None]
        if lats:
            out["latency_ms"] = summarize_latency_ms(lats)
        return out

    summary: Dict[str, Any] = _agg(records)
    diffs = sorted({str(r["difficulty"]) for r in records if r.get("difficulty")})
    if diffs:
        summary["by_difficulty"] = {d: _agg([r for r in records if str(r.get("difficulty")) == d]) for d in diffs}
    repos = sorted({str(r["repo"]) for r in records if r.get("repo")})
    if repos and len(repos) <= 20:
        summary["by_repo"] = {rp: _agg([r for r in records if str(r.get("repo")) == rp]) for rp in repos}
    return summary


def evaluate_code_ranking(
    predictor: ControllerPredictor,
    items: Sequence[Dict[str, Any]],
    save_path: Optional[Path] = None,
    aliased_path_mode: bool = False,
    log_every: int = 100,
) -> Dict[str, Any]:
    assert_pool_stage2_locks(items, context=f"stage2_code:{predictor.name}:aliased={aliased_path_mode}")
    t0 = time.time()
    records: List[Dict[str, Any]] = []

    for idx, raw_it in enumerate(items):
        it = alias_pool_paths(raw_it) if aliased_path_mode else raw_it
        cand_strs = [str(c["formatted"]) for c in it["candidates"]]
        if isinstance(predictor, Last2BM25CodePredictor):
            l2q = (it.get("meta") or {}).get("last2_query")
            pred = predictor.predict_pool(str(it["question"]), cand_strs, last2_query=l2q)
        else:
            pred = predictor.predict_pool(str(it["question"]), cand_strs)

        scores = [float(x) for x in pred["scores"]]
        ranked = select_topk_indices(scores, k=len(cand_strs))
        gold_set = set(int(x) for x in it["gold_indices"])
        top1_hit = int(bool(ranked) and ranked[0] in gold_set)
        hit3_hit = int(any(r in gold_set for r in ranked[:3]))
        best_rank = min((pos + 1 for pos, r in enumerate(ranked) if r in gold_set), default=len(ranked) + 1)
        mrr = 1.0 / float(best_rank) if best_rank <= len(ranked) else 0.0

        meta = it.get("meta") or {}
        records.append(
            {
                "item_id": str(it["item_id"]),
                "dataset": str(it["dataset"]),
                "aliased_paths": bool(aliased_path_mode),
                "difficulty": meta.get("difficulty"),
                "repo": meta.get("repo") or meta.get("repo_name"),
                "gold_indices": [int(x) for x in it["gold_indices"]],
                "scores": [round(s, 5) for s in scores],
                "top3_indices": ranked[:3],
                "top1_hit": top1_hit,
                "hit3_hit": hit3_hit,
                "mrr": round(float(mrr), 6),
                "latency_ms": (round(float(pred["latency_ms"]), 3) if pred.get("latency_ms") is not None else None),
            }
        )
        if log_every > 0 and ((idx + 1) % log_every == 0 or (idx + 1) == len(items)):
            print(
                f"  [Code | {predictor.name} | aliased={aliased_path_mode}] {idx + 1}/{len(items)} "
                f"Top1={100.0 * np.mean([r['top1_hit'] for r in records]):.2f}% "
                f"Hit@3={100.0 * np.mean([r['hit3_hit'] for r in records]):.2f}% ({time.time() - t0:.1f}s)",
                flush=True,
            )

    summary = summarize_code_records(records)
    payload = {
        "arm": predictor.name,
        "evaluation": "stage2_code_routing",
        "dataset": str(items[0]["dataset"]) if items else "",
        "aliased_paths": bool(aliased_path_mode),
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    return payload


def evaluate_code_standard_and_aliased(
    predictor: ControllerPredictor,
    items: Sequence[Dict[str, Any]],
    out_dir: Path,
    dataset_tag: str,
    log_every: int = 100,
) -> Dict[str, Any]:
    std_path = out_dir / f"{dataset_tag}_standard_{predictor.name}.json"
    ali_path = out_dir / f"{dataset_tag}_aliased_{predictor.name}.json"
    cmp_path = out_dir / f"{dataset_tag}_stress_delta_{predictor.name}.json"

    std_res = evaluate_code_ranking(predictor, items, save_path=std_path, aliased_path_mode=False, log_every=log_every)
    ali_res = evaluate_code_ranking(predictor, items, save_path=ali_path, aliased_path_mode=True, log_every=log_every)

    std_top1 = [int(r["top1_hit"]) for r in std_res["items"]]
    ali_top1 = [int(r["top1_hit"]) for r in ali_res["items"]]
    std_h3 = [int(r["hit3_hit"]) for r in std_res["items"]]
    ali_h3 = [int(r["hit3_hit"]) for r in ali_res["items"]]

    delta_summary = {
        "arm": predictor.name,
        "dataset": dataset_tag,
        "n": len(items),
        "standard": std_res["summary"],
        "aliased": ali_res["summary"],
        "tango_aliased_vs_standard_top1": paired_binary_noninferiority(std_top1, ali_top1, margin_pp=0.0),
        "tango_aliased_vs_standard_hit3": paired_binary_noninferiority(std_h3, ali_h3, margin_pp=0.0),
    }
    _write_json(cmp_path, delta_summary)
    return delta_summary


def summarize_c2_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    omit = [int(r["correct"]) for r in records if r.get("kind") == "omission"]
    contra = [int(r["correct"]) for r in records if r.get("kind") == "contradiction"]
    all_h = [int(r["correct"]) for r in records]
    return {
        "n_total": len(records),
        "n_omission": len(omit),
        "n_contradiction": len(contra),
        "omission_acc_pct": round(100.0 * float(np.mean(omit)), 3) if omit else 0.0,
        "contradiction_acc_pct": round(100.0 * float(np.mean(contra)), 3) if contra else 0.0,
        "overall_acc_pct": round(100.0 * float(np.mean(all_h)), 3) if all_h else 0.0,
    }


def evaluate_c2_specificity(
    predictor: Any,
    items: Sequence[Dict[str, Any]],
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    records: List[Dict[str, Any]] = []
    arm_name = getattr(predictor, "name", type(predictor).__name__)

    for it in items:
        draft = str(it["draft"])
        reqs = [str(r) for r in it["reqs"]]
        clauses = [str(c) for c in it["clauses"]]
        if hasattr(predictor, "score_requirements"):
            scores = [float(x) for x in predictor.score_requirements(draft, reqs, clauses)]
        else:
            out = predictor.predict_pool(f"Draft specification:\n{draft}", reqs)
            scores = [float(x) for x in out["scores"]]
        pred_idx = int(min(range(len(scores)), key=lambda i: (scores[i], i)))
        correct = int(pred_idx == int(it["unmet_idx"]))
        records.append(
            {
                "item_id": str(it["item_id"]),
                "kind": str(it["kind"]),
                "unmet_idx": int(it["unmet_idx"]),
                "pred_idx": pred_idx,
                "correct": correct,
                "scores": [round(s, 6) for s in scores],
            }
        )

    summary = summarize_c2_records(records)
    payload = {
        "arm": arm_name,
        "evaluation": "c2_spec_vs_draft",
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    return payload


STAGE2_ANSWERER_REGISTRY: Dict[str, str] = {
    "qwen35_4b": "Qwen/Qwen3.5-4B",
    "qwen35_9b": "Qwen/Qwen3.5-9B",
    "llama31_8b": "meta-llama/Llama-3.1-8B-Instruct",
    "mistral_7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "qwen4_35b_a3b": "Qwen/Qwen4-35B-A3B",
}


def load_stage2_frozen_answerer(
    answerer_tag: str,
    device: torch.device,
    device_map: Optional[str] = None,
    local_files_only: Optional[bool] = None,
) -> Tuple[Any, Any, str]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    clear_prompt_memo()
    model_id = STAGE2_ANSWERER_REGISTRY.get(answerer_tag, answerer_tag)
    offline = is_offline_mode() if local_files_only is None else bool(local_files_only)
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True, local_files_only=offline)
    archs = list(getattr(cfg, "architectures", None) or [])
    is_qwen4_cg = any(a in ("Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration") for a in archs)

    if device_map is None and answerer_tag != "qwen4_35b_a3b" and not is_qwen4_cg:
        model, tok = load_frozen_answerer(model_id, device=device, local_files_only=offline)
        return model, tok, model_id

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=offline)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eff_device_map = device_map
    if eff_device_map is None and (answerer_tag == "qwen4_35b_a3b" or is_qwen4_cg) and device.type != "cpu":
        eff_device_map = "auto"

    kwargs: Dict[str, Any] = {
        "dtype": torch.bfloat16,
        "trust_remote_code": True,
        "local_files_only": offline,
    }
    if eff_device_map:
        kwargs["device_map"] = eff_device_map
        if eff_device_map == "auto" and is_qwen4_cg and torch.cuda.device_count() >= 2:
            kwargs["max_memory"] = {i: "65GiB" for i in range(torch.cuda.device_count())}

    if is_qwen4_cg:
        from transformers import AutoModelForImageTextToText

        use_eager_experts = os.environ.get("SCRY_QWEN4_EAGER_EXPERTS", "").strip() in ("1", "true", "True")
        if not use_eager_experts:
            cfg._experts_implementation = "grouped_mm"
            if getattr(cfg, "text_config", None) is not None:
                cfg.text_config._experts_implementation = "grouped_mm"
        model = AutoModelForImageTextToText.from_pretrained(model_id, config=cfg, use_kernels=False, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    if not eff_device_map:
        model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok, model_id


def _evaluate_via_openai_api(
    api_base: str,
    model_id: str,
    questions: Sequence[str],
    aliases_list: Sequence[Sequence[str]],
    selected_passages_list: Sequence[Sequence[str]],
    max_new_tokens: int = 20,
    timeout_s: float = 120.0,
) -> List[Dict[str, Any]]:
    url = api_base.rstrip("/") + "/chat/completions"
    out: List[Dict[str, Any]] = []
    for q, aliases, ps in zip(questions, aliases_list, selected_passages_list):
        prompt = build_qa_prompt(q, ps)
        body = json.dumps(
            {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": max_new_tokens,
            }
        ).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ms = 1000.0 * (time.perf_counter() - t0)
        pred = str(data["choices"][0]["message"]["content"] or "").strip().split("\n")[0].strip()
        usage = data.get("usage") or {}
        em, f1 = compute_em_and_f1(pred, aliases)
        ptoks = int(usage.get("prompt_tokens", 0))
        out.append(
            {
                "pred_ans": pred,
                "em_hit": int(em),
                "f1": float(f1),
                "prompt_toks": ptoks,
                "base_header_toks": 0,
                "net_passage_toks": ptoks,
                "gen_toks": int(usage.get("completion_tokens", 0)),
                "answerer_ms": round(ms, 3),
            }
        )
    return out


def _measure_base_header_toks(tok: Any, model_id: str, questions: Sequence[str]) -> List[int]:
    user_hdr, asst_hdr, _ = get_chat_parts(tok, model_id)
    texts = [f"{user_hdr}{build_qa_prompt(q, [])}{asst_hdr}" for q in questions]
    return [len(il) for il in _batch_tokenize_exact(tok, texts)]


def _compute_compression_ratios(
    mean_n_sel: float,
    mean_toks: float,
    mean_net_toks: float,
    ref: Optional[Dict[str, float]],
) -> Dict[str, Optional[float]]:
    if not ref:
        return {"passage_x": None, "total_token_x": None, "net_passage_token_x": None}
    ref_p = float(ref.get("mean_n_selected") or 0.0)
    ref_t = float(ref.get("mean_prompt_toks") or 0.0)
    ref_nt = float(ref.get("mean_net_passage_toks") or 0.0)
    return {
        "passage_x": round(ref_p / mean_n_sel, 3) if (ref_p > 0 and mean_n_sel > 0) else None,
        "total_token_x": round(ref_t / mean_toks, 3) if (ref_t > 0 and mean_toks > 0) else None,
        "net_passage_token_x": round(ref_nt / mean_net_toks, 3) if (ref_nt > 0 and mean_net_toks > 0) else None,
    }


def evaluate_cross_answerer_raw(
    answerer_tag: str,
    item_ids: Sequence[str],
    questions: Sequence[str],
    aliases_list: Sequence[Sequence[str]],
    passages_list: Sequence[Sequence[str]],
    chain_hits: Sequence[int],
    n_hops_list: Sequence[int],
    arm_name: str,
    dataset_name: str,
    device: torch.device,
    save_path: Optional[Path] = None,
    batch_size: int = 12,
    router_latencies_ms: Optional[Sequence[Optional[float]]] = None,
    stuffing_ref: Optional[Dict[str, float]] = None,
    stuffing_refs: Optional[Dict[str, Dict[str, float]]] = None,
    api_base: Optional[str] = None,
    loaded_model_tok: Optional[Tuple[Any, Any]] = None,
    max_prompt_len: int = 8192,
) -> Dict[str, Any]:
    assert_stage2_locks(item_ids, context=f"stage2_cross_ans:{answerer_tag}:{dataset_name}:{arm_name}")
    model_id = STAGE2_ANSWERER_REGISTRY.get(answerer_tag, answerer_tag)
    t0 = time.time()

    if api_base:
        ans_rows = _evaluate_via_openai_api(api_base, model_id, questions, aliases_list, passages_list)
    else:
        if loaded_model_tok is not None:
            model, tok = loaded_model_tok
        else:
            model, tok, _ = load_stage2_frozen_answerer(answerer_tag, device=device)
        eval_dev = device
        try:
            emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
            if emb is not None and hasattr(emb, "weight") and emb.weight.device.type != "meta":
                eval_dev = emb.weight.device
            else:
                p0_dev = next(model.parameters()).device
                if p0_dev.type != "meta":
                    eval_dev = p0_dev
        except StopIteration:
            pass
        base_hdr_toks = _measure_base_header_toks(tok, model_id, questions)
        t_ans0 = time.perf_counter()
        ans_rows = evaluate_answerer_on_selections(
            model=model,
            tok=tok,
            model_id=model_id,
            questions=questions,
            aliases_list=aliases_list,
            selected_passages_list=passages_list,
            device=eval_dev,
            batch_size=batch_size,
            max_prompt_len=max_prompt_len,
        )
        avg_ans_ms = 1000.0 * (time.perf_counter() - t_ans0) / max(1, len(item_ids))
        for ar, bht in zip(ans_rows, base_hdr_toks):
            ar["base_header_toks"] = int(bht)
            ar["net_passage_toks"] = max(0, int(ar["prompt_toks"]) - int(bht))
            if ar.get("answerer_ms") is None:
                ar["answerer_ms"] = round(avg_ans_ms, 3)

    records: List[Dict[str, Any]] = []
    for idx, (iid, nh, ps, ch, ar) in enumerate(zip(item_ids, n_hops_list, passages_list, chain_hits, ans_rows)):
        r_ms = float(router_latencies_ms[idx]) if (router_latencies_ms and router_latencies_ms[idx] is not None) else 0.0
        records.append(
            {
                "item_id": str(iid),
                "dataset": dataset_name,
                "n_hops": int(nh),
                "n_selected": len(ps),
                "chain_hit": int(ch),
                "router_ms": round(r_ms, 3),
                "total_ms": round(r_ms + float(ar.get("answerer_ms", 0.0)), 3),
                **ar,
            }
        )

    mean_n_sel = round(float(np.mean([r["n_selected"] for r in records])), 3) if records else 0.0
    mean_toks = round(float(np.mean([r["prompt_toks"] for r in records])), 1) if records else 0.0
    mean_net_toks = round(float(np.mean([r["net_passage_toks"] for r in records])), 1) if records else 0.0

    primary_ratios = _compute_compression_ratios(mean_n_sel, mean_toks, mean_net_toks, stuffing_ref)
    compression_by_ref: Dict[str, Dict[str, Optional[float]]] = {}
    if stuffing_refs:
        for rk, rv in stuffing_refs.items():
            compression_by_ref[str(rk)] = _compute_compression_ratios(mean_n_sel, mean_toks, mean_net_toks, rv)

    summary: Dict[str, Any] = {
        "n": len(records),
        "answerer_tag": answerer_tag,
        "answerer_model_id": model_id,
        "dataset": dataset_name,
        "arm": arm_name,
        "chain_in_ctx_pct": round(100.0 * float(np.mean([r["chain_hit"] for r in records])), 3) if records else 0.0,
        "e2e_em_pct": round(100.0 * float(np.mean([r["em_hit"] for r in records])), 3) if records else 0.0,
        "e2e_f1_pct": round(100.0 * float(np.mean([r["f1"] for r in records])), 3) if records else 0.0,
        "mean_n_selected": mean_n_sel,
        "mean_prompt_toks": mean_toks,
        "mean_net_passage_toks": mean_net_toks,
        "passage_compression_vs_stuffing_x": primary_ratios["passage_x"],
        "total_token_compression_vs_stuffing_x": primary_ratios["total_token_x"],
        "net_passage_token_compression_vs_stuffing_x": primary_ratios["net_passage_token_x"],
        "token_compression_vs_stuffing_x": primary_ratios["total_token_x"],
        "compression_by_ref": compression_by_ref,
        "mean_router_ms": round(float(np.mean([r["router_ms"] for r in records])), 3) if records else 0.0,
        "mean_answerer_ms": round(float(np.mean([r["answerer_ms"] for r in records])), 3) if records else 0.0,
        "mean_total_ms": round(float(np.mean([r["total_ms"] for r in records])), 3) if records else 0.0,
    }
    payload = {
        "evaluation": "stage2_cross_answerer",
        "answerer_tag": answerer_tag,
        "answerer_model_id": model_id,
        "dataset": dataset_name,
        "arm": arm_name,
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    return payload


def evaluate_cross_answerer_on_pools(
    answerer_tag: str,
    items: Sequence[Dict[str, Any]],
    selected_indices_list: Sequence[Sequence[int]],
    arm_name: str,
    dataset_name: str,
    device: torch.device,
    save_path: Optional[Path] = None,
    batch_size: int = 12,
    router_latencies_ms: Optional[Sequence[Optional[float]]] = None,
    stuffing_mean_prompt_toks: Optional[float] = None,
    stuffing_ref: Optional[Dict[str, float]] = None,
    stuffing_refs: Optional[Dict[str, Dict[str, float]]] = None,
    api_base: Optional[str] = None,
    loaded_model_tok: Optional[Tuple[Any, Any]] = None,
    max_prompt_len: int = 8192,
) -> Dict[str, Any]:
    assert_pool_stage2_locks(items, context=f"stage2_cross_ans:{answerer_tag}:{dataset_name}:{arm_name}")
    ref = dict(stuffing_ref) if stuffing_ref else (
        {"mean_prompt_toks": float(stuffing_mean_prompt_toks)} if stuffing_mean_prompt_toks else None
    )
    passages_list = [
        [str(it["candidates"][int(i)]["formatted"]) for i in sel]
        for it, sel in zip(items, selected_indices_list)
    ]
    chain_hits = [
        int(bool(it["gold_indices"]) and set(int(x) for x in it["gold_indices"]).issubset({int(i) for i in sel}))
        for it, sel in zip(items, selected_indices_list)
    ]
    return evaluate_cross_answerer_raw(
        answerer_tag=answerer_tag,
        item_ids=[str(it["item_id"]) for it in items],
        questions=[str(it["question"]) for it in items],
        aliases_list=[list(it.get("aliases") or [it["answer"]]) for it in items],
        passages_list=passages_list,
        chain_hits=chain_hits,
        n_hops_list=[int(it["n_hops"]) for it in items],
        arm_name=arm_name,
        dataset_name=dataset_name,
        device=device,
        save_path=save_path,
        batch_size=batch_size,
        router_latencies_ms=router_latencies_ms,
        stuffing_ref=ref,
        stuffing_refs=stuffing_refs,
        api_base=api_base,
        loaded_model_tok=loaded_model_tok,
        max_prompt_len=max_prompt_len,
    )
