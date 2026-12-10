from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from scry.models.scry_model import ScryModel
from scry.models.tokens import extract_candidate_text
from scry.sdk.quantization import (
    DEFAULT_INT4_GROUP_SIZE,
    DEFAULT_QUANT_PRESET,
    compute_module_storage_bytes,
    load_quantized_scry_checkpoint,
    quantize_scry_model_int4,
    save_quantized_scry_checkpoint,
)
from scry.train.calibration import compute_bayes_prior_probs

VALID_SDK_MODES = ("fast", "order_invariant")
VALID_SDK_QUANTIZATIONS = ("none", "int4", "auto")
VALID_OPERATING_POINTS = ("id_tau_stop", "bayes_prior_pi025", "always_escalate")


def _compute_operating_decision(
    p_suff: float,
    tau_stop_id: float,
    operating_point: str = "id_tau_stop",
    pi_live: float = 0.25,
    pi_cal: float = 0.50,
) -> tuple[bool, float]:
    op = str(operating_point)
    if op not in VALID_OPERATING_POINTS:
        raise ValueError(
            f"Unknown operating_point={op!r}; expected one of {VALID_OPERATING_POINTS}"
        )
    if op == "always_escalate":
        return False, float(p_suff)
    if op == "id_tau_stop":
        return bool(float(p_suff) >= float(tau_stop_id)), float(p_suff)
    p_bayes = float(compute_bayes_prior_probs([float(p_suff)], pi_live=pi_live, pi_cal=pi_cal)[0])
    return bool(p_bayes >= float(tau_stop_id)), p_bayes


class ScryRouter:
    """Inference wrapper for Scry-0.8B checkpoints (BF16 and packed mixed W4/W8 GPTQ)."""

    def __init__(
        self,
        model: ScryModel,
        quantization: str = "none",
        mode: str = "fast",
        quant_meta: Optional[Dict[str, Any]] = None,
        source_dir: Optional[str | Path] = None,
    ) -> None:
        if mode not in VALID_SDK_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {VALID_SDK_MODES}")
        if quantization not in ("none", "int4"):
            raise ValueError(f"quantization must be 'none' or 'int4', got {quantization!r}")

        self.model: ScryModel = model
        self.model.eval()
        self.quantization: str = str(quantization)
        self.mode: str = str(mode)
        self.quant_meta: Dict[str, Any] = dict(quant_meta or {})
        self.source_dir: Optional[str] = str(source_dir) if source_dir is not None else None
        self.model.bidir_ensemble = self.mode == "order_invariant"

        q_tag = "int4" if self.quantization == "int4" else "bf16"
        m_tag = "bidir" if self.mode == "order_invariant" else "bs1"
        self.name: str = f"scry_router_{q_tag}_{m_tag}"

    @classmethod
    def from_model(
        cls,
        model: ScryModel,
        quantization: str = "none",
        mode: str = "fast",
        group_size: int = DEFAULT_INT4_GROUP_SIZE,
        quant_preset: str = DEFAULT_QUANT_PRESET,
        cal_items: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> "ScryRouter":
        if quantization not in ("none", "int4"):
            raise ValueError(f"quantization must be 'none' or 'int4', got {quantization!r}")
        qmeta: Optional[Dict[str, Any]] = None
        if quantization == "int4":
            qmeta = quantize_scry_model_int4(
                model,
                group_size=group_size,
                quant_preset=quant_preset,
                cal_items=cal_items,
            )
        return cls(model=model, quantization=quantization, mode=mode, quant_meta=qmeta)

    @classmethod
    def from_pretrained(
        cls,
        path_or_dir: str | Path,
        quantization: str = "none",
        mode: str = "fast",
        device: Optional[torch.device | str] = None,
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: bool = True,
        group_size: int = DEFAULT_INT4_GROUP_SIZE,
        quant_preset: str = DEFAULT_QUANT_PRESET,
        cal_items: Optional[Sequence[Dict[str, Any]]] = None,
        tokenizer: Optional[Any] = None,
    ) -> "ScryRouter":
        """Load a BF16 checkpoint or an exported mixed W4/W8 GPTQ directory."""
        if quantization not in VALID_SDK_QUANTIZATIONS:
            raise ValueError(
                f"Unknown quantization={quantization!r}; expected one of {VALID_SDK_QUANTIZATIONS}"
            )
        if mode not in VALID_SDK_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {VALID_SDK_MODES}")

        cdir = Path(path_or_dir)
        is_packed_int4_dir = (cdir / "quant_config.json").is_file() and (
            cdir / "quantized_backbone.safetensors"
        ).is_file()

        eff_quant = quantization
        if eff_quant == "auto":
            eff_quant = "int4" if is_packed_int4_dir else "none"

        if is_packed_int4_dir:
            if eff_quant == "none":
                raise ValueError(
                    f"{cdir} is a packed INT4 SDK export (no BF16 safetensors); "
                    "pass quantization='int4' or quantization='auto'."
                )
            qmeta = json.loads((cdir / "quant_config.json").read_text(encoding="utf-8"))
            model = load_quantized_scry_checkpoint(
                cdir, device=device, tokenizer=tokenizer, local_files_only=local_files_only
            )
            return cls(
                model=model,
                quantization="int4",
                mode=mode,
                quant_meta=qmeta,
                source_dir=cdir,
            )

        model = ScryModel.from_checkpoint(
            cdir, dtype=dtype, device=device, local_files_only=local_files_only
        )
        qmeta = {}
        if eff_quant == "int4":
            qmeta = quantize_scry_model_int4(
                model,
                group_size=group_size,
                quant_preset=quant_preset,
                cal_items=cal_items,
            )
        return cls(
            model=model,
            quantization=eff_quant,
            mode=mode,
            quant_meta=qmeta,
            source_dir=cdir,
        )

    @property
    def device(self) -> torch.device:
        return self.model.device

    @property
    def config(self) -> Any:
        return self.model.config

    @property
    def heads(self) -> Any:
        return self.model.heads

    @property
    def tau_sel(self) -> float:
        return float(self.model.heads.tau_sel.detach().cpu().item())

    @property
    def tau_stop(self) -> float:
        return float(self.model.heads.tau_stop.detach().cpu().item())

    @property
    def bayes_tau_stop_equiv(self) -> float:
        t = min(max(self.tau_stop, 1e-6), 1.0 - 1e-6)
        return float(1.0 / (1.0 + math.exp(-(math.log(t / (1.0 - t)) + math.log(3.0)))))

    def memory_footprint_mb(self) -> Dict[str, Any]:
        return compute_module_storage_bytes(self.model)

    def set_mode(self, mode: str) -> "ScryRouter":
        if mode not in VALID_SDK_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {VALID_SDK_MODES}")
        self.mode = str(mode)
        self.model.bidir_ensemble = self.mode == "order_invariant"
        q_tag = "int4" if self.quantization == "int4" else "bf16"
        m_tag = "bidir" if self.mode == "order_invariant" else "bs1"
        self.name = f"scry_router_{q_tag}_{m_tag}"
        return self

    @torch.inference_mode()
    def route(
        self,
        question: str,
        candidates: Sequence[Any],
        bm25: Optional[Any] = None,
        operating_point: str = "id_tau_stop",
        mode: Optional[str] = None,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run a single prefill pass returning selected passages, stopping flag, and bridge terms."""
        eff_mode = self.mode if mode is None else str(mode)
        if eff_mode not in VALID_SDK_MODES:
            raise ValueError(f"Unknown mode={eff_mode!r}; expected one of {VALID_SDK_MODES}")
        use_bidir = eff_mode == "order_invariant"

        cand_texts = [extract_candidate_text(c) for c in candidates]
        raw = self.model.predict_pool(
            question=question,
            candidates=cand_texts,
            bm25=bm25,
            use_compiled=False,
            bidir_ensemble=use_bidir,
            ada_cfg=ada_cfg,
            glr_cfg=glr_cfg,
        )

        selected_indices = [int(i) for i in raw["selected_dynamic"]]
        selected_texts = [cand_texts[i] for i in selected_indices]
        p_suff = float(raw["p_sufficient"])
        stop_search, p_suff_op = _compute_operating_decision(
            p_suff=p_suff,
            tau_stop_id=self.tau_stop,
            operating_point=operating_point,
        )

        return {
            "selected_indices": selected_indices,
            "selected_dynamic": selected_indices,
            "selected_texts": selected_texts,
            "scores": raw["scores"],
            "probs": raw["probs"],
            "p_sufficient": p_suff,
            "p_sufficient_operating": p_suff_op,
            "suff_logit": float(raw["suff_logit"]),
            "sufficient": stop_search,
            "stop_search": stop_search,
            "operating_point": str(operating_point),
            "mode": eff_mode,
            "quantization": self.quantization,
            "bridge_terms": raw["bridge_terms"],
            "spans": raw["spans"],
            "latency_ms": float(raw["latency_ms"]),
        }

    def predict_pool(
        self,
        question: str,
        candidates: Sequence[Any],
        bm25: Optional[Any] = None,
        use_compiled: bool = False,
        bidir_ensemble: Optional[bool] = None,
        operating_point: str = "id_tau_stop",
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        del use_compiled
        if bidir_ensemble is None:
            eff_mode = self.mode
        else:
            eff_mode = "order_invariant" if bool(bidir_ensemble) else "fast"
        return self.route(
            question=question,
            candidates=candidates,
            bm25=bm25,
            operating_point=operating_point,
            mode=eff_mode,
            ada_cfg=ada_cfg,
            glr_cfg=glr_cfg,
        )

    def export_int4(
        self,
        save_dir: str | Path,
        group_size: int = DEFAULT_INT4_GROUP_SIZE,
        quant_preset: str = DEFAULT_QUANT_PRESET,
        cal_items: Optional[Sequence[Dict[str, Any]]] = None,
        extra_manifest: Optional[Dict[str, Any]] = None,
    ) -> Path:
        if self.quantization != "int4":
            self.quant_meta = quantize_scry_model_int4(
                self.model,
                group_size=group_size,
                quant_preset=quant_preset,
                cal_items=cal_items,
            )
            self.quantization = "int4"
            self.set_mode(self.mode)
        out_dir = save_quantized_scry_checkpoint(
            self.model,
            save_dir=save_dir,
            quant_meta=self.quant_meta,
            extra_manifest=extra_manifest,
        )
        if self.source_dir is not None:
            src_cal = Path(self.source_dir) / "id_calibration.json"
            if src_cal.is_file():
                shutil.copy2(src_cal, out_dir / "id_calibration.json")
        return out_dir

    def export_bf16(
        self,
        save_dir: str | Path,
        extra_manifest: Optional[Dict[str, Any]] = None,
    ) -> Path:
        if self.quantization == "int4":
            raise ValueError("Cannot export BF16 from an already INT4-quantized ScryRouter.")
        out_dir = self.model.save_checkpoint(save_dir)
        if self.source_dir is not None:
            src_cal = Path(self.source_dir) / "id_calibration.json"
            if src_cal.is_file():
                shutil.copy2(src_cal, out_dir / "id_calibration.json")
        if extra_manifest is not None:
            bb_file = out_dir / "backbone" / "model.safetensors"
            w_mb = round(bb_file.stat().st_size / (1024.0 * 1024.0), 3) if bb_file.is_file() else None
            manifest = {**extra_manifest, "quantization": "none", "weights_mb": w_mb}
            with open(out_dir / "sdk_manifest.json", "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
        return out_dir
