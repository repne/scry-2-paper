"""Standalone `ScryRouter` Python SDK (eager BF16 default + packed Mixed W4/W8 GPTQ support).

  - Defaults to eager BF16 (`quantization="none"`, `mode="fast"` `bs=1`).
  - Supports `mode="order_invariant"` (`bs=2` forward+reversed ensemble for causal checkpoints).
  - Supports self-contained packed `uint8` Mixed W4/W8 GPTQ (`quantization="int4"`, `~0.52 GiB`
    at `0.8B` via `gptq_w4w8` and `~2.41 GiB` disk / `~2.48 GiB` VRAM at `4B` via
    `gptq_w4w8_compact`, zero `bitsandbytes` dependency).
  - Exposes `.route(question, candidates, bm25=None, operating_point=...)` as the public SDK API
    and `.predict_pool(...)` / `.predict_pool_batch(...)` for `scry.eval` harnesses.
"""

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
    compute_module_storage_bytes,
    load_quantized_scry_checkpoint,
    quantize_scry_model_int4,
    save_quantized_scry_checkpoint,
)
from scry.train.calibration import compute_bayes_prior_probs

VALID_SDK_MODES = ("fast", "order_invariant")
VALID_SDK_QUANTIZATIONS = ("none", "int4", "auto")
VALID_OPERATING_POINTS = ("id_tau_stop", "bayes_prior_pi025", "always_escalate")
VALID_SELECTION_POLICIES = ("auto", "bayes_f1", "bayes_f2", "map", "dynamic")


def _compute_operating_decision(
    p_suff: float,
    tau_stop_id: float,
    operating_point: str = "id_tau_stop",
    pi_live: float = 0.25,
    pi_cal: float = 0.50,
) -> tuple[bool, float]:
    """Return `(stop_search, p_sufficient_operating)` for the requested operating point."""
    op = str(operating_point)
    if op not in VALID_OPERATING_POINTS:
        raise ValueError(
            f"Unknown operating_point={op!r}; expected one of {VALID_OPERATING_POINTS}"
        )
    if op == "always_escalate":
        return False, float(p_suff)
    if op == "id_tau_stop":
        return bool(float(p_suff) >= float(tau_stop_id)), float(p_suff)
    # Closed-form Bayes prior shift (`pi_live=0.25` vs `pi_cal=0.50`) without touching any target labels.
    p_bayes = float(compute_bayes_prior_probs([float(p_suff)], pi_live=pi_live, pi_cal=pi_cal)[0])
    return bool(p_bayes >= float(tau_stop_id)), p_bayes


class ScryRouter:
    """Zero-decode multi-hop open-corpus controller & listwise context router SDK."""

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
        group_size: Optional[int] = None,
        embed_group_size: Optional[int] = None,
        quant_preset: Optional[str] = None,
        cal_items: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> "ScryRouter":
        """Wrap an existing in-memory `ScryModel` (optionally quantizing in-place to packed INT4/W4W8)."""
        if quantization not in ("none", "int4"):
            raise ValueError(f"quantization must be 'none' or 'int4', got {quantization!r}")
        qmeta: Optional[Dict[str, Any]] = None
        if quantization == "int4":
            qmeta = quantize_scry_model_int4(
                model,
                group_size=group_size,
                embed_group_size=embed_group_size,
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
        group_size: Optional[int] = None,
        embed_group_size: Optional[int] = None,
        quant_preset: Optional[str] = None,
        cal_items: Optional[Sequence[Dict[str, Any]]] = None,
        tokenizer: Optional[Any] = None,
    ) -> "ScryRouter":
        """Load a `ScryRouter` from a BF16 checkpoint or an exported packed-INT4 SDK directory.

        Defaults to eager BF16 (`quantization="none"`, `mode="fast"` `bs=1`, `dtype=torch.bfloat16`).
        When `quantization="int4"` on a BF16 checkpoint, selects `gptq_w4w8` (`g=32, embed_g=64`)
        at 0.8B and `gptq_w4w8_compact` (`g=128, embed_g=128`) at 4B unless overridden.
        """
        if quantization not in VALID_SDK_QUANTIZATIONS:
            raise ValueError(
                f"Unknown quantization={quantization!r}; expected one of {VALID_SDK_QUANTIZATIONS}"
            )
        if mode not in VALID_SDK_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {VALID_SDK_MODES}")

        cdir = Path(path_or_dir)
        if not (cdir / "scry_config.json").is_file() and (cdir / "final" / "scry_config.json").is_file():
            cdir = cdir / "final"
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

        # Standard BF16 checkpoint directory (`backbone/model.safetensors`).
        model = ScryModel.from_checkpoint(
            cdir, dtype=dtype, device=device, local_files_only=local_files_only
        )
        qmeta = {}
        if eff_quant == "int4":
            qmeta = quantize_scry_model_int4(
                model,
                group_size=group_size,
                embed_group_size=embed_group_size,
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
    def set_temperature(self) -> float:
        return float(getattr(self.model, "set_temperature", 1.0))

    @property
    def set_card_bias(self) -> List[float]:
        return list(getattr(self.model, "set_card_bias", [0.0, 0.0, 0.0, 0.0]))

    @property
    def bayes_tau_stop_equiv(self) -> float:
        t = min(max(self.tau_stop, 1e-6), 1.0 - 1e-6)
        return float(1.0 / (1.0 + math.exp(-(math.log(t / (1.0 - t)) + math.log(3.0)))))

    def memory_footprint_mb(self) -> Dict[str, Any]:
        """Return deduplicated in-memory parameter + buffer footprint (MB) of the loaded router."""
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

    def _format_route_output(
        self,
        raw: Dict[str, Any],
        cand_texts: Sequence[str],
        operating_point: str,
        eff_mode: str,
        selection_policy: str = "auto",
    ) -> Dict[str, Any]:
        pol = str(selection_policy)
        if pol not in VALID_SELECTION_POLICIES:
            raise ValueError(
                f"Unknown selection_policy={pol!r}; expected one of {VALID_SELECTION_POLICIES}"
            )
        selected_dynamic = [int(i) for i in raw["selected_dynamic"]]
        if pol == "auto":
            if "set_selected_f1" in raw:
                selected_indices = [int(i) for i in raw["set_selected_f1"]]
                eff_policy = "bayes_f1"
            else:
                selected_indices = list(selected_dynamic)
                eff_policy = "dynamic"
        elif pol == "dynamic":
            selected_indices = list(selected_dynamic)
            eff_policy = "dynamic"
        else:
            key_map = {
                "bayes_f1": "set_selected_f1",
                "bayes_f2": "set_selected_f2",
                "map": "set_selected_map",
            }
            raw_key = key_map[pol]
            if raw_key not in raw:
                raise ValueError(
                    f"selection_policy={pol!r} requires a Scry 2 checkpoint with LinkSetHead ({raw_key!r} missing)."
                )
            selected_indices = [int(i) for i in raw[raw_key]]
            eff_policy = pol

        selected_texts = [cand_texts[i] for i in selected_indices if 0 <= i < len(cand_texts)]
        p_suff = float(raw["p_sufficient"])
        stop_search, p_suff_op = _compute_operating_decision(
            p_suff=p_suff,
            tau_stop_id=self.tau_stop,
            operating_point=operating_point,
        )

        out: Dict[str, Any] = {
            "selected_indices": selected_indices,
            "selected_dynamic": selected_dynamic,
            "selected_texts": selected_texts,
            "selection_policy": eff_policy,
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
        # Pass through Scry V2 Head 1B & Head 1C outputs transparently when present.
        for v2_key in (
            "subset_logits_162",
            "raw_subset_logits_162",
            "top8_indices",
            "set_top_m_cands",
            "set_selected_by_k",
            "set_selected_f1",
            "set_selected_f2",
            "set_selected_map",
            "set_expected_f1_best",
            "set_top_subsets",
            "set_temperature",
            "set_card_bias",
            "count_pred",
            "count_logits",
            "count_selected",
            "top4_cand_token_weights",
            "per_cand_token_scores",
            "set_raw_subset_logits",
            "set_subset_logits",
            "set_subset_valid",
            "set_pi",
            "set_slot_valid",
        ):
            if v2_key in raw:
                out[v2_key] = raw[v2_key]
        return out

    @torch.inference_mode()
    def route(
        self,
        question: str,
        candidates: Sequence[Any],
        bm25: Optional[Any] = None,
        operating_point: str = "id_tau_stop",
        mode: Optional[str] = None,
        selection_policy: str = "auto",
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        cand_bi_use_flex: Optional[bool] = None,
        decode_spans: bool = True,
        bridge_anchor_mode: Optional[str] = None,
        return_set_logits: bool = False,
    ) -> Dict[str, Any]:
        """Run a single zero-decode eager forward pass and emit route, sufficiency, bridge terms & spans."""
        eff_mode = self.mode if mode is None else str(mode)
        if eff_mode not in VALID_SDK_MODES:
            raise ValueError(f"Unknown mode={eff_mode!r}; expected one of {VALID_SDK_MODES}")
        use_bidir = eff_mode == "order_invariant"

        cand_texts = [extract_candidate_text(c) for c in candidates]
        raw = self.model.predict_pool(
            question=question,
            candidates=cand_texts,
            bm25=bm25,
            use_compiled=False,  # Eager BF16/INT4 runtime default.
            bidir_ensemble=use_bidir,
            return_set_logits=return_set_logits,
            ada_cfg=ada_cfg,
            glr_cfg=glr_cfg,
            cand_bi_use_flex=cand_bi_use_flex,
            decode_spans=decode_spans,
            bridge_anchor_mode=bridge_anchor_mode,
        )
        return self._format_route_output(
            raw=raw,
            cand_texts=cand_texts,
            operating_point=operating_point,
            eff_mode=eff_mode,
            selection_policy=selection_policy,
        )

    def predict_pool(
        self,
        question: str,
        candidates: Sequence[Any],
        bm25: Optional[Any] = None,
        use_compiled: bool = False,
        bidir_ensemble: Optional[bool] = None,
        operating_point: str = "id_tau_stop",
        selection_policy: str = "auto",
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        cand_bi_use_flex: Optional[bool] = None,
        decode_spans: bool = True,
        bridge_anchor_mode: Optional[str] = None,
        return_set_logits: bool = False,
    ) -> Dict[str, Any]:
        """Harness-compatible alias for `route(...)` plugging directly into `scry/eval/`."""
        del use_compiled  # Eager runtime is the canonical SDK path.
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
            selection_policy=selection_policy,
            ada_cfg=ada_cfg,
            glr_cfg=glr_cfg,
            cand_bi_use_flex=cand_bi_use_flex,
            decode_spans=decode_spans,
            bridge_anchor_mode=bridge_anchor_mode,
            return_set_logits=return_set_logits,
        )

    @torch.inference_mode()
    def predict_pool_batch(
        self,
        questions: Sequence[str],
        candidates_list: Sequence[Sequence[Any]],
        *,
        bm25: Optional[Any] = None,
        cand_bi_use_flex: Optional[bool] = None,
        batch_size: int = 16,
        decode_spans: bool = True,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        bridge_anchor_mode: Optional[str] = None,
        operating_point: str = "id_tau_stop",
        mode: Optional[str] = None,
        selection_policy: str = "auto",
        return_set_logits: bool = False,
    ) -> List[Dict[str, Any]]:
        """Batched pool routing honoring `mode`, `operating_point`, and `selection_policy` identically to `route()`."""
        eff_mode = self.mode if mode is None else str(mode)
        if eff_mode not in VALID_SDK_MODES:
            raise ValueError(f"Unknown mode={eff_mode!r}; expected one of {VALID_SDK_MODES}")
        use_bidir = eff_mode == "order_invariant"

        cand_texts_list = [[extract_candidate_text(c) for c in cands] for cands in candidates_list]
        raw_list = self.model.predict_pool_batch(
            questions=questions,
            candidates_list=cand_texts_list,
            bm25=bm25,
            cand_bi_use_flex=cand_bi_use_flex,
            batch_size=batch_size,
            decode_spans=decode_spans,
            ada_cfg=ada_cfg,
            glr_cfg=glr_cfg,
            return_set_logits=return_set_logits,
            bridge_anchor_mode=bridge_anchor_mode,
            bidir_ensemble=use_bidir,
        )
        return [
            self._format_route_output(
                raw=raw,
                cand_texts=cand_texts,
                operating_point=operating_point,
                eff_mode=eff_mode,
                selection_policy=selection_policy,
            )
            for raw, cand_texts in zip(raw_list, cand_texts_list)
        ]

    def export_int4(
        self,
        save_dir: str | Path,
        group_size: Optional[int] = None,
        embed_group_size: Optional[int] = None,
        quant_preset: Optional[str] = None,
        cal_items: Optional[Sequence[Dict[str, Any]]] = None,
        extra_manifest: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Export this router in packed INT4 / Mixed W4W8 SDK format (~0.52 GiB at 0.8B; ~2.41 GiB disk at 4B)."""
        if self.quantization != "int4":
            self.quant_meta = quantize_scry_model_int4(
                self.model,
                group_size=group_size,
                embed_group_size=embed_group_size,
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
        """Export this router in eager BF16 SDK format (~1.5 GiB at 0.8B; ~7.85 GiB at 4B)."""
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
