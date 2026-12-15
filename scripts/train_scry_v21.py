#!/usr/bin/env python3
"""Progressive mixed-hop continuation trainer and calibrator for Scry 2.1 (0.8B and 4B).

Continues a frozen Scry 2 checkpoint on a disjoint mixture of single-hop (NQ-train + MS MARCO-train)
and multi-hop (MuSiQue + HotpotQA comparison; 2Wiki stays zero-shot out of domain) pools with:
  - 60-step head-only warm-attach before unfreezing the backbone and Head 1A parameters
  - 3-group parameter partition with decoupled gradient clipping (max_norm = 1.0)
  - Noise-isolated Head 2 BCE (masking sparse MS MARCO 1-hop negatives and detaching Head 1A features)
  - Neutral cardinality weights (1, 1, 1, 1) on LinkSetHead
  - Persistent FP32 master weights with constant-decay EMA (mu = 0.995) and non-destructive BF16 export
  - Disjunctive Head 1B / 1C / 1A calibration and 5-fold OOF Kish Clopper-Pearson Head 2 calibration
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn as nn
import torch.nn.functional as F

from scry.config import get_calibration_dir

from scry.data.v21_locks import assert_pool_v21_locks, get_v21_lock_hygiene_summary
from scry.data.v21_pools import get_verified_suff_view_slices, load_v21_eval_pools_bundle, strip_pred_record
from scry.eval.v21_calibration import (
    build_checkpoint_calibration_profiles,
    fit_head1a_tau_f1_1_4_on_val,
    fit_v21_head1b_on_fit,
    fit_v21_head1c_on_fit,
    fit_v21_head2_oof_kish_platt,
    select_shared_head1b_operating_point_on_val,
    select_shared_head1c_tau_prior_on_val,
)
from scry.models.scry_model import ScryModel
from scry.models.tokens import collate_packed_pools
from scry.train.schedule import assert_constant_k, per_step_permutation_rng
from scry.train.trainer import _cosine_lr_multiplier, seed_everything


@dataclass
class ContinuationConfig:
    """Locked hyperparameters for Scry 2.1 progressive continuation."""

    seed: int = 42
    ratio_1hop: float = 0.30
    total_steps: int = 1200
    warm_attach_steps: int = 60
    t_horizon: int = 2400
    warmup_steps: int = 80
    min_lr_ratio: float = 0.50
    lr_backbone: float = 5e-6
    lr_w: float = 3e-5
    lr_head: float = 2e-4
    lr_scale: float = 1.0
    weight_decay: float = 0.01
    batch_size: int = 1
    grad_accum: int = 8
    grad_clip_norm: float = 1.0
    ema_mu: float = 0.995
    fp32_master_weights: bool = True
    gdn_checkpointing: bool = True
    margin: float = 1.0
    margin_weight: float = 0.5
    member_bce_weight: float = 0.05
    span_weight: float = 0.5
    span_pos_weight: float = 20.0
    ablation_1a_weight: float = 0.5
    head1b_weight: float = 1.0
    head1c_weight: float = 1.0
    head1b_f1_weight: float = 0.5
    h2_w_1h_pos: float = 0.625
    h2_w_1h_neg: float = 2.0
    h2_loss_scale: float = 0.5
    frontier_only_head3: bool = True
    card_weights: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)


def build_three_group_param_partition(
    model: ScryModel,
    *,
    lr_backbone: float,
    lr_w: float,
    lr_head: float,
    weight_decay: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[nn.Parameter]]]:
    """Partition every model parameter into `head_fast`, `head1a_pool`, and `backbone_group`."""
    seen: set[int] = set()
    head_fast_decay: List[nn.Parameter] = []
    head_fast_nodecay: List[nn.Parameter] = []
    head1a_pool: List[nn.Parameter] = []
    bb_decay: List[nn.Parameter] = []
    bb_nodecay: List[nn.Parameter] = []

    def _add(mod: Optional[nn.Module], dst_d: List[nn.Parameter], dst_nd: List[nn.Parameter]) -> None:
        if mod is None:
            return
        for name, p in mod.named_parameters():
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            if p.ndim <= 1 or "bias" in name or "norm" in name:
                dst_nd.append(p)
            else:
                dst_d.append(p)

    _add(model.heads.suff_norm, head_fast_decay, head_fast_nodecay)
    _add(model.heads.suff_mlp, head_fast_decay, head_fast_nodecay)
    _add(getattr(model, "set_head", None), head_fast_decay, head_fast_nodecay)

    for pname in ("w", "b", "alpha_0", "alpha_1", "beta_0"):
        p = getattr(model.heads, pname)
        if id(p) not in seen:
            seen.add(id(p))
            head1a_pool.append(p)

    _add(model.backbone, bb_decay, bb_nodecay)
    for pname in ("span_log_scale", "span_bias"):
        p = getattr(model.heads, pname)
        if id(p) not in seen:
            seen.add(id(p))
            bb_nodecay.append(p)
    _add(getattr(model, "lm", None), bb_decay, bb_nodecay)
    _add(getattr(model, "rank_emb", None), bb_decay, bb_nodecay)

    param_groups: List[Dict[str, Any]] = []
    if head_fast_decay:
        param_groups.append(
            {"params": head_fast_decay, "lr": float(lr_head), "weight_decay": float(weight_decay), "role": "head_fast"}
        )
    if head_fast_nodecay:
        param_groups.append(
            {"params": head_fast_nodecay, "lr": float(lr_head), "weight_decay": 0.0, "role": "head_fast"}
        )
    if head1a_pool:
        param_groups.append({"params": head1a_pool, "lr": float(lr_w), "weight_decay": 0.0, "role": "head1a_pool"})
    if bb_decay:
        param_groups.append(
            {"params": bb_decay, "lr": float(lr_backbone), "weight_decay": float(weight_decay), "role": "backbone_group"}
        )
    if bb_nodecay:
        param_groups.append(
            {"params": bb_nodecay, "lr": float(lr_backbone), "weight_decay": 0.0, "role": "backbone_group"}
        )

    all_params = list(model.parameters())
    grouped = [p for g in param_groups for p in g["params"]]
    if {id(p) for p in grouped} != {id(p) for p in all_params}:
        raise RuntimeError("Optimizer parameter partition does not match model.parameters()")
    group_refs = {
        "head_fast": head_fast_decay + head_fast_nodecay,
        "head1a_pool": list(head1a_pool),
        "backbone_group": bb_decay + bb_nodecay,
    }
    return param_groups, group_refs


def compute_step_lrs(step_idx: int, cfg: ContinuationConfig) -> Dict[str, Any]:
    """Compute per-group learning rates and warm-attach freeze flags for optimizer step `step_idx`."""
    s = int(step_idx)
    wa = int(cfg.warm_attach_steps)
    th = max(1, int(cfg.t_horizon))
    scale = float(cfg.lr_scale)
    head_warmup = min(20, max(1, wa))
    lr_hf = float(cfg.lr_head) * scale * _cosine_lr_multiplier(s, th, head_warmup, cfg.min_lr_ratio)

    if s < wa:
        return {"frozen_backbone_and_1a": True, "lr_backbone": 0.0, "lr_w": 0.0, "lr_head": lr_hf}

    mult_bb = _cosine_lr_multiplier(s - wa, max(1, th - wa), int(cfg.warmup_steps), cfg.min_lr_ratio)
    return {
        "frozen_backbone_and_1a": False,
        "lr_backbone": float(cfg.lr_backbone) * scale * mult_bb,
        "lr_w": float(cfg.lr_w) * scale * mult_bb,
        "lr_head": lr_hf,
    }


def apply_step_lr_and_freeze(
    optimizer: torch.optim.Optimizer,
    group_refs: Mapping[str, Sequence[nn.Parameter]],
    lr_spec: Mapping[str, Any],
) -> None:
    freeze_bb = bool(lr_spec["frozen_backbone_and_1a"])
    for p in group_refs["head_fast"]:
        p.requires_grad = True
    for p in group_refs["head1a_pool"]:
        p.requires_grad = not freeze_bb
    for p in group_refs["backbone_group"]:
        p.requires_grad = not freeze_bb
    role_to_lr = {
        "head_fast": float(lr_spec["lr_head"]),
        "head1a_pool": float(lr_spec["lr_w"]),
        "backbone_group": float(lr_spec["lr_backbone"]),
    }
    for g in optimizer.param_groups:
        g["lr"] = role_to_lr[str(g["role"])]


def compute_detached_head2_suff_logits(model: ScryModel, out: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Recompute Head 2 logits with Head 1A scalar summaries detached so Head 2 noise never perturbs Head 1A."""
    feat = torch.cat(
        [
            out["h_suff"].float(),
            out["per_head_entropy"].detach().float(),
            out["per_head_top2_mass"].detach().float(),
            out["sorted_top6_scores"].detach().float(),
        ],
        dim=-1,
    )
    return model.heads.suff_mlp(model.heads.suff_norm(feat)).squeeze(-1)


def compute_noise_isolated_suff_loss(
    suff_logits: torch.Tensor,
    sufficient: torch.Tensor,
    is_onehop: Sequence[bool],
    datasets: Sequence[str],
    *,
    p_suff1_given_mh: float = 0.50,
    w_1h_pos: float = 0.625,
    w_1h_neg: float = 2.0,
    loss_scale: float = 0.5,
) -> torch.Tensor:
    """Weighted float32 Head 2 BCE masking sparse-qrel MS MARCO 1-hop negatives."""
    logits_f = suff_logits.float()
    y_f = sufficient.float()
    valid = y_f >= 0.0
    if not bool(valid.any()):
        return logits_f.sum() * 0.0

    pmh = min(max(float(p_suff1_given_mh), 1e-4), 1.0 - 1e-4)
    w_list: List[float] = []
    for yv, is_1h, ds in zip(y_f.detach().cpu().tolist(), is_onehop, datasets):
        if yv < 0.0:
            w_list.append(0.0)
        elif is_1h:
            if yv >= 0.5:
                w_list.append(float(w_1h_pos))
            elif str(ds).lower().startswith("msmarco"):
                w_list.append(0.0)
            else:
                w_list.append(float(w_1h_neg))
        else:
            w_list.append(0.5 / pmh if yv >= 0.5 else 0.5 / (1.0 - pmh))
    w_t = torch.tensor(w_list, dtype=torch.float32, device=logits_f.device)
    bce = F.binary_cross_entropy_with_logits(logits_f[valid], y_f[valid], reduction="none")
    return float(loss_scale) * (w_t[valid] * bce).mean()


class ShuffledMixCursor:
    """Error-diffusion without-replacement sampler across 1-hop and multi-hop training banks."""

    def __init__(self, n_onehop: int, n_multihop: int, ratio_1hop: float, seed: int = 42) -> None:
        self.n_onehop = int(n_onehop)
        self.n_multihop = int(n_multihop)
        self.ratio_1hop = float(ratio_1hop)
        self.seed = int(seed)
        self.oh_epoch = 0
        self.oh_pos = 0
        self.mh_epoch = 0
        self.mh_pos = 0
        self.draw_idx = 0
        self._oh_order = self._make_order(self.n_onehop, 0, "1h")
        self._mh_order = self._make_order(self.n_multihop, 0, "mh")

    def _make_order(self, n: int, epoch: int, tag: str) -> List[int]:
        idxs = list(range(n))
        rng = random.Random(int(hashlib.sha256(f"{self.seed}::{tag}::{epoch}".encode("utf-8")).hexdigest()[:16], 16))
        rng.shuffle(idxs)
        return idxs

    def draw_batch(
        self,
        onehop_bank: Sequence[Dict[str, Any]],
        multihop_bank: Sequence[Dict[str, Any]],
        count: int,
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for _ in range(int(count)):
            want_1h = math.floor((self.draw_idx + 1) * self.ratio_1hop + 1e-12) > math.floor(
                self.draw_idx * self.ratio_1hop + 1e-12
            )
            self.draw_idx += 1
            if want_1h:
                if self.oh_pos >= self.n_onehop:
                    self.oh_epoch += 1
                    self.oh_pos = 0
                    self._oh_order = self._make_order(self.n_onehop, self.oh_epoch, "1h")
                out.append(onehop_bank[self._oh_order[self.oh_pos]])
                self.oh_pos += 1
            else:
                if self.mh_pos >= self.n_multihop:
                    self.mh_epoch += 1
                    self.mh_pos = 0
                    self._mh_order = self._make_order(self.n_multihop, self.mh_epoch, "mh")
                out.append(multihop_bank[self._mh_order[self.mh_pos]])
                self.mh_pos += 1
        return out


class WeightEMA:
    """Constant-decay FP32 EMA initialized at the starting Scry 2 checkpoint weights."""

    def __init__(self, model: nn.Module, mu: float = 0.995, shadow_device: str = "cpu") -> None:
        self.mu = float(mu)
        self.shadow_device = torch.device(shadow_device)
        self.shadow: Dict[str, torch.Tensor] = {
            name: p.detach().to(device=self.shadow_device, dtype=torch.float32).clone()
            for name, p in model.named_parameters()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        m = self.mu
        one_minus_m = 1.0 - m
        for name, p in model.named_parameters():
            if p.requires_grad:
                src = p.detach().to(device=self.shadow_device, dtype=torch.float32)
                self.shadow[name].mul_(m).add_(src, alpha=one_minus_m)

    @torch.no_grad()
    def export_bf16_checkpoint(
        self, model: ScryModel, save_dir: Path, extra_meta: Optional[Dict[str, Any]] = None
    ) -> Path:
        """Export EMA weights as a BF16 checkpoint while preserving live FP32 parameters and RoPE buffers."""
        live_params = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
        saved_inv_freq = {
            name: mod.inv_freq.detach().cpu().clone()
            for name, mod in model.backbone.named_modules()
            if hasattr(mod, "inv_freq")
        }
        orig_dtype = next(model.backbone.parameters()).dtype
        try:
            for name, p in model.named_parameters():
                p.data.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))
            model.lm.to(dtype=torch.bfloat16)
            for name, mod in model.backbone.named_modules():
                if name in saved_inv_freq:
                    mod.register_buffer(
                        "inv_freq", saved_inv_freq[name].to(device=mod.inv_freq.device, dtype=torch.float32), persistent=False
                    )
            return model.save_checkpoint(save_dir, extra_meta=extra_meta)
        finally:
            model.lm.to(dtype=orig_dtype)
            for name, p in model.named_parameters():
                p.data.copy_(live_params[name].to(device=p.device, dtype=p.dtype))
            for name, mod in model.backbone.named_modules():
                if name in saved_inv_freq:
                    mod.register_buffer(
                        "inv_freq", saved_inv_freq[name].to(device=mod.inv_freq.device, dtype=torch.float32), persistent=False
                    )


def enable_gdn_layer_checkpointing(model: ScryModel) -> int:
    """Gradient-checkpoint Gated DeltaNet layers while keeping full-attention layers uncheckpointed."""
    import types
    from torch.utils.checkpoint import checkpoint as _ckpt

    n_wrapped = 0
    for layer in getattr(model.backbone, "layers", []):
        if hasattr(layer, "linear_attn") and not hasattr(layer, "self_attn"):
            orig_fwd = layer.forward

            def _make_wrapped(fn):
                def _wrapped(layer_self, *args, **kwargs):
                    if layer_self.training and torch.is_grad_enabled() and args and torch.is_tensor(args[0]) and args[0].requires_grad:
                        return _ckpt(lambda *a: fn(*a, **kwargs), *args, use_reentrant=False)
                    return fn(*args, **kwargs)

                return _wrapped

            layer.forward = types.MethodType(_make_wrapped(orig_fwd), layer)
            n_wrapped += 1
    return n_wrapped


def _resolve_v2_default_cals(
    ckpt_dir: Path,
    seed: int,
    v2_default_cal_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Locate `tune_calibration.json` and `closure_tune_cal_d20.json` for a v2/v2.1 checkpoint."""
    s_str = str(ckpt_dir)
    scale = "08b" if ("0.8b" in s_str.lower() or "0_8b" in s_str.lower() or "08b" in s_str.lower()) else "4b"
    m_seed = re.search(r"seed[_-]?(\d+)", s_str.lower())
    eff_seed = int(m_seed.group(1)) if m_seed else int(seed)
    arm_tag = f"scry_v2_{scale}_seed{eff_seed}"

    cand_dirs: List[Path] = []
    if v2_default_cal_dir is not None:
        cand_dirs.append(Path(v2_default_cal_dir))
        cand_dirs.append(Path(v2_default_cal_dir) / arm_tag)
    cand_dirs.append(_REPO_ROOT / "results" / "v2_closure" / arm_tag)
    cand_dirs.append(get_calibration_dir() / arm_tag)

    for cdir in cand_dirs:
        tc_p = cdir / "tune_calibration.json"
        cc_p = cdir / "closure_tune_cal_d20.json"
        if tc_p.is_file() and cc_p.is_file():
            return (
                json.loads(tc_p.read_text(encoding="utf-8")),
                json.loads(cc_p.read_text(encoding="utf-8")),
            )

    # Neutral fallback if calibrating an isolated synthetic/test checkpoint without v2 closure files.
    return (
        {"t_set": 1.0, "set_temperature": 1.0, "t_count": 1.0, "count_card_bias": [0.0, 0.0, 0.0, 0.0], "tau_sel": 0.5, "tau_stop": 0.5},
        {"set_card_bias": [0.0, 0.0, 0.0, 0.0], "tau_f1_ext_clamped_2_4": 0.5, "tau_f1_ext_clamped_1_4": 0.5},
    )


def calibrate_v21_checkpoint(
    ckpt_dir: Path,
    eval_pools_dir: Path,
    *,
    out_cal_path: Optional[Path] = None,
    v2_default_cal_dir: Optional[Path] = None,
    seed: int = 42,
    device: str = "cuda:0",
    batch_size: int = 16,
) -> Path:
    """Fit disjunctive Head 1B/1C/1A and 5-fold OOF Kish Clopper-Pearson Head 2 calibration on `v21_cal_tune`."""
    bundle = load_v21_eval_pools_bundle(eval_pools_dir)
    cal_intact = bundle["v21_cal_tune_intact_d20"]
    cal_suff_view = bundle["v21_cal_tune_suff_view_d20"]
    cal_suff0 = cal_suff_view["suff0_items"]
    assert_pool_v21_locks(cal_intact, context="v21_cal:intact")
    assert_pool_v21_locks(cal_suff0, context="v21_cal:suff0")

    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    model = ScryModel.from_checkpoint(ckpt_dir, device=device, dtype=dtype)
    has_set_head = model.set_head is not None
    model.eval()
    try:
        preds_intact_raw = model.predict_pool_batch(
            [str(it["question"]) for it in cal_intact],
            [[str(c["formatted"]) for c in it["candidates"]] for it in cal_intact],
            cand_bi_use_flex=False,
            batch_size=int(batch_size),
            decode_spans=False,
        )
        preds_suff0_raw = model.predict_pool_batch(
            [str(it["question"]) for it in cal_suff0],
            [[str(c["formatted"]) for c in it["candidates"]] for it in cal_suff0],
            cand_bi_use_flex=False,
            batch_size=int(batch_size),
            decode_spans=False,
        )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pred_intact_map = {str(it["item_id"]): strip_pred_record(it, pr, True) for it, pr in zip(cal_intact, preds_intact_raw)}
    pred_suff0_map = {str(it["item_id"]): strip_pred_record(it, pr, True) for it, pr in zip(cal_suff0, preds_suff0_raw)}

    fit_items = [it for it in cal_intact if str(it.get("cal_split", "")) == "fit"]
    val_items = [it for it in cal_intact if str(it.get("cal_split", "")) == "val"]
    fit_preds = [pred_intact_map[str(it["item_id"])] for it in fit_items]
    val_preds = [pred_intact_map[str(it["item_id"])] for it in val_items]

    h1a_val = fit_head1a_tau_f1_1_4_on_val(val_items, val_preds)

    suff1_items, suff0_items = get_verified_suff_view_slices(cal_intact, cal_suff_view, exclude_msmarco=False)
    suff_items = list(suff1_items) + list(suff0_items)
    suff_logits = [float(pred_intact_map[str(it["item_id"])]["suff_logit"]) for it in suff1_items] + [
        float(pred_suff0_map[str(it["item_id"])]["suff_logit"]) for it in suff0_items
    ]
    suff_labels = [1] * len(suff1_items) + [0] * len(suff0_items)
    suff_hops = [
        1 if bool(it.get("is_onehop")) else max(1, min(4, int(it.get("n_hops", len(it.get("gold_indices") or [1])))))
        for it in suff_items
    ]
    suff_ids = [str(it["item_id"]) for it in suff_items]
    suff_datasets = [str(it.get("dataset", "")) for it in suff_items]
    h2_cal = fit_v21_head2_oof_kish_platt(
        suff_logits,
        suff_labels,
        suff_hops,
        item_ids=suff_ids,
        datasets=suff_datasets,
        exclude_msmarco_suff0=True,
    )

    if has_set_head:
        h1b_fit = fit_v21_head1b_on_fit(fit_items, fit_preds)
        h1b_val = select_shared_head1b_operating_point_on_val(val_items, [val_preds], [h1b_fit])
        h1c_fit = fit_v21_head1c_on_fit(fit_items, fit_preds)
        h1c_val = select_shared_head1c_tau_prior_on_val(val_items, [val_preds], [h1c_fit])
        d_tune, d_clos = _resolve_v2_default_cals(ckpt_dir, seed=seed, v2_default_cal_dir=v2_default_cal_dir)
        profiles = build_checkpoint_calibration_profiles(
            default_tune_cal=d_tune,
            default_closure_cal=d_clos,
            head1b_fit=h1b_fit,
            locked_tau_prior=float(h1b_val["locked_tau_prior"]),
            locked_reader_mode=str(h1b_val["locked_reader_decode_mode"]),
            head1c_fit=h1c_fit,
            locked_tau_prior_1c=float(h1c_val["locked_tau_prior_1c"]),
            head1a_tau_f1_1_4=float(h1a_val["tau_f1_1_4"]),
            head2_fit=h2_cal,
        )
    else:
        profiles = {
            "schema_version": "scry_v21_v1_calibration_v1",
            "v21_lock_hygiene": get_v21_lock_hygiene_summary(),
            "mixed_1hop": {
                "tau_f1_1_4": float(h1a_val["tau_f1_1_4"]),
                "suff_temperature": float(h2_cal["suff_temperature"]),
                "suff_bias": float(h2_cal["suff_bias"]),
                "tau_stop": float(h2_cal["tau_stop"]),
                "head2_grad_inf": float(h2_cal["grad_inf"]),
                "head2_kish_n0_eff": h2_cal.get("kish_n0_eff"),
                "head2_clopper_pearson_90_lcb": h2_cal.get("clopper_pearson_90_lcb"),
            },
        }

    out_p = Path(out_cal_path) if out_cal_path is not None else (Path(ckpt_dir) / "calibration_profiles.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(profiles, indent=2) + "\n", encoding="utf-8")
    return out_p


def run_continuation(args: argparse.Namespace) -> Path:
    ckpt_lower = str(args.start_ckpt).lower()
    is_08b = "0.8b" in ckpt_lower or "0_8b" in ckpt_lower or "08b" in ckpt_lower
    eff_lr_head = float(args.lr_head) if args.lr_head is not None else (2e-4 if is_08b else 1.2e-4)
    cfg = ContinuationConfig(
        seed=int(args.seed),
        ratio_1hop=float(args.ratio_1hop),
        total_steps=int(args.steps),
        lr_backbone=float(args.lr_backbone),
        lr_w=float(args.lr_w),
        lr_head=eff_lr_head,
        lr_scale=float(args.lr_scale),
        batch_size=int(args.batch_size),
        grad_accum=int(args.grad_accum),
    )
    seed_everything(cfg.seed)

    onehop_bank = json.loads(Path(args.onehop_bank).read_text(encoding="utf-8"))
    multihop_bank = json.loads(Path(args.multihop_bank).read_text(encoding="utf-8"))
    assert_pool_v21_locks(onehop_bank, context="train_v21:onehop_bank")
    assert_pool_v21_locks(multihop_bank, context="train_v21:multihop_bank")
    assert_constant_k(onehop_bank, expected_k=20)
    assert_constant_k(multihop_bank, expected_k=20)

    p_suff1_mh = sum(1 for it in multihop_bank if int(it.get("sufficient", 0)) == 1) / float(max(1, len(multihop_bank)))

    dtype = torch.float32 if cfg.fp32_master_weights else torch.bfloat16
    model = ScryModel.from_checkpoint(Path(args.start_ckpt), device=args.device, dtype=dtype)
    if cfg.gdn_checkpointing:
        enable_gdn_layer_checkpointing(model)

    param_groups, group_refs = build_three_group_param_partition(
        model,
        lr_backbone=cfg.lr_backbone,
        lr_w=cfg.lr_w,
        lr_head=cfg.lr_head,
        weight_decay=cfg.weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    ema = WeightEMA(model, mu=cfg.ema_mu, shadow_device="cpu")
    cursor = ShuffledMixCursor(len(onehop_bank), len(multihop_bank), cfg.ratio_1hop, seed=cfg.seed)

    t0 = time.time()
    model.train()
    dev = model.device
    for step in range(cfg.total_steps):
        lr_spec = compute_step_lrs(step, cfg)
        apply_step_lr_and_freeze(optimizer, group_refs, lr_spec)
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        for mi in range(cfg.grad_accum):
            batch_items = cursor.draw_batch(onehop_bank, multihop_bank, cfg.batch_size)
            perm_rng = per_step_permutation_rng(cfg.seed, 0, step * cfg.grad_accum + mi)
            packed = [
                model.packer.pack_training_item(
                    it, rng=perm_rng, permute=True, frontier_only_head3=cfg.frontier_only_head3
                )
                for it in batch_items
            ]
            batch = collate_packed_pools(packed, pad_token_id=model.pad_token_id)
            loss_kwargs = {
                "margin": cfg.margin,
                "margin_weight": cfg.margin_weight,
                "member_bce_weight": cfg.member_bce_weight,
                "suff_weight": 0.0,
                "span_weight": cfg.span_weight,
                "span_pos_weight": cfg.span_pos_weight,
                "ablation_1a_weight": cfg.ablation_1a_weight,
            }
            set_loss_kwargs = {
                "head1b_weight": cfg.head1b_weight,
                "head1c_weight": cfg.head1c_weight,
                "f1_weight": cfg.head1b_f1_weight,
                "card_weights": list(cfg.card_weights),
            }
            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=(cfg.fp32_master_weights and dev.type == "cuda"),
            ):
                out = model(
                    input_ids=batch["input_ids"].to(dev),
                    attention_mask=batch["attention_mask"].to(dev),
                    cand_token_mask=batch["cand_token_mask"].to(dev),
                    tail_positions=batch["tail_positions"].to(dev),
                    cand_spans=batch["cand_spans"],
                    cand_valid_mask=batch["cand_valid_mask"].to(dev),
                    token_to_cand=batch["token_to_cand"].to(dev),
                    query_starts=batch["query_starts"].to(dev),
                    gold_mask=batch["gold_mask"].to(dev),
                    gold_hop_orders=batch["gold_hop_orders"],
                    sufficient=batch["sufficient"].to(dev),
                    bridge_token_labels=batch["bridge_token_labels"].to(dev),
                    has_bridge_span=batch["has_bridge_span"].to(dev),
                    order_mode=batch["order_mode"],
                    loss_kwargs=loss_kwargs,
                    set_loss_kwargs=set_loss_kwargs,
                )
            suff_logits = compute_detached_head2_suff_logits(model, out)
            loss_h2 = compute_noise_isolated_suff_loss(
                suff_logits,
                batch["sufficient"].to(dev),
                [bool(it.get("is_onehop", int(it.get("n_hops", 1)) == 1)) for it in batch_items],
                [str(it.get("dataset", "")) for it in batch_items],
                p_suff1_given_mh=p_suff1_mh,
                w_1h_pos=cfg.h2_w_1h_pos,
                w_1h_neg=cfg.h2_w_1h_neg,
                loss_scale=cfg.h2_loss_scale,
            )
            loss = (out["loss"] + loss_h2) / float(cfg.grad_accum)
            loss.backward()
            step_loss += float(loss.detach().cpu().item())

        nn.utils.clip_grad_norm_(group_refs["head_fast"], cfg.grad_clip_norm)
        if not lr_spec["frozen_backbone_and_1a"]:
            nn.utils.clip_grad_norm_(group_refs["backbone_group"] + group_refs["head1a_pool"], cfg.grad_clip_norm)
        optimizer.step()
        ema.update(model)

        if (step + 1) % 100 == 0 or (step + 1) == cfg.total_steps:
            print(
                f"[train_v21] step {step + 1}/{cfg.total_steps} | loss={step_loss:.4f} | "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    save_dir = Path(args.out_dir) / "final"
    ema.export_bf16_checkpoint(
        model,
        save_dir,
        extra_meta={
            "train_config": asdict(cfg),
            "wall_clock_sec": round(time.time() - t0, 2),
            "lock_hygiene": get_v21_lock_hygiene_summary(),
        },
    )
    del model, optimizer, ema
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.eval_pools_dir:
        cal_p = calibrate_v21_checkpoint(
            save_dir,
            Path(args.eval_pools_dir),
            v2_default_cal_dir=args.v2_default_cal_dir,
            seed=int(args.seed),
            device=args.device,
        )
        print(f"[train_v21] Wrote calibration_profiles.json -> {cal_p}", flush=True)
    return save_dir


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Progressive mixed-hop continuation trainer and calibrator for Scry 2.1.")
    p.add_argument("--start-ckpt", type=Path, required=True, help="Starting Scry 2 (or Scry 1) checkpoint directory.")
    p.add_argument("--onehop-bank", type=Path, default=None, help="Disjoint ZPD 1-hop training bank JSON (required unless --calibrate-only).")
    p.add_argument("--multihop-bank", type=Path, default=None, help="Disjoint multi-hop replay bank JSON (required unless --calibrate-only).")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for EMA checkpoint and/or calibration_profiles.json.")
    p.add_argument("--eval-pools-dir", type=Path, default=None, help="Dev/cal pools directory used to fit calibration_profiles.json.")
    p.add_argument("--v2-default-cal-dir", type=Path, default=None, help="Optional v2 closure directory for default profile calibration JSONs.")
    p.add_argument("--calibrate-only", action="store_true", help="Fit calibration_profiles.json on --start-ckpt without running training steps.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ratio-1hop", type=float, default=0.30, help="1-hop sampling ratio (locked r* = 0.30).")
    p.add_argument("--steps", type=int, default=1200, help="Total optimizer steps (800 for 0.8B, 1200 for 4B).")
    p.add_argument("--lr-backbone", type=float, default=5e-6)
    p.add_argument("--lr-w", type=float, default=3e-5)
    p.add_argument(
        "--lr-head",
        type=float,
        default=None,
        help="Base head LR before --lr-scale (defaults to 2e-4 for 0.8B and 1.2e-4 for 4B).",
    )
    p.add_argument("--lr-scale", type=float, default=0.50, help="Global LR scale (1.0 for 0.8B, 0.5 for 4B).")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda:0")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.calibrate_only:
        if args.eval_pools_dir is None:
            build_arg_parser().error("--calibrate-only requires --eval-pools-dir.")
        out_cal = Path(args.out_dir) / "calibration_profiles.json"
        cal_p = calibrate_v21_checkpoint(
            Path(args.start_ckpt),
            Path(args.eval_pools_dir),
            out_cal_path=out_cal,
            v2_default_cal_dir=args.v2_default_cal_dir,
            seed=int(args.seed),
            device=args.device,
        )
        print(f"[train_v21] Calibrated frozen checkpoint -> {cal_p}")
        return
    if args.onehop_bank is None or args.multihop_bank is None:
        build_arg_parser().error("--onehop-bank and --multihop-bank are required unless --calibrate-only is set.")
    out = run_continuation(args)
    print(f"[train_v21] Saved checkpoint -> {out}")


if __name__ == "__main__":
    main()
