#!/usr/bin/env python3
"""Training CLI for Scry 2 (0.8B and 4B prefill controllers) and single-factor ablations.

Variants (constant N = 23,938 pools / 2,993 optimizer steps at grad_accum = 8):
  - cand_bi_only: order_mode="cand_bi_fullattn", use_set_head=False, original 5e8b44537448 schedule
    + frontier-only Head-3 bridge spans.
  - set_head_only: order_mode="query_prefix_repeat", use_set_head=True (LinkSetHead + stop-grad CountHead),
    original 5e8b44537448 schedule + frontier-only Head-3 + hop-balanced card_weights.
  - cand_bi_set_head_base_sched: order_mode="cand_bi_fullattn", use_set_head=True, original 5e8b44537448
    schedule + frontier-only Head-3 + hop-balanced card_weights.
  - scry_v2: order_mode="cand_bi_fullattn", use_set_head=True, build_rebalanced_prefix_schedule(seed)
    (hop-rebalanced 3h=3,994 / 4h=2,420 + in-place causal prefix conversion + frontier-only Head-3).

Runs assert_pool_v2_locks on training and calibration pools, and fits post-hoc calibration
(tau_sel, Platt suff_temperature + suff_bias, tau_stop, and set_temperature T_set) on
musique_dev_tune (N=1,208), disjoint from musique_dev_eval (N=1,209).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from scry.data.pools import build_controlled_sufficiency_eval_pool, load_musique_dev_tune_pools
from scry.data.v2_locks import (
    assert_pool_v2_locks,
    get_musique_dev_eval_ids,
    get_musique_dev_tune_ids,
    get_v2_lock_hygiene_summary,
)
from scry.data.v2_schedules import (
    apply_frontier_only_bridge_spans,
    build_rebalanced_prefix_schedule,
    v2_schedule_digest,
)
from scry.models.scry_model import ScryConfig, ScryModel
from scry.models.set_head import compute_hop_balanced_card_weights
from scry.train.calibration import calibrate_scry_on_id_dev, recalibrate_v2_checkpoint_on_tune
from scry.train.schedule import load_stage1_training_schedule, schedule_fingerprint
from scry.train.trainer import TrainConfig, train_scry

STAGE1_SEED42_SHA_PREFIX = "5e8b44537448"

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "scry_v1_base_sched": {
        "order_mode": "query_prefix_repeat",
        "use_set_head": False,
        "schedule_kind": "stage1",
        "description": "Matched Scry-v1 causal qrepeat control on Stage-1 schedule (0.8B / 4B)",
    },
    "scry_v1": {
        "order_mode": "query_prefix_repeat",
        "use_set_head": False,
        "schedule_kind": "v2_rebal",
        "description": "Matched Scry-v1 causal qrepeat control on constant-budget V2 rebal schedule (0.8B / 4B)",
    },
    "cand_bi_only": {
        "order_mode": "cand_bi_fullattn",
        "use_set_head": False,
        "schedule_kind": "stage1",
        "description": "Contiguous 3-zone bidirectional FullAttn (cand_bi_fullattn) only on Stage-1 schedule",
    },
    "set_head_only": {
        "order_mode": "query_prefix_repeat",
        "use_set_head": True,
        "schedule_kind": "stage1",
        "description": "LinkSetHead (162-subset Head 1B) + stop-grad CountHead only on Stage-1 schedule",
    },
    "cand_bi_set_head_base_sched": {
        "order_mode": "cand_bi_fullattn",
        "use_set_head": True,
        "schedule_kind": "stage1",
        "description": "Bidirectional FullAttn + LinkSetHead combined on Stage-1 schedule",
    },
    "scry_v2": {
        "order_mode": "cand_bi_fullattn",
        "use_set_head": True,
        "schedule_kind": "v2_rebal",
        "description": "Full Scry 2: bidirectional FullAttn + LinkSetHead + constant-budget hop-rebalanced prefix schedule",
    },
}


def resolve_variant_schedule(
    variant: str,
    seed: int,
    frontier_only_head3: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load the exact variant training schedule and verify V2 holdout locks & constant-budget invariants."""
    spec = VARIANT_SPECS[variant]
    if spec["schedule_kind"] == "stage1":
        items = load_stage1_training_schedule(seed=seed, mix_hotpot_20k=False, expected_k=20)
        assert_pool_v2_locks(items, context=f"scry_v2_stage1:{variant}:seed{seed}")
        s1_sha = schedule_fingerprint(items, seed=seed, epochs=1, batch_size=1)
        if int(seed) == 42 and not s1_sha.startswith(STAGE1_SEED42_SHA_PREFIX):
            raise RuntimeError(
                f"Stage-1 Seed-42 schedule fingerprint mismatch: got {s1_sha}, expected prefix {STAGE1_SEED42_SHA_PREFIX}"
            )
        if frontier_only_head3:
            items = apply_frontier_only_bridge_spans(items)
        meta = {
            "schedule_kind": "stage1_frontier_filtered" if frontier_only_head3 else "stage1",
            "stage1_schedule_sha256": s1_sha,
            "v2_schedule_sha256": v2_schedule_digest(items),
            "n_total": len(items),
        }
        return items, meta

    items, rebal_meta = build_rebalanced_prefix_schedule(seed=seed, target_k=20)
    assert_pool_v2_locks(items, context=f"scry_v2_rebal:{variant}:seed{seed}")
    meta = {
        "schedule_kind": "v2_rebal_constant_budget",
        "v2_schedule_sha256": str(rebal_meta["v2_schedule_sha256"]),
        "n_total": len(items),
        "rebal_schedule_meta": rebal_meta,
    }
    return items, meta


def load_strict_tune_calibration_pools(seed: int = 42, target_k: int = 20) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load musique_dev_tune (N=1,208) only + its controlled sufficiency pool, asserting 0 eval overlap."""
    msq_tune = load_musique_dev_tune_pools(seed=seed, target_k=target_k)
    assert_pool_v2_locks(msq_tune, context="scry_v2_cal_musique_dev_tune")

    tune_expected = set(get_musique_dev_tune_ids())
    eval_forbidden = set(get_musique_dev_eval_ids())
    actual_ids = {str(it["item_id"]) for it in msq_tune}
    overlap_eval = actual_ids & eval_forbidden
    if overlap_eval:
        raise RuntimeError(
            f"Unexpected overlap: {len(overlap_eval)} musique_dev_eval IDs appeared in calibration pool"
        )
    if actual_ids != tune_expected:
        raise RuntimeError(
            f"musique_dev_tune ID mismatch: got {len(actual_ids)}, expected {len(tune_expected)}"
        )

    msq_suff_tune = build_controlled_sufficiency_eval_pool(msq_tune, seed=12345, target_k=target_k)
    assert_pool_v2_locks(msq_suff_tune, context="scry_v2_cal_musique_suff_tune")
    suff_base_ids = {str(it["item_id"]).split("__suff")[0] for it in msq_suff_tune}
    if suff_base_ids & eval_forbidden:
        raise RuntimeError("Unexpected musique_dev_eval IDs in controlled sufficiency tune pool")
    return msq_tune, msq_suff_tune


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Scry 2 controllers and single-factor variants.")
    p.add_argument("--variant", type=str, default=None, choices=list(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument(
        "--recalibrate-tune-only",
        type=Path,
        default=None,
        help="Run post-hoc (T_set, set_card_bias) tune-only recalibration on an existing V2 checkpoint (0 retraining).",
    )
    p.add_argument("--recalibrate-all-heads", action="store_true")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-0.8B")
    p.add_argument(
        "--use-rank-emb",
        action="store_true",
        help="Add zero-initialized candidate rank-slot embedding (default False).",
    )
    p.add_argument("--cand-bi-use-flex", action="store_true")
    p.add_argument(
        "--selective-gdn-mlp-ckpt",
        action="store_true",
        help="Selectively checkpoint GDN MLP blocks while keeping all FullAttn layers uncheckpointed (for 4B).",
    )
    p.add_argument("--attn-implementation", type=str, default="sdpa")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--lr-backbone", type=float, default=2e-5)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--margin-weight", type=float, default=0.5)
    p.add_argument("--member-bce-weight", type=float, default=0.5)
    p.add_argument("--suff-weight", type=float, default=1.0)
    p.add_argument("--span-weight", type=float, default=0.5)
    p.add_argument("--span-pos-weight", type=float, default=20.0)
    p.add_argument("--head1b-weight", type=float, default=1.0)
    p.add_argument("--head1c-weight", type=float, default=1.0)
    p.add_argument("--head1b-f1-weight", type=float, default=0.5)
    p.add_argument("--no-frontier-only-head3", action="store_true")
    p.add_argument("--max-cand-tokens", type=int, default=256)
    p.add_argument("--max-query-tokens", type=int, default=128)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument(
        "--fp32-master-weights",
        action="store_true",
        help="Opt-in FP32 master weights + CUDA BF16 autocast during training (casts to BF16 before final save/calibration; default OFF).",
    )
    p.add_argument("--no-calibrate", action="store_true")
    p.add_argument("--cal-max-items", type=int, default=None)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    dtype = torch.float32 if (args.dtype == "float32" or args.fp32_master_weights) else torch.bfloat16
    device = torch.device(args.device)

    if args.recalibrate_tune_only is not None:
        cal = recalibrate_v2_checkpoint_on_tune(
            ckpt_dir=args.recalibrate_tune_only,
            device=device,
            dtype=dtype,
            max_items=args.cal_max_items,
            recalibrate_all_heads=bool(args.recalibrate_all_heads),
            save=True,
        )
        print(json.dumps(cal, indent=2), flush=True)
        return 0

    if args.variant is None or args.output_dir is None:
        raise ValueError("--variant and --output-dir are required unless --recalibrate-tune-only is specified")

    spec = VARIANT_SPECS[args.variant]
    frontier_only = not bool(args.no_frontier_only_head3)

    train_items, sched_meta = resolve_variant_schedule(
        variant=args.variant,
        seed=args.seed,
        frontier_only_head3=frontier_only,
    )

    card_weights: Optional[Tuple[float, ...]] = None
    if spec["use_set_head"]:
        card_weights = tuple(compute_hop_balanced_card_weights(train_items))

    scry_cfg = ScryConfig(
        model_id=args.model_id,
        order_mode=str(spec["order_mode"]),
        use_set_head=bool(spec["use_set_head"]),
        use_rank_emb=bool(args.use_rank_emb),
        cand_bi_use_flex=bool(args.cand_bi_use_flex),
        selective_gdn_mlp_ckpt=bool(args.selective_gdn_mlp_ckpt),
        max_cand_tokens=args.max_cand_tokens,
        max_query_tokens=args.max_query_tokens,
        attn_implementation=args.attn_implementation,
    )
    model = ScryModel.from_pretrained(scry_cfg, dtype=dtype, device=device)

    train_cfg = TrainConfig(
        seed=args.seed,
        epochs=args.epochs,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        margin=args.margin,
        margin_weight=args.margin_weight,
        member_bce_weight=args.member_bce_weight,
        suff_weight=args.suff_weight,
        span_weight=args.span_weight,
        span_pos_weight=args.span_pos_weight,
        log_every=args.log_every,
        save_every=args.save_every,
        max_steps=args.max_steps,
        expected_k=20,
        frontier_only_head3=frontier_only,
        head1b_weight=args.head1b_weight,
        head1c_weight=args.head1c_weight,
        head1b_f1_weight=args.head1b_f1_weight,
        head1b_card_weights=card_weights,
        fp32_master_weights=bool(args.fp32_master_weights),
    )

    out_dir = Path(args.output_dir)
    extra_meta = {
        "scry_version": "v2",
        "variant": args.variant,
        "rung_description": spec["description"],
        "use_set_head": bool(spec["use_set_head"]),
        "use_rank_emb": bool(args.use_rank_emb),
        "frontier_only_head3": frontier_only,
        "fp32_master_weights": bool(args.fp32_master_weights),
        "head1b_card_weights": list(card_weights) if card_weights is not None else None,
        "v2_lock_hygiene": get_v2_lock_hygiene_summary(),
        **sched_meta,
    }
    summary = train_scry(
        model=model,
        train_items=train_items,
        output_dir=out_dir,
        cfg=train_cfg,
        extra_meta=extra_meta,
    )

    if not args.no_calibrate:
        msq_tune, msq_suff_tune = load_strict_tune_calibration_pools(seed=42, target_k=20)
        cal = calibrate_scry_on_id_dev(
            model=model,
            dev_items=msq_tune,
            suff_dev_items=msq_suff_tune,
            max_items=args.cal_max_items,
            init_card_weights=card_weights,
        )
        cal["calibration_split"] = "musique_dev_tune"
        cal["n_tune_items"] = len(msq_tune[: args.cal_max_items]) if args.cal_max_items is not None else len(msq_tune)
        cal["zero_musique_dev_eval_overlap"] = True

        final_dir = out_dir / "final"
        torch.save(model.heads.state_dict(), final_dir / "scry_heads.pt")
        if model.set_head is not None:
            torch.save(model.set_head.state_dict(), final_dir / "scry_set_head.pt")

        cal_text = json.dumps(cal, indent=2) + "\n"
        (out_dir / "id_calibration.json").write_text(cal_text, encoding="utf-8")
        (final_dir / "id_calibration.json").write_text(cal_text, encoding="utf-8")

        summary["id_calibration"] = cal
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
