#!/usr/bin/env python3
"""Evaluate zero-training readout adapters (`M0..M9`) on frozen Scry 2 checkpoints (negative-result ablation)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from scry.data.v21_locks import assert_pool_v21_locks
from scry.data.v21_pools import load_v21_eval_pools_bundle
from scry.eval.v21_calibration import compute_ndcg_cut_k
from scry.eval.v21_zero_train_readout import V21ZeroTrainReadoutAdapter, ZeroTrainConfig
from scry.models.scry_model import ScryModel

DEFAULT_VARIANTS = ("M0", "M1a", "M1b", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run zero-training readout ablation (M0..M9) on frozen Scry 2.")
    p.add_argument("--ckpt-dir", type=Path, required=True, help="Frozen Scry 2 checkpoint directory.")
    p.add_argument("--pools-dir", type=Path, required=True, help="Non-sealed dev/cal pool cache directory.")
    p.add_argument("--out-json", type=Path, required=True, help="Output JSON path for ablation metrics.")
    p.add_argument(
        "--variants",
        type=str,
        default=",".join(DEFAULT_VARIANTS),
        help="Comma-separated variants from {M0,M1a,M1b,M2,M3,M4,M5,M6,M7,M8,M9}.",
    )
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda:0")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    bundle = load_v21_eval_pools_bundle(args.pools_dir)
    model = ScryModel.from_checkpoint(args.ckpt_dir, device=args.device, dtype=torch.bfloat16)
    adapter = V21ZeroTrainReadoutAdapter(model)

    m9_cfg = ZeroTrainConfig(
        stage="M8",
        tau_sink=0.05,
        lambda_null=0.50,
        lambda_qp=0.35,
        word_scorer="M6",
        use_m7_qr_bridge=True,
        use_m8_neumann=True,
        alpha_reg=0.10,
    )
    configs = {"M9": m9_cfg} if "M9" in variants else None

    summary: Dict[str, Any] = {"ckpt_dir": str(args.ckpt_dir), "variants": variants, "splits": {}}
    with adapter:
        for split_key in ("nq_dev_d50", "msmarco_dev_d50", "scifact_dev_d50"):
            items = bundle[split_key]
            assert_pool_v21_locks(items, context=f"zero_train_ablation:{split_key}")
            qs = [str(it["question"]) for it in items]
            cs = [[str(c["formatted"]) for c in it["candidates"]] for it in items]
            preds_by_var = adapter.predict_pool_batch_variants(
                qs, cs, variants=variants, configs=configs, cand_bi_use_flex=True, batch_size=int(args.batch_size)
            )
            split_out: Dict[str, float] = {}
            for v in variants:
                ndcgs: List[float] = [
                    compute_ndcg_cut_k(
                        [str(c["doc_id"]) for c in it["candidates"]],
                        pr["scores"],
                        it["full_qrels"],
                        k=10,
                    )
                    for it, pr in zip(items, preds_by_var[v])
                ]
                split_out[v] = round(100.0 * float(np.mean(ndcgs)), 3)
            summary["splits"][split_key] = split_out

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
