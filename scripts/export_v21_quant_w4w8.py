#!/usr/bin/env python3
"""Export Scry 2.1 checkpoints to Cholesky-GPTQ Mixed W4/W8 and verify 12-metric mixed dev parity."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from scry.data.pools import load_musique_pools
from scry.data.v21_locks import assert_pool_v21_locks, get_v21_lock_hygiene_summary
from scry.data.v21_pools import get_verified_suff_view_slices, load_v21_eval_pools_bundle, strip_pred_record
from scry.eval.v21_calibration import (
    apply_head2_platt,
    chain_recall,
    compute_ndcg_cut_k,
    decode_head1b_v21_modes,
    exact_set_em,
    unified_minimal_set_em,
    unified_passage_f1,
)
from scry.models.scry_model import ScryModel
from scry.sdk.quantization import (
    VALID_QUANT_PRESETS,
    compute_module_storage_bytes,
    quantize_scry_model_int4,
    save_quantized_scry_checkpoint,
)
from scry.sdk.router import ScryRouter

HEADLINE_PARITY_METRICS = (
    "nq_ndcg10",
    "msmarco_ndcg10",
    "scifact_ndcg10",
    "mixed_unified_em",
    "mixed_unified_f1",
    "head2_ver_bal_acc",
    "musique_k_gold",
    "musique_f1_ex",
    "musique_f2_cr",
    "wiki_k_gold",
    "wiki_f1_ex",
    "wiki_f2_cr",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_v21_gptq_cal_items(stage1_1hop_bank_path: Path, n_items: int = 256, seed: int = 42) -> List[Dict[str, Any]]:
    """Sample a 50/50 1-hop (`msmarco_train` + `nq_train`) and `MuSiQue-train` GPTQ calibration set."""
    n_1h = int(n_items) // 2
    n_mh = int(n_items) - n_1h
    raw_1h = json.loads(Path(stage1_1hop_bank_path).read_text(encoding="utf-8"))
    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for it in raw_1h:
        ds = str(it.get("dataset", "")).strip()
        if ds in ("msmarco_train", "nq_train"):
            by_ds.setdefault(ds, []).append(it)
    rng_1h = random.Random(int(seed))
    sel_1h: List[Dict[str, Any]] = []
    ds_keys = sorted(by_ds.keys())
    for idx_ds, ds in enumerate(ds_keys):
        quota = n_1h // len(ds_keys) + (1 if idx_ds < (n_1h % len(ds_keys)) else 0)
        pool = list(by_ds[ds])
        rng_1h.shuffle(pool)
        sel_1h.extend(pool[:quota])

    musique_train = list(load_musique_pools(split="train", seed=42, target_k=20))
    rng_mh = random.Random(int(seed))
    rng_mh.shuffle(musique_train)
    sel_mh = musique_train[:n_mh]

    cal_items: List[Dict[str, Any]] = []
    for i in range(max(len(sel_1h), len(sel_mh))):
        if i < len(sel_1h):
            cal_items.append(sel_1h[i])
        if i < len(sel_mh):
            cal_items.append(sel_mh[i])
    random.Random(int(seed)).shuffle(cal_items)
    assert_pool_v21_locks(cal_items, context="v21_quant_gptq_cal")
    return cal_items


def evaluate_12_metric_parity(
    model: Any,
    bundle: Mapping[str, Any],
    cal_mixed: Mapping[str, Any],
    *,
    bs_d20: int,
    bs_d50: int,
) -> Dict[str, float]:
    """Compute all 12 mixed 1-hop + multi-hop dev metrics using the locked `mixed_1hop` profile."""
    specs = [
        ("nq_dev_d50", bundle["nq_dev_d50"], True, bs_d50),
        ("msmarco_dev_d50", bundle["msmarco_dev_d50"], True, bs_d50),
        ("scifact_dev_d50", bundle["scifact_dev_d50"], True, bs_d50),
        ("mixed_1h_4h_dev_intact_d20", bundle["mixed_1h_4h_dev_intact_d20"], False, bs_d20),
        ("mixed_1h_4h_dev_suff0_d20", bundle["mixed_1h_4h_dev_suff_view_d20"]["suff0_items"], False, bs_d20),
        ("musique_dev_eval_d20", bundle["musique_dev_eval_d20"], False, bs_d20),
        ("2wiki_varcard_dev_d20", bundle["2wiki_varcard_dev_d20"], False, bs_d20),
    ]
    preds: Dict[str, Dict[str, Mapping[str, Any]]] = {}
    for pname, items, use_flex, bs in specs:
        raw = model.predict_pool_batch(
            [str(it["question"]) for it in items],
            [[str(c["formatted"]) for c in it["candidates"]] for it in items],
            cand_bi_use_flex=bool(use_flex),
            batch_size=int(bs),
            decode_spans=False,
        )
        preds[pname] = {str(it["item_id"]): strip_pred_record(it, pr, True) for it, pr in zip(items, raw)}

    t_set = float(cal_mixed["t_set"])
    card_bias = list(cal_mixed["set_card_bias"])
    st, sb, ts = float(cal_mixed["suff_temperature"]), float(cal_mixed["suff_bias"]), float(cal_mixed["tau_stop"])

    out: Dict[str, float] = {}
    for mk, pk in (("nq_ndcg10", "nq_dev_d50"), ("msmarco_ndcg10", "msmarco_dev_d50"), ("scifact_ndcg10", "scifact_dev_d50")):
        vals = [
            compute_ndcg_cut_k([str(c["doc_id"]) for c in it["candidates"]], preds[pk][str(it["item_id"])]["scores"], it["full_qrels"], k=10)
            for it in bundle[pk]
        ]
        out[mk] = round(100.0 * float(np.mean(vals)), 3)

    u_em, u_f1 = [], []
    for it in bundle["mixed_1h_4h_dev_intact_d20"]:
        pr = preds["mixed_1h_4h_dev_intact_d20"][str(it["item_id"])]
        sel = decode_head1b_v21_modes(
            pr["top8_indices"], pr["raw_subset_logits_162"], temperature=t_set, k_gold=1, card_bias=card_bias, utility="u_1_4"
        )["bayes_f1"]
        u_em.append(unified_minimal_set_em(sel, it["gold_indices"], bool(it.get("is_onehop"))))
        u_f1.append(unified_passage_f1(sel, it["gold_indices"], bool(it.get("is_onehop"))))
    out["mixed_unified_em"] = round(100.0 * float(np.mean(u_em)), 3)
    out["mixed_unified_f1"] = round(100.0 * float(np.mean(u_f1)), 3)

    s1_items, s0_items = get_verified_suff_view_slices(
        bundle["mixed_1h_4h_dev_intact_d20"], bundle["mixed_1h_4h_dev_suff_view_d20"], exclude_msmarco=True
    )
    s1_hit = [
        1.0 if apply_head2_platt(preds["mixed_1h_4h_dev_intact_d20"][str(it["item_id"])]["suff_logit"], st, sb) >= ts else 0.0
        for it in s1_items
    ]
    s0_hit = [
        1.0 if apply_head2_platt(preds["mixed_1h_4h_dev_suff0_d20"][str(it["item_id"])]["suff_logit"], st, sb) < ts else 0.0
        for it in s0_items
    ]
    out["head2_ver_bal_acc"] = round(50.0 * (float(np.mean(s1_hit)) + float(np.mean(s0_hit))), 3)

    for prefix, pk in (("musique", "musique_dev_eval_d20"), ("wiki", "2wiki_varcard_dev_d20")):
        kg_v, f1_v, f2_v = [], [], []
        for it in bundle[pk]:
            pr = preds[pk][str(it["item_id"])]
            dec = decode_head1b_v21_modes(
                pr["top8_indices"],
                pr["raw_subset_logits_162"],
                temperature=t_set,
                k_gold=max(1, min(4, len(it["gold_indices"]))),
                card_bias=card_bias,
                utility="u_1_4",
            )
            kg_v.append(exact_set_em(dec["fixed_k_gold"], it["gold_indices"]))
            f1_v.append(exact_set_em(dec["bayes_f1"], it["gold_indices"]))
            f2_v.append(chain_recall(dec["bayes_f2"], it["gold_indices"]))
        out[f"{prefix}_k_gold"] = round(100.0 * float(np.mean(kg_v)), 3)
        out[f"{prefix}_f1_ex"] = round(100.0 * float(np.mean(f1_v)), 3)
        out[f"{prefix}_f2_cr"] = round(100.0 * float(np.mean(f2_v)), 3)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export Scry 2.1 Mixed W4/W8 checkpoint and check 12-metric parity.")
    p.add_argument("--ckpt-dir", type=Path, required=True, help="Source BF16 Scry 2.1 checkpoint directory.")
    p.add_argument("--cal-profiles", type=Path, required=True, help="Locked calibration_profiles.json to bundle.")
    p.add_argument("--onehop-bank", type=Path, required=True, help="Disjoint 1-hop training bank JSON for 50/50 GPTQ.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for quantized checkpoint.")
    p.add_argument("--eval-pools-dir", type=Path, default=None, help="Optional dev pools directory for 12-metric parity check.")
    p.add_argument("--quant-preset", type=str, default="gptq_w4w8_compact", choices=sorted(VALID_QUANT_PRESETS))
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--embed-group-size", type=int, default=128)
    p.add_argument("--cal-items", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    cal_items = build_v21_gptq_cal_items(args.onehop_bank, n_items=int(args.cal_items), seed=int(args.seed))
    cal_json = json.loads(args.cal_profiles.read_text(encoding="utf-8"))
    cal_mixed = cal_json.get("profiles", cal_json)["mixed_1hop"]

    model = ScryModel.from_checkpoint(args.ckpt_dir, device=args.device, dtype=torch.bfloat16)
    is_08b = int(getattr(model.backbone.config, "num_hidden_layers", 32)) <= 24
    bs_d20, bs_d50 = (16, 8) if is_08b else (8, 4)
    bf16_metrics = None
    bundle = load_v21_eval_pools_bundle(args.eval_pools_dir) if args.eval_pools_dir else None
    if bundle is not None:
        bf16_metrics = evaluate_12_metric_parity(model, bundle, cal_mixed, bs_d20=bs_d20, bs_d50=bs_d50)

    qmeta = quantize_scry_model_int4(
        model,
        quant_preset=args.quant_preset,
        group_size=int(args.group_size),
        embed_group_size=int(args.embed_group_size),
        cal_items=cal_items,
        gptq_max_cal_items=len(cal_items),
    )
    save_quantized_scry_checkpoint(
        model,
        save_dir=args.out_dir,
        quant_meta=qmeta,
        extra_manifest={"source_ckpt_dir": str(args.ckpt_dir)},
    )
    dst_cal = args.out_dir / "calibration_profiles.json"
    shutil.copy2(args.cal_profiles, dst_cal)

    storage_stats = compute_module_storage_bytes(model)
    storage_gib = float(storage_stats["total_bytes"]) / float(1 << 30)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report: Dict[str, Any] = {
        "out_dir": str(args.out_dir),
        "quant_preset": args.quant_preset,
        "storage_gib": round(storage_gib, 4),
        "calibration_profiles_sha256": _sha256_file(dst_cal),
        "lock_hygiene": get_v21_lock_hygiene_summary(),
    }
    if bundle is not None and bf16_metrics is not None:
        router = ScryRouter.from_pretrained(args.out_dir, device=args.device, quantization="int4", mode="fast")
        quant_metrics = evaluate_12_metric_parity(
            router.model, bundle, cal_mixed, bs_d20=bs_d20, bs_d50=bs_d50
        )
        deltas = {k: round(quant_metrics[k] - bf16_metrics[k], 3) for k in HEADLINE_PARITY_METRICS}
        report["bf16_metrics"] = bf16_metrics
        report["quant_metrics"] = quant_metrics
        report["deltas_pp"] = deltas
        report["max_drop_pp"] = round(max(max(0.0, -v) for v in deltas.values()), 3)

    (args.out_dir / "quant_parity_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
