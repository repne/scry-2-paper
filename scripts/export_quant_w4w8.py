#!/usr/bin/env python3
"""Export Scry2-4B / Scry-4B to Cholesky-GPTQ Mixed W4/W8 (<= 2.5 GiB) and check parity:
  - Calibrates Cholesky-Hessian GPTQ on N = 256 MuSiQue-train pools (seed = 42).
  - Keeps all 8 FullAttn q_proj/k_proj layers, 24 GDN in_proj_a/in_proj_b, norms, conv1d,
    A_log, dt_bias, <read_*> sentinels, ScryHeads, and LinkSetHead (set_temperature,
    set_card_bias) in exact BF16/FP32.
  - Default gptq_w4w8_compact (group_size=128, embed_group_size=128, ~2.41 GiB disk / ~2.48 GiB
    resident VRAM <= 2.50 GiB): per-channel INT8 on FullAttn v/o_proj (16 matrices); GPTQ INT4 on
    32 SwiGLU MLPs + 24 GDN in_proj_qkv/z/out_proj (168 matrices) + embed_tokens (exact BF16
    sentinel overrides). Also supports --quant-preset gptq_w4w8 (which keeps GDN out_proj in INT8;
    use g=32, embed_g=64 for 0.8B or g=256, embed_g=256 for 4B).
  - Reloads via zero-BF16 meta-skeleton ScryRouter.from_pretrained(out_dir, quantization="int4")
    and verifies:
      1. Disk artifact size <= 2.50 GiB and resident VRAM <= 2.50 GiB;
      2. BF16 vs Mixed W4/W8 parity <= 0.50 pp on dev (musique_dev_tune by default, or musique_dev_eval
         when --parity-split eval is requested after preset lock);
      3. Optional solo bs=1 latency comparison (--bench-latency, run at 600.00 W solo).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from scry.config import is_within_power_band, resolve_physical_cuda_index, to_portable_path
from scry.data.pools import (
    load_musique_dev_eval_pools,
    load_musique_dev_tune_pools,
    load_musique_pools,
)
from scry.data.v2_locks import assert_pool_v2_locks, get_v2_lock_hygiene_summary
from scry.eval.metrics import select_topk_indices
from scry.models.scry_model import ScryModel
from scry.sdk.quantization import (
    VALID_QUANT_PRESETS,
    compute_module_storage_bytes,
    quantize_scry_model_int4,
    save_quantized_scry_checkpoint,
)
from scry.sdk.router import ScryRouter


def _query_power_limit_watts(device_index: int = 0) -> Optional[float]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        vals = [float(x.strip()) for x in r.stdout.strip().splitlines() if x.strip()]
        if not vals:
            return None
        return vals[min(max(0, int(device_index)), len(vals) - 1)]
    except Exception:
        return None


def _passage_f1(sel: Sequence[int], gold: Sequence[int]) -> float:
    s, g = set(int(x) for x in sel), set(int(x) for x in gold)
    if not s and not g:
        return 1.0
    if not s or not g:
        return 0.0
    tp = len(s & g)
    return (2.0 * tp / (len(s) + len(g))) if tp > 0 else 0.0


def evaluate_parity_split(
    predictor: Any,
    items: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate Head 1A + Head 1B (when present) metrics on a dev split."""
    n = len(items)
    if n == 0:
        return {"n": 0}
    c1a_kg, f1_1a_kg = [], []
    c1b_kg, ex_1b_f1, f1_1b_f1, c1b_f2 = [], [], [], []
    has_set = False

    for it in items:
        q = str(it["question"])
        cands = [str(c["formatted"]) for c in it["candidates"]]
        gold = [int(x) for x in it["gold_indices"]]
        g_set = set(gold)
        k_gold = max(1, len(gold))

        pred = predictor.predict_pool(q, cands, use_compiled=False)
        sel_1a = select_topk_indices(pred["scores"], k=k_gold)
        c1a_kg.append(int(g_set.issubset(set(sel_1a))))
        f1_1a_kg.append(_passage_f1(sel_1a, gold))

        if pred.get("set_selected_f1") is not None:
            has_set = True
            by_k = pred.get("set_selected_by_k") or {}
            sel_kg = by_k.get(min(4, k_gold), sel_1a)
            sel_f1 = pred["set_selected_f1"]
            sel_f2 = pred["set_selected_f2"]
            c1b_kg.append(int(g_set.issubset(set(sel_kg))))
            ex_1b_f1.append(int(set(sel_f1) == g_set))
            f1_1b_f1.append(_passage_f1(sel_f1, gold))
            c1b_f2.append(int(g_set.issubset(set(sel_f2))))

    out: Dict[str, Any] = {
        "n": n,
        "head1a_k_gold_chain_pct": round(100.0 * float(np.mean(c1a_kg)), 3),
        "head1a_k_gold_f1_pct": round(100.0 * float(np.mean(f1_1a_kg)), 3),
    }
    if has_set:
        out["head1b_k_gold_chain_pct"] = round(100.0 * float(np.mean(c1b_kg)), 3)
        out["head1b_f1_exact_set_pct"] = round(100.0 * float(np.mean(ex_1b_f1)), 3)
        out["head1b_f1_passage_f1_pct"] = round(100.0 * float(np.mean(f1_1b_f1)), 3)
        out["head1b_f2_chain_pct"] = round(100.0 * float(np.mean(c1b_f2)), 3)
    return out


def _bench_solo_ms(
    predictor: Any,
    items: Sequence[Dict[str, Any]],
    device: torch.device,
    warmup: int = 10,
    n_bench: int = 50,
) -> Dict[str, float]:
    rows = list(items)
    for i in range(int(warmup)):
        it = rows[i % len(rows)]
        predictor.predict_pool(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]], use_compiled=False)
    lats: List[float] = []
    for i in range(int(n_bench)):
        it = rows[(int(warmup) + i) % len(rows)]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        predictor.predict_pool(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]], use_compiled=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        lats.append(1000.0 * (time.perf_counter() - t0))
    arr = np.asarray(lats, dtype=np.float64)
    return {
        "n": int(arr.size),
        "med_ms": round(float(np.median(arr)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export Scry2-4B / Scry-4B to ID-GPTQ Mixed W4/W8 (<= 2.5 GiB) & verify <= 0.5 pp parity."
    )
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--report-json", type=Path, default=None)
    p.add_argument("--quant-preset", type=str, default="gptq_w4w8_compact", choices=list(VALID_QUANT_PRESETS))
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--embed-group-size", type=int, default=128)
    p.add_argument("--gptq-cal-items", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--parity-split", type=str, default="tune", choices=["tune", "eval"])
    p.add_argument("--parity-max-items", type=int, default=None)
    p.add_argument("--max-size-gib", type=float, default=2.5)
    p.add_argument("--max-parity-drop-pp", type=float, default=0.5)
    p.add_argument("--skip-parity", action="store_true")
    p.add_argument("--bench-latency", action="store_true")
    p.add_argument(
        "--allow-non-600w",
        action="store_true",
        help="Allow --bench-latency on GPUs whose power cap is outside 600 +/- 5 W.",
    )
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--n-bench", type=int, default=50)
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    dev = torch.device(args.device)
    phys_idx = resolve_physical_cuda_index(dev)
    if args.bench_latency and (not args.allow_non_600w) and phys_idx is not None:
        pw = _query_power_limit_watts(phys_idx)
        if pw is not None and not is_within_power_band(pw):
            raise RuntimeError(
                f"Refusing to run 600W solo latency on {dev} (physical GPU {phys_idx}) at power_limit={pw:.2f} W "
                f"(expected 600 +/- 5 W). Restore 600 W or pass --allow-non-600w."
            )

    ckpt_dir = Path(args.checkpoint_dir)
    if not (ckpt_dir / "scry_config.json").is_file() and (ckpt_dir / "final" / "scry_config.json").is_file():
        ckpt_dir = ckpt_dir / "final"

    train_pools = load_musique_pools(split="train", seed=args.seed, target_k=20)
    rng = random.Random(int(args.seed))
    cal_idx = list(range(len(train_pools)))
    rng.shuffle(cal_idx)
    cal_items = [train_pools[i] for i in cal_idx[: int(args.gptq_cal_items)]]
    assert_pool_v2_locks(cal_items, context="v2_4b_quant_gptq_cal_train")

    parity_items: List[Dict[str, Any]] = []
    if (not args.skip_parity) or args.bench_latency:
        if args.parity_split == "tune":
            parity_items = load_musique_dev_tune_pools(seed=42, target_k=20)
        else:
            parity_items = load_musique_dev_eval_pools(seed=42, target_k=20)
        assert_pool_v2_locks(parity_items, context=f"v2_4b_quant_parity_{args.parity_split}")
        if args.parity_max_items is not None:
            parity_items = parity_items[: int(args.parity_max_items)]

    t0 = time.perf_counter()
    model_bf16 = ScryModel.from_pretrained(ckpt_dir, dtype=torch.bfloat16, device=dev)
    bf16_mem = compute_module_storage_bytes(model_bf16)

    bf16_metrics: Dict[str, Any] = {}
    bf16_lat: Dict[str, float] = {}
    if not args.skip_parity:
        bf16_metrics = evaluate_parity_split(model_bf16, parity_items)
        print(f"[4B Quant BF16 {args.parity_split}] {bf16_metrics}", flush=True)
    if args.bench_latency:
        bf16_lat = _bench_solo_ms(model_bf16, parity_items, device=dev, warmup=args.warmup, n_bench=args.n_bench)

    qmeta = quantize_scry_model_int4(
        model_bf16,
        group_size=int(args.group_size),
        embed_group_size=int(args.embed_group_size),
        quant_preset=str(args.quant_preset),
        cal_items=cal_items,
        gptq_max_cal_items=int(args.gptq_cal_items),
    )
    out_dir = save_quantized_scry_checkpoint(
        model_bf16,
        save_dir=args.output_dir,
        quant_meta=qmeta,
        extra_manifest={
            "source_checkpoint": to_portable_path(ckpt_dir, root=_REPO_ROOT),
            "gptq_cal_split": "musique_train",
            "gptq_cal_items": len(cal_items),
            "gptq_cal_seed": int(args.seed),
            "v2_lock_hygiene": get_v2_lock_hygiene_summary(),
        },
    )
    for cal_src in (ckpt_dir / "id_calibration.json", ckpt_dir.parent / "id_calibration.json"):
        if cal_src.is_file():
            shutil.copy2(cal_src, out_dir / "id_calibration.json")
            break

    del model_bf16
    gc.collect()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)
        vram_before_load = float(torch.cuda.memory_allocated(dev))
    else:
        vram_before_load = 0.0

    router_q = ScryRouter.from_pretrained(out_dir, quantization="int4", mode="fast", device=dev)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
        resident_vram_gib = round((float(torch.cuda.memory_allocated(dev)) - vram_before_load) / (1024.0 ** 3), 4)
    else:
        resident_vram_gib = 0.0

    q_mem = compute_module_storage_bytes(router_q.model)
    qcfg = json.loads((out_dir / "quant_config.json").read_text(encoding="utf-8"))
    disk_gib = float(qcfg["total_artifact_gib"])
    storage_gib = round(q_mem["total_bytes"] / (1024.0 ** 3), 4)

    q_metrics: Dict[str, Any] = {}
    q_lat: Dict[str, float] = {}
    deltas_pp: Dict[str, float] = {}
    if not args.skip_parity:
        q_metrics = evaluate_parity_split(router_q, parity_items)
        print(f"[4B Quant W4W8 {args.parity_split}] {q_metrics}", flush=True)
        for mk in (
            "head1a_k_gold_chain_pct",
            "head1b_k_gold_chain_pct",
            "head1b_f1_exact_set_pct",
            "head1b_f2_chain_pct",
        ):
            if mk in bf16_metrics and mk in q_metrics:
                deltas_pp[mk] = round(float(q_metrics[mk]) - float(bf16_metrics[mk]), 3)
    if args.bench_latency:
        q_lat = _bench_solo_ms(router_q, parity_items, device=dev, warmup=args.warmup, n_bench=args.n_bench)

    max_drop_pp = max((max(0.0, -d) for d in deltas_pp.values()), default=0.0)
    size_pass = bool(disk_gib <= float(args.max_size_gib) and storage_gib <= float(args.max_size_gib))
    if dev.type == "cuda" and resident_vram_gib > 0:
        size_pass = size_pass and bool(resident_vram_gib <= float(args.max_size_gib))
    parity_pass = bool(args.skip_parity or max_drop_pp <= float(args.max_parity_drop_pp))

    report: Dict[str, Any] = {
        "source_checkpoint": to_portable_path(ckpt_dir, root=_REPO_ROOT),
        "export_dir": to_portable_path(out_dir, root=_REPO_ROOT),
        "quant_preset": str(args.quant_preset),
        "group_size": int(args.group_size),
        "embed_group_size": int(args.embed_group_size),
        "gptq_cal_items": len(cal_items),
        "bf16_storage_gib": round(bf16_mem["total_bytes"] / (1024.0 ** 3), 4),
        "quant_disk_gib": disk_gib,
        "quant_storage_gib": storage_gib,
        "quant_resident_vram_gib": resident_vram_gib,
        "compression_ratio": qmeta["compression_ratio"],
        "n_skipped_bf16_linears": qmeta["n_skipped_bf16_linears"],
        "n_quantized_int8_linears": qmeta["n_quantized_int8_linears"],
        "n_quantized_int4_linears": qmeta["n_quantized_int4_linears"],
        "parity_split": args.parity_split,
        "bf16_metrics": bf16_metrics,
        "quant_metrics": q_metrics,
        "deltas_pp": deltas_pp,
        "max_drop_pp": round(max_drop_pp, 3),
        "size_check_pass": size_pass,
        "parity_check_pass": parity_pass,
        "all_checks_pass": bool(size_pass and parity_pass),
        "power_limit_watts": _query_power_limit_watts(phys_idx) if phys_idx is not None else None,
        "bf16_latency": bf16_lat,
        "quant_latency": q_lat,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "v2_lock_hygiene": get_v2_lock_hygiene_summary(),
    }

    report_path = args.report_json or (out_dir / "quant_parity_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not report["all_checks_pass"]:
        print(
            f"ERROR: Quantization gate failed (size_check_pass={size_pass}, "
            f"parity_check_pass={parity_pass}, max_drop_pp={report['max_drop_pp']}).",
            file=sys.stderr,
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
