#!/usr/bin/env python3
"""Frozen Qwen/Qwen4-35B-A3B downstream QA evaluator (MuSiQue-eval N=1,209 at d=50).

Runs without datasets or fla imports and checks assert_pool_v2_locks on loaded pools:
  - Computes in-pool bm25_top10_in_d50 directly over each shuffled d=50 pool.
  - Loads arm selection maps from --closure-dir (results/v2_closure/ by default).
  - Evaluates recall-oriented (sel_head1b_f2, sel_head1a_dyn) and F1-oriented
    (sel_head1b_f1, sel_head1a_tau_f1) routing policies alongside no_context,
    oracle_gold, stuff_top50, bm25_top10_in_d50, and external reranker baselines.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from scry.data.bm25 import score_pool_bm25
from scry.data.pools import load_musique_dev_eval_latency_panel, load_musique_dev_long_pools
from scry.data.v2_locks import assert_pool_v2_locks, get_v2_lock_hygiene_summary
from scry.eval.answerer import (
    clear_prompt_memo,
    evaluate_answerer_on_selections,
    load_frozen_answerer,
)
from scry.eval.metrics import select_topk_indices, summarize_latency_ms
from scry.config import is_within_power_band, resolve_physical_cuda_index, write_json as _write_json

QWEN4_35B_MODEL_ID = "Qwen/Qwen4-35B-A3B"


def _resolve_answerer_placement(device: str) -> Tuple[torch.device, Optional[Any], Optional[Dict[Any, str]], bool]:
    """Resolve `(ans_dev, device_map, max_memory, is_multi_gpu_auto)` honoring explicit `--device`.

    - `--device auto`: shards across all visible CUDA GPUs via `device_map="auto"` (falls back to CPU if no CUDA).
    - `--device cpu`: runs strictly on CPU (`device_map=None`) even on a CUDA host.
    - `--device cuda:N`: pins the reader strictly to `cuda:N` (`device_map={"": "cuda:N"}`).
    """
    raw = str(device).strip().lower()
    if raw == "auto":
        if torch.cuda.is_available():
            n_gpu = torch.cuda.device_count()
            max_mem = {i: "65GiB" for i in range(n_gpu)} if n_gpu >= 2 else None
            return torch.device("cuda:0"), "auto", max_mem, (n_gpu >= 2)
        return torch.device("cpu"), None, None, False
    ans_dev = torch.device(device)
    if ans_dev.type == "cuda":
        idx = 0 if ans_dev.index is None else int(ans_dev.index)
        return torch.device(f"cuda:{idx}"), {"": f"cuda:{idx}"}, None, False
    return ans_dev, None, None, False


def _sync_all_cuda(device: Optional[torch.device] = None, *, all_gpus: bool = False) -> None:
    if device is not None and device.type != "cuda":
        return
    if not torch.cuda.is_available():
        return
    if all_gpus:
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)
    elif device is not None:
        torch.cuda.synchronize(device)
    else:
        torch.cuda.synchronize()


def _query_power_limits() -> List[float]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return [float(x.strip()) for x in r.stdout.strip().splitlines() if x.strip()]
    except Exception:
        return []


def _resolve_closure_file(arm_dir: Path, filename: str) -> Optional[Path]:
    for cand in (arm_dir / filename, arm_dir / "eval" / filename):
        if cand.is_file():
            return cand
    return None


def _load_d50_sel_map(arm_dir: Path, sel_key: str, filename: str = "musique_dev_eval_d50.json") -> Optional[Dict[str, List[int]]]:
    p = _resolve_closure_file(arm_dir, filename)
    if p is None:
        return None
    rec = json.loads(p.read_text(encoding="utf-8"))
    items = rec.get("items") or []
    assert_pool_v2_locks(items, context=str(p))
    out: Dict[str, List[int]] = {}
    for it in items:
        if sel_key in it:
            out[str(it["item_id"])] = [int(x) for x in it[sel_key]]
    return out if out else None


def _load_reusable_35b_cache(paths: Sequence[Path]) -> Dict[Tuple[str, Tuple[int, ...]], Dict[str, Any]]:
    """Index already-scored Qwen/Qwen4-35B-A3B predictions by (item_id, tuple(selected))."""
    cache: Dict[Tuple[str, Tuple[int, ...]], Dict[str, Any]] = {}
    for p in paths:
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for section in ("arms", "panel200_arms"):
            for arm_entry in (data.get(section) or {}).values():
                for row in arm_entry.get("items") or []:
                    iid = str(row["item_id"])
                    sel = tuple(int(x) for x in row["selected"])
                    if "pred_ans" in row and "em_hit" in row:
                        cache[(iid, sel)] = {
                            "pred_ans": str(row["pred_ans"]),
                            "em_hit": int(row["em_hit"]),
                            "f1": float(row["f1"]),
                            "prompt_toks": int(row["prompt_toks"]),
                            "gen_toks": int(row["gen_toks"]),
                            "answerer_ms": float(row.get("answerer_ms", 0.0)),
                        }
    return cache


def _agg_35b(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not sub:
        return {"n": 0}
    return {
        "n": len(sub),
        "em_pct": round(100.0 * float(np.mean([int(x["em_hit"]) for x in sub])), 3),
        "f1_pct": round(100.0 * float(np.mean([float(x["f1"]) for x in sub])), 3),
        "mean_prompt_toks": round(float(np.mean([int(x["prompt_toks"]) for x in sub])), 1),
        "mean_k": round(float(np.mean([len(x["selected"]) for x in sub])), 3),
    }


def _score_arm_on_pool(
    pool_items: Sequence[Dict[str, Any]],
    sel_map: Dict[str, List[int]],
    pred_cache: Dict[Tuple[str, Tuple[int, ...]], Dict[str, Any]],
    ans_model: Any,
    ans_tok: Any,
    batch_size: int,
    device: str | torch.device = "cuda:0",
) -> Dict[str, Any]:
    t0 = time.time()
    missing_pos: List[int] = []
    arows: List[Optional[Dict[str, Any]]] = [None] * len(pool_items)
    for idx, it in enumerate(pool_items):
        iid = str(it["item_id"])
        sel_t = tuple(sel_map[iid])
        hit = pred_cache.get((iid, sel_t))
        if hit is not None:
            arows[idx] = dict(hit)
        else:
            missing_pos.append(idx)

    n_reused = len(pool_items) - len(missing_pos)
    if missing_pos:
        assert ans_model is not None and ans_tok is not None
        qs_m = [str(pool_items[i]["question"]) for i in missing_pos]
        als_m = [list(pool_items[i].get("aliases") or [pool_items[i]["answer"]]) for i in missing_pos]
        ps_m = [
            [str(pool_items[i]["candidates"][j]["formatted"]) for j in sel_map[str(pool_items[i]["item_id"])]]
            for i in missing_pos
        ]
        ans_dev = _resolve_answerer_placement(device)[0]
        new_rows = evaluate_answerer_on_selections(
            model=ans_model,
            tok=ans_tok,
            model_id=QWEN4_35B_MODEL_ID,
            questions=qs_m,
            aliases_list=als_m,
            selected_passages_list=ps_m,
            device=ans_dev,
            batch_size=batch_size,
            max_prompt_len=32768,
            use_memo=True,
            persist_memo=True,
        )
        for pos, ar in zip(missing_pos, new_rows):
            arows[pos] = ar
            iid = str(pool_items[pos]["item_id"])
            pred_cache[(iid, tuple(sel_map[iid]))] = dict(ar)

    items_out = [
        {
            "item_id": str(it["item_id"]),
            "n_hops": int(it["n_hops"]),
            "selected": sel_map[str(it["item_id"])],
            **(ar or {}),
        }
        for it, ar in zip(pool_items, arows)
    ]
    arm_sum = {
        "all": _agg_35b(items_out),
        "2_hop": _agg_35b([x for x in items_out if x["n_hops"] == 2]),
        "3_4_hop": _agg_35b([x for x in items_out if x["n_hops"] >= 3]),
        "reused_cached_items": n_reused,
        "newly_scored_items": len(missing_pos),
        "elapsed_s": round(time.time() - t0, 2),
    }
    return {"summary": arm_sum, "items": items_out}


def run_closure_35b_eval_em_d50(
    closure_dir: Path,
    extra_cache_dir: Optional[Path],
    out_path: Path,
    device: str = "cuda:0",
    batch_size: int = 24,
    max_items: Optional[int] = None,
    only_arms: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run full musique_dev_eval (N=1,209 d=50) Qwen/Qwen4-35B-A3B EM across all Closure arms."""
    eval_d50 = load_musique_dev_long_pools(target_k=50, split="eval", seed=42)
    if max_items is not None:
        eval_d50 = eval_d50[:max_items]
    assert_pool_v2_locks(eval_d50, context="closure_35b_eval_d50")

    bm25_top10_map = {
        str(it["item_id"]): select_topk_indices(
            score_pool_bm25(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]]),
            k=10,
        )
        for it in eval_d50
    }
    arm_specs: List[Tuple[str, Dict[str, List[int]]]] = [
        ("no_context", {str(it["item_id"]): [] for it in eval_d50}),
        ("oracle_gold", {str(it["item_id"]): [int(x) for x in it["gold_indices"]] for it in eval_d50}),
        ("stuff_top50", {str(it["item_id"]): list(range(50)) for it in eval_d50}),
        ("bm25_top10_in_d50", bm25_top10_map),
    ]

    disk_specs: List[Tuple[str, Path, str]] = []
    for s in (42, 43, 44):
        disk_specs.extend(
            [
                (f"scry_v2_4b_seed{s}_f2", closure_dir / f"scry_v2_4b_seed{s}", "sel_head1b_f2"),
                (f"scry_v2_4b_seed{s}_1a_dyn", closure_dir / f"scry_v2_4b_seed{s}", "sel_head1a_dyn"),
                (f"scry_v2_4b_seed{s}_f1", closure_dir / f"scry_v2_4b_seed{s}", "sel_head1b_f1"),
                (f"scry_v2_4b_seed{s}_1a_tf1", closure_dir / f"scry_v2_4b_seed{s}", "sel_head1a_tau_f1"),
                (f"scry_v2_4b_seed{s}_top4", closure_dir / f"scry_v2_4b_seed{s}", "sel_head1a_k4"),
                (f"scry_v1_4b_seed{s}_dyn", closure_dir / f"scry_v1_4b_seed{s}", "sel_head1a_dyn"),
                (f"scry_v1_4b_seed{s}_tf1", closure_dir / f"scry_v1_4b_seed{s}", "sel_head1a_tau_f1"),
                (f"scry_v1_4b_seed{s}_top4", closure_dir / f"scry_v1_4b_seed{s}", "sel_head1a_k4"),
            ]
        )
    for s in (42, 43, 44):
        disk_specs.extend(
            [
                (f"scry_v2_08b_seed{s}_f2", closure_dir / f"scry_v2_08b_seed{s}", "sel_head1b_f2"),
                (f"scry_v2_08b_seed{s}_1a_dyn", closure_dir / f"scry_v2_08b_seed{s}", "sel_head1a_dyn"),
                (f"scry_v2_08b_seed{s}_f1", closure_dir / f"scry_v2_08b_seed{s}", "sel_head1b_f1"),
                (f"scry_v2_08b_seed{s}_1a_tf1", closure_dir / f"scry_v2_08b_seed{s}", "sel_head1a_tau_f1"),
                (f"scry_v2_08b_seed{s}_top4", closure_dir / f"scry_v2_08b_seed{s}", "sel_head1a_k4"),
                (f"scry_v1_rebal_08b_seed{s}_dyn", closure_dir / f"scry_v1_rebal_08b_seed{s}", "sel_head1a_dyn"),
                (f"scry_v1_rebal_08b_seed{s}_tf1", closure_dir / f"scry_v1_rebal_08b_seed{s}", "sel_head1a_tau_f1"),
                (f"scry_v1_rebal_08b_seed{s}_top4", closure_dir / f"scry_v1_rebal_08b_seed{s}", "sel_head1a_k4"),
                (f"scry_v1_pub_08b_seed{s}_dyn", closure_dir / f"scry_v1_pub_08b_seed{s}", "sel_head1a_dyn"),
                (f"scry_v1_pub_08b_seed{s}_tf1", closure_dir / f"scry_v1_pub_08b_seed{s}", "sel_head1a_tau_f1"),
                (f"scry_v1_pub_08b_seed{s}_top4", closure_dir / f"scry_v1_pub_08b_seed{s}", "sel_head1a_k4"),
            ]
        )
    for base_arm in ("ensemble_08b_seed42", "ablation_fp32_master_v2_08b_seed42", "ablation_fp32_master_v2_08b"):
        disk_specs.extend(
            [
                (f"{base_arm}_f2", closure_dir / base_arm, "sel_head1b_f2"),
                (f"{base_arm}_1a_dyn", closure_dir / base_arm, "sel_head1a_dyn"),
                (f"{base_arm}_f1", closure_dir / base_arm, "sel_head1b_f1"),
                (f"{base_arm}_1a_tf1", closure_dir / base_arm, "sel_head1a_tau_f1"),
            ]
        )
    disk_specs.extend(
        [
            ("jina_v3_5_top4", closure_dir / "jina_v3_5", "sel_head1a_k4"),
            ("jina_v3_5_tau_f1_ext", closure_dir / "jina_v3_5", "sel_tau_f1_ext_2_4"),
            ("jina_v3_top4", closure_dir / "jina_v3", "sel_head1a_k4"),
            ("jina_v3_tau_f1_ext", closure_dir / "jina_v3", "sel_tau_f1_ext_2_4"),
            ("qrranker_4b_top4", closure_dir / "qrranker_4b", "sel_head1a_k4"),
            ("qrranker_4b_tau_f1_ext", closure_dir / "qrranker_4b", "sel_tau_f1_ext_2_4"),
            ("qwen3_reranker_4b_top4", closure_dir / "qwen3_reranker_4b", "sel_head1a_k4"),
            ("qwen3_reranker_4b_tau_f1_ext", closure_dir / "qwen3_reranker_4b", "sel_tau_f1_ext_2_4"),
            ("bge_v2_m3_top4", closure_dir / "bge_v2_m3", "sel_head1a_k4"),
            ("bge_v2_m3_tau_f1_ext", closure_dir / "bge_v2_m3", "sel_tau_f1_ext_2_4"),
            ("blockrank_7b_top4", closure_dir / "blockrank_7b", "sel_head1a_k4"),
            ("blockrank_7b_tau_f1_ext", closure_dir / "blockrank_7b", "sel_tau_f1_ext_2_4"),
            ("reasonrank_7b_top4", closure_dir / "reasonrank_7b", "sel_head1a_k4"),
            ("reasonrank_7b_tau_f1_ext", closure_dir / "reasonrank_7b", "sel_tau_f1_ext_2_4"),
        ]
    )

    for arm_name, adir, sk in disk_specs:
        smap = _load_d50_sel_map(adir, sk)
        if smap is not None and all(str(it["item_id"]) in smap for it in eval_d50):
            arm_specs.append((arm_name, smap))

    panel200_items = load_musique_dev_eval_latency_panel(target_k=50, n_2hop=100, n_34hop=100, seed=42)
    if max_items is not None:
        panel200_items = panel200_items[:max_items]
    panel200_specs: List[Tuple[str, Dict[str, List[int]]]] = []
    for p_name, p_dir, p_key in (
        ("reasonrank_7b_panel200_top4", closure_dir / "reasonrank_7b", "sel_head1a_k4"),
        ("reasonrank_7b_panel200_tau_f1_ext", closure_dir / "reasonrank_7b", "sel_tau_f1_ext_2_4"),
    ):
        smap_p = _load_d50_sel_map(p_dir, p_key, filename="musique_dev_eval_d50_panel200.json")
        if smap_p is not None and all(str(it["item_id"]) in smap_p for it in panel200_items):
            panel200_specs.append((p_name, smap_p))

    if only_arms:
        want = set(only_arms)
        arm_specs = [(n, m) for n, m in arm_specs if n in want]
        panel200_specs = [(n, m) for n, m in panel200_specs if n in want]

    cache_paths = [out_path]
    if extra_cache_dir is not None:
        cache_paths.append(extra_cache_dir / "qwen4_35b_eval_d50_em.json")
    pred_cache = _load_reusable_35b_cache(cache_paths)
    results_arms: Dict[str, Any] = {}
    results_panel200: Dict[str, Any] = {}
    if out_path.is_file():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        results_arms.update(prev.get("arms") or {})
        results_panel200.update(prev.get("panel200_arms") or {})

    need_gpu = any(
        any((str(it["item_id"]), tuple(sel_map[str(it["item_id"])])) not in pred_cache for it in eval_d50)
        for _, sel_map in arm_specs
    ) or any(
        any((str(it["item_id"]), tuple(sel_map[str(it["item_id"])])) not in pred_cache for it in panel200_items)
        for _, sel_map in panel200_specs
    )

    ans_model: Any = None
    ans_tok: Any = None
    if need_gpu:
        ans_dev, eff_device_map, max_mem, is_multi_gpu_auto = _resolve_answerer_placement(device)
        loc_desc = "across visible GPUs (device_map='auto')" if is_multi_gpu_auto else f"on {ans_dev}"
        print(f"[Closure 35B EM | N={len(eval_d50)} d=50] Loading {QWEN4_35B_MODEL_ID} {loc_desc}...", flush=True)
        ans_model, ans_tok = load_frozen_answerer(
            QWEN4_35B_MODEL_ID,
            device=ans_dev,
            dtype=torch.bfloat16,
            device_map=eff_device_map,
            max_memory=max_mem,
        )

    t_all = time.time()
    for arm_name, sel_map in arm_specs:
        entry = _score_arm_on_pool(eval_d50, sel_map, pred_cache, ans_model, ans_tok, batch_size, device=device)
        results_arms[arm_name] = entry
        arm_sum = entry["summary"]
        print(
            f"  [Closure 35B EM | {arm_name}] all={arm_sum['all'].get('em_pct', 0.0):.2f}% "
            f"3-4h={arm_sum['3_4_hop'].get('em_pct', 0.0):.2f}% "
            f"toks={arm_sum['all'].get('mean_prompt_toks', 0.0):.1f} "
            f"(reused={arm_sum['reused_cached_items']}, new={arm_sum['newly_scored_items']}, {arm_sum['elapsed_s']:.1f}s)",
            flush=True,
        )
        _write_json(
            out_path,
            {
                "benchmark": "v2_closure_qwen4_35b_eval_d50_em",
                "answerer_model_id": QWEN4_35B_MODEL_ID,
                "n_items": len(eval_d50),
                "elapsed_s": round(time.time() - t_all, 2),
                "v2_lock_hygiene": get_v2_lock_hygiene_summary(),
                "arms": results_arms,
                "panel200_arms": results_panel200,
            },
        )

    for p_name, sel_map in panel200_specs:
        entry = _score_arm_on_pool(panel200_items, sel_map, pred_cache, ans_model, ans_tok, batch_size, device=device)
        results_panel200[p_name] = entry
        arm_sum = entry["summary"]
        print(
            f"  [Closure 35B EM Panel200 | {p_name}] all={arm_sum['all'].get('em_pct', 0.0):.2f}% "
            f"3-4h={arm_sum['3_4_hop'].get('em_pct', 0.0):.2f}% "
            f"(reused={arm_sum['reused_cached_items']}, new={arm_sum['newly_scored_items']})",
            flush=True,
        )
        _write_json(
            out_path,
            {
                "benchmark": "v2_closure_qwen4_35b_eval_d50_em",
                "answerer_model_id": QWEN4_35B_MODEL_ID,
                "n_items": len(eval_d50),
                "elapsed_s": round(time.time() - t_all, 2),
                "v2_lock_hygiene": get_v2_lock_hygiene_summary(),
                "arms": results_arms,
                "panel200_arms": results_panel200,
            },
        )

    if ans_model is not None:
        del ans_model, ans_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results_arms


def _resolve_solo_latency_file(arm_dir: Path) -> Optional[Path]:
    """Locate the solo latency JSON produced by eval_closed_and_open.py (--bench-latency)."""
    for fname in ("latency_closure_solo.json", "latency_v2_phase_b_solo.json"):
        p = _resolve_closure_file(arm_dir, fname)
        if p is not None:
            return p
    return None


def _load_depth_router_panel_map(
    arm_dir: Path,
    depth: int,
    panel_item_ids: Sequence[str],
) -> Optional[Dict[str, Dict[str, Any]]]:
    """Extract per-item {router_ms, selected_indices} for `depth` from a solo latency file."""
    lat_p = _resolve_solo_latency_file(arm_dir)
    if lat_p is None:
        return None
    lrec = json.loads(lat_p.read_text(encoding="utf-8"))
    d_entry = next(
        (
            v
            for v in (lrec.get("arms") or {}).values()
            if isinstance(v, dict) and int(v.get("pool_depth", -1)) == int(depth)
        ),
        None,
    )
    if not (d_entry and isinstance(d_entry.get("per_item"), list)):
        return None
    rmap = {str(x["item_id"]): x for x in d_entry["per_item"]}
    if not all(str(iid) in rmap for iid in panel_item_ids):
        return None
    return rmap


def run_e2e_bs1_latency_bench(
    closure_dir: Path,
    out_path: Path,
    device: str = "cuda:0",
    depths: Sequence[int] = (50, 100),
    warmup: int = 10,
    require_600w: bool = True,
    max_items: Optional[int] = None,
    require_all_routers: bool = True,
) -> Dict[str, Any]:
    """Idle 600 W solo bs=1 E2E latency (router_ms + answerer_ms) on the stratified N=200 panel at d=50 and d=100."""
    ans_dev, eff_device_map, max_mem, is_multi_gpu_auto = _resolve_answerer_placement(device)
    power = _query_power_limits()
    if require_600w and ans_dev.type == "cuda" and power:
        if is_multi_gpu_auto:
            active_phys = [
                idx
                for i in range(torch.cuda.device_count())
                for idx in (resolve_physical_cuda_index(f"cuda:{i}"),)
                if idx is not None and 0 <= idx < len(power)
            ]
        else:
            p_idx = resolve_physical_cuda_index(ans_dev)
            active_phys = [p_idx] if (p_idx is not None and 0 <= p_idx < len(power)) else []
        bad = [(idx, power[idx]) for idx in active_phys if not is_within_power_band(power[idx])]
        if bad:
            raise RuntimeError(
                f"Refusing to run 600W solo latency with out-of-band GPU power caps {bad} "
                f"(expected 600 +/- 5 W). Restore 600 W or pass --allow-non-600w."
            )

    router_dirs = [
        ("scry_v2_4b", closure_dir / "scry_v2_4b_seed42"),
        ("scry_v1_4b", closure_dir / "scry_v1_4b_seed42"),
        ("scry_v2_08b", closure_dir / "scry_v2_08b_seed42"),
        ("ensemble_08b", closure_dir / "ensemble_08b_seed42"),
        ("qrranker_4b", closure_dir / "qrranker_4b"),
    ]

    # Pre-validate panels and paired solo-latency router files before loading the 35B reader.
    prepared_depths: List[Tuple[int, List[Dict[str, Any]], List[Dict[str, Any]], List[Tuple[str, Dict[str, Dict[str, Any]]]]]] = []
    for depth_raw in depths:
        depth = int(depth_raw)
        warm_pool = load_musique_dev_long_pools(target_k=depth, split="tune", seed=42)[: int(warmup)]
        panel = load_musique_dev_eval_latency_panel(target_k=depth, n_2hop=100, n_34hop=100, seed=42)
        if max_items is not None:
            panel = panel[: int(max_items)]
        assert_pool_v2_locks(panel, context=f"qwen4_35b_e2e_lat_d{depth}")
        panel_ids = [str(it["item_id"]) for it in panel]

        arms_to_time: List[Tuple[str, Dict[str, Dict[str, Any]]]] = [
            (
                f"stuff_top{depth}",
                {
                    str(it["item_id"]): {"router_ms": 0.0, "selected_indices": list(range(depth))}
                    for it in panel
                },
            )
        ]
        missing_routers: List[str] = []
        for r_name, r_dir in router_dirs:
            rmap = _load_depth_router_panel_map(r_dir, depth=depth, panel_item_ids=panel_ids)
            if rmap is not None:
                arms_to_time.append((r_name, rmap))
            else:
                missing_routers.append(f"{r_name} ({r_dir / 'latency_closure_solo.json'})")

        if missing_routers and require_all_routers:
            raise FileNotFoundError(
                f"Missing paired solo router latency files at d={depth}: {', '.join(missing_routers)}. "
                f"Run scripts/eval_closed_and_open.py --bench-latency for those arms first, "
                f"or pass --allow-missing-routers for a partial benchmark."
            )
        if len(arms_to_time) <= 1:
            raise FileNotFoundError(
                f"No paired solo router latency files found at d={depth} under {closure_dir}. "
                f"Run scripts/eval_closed_and_open.py --bench-latency before --bench-e2e-latency."
            )
        prepared_depths.append((depth, warm_pool, panel, arms_to_time))

    loc_desc = "across visible GPUs (device_map='auto')" if is_multi_gpu_auto else f"on {ans_dev}"
    print(f"[35B Solo bs=1 E2E Latency | power={power}] Loading {QWEN4_35B_MODEL_ID} {loc_desc}...", flush=True)
    ans_model, ans_tok = load_frozen_answerer(
        QWEN4_35B_MODEL_ID,
        device=ans_dev,
        dtype=torch.bfloat16,
        device_map=eff_device_map,
        max_memory=max_mem,
    )

    by_depth: Dict[str, Any] = {}
    for depth, warm_pool, panel, arms_to_time in prepared_depths:
        depth_arms: Dict[str, Any] = {}
        stuff_med_ms: Optional[float] = None
        stuff_mean_ms: Optional[float] = None

        for arm_name, rmap in arms_to_time:
            for it in warm_pool:
                clear_prompt_memo()
                sel_w = list(range(depth)) if arm_name.startswith("stuff_") else list(range(min(3, depth)))
                evaluate_answerer_on_selections(
                    model=ans_model,
                    tok=ans_tok,
                    model_id=QWEN4_35B_MODEL_ID,
                    questions=[str(it["question"])],
                    aliases_list=[list(it.get("aliases") or [it["answer"]])],
                    selected_passages_list=[[str(it["candidates"][i]["formatted"]) for i in sel_w]],
                    device=ans_dev,
                    batch_size=1,
                    max_prompt_len=32768,
                    use_memo=False,
                    persist_memo=False,
                )
            _sync_all_cuda(ans_dev, all_gpus=is_multi_gpu_auto)

            r_ms_list: List[float] = []
            a_ms_list: List[float] = []
            e2e_ms_list: List[float] = []
            toks_list: List[int] = []
            per_item_rows: List[Dict[str, Any]] = []
            for it in panel:
                iid = str(it["item_id"])
                r_info = rmap[iid]
                r_ms = float(r_info["router_ms"])
                sel = [int(i) for i in r_info["selected_indices"]]
                passages = [str(it["candidates"][i]["formatted"]) for i in sel]

                clear_prompt_memo()
                _sync_all_cuda(ans_dev, all_gpus=is_multi_gpu_auto)
                t0 = time.perf_counter()
                ar = evaluate_answerer_on_selections(
                    model=ans_model,
                    tok=ans_tok,
                    model_id=QWEN4_35B_MODEL_ID,
                    questions=[str(it["question"])],
                    aliases_list=[list(it.get("aliases") or [it["answer"]])],
                    selected_passages_list=[passages],
                    device=ans_dev,
                    batch_size=1,
                    max_prompt_len=32768,
                    use_memo=False,
                    persist_memo=False,
                )[0]
                _sync_all_cuda(ans_dev, all_gpus=is_multi_gpu_auto)
                a_ms = round(1000.0 * (time.perf_counter() - t0), 3)
                e2e_ms = round(r_ms + a_ms, 3)

                r_ms_list.append(r_ms)
                a_ms_list.append(a_ms)
                e2e_ms_list.append(e2e_ms)
                toks_list.append(int(ar["prompt_toks"]))
                per_item_rows.append(
                    {
                        "item_id": iid,
                        "n_hops": int(it["n_hops"]),
                        "router_ms": round(r_ms, 3),
                        "answerer_ms": a_ms,
                        "e2e_ms": e2e_ms,
                        "prompt_toks": int(ar["prompt_toks"]),
                        "em_hit": int(ar["em_hit"]),
                    }
                )

            e2e_sum = summarize_latency_ms(e2e_ms_list)
            if arm_name == f"stuff_top{depth}":
                stuff_med_ms = float(e2e_sum["med_ms"])
                stuff_mean_ms = float(e2e_sum["mean_ms"])

            entry: Dict[str, Any] = {
                "n_bench": len(panel),
                "mean_prompt_toks": round(float(np.mean(toks_list)), 1) if toks_list else 0.0,
                "router_ms": summarize_latency_ms(r_ms_list),
                "answerer_ms": summarize_latency_ms(a_ms_list),
                "e2e_ms": e2e_sum,
                "e2e_ms_2hop": summarize_latency_ms([x["e2e_ms"] for x in per_item_rows if x["n_hops"] == 2]),
                "e2e_ms_3_4hop": summarize_latency_ms([x["e2e_ms"] for x in per_item_rows if x["n_hops"] >= 3]),
                "per_item": per_item_rows,
            }
            if stuff_med_ms is not None and arm_name != f"stuff_top{depth}":
                entry["speedup_vs_stuff_med_x"] = round(stuff_med_ms / max(float(e2e_sum["med_ms"]), 1e-6), 3)
                entry["speedup_vs_stuff_mean_x"] = round(
                    (stuff_mean_ms or 0.0) / max(float(e2e_sum["mean_ms"]), 1e-6), 3
                )
            depth_arms[arm_name] = entry
            print(
                f"  [35B E2E d={depth} | {arm_name}] router={entry['router_ms']['med_ms']:.1f}ms "
                f"ans={entry['answerer_ms']['med_ms']:.1f}ms e2e={entry['e2e_ms']['med_ms']:.1f}ms "
                f"speedup={entry.get('speedup_vs_stuff_med_x', 1.0):.2f}x",
                flush=True,
            )

        by_depth[f"d{depth}"] = {"pool_depth": depth, "n_bench": len(panel), "arms": depth_arms}
        payload = {
            "benchmark": "v2_qwen4_35b_solo_bs1_e2e_d50_d100",
            "answerer_model_id": QWEN4_35B_MODEL_ID,
            "power_limits_watts": power,
            "warmup": int(warmup),
            "v2_lock_hygiene": get_v2_lock_hygiene_summary(),
            "depths": by_depth,
        }
        _write_json(out_path, payload)

    del ans_model, ans_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "benchmark": "v2_qwen4_35b_solo_bs1_e2e_d50_d100",
        "answerer_model_id": QWEN4_35B_MODEL_ID,
        "power_limits_watts": power,
        "warmup": int(warmup),
        "v2_lock_hygiene": get_v2_lock_hygiene_summary(),
        "depths": by_depth,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Scry 2 Qwen4-35B-A3B Full-Eval EM (d=50) & Solo E2E Latency (d=50, 100)")
    ap.add_argument("--closure-dir", type=Path, default=Path("results/v2_closure"))
    ap.add_argument(
        "--extra-cache-dir",
        type=Path,
        default=None,
        help="Optional directory containing an existing qwen4_35b_eval_d50_em.json prediction cache to reuse.",
    )
    ap.add_argument("--out-path", type=Path, default=Path("results/v2_closure/qwen4_35b_eval_d50_em.json"))
    ap.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Target device (`cuda:0`, `cuda:1`, `cpu`, or `auto` for multi-GPU device_map='auto' sharding).",
    )
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--only-arms", nargs="*", default=None)
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument(
        "--bench-e2e-latency",
        action="store_true",
        help="Benchmark idle 600 W solo bs=1 E2E latency on the stratified N=200 panel at d=50 and d=100.",
    )
    ap.add_argument(
        "--latency-out-path",
        type=Path,
        default=Path("results/v2_closure/qwen4_35b_e2e_latency_d50_d100.json"),
    )
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--allow-non-600w", action="store_true")
    ap.add_argument(
        "--allow-missing-routers",
        action="store_true",
        help="Allow --bench-e2e-latency to run when only a subset of router solo-latency files is present.",
    )
    args = ap.parse_args()

    closure_root = (Path(_REPO_ROOT) / "results" / "v2_closure").resolve()
    target_out = (args.latency_out_path if args.bench_e2e_latency else args.out_path).resolve()
    if args.max_items is not None and (target_out == closure_root or closure_root in target_out.parents):
        raise ValueError(
            f"Refusing to run with --max-items={args.max_items} writing into {target_out} "
            f"(inside {closure_root}). Use an output path outside results/v2_closure for --max-items runs."
        )

    if args.bench_e2e_latency:
        run_e2e_bs1_latency_bench(
            closure_dir=args.closure_dir,
            out_path=args.latency_out_path,
            device=args.device,
            warmup=args.warmup,
            require_600w=not args.allow_non_600w,
            max_items=args.max_items,
            require_all_routers=not args.allow_missing_routers,
        )
        return

    run_closure_35b_eval_em_d50(
        closure_dir=args.closure_dir,
        extra_cache_dir=args.extra_cache_dir,
        out_path=args.out_path,
        device=args.device,
        batch_size=args.batch_size,
        max_items=args.max_items,
        only_arms=args.only_arms,
    )


if __name__ == "__main__":
    main()
