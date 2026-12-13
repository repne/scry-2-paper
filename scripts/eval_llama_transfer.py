#!/usr/bin/env python3
"""Non-Qwen Reader Transfer (meta-llama/Llama-3.1-8B-Instruct, 0 Controller Reruns, Full 3-Seed 2x2).

Scores already-saved selections from results/v2_closure/ across all 3 seeds (42, 43, 44) on:
  1. musique_dev_eval d=50 (N=1,209)
  2. 2wiki_varcard_dev closed d=20 (N=1,000)
  3. 2wiki_varcard_dev open-corpus BGE-M3 T=2 (N=1,000)
  4. 2wiki_varcard_dev open-corpus BGE-M3 T=3 (N=1,000)

Includes lower/upper bounds (no_context, oracle_gold), fixed-size k=4 parity arms (*_top4),
3-seed item-mean aggregation (multi_seed_summary), and multi-seed paired 95% CIs (paired_cis).
Enforces assert_pool_v2_locks everywhere (0 sealed hits).
Writes results/v2_closure/llama31_8b_transfer_em.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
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
from scry.data.open_corpus import load_2wiki_varcard_dev_open_corpus_bank
from scry.data.pools import load_2wiki_varcard_dev_pools, load_musique_dev_long_pools
from scry.data.v2_locks import assert_pool_v2_locks, get_v2_lock_hygiene_summary
from scry.eval.answerer import evaluate_answerer_on_selections, load_frozen_answerer
from scry.eval.metrics import select_topk_indices
from scry.config import write_json as _write_json
from scry.eval.v2_eval import paired_item_mean_ci

LLAMA31_8B_MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"

LLAMA_MULTI_SEED_SPECS: Dict[str, List[str]] = {
    "scry_v2_4b_f2_3seed": [f"scry_v2_4b_seed{s}_f2" for s in (42, 43, 44)],
    "scry_v2_4b_f1_3seed": [f"scry_v2_4b_seed{s}_f1" for s in (42, 43, 44)],
    "scry_v2_4b_top4_3seed": [f"scry_v2_4b_seed{s}_top4" for s in (42, 43, 44)],
    "scry_v1_4b_dyn_3seed": [f"scry_v1_4b_seed{s}_dyn" for s in (42, 43, 44)],
    "scry_v1_4b_tf1_3seed": [f"scry_v1_4b_seed{s}_tf1" for s in (42, 43, 44)],
    "scry_v1_4b_top4_3seed": [f"scry_v1_4b_seed{s}_top4" for s in (42, 43, 44)],
    "scry_v2_08b_f2_3seed": [f"scry_v2_08b_seed{s}_f2" for s in (42, 43, 44)],
    "scry_v2_08b_f1_3seed": [f"scry_v2_08b_seed{s}_f1" for s in (42, 43, 44)],
    "scry_v2_08b_top4_3seed": [f"scry_v2_08b_seed{s}_top4" for s in (42, 43, 44)],
    "scry_v1_rebal_08b_dyn_3seed": [f"scry_v1_rebal_08b_seed{s}_dyn" for s in (42, 43, 44)],
    "scry_v1_rebal_08b_tf1_3seed": [f"scry_v1_rebal_08b_seed{s}_tf1" for s in (42, 43, 44)],
    "scry_v1_rebal_08b_top4_3seed": [f"scry_v1_rebal_08b_seed{s}_top4" for s in (42, 43, 44)],
    "scry_v1_pub_08b_dyn_3seed": [f"scry_v1_pub_08b_seed{s}_dyn" for s in (42, 43, 44)],
    "scry_v1_pub_08b_tf1_3seed": [f"scry_v1_pub_08b_seed{s}_tf1" for s in (42, 43, 44)],
    "scry_v1_pub_08b_top4_3seed": [f"scry_v1_pub_08b_seed{s}_top4" for s in (42, 43, 44)],
}


def _load_closed_sel_and_exact(
    arm_dir: Path,
    filename: str,
    sel_key: str,
) -> Optional[Tuple[Dict[str, List[int]], Dict[str, int]]]:
    p = arm_dir / filename
    if not p.is_file():
        return None
    rec = json.loads(p.read_text(encoding="utf-8"))
    items = rec.get("items") or []
    assert_pool_v2_locks(items, context=str(p))
    ex_key = sel_key.replace("sel_", "exact_", 1)
    sel_map: Dict[str, List[int]] = {}
    ex_map: Dict[str, int] = {}
    for it in items:
        if sel_key in it:
            iid = str(it["item_id"])
            sel_map[iid] = [int(x) for x in it[sel_key]]
            if ex_key in it:
                ex_map[iid] = int(it[ex_key])
    return (sel_map, ex_map) if sel_map else None


def _load_oc_sel_and_exact(
    arm_dir: Path,
    policy: str,
    round_key: str = "t3",
) -> Optional[Tuple[Dict[str, List[int]], Dict[str, int]]]:
    p = arm_dir / "oc_2wiki_varcard_bge_m3_t2_t3.json"
    if not p.is_file():
        return None
    rec = json.loads(p.read_text(encoding="utf-8"))
    rows = ((rec.get("items_by_round") or {}).get(round_key) or {}).get(policy)
    if not rows:
        return None
    assert_pool_v2_locks(rows, context=f"{p}:{round_key}:{policy}")
    sel_map = {str(r["item_id"]): [int(x) for x in r["selected_pids"]] for r in rows}
    ex_map = {str(r["item_id"]): int(r.get("exact_set_em", 0)) for r in rows}
    return sel_map, ex_map


def _agg_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    out: Dict[str, Any] = {
        "n": len(rows),
        "em_pct": round(100.0 * float(np.mean([int(x["em_hit"]) for x in rows])), 3),
        "f1_pct": round(100.0 * float(np.mean([float(x["f1"]) for x in rows])), 3),
        "mean_prompt_toks": round(float(np.mean([int(x["prompt_toks"]) for x in rows])), 1),
        "mean_k": round(float(np.mean([len(x["selected"]) for x in rows])), 3),
    }
    if "exact_set_em" in rows[0]:
        out["exact_set_em_pct"] = round(100.0 * float(np.mean([int(x["exact_set_em"]) for x in rows])), 3)
        out["joint_exact_set_answer_em_pct"] = round(
            100.0 * float(np.mean([int(int(x["exact_set_em"]) == 1 and int(x["em_hit"]) == 1) for x in rows])),
            3,
        )
    return out


def _score_suite_arm(
    model: Any,
    tok: Any,
    device: torch.device,
    batch_size: int,
    item_records: Sequence[Dict[str, Any]],
    passages_fn,
    sel_map: Dict[str, List[int]],
    ex_map: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    qs = [str(it["question"]) for it in item_records]
    als = [list(it.get("aliases") or [it["answer"]]) for it in item_records]
    ps_list = [passages_fn(it, sel_map[str(it["item_id"])]) for it in item_records]

    arows = evaluate_answerer_on_selections(
        model=model,
        tok=tok,
        model_id=LLAMA31_8B_MODEL_ID,
        questions=qs,
        aliases_list=als,
        selected_passages_list=ps_list,
        device=device,
        batch_size=batch_size,
        max_prompt_len=32768,
        use_memo=True,
        persist_memo=True,
    )
    items_out: List[Dict[str, Any]] = []
    for it, ar in zip(item_records, arows):
        iid = str(it["item_id"])
        row: Dict[str, Any] = {
            "item_id": iid,
            "n_hops": int(it.get("n_hops") or len(it.get("gold_indices") or it.get("gold_bank_indices") or [])),
            "question_type": str((it.get("meta") or {}).get("question_type") or it.get("question_type", "")),
            "selected": sel_map[iid],
            **ar,
        }
        if ex_map is not None and iid in ex_map:
            row["exact_set_em"] = int(ex_map[iid])
            row["joint_hit"] = int(int(ex_map[iid]) == 1 and int(ar["em_hit"]) == 1)
        items_out.append(row)

    summary: Dict[str, Any] = {
        "all": _agg_rows(items_out),
        "elapsed_s": round(time.time() - t0, 2),
    }
    sub2 = [x for x in items_out if x["n_hops"] == 2]
    sub34 = [x for x in items_out if x["n_hops"] >= 3]
    if sub2 and sub34:
        summary["2_hop"] = _agg_rows(sub2)
        summary["3_4_hop"] = _agg_rows(sub34)
    for qt in ("comparison", "bridge_comparison"):
        sq = [x for x in items_out if x["question_type"] == qt]
        if sq:
            summary[qt] = _agg_rows(sq)
    return {"summary": summary, "items": items_out}


def _compute_suite_multiseed_and_cis(
    arms_dict: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute true 3-seed item-means + multi-seed paired 95% CIs across all arms & groups."""
    if not arms_dict:
        return {}, {}
    by_arm_id = {
        ak: {str(r["item_id"]): r for r in (ae.get("items") or [])}
        for ak, ae in arms_dict.items()
        if ae.get("items")
    }
    if not by_arm_id:
        return {}, {}
    ref_ids = list(next(iter(by_arm_id.values())).keys())
    ref_sample = next(iter(by_arm_id.values()))
    ids_34 = [iid for iid in ref_ids if int(ref_sample[iid].get("n_hops", 0)) >= 3]
    has_joint = "joint_hit" in ref_sample[ref_ids[0]]

    group_lookup: Dict[str, List[Dict[str, Dict[str, Any]]]] = {
        ak: [mp] for ak, mp in by_arm_id.items() if all(iid in mp for iid in ref_ids)
    }
    ms_summary: Dict[str, Any] = {}
    for grp_k, members in LLAMA_MULTI_SEED_SPECS.items():
        present = [by_arm_id[m] for m in members if m in by_arm_id and all(iid in by_arm_id[m] for iid in ref_ids)]
        if not present:
            continue
        group_lookup[grp_k] = present
        ent: Dict[str, Any] = {
            "n_seeds": len(present),
            "expected_seeds": len(members),
            "display_tag": f"{grp_k.rsplit('_', 1)[0]} ({len(present)}-seed)",
            "all_em_pct": round(100.0 * float(np.mean([[float(m[iid]["em_hit"]) for iid in ref_ids] for m in present])), 3),
            "mean_prompt_toks": round(float(np.mean([[float(m[iid]["prompt_toks"]) for iid in ref_ids] for m in present])), 1),
            "mean_k": round(float(np.mean([[float(len(m[iid]["selected"])) for iid in ref_ids] for m in present])), 3),
        }
        if ids_34:
            ent["3_4h_em_pct"] = round(
                100.0 * float(np.mean([[float(m[iid]["em_hit"]) for iid in ids_34] for m in present])), 3
            )
        if has_joint and all("joint_hit" in m[ref_ids[0]] for m in present):
            ent["joint_exact_set_answer_em_pct"] = round(
                100.0 * float(np.mean([[float(m[iid]["joint_hit"]) for iid in ref_ids] for m in present])), 3
            )
        ms_summary[grp_k] = ent

    focus_list = [
        "scry_v2_4b_f2_3seed",
        "scry_v2_4b_f1_3seed",
        "scry_v2_4b_top4_3seed",
        "scry_v2_08b_f2_3seed",
        "scry_v2_08b_f1_3seed",
        "scry_v2_08b_top4_3seed",
        "scry_v2_4b_seed42_f2",
        "scry_v2_4b_seed42_top4",
        "scry_v2_08b_seed42_top4",
    ]
    paired_out: Dict[str, Any] = {}
    for focus in focus_list:
        if focus not in group_lookup:
            continue
        f_maps = group_lookup[focus]
        f_em = [[float(m[iid]["em_hit"]) for iid in ref_ids] for m in f_maps]
        f_34 = [[float(m[iid]["em_hit"]) for iid in ids_34] for m in f_maps] if ids_34 else None
        f_j = (
            [[float(m[iid]["joint_hit"]) for iid in ref_ids] for m in f_maps]
            if (has_joint and all("joint_hit" in m[ref_ids[0]] for m in f_maps))
            else None
        )
        f_cis: Dict[str, Any] = {}
        for comp, c_maps in group_lookup.items():
            if comp == focus:
                continue
            c_em = [[float(m[iid]["em_hit"]) for iid in ref_ids] for m in c_maps]
            ent_c: Dict[str, Any] = {
                "all_em": paired_item_mean_ci(c_em, f_em, n_boot=10000, seed=20261211),
            }
            if f_34 is not None:
                c_34 = [[float(m[iid]["em_hit"]) for iid in ids_34] for m in c_maps]
                ent_c["3_4h_em"] = paired_item_mean_ci(c_34, f_34, n_boot=10000, seed=20261211)
            if f_j is not None and all("joint_hit" in m[ref_ids[0]] for m in c_maps):
                c_j = [[float(m[iid]["joint_hit"]) for iid in ref_ids] for m in c_maps]
                ent_c["joint_exact_ans_em"] = paired_item_mean_ci(c_j, f_j, n_boot=10000, seed=20261211)
            f_cis[comp] = ent_c
        paired_out[focus] = f_cis
    return ms_summary, paired_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Non-Qwen Reader Transfer (`meta-llama/Llama-3.1-8B-Instruct`, Full 3-Seed)")
    ap.add_argument("--closure-dir", type=Path, default=Path("results/v2_closure"))
    ap.add_argument("--out-path", type=Path, default=Path("results/v2_closure/llama31_8b_transfer_em.json"))
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--max-items", type=int, default=None)
    args = ap.parse_args()

    closure_root = (Path(_REPO_ROOT) / "results" / "v2_closure").resolve()
    target_out = args.out_path.resolve()
    if args.max_items is not None and (target_out == closure_root or closure_root in target_out.parents):
        raise ValueError(
            f"Refusing to run with --max-items={args.max_items} writing into {target_out} "
            f"(inside {closure_root}). Pass --out-path outside results/v2_closure for --max-items runs."
        )

    cd = args.closure_dir
    out_data: Dict[str, Any] = {}
    if args.skip_existing and args.out_path.is_file():
        out_data = json.loads(args.out_path.read_text(encoding="utf-8"))

    msq_d50 = load_musique_dev_long_pools(target_k=50, split="eval", seed=42)
    vc_d20 = load_2wiki_varcard_dev_pools(seed=42, target_k=20)
    vc_bank = load_2wiki_varcard_dev_open_corpus_bank()
    vc_oc_meta = list(vc_bank["meta"])
    vc_bp: List[str] = vc_bank["bank_passages"]
    if args.max_items is not None:
        msq_d50 = msq_d50[: args.max_items]
        vc_d20 = vc_d20[: args.max_items]
        vc_oc_meta = vc_oc_meta[: args.max_items]
    assert_pool_v2_locks(msq_d50, context="llama_transfer:msq_d50")
    assert_pool_v2_locks(vc_d20, context="llama_transfer:vc_d20")
    assert_pool_v2_locks(vc_oc_meta, context="llama_transfer:vc_oc")

    bm25_top10 = {
        str(it["item_id"]): select_topk_indices(
            score_pool_bm25(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]]),
            k=10,
        )
        for it in msq_d50
    }

    closed_arm_defs: List[Tuple[str, Path, str]] = []
    oc_arm_defs: List[Tuple[str, Path, str]] = []
    for s in (42, 43, 44):
        closed_arm_defs.extend(
            [
                (f"scry_v2_4b_seed{s}_f2", cd / f"scry_v2_4b_seed{s}", "sel_head1b_f2"),
                (f"scry_v2_4b_seed{s}_f1", cd / f"scry_v2_4b_seed{s}", "sel_head1b_f1"),
                (f"scry_v2_4b_seed{s}_top4", cd / f"scry_v2_4b_seed{s}", "sel_head1a_k4"),
                (f"scry_v1_4b_seed{s}_dyn", cd / f"scry_v1_4b_seed{s}", "sel_head1a_dyn"),
                (f"scry_v1_4b_seed{s}_tf1", cd / f"scry_v1_4b_seed{s}", "sel_head1a_tau_f1"),
                (f"scry_v1_4b_seed{s}_top4", cd / f"scry_v1_4b_seed{s}", "sel_head1a_k4"),
                (f"scry_v2_08b_seed{s}_f2", cd / f"scry_v2_08b_seed{s}", "sel_head1b_f2"),
                (f"scry_v2_08b_seed{s}_f1", cd / f"scry_v2_08b_seed{s}", "sel_head1b_f1"),
                (f"scry_v2_08b_seed{s}_top4", cd / f"scry_v2_08b_seed{s}", "sel_head1a_k4"),
                (f"scry_v1_rebal_08b_seed{s}_dyn", cd / f"scry_v1_rebal_08b_seed{s}", "sel_head1a_dyn"),
                (f"scry_v1_rebal_08b_seed{s}_tf1", cd / f"scry_v1_rebal_08b_seed{s}", "sel_head1a_tau_f1"),
                (f"scry_v1_rebal_08b_seed{s}_top4", cd / f"scry_v1_rebal_08b_seed{s}", "sel_head1a_k4"),
                (f"scry_v1_pub_08b_seed{s}_dyn", cd / f"scry_v1_pub_08b_seed{s}", "sel_head1a_dyn"),
                (f"scry_v1_pub_08b_seed{s}_tf1", cd / f"scry_v1_pub_08b_seed{s}", "sel_head1a_tau_f1"),
                (f"scry_v1_pub_08b_seed{s}_top4", cd / f"scry_v1_pub_08b_seed{s}", "sel_head1a_k4"),
            ]
        )
        oc_arm_defs.extend(
            [
                (f"scry_v2_4b_seed{s}_f2", cd / f"scry_v2_4b_seed{s}", "always_head1b_f2"),
                (f"scry_v2_4b_seed{s}_f1", cd / f"scry_v2_4b_seed{s}", "always_head1b_f1"),
                (f"scry_v2_4b_seed{s}_top4", cd / f"scry_v2_4b_seed{s}", "top4"),
                (f"scry_v1_4b_seed{s}_dyn", cd / f"scry_v1_4b_seed{s}", "v1_tau_sel"),
                (f"scry_v1_4b_seed{s}_tf1", cd / f"scry_v1_4b_seed{s}", "v1_tau_f1"),
                (f"scry_v1_4b_seed{s}_top4", cd / f"scry_v1_4b_seed{s}", "top4"),
                (f"scry_v2_08b_seed{s}_f2", cd / f"scry_v2_08b_seed{s}", "always_head1b_f2"),
                (f"scry_v2_08b_seed{s}_f1", cd / f"scry_v2_08b_seed{s}", "always_head1b_f1"),
                (f"scry_v2_08b_seed{s}_top4", cd / f"scry_v2_08b_seed{s}", "top4"),
                (f"scry_v1_rebal_08b_seed{s}_dyn", cd / f"scry_v1_rebal_08b_seed{s}", "v1_tau_sel"),
                (f"scry_v1_rebal_08b_seed{s}_tf1", cd / f"scry_v1_rebal_08b_seed{s}", "v1_tau_f1"),
                (f"scry_v1_rebal_08b_seed{s}_top4", cd / f"scry_v1_rebal_08b_seed{s}", "top4"),
                (f"scry_v1_pub_08b_seed{s}_dyn", cd / f"scry_v1_pub_08b_seed{s}", "v1_tau_sel"),
                (f"scry_v1_pub_08b_seed{s}_tf1", cd / f"scry_v1_pub_08b_seed{s}", "v1_tau_f1"),
                (f"scry_v1_pub_08b_seed{s}_top4", cd / f"scry_v1_pub_08b_seed{s}", "top4"),
            ]
        )
    closed_arm_defs.extend(
        [
            ("jina_v3_5_top4", cd / "jina_v3_5", "sel_head1a_k4"),
            ("jina_v3_5_tau_f1_ext", cd / "jina_v3_5", "sel_tau_f1_ext_2_4"),
            ("qrranker_4b_top4", cd / "qrranker_4b", "sel_head1a_k4"),
            ("qrranker_4b_tau_f1_ext", cd / "qrranker_4b", "sel_tau_f1_ext_2_4"),
        ]
    )
    oc_arm_defs.extend(
        [
            ("jina_v3_5_top4", cd / "jina_v3_5", "top4"),
            ("jina_v3_5_tau_f1_ext", cd / "jina_v3_5", "tau_f1_ext"),
            ("qrranker_4b_top4", cd / "qrranker_4b", "top4"),
            ("qrranker_4b_tau_f1_ext", cd / "qrranker_4b", "tau_f1_ext"),
        ]
    )

    def _covers_items(
        loaded: Optional[Tuple[Dict[str, List[int]], Optional[Dict[str, int]]]],
        items_seq: Sequence[Dict[str, Any]],
        arm_label: str,
        suite_label: str,
    ) -> bool:
        if loaded is None:
            return False
        smap, emap = loaded
        missing_sel = sum(1 for it in items_seq if str(it["item_id"]) not in smap)
        missing_ex = (
            sum(1 for it in items_seq if str(it["item_id"]) not in emap) if emap is not None else 0
        )
        if missing_sel > 0 or missing_ex > 0:
            print(
                f"  [Skip Incomplete | {suite_label} | {arm_label}] "
                f"missing {missing_sel} selection IDs and {missing_ex} exact-set IDs out of {len(items_seq)}",
                flush=True,
            )
            return False
        return True

    msq_specs: List[Tuple[str, Dict[str, List[int]], Optional[Dict[str, int]]]] = [
        ("no_context", {str(it["item_id"]): [] for it in msq_d50}, None),
        ("oracle_gold", {str(it["item_id"]): [int(x) for x in it["gold_indices"]] for it in msq_d50}, None),
        ("stuff_top50", {str(it["item_id"]): list(range(len(it["candidates"]))) for it in msq_d50}, None),
        ("bm25_top10_in_d50", bm25_top10, None),
    ]
    for name, adir, sk in closed_arm_defs:
        loaded = _load_closed_sel_and_exact(adir, "musique_dev_eval_d50.json", sk)
        if _covers_items(loaded, msq_d50, name, "musique_dev_eval_d50"):
            assert loaded is not None
            msq_specs.append((name, loaded[0], loaded[1]))

    vc_closed_specs: List[Tuple[str, Dict[str, List[int]], Optional[Dict[str, int]]]] = [
        ("no_context", {str(it["item_id"]): [] for it in vc_d20}, {str(it["item_id"]): 0 for it in vc_d20}),
        (
            "oracle_gold",
            {str(it["item_id"]): [int(x) for x in it["gold_indices"]] for it in vc_d20},
            {str(it["item_id"]): 1 for it in vc_d20},
        ),
        ("stuff_top20", {str(it["item_id"]): list(range(len(it["candidates"]))) for it in vc_d20}, {str(it["item_id"]): 0 for it in vc_d20}),
    ]
    for name, adir, sk in closed_arm_defs:
        loaded = _load_closed_sel_and_exact(adir, "2wiki_varcard_dev_d20.json", sk)
        if _covers_items(loaded, vc_d20, name, "2wiki_varcard_dev_closed_d20"):
            assert loaded is not None
            vc_closed_specs.append((name, loaded[0], loaded[1]))

    vc_oc_t2_specs: List[Tuple[str, Dict[str, List[int]], Optional[Dict[str, int]]]] = [
        ("no_context", {str(it["item_id"]): [] for it in vc_oc_meta}, {str(it["item_id"]): 0 for it in vc_oc_meta}),
        (
            "oracle_gold",
            {str(it["item_id"]): [int(x) for x in it["gold_bank_indices"]] for it in vc_oc_meta},
            {str(it["item_id"]): 1 for it in vc_oc_meta},
        ),
    ]
    for name, adir, pol in oc_arm_defs:
        loaded = _load_oc_sel_and_exact(adir, pol, round_key="t2")
        if _covers_items(loaded, vc_oc_meta, name, "2wiki_varcard_dev_oc_bge_m3_t2"):
            assert loaded is not None
            vc_oc_t2_specs.append((name, loaded[0], loaded[1]))

    vc_oc_t3_specs: List[Tuple[str, Dict[str, List[int]], Optional[Dict[str, int]]]] = [
        ("no_context", {str(it["item_id"]): [] for it in vc_oc_meta}, {str(it["item_id"]): 0 for it in vc_oc_meta}),
        (
            "oracle_gold",
            {str(it["item_id"]): [int(x) for x in it["gold_bank_indices"]] for it in vc_oc_meta},
            {str(it["item_id"]): 1 for it in vc_oc_meta},
        ),
    ]
    for name, adir, pol in oc_arm_defs:
        loaded = _load_oc_sel_and_exact(adir, pol, round_key="t3")
        if _covers_items(loaded, vc_oc_meta, name, "2wiki_varcard_dev_oc_bge_m3_t3"):
            assert loaded is not None
            vc_oc_t3_specs.append((name, loaded[0], loaded[1]))

    suites_def = [
        (
            "musique_dev_eval_d50",
            msq_d50,
            lambda it, sel: [str(it["candidates"][j]["formatted"]) for j in sel],
            msq_specs,
        ),
        (
            "2wiki_varcard_dev_closed_d20",
            vc_d20,
            lambda it, sel: [str(it["candidates"][j]["formatted"]) for j in sel],
            vc_closed_specs,
        ),
        (
            "2wiki_varcard_dev_oc_bge_m3_t2",
            vc_oc_meta,
            lambda it, sel: [vc_bp[pid] for pid in sel],
            vc_oc_t2_specs,
        ),
        (
            "2wiki_varcard_dev_oc_bge_m3_t3",
            vc_oc_meta,
            lambda it, sel: [vc_bp[pid] for pid in sel],
            vc_oc_t3_specs,
        ),
    ]

    suites_out: Dict[str, Dict[str, Any]] = out_data.get("suites") or {}
    need_gpu = False
    for skey, items_s, _, specs_s in suites_def:
        cur_arms = suites_out.get(skey) or {}
        for aname, _, _ in specs_s:
            if not (args.skip_existing and aname in cur_arms and len(cur_arms[aname].get("items") or []) == len(items_s)):
                need_gpu = True

    model, tok = None, None
    dev = torch.device(args.device)
    if need_gpu:
        print(f"[Llama-3.1-8B Transfer] Loading {LLAMA31_8B_MODEL_ID} on {dev}...", flush=True)
        model, tok = load_frozen_answerer(LLAMA31_8B_MODEL_ID, device=dev, dtype=torch.bfloat16)

    t_all = time.time()
    ms_out: Dict[str, Any] = {}
    paired_cis_out: Dict[str, Any] = {}
    for skey, items_s, pfn, specs_s in suites_def:
        s_arms = suites_out.setdefault(skey, {})
        for aname, smap, emap in specs_s:
            if args.skip_existing and aname in s_arms and len(s_arms[aname].get("items") or []) == len(items_s):
                print(f"  [Skip Existing | {skey} | {aname}]", flush=True)
                continue
            assert model is not None and tok is not None
            entry = _score_suite_arm(
                model=model,
                tok=tok,
                device=dev,
                batch_size=args.batch_size,
                item_records=items_s,
                passages_fn=pfn,
                sel_map=smap,
                ex_map=emap,
            )
            s_arms[aname] = entry
            a_all = entry["summary"]["all"]
            print(
                f"  [Llama-3.1-8B | {skey} | {aname}] EM={a_all['em_pct']:.2f}% "
                f"toks={a_all['mean_prompt_toks']:.1f} k={a_all['mean_k']:.2f} "
                f"({entry['summary']['elapsed_s']:.1f}s)",
                flush=True,
            )
            ms_s, ci_s = _compute_suite_multiseed_and_cis(s_arms)
            ms_out[skey] = ms_s
            paired_cis_out[skey] = ci_s
            _write_json(
                args.out_path,
                {
                    "benchmark": "v2_closure_llama31_8b_transfer_em",
                    "answerer_model_id": LLAMA31_8B_MODEL_ID,
                    "elapsed_s": round(time.time() - t_all, 2),
                    "v2_lock_hygiene": get_v2_lock_hygiene_summary(),
                    "suites": suites_out,
                    "multi_seed_summary": ms_out,
                    "paired_cis": paired_cis_out,
                },
            )
        ms_s, ci_s = _compute_suite_multiseed_and_cis(s_arms)
        ms_out[skey] = ms_s
        paired_cis_out[skey] = ci_s

    _write_json(
        args.out_path,
        {
            "benchmark": "v2_closure_llama31_8b_transfer_em",
            "answerer_model_id": LLAMA31_8B_MODEL_ID,
            "elapsed_s": round(time.time() - t_all, 2),
            "v2_lock_hygiene": get_v2_lock_hygiene_summary(),
            "suites": suites_out,
            "multi_seed_summary": ms_out,
            "paired_cis": paired_cis_out,
        },
    )

    if model is not None:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"[Llama-3.1-8B Transfer Complete] -> {args.out_path}", flush=True)


if __name__ == "__main__":
    main()
