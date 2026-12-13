"""Scry 2 Constant-Budget (`N = 23,938`, `2,993` Steps) Hop-Rebalanced Prefix Schedule Builder.

Holds total dataset size and optimizer steps strictly constant at `N = 23,938` (`2,993` steps at
`grad_accum=8`, `0%` extra compute confound vs Stage-1 `5e8b44537448`):
  1. Hop-Rebalanced Complete-Chain Sampling: replaces `3,615` excess `2`-hop `full` / `drop_1_hop`
     draws with fresh-shuffled (`K=20` constant, hard BM25 non-gold distractor backfill) `3`-hop
     (`+1,800` -> `~3,994` complete `3`-hop) and `4`-hop (`+1,815` -> `~2,420` complete `4`-hop)
     complete chains.
  2. In-Place Causal Prefix-Hop Conversion: converts `3–4`-hop partial-dropout draws in-place into
     Round-1 `{H_1}` and Round-2 `{H_1, H_2}` (and Round-3 `{H_1, H_2, H_3}` on 4-hop) prefix
     states (`K=20` constant, `sufficient = 0`) carrying strictly **frontier-only `bridge_spans`**
     (`H_r -> H_{r+1}` ONLY!).

Enforces `assert_pool_v2_locks`, `assert_constant_pool_size(..., 20)`, `assert_no_id_overlap`,
and `assert_zero_gold_paragraph_overlap` vs `MuSiQue-dev`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scry.data.locks import (
    assert_constant_pool_size,
    assert_no_id_overlap,
    assert_zero_gold_paragraph_overlap,
    extract_gold_paragraph_fingerprints,
)
from scry.data.open_corpus import get_data_cache_dir, norm_title
from scry.data.pools import (
    _build_corpus_and_bm25_from_items,
    _deterministic_rng,
    _finalize_item,
    _norm_para_key,
    _select_backfill_distractors,
    load_musique_pools,
)
from scry.data.schedules import build_stage1_training_schedule
from scry.data.v2_locks import assert_pool_v2_locks


def v2_schedule_digest(items: Sequence[Dict[str, Any]]) -> str:
    """Cryptographic SHA-256 digest of exact V2 `(item_id, dropout_mode, n_hops, gold_indices, sufficient, frontier_hops)`."""
    h = hashlib.sha256()
    for it in items:
        f_hops = [int(sp["hop_idx"]) for sp in (it.get("bridge_spans") or [])]
        rec = (
            f"{it['item_id']}|{it['dropout_mode']}|{it['n_hops']}|"
            f"{it['gold_indices']}|{it['sufficient']}|{f_hops}\n"
        )
        h.update(rec.encode("utf-8"))
    return h.hexdigest()


def apply_frontier_only_bridge_spans(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Filter `bridge_spans` to strictly the causal frontier hop (`H_r -> H_{r+1}` where `H_{r+1}` is the first missing hop).

    On complete (`sufficient == 1`) chains or pools with 0 present gold hops, keeps `bridge_spans`
    unchanged (or empty when `sufficient == 0` with no frontier). On partial chains with present
    gold hops `{h}` where the first missing hop is `m = min(h in 0..n_hops-1 : h not present)`:
      - If `m == 0` (Hop 1 itself is missing), there is no causal frontier in the pool -> `bridge_spans = []`.
      - If `m >= 1` and `(m - 1)` is present, keeps ONLY the span with `hop_idx == m - 1` (`H_{m-1} -> H_m`).
    Works identically for Rungs `A1/A2/A3` (on `5e8b44537448` `drop_1_hop` pools) AND Rung `A4` prefix states!
    """
    out: List[Dict[str, Any]] = []
    for it in items:
        rec = copy.deepcopy(it)
        if int(rec.get("sufficient", 0)) == 0 and int(rec.get("n_hops", 1)) >= 2:
            n_hops = int(rec["n_hops"])
            present_hops = {
                int(c["hop_idx"])
                for c in rec["candidates"]
                if c.get("is_gold") and c.get("hop_idx") is not None
            }
            first_missing = next((h for h in range(n_hops) if h not in present_hops), None)
            if first_missing is None or first_missing == 0:
                rec["bridge_spans"] = []
            else:
                frontier_hop = first_missing - 1
                rec["bridge_spans"] = [
                    sp for sp in (rec.get("bridge_spans") or []) if int(sp.get("hop_idx", -1)) == frontier_hop
                ]
            meta = dict(rec.get("meta") or {})
            meta["frontier_hop_idx"] = (first_missing - 1) if (first_missing is not None and first_missing > 0) else None
            rec["meta"] = meta
        out.append(rec)
    return out


def _convert_item_to_causal_prefix(
    orig_full_item: Dict[str, Any],
    keep_prefix_len: int,
    backfill_bm25: Any,
    backfill_corpus: Sequence[Dict[str, str]],
    forbidden_texts: set[str],
    rng: random.Random,
    target_k: int = 20,
    suffix_tag: str = "",
) -> Dict[str, Any]:
    """Convert a complete `3-4`-hop item into a constant-`K=20` causal prefix state `{H_1..H_r}` (`r = keep_prefix_len`)."""
    n_hops = int(orig_full_item["n_hops"])
    assert 1 <= keep_prefix_len < n_hops
    meta = dict(orig_full_item.get("meta") or {})
    raw_hbi = meta.get("_hop_bridge_info") or []
    hop_bridge_info = [(int(h), str(a), str(nt)) for h, a, nt in raw_hbi]

    kept_cands: List[Dict[str, Any]] = []
    existing_keys = set()
    gold_titles = set()
    dropped_hops: List[int] = []
    for c in orig_full_item["candidates"]:
        t, txt = str(c["title"]), str(c["text"])
        if c.get("is_gold"):
            gold_titles.add(norm_title(t))
            h_idx = int(c["hop_idx"]) if c.get("hop_idx") is not None else -1
            if 0 <= h_idx < keep_prefix_len:
                kept_cands.append(copy.deepcopy(c))
                existing_keys.add(_norm_para_key(t, txt))
            else:
                dropped_hops.append(h_idx)
        else:
            kept_cands.append(copy.deepcopy(c))
            existing_keys.add(_norm_para_key(t, txt))

    need = target_k - len(kept_cands)
    if need > 0:
        extra = _select_backfill_distractors(
            question=str(orig_full_item["question"]),
            need=need,
            existing_keys=existing_keys,
            forbidden_titles=gold_titles,
            forbidden_texts=forbidden_texts,
            bm25=backfill_bm25,
            corpus=backfill_corpus,
            rng=rng,
        )
        kept_cands.extend(extra)

    kept_cands = kept_cands[:target_k]
    rng.shuffle(kept_cands)

    # Frontier-only bridge info: ONLY hop `keep_prefix_len - 1` (H_r -> H_{r+1})!
    frontier_hop = keep_prefix_len - 1
    frontier_hbi = [tup for tup in hop_bridge_info if tup[0] == frontier_hop]

    meta["dropped_hops"] = sorted(dropped_hops)
    meta["prefix_hop_len"] = int(keep_prefix_len)
    meta["frontier_hop_idx"] = int(frontier_hop)
    iid = str(orig_full_item["item_id"]) + (suffix_tag if suffix_tag else "")

    return _finalize_item(
        item_id=iid,
        dataset=str(orig_full_item["dataset"]),
        question=str(orig_full_item["question"]),
        answer=str(orig_full_item["answer"]),
        aliases=list(orig_full_item.get("aliases") or []),
        n_hops=n_hops,
        candidates=kept_cands,
        hop_bridge_info=frontier_hbi,
        dropout_mode=f"prefix_h{keep_prefix_len}",
        meta=meta,
    )


def _fresh_shuffled_full_copy(
    orig_full_item: Dict[str, Any],
    rng: random.Random,
    copy_idx: int,
    target_k: int = 20,
) -> Dict[str, Any]:
    """Create a fresh-shuffled constant-`K=20` complete-chain copy of a `3`-hop or `4`-hop item."""
    meta = dict(orig_full_item.get("meta") or {})
    raw_hbi = meta.get("_hop_bridge_info") or []
    hop_bridge_info = [(int(h), str(a), str(nt)) for h, a, nt in raw_hbi]
    cands = [copy.deepcopy(c) for c in orig_full_item["candidates"][:target_k]]
    rng.shuffle(cands)
    meta["rebalanced_full_chain"] = True
    meta["source_item_id"] = str(orig_full_item["item_id"])
    return _finalize_item(
        item_id=f"{orig_full_item['item_id']}__v2rebal{copy_idx}",
        dataset=str(orig_full_item["dataset"]),
        question=str(orig_full_item["question"]),
        answer=str(orig_full_item["answer"]),
        aliases=list(orig_full_item.get("aliases") or []),
        n_hops=int(orig_full_item["n_hops"]),
        candidates=cands,
        hop_bridge_info=hop_bridge_info,
        dropout_mode="full",
        meta=meta,
    )


def build_rebalanced_prefix_schedule(
    seed: int = 42,
    n_add_3hop: int = 1800,
    n_add_4hop: int = 1815,
    target_k: int = 20,
    cache_dir: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build or load the constant-budget (`N = 23,938`, `2,993` steps) hop-rebalanced prefix schedule for `seed`.

    Returns `(items, meta_summary)` where `meta_summary["v2_schedule_sha256"]` pins the exact schedule.
    """
    cdir = Path(cache_dir) if cache_dir else get_data_cache_dir("schedules")
    cpath = cdir / f"v2_rebal_schedule_3h{n_add_3hop}_4h{n_add_4hop}_k{target_k}_seed{seed}.json"
    spath = cdir / f"v2_rebal_schedule_3h{n_add_3hop}_4h{n_add_4hop}_k{target_k}_seed{seed}_meta.json"

    msq_dev = load_musique_pools(split="validation", seed=42, target_k=target_k)
    if cpath.exists() and spath.exists():
        items = json.loads(cpath.read_text(encoding="utf-8"))
        meta_sum = json.loads(spath.read_text(encoding="utf-8"))
        assert_pool_v2_locks(items, context=f"v2_rebal_schedule_cached:seed{seed}")
        assert_constant_pool_size(items, expected_k=target_k, context=f"v2_rebal_schedule_cached:seed{seed}")
        assert len(items) == 23938, f"Expected constant N=23,938, got {len(items)}"
        return items, meta_sum

    base_sched = build_stage1_training_schedule(seed=seed, mix_hotpot_20k=False, target_k=target_k)
    assert len(base_sched) == 23938, f"Expected 23,938 Stage-1 items, got {len(base_sched)}"

    msq_train_full = load_musique_pools(split="train", seed=42, target_k=target_k)
    full_by_id = {str(it["item_id"]): it for it in msq_train_full}
    pool_3hop = [it for it in msq_train_full if int(it["n_hops"]) == 3]
    pool_4hop = [it for it in msq_train_full if int(it["n_hops"]) == 4]

    _, dev_gold_texts = extract_gold_paragraph_fingerprints(msq_dev)
    msq_corpus, msq_bm25 = _build_corpus_and_bm25_from_items(msq_train_full, only_distractors=True)

    rng = random.Random(int(seed) * 31337 + 2026)

    # 1. Identify `3,615` excess 2-hop `full` / `drop_1_hop` indices in base_sched to replace (keeping 1-hop & drop_all untouched)
    n_replace = int(n_add_3hop) + int(n_add_4hop)
    cand_2hop_idxs = [
        i
        for i, it in enumerate(base_sched)
        if str(it["dataset"]) == "musique_train"
        and int(it["n_hops"]) == 2
        and str(it["dropout_mode"]) in ("full", "drop_1_hop")
    ]
    if len(cand_2hop_idxs) < n_replace:
        raise RuntimeError(f"Need {n_replace} replaceable 2-hop items, found only {len(cand_2hop_idxs)}")
    rng.shuffle(cand_2hop_idxs)
    replace_for_3h = set(cand_2hop_idxs[:n_add_3hop])
    replace_for_4h = set(cand_2hop_idxs[n_add_3hop:n_replace])

    # Pre-sample fresh 3-hop & 4-hop full chains (balanced wrap-around across all train items of each hop)
    order_3h = list(range(len(pool_3hop)))
    order_4h = list(range(len(pool_4hop)))
    rng.shuffle(order_3h)
    rng.shuffle(order_4h)

    ptr_3h = 0
    ptr_4h = 0
    prefix_3h_counter = 0
    prefix_4h_counter = 0
    out_items: List[Dict[str, Any]] = []

    for idx, it in enumerate(base_sched):
        if idx in replace_for_3h:
            src = pool_3hop[order_3h[ptr_3h % len(order_3h)]]
            ptr_3h += 1
            out_items.append(
                _fresh_shuffled_full_copy(
                    src,
                    rng=_deterministic_rng(seed, f"a4_3h_{idx}_{ptr_3h}"),
                    copy_idx=ptr_3h,
                    target_k=target_k,
                )
            )
            continue

        if idx in replace_for_4h:
            src = pool_4hop[order_4h[ptr_4h % len(order_4h)]]
            ptr_4h += 1
            out_items.append(
                _fresh_shuffled_full_copy(
                    src,
                    rng=_deterministic_rng(seed, f"a4_4h_{idx}_{ptr_4h}"),
                    copy_idx=ptr_4h,
                    target_k=target_k,
                )
            )
            continue

        # 2. In-place causal prefix-hop conversion for 3-4-hop partial-dropout (`drop_1_hop`) draws!
        if (
            str(it["dataset"]) == "musique_train"
            and int(it["n_hops"]) in (3, 4)
            and str(it["dropout_mode"]) == "drop_1_hop"
            and str(it["item_id"]) in full_by_id
        ):
            src = full_by_id[str(it["item_id"])]
            if int(it["n_hops"]) == 3:
                prefix_len = 1 if (prefix_3h_counter % 2 == 0) else 2
                prefix_3h_counter += 1
            else:
                prefix_len = (prefix_4h_counter % 3) + 1  # {1, 2, 3}
                prefix_4h_counter += 1
            out_items.append(
                _convert_item_to_causal_prefix(
                    orig_full_item=src,
                    keep_prefix_len=prefix_len,
                    backfill_bm25=msq_bm25,
                    backfill_corpus=msq_corpus,
                    forbidden_texts=dev_gold_texts,
                    # Keep exact legacy RNG salt ("a4_pref_") so schedule SHA-256 stays bit-identical
                    # to the published multi-seed digests (b69dfa20edf3 / b51276bc2e5d / 457a79e3cfbc).
                    rng=_deterministic_rng(seed, f"a4_pref_{it['item_id']}_{prefix_len}"),
                    target_k=target_k,
                )
            )
            continue

        out_items.append(copy.deepcopy(it))

    # Enforce frontier-only bridge_spans across all remaining partial items (e.g. 2-hop drop_1_hop)
    out_items = apply_frontier_only_bridge_spans(out_items)

    # Hard verification invariants
    assert len(out_items) == 23938, f"Constant-budget invariant violated: {len(out_items)} != 23938"
    assert_pool_v2_locks(out_items, context=f"v2_rebal_schedule_seed{seed}")
    assert_constant_pool_size(out_items, expected_k=target_k, context=f"v2_rebal_schedule_seed{seed}")
    assert_no_id_overlap(
        [str(it["item_id"]).split("__v2rebal")[0] for it in out_items],
        [str(it["item_id"]) for it in msq_dev],
        label_a=f"v2_rebal_train_seed{seed}",
        label_b="musique_dev",
    )
    assert_zero_gold_paragraph_overlap(out_items, msq_dev, context=f"v2_rebal_seed{seed}_vs_musique_dev")

    full_by_hop = Counter(int(it["n_hops"]) for it in out_items if int(it["sufficient"]) == 1)
    meta_sum = {
        "schedule": "v2_rebal_constant_budget_hop_rebalanced_prefix_hop",
        "seed": int(seed),
        "n_total": len(out_items),
        "expected_opt_steps_ga8": (len(out_items) + 7) // 8,
        "v2_schedule_sha256": v2_schedule_digest(out_items),
        "n_added_3hop_full": int(n_add_3hop),
        "n_added_4hop_full": int(n_add_4hop),
        "by_dataset": dict(Counter(str(it["dataset"]) for it in out_items)),
        "by_dropout_mode": dict(Counter(str(it["dropout_mode"]) for it in out_items)),
        "by_sufficient": dict(Counter(int(it["sufficient"]) for it in out_items)),
        "complete_chains_by_n_hops": {str(k): int(v) for k, v in sorted(full_by_hop.items())},
        "prefix_3h_converted": int(prefix_3h_counter),
        "prefix_4h_converted": int(prefix_4h_counter),
    }

    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(out_items), encoding="utf-8")
    spath.write_text(json.dumps(meta_sum, indent=2) + "\n", encoding="utf-8")
    return out_items, meta_sum
