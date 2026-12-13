#!/usr/bin/env python3
"""Build & cache Dense BAAI/bge-m3 open-corpus passage embeddings & top-50 first-stage caches.

Covers all three non-sealed open-corpus banks (checking assert_v2_locks with no sealed holdout access):
  1. 2wiki_dev (398.4K passages, 2Wiki[500:1500], reused if already cached)
  2. 2wiki_varcard_dev (397.1K passages, N=1,000: 500 comparison + 500 bridge_comparison)
  3. musique_dev (102.0K passages, N=2,417: 1,208 tune + 1,209 eval)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from scry.config import to_portable_path
from scry.data.open_corpus import (
    DenseBGEM3Index,
    build_or_load_2wiki_dev_bm25_top50,
    build_or_load_2wiki_varcard_dev_bm25_top50,
    build_or_load_musique_bm25_top50,
    get_2wiki_dev_slice,
    get_v2_bge_bank_paths,
    load_2wiki_dev_open_corpus_bank,
    load_2wiki_varcard_dev_open_corpus_bank,
    load_musique_open_corpus_bank,
    save_first_stage_cache,
)
from scry.data.v2_locks import assert_v2_locks, get_v2_lock_hygiene_summary


def _encode_bank_fp16(
    enc: Any,
    passages: Sequence[str],
    out_npy: Path,
    batch_size: int = 512,
    max_length: int = 256,
    force: bool = False,
    label: str = "bank",
) -> Path:
    if out_npy.exists() and not force:
        arr = np.load(out_npy, mmap_mode="r")
        if arr.shape[0] == len(passages) and arr.shape[1] == 1024:
            print(f"[BGE-M3 {label}] Reusing existing embeddings {out_npy} shape={arr.shape}", flush=True)
            return out_npy

    t0 = time.time()
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    n = len(passages)
    tmp_path = out_npy.with_suffix(".tmp.npy")
    mmap = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float16, shape=(n, 1024))
    for st in range(0, n, batch_size):
        ed = min(n, st + batch_size)
        vecs = enc.encode_texts(list(passages[st:ed]), batch_size=batch_size, max_length=max_length)
        mmap[st:ed] = vecs.astype(np.float16)
        if (ed % (batch_size * 40) == 0) or ed == n:
            dt = time.time() - t0
            print(
                f"  [BGE-M3 {label}] {ed:,}/{n:,} ({100.0 * ed / n:.1f}%) in {dt:.1f}s ({ed / max(dt, 1e-3):.0f} p/s)",
                flush=True,
            )
    mmap.flush()
    del mmap
    tmp_path.replace(out_npy)
    print(f"[BGE-M3 {label}] Saved {out_npy} ({n:,} x 1024 fp16) in {time.time() - t0:.1f}s", flush=True)
    return out_npy


def _build_top50(
    enc: Any,
    emb_npy: Path,
    meta: Sequence[Dict[str, Any]],
    out_json: Path,
    device: str,
    dataset_label: str,
    batch_size: int = 256,
    max_length: int = 256,
    force: bool = False,
) -> Dict[str, Any]:
    item_ids = [str(m["item_id"]) for m in meta]
    assert_v2_locks(item_ids, context=f"build_bge_top50:{dataset_label}")
    expected_bs = int(np.load(emb_npy, mmap_mode="r").shape[0])
    if out_json.exists() and not force:
        rec = json.loads(out_json.read_text(encoding="utf-8"))
        assert_v2_locks(rec.get("item_ids") or [], context=f"build_bge_top50_cached:{dataset_label}")
        cached_bs = int(rec.get("bank_size", (rec.get("extra") or {}).get("bank_size", -1)))
        if list(rec.get("item_ids") or []) == item_ids and cached_bs == expected_bs:
            print(
                f"[BGE-M3 {dataset_label}] Reusing cached top-50 {out_json} "
                f"(top20={rec['ceiling_top20_pct']:.2f}%, top50={rec['ceiling_top50_pct']:.2f}%)",
                flush=True,
            )
            return rec

    t0 = time.time()
    qs = [str(m["question"]) for m in meta]
    q_vecs = enc.encode_texts(qs, batch_size=batch_size, max_length=max_length)
    idx = DenseBGEM3Index(embeddings_path=emb_npy, device=device)
    top50_ids, _ = idx.search_vectors_topk(q_vecs, k=50)
    del idx
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    extra: Dict[str, Any] = {"bank_size": int(np.load(emb_npy, mmap_mode="r").shape[0]), "dataset": dataset_label}
    if dataset_label == "2wiki_varcard_dev":
        by_type: Dict[str, Dict[str, Any]] = {}
        for qt in ("comparison", "bridge_comparison"):
            c20, c50 = [], []
            for m, row in zip(meta, top50_ids):
                if m.get("question_type") != qt:
                    continue
                g = [int(x) for x in m["gold_bank_indices"]]
                s20, s50 = set(row[:20]), set(row[:50])
                c20.append(int(all(x in s20 for x in g)))
                c50.append(int(all(x in s50 for x in g)))
            by_type[qt] = {
                "n": len(c20),
                "ceiling_top20_pct": round(100.0 * float(np.mean(c20)), 3) if c20 else 0.0,
                "ceiling_top50_pct": round(100.0 * float(np.mean(c50)), 3) if c50 else 0.0,
            }
        extra["by_question_type"] = by_type
    elif dataset_label == "musique_dev":
        by_split: Dict[str, Dict[str, Any]] = {}
        for sp in ("musique_dev_tune", "musique_dev_eval"):
            c20, c50, c20_34, c50_34 = [], [], [], []
            for m, row in zip(meta, top50_ids):
                if m.get("v2_split") != sp:
                    continue
                g = [int(x) for x in m["gold_bank_indices"]]
                s20, s50 = set(row[:20]), set(row[:50])
                h20 = int(all(x in s20 for x in g))
                h50 = int(all(x in s50 for x in g))
                c20.append(h20)
                c50.append(h50)
                if int(m.get("n_hops", 2)) >= 3:
                    c20_34.append(h20)
                    c50_34.append(h50)
            by_split[sp] = {
                "n": len(c20),
                "ceiling_top20_pct": round(100.0 * float(np.mean(c20)), 3) if c20 else 0.0,
                "ceiling_top50_pct": round(100.0 * float(np.mean(c50)), 3) if c50 else 0.0,
                "ceiling_34h_top20_pct": round(100.0 * float(np.mean(c20_34)), 3) if c20_34 else 0.0,
                "ceiling_34h_top50_pct": round(100.0 * float(np.mean(c50_34)), 3) if c50_34 else 0.0,
            }
        extra["by_split"] = by_split

    save_first_stage_cache(out_json, meta=meta, top50_ids=top50_ids, retriever_name="bge_m3", extra=extra)
    rec = json.loads(out_json.read_text(encoding="utf-8"))
    print(
        f"[BGE-M3 {dataset_label}] top20={rec['ceiling_top20_pct']:.2f}% | "
        f"top50={rec['ceiling_top50_pct']:.2f}% in {time.time() - t0:.1f}s -> {out_json}",
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Dense BGE-M3 Open-Corpus Banks & First-Stage Top-50 Caches")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument(
        "--banks",
        nargs="+",
        default=["2wiki_dev", "2wiki_varcard_dev", "musique_dev"],
        choices=["2wiki_dev", "2wiki_varcard_dev", "musique_dev"],
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary-out", type=Path, default=Path("results/v2_closure/bge_m3_banks_summary.json"))
    args = ap.parse_args()

    from scry.eval.baselines import BGEM3PoolPredictor

    t_all = time.time()
    enc = BGEM3PoolPredictor(device=args.device, dtype=torch.bfloat16, max_length=args.max_length)
    summary: Dict[str, Any] = {"device": args.device, "banks": {}}

    for bname in args.banks:
        emb_npy, top50_json = get_v2_bge_bank_paths(bname)
        if bname == "2wiki_dev":
            pkg = load_2wiki_dev_open_corpus_bank()
            meta = get_2wiki_dev_slice(pkg, start=500, end=1500)
            build_or_load_2wiki_dev_bm25_top50(pkg=pkg, force=args.force)
        elif bname == "2wiki_varcard_dev":
            pkg = load_2wiki_varcard_dev_open_corpus_bank()
            meta = list(pkg["meta"])
            build_or_load_2wiki_varcard_dev_bm25_top50(pkg=pkg, force=args.force)
        elif bname == "musique_dev":
            pkg = load_musique_open_corpus_bank()
            meta = list(pkg["meta"])
            build_or_load_musique_bm25_top50(pkg=pkg, force=args.force)
        else:
            raise ValueError(bname)

        bp = pkg["bank_passages"]
        _encode_bank_fp16(
            enc,
            bp,
            emb_npy,
            batch_size=args.batch_size,
            max_length=args.max_length,
            force=args.force,
            label=bname,
        )
        rec = _build_top50(
            enc,
            emb_npy,
            meta,
            top50_json,
            device=args.device,
            dataset_label=bname,
            batch_size=min(args.batch_size, 256),
            max_length=args.max_length,
            force=args.force,
        )
        summary["banks"][bname] = {
            "bank_size": len(bp),
            "n_items": len(meta),
            "embeddings_path": to_portable_path(emb_npy, root=_REPO_ROOT),
            "top50_path": to_portable_path(top50_json, root=_REPO_ROOT),
            "ceiling_top20_pct": rec["ceiling_top20_pct"],
            "ceiling_top50_pct": rec["ceiling_top50_pct"],
            "extra": rec.get("extra", {}),
        }

    summary["elapsed_s"] = round(time.time() - t_all, 2)
    summary["v2_lock_hygiene"] = get_v2_lock_hygiene_summary()
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[BGE-M3 Banks Complete] -> {args.summary_out} ({summary['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
