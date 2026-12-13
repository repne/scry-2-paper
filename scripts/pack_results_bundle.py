#!/usr/bin/env python3
"""Pack raw GPU evaluation outputs under results/ into columnar artifacts/v2_results/*.json.gz bundles.

Uses `pack_columnar_items` and `generate_sha256_manifest` from `scry.artifacts` so newly
reproduced GPU runs under `results/v2_closure/` and `results/v2_unseal/` feed directly into
`reproduce.py --cpu`, `paper/generate_tables.py`, and `paper/generate_figures.py`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scry.artifacts import generate_sha256_manifest, pack_columnar_items
from scry.config import get_ckpt_dir, sha256_file
from scry.data.locks import sha256_id_list


def _write_gzip_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw_f, mtime=0) as f:
            f.write(raw)


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _register_shared_ids(
    shared: Dict[str, List[str]],
    split_key: str,
    items: Sequence[Dict[str, Any]],
) -> Optional[str]:
    if not items or "item_id" not in items[0]:
        return None
    ids = [str(it["item_id"]) for it in items]
    if split_key not in shared:
        shared[split_key] = ids
    return split_key if shared[split_key] == ids else None


def _pack_closed_doc(
    doc: Dict[str, Any],
    shared: Dict[str, List[str]],
    split_key: str,
) -> Dict[str, Any]:
    items = list(doc.get("items") or [])
    ref_k = _register_shared_ids(shared, split_key, items)
    out = {k: v for k, v in doc.items() if k != "items"}
    out["items"] = pack_columnar_items(items, shared_item_ids=shared, id_ref_key=ref_k)
    return out


def pack_closed_pool_bundles(closure_dir: Path, out_v2_dir: Path) -> Dict[str, int]:
    """Pack closed_pool_d20.json.gz and closed_pool_d50.json.gz from results/v2_closure/<arm>/."""
    counts: Dict[str, int] = {}
    for bundle_name, stems in (
        ("closed_pool_d20", ("musique_dev_eval_d20", "2wiki_dev_d20", "2wiki_varcard_dev_d20")),
        ("closed_pool_d50", ("musique_dev_eval_d50", "musique_dev_eval_d50_panel200")),
    ):
        shared: Dict[str, List[str]] = {}
        files: Dict[str, Any] = {}
        if closure_dir.is_dir():
            for arm_dir in sorted(p for p in closure_dir.iterdir() if p.is_dir()):
                for stem in stems:
                    doc = _load_json(arm_dir / f"{stem}.json")
                    if doc is None:
                        continue
                    files[f"{arm_dir.name}/{stem}"] = _pack_closed_doc(doc, shared, stem)
        if files:
            _write_gzip_json(
                out_v2_dir / f"{bundle_name}.json.gz",
                {"shared_item_ids": shared, "files": files, "meta": {}},
            )
        counts[bundle_name] = len(files)
    return counts


def pack_ablation_08b_bundle(closure_dir: Path, out_v2_dir: Path) -> int:
    """Pack ablation_08b.json.gz from single-factor 0.8B ablation directories."""
    shared: Dict[str, List[str]] = {}
    files: Dict[str, Any] = {}
    ablation_map = (
        ("cand_bi_only_seed42", ("cand_bi_only_seed42", "ablation_cand_bi_only_seed42")),
        ("set_head_only_seed42", ("set_head_only_seed42", "ablation_set_head_only_seed42")),
        (
            "cand_bi_set_head_base_sched_seed42",
            ("cand_bi_set_head_base_sched_seed42", "ablation_cand_bi_set_head_base_sched_seed42"),
        ),
        ("full_v2_rebal_seed42", ("full_v2_rebal_seed42", "scry_v2_08b_seed42")),
    )
    for out_slug, cand_dirs in ablation_map:
        adir = next((closure_dir / d for d in cand_dirs if (closure_dir / d).is_dir()), None)
        if adir is None:
            continue
        for out_split, fname_cands in (
            ("musique_dev_tune", ("musique_dev_tune_d20.json", "musique_dev_tune.json")),
            ("2wiki_varcard_dev", ("2wiki_varcard_dev_d20.json", "2wiki_varcard_dev.json")),
        ):
            doc = next((_load_json(adir / fn) for fn in fname_cands if (adir / fn).is_file()), None)
            if doc is not None:
                files[f"{out_slug}/{out_split}"] = _pack_closed_doc(doc, shared, out_split)

    if files:
        _write_gzip_json(
            out_v2_dir / "ablation_08b.json.gz",
            {"shared_item_ids": shared, "files": files, "meta": {}},
        )
    return len(files)


def pack_open_corpus_bundle(closure_dir: Path, out_v2_dir: Path) -> int:
    """Pack open_corpus.json.gz from oc_*.json, ans_4b_*.json, and varcard_4b_reader_bounds.json."""
    shared: Dict[str, List[str]] = {}
    files: Dict[str, Any] = {}
    oc_files_audited = 0
    all_max_le_20 = True

    if closure_dir.is_dir():
        for arm_dir in sorted(p for p in closure_dir.iterdir() if p.is_dir()):
            for jp in sorted(arm_dir.glob("oc_*.json")):
                doc = _load_json(jp)
                if doc is None:
                    continue
                split_k = (
                    "2wiki_varcard_dev"
                    if "varcard" in jp.stem
                    else ("musique_dev_eval" if "musique" in jp.stem else "2wiki_dev")
                )
                packed_ibr: Dict[str, Dict[str, Any]] = {}
                max_pool = 0
                for rnd, pol_map in (doc.get("items_by_round") or {}).items():
                    packed_ibr[rnd] = {}
                    for pol, rows in (pol_map or {}).items():
                        row_list = list(rows or [])
                        for r in row_list:
                            pl = int(r.get("pool_len", len(r.get("pool_pids") or [])))
                            if pl > max_pool:
                                max_pool = pl
                        ref_k = _register_shared_ids(shared, split_k, row_list)
                        packed_ibr[rnd][pol] = pack_columnar_items(row_list, shared_item_ids=shared, id_ref_key=ref_k)
                oc_files_audited += 1
                if max_pool > 20:
                    all_max_le_20 = False
                out_doc = {k: v for k, v in doc.items() if k != "items_by_round"}
                out_doc["max_pool_len_verified"] = max_pool
                out_doc["items_by_round"] = packed_ibr
                files[f"{arm_dir.name}/{jp.stem}"] = out_doc

            for jp in sorted(arm_dir.glob("ans_4b_*.json")):
                doc = _load_json(jp)
                if doc is None:
                    continue
                files[f"{arm_dir.name}/{jp.stem}"] = _pack_closed_doc(doc, shared, "2wiki_varcard_dev")

    meta: Dict[str, Any] = {
        "accounting_audit_summary": {
            "n_files_audited": oc_files_audited,
            "all_max_pool_len_eq_20": bool(all_max_le_20 and oc_files_audited > 0),
        }
    }
    bounds_doc = _load_json(closure_dir / "varcard_4b_reader_bounds.json")
    if bounds_doc is not None:
        meta["varcard_4b_reader_bounds"] = bounds_doc
    banks_doc = _load_json(closure_dir / "bge_m3_banks_summary.json")
    if banks_doc is not None:
        meta["bge_m3_banks_summary"] = banks_doc

    if files:
        _write_gzip_json(
            out_v2_dir / "open_corpus.json.gz",
            {"shared_item_ids": shared, "files": files, "meta": meta},
        )
    return len(files)


def pack_reader_transfer_bundle(closure_dir: Path, out_v2_dir: Path) -> int:
    """Pack reader_transfer.json.gz from Qwen4-35B-A3B and Llama-3.1-8B transfer JSONs."""
    shared: Dict[str, List[str]] = {}
    files: Dict[str, Any] = {}

    q35 = _load_json(closure_dir / "qwen4_35b_eval_d50_em.json")
    if q35 is not None:
        for arm_name, entry in (q35.get("arms") or {}).items():
            files[f"qwen4_35b_a3b/musique_dev_eval_d50/{arm_name}"] = _pack_closed_doc(
                entry, shared, "musique_dev_eval"
            )
        for arm_name, entry in (q35.get("panel200_arms") or {}).items():
            files[f"qwen4_35b_a3b/panel200/{arm_name}"] = _pack_closed_doc(entry, shared, "panel200")

    ll = _load_json(closure_dir / "llama31_8b_transfer_em.json")
    if ll is None:
        ll = _load_json(closure_dir / "llama31_8b_transfer_summary.json")
    if ll is not None:
        suites = ll.get("suites") or ll.get("benchmarks") or ll.get("splits") or {}
        for split_k, block in suites.items():
            if not isinstance(block, dict):
                continue
            # eval_llama_transfer.py writes suites[split_k][arm_name] = {"summary": ..., "items": ...}
            arms_map = block.get("arms") if isinstance(block.get("arms"), dict) else block
            id_split_k = (
                "musique_dev_eval"
                if "musique" in split_k
                else ("2wiki_varcard_dev" if "varcard" in split_k else split_k)
            )
            for arm_name, entry in arms_map.items():
                if isinstance(entry, dict) and "items" in entry:
                    files[f"llama31_8b/{split_k}/{arm_name}"] = _pack_closed_doc(entry, shared, id_split_k)

    if files:
        _write_gzip_json(
            out_v2_dir / "reader_transfer.json.gz",
            {"shared_item_ids": shared, "files": files, "meta": {}},
        )
    return len(files)


def pack_systems_probes_bundle(
    closure_dir: Path,
    out_v2_dir: Path,
    quant_report_path: Optional[Path] = None,
) -> int:
    """Pack systems_probes.json.gz from solo latencies, 35B E2E latency, 4B layer probe, and W4/W8 parity."""
    files: Dict[str, Any] = {}

    solo_lat: Dict[str, Any] = {}
    if closure_dir.is_dir():
        for arm_dir in sorted(p for p in closure_dir.iterdir() if p.is_dir()):
            ldoc = _load_json(arm_dir / "latency_closure_solo.json")
            if ldoc is not None:
                solo_lat[arm_dir.name] = ldoc
    if solo_lat:
        files["solo_controller_latencies"] = solo_lat

    e2e = _load_json(closure_dir / "qwen4_35b_e2e_latency_d50_d100.json")
    if e2e is not None:
        files["qwen4_35b_e2e_latency_d50_d100"] = e2e

    lp = _load_json(closure_dir / "v2_4b_layer_probe.json")
    if lp is not None:
        files["v2_4b_layer_probe"] = lp

    qp_candidates = [quant_report_path] if quant_report_path is not None else []
    qp_candidates.extend(
        [
            closure_dir / "quant_parity_report.json",
            get_ckpt_dir("scry_v2_4b_w4w8_compact/quant_parity_report.json"),
        ]
    )
    for qp_p in qp_candidates:
        if qp_p is not None and qp_p.is_file():
            files["v2_4b_w4w8_quant_parity"] = json.loads(qp_p.read_text(encoding="utf-8"))
            break

    oc_t = _load_json(closure_dir / "open_corpus_e2e_timing.json")
    if oc_t is not None:
        files["open_corpus_e2e_timing"] = oc_t

    if files:
        _write_gzip_json(
            out_v2_dir / "systems_probes.json.gz",
            {"shared_item_ids": {}, "files": files, "meta": {}},
        )
    return len(files)


def pack_sealed_varcard_bundle(
    unseal_dir: Path,
    out_v2_dir: Path,
    receipt_path: Optional[Path] = None,
) -> int:
    """Pack sealed_varcard.json.gz from one-shot results/v2_unseal/ outputs."""
    if not unseal_dir.is_dir():
        return 0
    shared: Dict[str, List[str]] = {}
    files: Dict[str, Any] = {}
    n_closed = 0
    n_oc = 0
    arm_names = set()

    for arm_dir in sorted(p for p in unseal_dir.iterdir() if p.is_dir()):
        cdoc = _load_json(arm_dir / "sealed_v2_2wiki_varcard_d20.json")
        if cdoc is not None:
            files[f"{arm_dir.name}/sealed_v2_2wiki_varcard_d20"] = _pack_closed_doc(
                cdoc, shared, "sealed_v2_2wiki_varcard"
            )
            n_closed += 1
            arm_names.add(arm_dir.name)
        for jp in sorted(arm_dir.glob("oc_sealed_varcard_*.json")):
            doc = _load_json(jp)
            if doc is None:
                continue
            packed_ibr: Dict[str, Dict[str, Any]] = {}
            max_pool = 0
            for rnd, pol_map in (doc.get("items_by_round") or {}).items():
                packed_ibr[rnd] = {}
                for pol, rows in (pol_map or {}).items():
                    row_list = list(rows or [])
                    for r in row_list:
                        pl = int(r.get("pool_len", len(r.get("pool_pids") or [])))
                        if pl > max_pool:
                            max_pool = pl
                    ref_k = _register_shared_ids(shared, "sealed_v2_2wiki_varcard", row_list)
                    packed_ibr[rnd][pol] = pack_columnar_items(row_list, shared_item_ids=shared, id_ref_key=ref_k)
            out_doc = {k: v for k, v in doc.items() if k != "items_by_round"}
            out_doc["max_pool_len_verified"] = max_pool
            out_doc["items_by_round"] = packed_ibr
            files[f"{arm_dir.name}/{jp.stem}"] = out_doc
            n_oc += 1
            arm_names.add(arm_dir.name)

    if not files:
        return 0
    sealed_ids = shared.get("sealed_v2_2wiki_varcard") or []
    rec_p = (
        receipt_path
        if (receipt_path is not None and receipt_path.is_file())
        else (unseal_dir / "v2_unseal_receipt.json")
    )
    rec = _load_json(rec_p) or {}
    meta = {
        "split": "sealed_v2_2wiki_varcard",
        "n_items": len(sealed_ids),
        "sealed_v2_2wiki_varcard_sha256": sha256_id_list(sealed_ids) if sealed_ids else "",
        "pre_unseal_manifest_sha256": str(rec.get("manifest_sha256", "")),
        "unseal_receipt_sha256": sha256_file(rec_p) if rec_p.is_file() else "",
        "n_arms_bundled": len(arm_names),
        "n_closed_files": n_closed,
        "n_oc_files_pool_cap_verified": n_oc,
    }
    _write_gzip_json(
        out_v2_dir / "sealed_varcard.json.gz",
        {"shared_item_ids": shared, "files": files, "meta": meta},
    )
    return len(files)


def copy_calibration_files(closure_dir: Path, cal_out_dir: Path) -> int:
    """Copy tune calibration JSONs from results/v2_closure/<arm>/ into artifacts/calibration/<arm>/."""
    n = 0
    if not closure_dir.is_dir():
        return 0
    for arm_dir in sorted(p for p in closure_dir.iterdir() if p.is_dir()):
        for fname in ("closure_tune_cal_d20.json", "closure_tune_cal_d50.json", "tune_calibration.json"):
            src = arm_dir / fname
            if src.is_file():
                dst = cal_out_dir / arm_dir.name / fname
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                n += 1
    return n


def sync_supporting_artifacts(
    out_artifacts_dir: Path,
    closure_dir: Path,
    unseal_dir: Path,
    manifest_path: Optional[Path] = None,
    receipt_path: Optional[Path] = None,
    source_artifacts_dir: Optional[Path] = None,
) -> Dict[str, int]:
    """Ensure splits/, pre_unseal/, and v2_results/gold_answers.json.gz exist in custom --artifacts-dir."""
    src_art = Path(source_artifacts_dir) if source_artifacts_dir is not None else (_REPO_ROOT / "artifacts")
    out_art = Path(out_artifacts_dir).resolve()
    copied = {"splits": 0, "pre_unseal": 0, "gold_answers": 0}

    # 1. Split manifests (static dataset split locks).
    src_splits = src_art / "splits"
    dst_splits = out_art / "splits"
    if src_splits.is_dir():
        dst_splits.mkdir(parents=True, exist_ok=True)
        for sp in sorted(src_splits.glob("*.json")):
            dst = dst_splits / sp.name
            if sp.resolve() != dst.resolve() and not dst.exists():
                shutil.copy2(sp, dst)
                copied["splits"] += 1

    # 2. Ground-truth answer maps (gold_answers.json.gz).
    src_gold = src_art / "v2_results" / "gold_answers.json.gz"
    dst_gold = out_art / "v2_results" / "gold_answers.json.gz"
    if src_gold.is_file() and src_gold.resolve() != dst_gold.resolve() and not dst_gold.exists():
        dst_gold.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_gold, dst_gold)
        copied["gold_answers"] = 1

    # 3. Pre-unseal manifest and receipt (keep them strictly paired by manifest_sha256).
    dst_pre = out_art / "pre_unseal"
    dst_pre.mkdir(parents=True, exist_ok=True)
    fresh_man = next(
        (p for p in (manifest_path, closure_dir / "PRE_UNSEAL_MANIFEST.json", unseal_dir / "PRE_UNSEAL_MANIFEST.json") if p is not None and p.is_file()),
        None,
    )
    fresh_rec = next(
        (p for p in (receipt_path, unseal_dir / "v2_unseal_receipt.json") if p is not None and p.is_file()),
        None,
    )

    dst_r = dst_pre / "v2_unseal_receipt.json"
    if fresh_man is not None:
        dst_m = dst_pre / "PRE_UNSEAL_MANIFEST.json"
        if fresh_man.resolve() != dst_m.resolve():
            shutil.copy2(fresh_man, dst_m)
            copied["pre_unseal"] += 1
        man_sha = sha256_file(fresh_man)
        if fresh_rec is not None:
            rec_doc = _load_json(fresh_rec) or {}
            if rec_doc.get("manifest_sha256") != man_sha:
                if receipt_path is not None:
                    raise ValueError(
                        f"Receipt {fresh_rec} manifest_sha256={rec_doc.get('manifest_sha256')!r} "
                        f"does not match manifest {fresh_man} sha256={man_sha!r}."
                    )
                if dst_r.exists() and (_load_json(dst_r) or {}).get("manifest_sha256") != man_sha:
                    dst_r.unlink()
            else:
                if fresh_rec.resolve() != dst_r.resolve():
                    shutil.copy2(fresh_rec, dst_r)
                    copied["pre_unseal"] += 1
        elif dst_r.exists() and (_load_json(dst_r) or {}).get("manifest_sha256") != man_sha:
            dst_r.unlink()
    else:
        src_man = src_art / "pre_unseal" / "PRE_UNSEAL_MANIFEST.json"
        src_rec = src_art / "pre_unseal" / "v2_unseal_receipt.json"
        if src_man.is_file():
            dst_m = dst_pre / "PRE_UNSEAL_MANIFEST.json"
            if src_man.resolve() != dst_m.resolve():
                shutil.copy2(src_man, dst_m)
                copied["pre_unseal"] += 1
            man_sha = sha256_file(src_man)
            chosen_rec = None
            if fresh_rec is not None and (_load_json(fresh_rec) or {}).get("manifest_sha256") == man_sha:
                chosen_rec = fresh_rec
            elif src_rec.is_file() and (_load_json(src_rec) or {}).get("manifest_sha256") == man_sha:
                chosen_rec = src_rec
            if chosen_rec is not None:
                if chosen_rec.resolve() != dst_r.resolve():
                    shutil.copy2(chosen_rec, dst_r)
                    copied["pre_unseal"] += 1
            elif dst_r.exists() and (_load_json(dst_r) or {}).get("manifest_sha256") != man_sha:
                dst_r.unlink()

    return copied


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pack raw evaluation JSONs under results/ into columnar artifacts/v2_results/*.json.gz bundles."
    )
    p.add_argument("--closure-dir", type=Path, default=Path("results/v2_closure"))
    p.add_argument("--unseal-dir", type=Path, default=Path("results/v2_unseal"))
    p.add_argument("--quant-report", type=Path, default=None)
    p.add_argument("--manifest", type=Path, default=None, help="Optional PRE_UNSEAL_MANIFEST.json to copy into <artifacts-dir>/pre_unseal/.")
    p.add_argument("--receipt", type=Path, default=None, help="Optional v2_unseal_receipt.json to copy into <artifacts-dir>/pre_unseal/.")
    p.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts_repro"),
        help="Destination artifacts root (default: artifacts_repro; writes <artifacts-dir>/v2_results/*.json.gz without modifying tracked artifacts/).",
    )
    p.add_argument("--copy-calibration", action="store_true", help="Copy calibration JSONs into <artifacts-dir>/calibration/.")
    p.add_argument("--update-sha256", action="store_true", help="Regenerate <artifacts-dir>/SHA256SUMS.json after packing.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out_art = Path(args.artifacts_dir)
    out_v2 = out_art / "v2_results"
    out_v2.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {}
    summary.update(pack_closed_pool_bundles(args.closure_dir, out_v2))
    summary["ablation_08b"] = pack_ablation_08b_bundle(args.closure_dir, out_v2)
    summary["open_corpus"] = pack_open_corpus_bundle(args.closure_dir, out_v2)
    summary["reader_transfer"] = pack_reader_transfer_bundle(args.closure_dir, out_v2)
    summary["systems_probes"] = pack_systems_probes_bundle(
        args.closure_dir, out_v2, quant_report_path=args.quant_report
    )
    summary["sealed_varcard"] = pack_sealed_varcard_bundle(
        args.unseal_dir, out_v2, receipt_path=args.receipt
    )
    summary["supporting_artifacts_copied"] = sync_supporting_artifacts(
        out_artifacts_dir=out_art,
        closure_dir=args.closure_dir,
        unseal_dir=args.unseal_dir,
        manifest_path=args.manifest,
        receipt_path=args.receipt,
    )

    if args.copy_calibration:
        summary["calibration_files_copied"] = copy_calibration_files(
            args.closure_dir, out_art / "calibration"
        )
    if args.update_sha256:
        man = generate_sha256_manifest(out_art)
        summary["sha256_manifest_files"] = int(man["file_count"])

    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
