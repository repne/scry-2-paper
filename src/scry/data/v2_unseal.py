"""Cryptographic pre-unseal verifier and sealed sealed_v2_2wiki_varcard (N = 3,000) builder.

Enforces three invariants before any sealed holdout item can be materialized:
  1. reserve_half2 (N = 2,643, SHA-256 764c8d83) and SWE-bench_Verified \\ SWE-bench_Lite
     (N = 407, SHA-256 29fa3bfa) remain permanently fail-closed (0 hits).
  2. sealed_v2_2wiki_varcard (N = 3,000: 1,500 comparison |Y+|=2 + 1,500 bridge_comparison
     |Y+|=4, SHA-256 ebc2ae33) cannot be read until verify_v2_unseal_lock() passes:
       - Clean git working tree (git status --porcelain == "", mandatory on live unseal)
       - Exact pre-unseal manifest schema (zero "candidates" keys)
       - Exact 64-char SHA-256 digests of all 15 multi-seed checkpoints + 2 controls and calibration JSONs
       - Exact 64-char SHA-256 digests of the sealed runner code recorded in PRE_UNSEAL_MANIFEST.json
         (scry/data/v2_unseal.py and scripts/v2_unseal_eval.py, verified on disk when verify_runner_code_on_disk=True)
       - Exact split manifest verification across all three holdout sets
  3. results/v2_unseal/v2_unseal_receipt.json is written only on live unseal (write_receipt=True),
     never during --dry-run-dev or unit tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch

from scry.data.bm25 import FastSparseBM25
from scry.data.code_locks import (
    EXPECTED_SWE_SEALED_COUNT,
    EXPECTED_SWE_SEALED_SHA256,
    assert_no_swe_sealed,
    load_swe_sealed_manifest,
)
from scry.data.locks import (
    EXPECTED_RESERVE_HALF2_COUNT,
    EXPECTED_RESERVE_HALF2_SHA256,
    assert_no_reserve_half2,
    load_split_manifest,
    sha256_id_list,
)
from scry.data.open_corpus import (
    classify_answer_type,
    format_passage,
    get_data_cache_dir,
    norm_title,
    normalize_alnum_passage_key,
)
from scry.data.v2_locks import (
    EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT,
    EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256,
    load_v2_split_manifest,
)

from scry.config import get_calibration_dir, get_ckpt_dir, get_pre_unseal_dir, get_repo_root, to_portable_path

REPO_ROOT = get_repo_root()
DEFAULT_PRE_UNSEAL_MANIFEST = get_pre_unseal_dir() / "PRE_UNSEAL_MANIFEST.json"
DEFAULT_BUNDLED_UNSEAL_RECEIPT = get_pre_unseal_dir() / "v2_unseal_receipt.json"
DEFAULT_UNSEAL_RECEIPT = Path("results/v2_unseal/v2_unseal_receipt.json")


def get_default_pre_unseal_manifest() -> Path:
    """Resolve `PRE_UNSEAL_MANIFEST.json` dynamically from `SCRY_ARTIFACTS_DIR` / `artifacts/`."""
    return get_pre_unseal_dir() / "PRE_UNSEAL_MANIFEST.json"


def get_default_bundled_unseal_receipt() -> Path:
    """Resolve `v2_unseal_receipt.json` dynamically from `SCRY_ARTIFACTS_DIR` / `artifacts/`."""
    return get_pre_unseal_dir() / "v2_unseal_receipt.json"
EXPECTED_FROZEN_MANIFEST_SHA256 = "1f01112a1811137c9c50b10104748d8ec2d3c360852cea03e7432c31cd98ba0e"
EXPECTED_BUNDLED_RECEIPT_SHA256 = "cb96eb2b78f2be4eccc92ea8a8afb28e55b0924889492abf39e60694dd1a85d0"

REQUIRED_MULTI_SEED_GROUPS: Tuple[str, ...] = (
    "scry_v2_08b_3seed",
    "scry_v2_4b_3seed",
    "scry_v1_4b_3seed",
    "scry_v1_a4_08b_3seed",
    "scry_v1_pub_08b_3seed",
)
REQUIRED_RUNNER_CODE_PATHS: Tuple[str, ...] = (
    "scry/data/v2_unseal.py",
    "scripts/v2_unseal_eval.py",
)
SEALED_EXTERNAL_CALIBRATION_ARMS: Tuple[str, ...] = (
    "qrranker_4b",
    "qwen3_reranker_4b",
    "jina_v3_5",
    "jina_v3",
    "bge_v2_m3",
    "blockrank_7b",
)


def resolve_receipt_file_path(rec_fp: str | Path, repo_root: Optional[Path] = None) -> Path:
    """Resolve a receipt path against `repo_root` (default `REPO_ROOT`) rather than `Path.cwd()`."""
    p = Path(str(rec_fp)).expanduser()
    if p.is_absolute():
        return p.resolve()
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    cand_repo = (root / p).resolve()
    if cand_repo.is_file():
        return cand_repo
    cand_cwd = p.resolve()
    if cand_cwd.is_file():
        return cand_cwd
    return cand_repo


class V2UnsealError(RuntimeError):
    """Raised whenever any V2 cryptographic pre-unseal lock, code hash, git clean, or split check fails."""


def sha256_file(path: Path) -> str:
    p = Path(path)
    if not p.is_file():
        raise V2UnsealError(f"Required locked artifact missing: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, p)


def assert_permanent_sealed_locks(item_ids: Iterable[Any], context: str = "") -> None:
    """Permanently fail-closed guard for reserve_half2 (764c8d83...) and SWE-bench_Verified \\ Lite (29fa3bfa...)."""
    ids = [str(x) for x in item_ids]
    assert_no_reserve_half2(ids, context=context or "v2_unseal_permanent_reserve_half2")
    assert_no_swe_sealed(ids, context=context or "v2_unseal_permanent_swe_sealed")


def _assert_no_candidates_key(obj: Any, path_prefix: str = "") -> None:
    if isinstance(obj, dict):
        if "candidates" in obj:
            raise V2UnsealError(f"Forbidden 'candidates' key found in PRE_UNSEAL_MANIFEST at '{path_prefix or '<root>'}'")
        for k, v in obj.items():
            _assert_no_candidates_key(v, f"{path_prefix}.{k}" if path_prefix else str(k))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_no_candidates_key(v, f"{path_prefix}[{idx}]")


def _is_allowed_live_unseal_porcelain_line(
    raw_line: str,
    allowed_prefixes: Sequence[str] = ("results/v2_unseal",),
) -> bool:
    """Allow untracked/modified live-unseal outputs inside the active live-unseal output directory."""
    path_part = raw_line[3:] if (len(raw_line) > 3 and raw_line[2] == " ") else raw_line.strip()
    cand_paths = [p.strip().strip('"') for p in path_part.split(" -> ")]
    norm_prefixes = tuple(pref.strip("/") for pref in allowed_prefixes if pref and pref.strip("/"))
    return bool(cand_paths) and all(
        any(p == pref or p.startswith(pref + "/") for pref in norm_prefixes) for p in cand_paths
    )


def _check_git_clean(
    repo_root: Path,
    allowed_prefixes: Sequence[str] = ("results/v2_unseal",),
) -> str:
    """Assert git status --porcelain == '' outside allowed live-unseal output dirs and return 40-char HEAD SHA."""
    try:
        r_stat = subprocess.run(
            ["git", "status", "--porcelain", "-uall"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        dirty_lines = [
            ln
            for ln in r_stat.stdout.splitlines()
            if ln.strip() and not _is_allowed_live_unseal_porcelain_line(ln, allowed_prefixes=allowed_prefixes)
        ]
        if dirty_lines:
            raise V2UnsealError(
                "Git working tree is NOT clean (`git status --porcelain != ''`):\n" + "\n".join(dirty_lines)
            )
        r_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        sha = r_sha.stdout.strip()
        if len(sha) != 40:
            raise V2UnsealError(f"Unexpected git HEAD SHA: {sha!r}")
        return sha
    except V2UnsealError:
        raise
    except Exception as exc:
        raise V2UnsealError(f"Git cleanliness check failed: {exc}") from exc


def _resolve_repo_path(root: Path, raw_path: str) -> Path:
    p = Path(raw_path).expanduser()
    return p if p.is_absolute() else (root / p)


def _verify_hex64(val: Any, label: str) -> str:
    if not isinstance(val, str) or len(val) != 64 or any(c not in "0123456789abcdef" for c in val.lower()):
        raise V2UnsealError(f"Invalid or missing 64-char SHA-256 digest for {label}: {val!r}")
    return val.lower()


def resolve_packaged_calibration_path(
    root: Path,
    raw_path: str,
    *,
    calibration_dir: Optional[Path] = None,
    prefer_packaged: bool = False,
) -> Path:
    """Resolve a manifest calibration path across local results/ or packaged `<artifacts>/calibration/` layout.

    When `calibration_dir` is omitted and `root == REPO_ROOT`, respects `SCRY_ARTIFACTS_DIR`
    via `get_calibration_dir()`. When `prefer_packaged=True` (used for packaged manifests under
    `<artifacts>/pre_unseal/`), prefers the sibling calibration directory over mutable
    `results/v2_closure/` files so freshly retrained calibrations do not break offline audits.
    """
    raw_p = _resolve_repo_path(root, raw_path)

    if calibration_dir is not None:
        cal_base = Path(calibration_dir)
    elif root.resolve() == REPO_ROOT.resolve():
        cal_base = get_calibration_dir()
    else:
        cal_base = root / "artifacts" / "calibration"

    raw_norm = str(raw_path).replace("\\", "/")
    if "results/v2_closure/" in raw_norm:
        rel_tail = raw_norm.split("results/v2_closure/", 1)[1]
    elif len(Path(raw_norm).parts) >= 2:
        rel_tail = f"{Path(raw_norm).parent.name}/{Path(raw_norm).name}"
    else:
        rel_tail = Path(raw_norm).name
    rel_tail = rel_tail.replace("scry_v1_a4_08b", "scry_v1_rebal_08b")
    pkg_p = cal_base / rel_tail

    if prefer_packaged:
        if pkg_p.is_file():
            return pkg_p
        if raw_p.is_file():
            return raw_p
        return pkg_p

    if raw_p.is_file():
        return raw_p
    return pkg_p


def resolve_packaged_checkpoint_dir(
    root: Path,
    raw_path: str,
    *,
    ckpt_dir: Optional[Path | str] = None,
) -> Path:
    """Resolve a manifest checkpoint directory across explicit `ckpt_dir`, `SCRY_CKPT_DIR`, legacy results/, or checkpoints/."""
    p = _resolve_repo_path(root, raw_path)
    if ckpt_dir is None and p.is_dir():
        return p

    raw_norm = str(raw_path).replace("\\", "/").strip("/")
    if ckpt_dir is not None:
        ckpt_base = _resolve_repo_path(root, str(ckpt_dir))
    elif os.environ.get("SCRY_CKPT_DIR"):
        ckpt_base = get_ckpt_dir()
    else:
        ckpt_base = root / "checkpoints"

    if raw_norm.startswith("checkpoints/"):
        cand = ckpt_base / raw_norm[len("checkpoints/") :]
        if cand.is_dir():
            return cand
        return cand
    import re as _re

    patterns = (
        (r"^results/v2_phase_a/A4_seed(\d+)/final$", "scry_v2_0_8b_seed_{s}/final"),
        (r"^results/(?:v2_phase_b|v2_closure)/scry_v2_4b_seed(\d+)/final$", "scry_v2_4b_seed_{s}/final"),
        (r"^results/(?:v2_phase_b|v2_closure)/scry_v1_4b_seed(\d+)/final$", "scry_v1_4b_seed_{s}/final"),
        (r"^results/v2_closure/scry_v1_a4_08b_seed(\d+)/final$", "scry_v1_rebal_0_8b_seed_{s}/final"),
        (r"^results/stage1/scry_0\.8b_qrepeat_seed(\d+)/final$", "scry_v1_pub_0_8b_seed_{s}/final"),
        (
            r"^results/v2_closure/ablation_fp32_master_v2_08b_seed(\d+)/final$",
            "ablation_fp32_master_v2_0_8b_seed_{s}/final",
        ),
    )
    for pat, tpl in patterns:
        m = _re.match(pat, raw_norm)
        if m:
            cand = ckpt_base / tpl.format(s=m.group(1))
            if cand.is_dir():
                return cand
            return cand
    if ckpt_dir is not None and len(Path(raw_norm).parts) >= 2:
        tail = Path(raw_norm).parent.name + "/" + Path(raw_norm).name
        cand = ckpt_base / tail
        if cand.is_dir():
            return cand
    return p


PACKAGED_RUNNER_CODE_PATHS: Tuple[str, ...] = (
    "src/scry/data/v2_unseal.py",
    "scripts/run_sealed_unseal.py",
)


def verify_v2_unseal_lock(
    manifest_path: Optional[Path | str] = None,
    repo_root: Optional[Path] = None,
    check_git_clean: bool = True,
    write_receipt: bool = False,
    receipt_path: Optional[Path] = None,
    verify_checkpoints_on_disk: bool = True,
    verify_runner_code_on_disk: bool = False,
    live_out_dir: Optional[Path | str] = None,
    ckpt_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Verify the V2 Pre-Unseal Manifest, all 15+2 checkpoints, runner code, git tree, & splits.

    Writes results/v2_unseal/v2_unseal_receipt.json only when write_receipt=True (live unseal).
    Defaults to verify_runner_code_on_disk=False for the packaged src/scry/ layout (archived
    pre-unseal manifests record legacy monorepo paths in sealed_runner_code_sha256). When a
    freshly generated manifest records packaged_runner_code_sha256, those packaged runner files
    are always verified directly on disk.
    """
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    eff_manifest = manifest_path if manifest_path is not None else get_default_pre_unseal_manifest()
    mp = _resolve_repo_path(root, str(eff_manifest))
    if not mp.is_file():
        raise V2UnsealError(f"PRE_UNSEAL_MANIFEST.json not found: {mp}")

    manifest_sha = sha256_file(mp)
    manifest = json.loads(mp.read_text(encoding="utf-8"))

    _assert_no_candidates_key(manifest)
    if manifest.get("status") != "PRE_UNSEAL_FROZEN_SINGLE_OPERATING_POINT_LOCK":
        raise V2UnsealError(f"Unexpected manifest status: {manifest.get('status')!r}")

    cp1 = manifest.get("closed_pool_exact_set_primary") or {}
    if cp1.get("mode") != "head1b_f1" or cp1.get("metric") != "Exact-Set EM":
        raise V2UnsealError(f"Invalid Co-Primary 1 lock in manifest: {cp1}")

    cp2 = manifest.get("open_corpus_sealed_varcard_primary") or {}
    if cp2.get("retriever") != "bge_m3" or int(cp2.get("round", -1)) != 2:
        raise V2UnsealError(f"Invalid Co-Primary 2 retriever/round lock in manifest: {cp2}")
    if cp2.get("exact_set_em_primary_policy") not in ("always_head1b_f1", "head1a_tau_f1"):
        raise V2UnsealError(f"Invalid Co-Primary 2 exact_set_em_primary_policy: {cp2}")
    if cp2.get("chain_recall_primary_policy") != "always_head1b_f2":
        raise V2UnsealError(f"Invalid Co-Primary 2 chain_recall_primary_policy: {cp2}")

    allowed_git_prefixes: List[str] = ["results/v2_unseal"]
    for cand_dir in (
        _resolve_repo_path(root, str(live_out_dir)).resolve() if live_out_dir is not None else None,
        _resolve_repo_path(root, str(receipt_path)).resolve().parent if receipt_path is not None else None,
    ):
        if cand_dir is not None and cand_dir != root:
            try:
                rel_pref = cand_dir.relative_to(root).as_posix()
                if rel_pref and rel_pref not in allowed_git_prefixes:
                    allowed_git_prefixes.append(rel_pref)
            except ValueError:
                pass
    git_head_sha = _check_git_clean(root, allowed_prefixes=allowed_git_prefixes) if check_git_clean else None

    runner_shas_expected_raw = manifest.get("sealed_runner_code_sha256") or {}
    pkg_runner_shas_expected_raw = manifest.get("packaged_runner_code_sha256") or {}
    runner_shas_expected: Dict[str, str] = {}
    runner_shas_actual: Optional[Dict[str, str]] = {} if verify_runner_code_on_disk else None
    if pkg_runner_shas_expected_raw:
        for rel_pkg in PACKAGED_RUNNER_CODE_PATHS:
            exp_sha = _verify_hex64(
                pkg_runner_shas_expected_raw.get(rel_pkg),
                f"packaged_runner_code_sha256[{rel_pkg}]",
            )
            act_sha = sha256_file(root / rel_pkg)
            if act_sha != exp_sha:
                raise V2UnsealError(
                    f"Packaged runner code SHA-256 mismatch for {rel_pkg}: expected {exp_sha}, got {act_sha}"
                )
            runner_shas_expected[rel_pkg] = exp_sha
    else:
        for rel_code in REQUIRED_RUNNER_CODE_PATHS:
            exp_sha = _verify_hex64(runner_shas_expected_raw.get(rel_code), f"sealed_runner_code_sha256[{rel_code}]")
            runner_shas_expected[rel_code] = exp_sha
            if verify_runner_code_on_disk:
                act_sha = sha256_file(root / rel_code)
                if act_sha != exp_sha:
                    raise V2UnsealError(
                        f"Sealed runner code SHA-256 mismatch for {rel_code}: expected {exp_sha}, got {act_sha}"
                    )
                assert runner_shas_actual is not None
                runner_shas_actual[rel_code] = act_sha

    packaged_runner_shas: Dict[str, str] = {}
    for rel_pkg in PACKAGED_RUNNER_CODE_PATHS:
        pkg_p = root / rel_pkg
        if pkg_p.is_file():
            packaged_runner_shas[rel_pkg] = sha256_file(pkg_p)

    ckpts_block = manifest.get("checkpoints") or {}
    n_multi_verified = 0
    n_controls_verified = 0
    # When auditing a packaged manifest (`<artifacts>/pre_unseal/PRE_UNSEAL_MANIFEST.json`) alongside
    # a sibling `<artifacts>/calibration/` directory, prefer that packaged calibration directory over
    # mutable `results/v2_closure/` outputs so offline verification stays isolated from local retrains.
    sibling_cal_dir = mp.parent.parent / "calibration"
    is_packaged_manifest = mp.parent.name == "pre_unseal" and sibling_cal_dir.is_dir()
    cal_dir_override: Optional[Path] = sibling_cal_dir if is_packaged_manifest else None

    def _verify_ckpt_entry(ent: Dict[str, Any], require_d20_cal: bool) -> None:
        lbl = str(ent.get("label", "<unknown>"))
        ckpt_rel = ent.get("checkpoint_dir")
        if not ckpt_rel:
            raise V2UnsealError(f"Missing checkpoint_dir for {lbl}")
        resolved_ckpt_dir = resolve_packaged_checkpoint_dir(root, str(ckpt_rel), ckpt_dir=ckpt_dir)
        if not verify_checkpoints_on_disk:
            for fname, exp_sha_raw in (ent.get("backbone_safetensors_sha256") or {}).items():
                _verify_hex64(exp_sha_raw, f"{lbl}:backbone/{fname}")
            _verify_hex64(ent.get("scry_heads_pt_sha256"), f"{lbl}:scry_heads.pt")
            if ent.get("scry_set_head_pt_sha256") is not None:
                _verify_hex64(ent.get("scry_set_head_pt_sha256"), f"{lbl}:scry_set_head.pt")
            for path_key, sha_key in (
                ("tune_calibration_json_path", "tune_calibration_json_sha256"),
                ("closure_tune_cal_d20_path", "closure_tune_cal_d20_sha256"),
                ("closure_tune_cal_d50_path", "closure_tune_cal_d50_sha256"),
            ):
                rp = ent.get(path_key)
                es = ent.get(sha_key)
                if rp is not None and es is not None:
                    exp_c = _verify_hex64(es, f"{lbl}:{path_key}")
                    cp = resolve_packaged_calibration_path(
                        root,
                        str(rp),
                        calibration_dir=cal_dir_override,
                        prefer_packaged=is_packaged_manifest,
                    )
                    if not cp.is_file():
                        raise V2UnsealError(f"Bundled calibration file missing for {lbl}: {cp}")
                    act_c = sha256_file(cp)
                    if act_c != exp_c:
                        raise V2UnsealError(f"Calibration SHA-256 mismatch for {lbl} ({rp}): {act_c} != {exp_c}")
            return
        if not resolved_ckpt_dir.is_dir():
            raise V2UnsealError(f"Checkpoint dir missing for {lbl}: {resolved_ckpt_dir}")

        sf_map = ent.get("backbone_safetensors_sha256") or {}
        if not sf_map:
            raise V2UnsealError(f"Missing backbone_safetensors_sha256 for {lbl}")
        bb_dir = resolved_ckpt_dir / "backbone" if (resolved_ckpt_dir / "backbone").is_dir() else resolved_ckpt_dir
        for fname, exp_sha_raw in sf_map.items():
            exp_sha = _verify_hex64(exp_sha_raw, f"{lbl}:backbone/{fname}")
            act_sha = sha256_file(bb_dir / fname)
            if act_sha != exp_sha:
                raise V2UnsealError(
                    f"Backbone safetensors SHA-256 mismatch for {lbl} ({fname}): expected {exp_sha}, got {act_sha}"
                )

        heads_exp = _verify_hex64(ent.get("scry_heads_pt_sha256"), f"{lbl}:scry_heads.pt")
        heads_act = sha256_file(resolved_ckpt_dir / "scry_heads.pt")
        if heads_act != heads_exp:
            raise V2UnsealError(
                f"scry_heads.pt SHA-256 mismatch for {lbl}: expected {heads_exp}, got {heads_act}"
            )

        if ent.get("scry_set_head_pt_sha256") is not None:
            sh_exp = _verify_hex64(ent["scry_set_head_pt_sha256"], f"{lbl}:scry_set_head.pt")
            sh_act = sha256_file(resolved_ckpt_dir / "scry_set_head.pt")
            if sh_act != sh_exp:
                raise V2UnsealError(
                    f"scry_set_head.pt SHA-256 mismatch for {lbl}: expected {sh_exp}, got {sh_act}"
                )

        for path_k, sha_k in (
            ("tune_calibration_json_path", "tune_calibration_json_sha256"),
            ("closure_tune_cal_d20_path", "closure_tune_cal_d20_sha256"),
            ("closure_tune_cal_d50_path", "closure_tune_cal_d50_sha256"),
        ):
            p_raw = ent.get(path_k)
            s_raw = ent.get(sha_k)
            if require_d20_cal and path_k == "closure_tune_cal_d20_path":
                if not p_raw or not s_raw:
                    raise V2UnsealError(f"Missing required {path_k}/{sha_k} for {lbl}")
            if p_raw is not None or s_raw is not None:
                if not p_raw or not s_raw:
                    raise V2UnsealError(f"Incomplete calibration entry ({path_k}, {sha_k}) for {lbl}")
                exp_c = _verify_hex64(s_raw, f"{lbl}:{sha_k}")
                act_c = sha256_file(
                    resolve_packaged_calibration_path(
                        root,
                        str(p_raw),
                        calibration_dir=cal_dir_override,
                        prefer_packaged=is_packaged_manifest,
                    )
                )
                if act_c != exp_c:
                    raise V2UnsealError(
                        f"Calibration SHA-256 mismatch for {lbl} ({p_raw}): expected {exp_c}, got {act_c}"
                    )

    for grp in REQUIRED_MULTI_SEED_GROUPS:
        entries = ckpts_block.get(grp)
        if entries is None and grp == "scry_v1_a4_08b_3seed":
            entries = ckpts_block.get("scry_v1_rebal_08b_3seed")
        entries = entries or []
        if len(entries) != 3:
            raise V2UnsealError(f"Expected 3 seeds in manifest checkpoints['{grp}'], found {len(entries)}")
        for ent in entries:
            _verify_ckpt_entry(ent, require_d20_cal=True)
            n_multi_verified += 1

    controls = ckpts_block.get("additional_controls") or []
    if len(controls) < 2:
        raise V2UnsealError(f"Expected >= 2 additional_controls in manifest, found {len(controls)}")
    for ent in controls:
        is_ens = "ensemble" in str(ent.get("label", "")).lower()
        _verify_ckpt_entry(ent, require_d20_cal=is_ens)
        n_controls_verified += 1

    ext_cals = manifest.get("external_calibrations")
    if isinstance(ext_cals, dict):
        for ext_arm, ext_ent in ext_cals.items():
            if not isinstance(ext_ent, dict):
                raise V2UnsealError(f"Invalid external_calibrations entry for {ext_arm!r}")
            p_raw = ext_ent.get("closure_tune_cal_d20_path")
            s_raw = ext_ent.get("closure_tune_cal_d20_sha256")
            if not p_raw or not s_raw:
                raise V2UnsealError(f"Incomplete external calibration entry for {ext_arm!r}")
            exp_c = _verify_hex64(s_raw, f"external:{ext_arm}:closure_tune_cal_d20_sha256")
            act_c = sha256_file(
                resolve_packaged_calibration_path(
                    root,
                    str(p_raw),
                    calibration_dir=cal_dir_override,
                    prefer_packaged=is_packaged_manifest,
                )
            )
            if act_c != exp_c:
                raise V2UnsealError(
                    f"External calibration SHA-256 mismatch for {ext_arm} ({p_raw}): expected {exp_c}, got {act_c}"
                )

    v2_m = load_v2_split_manifest()
    sealed_ids = list(v2_m["sealed_v2_2wiki_varcard_ids"])
    if (
        len(sealed_ids) != EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT
        or v2_m["sha256"]["sealed_v2_2wiki_varcard_ids"] != EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256
    ):
        raise V2UnsealError("sealed_v2_2wiki_varcard manifest count/SHA-256 verification failed!")
    assert_permanent_sealed_locks(sealed_ids, context="verify_v2_unseal_lock:sealed_v2_ids")

    v1_m = load_split_manifest()
    if (
        len(v1_m["reserve_half2_ids"]) != EXPECTED_RESERVE_HALF2_COUNT
        or v1_m["sha256"]["reserve_half2_ids"] != EXPECTED_RESERVE_HALF2_SHA256
    ):
        raise V2UnsealError("reserve_half2 permanent lock verification failed!")

    swe_m = load_swe_sealed_manifest()
    if (
        int(swe_m["swe_sealed_count"]) != EXPECTED_SWE_SEALED_COUNT
        or str(swe_m["swe_sealed_sha256"]) != EXPECTED_SWE_SEALED_SHA256
    ):
        raise V2UnsealError("SWE-bench_Verified \\ Lite permanent lock verification failed!")

    receipt: Dict[str, Any] = {
        "stage": "v2_sealed_2wiki_varcard",
        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_clean_checked": bool(check_git_clean),
        "git_head_sha": git_head_sha,
        "manifest_path": to_portable_path(mp, root=root),
        "manifest_sha256": manifest_sha,
        "runner_code_verified_on_disk": bool(verify_runner_code_on_disk or bool(pkg_runner_shas_expected_raw)),
        "sealed_runner_code_sha256": runner_shas_actual,
        "sealed_runner_code_sha256_expected": runner_shas_expected,
        "packaged_runner_code_sha256": packaged_runner_shas,
        "n_multi_seed_checkpoints_verified": n_multi_verified,
        "n_control_checkpoints_verified": n_controls_verified,
        "locked_co_primary_1": cp1,
        "locked_co_primary_2": cp2,
        "sealed_v2_2wiki_varcard_count": EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT,
        "sealed_v2_2wiki_varcard_sha256": EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256,
        "reserve_half2_count": EXPECTED_RESERVE_HALF2_COUNT,
        "reserve_half2_sha256": EXPECTED_RESERVE_HALF2_SHA256,
        "reserve_half2_hits": 0,
        "reserve_half2_sealed_and_untouched": True,
        "swe_verified_minus_lite_count": EXPECTED_SWE_SEALED_COUNT,
        "swe_verified_minus_lite_sha256": EXPECTED_SWE_SEALED_SHA256,
        "swe_verified_minus_lite_hits": 0,
        "swe_verified_minus_lite_sealed_and_untouched": True,
    }
    if write_receipt:
        rec_p = (
            _resolve_repo_path(root, str(receipt_path)).resolve()
            if receipt_path is not None
            else (root / DEFAULT_UNSEAL_RECEIPT).resolve()
        )
        receipt["receipt_file_path"] = to_portable_path(rec_p, root=root)
        if not rec_p.exists():
            _atomic_write_json(rec_p, receipt)
    return receipt


def build_pre_unseal_manifest(
    out_path: Path | str,
    ckpt_dir: Optional[Path | str] = None,
    cal_dir: Path | str = Path("results/v2_closure"),
    repo_root: Optional[Path] = None,
    template_manifest_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Generate a freshly locked `PRE_UNSEAL_MANIFEST.json` hashing newly trained checkpoints and calibration files.

    Preserves the locked co-primary operating points and 10 confirmatory hypotheses (`H1..H10`)
    from `template_manifest_path` while hashing all 15 multi-seed + 2 control checkpoints under
    `ckpt_dir` (defaulting to `get_ckpt_dir()`), their `MuSiQue-tune` calibration JSONs under
    `cal_dir`, and the packaged runner files (`src/scry/data/v2_unseal.py`, `scripts/run_sealed_unseal.py`).
    """
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    eff_tpl = template_manifest_path if template_manifest_path is not None else get_default_pre_unseal_manifest()
    tpl_p = _resolve_repo_path(root, str(eff_tpl))
    if not tpl_p.is_file():
        raise V2UnsealError(f"Template pre-unseal manifest not found: {tpl_p}")
    tpl = json.loads(tpl_p.read_text(encoding="utf-8"))

    if ckpt_dir is not None:
        ckpt_base = _resolve_repo_path(root, str(ckpt_dir))
    elif root == REPO_ROOT:
        ckpt_base = get_ckpt_dir()
    else:
        ckpt_base = root / "checkpoints"
    cal_base = _resolve_repo_path(root, str(cal_dir))

    def _hash_ckpt_entry(label: str, seed: int, ckpt_sub: str, cal_sub: str, require_set_head: bool, require_d20_cal: bool) -> Dict[str, Any]:
        cdir = ckpt_base / ckpt_sub
        if not (cdir / "scry_heads.pt").is_file() and (cdir / "final" / "scry_heads.pt").is_file():
            cdir = cdir / "final"
        if not cdir.is_dir():
            raise V2UnsealError(f"Checkpoint dir missing for {label}: {cdir}")
        bb_dir = cdir / "backbone" if (cdir / "backbone").is_dir() else cdir
        sf_files = sorted(bb_dir.glob("*.safetensors"))
        if not sf_files:
            raise V2UnsealError(f"No .safetensors files found under {bb_dir} for {label}")
        sf_map = {p.name: sha256_file(p) for p in sf_files}
        entry: Dict[str, Any] = {
            "label": label,
            "seed": int(seed),
            "checkpoint_dir": to_portable_path(cdir, root=root),
            "backbone_safetensors_sha256": sf_map,
            "scry_heads_pt_sha256": sha256_file(cdir / "scry_heads.pt"),
            "scry_set_head_pt_sha256": (
                sha256_file(cdir / "scry_set_head.pt")
                if (require_set_head or (cdir / "scry_set_head.pt").is_file())
                else None
            ),
        }
        arm_cal_dir = cal_base / cal_sub
        for fname, path_k, sha_k, required in (
            ("tune_calibration.json", "tune_calibration_json_path", "tune_calibration_json_sha256", False),
            ("closure_tune_cal_d20.json", "closure_tune_cal_d20_path", "closure_tune_cal_d20_sha256", require_d20_cal),
            ("closure_tune_cal_d50.json", "closure_tune_cal_d50_path", "closure_tune_cal_d50_sha256", False),
        ):
            cp = arm_cal_dir / fname
            if cp.is_file():
                entry[path_k] = to_portable_path(cp, root=root)
                entry[sha_k] = sha256_file(cp)
            elif required:
                raise V2UnsealError(f"Missing required calibration file for {label}: {cp}")
        return entry

    ckpts_out: Dict[str, List[Dict[str, Any]]] = {}
    group_specs = (
        ("scry_v2_08b_3seed", "scry_v2_0_8b_seed_{s}", "scry_v2_08b_seed{s}", True),
        ("scry_v2_4b_3seed", "scry_v2_4b_seed_{s}", "scry_v2_4b_seed{s}", True),
        ("scry_v1_4b_3seed", "scry_v1_4b_seed_{s}", "scry_v1_4b_seed{s}", False),
        ("scry_v1_a4_08b_3seed", "scry_v1_rebal_0_8b_seed_{s}", "scry_v1_rebal_08b_seed{s}", False),
        ("scry_v1_pub_08b_3seed", "scry_v1_pub_0_8b_seed_{s}", "scry_v1_pub_08b_seed{s}", False),
    )
    for grp, ckpt_tpl, cal_tpl, has_set in group_specs:
        ckpts_out[grp] = [
            _hash_ckpt_entry(
                label=f"{grp[:-6]}_seed{s}",
                seed=s,
                ckpt_sub=ckpt_tpl.format(s=s),
                cal_sub=cal_tpl.format(s=s),
                require_set_head=has_set,
                require_d20_cal=True,
            )
            for s in (42, 43, 44)
        ]

    ckpts_out["additional_controls"] = [
        _hash_ckpt_entry(
            label="ensemble_08b_seed42",
            seed=42,
            ckpt_sub="scry_v2_0_8b_seed_42",
            cal_sub="ensemble_08b_seed42",
            require_set_head=True,
            require_d20_cal=True,
        ),
        _hash_ckpt_entry(
            label="ablation_fp32_master_v2_08b_seed42",
            seed=42,
            ckpt_sub="ablation_fp32_master_v2_0_8b_seed_42",
            cal_sub="ablation_fp32_master_v2_08b_seed42",
            require_set_head=True,
            require_d20_cal=False,
        ),
    ]

    ext_cals_out: Dict[str, Dict[str, str]] = {}
    for ext_arm in SEALED_EXTERNAL_CALIBRATION_ARMS:
        ext_p = cal_base / ext_arm / "closure_tune_cal_d20.json"
        if not ext_p.is_file():
            ext_p = resolve_packaged_calibration_path(root, f"results/v2_closure/{ext_arm}/closure_tune_cal_d20.json")
        if ext_p.is_file():
            ext_cals_out[ext_arm] = {
                "closure_tune_cal_d20_path": to_portable_path(ext_p, root=root),
                "closure_tune_cal_d20_sha256": sha256_file(ext_p),
            }
        elif ext_arm in ("qrranker_4b", "jina_v3_5"):
            raise V2UnsealError(
                f"Missing required external calibration closure_tune_cal_d20.json for {ext_arm}: {ext_p}"
            )

    pkg_runner_shas = {rel: sha256_file(root / rel) for rel in PACKAGED_RUNNER_CODE_PATHS}
    manifest_out: Dict[str, Any] = {
        "status": "PRE_UNSEAL_FROZEN_SINGLE_OPERATING_POINT_LOCK",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "closed_pool_exact_set_primary": tpl["closed_pool_exact_set_primary"],
        "open_corpus_sealed_varcard_primary": tpl["open_corpus_sealed_varcard_primary"],
        "confirmatory_hypotheses": tpl["confirmatory_hypotheses"],
        "packaged_runner_code_sha256": pkg_runner_shas,
        "checkpoints": ckpts_out,
        "external_calibrations": ext_cals_out,
        "v2_lock_hygiene": {
            "sealed_v2_2wiki_varcard_count": EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT,
            "sealed_v2_2wiki_varcard_sha256": EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256,
            "reserve_half2_count": EXPECTED_RESERVE_HALF2_COUNT,
            "reserve_half2_sha256": EXPECTED_RESERVE_HALF2_SHA256,
            "swe_verified_minus_lite_count": EXPECTED_SWE_SEALED_COUNT,
            "swe_verified_minus_lite_sha256": EXPECTED_SWE_SEALED_SHA256,
        },
    }
    _assert_no_candidates_key(manifest_out)
    out_p = _resolve_repo_path(root, str(out_path))
    _atomic_write_json(out_p, manifest_out)
    return manifest_out


def _validate_provided_unseal_receipt(
    verified_receipt: Dict[str, Any],
    root: Path,
    receipt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate an already-verified live unseal receipt dict and its persisted receipt file on disk."""
    if not isinstance(verified_receipt, dict) or verified_receipt.get("stage") != "v2_sealed_2wiki_varcard":
        raise V2UnsealError(f"Invalid verified_receipt stage: {(verified_receipt or {}).get('stage')!r}")
    if (
        verified_receipt.get("sealed_v2_2wiki_varcard_sha256") != EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256
        or int(verified_receipt.get("sealed_v2_2wiki_varcard_count", -1)) != EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT
    ):
        raise V2UnsealError("verified_receipt failed sealed_v2_2wiki_varcard count/SHA-256 validation")
    if (
        int(verified_receipt.get("reserve_half2_hits", -1)) != 0
        or int(verified_receipt.get("swe_verified_minus_lite_hits", -1)) != 0
    ):
        raise V2UnsealError("verified_receipt failed permanent reserve_half2 / SWE-bench 0-hit assertion")

    if receipt_path is not None:
        rec_p = _resolve_repo_path(root, str(receipt_path)).resolve()
    elif verified_receipt.get("receipt_file_path"):
        rec_p = resolve_receipt_file_path(verified_receipt["receipt_file_path"], repo_root=root)
    else:
        rec_p = (root / DEFAULT_UNSEAL_RECEIPT).resolve()

    if not rec_p.is_file():
        raise V2UnsealError(f"Verified unseal receipt file missing on disk: {rec_p}")
    try:
        disk_rec = json.loads(rec_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise V2UnsealError(f"Failed reading unseal receipt file {rec_p}: {exc}") from exc

    if (
        disk_rec.get("stage") != "v2_sealed_2wiki_varcard"
        or disk_rec.get("sealed_v2_2wiki_varcard_sha256") != EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256
        or disk_rec.get("manifest_sha256") != verified_receipt.get("manifest_sha256")
        or int(disk_rec.get("reserve_half2_hits", -1)) != 0
        or int(disk_rec.get("swe_verified_minus_lite_hits", -1)) != 0
    ):
        raise V2UnsealError(f"On-disk unseal receipt {rec_p} does not match verified_receipt!")

    out = dict(verified_receipt)
    out["receipt_file_path"] = str(rec_p)
    return out


def unseal_v2_sealed_varcard_open_corpus_bank(
    manifest_path: Optional[Path | str] = None,
    cache_path: Optional[Path] = None,
    receipt_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    verified_receipt: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Live-only unseal & build/load of deduplicated sealed_v2_2wiki_varcard (N=3,000) + 2Wiki-train bank.

    Matches load_2wiki_varcard_dev_open_corpus_bank identically:
      - verify_v2_unseal_lock(..., check_git_clean=True, write_receipt=True) MUST pass first (or verified_receipt validated on disk).
      - Selects only the 3,000 framolfese/2WikiMultihopQA["validation"] items in sealed_v2_2wiki_varcard_ids
        (1,500 comparison |Y+|=2 + 1,500 bridge_comparison |Y+|=4).
      - Inserts gold passages first before native distractors and 2Wiki-train, deduplicating via
        normalize_alnum_passage_key (dedup_mode = "norm_alnum_v1") and asserting
        len(set(gold_bank_indices)) == exp_len for every single item.
      - Checks for 0 hits on reserve_half2 and SWE-bench_Verified \\ Lite.
    """
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    if verified_receipt is not None:
        receipt = _validate_provided_unseal_receipt(verified_receipt, root=root, receipt_path=receipt_path)
    else:
        receipt = verify_v2_unseal_lock(
            manifest_path=manifest_path,
            repo_root=repo_root,
            check_git_clean=True,
            write_receipt=True,
            receipt_path=receipt_path,
        )
    v2_m = load_v2_split_manifest()
    sealed_ids: List[str] = list(v2_m["sealed_v2_2wiki_varcard_ids"])
    dev_vc_set = set(v2_m["2wiki_varcard_dev_ids"])
    assert_permanent_sealed_locks(sealed_ids, context="v2_unseal_sealed_varcard_manifest")

    target_p = (
        Path(cache_path)
        if cache_path is not None
        else (get_data_cache_dir("v2_sealed") / "sealed_v2_2wiki_varcard_bank.pt")
    )
    if target_p.exists():
        pkg = torch.load(target_p, map_location="cpu", weights_only=False)
        meta_ids = [str(m["item_id"]) for m in pkg["meta"]]
        assert_permanent_sealed_locks(meta_ids, context=f"v2_unseal_bank_cached:{target_p}")
        if (
            len(meta_ids) == EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT
            and sha256_id_list(meta_ids) == EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256
            and pkg.get("dedup_mode") == "norm_alnum_v1"
        ):
            pkg["unseal_receipt"] = receipt
            return pkg

    from datasets import load_dataset

    t0 = time.time()
    target_order = {iid: idx for idx, iid in enumerate(sealed_ids)}
    w2_hf = load_dataset("framolfese/2WikiMultihopQA")

    selected_rows: List[Tuple[int, Dict[str, Any]]] = []
    for ex in w2_hf["validation"]:
        iid = str(ex["id"])
        if iid in target_order:
            if iid in dev_vc_set:
                raise V2UnsealError(f"Split overlap with 2wiki_varcard_dev detected for {iid}")
            selected_rows.append((target_order[iid], ex))
    selected_rows.sort(key=lambda x: x[0])
    if len(selected_rows) != EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT:
        raise V2UnsealError(
            f"Expected {EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT} sealed_v2_2wiki_varcard rows, found {len(selected_rows)}"
        )
    assert_permanent_sealed_locks([str(ex["id"]) for _, ex in selected_rows], context="v2_unseal_bank_build")

    bank_passages: List[str] = []
    seen_norm: Dict[str, int] = {}
    seen_exact: Set[str] = set()
    n_collapsed_clones = 0

    def _add(t: str, txt: str) -> int:
        nonlocal n_collapsed_clones
        fp = format_passage(t, txt)
        nk = normalize_alnum_passage_key(fp)
        if nk not in seen_norm:
            seen_norm[nk] = len(bank_passages)
            bank_passages.append(fp)
            seen_exact.add(fp)
        elif fp not in seen_exact:
            seen_exact.add(fp)
            n_collapsed_clones += 1
        return seen_norm[nk]

    meta: List[Dict[str, Any]] = []
    distractor_buf: List[Tuple[str, str]] = []
    type_counts: Counter[str] = Counter()
    for _, ex in selected_rows:
        ctx = ex["context"]
        t_to_txt = {str(t).strip(): " ".join(s).strip() for t, s in zip(ctx["title"], ctx["sentences"])}
        sf_titles = [str(t).strip() for t in dict.fromkeys(ex["supporting_facts"]["title"]) if str(t).strip() in t_to_txt]
        qtype = str(ex["type"])
        type_counts[qtype] += 1
        exp_len = 2 if qtype == "comparison" else 4
        if len(sf_titles) != exp_len:
            raise V2UnsealError(f"Unexpected gold title count for {ex['id']} ({qtype}): {len(sf_titles)} != {exp_len}")
        gold_bank_indices = [_add(t, t_to_txt[t]) for t in sf_titles]
        if len(set(gold_bank_indices)) != exp_len:
            raise V2UnsealError(
                f"Normalized deduplication collapsed distinct gold passages for {ex['id']} ({qtype}): {gold_bank_indices}"
            )
        sf_set = set(sf_titles)
        for t, txt in t_to_txt.items():
            if t not in sf_set:
                distractor_buf.append((t, txt))
        ans = str(ex["answer"]).strip()
        meta.append(
            {
                "item_id": str(ex["id"]),
                "question_type": qtype,
                "question": str(ex["question"]).strip(),
                "answer": ans,
                "aliases": [ans],
                "answer_type": classify_answer_type(ans),
                "n_hops": len(gold_bank_indices),
                "gold_titles": sf_titles,
                "gold_bank_indices": gold_bank_indices,
            }
        )

    if int(type_counts.get("comparison", 0)) != 1500 or int(type_counts.get("bridge_comparison", 0)) != 1500:
        raise V2UnsealError(f"Unexpected sealed_v2_2wiki_varcard strata counts: {dict(type_counts)}")

    for t, txt in distractor_buf:
        _add(t, txt)
    sealed_ctx_len = len(bank_passages)

    train_start_idx = len(bank_passages)
    for ex in w2_hf["train"]:
        ctx = ex["context"]
        for t, s in zip(ctx["title"], ctx["sentences"]):
            _add(str(t).strip(), " ".join(s).strip())

    final_ids = [str(m["item_id"]) for m in meta]
    if sha256_id_list(final_ids) != EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256:
        raise V2UnsealError("Built sealed_v2_2wiki_varcard meta IDs failed SHA-256 verification!")
    assert_permanent_sealed_locks(final_ids, context="v2_unseal_bank_built")

    for m in meta:
        g_ids = [int(g) for g in m["gold_bank_indices"]]
        exp_len = 2 if m["question_type"] == "comparison" else 4
        if len(set(g_ids)) != exp_len or any(not (0 <= g < len(bank_passages)) for g in g_ids):
            raise V2UnsealError(f"Invalid gold_bank_indices for {m['item_id']}: {g_ids}")

    pkg = {
        "meta": meta,
        "bank_passages": bank_passages,
        "sealed_ctx_len": sealed_ctx_len,
        "train_start_idx": train_start_idx,
        "total_bank_len": len(bank_passages),
        "gold_coverage_pct": 100.0,
        "dedup_mode": "norm_alnum_v1",
        "n_collapsed_clones": int(n_collapsed_clones),
        "type_counts": dict(type_counts),
        "sealed_v2_2wiki_varcard_count": len(meta),
        "sealed_v2_2wiki_varcard_sha256": EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256,
        "unseal_receipt": receipt,
    }
    target_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = target_p.with_name(f".{target_p.name}.tmp.{os.getpid()}")
    torch.save(pkg, tmp_p)
    os.replace(tmp_p, target_p)
    print(
        f"[V2 SEALED VARCARD BANK BUILT] {len(bank_passages):,} passages (dedup_mode=norm_alnum_v1, "
        f"collapsed={n_collapsed_clones:,}) for N={len(meta)} (1500 |Y+|=2 + 1500 |Y+|=4) in {time.time() - t0:.1f}s -> {target_p}",
        flush=True,
    )
    return pkg


def unseal_v2_sealed_varcard_d20_pools(
    manifest_path: Optional[Path | str] = None,
    bank_pkg: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    target_k: int = 20,
    cache_path: Optional[Path] = None,
    receipt_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    verified_receipt: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Live-only unseal & build/load of deterministic closed d=20 pools for sealed_v2_2wiki_varcard (N=3,000).

    Matches scry/data/pools.py::load_2wiki_varcard_dev_pools identically (10 native paragraphs +
    10 hard BM25 non-gold distractors from 2Wiki-train).
    """
    from scry.data.pools import (
        _deterministic_rng,
        _finalize_item,
        _norm_para_key,
        _select_backfill_distractors,
        assert_constant_pool_size,
    )

    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    if verified_receipt is not None:
        receipt = _validate_provided_unseal_receipt(verified_receipt, root=root, receipt_path=receipt_path)
    else:
        receipt = verify_v2_unseal_lock(
            manifest_path=manifest_path,
            repo_root=repo_root,
            check_git_clean=True,
            write_receipt=True,
            receipt_path=receipt_path,
        )
    v2_m = load_v2_split_manifest()
    sealed_ids: List[str] = list(v2_m["sealed_v2_2wiki_varcard_ids"])
    assert_permanent_sealed_locks(sealed_ids, context="v2_unseal_d20_manifest")

    cpath = (
        Path(cache_path)
        if cache_path is not None
        else (get_data_cache_dir("v2_sealed") / f"sealed_v2_2wiki_varcard_k{target_k}_seed{seed}.json")
    )
    if cpath.exists():
        items = json.loads(cpath.read_text(encoding="utf-8"))
        ids = [str(it["item_id"]) for it in items]
        assert_permanent_sealed_locks(ids, context=f"v2_unseal_d20_cached:{cpath}")
        assert_constant_pool_size(items, expected_k=target_k, context="v2_unseal_d20_cached")
        if len(ids) == EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT and sha256_id_list(ids) == EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256:
            return items

    if bank_pkg is None:
        bank_pkg = unseal_v2_sealed_varcard_open_corpus_bank(
            manifest_path=manifest_path,
            receipt_path=receipt_path,
            repo_root=repo_root,
            verified_receipt=receipt,
        )

    from datasets import load_dataset

    meta_by_id = {str(m["item_id"]): m for m in bank_pkg["meta"]}
    target_order = {iid: idx for idx, iid in enumerate(sealed_ids)}
    ds_val = load_dataset("framolfese/2WikiMultihopQA")["validation"]
    raw_by_idx: Dict[int, Dict[str, Any]] = {}
    for ex in ds_val:
        iid = str(ex["id"])
        if iid in target_order:
            raw_by_idx[target_order[iid]] = ex
    if len(raw_by_idx) != len(sealed_ids):
        raise V2UnsealError(f"Expected {len(sealed_ids)} sealed_v2_2wiki_varcard rows, found {len(raw_by_idx)}")

    train_start = int(bank_pkg.get("train_start_idx", 0))
    train_passages = list(bank_pkg["bank_passages"][train_start:])
    bm25 = FastSparseBM25(train_passages, verbose=False)
    train_corpus = [
        {
            "title": (p.split(":", 1)[0].strip() if ":" in p else ""),
            "text": (p.split(":", 1)[1].strip() if ":" in p else p),
        }
        for p in train_passages
    ]

    items_out: List[Dict[str, Any]] = []
    for idx, iid in enumerate(sealed_ids):
        ex = raw_by_idx[idx]
        m = meta_by_id[iid]
        q_str = str(m["question"]).strip()
        qtype = str(m["question_type"])
        ctx = ex["context"]
        t_to_txt = {str(t).strip(): " ".join(s).strip() for t, s in zip(ctx["title"], ctx["sentences"])}
        gold_titles = list(m["gold_titles"])
        gold_title_to_hop = {t: h for h, t in enumerate(gold_titles)}
        gold_norm_set = {norm_title(t) for t in gold_titles}

        cands: List[Dict[str, Any]] = []
        existing_keys: Set[Tuple[str, str]] = set()
        for t, txt in t_to_txt.items():
            is_g = t in gold_title_to_hop
            existing_keys.add(_norm_para_key(t, txt))
            cands.append(
                {
                    "cid": f"{iid}_{norm_title(t)[:32]}",
                    "title": t,
                    "text": txt,
                    "formatted": format_passage(t, txt),
                    "is_gold": is_g,
                    "hop_idx": gold_title_to_hop.get(t),
                }
            )

        rng = _deterministic_rng(seed, iid)
        need = target_k - len(cands)
        if need > 0:
            extra = _select_backfill_distractors(
                question=q_str,
                need=need,
                existing_keys=existing_keys,
                forbidden_titles=gold_norm_set,
                forbidden_texts=set(),
                bm25=bm25,
                corpus=train_corpus,
                rng=rng,
            )
            cands.extend(extra)
        cands = cands[:target_k]
        rng.shuffle(cands)

        items_out.append(
            _finalize_item(
                item_id=iid,
                dataset="sealed_v2_2wiki_varcard",
                question=q_str,
                answer=str(m["answer"]),
                aliases=list(m.get("aliases") or [m["answer"]]),
                n_hops=len(gold_titles),
                candidates=cands,
                hop_bridge_info=[],
                dropout_mode="full",
                meta={
                    "question_type": qtype,
                    "gold_titles": gold_titles,
                    "gold_bank_indices": list(m["gold_bank_indices"]),
                },
            )
        )

    assert_permanent_sealed_locks([it["item_id"] for it in items_out], context="v2_unseal_d20_built")
    assert_constant_pool_size(items_out, expected_k=target_k, context="v2_unseal_d20_built")
    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = cpath.with_name(f".{cpath.name}.tmp.{os.getpid()}")
    tmp_p.write_text(json.dumps(items_out), encoding="utf-8")
    os.replace(tmp_p, cpath)
    return items_out
