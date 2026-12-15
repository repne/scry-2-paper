from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from scry.config import (
    get_artifacts_dir,
    get_v2_results_dir,
    get_v21_results_dir,
    sha256_file,
)


def pack_columnar_items(
    items: List[Dict[str, Any]],
    shared_item_ids: Optional[Dict[str, List[str]]] = None,
    id_ref_key: Optional[str] = None,
) -> Dict[str, Any]:
    if not items:
        return {"n": 0, "cols": {}}
    n = len(items)
    keys = list(items[0].keys())
    cols: Dict[str, Any] = {}
    for k in keys:
        vals = [it.get(k) for it in items]
        if (
            k == "item_id"
            and id_ref_key is not None
            and shared_item_ids is not None
            and shared_item_ids.get(id_ref_key) == vals
        ):
            cols[k] = {"_ref": id_ref_key}
        elif n > 1 and all(v == vals[0] for v in vals[1:]) and not isinstance(vals[0], (list, dict)):
            cols[k] = {"_const": vals[0]}
        else:
            cols[k] = vals
    return {"n": n, "cols": cols}


def unpack_columnar_items(
    packed: Any,
    shared_item_ids: Dict[str, List[str]],
) -> List[Dict[str, Any]]:
    if isinstance(packed, list):
        return packed
    if not isinstance(packed, dict):
        return []
    if "raw_items" in packed:
        return list(packed["raw_items"])
    n = int(packed.get("n", 0))
    cols = packed.get("cols") or {}
    if n == 0:
        return []

    expanded: Dict[str, List[Any]] = {}
    for k, v in cols.items():
        if isinstance(v, dict) and "_const" in v:
            expanded[k] = [v["_const"]] * n
        elif isinstance(v, dict) and "_ref" in v:
            expanded[k] = shared_item_ids[v["_ref"]]
        else:
            expanded[k] = v

    keys = list(expanded.keys())
    return [{k: expanded[k][i] for k in keys} for i in range(n)]


class V2Bundle:
    def __init__(self, payload: Dict[str, Any]) -> None:
        self._shared: Dict[str, List[str]] = payload.get("shared_item_ids") or {}
        self._files: Dict[str, Any] = payload.get("files") or {}
        self._meta: Dict[str, Any] = payload.get("meta") or {}

    @property
    def meta(self) -> Dict[str, Any]:
        return self._meta

    @property
    def shared_item_ids(self) -> Dict[str, List[str]]:
        return self._shared

    def keys(self) -> List[str]:
        return list(self._files.keys())

    def __contains__(self, key: str) -> bool:
        return key in self._files

    def get_raw(self, key: str) -> Dict[str, Any]:
        return self._files[key]

    def get_summary(self, key: str) -> Dict[str, Any]:
        return self._files[key].get("summary") or {}

    def get_items(self, key: str, field: str = "items") -> List[Dict[str, Any]]:
        doc = self._files[key]
        if field not in doc:
            for alt in ("items", "records", "per_item"):
                if alt in doc:
                    field = alt
                    break
        return unpack_columnar_items(doc.get(field), self._shared)


def load_v2_bundle(bundle_name: str, optional: bool = False) -> Optional[V2Bundle]:
    p = get_v2_results_dir() / f"{bundle_name}.json.gz"
    if not p.exists():
        if optional:
            return None
        raise FileNotFoundError(f"Scry v2 result bundle not found: {p}")
    with gzip.open(p, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    return V2Bundle(payload)


def load_v21_bundle(bundle_name: str, optional: bool = False) -> Optional[Dict[str, Any]]:
    p = get_v21_results_dir() / f"{bundle_name}.json.gz"
    if not p.exists():
        if optional:
            return None
        raise FileNotFoundError(f"Scry v2.1 result bundle not found: {p}")
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def load_gold_answers() -> Dict[str, Dict[str, List[str]]]:
    p = get_v2_results_dir() / "gold_answers.json.gz"
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def generate_sha256_manifest(artifacts_dir: Optional[Path] = None) -> Dict[str, Any]:
    art = artifacts_dir or get_artifacts_dir()
    files: Dict[str, Dict[str, Any]] = {}
    total_bytes = 0
    for p in sorted(art.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(art).as_posix()
        if rel == "SHA256SUMS.json":
            continue
        sz = p.stat().st_size
        files[rel] = {"sha256": sha256_file(p), "bytes": sz}
        total_bytes += sz

    manifest = {
        "schema": "scry_v2_sha256_manifest_v1",
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }
    (art / "SHA256SUMS.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
