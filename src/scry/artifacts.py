from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from scry.config import (
    get_artifacts_dir,
    get_frozen_results_dir,
    get_scry_results_dir,
    load_json_artifact,
    sha256_file,
)


def unpack_columnar_items(
    packed: Any,
    shared_item_ids: Dict[str, List[str]],
) -> List[Dict[str, Any]]:
    # Expand compact columnar bundles (_const broadcasts and _ref shared ID tables) into row dicts.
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


class ScryBundle:
    def __init__(self, payload: Dict[str, Any]) -> None:
        self._shared: Dict[str, List[str]] = payload.get("shared_item_ids") or {}
        self._files: Dict[str, Any] = payload.get("files") or {}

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

    def get_doc(self, key: str) -> Dict[str, Any]:
        doc = dict(self._files[key])
        for field in ("items", "records", "per_item"):
            if field in doc and isinstance(doc[field], dict) and "cols" in doc[field]:
                doc[field] = unpack_columnar_items(doc[field], self._shared)
        return doc


def load_scry_bundle(bundle_name: str, optional: bool = False) -> Optional[ScryBundle]:
    p = get_scry_results_dir() / f"{bundle_name}.json.gz"
    if not p.exists():
        if optional:
            return None
        raise FileNotFoundError(f"Scry result bundle not found: {p}")
    with gzip.open(p, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    return ScryBundle(payload)


def load_gold_answers() -> Dict[str, Dict[str, List[str]]]:
    p = get_scry_results_dir() / "gold_answers.json.gz"
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def load_frozen_result(rel_path: str) -> Any:
    return load_json_artifact(get_frozen_results_dir() / rel_path)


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
        "schema": "scry_sha256_manifest_v1",
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }
    (art / "SHA256SUMS.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
