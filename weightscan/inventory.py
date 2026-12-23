"""Offline inventories, sharded safetensors validation and exact hash manifests."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from .formats import MAX_HEADER_BYTES, ResourceLimit, parse_file, unique_object

MANIFEST_SCHEMA = "weightscan-manifest-1"


def read_json(path, max_bytes=MAX_HEADER_BYTES):
    if path.stat().st_size > max_bytes:
        raise ResourceLimit("manifest/index exceeds header byte budget")
    with path.open("rb") as f:
        return json.loads(f.read(max_bytes + 1), object_pairs_hook=unique_object)


def resolve_member(root, name):
    if not isinstance(name, str) or not name or "\\" in name or "\0" in name:
        raise ValueError("manifest/index path must be a nonempty relative POSIX path")
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or ":" in name:
        raise ValueError(f"unsafe manifest/index path: {name!r}")
    root = root.resolve()
    path = (root / str(relative)).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"manifest/index path escapes root: {name!r}") from exc
    if not path.is_file():
        raise ValueError(f"missing manifest/index member: {name!r}")
    return path


def resolve_shards(index_path, max_header_bytes=MAX_HEADER_BYTES):
    index = read_json(index_path, max_header_bytes)
    if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
        raise ValueError("safetensors index requires a weight_map object")
    mapping = index["weight_map"]
    if not mapping:
        raise ValueError("safetensors shard index has no tensors")
    expected = {}
    for tensor_name, filename in mapping.items():
        path = resolve_member(index_path.parent, filename)
        if not path.name.endswith(".safetensors"):
            raise ValueError("shard index must reference safetensors files")
        expected.setdefault(path, set()).add(tensor_name)
    total_size = 0
    for path, names in expected.items():
        parsed = parse_file(path, max_header_bytes)
        if parsed.format != "safetensors" or {t.name for t in parsed.tensors} != names:
            raise ValueError(f"shard tensor names disagree with index: {path.name!r}")
        total_size += sum(t.nbytes for t in parsed.tensors)
    metadata = index.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("shard index metadata must be an object")
    if "total_size" in metadata and (type(metadata["total_size"]) is not int or metadata["total_size"] != total_size):
        raise ValueError("shard index total_size does not match tensor bytes")
    return sorted(expected)


def discover(target, max_header_bytes=MAX_HEADER_BYTES):
    """Return root, model members and required indexes; symlinks cannot escape root."""
    target = Path(target).resolve()
    if target.is_file():
        if target.name.endswith(".safetensors.index.json"):
            return target.parent, resolve_shards(target, max_header_bytes), [target]
        return target.parent, [target], []
    if not target.is_dir():
        raise ValueError(f"inventory target does not exist: {str(target)!r}")
    files, indexes = set(), []
    for candidate in target.rglob("*"):
        if candidate.name.endswith(".safetensors.index.json"):
            path = resolve_member(target, candidate.relative_to(target).as_posix())
            files.update(resolve_shards(path, max_header_bytes))
            indexes.append(path)
        elif candidate.suffix.lower() in (".safetensors", ".gguf"):
            files.add(resolve_member(target, candidate.relative_to(target).as_posix()))
        if len(files) + len(indexes) > 100_000:
            raise ResourceLimit("inventory file count limit exceeded")
    if not files:
        raise ValueError("inventory contains no supported model files")
    return target, sorted(files), sorted(indexes)


def validate_manifest(manifest, root):
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != MANIFEST_SCHEMA
            or manifest.get("analysis_status") != "complete"
            or not isinstance(manifest.get("files"), list) or not manifest["files"]):
        raise ValueError("invalid or incomplete weightscan manifest")
    members, paths = [], set()
    for entry in manifest["files"]:
        if not isinstance(entry, dict):
            raise ValueError("manifest file entry must be an object")
        name, digest, size = entry.get("path"), entry.get("sha256"), entry.get("size_bytes")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or type(size) is not int or size < 0):
            raise ValueError("manifest requires file sizes and lowercase SHA-256 hashes")
        path = resolve_member(root, name)
        if path in paths:
            raise ValueError("manifest contains duplicate file paths")
        paths.add(path)
        members.append((path, entry))
    return members
