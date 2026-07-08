import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

ARTIFACT_VERSION = 1
MANIFEST_FILE_NAME = "manifest.json"
SHARDS_DIR_NAME = "shards"


def _state_to_shard(state_key: str, shard_count: int) -> int:
    digest = hashlib.sha256(state_key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big")
    return bucket % shard_count


def _best_actions(action_map: dict[str, Any]) -> list[str]:
    if not action_map:
        return []
    max_q = max(float(v) for v in action_map.values())
    return sorted([action for action, q in action_map.items() if float(q) == max_q])


def build_json_inference_artifact(
    checkpoint_path: str,
    output_dir: str,
    shard_count: int = 256,
) -> dict[str, Any]:
    if shard_count <= 0:
        msg = "shard_count must be > 0"
        raise ValueError(msg)

    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        msg = f"Checkpoint not found: {checkpoint_path}"
        raise FileNotFoundError(msg)

    out_dir = Path(output_dir)
    shards_dir = out_dir / SHARDS_DIR_NAME
    shards_dir.mkdir(parents=True, exist_ok=True)

    with open(checkpoint, encoding="utf-8") as f:
        payload = json.load(f)

    q_table = payload.get("q_table", {})
    if not isinstance(q_table, dict):
        msg = "checkpoint payload missing object q_table"
        raise ValueError(msg)

    shard_data: list[dict[str, str | list[str]]] = [dict() for _ in range(shard_count)]
    state_count = 0
    tie_state_count = 0

    for state_key, action_map in q_table.items():
        if not isinstance(state_key, str) or not isinstance(action_map, dict):
            continue
        best = _best_actions(action_map)
        if not best:
            continue

        shard_idx = _state_to_shard(state_key, shard_count)
        if len(best) == 1:
            shard_data[shard_idx][state_key] = best[0]
        else:
            shard_data[shard_idx][state_key] = best
            tie_state_count += 1
        state_count += 1

    shard_files: list[str] = []
    for shard_idx, data in enumerate(shard_data):
        shard_name = f"{shard_idx:03d}.json"
        shard_path = shards_dir / shard_name
        with open(shard_path, "w", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"), sort_keys=True)
        shard_files.append(str(Path(SHARDS_DIR_NAME) / shard_name))

    manifest = {
        "artifact_version": ARTIFACT_VERSION,
        "format": "allsfair-best-action-sharded-json-v1",
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_bytes": checkpoint.stat().st_size,
        "state_count": state_count,
        "tie_state_count": tie_state_count,
        "shard_count": shard_count,
        "shard_files": shard_files,
    }
    with open(out_dir / MANIFEST_FILE_NAME, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    return manifest


class JsonInferencePolicy:
    """Lazily loads sharded JSON best-action maps for low-memory inference."""

    def __init__(self, artifact_path: str, shard_cache_size: int = 4):
        self.artifact_dir = _resolve_artifact_dir(artifact_path)
        self.manifest = _load_manifest(self.artifact_dir)
        self.shard_count = int(self.manifest["shard_count"])
        if self.shard_count <= 0:
            msg = "Invalid shard_count in manifest"
            raise ValueError(msg)

        self.shard_files = list(self.manifest["shard_files"])
        if len(self.shard_files) != self.shard_count:
            msg = "Manifest shard_count does not match shard_files length"
            raise ValueError(msg)

        self.shard_cache_size = max(1, int(shard_cache_size))
        self._cache: OrderedDict[int, dict[str, str | list[str]]] = OrderedDict()

    def _load_shard(self, shard_idx: int) -> dict[str, str | list[str]]:
        cached = self._cache.get(shard_idx)
        if cached is not None:
            self._cache.move_to_end(shard_idx)
            return cached

        shard_rel = self.shard_files[shard_idx]
        shard_path = self.artifact_dir / shard_rel
        with open(shard_path, encoding="utf-8") as f:
            shard = json.load(f)
        if not isinstance(shard, dict):
            msg = f"Invalid shard payload: {shard_path}"
            raise ValueError(msg)

        self._cache[shard_idx] = shard
        self._cache.move_to_end(shard_idx)
        while len(self._cache) > self.shard_cache_size:
            self._cache.popitem(last=False)
        return shard

    def _get_entry(self, state_key: str) -> str | list[str] | None:
        shard_idx = _state_to_shard(state_key, self.shard_count)
        shard = self._load_shard(shard_idx)
        value = shard.get(state_key)
        if isinstance(value, str):
            return value
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return value
        return None

    def has_state(self, state_key: str) -> bool:
        return self._get_entry(state_key) is not None

    def best_action(self, state_key: str, legal_action_keys: list[str], rng) -> str:
        if not legal_action_keys:
            msg = "No legal actions available"
            raise ValueError(msg)

        entry = self._get_entry(state_key)
        if entry is None:
            msg = f"State not found in inference artifact: {state_key}"
            raise KeyError(msg)

        legal = set(legal_action_keys)
        if isinstance(entry, str):
            if entry in legal:
                return entry
            msg = f"Stored best action is not legal for state: {state_key}"
            raise KeyError(msg)

        candidates = [action for action in entry if action in legal]
        if not candidates:
            msg = f"No stored best actions are legal for state: {state_key}"
            raise KeyError(msg)
        return rng.choice(candidates)


def _resolve_artifact_dir(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_dir():
        return candidate
    if candidate.is_file() and candidate.name == MANIFEST_FILE_NAME:
        return candidate.parent
    msg = f"Inference artifact path is not a directory or manifest: {path}"
    raise FileNotFoundError(msg)


def _load_manifest(artifact_dir: Path) -> dict[str, Any]:
    manifest_path = artifact_dir / MANIFEST_FILE_NAME
    if not manifest_path.exists():
        msg = f"Missing inference artifact manifest: {manifest_path}"
        raise FileNotFoundError(msg)

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    if not isinstance(manifest, dict):
        msg = f"Invalid manifest format: {manifest_path}"
        raise ValueError(msg)
    if manifest.get("artifact_version") != ARTIFACT_VERSION:
        msg = f"Unsupported artifact version: {manifest.get('artifact_version')}"
        raise ValueError(msg)
    if manifest.get("format") != "allsfair-best-action-sharded-json-v1":
        msg = f"Unsupported artifact format: {manifest.get('format')}"
        raise ValueError(msg)
    return manifest


def is_json_inference_artifact(path: str) -> bool:
    try:
        _load_manifest(_resolve_artifact_dir(path))
    except (FileNotFoundError, ValueError):
        return False
    return True
