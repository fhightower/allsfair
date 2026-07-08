import logging
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import quote

LOGGER = logging.getLogger(__name__)

GCS_READ_SCOPE = "https://www.googleapis.com/auth/devstorage.read_only"
GCS_API_BASE_URL = "https://storage.googleapis.com/storage/v1"


@dataclass
class _CheckpointCache:
    checked_at_epoch: float = 0.0
    local_path: str | None = None
    blob_name: str | None = None
    blob_generation: str | None = None


_CACHE = _CheckpointCache()


def _refresh_seconds() -> float:
    value = os.environ.get("ML_CHECKPOINT_GCS_REFRESH_SECONDS", "30").strip()
    try:
        parsed = float(value)
    except ValueError:
        return 30.0
    return max(parsed, 0.0)


def _parse_gcs_uri(uri: str) -> tuple[str, str] | None:
    if not uri.startswith("gs://"):
        return None
    parts = uri[5:].split("/", 1)
    bucket = parts[0].strip()
    if not bucket:
        return None
    prefix = ""
    if len(parts) > 1:
        prefix = parts[1].strip()
    return bucket, prefix


def _gcs_source_from_env() -> tuple[str, str] | None:
    uri = os.environ.get("ML_CHECKPOINT_GCS_URI", "").strip()
    if uri:
        parsed = _parse_gcs_uri(uri)
        if parsed is not None:
            return parsed

    bucket = os.environ.get("ML_CHECKPOINT_GCS_BUCKET", "").strip()
    if not bucket:
        return None
    prefix = os.environ.get("ML_CHECKPOINT_GCS_PREFIX", "checkpoints/").strip()
    return bucket, prefix


def _cache_dir() -> Path:
    cache_root = os.environ.get("ML_CHECKPOINT_CACHE_DIR", "/tmp/allsfair_checkpoints").strip()
    path = Path(cache_root)
    path.mkdir(parents=True, exist_ok=True)
    return path


@lru_cache(maxsize=1)
def _authorized_session():
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, _ = google.auth.default(scopes=[GCS_READ_SCOPE])
    return AuthorizedSession(credentials)


def _list_checkpoint_objects(session: Any, bucket: str, prefix: str) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    page_token: str | None = None
    while True:
        params: dict[str, str] = {
            "fields": "items(name,generation,updated),nextPageToken",
        }
        if prefix:
            params["prefix"] = prefix
        if page_token:
            params["pageToken"] = page_token

        response = session.get(
            f"{GCS_API_BASE_URL}/b/{bucket}/o",
            params=params,
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        objects.extend(payload.get("items", []))
        page_token = payload.get("nextPageToken")
        if not page_token:
            return objects


def _latest_checkpoint_object(objects: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [obj for obj in objects if obj.get("name", "").endswith(".json")]
    if not candidates:
        return None

    def _sort_key(obj: dict[str, Any]) -> tuple[str, int, str]:
        updated = str(obj.get("updated", ""))
        generation_raw = obj.get("generation", "0")
        try:
            generation = int(generation_raw)
        except (TypeError, ValueError):
            generation = 0
        name = str(obj.get("name", ""))
        return updated, generation, name

    return max(candidates, key=_sort_key)


def _download_checkpoint(session: Any, bucket: str, obj: dict[str, Any], cache_dir: Path) -> tuple[str, str, str]:
    name = str(obj["name"])
    generation = str(obj.get("generation", "0"))
    safe_name = name.replace("/", "__")
    local_path = cache_dir / f"{safe_name}.{generation}"
    if local_path.exists():
        return str(local_path), name, generation

    encoded_name = quote(name, safe="")
    response = session.get(
        f"{GCS_API_BASE_URL}/b/{bucket}/o/{encoded_name}",
        params={"alt": "media", "generation": generation},
        timeout=30,
        stream=True,
    )
    response.raise_for_status()
    with open(local_path, "wb") as out_file:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                out_file.write(chunk)
    return str(local_path), name, generation


def clear_checkpoint_cache() -> None:
    _CACHE.checked_at_epoch = 0.0
    _CACHE.local_path = None
    _CACHE.blob_name = None
    _CACHE.blob_generation = None


def resolve_latest_checkpoint_path(default_checkpoint_path: str) -> str:
    source = _gcs_source_from_env()
    if source is None:
        return default_checkpoint_path

    now = time.time()
    if _CACHE.local_path and (now - _CACHE.checked_at_epoch) < _refresh_seconds():
        return _CACHE.local_path

    bucket, prefix = source
    try:
        session = _authorized_session()
        objects = _list_checkpoint_objects(session, bucket, prefix)
        latest = _latest_checkpoint_object(objects)
        _CACHE.checked_at_epoch = now
        if latest is None:
            return _CACHE.local_path or default_checkpoint_path

        latest_name = str(latest.get("name", ""))
        latest_generation = str(latest.get("generation", "0"))
        if (
            _CACHE.local_path
            and _CACHE.blob_name == latest_name
            and _CACHE.blob_generation == latest_generation
        ):
            return _CACHE.local_path

        local_path, blob_name, blob_generation = _download_checkpoint(
            session,
            bucket,
            latest,
            _cache_dir(),
        )
        _CACHE.local_path = local_path
        _CACHE.blob_name = blob_name
        _CACHE.blob_generation = blob_generation
        return local_path
    except Exception as exc:
        LOGGER.warning("Failed to refresh ML checkpoint from GCS: %s", exc)
        return _CACHE.local_path or default_checkpoint_path
