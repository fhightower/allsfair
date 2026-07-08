from urllib.parse import unquote

import ml.checkpoint_store as checkpoint_store


class FakeResponse:
    def __init__(self, payload=None, content=b"", status_code=200):
        self._payload = payload
        self._content = content
        self.status_code = status_code

    def json(self):
        if self._payload is None:
            raise ValueError("No JSON payload")
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            msg = f"HTTP {self.status_code}"
            raise RuntimeError(msg)

    def iter_content(self, chunk_size=1024 * 1024):
        del chunk_size
        if self._content:
            yield self._content


class FakeSession:
    def __init__(self, list_payload, blob_payloads):
        self._list_payload = list_payload
        self._blob_payloads = blob_payloads
        self.calls = []

    def get(self, url, params=None, timeout=None, stream=False):
        self.calls.append({"url": url, "params": params, "timeout": timeout, "stream": stream})
        if url.endswith("/o"):
            return FakeResponse(payload=self._list_payload)

        encoded_name = url.split("/o/", 1)[1]
        blob_name = unquote(encoded_name)
        generation = str((params or {}).get("generation", "0"))
        payload = self._blob_payloads[(blob_name, generation)]
        return FakeResponse(content=payload)


def _reset_cache():
    checkpoint_store.clear_checkpoint_cache()
    checkpoint_store._authorized_session.cache_clear()


def test_resolve_latest_checkpoint_path_uses_default_when_gcs_not_configured(monkeypatch):
    _reset_cache()
    monkeypatch.delenv("ML_CHECKPOINT_GCS_URI", raising=False)
    monkeypatch.delenv("ML_CHECKPOINT_GCS_BUCKET", raising=False)

    resolved = checkpoint_store.resolve_latest_checkpoint_path("checkpoints/local.json")

    assert resolved == "checkpoints/local.json"


def test_resolve_latest_checkpoint_path_downloads_latest_blob(monkeypatch, tmp_path):
    _reset_cache()
    monkeypatch.setenv("ML_CHECKPOINT_GCS_BUCKET", "allsfair-ml-checkpoints")
    monkeypatch.setenv("ML_CHECKPOINT_GCS_PREFIX", "checkpoints/")
    monkeypatch.setenv("ML_CHECKPOINT_GCS_REFRESH_SECONDS", "3600")
    monkeypatch.setenv("ML_CHECKPOINT_CACHE_DIR", str(tmp_path))

    session = FakeSession(
        list_payload={
            "items": [
                {
                    "name": "checkpoints/tabular_q_v1.json",
                    "generation": "1",
                    "updated": "2026-02-27T00:00:00.000Z",
                },
                {
                    "name": "checkpoints/tabular_q_v2.json",
                    "generation": "2",
                    "updated": "2026-02-27T01:00:00.000Z",
                },
            ]
        },
        blob_payloads={("checkpoints/tabular_q_v2.json", "2"): b'{"alpha":0.15}'},
    )
    monkeypatch.setattr(checkpoint_store, "_authorized_session", lambda: session)

    resolved = checkpoint_store.resolve_latest_checkpoint_path("checkpoints/local.json")

    assert resolved.endswith("checkpoints__tabular_q_v2.json.2")
    assert tmp_path.joinpath("checkpoints__tabular_q_v2.json.2").read_text() == '{"alpha":0.15}'
    assert len(session.calls) == 2

    resolved_again = checkpoint_store.resolve_latest_checkpoint_path("checkpoints/local.json")
    assert resolved_again == resolved
    assert len(session.calls) == 2


def test_resolve_latest_checkpoint_path_falls_back_when_gcs_call_fails(monkeypatch):
    _reset_cache()
    monkeypatch.setenv("ML_CHECKPOINT_GCS_BUCKET", "allsfair-ml-checkpoints")

    def _raise():
        raise RuntimeError("boom")

    monkeypatch.setattr(checkpoint_store, "_authorized_session", _raise)

    resolved = checkpoint_store.resolve_latest_checkpoint_path("checkpoints/local.json")

    assert resolved == "checkpoints/local.json"
