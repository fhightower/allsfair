import json
import random

from ml import backend_bot
from ml.inference_artifact import (
    JsonInferencePolicy,
    build_json_inference_artifact,
    is_json_inference_artifact,
)


def _write_checkpoint(path: str) -> None:
    payload = {
        "alpha": 0.15,
        "gamma": 0.95,
        "q_table": {
            "state-1": {"a1b": 0.9, "a2b": 0.1},
            "state-2": {"b1c": 0.5, "b1e": 0.5},
            "state-empty": {},
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def test_build_json_inference_artifact_and_lookup(tmp_path):
    checkpoint_path = tmp_path / "policy.json"
    artifact_dir = tmp_path / "artifact"
    _write_checkpoint(str(checkpoint_path))

    manifest = build_json_inference_artifact(
        checkpoint_path=str(checkpoint_path),
        output_dir=str(artifact_dir),
        shard_count=4,
    )

    assert manifest["state_count"] == 2
    assert manifest["tie_state_count"] == 1
    assert is_json_inference_artifact(str(artifact_dir)) is True

    policy = JsonInferencePolicy(str(artifact_dir), shard_cache_size=2)
    assert policy.has_state("state-1") is True
    assert policy.has_state("state-empty") is False

    best = policy.best_action("state-1", ["a1b", "a2b"], rng=random.Random(7))
    assert best == "a1b"

    tied = policy.best_action("state-2", ["b1c", "b1e"], rng=random.Random(11))
    assert tied in {"b1c", "b1e"}


def test_backend_loads_json_inference_artifact(tmp_path):
    checkpoint_path = tmp_path / "policy.json"
    artifact_dir = tmp_path / "artifact"
    _write_checkpoint(str(checkpoint_path))

    build_json_inference_artifact(
        checkpoint_path=str(checkpoint_path),
        output_dir=str(artifact_dir),
        shard_count=4,
    )

    backend_bot._load_policy.cache_clear()
    policy = backend_bot._load_policy(str(artifact_dir))
    assert isinstance(policy, JsonInferencePolicy)
