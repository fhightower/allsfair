#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from ml.inference_artifact import build_json_inference_artifact


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a sharded JSON inference artifact from a full training checkpoint. "
            "The artifact stores best actions per state and is loaded lazily at runtime."
        )
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to source checkpoint JSON (for example checkpoints/tabular_q_v1.json)",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for artifact files (manifest + shards/)",
    )
    parser.add_argument(
        "--shards",
        type=int,
        default=256,
        help="Number of JSON shards to write (default: 256)",
    )
    args = parser.parse_args()

    manifest = build_json_inference_artifact(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        shard_count=args.shards,
    )

    out_dir = Path(args.output_dir)
    manifest_path = out_dir / "manifest.json"
    total_bytes = sum(
        p.stat().st_size
        for p in out_dir.rglob("*")
        if p.is_file()
    )
    summary = {
        "artifact_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "source_checkpoint_bytes": manifest["source_checkpoint_bytes"],
        "artifact_total_bytes": total_bytes,
        "state_count": manifest["state_count"],
        "tie_state_count": manifest["tie_state_count"],
        "shard_count": manifest["shard_count"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
