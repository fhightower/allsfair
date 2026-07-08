#!/usr/bin/env bash
set -euo pipefail

DEFAULT_BUCKET="allsfair-ml-checkpoints"
DEFAULT_PREFIX="checkpoints"
DEFAULT_LOCAL_DIR="checkpoints"

BUCKET="${ML_CHECKPOINT_GCS_BUCKET:-$DEFAULT_BUCKET}"
PREFIX="${ML_CHECKPOINT_GCS_PREFIX:-$DEFAULT_PREFIX}"
LOCAL_DIR="${1:-$DEFAULT_LOCAL_DIR}"
DELETE_REMOTE=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  ./scripts/sync_checkpoints_to_gcs.sh [LOCAL_DIR] [--bucket BUCKET] [--prefix PREFIX] [--delete-remote] [--dry-run]

Examples:
  ./scripts/sync_checkpoints_to_gcs.sh
  ./scripts/sync_checkpoints_to_gcs.sh checkpoints --bucket allsfair-ml-checkpoints --prefix checkpoints
  ./scripts/sync_checkpoints_to_gcs.sh checkpoints --delete-remote
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bucket)
      BUCKET="$2"
      shift 2
      ;;
    --prefix)
      PREFIX="$2"
      shift 2
      ;;
    --delete-remote)
      DELETE_REMOTE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      LOCAL_DIR="$1"
      shift
      ;;
  esac
done

if ! command -v gcloud >/dev/null 2>&1; then
  echo "gcloud is required. Install the Google Cloud CLI first." >&2
  exit 1
fi

if [[ ! -d "$LOCAL_DIR" ]]; then
  echo "Local directory does not exist: $LOCAL_DIR" >&2
  exit 1
fi

DESTINATION="gs://${BUCKET}/${PREFIX#/}"
CMD=(gcloud storage rsync "$LOCAL_DIR" "$DESTINATION" --recursive)

if [[ "$DELETE_REMOTE" -eq 1 ]]; then
  CMD+=(--delete-unmatched-destination-objects)
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  CMD+=(--dry-run)
fi

echo "Syncing ${LOCAL_DIR} -> ${DESTINATION}"
printf 'Running:'
printf ' %q' "${CMD[@]}"
printf '\n'
"${CMD[@]}"
