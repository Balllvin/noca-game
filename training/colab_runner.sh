#!/usr/bin/env bash
# Strictly sequential Colab GPU launcher for NOCA Game.
# Hard rules enforced:
#   - Zero local Mac Metal policy inference/training/RL rollouts.
#   - Single sequential `colab` CLI invocation via fcntl lock in colab_serial.py.
#   - Uploads <= 28 MB, downloads <= 100 MB.
#   - Never runs `colab usage` or `colab sessions`.
#   - Mandatory Pre-RL Gold Round-Trip Verifier CI gate before any RL wave.
#   - Mandatory durable HF `.jsonl.gz` + SHA-256 archival receipt before deleting staging.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SERIAL_PY="${SCRIPT_DIR}/colab_serial.py"
GOLD_CI_PY="${SCRIPT_DIR}/gold_roundtrip_ci.py"
RECEIPTS="${REPO_ROOT}/training/runs/colab_receipts.jsonl"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage:
  colab_runner.sh [--dry-run] upload <local_path> <remote_path>
  colab_runner.sh [--dry-run] download <remote_path> <local_path> [expected_bytes]
  colab_runner.sh [--dry-run] pre-rl-gate
  colab_runner.sh [--dry-run] delete-staged <local_jsonl_gz> <archival_receipt_json>
  colab_runner.sh [--dry-run] launch-wave <session> <wave_manifest_json> <stage_id>
EOF
}

if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi

CMD="${1:-}"
shift || true

MAX_UP=$((28 * 1024 * 1024))
MAX_DOWN=$((100 * 1024 * 1024))

run_guard() {
  local extra=()
  if [[ "$DRY_RUN" -eq 1 ]]; then
    extra+=(--dry-run)
  fi
  python3 "${SERIAL_PY}" run "${extra[@]}" --receipt "${RECEIPTS}" "$@"
}

case "$CMD" in
  upload)
    LOCAL_PATH="${1:?local_path required}"
    REMOTE_PATH="${2:?remote_path required}"
    if [[ ! -f "$LOCAL_PATH" ]]; then
      echo "ERROR: missing local file: $LOCAL_PATH" >&2
      exit 2
    fi
    SIZE="$(stat -f%z "$LOCAL_PATH" 2>/dev/null || stat -c%s "$LOCAL_PATH")"
    if (( SIZE > MAX_UP )); then
      echo "ERROR: upload size ${SIZE} exceeds 28 MB limit (${MAX_UP} bytes)" >&2
      exit 2
    fi
    run_guard -- upload "$LOCAL_PATH" "$REMOTE_PATH"
    ;;
  download)
    REMOTE_PATH="${1:?remote_path required}"
    LOCAL_PATH="${2:?local_path required}"
    EXPECTED_BYTES="${3:-0}"
    if (( EXPECTED_BYTES > MAX_DOWN )); then
      echo "ERROR: expected download ${EXPECTED_BYTES} exceeds 100 MB limit (${MAX_DOWN} bytes)" >&2
      exit 2
    fi
    if (( EXPECTED_BYTES > 0 )); then
      python3 "${SERIAL_PY}" run $([[ "$DRY_RUN" -eq 1 ]] && echo --dry-run) --receipt "${RECEIPTS}" --expected-download-bytes "$EXPECTED_BYTES" -- download "$REMOTE_PATH" "$LOCAL_PATH"
    else
      run_guard -- download "$REMOTE_PATH" "$LOCAL_PATH"
    fi
    ;;
  pre-rl-gate)
    echo "Running mandatory Pre-RL Gold Round-Trip Verifier CI gate on CPU..."
    python3 "${GOLD_CI_PY}"
    ;;
  delete-staged)
    SHARD="${1:?local .jsonl.gz shard required}"
    ARCH_RECEIPT="${2:?archival receipt json required}"
    python3 "${SERIAL_PY}" delete-staged --shard "$SHARD" --receipt "$ARCH_RECEIPT"
    ;;
  launch-wave)
    SESSION="${1:?colab session id required}"
    MANIFEST="${2:?wave manifest json required}"
    STAGE_ID="${3:?stage id required}"
    if [[ "$STAGE_ID" == rl_* || "$STAGE_ID" == *"grpo"* ]]; then
      echo "RL stage detected (${STAGE_ID}): enforcing mandatory pre-RL gold round-trip CI gate..."
      python3 "${GOLD_CI_PY}"
    fi
    if [[ "$STAGE_ID" == *"polish_sft"* || "$STAGE_ID" == *"post_rl_sft"* ]]; then
      echo "ERROR: post-RL SFT polish is strictly prohibited (NOCA 1.2 -20 tasks, p=0.0187)." >&2
      exit 2
    fi
    echo "Verified wave=${STAGE_ID} manifest=${MANIFEST} session=${SESSION} dry_run=${DRY_RUN}"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "DRY_RUN: would execute remote stage ${STAGE_ID} sequentially via colab exec -s ${SESSION} --timeout 0"
      exit 0
    fi
    python3 - <<PY | run_guard -- exec -s "${SESSION}" --timeout 0
import json
from pathlib import Path
m = json.loads(Path("${MANIFEST}").read_text())
stage = next(s for s in m["stages"] if s["id"] == "${STAGE_ID}")
print(stage["remote_command_python"])
PY
    ;;
  usage|sessions)
    echo "ERROR: colab ${CMD} is strictly forbidden." >&2
    exit 2
    ;;
  *)
    usage
    exit 2
    ;;
esac
