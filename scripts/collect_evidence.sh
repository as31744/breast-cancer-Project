#!/usr/bin/env bash
# Collect the real output of the project's key commands as text files under
# artifacts/evidence/ (for screenshots and the appendix of the report).
#
# Usage (from anywhere):  bash scripts/collect_evidence.sh
#
# Every command runs even if an earlier one fails; the script exits with 1 if any failed.
# Nothing here trains a model or touches the test split.

set -u

cd "$(dirname "$0")/.." || exit 1

OUT="artifacts/evidence"
UV="${UV:-uv}"
MAKE="${MAKE:-make}"
export PYTHONUTF8=1 # rich tables use box-drawing characters; keep files UTF-8 on Windows too

mkdir -p "$OUT"
status=0

# run <name> <command...>: write the command, a timestamp, its output and its exit code
# to $OUT/<name>.txt.
run() {
  local name="$1"
  shift
  local file="$OUT/$name.txt"
  echo "==> $* (-> $file)"
  {
    echo "\$ $*"
    echo "# collected $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo
  } >"$file"
  "$@" >>"$file" 2>&1
  local code=$?
  echo >>"$file"
  echo "# exit code: $code" >>"$file"
  if [ "$code" -ne 0 ]; then
    echo "    FAILED (exit code $code)"
    status=1
  fi
}

run 01_make_check "$MAKE" check
run 02_baseline_synthetic "$MAKE" baseline-synthetic
run 03_db_show "$UV" run bc db show
run 04_compare_val "$UV" run bc compare --split val

echo
echo "Evidence written to $OUT/:"
ls -1 "$OUT"
exit "$status"
