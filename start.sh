#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$ROOT/target/release/acopf"

CMD="${1:-help}"
shift || true

CARGO_OFFLINE=""
if [[ "${ACOPF_OFFLINE:-0}" == "1" ]] || [[ -d "$ROOT/vendor" ]]; then CARGO_OFFLINE="--offline"; fi
CARGO_OFFLINE="${ACOPF_CARGO_OFFLINE:-$CARGO_OFFLINE}"

ensure_bin() {
  (cd "$ROOT" && cargo build ${CARGO_OFFLINE:+$CARGO_OFFLINE} --release -p acopf-cli --quiet)
}

case "$CMD" in
  solve|verify|certify|series|bench|bench-gpu|screen-n1|serve|gpu-info)
    ensure_bin
    exec "$BIN" "$CMD" "$@"
    ;;
  colab-l4)
    exec python3 "$ROOT/scripts/colab_l4_bench.py" "$@"
    ;;
  prove-external)
    ensure_bin
    NO_PY=0
    ARGS=()
    for a in "$@"; do
      if [[ "$a" == "--no-py-check" ]]; then NO_PY=1; else ARGS+=("$a"); fi
    done
    TMP_DUMP="$(mktemp -d "${TMPDIR:-/tmp}/acopf_prove.XXXXXX")"
    trap 'rm -rf "$TMP_DUMP"' EXIT
    "$BIN" prove-external --dump-solutions-dir "$TMP_DUMP" ${ARGS[@]+"${ARGS[@]}"}
    if [[ "$NO_PY" -eq 0 ]]; then
      python3 "$ROOT/python/acopf/independent_verify.py" "$TMP_DUMP"
    fi
    ;;
  mcp)
    exec node --experimental-strip-types "$ROOT/mcp/src/mcp_server.ts" "$@"
    ;;
  verify-fast)
    (cd "$ROOT" && cargo test ${CARGO_OFFLINE:+$CARGO_OFFLINE} --workspace --tests)
    (cd "$ROOT" && cargo build ${CARGO_OFFLINE:+$CARGO_OFFLINE} --release -p acopf-ffi -p acopf-cli --quiet)
    PYTHONPATH="$ROOT/python" pytest -q "$ROOT/python/tests"
    node --experimental-strip-types --test "$ROOT/mcp/test/mcp_server.test.ts"
    ;;
  test)
    (cd "$ROOT" && cargo test ${CARGO_OFFLINE:+$CARGO_OFFLINE} --release --workspace)
    (cd "$ROOT" && cargo build ${CARGO_OFFLINE:+$CARGO_OFFLINE} --release -p acopf-ffi -p acopf-cli --quiet)
    PYTHONPATH="$ROOT/python" pytest "$ROOT/python/tests"
    node --experimental-strip-types --test "$ROOT/mcp/test/mcp_server.test.ts"
    ;;
  help|-h|--help)
    echo "Usage: ./start.sh <solve|verify|certify|series|bench|bench-gpu|colab-l4|prove-external|screen-n1|serve|gpu-info|mcp|verify-fast|test> [args...]"
    ;;
  *)
    echo "Usage: ./start.sh <solve|verify|certify|series|bench|bench-gpu|colab-l4|prove-external|screen-n1|serve|gpu-info|mcp|verify-fast|test> [args...]" >&2
    exit 2
    ;;
esac
