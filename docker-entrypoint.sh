#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
  status|config|library|compose|generate|retune|retag|karaoke|serve|mcp)
    exec python /app/cli.py "$@"
    ;;
  --mcp)
    shift
    exec python /app/app/mcp_server.py "$@"
    ;;
  --version|-V)
    exec python /app/vdt_entry.py --version
    ;;
  *)
    exec python /app/vdt_entry.py --headless \
      --host "${MUSIC_STUDIO_HOST:-0.0.0.0}" \
      --port "${MUSIC_STUDIO_PORT:-7865}" \
      "$@"
    ;;
esac
