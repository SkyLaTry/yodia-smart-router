#!/usr/bin/env bash
# Kill resident llama-server processes only (never match this script's argv).
set -euo pipefail
shopt -s nullglob
for pid in /proc/[0-9]*; do
  p=${pid#/proc/}
  [[ -r "$pid/cmdline" ]] || continue
  cmd=$(tr '\0' ' ' <"$pid/cmdline" 2>/dev/null || true)
  case "$cmd" in
    *llama-server\ -m\ *|*ye-llama-server.bin\ *|*llama-server.bin\ -m\ *)
      kill "$p" 2>/dev/null || true
      ;;
  esac
done
sleep 1
