#!/usr/bin/env zsh
# run_sandboxed.sh — run generate_report.py under macOS sandbox-exec.
#
# Restrictions:
#   - network: DENIED
#   - writes:  only tmpdir + experiment directory (+ /dev/null)
#   - reads:   unrestricted (focus is on network + write safety)
#   - exec:    /bin, /usr/bin, /usr/local/bin, /opt/homebrew, /System
#
# Usage: ./run_sandboxed.sh [-v] [-nochart] <experiment-directory> [extra-write-dir ...]
#   -v        print the sandbox profile before running (for debugging)
#   -nochart  passed through to generate_report.py to skip the Chart.js CDN load

set -eu
setopt pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VERBOSE=0
PASSTHROUGH_ARGS=()

while [[ $# -gt 0 && "$1" == -* ]]; do
  case "$1" in
    -v)        VERBOSE=1 ;;
    -nochart)  PASSTHROUGH_ARGS+=("-nochart") ;;
    *)  echo "Unknown option: $1" >&2; exit 1 ;;
  esac
  shift
done

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 [-v] [-nochart] <experiment-directory> [extra-write-dir ...]" >&2
  exit 1
fi

EXPERIMENT_DIR="$(cd "$1" && pwd -P)"   # canonical, no symlinks
shift

PYTHON="$(command -v python3)"
TMPDIR_REAL="$(python3 -c "import os; print(os.path.realpath('${TMPDIR:-/tmp}'))")"

rm -f /tmp/jmh-sandbox.*.sb
SANDBOX_PROFILE="$(mktemp /tmp/jmh-sandbox.XXXXXX.sb)"

cat > "$SANDBOX_PROFILE" <<SBPL
(version 1)
(deny default)

; reads: unrestricted — we trust the filesystem; focus is network + writes
(allow file-read*)
(allow file-read-metadata)

; writes: /dev/null, tmpdir, experiment dir only
(allow file-write* (literal "/dev/null"))
(allow file-write* (subpath "${TMPDIR_REAL}"))
(allow file-write* (subpath "${EXPERIMENT_DIR}"))

; exec: standard Unix + Homebrew dirs
(allow process-fork)
(allow process-exec
  (subpath "/bin")
  (subpath "/usr/bin")
  (subpath "/usr/local/bin")
  (subpath "/opt/homebrew")
  (subpath "/System"))

; IPC / signals
(allow signal (target self))
(allow sysctl-read)
(allow mach-lookup)

; network: DENIED (covered by default deny)
SBPL

# Append any extra writable directories passed as additional arguments
for extra in "$@"; do
  extra_real="$(cd "$extra" && pwd -P)"
  echo "sandbox: extra-write=${extra_real}"
  printf '(allow file-write* (subpath "%s"))\n' "$extra_real" >> "$SANDBOX_PROFILE"
done

echo "sandbox: experiment=${EXPERIMENT_DIR}"
echo "sandbox: python=${PYTHON}"

if [[ $VERBOSE -eq 1 ]]; then
  echo "── sandbox profile ──────────────────────────────────────"
  cat "$SANDBOX_PROFILE"
  echo "─────────────────────────────────────────────────────────"
fi

export PYTHONDONTWRITEBYTECODE=1
sandbox-exec -f "$SANDBOX_PROFILE" \
  "$PYTHON" "${SCRIPT_DIR}/generate_report.py" "${PASSTHROUGH_ARGS[@]}" "$EXPERIMENT_DIR"
