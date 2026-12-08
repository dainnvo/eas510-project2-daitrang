#!/usr/bin/env bash
# Fresh-clone reproduction check on CPU-only Linux (Docker), as described in README.md.
# Usage: [DOCKER_PLATFORM=linux/amd64] scripts/verify_fresh_clone.sh [repo-url-or-path] [work-dir]
# Network is used only to clone, install pinned packages and download full ESConv; the sample
# run, tests and full experiment run with --network none and an 8 GB memory limit.
set -euo pipefail
REPO="${1:-https://github.com/dainnvo/eas510-project2-daitrang.git}"
WORK="${2:-$PWD/../eas510-verify}"
IMAGE="python:3.14-slim"
PLATFORM=(${DOCKER_PLATFORM:+--platform "$DOCKER_PLATFORM"})
rm -rf "$WORK" && git clone -q "$REPO" "$WORK"
COMMIT=$(git -C "$WORK" rev-parse HEAD)
docker run --rm ${PLATFORM[@]+"${PLATFORM[@]}"} -v "$WORK":/work -w /work "$IMAGE" bash -c \
  "python -m venv /work/.venv && /work/.venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt"
MEASURE='import resource, subprocess, sys, time
t = time.perf_counter(); code = subprocess.call(sys.argv[1:])
peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
print(f"[measure] exit={code} wall_seconds={time.perf_counter() - t:.1f} peak_rss_mib={peak:.0f}"); sys.exit(code)'
run_offline() {
  docker run --rm ${PLATFORM[@]+"${PLATFORM[@]}"} --network none --memory 8g --memory-swap 8g -v "$WORK":/work -w /work "$IMAGE" \
    /work/.venv/bin/python -c "$MEASURE" /work/.venv/bin/python "$@"
}
echo "== commit $COMMIT; platform ${DOCKER_PLATFORM:-native}"
echo "== sample run (offline)"; run_offline main.py
echo "== tests (offline)"; run_offline -m unittest discover -s tests
echo "== sample outputs that differ from the committed ones:"; git -C "$WORK" update-index -q --really-refresh; git -C "$WORK" status --short results/sample
docker run --rm ${PLATFORM[@]+"${PLATFORM[@]}"} -v "$WORK":/work -w /work "$IMAGE" /work/.venv/bin/python data/download.py
echo "== full run (offline)"; run_offline main.py --full
echo "== full outputs that differ from the committed ones:"; git -C "$WORK" update-index -q --really-refresh; git -C "$WORK" status --short results/full
