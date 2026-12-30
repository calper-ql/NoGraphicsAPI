#!/usr/bin/env bash
#
# Run the headless render tests exactly as CI does: build the pinned Mesa
# lavapipe + slang image (ci/Dockerfile) and run tests/ci-run.sh inside it. Using
# the same image locally and in CI is the whole point -- there is no second code
# path to drift out of sync with the GitHub Actions workflow.
#
#   ./test.sh              build, then compare against the golden PNGs
#   ./test.sh --generate   build, then (re)write the goldens (do this in the
#                          image so committed goldens always match CI)
#   ./test.sh --sanitize address   look for wrong uses of memory, leaks and undefined
#                                  behaviour with AddressSanitizer and UBSan
#   ./test.sh --sanitize thread    look for data races with ThreadSanitizer
#
# Any extra args are forwarded to the tests, e.g.  ./test.sh --threshold 8
#
# Requires Docker. For a bare-metal run (your own slangc + a software Vulkan
# ICD, no container) call tests/ci-run.sh directly instead.
set -euo pipefail

cd "$(dirname "$0")"

IMAGE=ngapi-ci

# The core library's submodules plus GLFW, the default windowing backend the
# samples are compiled against. SDL and slang are not needed.
echo "==> Fetching submodules"
git submodule update --init external/glm external/vk-bootstrap external/glfw

echo "==> Building $IMAGE image (cached after the first run)"
docker build -t "$IMAGE" ci

options=()
if [[ "${1:-} ${2:-}" == "--sanitize thread" ]]; then
    # Where addresses are too random for it, it turns that off for itself, which Docker forbids.
    options+=(--security-opt seccomp=unconfined)
fi

echo "==> Running tests in $IMAGE"
exec docker run --rm ${options[@]+"${options[@]}"} -v "$PWD":/src -w /src "$IMAGE" tests/ci-run.sh "$@"
