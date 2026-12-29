#!/usr/bin/env bash
# Configure, build and run the headless rendering tests.
#
# Designed to run inside the pinned ci/Dockerfile image (Mesa lavapipe + a fixed
# slang), but it works on any machine that has cmake, ninja, slangc on PATH and
# a Vulkan loader with a software ICD. The image already exports VK_ICD_FILENAMES
# and LP_NUM_THREADS; we re-assert LP_NUM_THREADS here so a bare local run is
# deterministic too.
#
#   tests/ci-run.sh              configure, build, compare against goldens
#   tests/ci-run.sh --generate   same, but (re)write the golden PNGs instead
#
# Extra args after the mode are forwarded to each test (e.g. --threshold 8).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${NGAPI_BUILD_DIR:-$ROOT/build-ci}"

MODE_ARGS=()
if [[ "${1:-}" == "--generate" ]]; then
    MODE_ARGS+=(--generate)
    shift
fi
EXTRA_ARGS=("$@")

# Deterministic floating point from lavapipe's rasteriser.
export LP_NUM_THREADS="${LP_NUM_THREADS:-1}"

# The samples too: a change that breaks one fails here instead of going unnoticed
# (they are run further down).
echo "==> Configure (core + tests + samples)"
cmake -S "$ROOT" -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DNGAPI_BUILD_SAMPLES=ON \
    -DNGAPI_BUILD_TESTS=ON

echo "==> Build"
cmake --build "$BUILD" -j"$(nproc)"

# Textures need their memory at multiples of 64 KB on some GPUs, though not on lavapipe:
# a layer has it ask for that too (tests/alignment_layer.cpp).
export VK_INSTANCE_LAYERS="VK_LAYER_KHRONOS_validation:VK_LAYER_NGAPI_alignment_layer"
if [[ -n "${VK_LAYER_PATH:-}" ]]; then # the loader ignores the other one then
    export VK_LAYER_PATH="$VK_LAYER_PATH:$BUILD/tests/layers"
else
    export VK_ADD_LAYER_PATH="${VK_ADD_LAYER_PATH:+$VK_ADD_LAYER_PATH:}$BUILD/tests/layers"
fi

# Run from the bin dir: failure artifacts (<name>_actual.png / <name>_diff.png)
# are written to the working directory, and CI collects them from build-ci/bin.
cd "$BUILD/bin"

status=0
for t in test_api test_submit test_queues test_memory test_heaps test_textures test_commands test_compute test_graphics test_raytracing test_msdf; do
    echo "==> $t ${MODE_ARGS[*]} ${EXTRA_ARGS[*]}"
    if ! "./$t" "${MODE_ARGS[@]}" "${EXTRA_ARGS[@]}"; then
        status=1
    fi
done

# Everything at once, for a few seconds: on the driver's queue, and on made-up ones.
stress=(./test_stress --seconds 5 "${EXTRA_ARGS[@]}")
echo "==> ${stress[*]}"
if ! "${stress[@]}"; then
    status=1
fi
if ! "${stress[@]}" --queues "gct1 ct4 t1"; then
    status=1
fi

# Without a window system (no surface extensions) offscreen work must still run.
echo "==> test_api without window-system extensions"
if ! no_wsi_out="$(LD_PRELOAD="$(find "$BUILD" -name libno_wsi.so | head -1)" ./test_api 2>&1)"; then
    status=1
elif ! grep -q "no_wsi: hid" <<< "$no_wsi_out"; then
    echo "FAIL [no_wsi]: the shim hid no surface extensions"
    status=1
fi
echo "$no_wsi_out"

# Headless and self-checking. (Its timings are not checked.)
echo "==> multithreading sample"
if ! ./multithreading; then
    status=1
fi

# Swapchains, on a virtual display: their own tests, then the windowed samples
# for a few seconds each, which must still be running then and must not have
# made the validation layer report anything.
echo "==> Windowed (Xvfb)"
if command -v Xvfb > /dev/null; then
    # -noreset: or it starts anew when the last window closes, and refuses the next one if that
    # opens at the same moment.
    Xvfb -displayfd 3 -screen 0 1280x800x24 -nolisten tcp -noreset 3> xvfb_display.log 2> xvfb.log &
    xvfb=$!
    trap 'kill "$xvfb" 2> /dev/null || true' EXIT
    for _ in $(seq 100); do
        [[ -s xvfb_display.log ]] && break
        sleep 0.1
    done
    windowed=(env -u WAYLAND_DISPLAY "DISPLAY=:$(cat xvfb_display.log)")

    for t in test_swapchain test_errors; do
        if ! "${windowed[@]}" "./$t" "${EXTRA_ARGS[@]}"; then
            status=1
        fi
    done
    if ! "${windowed[@]}" "${stress[@]}" --window; then
        status=1
    fi

    samples=(compute graphics raytracing msdf)
    pids=()
    for s in "${samples[@]}"; do
        "${windowed[@]}" NGAPI_VALIDATION=1 timeout 10 "./$s" > "sample_$s.log" 2>&1 &
        pids+=($!)
    done
    for i in "${!samples[@]}"; do
        s="${samples[$i]}"
        result=0
        wait "${pids[$i]}" || result=$?
        if [[ $result -ne 124 ]]; then # 124: timeout had to stop it
            echo "FAIL [$s sample]: exited by itself with status $result"
            tail -n 20 "sample_$s.log"
            status=1
        elif grep -qE "Validation (Error|Warning)" "sample_$s.log"; then
            echo "FAIL [$s sample]: Vulkan validation messages were emitted"
            grep -E -A 1 "Validation (Error|Warning)" "sample_$s.log" | head -n 10
            status=1
        else
            echo "PASS [$s sample]"
        fi
    done
elif [[ -n "${NGAPI_TEST_ALLOW_NO_WINDOW:-}" ]]; then
    echo "warning: Xvfb is not installed; swapchains are not tested"
else
    echo "FAIL [windowed]: Xvfb is not installed. Install it, or set NGAPI_TEST_ALLOW_NO_WINDOW=1 to run without."
    status=1
fi

# compile_shader's C++/GPU layout check must reject mismatched shared structs:
# tests/layout/Mismatch.h has one of each kind the check reports.
echo "==> test_layout_mismatch (must fail to build)"
if cmake --build "$BUILD" --target test_layout_mismatch > layout_mismatch.log 2>&1; then
    echo "FAIL [layout]: shader with mismatched C++/GPU structs compiled"
    status=1
else
    missing=0
    for expected in "indexes Item arrays with a 12-byte stride" \
                    "Flags::enabled is 4 bytes in the shader" \
                    "Shifted::item is at byte 4 in the shader"; do
        if ! grep -q "$expected" layout_mismatch.log; then
            echo "FAIL [layout]: expected '$expected' in the build output"
            missing=1
        fi
    done
    if [[ $missing -eq 0 ]]; then
        echo "PASS [layout]: mismatched structs rejected"
    else
        cat layout_mismatch.log
        status=1
    fi
fi

if [[ ${#MODE_ARGS[@]} -gt 0 ]]; then
    echo "==> Goldens written to $ROOT/tests/reference"
fi
exit $status
