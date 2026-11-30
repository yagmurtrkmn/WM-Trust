#!/bin/bash
# Fetch the parts of nuScenes v1.0-trainval the privacy study needs into OUT (default DATA_ROOT/nuscenes):
# the metadata tables and every CAM_FRONT keyframe and sweep. Nothing else is written, so
# about 28 GB lands on disk out of the 165 GB of the camera blobs. Not needed when the full
# v1.0-trainval, sweeps included, is already under DATA_ROOT/nuscenes.
#
#   1. Log in at nuscenes.org -> Download -> Full dataset (v1.0) -> Trainval.
#   2. Put the links of the metadata archive and of the 10 "Camera blobs only" parts, one per line, in
#      URLS (default OUT/urls.txt; the links are signed and expire, so fetch soon).
#   3. bash fetch_nuscenes.sh
#
# Each archive is streamed straight into tar, never stored, JOBS at a time (default 4). A
# finished archive leaves a marker in $OUT/.done, so rerunning skips it and retries only what
# failed. OUT should be a local disk: a network file system creates small files slowly.
set -u
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}
PY=${PY:-python}
export OUT=${OUT:-$("$PY" "$REPO/main.py" --path DATA_ROOT nuscenes)}
URLS=${URLS:-$OUT/urls.txt}
JOBS=${JOBS:-4}
mkdir -p "$OUT/.done"
[ -f "$URLS" ] || { echo "missing $URLS"; exit 1; }

fetch() {
    local url=$1 name st
    name=$(basename "${url%%\?*}")
    [ -f "$OUT/.done/$name" ] && { echo "skip $name (done)"; return 0; }
    echo "$(date +%H:%M:%S) fetch $name"
    if [[ "$name" == *meta* ]]; then
        curl -sSL --retry 5 "$url" | tar -xz -C "$OUT"; st=("${PIPESTATUS[@]}")
    else
        curl -sSL --retry 5 "$url" | tar -xz -C "$OUT" --wildcards '*CAM_FRONT/*'; st=("${PIPESTATUS[@]}")
    fi
    if [ "${st[0]}" -eq 0 ] && [ "${st[1]}" -eq 0 ]; then
        touch "$OUT/.done/$name"; echo "$(date +%H:%M:%S) done $name"
    else
        echo "$(date +%H:%M:%S) FAILED $name"; return 1
    fi
}
export -f fetch

# -d: one link per line, and the signed links' query strings reach curl untouched
grep -v '^[[:space:]]*$' "$URLS" | xargs -d '\n' -P "$JOBS" -I{} bash -c 'fetch "$1"' _ {}
fail=$?

echo "CAM_FRONT keyframes: $(ls "$OUT/samples/CAM_FRONT" 2>/dev/null | wc -l)  sweeps: $(ls "$OUT/sweeps/CAM_FRONT" 2>/dev/null | wc -l)"
echo "metadata tables: $(ls "$OUT/v1.0-trainval" 2>/dev/null | wc -l)"
[ $fail -eq 0 ] && echo FETCH_DONE || echo FETCH_INCOMPLETE
