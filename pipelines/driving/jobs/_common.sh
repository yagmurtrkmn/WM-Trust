# Sourced by every job. Paths come from configs/paths.yaml (or environment variables of the same name).
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
PY=${PY:-python}
p() { "$PY" "$REPO/main.py" --path "$@"; }          # p OUT_ROOT results  ->  <OUT_ROOT>/results
run() { printf "+"; printf " %q" "$@"; printf "\n"; [ -n "${DRY:-}" ] || "$@"; }   # DRY=1 prints the commands only

DRV="$REPO/pipelines/driving"
OUT=$(p OUT_ROOT); NUSC=$(p DATA_ROOT nuscenes); WAYMO=$(p DATA_ROOT waymo_vista)
MAN=$(p MANIFEST_DIR); ADM="adm:$(p CKPT_ROOT 256x256_diffusion_uncond.pt)"
SMOKE_JSON="$MAN/smoke_clips.json"

# clips of a manifest: every index, or the smoke clips of that dataset
all_clips() { "$PY" -c "import json,sys; m=json.load(open(sys.argv[1])); m=m['clips'] if isinstance(m,dict) else m; print(','.join(map(str,range(len(m)))))" "$1"; }
smoke() { "$PY" -c "import json,sys; print(','.join(map(str,json.load(open(sys.argv[1]))[sys.argv[2]])))" "$SMOKE_JSON" "$1"; }
clips() { if [ -n "${SMOKE:-}" ]; then smoke "$2"; else all_clips "$1"; fi; }   # clips MANIFEST nusc|waymo
# Waymo daylight clips (the noise + denoising run used only those), or the smoke clips
day_clips() { if [ -n "${SMOKE:-}" ]; then smoke waymo; else "$PY" -c "import json,sys; m=json.load(open(sys.argv[1]))['clips']; print(','.join(str(i) for i,c in enumerate(m) if c.get('condition')=='day'))" "$1"; fi; }
# --start values for scripts that take --start/--limit instead of clip lists: every clip (0), or one per smoke clip
starts() {   # starts nusc|waymo  -> "0" or the smoke clips' positions in the list those scripts iterate (Waymo: daylight clips)
  if [ -z "${SMOKE:-}" ]; then echo 0; return; fi
  "$PY" -c "import json,sys; s=json.load(open(sys.argv[1])); m=json.load(open(sys.argv[2]))['clips']; d=[i for i,c in enumerate(m) if c.get('condition')=='day']
print(' '.join(str(c) for c in s['nusc']) if sys.argv[3]=='nusc' else ' '.join(str(d.index(c)) for c in s['waymo']))" "$SMOKE_JSON" "$MAN/manifest_waymo_all_full.json" "$1"; }
lim() { [ -n "${SMOKE:-}" ] && echo 1 || echo 0; }
