#!/usr/bin/env bash
# Download the SAR-RARP50 test split (10 procedures, videos 41-50, ~6.6 GB zipped, 13 GB unpacked)
# from the official UCL repository, figshare article 24932499 (CC BY-NC-SA 4.0), check every file
# against the MD5 that figshare publishes, and unpack each video into its own folder.
#
#   bash scripts/fetch_sarrarp50.sh            # into $SURGWM_DATA/SAR-RARP50/test (default data/)
#
# Resumable: curl continues partial downloads and unzip never overwrites (-n).
# Layout afterwards: SAR-RARP50/test/video_XX/{video_left.avi, action_continuous.txt,
# action_discrete.txt, segmentation/*.png}, as surgwm.data.sarrarp50 expects.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${SURGWM_DATA:-$REPO/data}/SAR-RARP50/test"
ARTICLE="https://api.figshare.com/v2/articles/24932499"

mkdir -p "$DEST"
cd "$DEST"
curl -s "$ARTICLE" \
    | python3 -c "import json,sys;[print(f['download_url'],f['name'],f['supplied_md5']) for f in json.load(sys.stdin)['files']]" \
    | while read -r url name md5; do
        echo "== $name"
        curl -L -C - -o "$name" "$url"
        echo "$md5  $name" | md5sum -c -
    done
for z in video_*.zip; do
    unzip -q -n "$z" -d "${z%.zip}"
done
ls -la
