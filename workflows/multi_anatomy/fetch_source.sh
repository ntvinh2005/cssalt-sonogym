#!/usr/bin/env bash
# Run on an approved data transfer host. Verify the bytes before extraction on a compute node.
set -euo pipefail
record="${1:?Pinned Zenodo record}"
destination="${2:?Approved versioned source cache}"
maximum_seconds="${3:?Transfer time budget in seconds}"
case "$record" in
    10047263) file=Totalsegmentator_dataset_small_v201.zip ;;
    22688904) file=Totalsegmentator_dataset_v300.zip ;;
    *) exit 2 ;;
esac
mkdir -p "$destination"
if [[ ! -f "$destination/zenodo.json" ]]; then
    curl -fL --max-time 45 --output "$destination/zenodo.json.part" "https://zenodo.org/api/records/$record"
    mv "$destination/zenodo.json.part" "$destination/zenodo.json"
fi
[[ ! -f "$destination/$file" ]] || exit 0
curl -fL --connect-timeout 20 --max-time "$maximum_seconds" --retry 3 --retry-max-time "$maximum_seconds" \
    --continue-at - --output "$destination/$file.part" "https://zenodo.org/records/$record/files/$file?download=1&sonogym=phase31"
