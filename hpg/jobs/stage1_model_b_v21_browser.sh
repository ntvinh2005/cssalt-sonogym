#!/bin/bash
set -euo pipefail
root="$1"
out="$2"
replay=workflows/multi_anatomy/pipeline_replay
node=/apps/nodejs/22.12.0/bin/node
"$node" "$replay/check.mjs" "$out/review/viewer"
"$node" "$replay/verify_scan.js" /apps/chrome/bin/chrome \
  "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/verification" \
  V17-frozen B5 V18 V19 V20 V21
