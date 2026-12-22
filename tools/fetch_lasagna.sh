#!/bin/bash
# fetch_lasagna.sh SCROLL [PACK_FOLDER]: the team's public Lasagna prediction (normals and gradient magnitude) into PACK_FOLDER/lasagna. Needs rclone.
set -e
case $1 in
  PHerc0358) F=20250821151737-lasagna-20260419180421;; PHerc1447) F=20250521151220-lasagna-20260419180421;; PHerc0125) F=20250821151825-lasagna-20260419180421;;
  *) echo "usage: $0 PHerc0358|PHerc1447|PHerc0125 [PACK_FOLDER]" >&2; exit 2;;
esac
rclone copy ":s3,provider=AWS,region=us-east-1,no_check_bucket=true:vesuvius-challenge-open-data/$1/representations/predictions/lasagna/$F" \
  "${2:-$1}/lasagna" --s3-env-auth=false --transfers 64 --exclude "*_cos*/**" -P
