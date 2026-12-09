#!/usr/bin/env bash
set -euo pipefail
w=/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier
rev=5dd401d1c5c1d5c3eedff06d41b77af824517619
a="$w/src/sam3-$rev.tgz"
curl -fLsS --connect-timeout 10 --max-time 500 --retry 2 "https://codeload.github.com/facebookresearch/sam3/tar.gz/$rev" -o "$a"
tar -xzf "$a" --strip-components=1 -C "$w/OpenFrontier-main/third_party/sam3"
sha256sum "$a"
test -f "$w/OpenFrontier-main/third_party/sam3/sam3/model_builder.py"
