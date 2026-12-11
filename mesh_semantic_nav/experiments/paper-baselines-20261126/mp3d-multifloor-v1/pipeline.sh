#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
sha256sum *.py *.sh > source.sha256
python3 batch.py replay
python3 batch.py diagnose
python3 report.py replay
python3 batch.py full
python3 report.py full
sha256sum -c source.sha256
