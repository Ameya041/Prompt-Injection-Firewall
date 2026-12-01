#!/usr/bin/env bash
# Rebuild everything from the original public data: corpus -> models -> results -> tests.
# Run from the project root:  bash scripts/reproduce.sh
set -euo pipefail
export PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}"

python -m promptfirewall.download_data     # ~95 MB from GitHub, checksum-verified
python -m promptfirewall.build_dataset     # data/processed/corpus.csv.gz
python -m promptfirewall.train "$@"        # add --quick for a 20-minute smoke run
python -m pytest -q
python -m promptfirewall.cli --demo
