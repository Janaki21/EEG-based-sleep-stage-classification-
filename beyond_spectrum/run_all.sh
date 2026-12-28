#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv && source .venv/bin/activate
pip install -q -r requirements.txt
python -m pytest -q test_study.py
python data.py --subjects "${1:-78}" --folder data/sleep-edf
python -W ignore features.py --data data/sleep-edf --out results/full/features
python evaluate.py --features results/full/features --out results/full --exclude 00 01 02
