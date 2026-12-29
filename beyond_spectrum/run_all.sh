#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv && source .venv/bin/activate
pip install -q -r requirements.txt
python -m pytest -q
python data.py --subjects "${1:-78}" --folder data/sleep-edf
python -W ignore features.py --data data/sleep-edf --out results/full/features
python evaluate.py --features results/full/features --out results/full --exclude 00 01 02

# secondary analyses (PROTOCOL.md, steps 4-6) and report
F="python -W ignore features.py"
python simulate_windowed.py
$F --data data/sleep-edf --out results/windowed/features --windowed
$F --data data/sleep-edf --out results/pzoz/features --channel Pz-Oz --surrogates 1
python mechanism.py
python robustness.py
python fetch.py hmc --folder data/hmc                          # about 16 GB
$F --dataset hmc --data data/hmc --out results/hmc/features
python evaluate.py --features results/hmc/features --out results/hmc
python hmc_sensitivity.py
python transfer.py
python artifact_measures.py sleep-edf && python artifact_measures.py hmc   # exploratory addendum
python artifact_check.py
python simulate_blinks.py
python -W ignore blink_features.py sleep-edf && python -W ignore blink_features.py hmc   # second addendum
python blink_check.py
python report.py
python verify.py
