#!/usr/bin/env bash
# Runs after the main queue: the EfficientNet-B0 filter run (its first attempt stalled
# when the laptop ran out of memory), the robustness test (its first attempt crashed
# on the XGBoost/PyTorch OpenMP clash; XGBoost now runs in its own process, see
# robustness_xgb.py), then the figures.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
L=results/logs
while pgrep -f "queue_experiments.sh" >/dev/null; do sleep 30; done
echo "[$(date +%H:%M)] scripts/train_filter.py --model effnet_b0 --epochs 6 (rerun)"
$PY scripts/train_filter.py --model effnet_b0 --epochs 6 > $L/train_filter_effnet_b0_rerun.txt 2>&1 || echo "FAILED: filter effnet rerun"
echo "[$(date +%H:%M)] scripts/robustness.py (rerun)"
$PY scripts/robustness.py > $L/robustness_rerun.txt 2>&1 || echo "FAILED: robustness rerun"
echo "[$(date +%H:%M)] scripts/make_figures.py (final)"
$PY scripts/make_figures.py > $L/make_figures_final.txt 2>&1 || echo "FAILED: make_figures final"
echo "[$(date +%H:%M)] FOLLOWUP DONE"
