#!/usr/bin/env bash
# GPU queue used for the report run on an 8 GB laptop: runs the deep-learning
# experiments one at a time (most important first) so they never compete for
# memory. run_all.sh is the clean end-to-end version of the same pipeline.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
L=results/logs
mkdir -p $L

run() {
  local name
  name=$(echo "${*:2}" | tr ' /' '__' | sed 's/^scripts_//' | cut -c1-90)
  echo "[$(date +%H:%M)] ${*:2}"
  "$@" > "$L/$name.txt" 2>&1 || echo "FAILED: ${*:2}"
}

# wait for a job that is already running (e.g. after the queue was restarted)
while pgrep -f "scripts/train_" >/dev/null; do sleep 15; done

[ -f results/detector_genimage_resnet18.json ] || run $PY scripts/train_detector.py --dataset genimage --model resnet18 --epochs 5
run $PY scripts/train_filter.py --model resnet18 --epochs 10
run $PY scripts/train_edit.py --model resnet18 --epochs 6
run $PY scripts/clip_probe.py --task iffi
run $PY scripts/clip_probe.py --task edits
run $PY scripts/clip_probe.py --task cifake
run $PY scripts/train_detector.py --dataset genimage --model effnet_b0 --epochs 3
run $PY scripts/train_detector.py --dataset genimage --model cnn --epochs 6
while [ ! -f $L/.cpu_lane_done ]; do sleep 10; done
run $PY scripts/robustness.py
run $PY scripts/train_filter.py --model effnet_b0 --epochs 6
run $PY scripts/train_filter.py --model cnn --epochs 12
run $PY scripts/train_detector.py --dataset genimage --model resnet18 --scratch --epochs 5
run $PY scripts/train_edit.py --model resnet18 --scratch --epochs 6
run $PY scripts/train_detector.py --dataset cifake --model resnet18 --size 96 --epochs 3
run $PY scripts/train_detector.py --dataset cifake --model effnet_b0 --size 96 --epochs 2
run $PY scripts/eda.py
run $PY scripts/make_figures.py
run $PY scripts/clip_probe.py --task genimage --arch ViT-B-16
run $PY scripts/make_figures.py
echo "[$(date +%H:%M)] ALL DONE"
