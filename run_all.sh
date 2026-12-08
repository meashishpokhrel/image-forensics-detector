#!/usr/bin/env bash
# Reproduce every experiment in the report, in order.
# Tested on an Apple M3 (8 GB) with PyTorch MPS; total wall time ~6-8 h,
# dominated by the GenImage download and the 224 px CNN runs.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}

# ---------------------------------------------------------------- data
mkdir -p data/raw/cifake data/raw/iffi
[ -f data/raw/cifake/train.parquet ] || curl -L -o data/raw/cifake/train.parquet \
  https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset/resolve/main/data/train-00000-of-00001.parquet
[ -f data/raw/cifake/test.parquet ] || curl -L -o data/raw/cifake/test.parquet \
  https://huggingface.co/datasets/dragonintelligence/CIFAKE-image-dataset/resolve/main/data/test-00000-of-00001.parquet
[ -f data/raw/iffi/IFFI-dataset.zip ] || curl -L -o data/raw/iffi/IFFI-dataset.zip \
  "https://drive.usercontent.google.com/download?id=1ES-VIN39cX6De6zZqh3ZUdcRpgiNArk9&export=download&confirm=t"
$PY scripts/prepare_cifake.py
$PY scripts/prepare_iffi.py
$PY scripts/prepare_genimage.py            # streams ~12 GB, keeps ~1 GB
$PY scripts/make_edit_dataset.py
$PY scripts/eda.py

# ---------------------------------------------------------------- AI detection: CIFAKE
$PY scripts/run_baselines.py --dataset cifake
$PY scripts/train_detector.py --dataset cifake --model cnn       --epochs 15
$PY scripts/train_detector.py --dataset cifake --model resnet18  --size 96 --epochs 3
$PY scripts/train_detector.py --dataset cifake --model effnet_b0 --size 96 --epochs 2
$PY scripts/clip_probe.py --task cifake

# ---------------------------------------------------------------- AI detection: GenImage (train SD v1.4, test 8 generators)
$PY scripts/run_baselines.py --dataset genimage
$PY scripts/train_detector.py --dataset genimage --model cnn       --epochs 6
$PY scripts/train_detector.py --dataset genimage --model resnet18  --epochs 5
$PY scripts/train_detector.py --dataset genimage --model effnet_b0 --epochs 3
$PY scripts/train_detector.py --dataset genimage --model resnet18  --scratch --epochs 5   # ablation
$PY scripts/clip_probe.py --task genimage --arch ViT-B-32
$PY scripts/clip_probe.py --task genimage --arch ViT-B-16                                  # ablation
$PY scripts/robustness.py

# ---------------------------------------------------------------- filters and edits
$PY scripts/run_baselines.py --dataset iffi
$PY scripts/train_filter.py --model resnet18  --epochs 10
$PY scripts/train_filter.py --model effnet_b0 --epochs 6 --bs 16   # batch 16 to fit in 8 GB
$PY scripts/train_filter.py --model cnn       --epochs 12
$PY scripts/clip_probe.py --task iffi
$PY scripts/train_edit.py --model resnet18 --epochs 6
$PY scripts/train_edit.py --model resnet18 --scratch --epochs 6                           # ablation
$PY scripts/clip_probe.py --task edits
$PY scripts/cross_task.py                     # each model on the other tasks' data

# ---------------------------------------------------------------- figures + tables
$PY scripts/make_figures.py
echo "Done. Start the web app with:  $PY webapp/app.py"
