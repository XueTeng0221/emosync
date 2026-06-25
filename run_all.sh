#!/usr/bin/env bash
set -e

echo "=== Pretrain CREMA-D emotion alignment ==="
python3 -m src.train --config configs/cremad.yaml

echo "=== Finetune FakeAVCeleb with AV/VA CrossAttention ==="
python3 -m src.train --config configs/favc.yaml

echo "=== Finetune FF++ with visual-only model ==="
python3 -m src.train --config configs/ffpp.yaml

echo "=== Finetune LAV-DF with AV/VA CrossAttention ==="
python3 -m src.train --config configs/lavdf.yaml

echo "=== Ablation on FakeAVCeleb: audio-only and visual-only ==="
python3 -m src.ablation --config configs/favc.yaml --out_dir outputs/ablation/fakeavceleb

echo "=== Ablation on LAV-DF: audio-only and visual-only ==="
python3 -m src.ablation --config configs/lavdf.yaml --out_dir outputs/ablation/lavdf

echo "=== All done ==="
