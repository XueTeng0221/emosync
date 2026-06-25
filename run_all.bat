@echo off

echo === Pretrain CREMA-D emotion alignment ===
python -m src.train --config configs/cremad.yaml
if errorlevel 1 (echo CREMA-D pretrain failed & exit /b 1)

echo === Finetune FakeAVCeleb with AV/VA CrossAttention ===
python -m src.train --config configs/favc.yaml
if errorlevel 1 (echo FakeAVCeleb finetune failed & exit /b 1)

echo === Finetune FF++ with visual-only model ===
python -m src.train --config configs/ffpp.yaml
if errorlevel 1 (echo FF++ finetune failed & exit /b 1)

echo === Finetune LAV-DF with AV/VA CrossAttention ===
python -m src.train --config configs/lavdf.yaml
if errorlevel 1 (echo LAV-DF finetune failed & exit /b 1)

echo === Ablation on FakeAVCeleb: audio-only and visual-only ===
python -m src.ablation --config configs/favc.yaml --out_dir outputs/ablation/fakeavceleb
if errorlevel 1 (echo Ablation FakeAVCeleb failed & exit /b 1)

echo === Ablation on LAV-DF: audio-only and visual-only ===
python -m src.ablation --config configs/lavdf.yaml --out_dir outputs/ablation/lavdf
if errorlevel 1 (echo Ablation LAV-DF failed & exit /b 1)

echo === All done ===
