# AVFF Baseline Reproduction

复现 Oorloff et al., **"AVFF: Audio-Visual Feature Fusion for Video Deepfake Detection"** (CVPR 2024).

## 路径 B：预训练 Backbone + Stage 2 训练

由于 Stage 1 需要 LRS3（400+ 小时）和 4×RTX A6000 训练 60 小时，本项目采用 **路径 B**：

- **Stage 1 替代**：使用冻结 ViT 视觉 backbone + 可训练 CNN 音频 backbone
- **Stage 2 训练**：在 FakeAVCeleb 上训练 AVFF 分类头（A2V/V2A + Classifier）

## 方法概述

```
冻结的预训练 Backbone              可训练的 AVFF Stage 2
┌─────────────────────┐       ┌──────────────────────────┐
│ Visual: ViT-B/16    │──→v──→│ VisProj → V2A → fa ──┐   │
│ Audio: CNN          │──→a──→│ AudProj → A2V → fv ──┤   │
└─────────────────────┘       │                       ↓   │
                              │  Ψa(fa)⊕Ψv(fv) → Γ → R/F │
                              └──────────────────────────┘
```

## 项目结构

```
baseline-avff/
├── config_avff.yaml
├── requirements.txt
├── README.md
├── src/
│   ├── models/
│   │   ├── backbone.py          # 冻结的预训练编码器
│   │   └── avff.py              # Stage 2: A2V/V2A + 分类头
│   ├── data/
│   │   └── fakeavceleb_dataset.py  # FakeAVCeleb 数据加载
│   ├── train_stage2.py          # Stage 2 训练脚本
│   └── utils.py
└── outputs/
```

## 所需数据

仅需 **FakeAVCeleb**：https://github.com/yashenali/FakeAVCeleb

放置于 `data/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/`

## 运行

```bash
cd baseline-avff
pip install -r requirements.txt
python -m src.train_stage2
```

## 与论文的差异

| 组件 | 论文 | 本项目 (路径B) |
|------|------|---------------|
| Stage 1 视觉编码器 | MARLIN (YouTubeFace预训练) | ViT-B/16 (ImageNet预训练) |
| Stage 1 音频编码器 | AudioMAE (AudioSet预训练) | CNN from scratch |
| Stage 1 数据 | LRS3 (400h TED) | 跳过（用预训练权重） |
| 人脸对齐 | RetinaFace + FAN | Haar Cascade |
| A2V/V2A + 分类头 | 一致 | 一致 |
