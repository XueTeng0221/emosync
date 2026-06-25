# EmoSync

EmoSync 是一个面向音视频深度伪造检测的项目，核心思路是利用语音情绪与面部表情之间的自然一致性来识别可疑内容。项目同时提供实验代码、已有结果和可视化展示平台。

## 项目内容

- `app.py`：Streamlit 展示平台，可浏览实验结果并对视频进行检测。
- `src/`：模型、数据处理、训练和评估代码。
- `configs/`：CREMA-D、FakeAVCeleb、FF++、LAV-DF 的实验配置。
- `outputs/`：训练结果、评估图表和模型权重。
- `baseline-avff/`：AVFF Path-B 对照实验实现。
- `notebooks/`：项目展示与补充说明材料。

## 快速开始

安装依赖后运行：

```bash
streamlit run app.py
```

默认访问地址：

```text
http://127.0.0.1:8501
```

## 复现实验

```bash
python -m src.train --config configs/cremad.yaml
python -m src.train --config configs/favc.yaml
python -m src.train --config configs/lavdf.yaml
python -m src.train --config configs/ffpp.yaml
python -m src.ablation --config configs/favc.yaml --out_dir outputs/ablation/fakeavceleb
python -m src.ablation --config configs/lavdf.yaml --out_dir outputs/ablation/lavdf
```

也可以直接运行：

```bash
run_all.bat
```

或：

```bash
bash run_all.sh
```

## 结果说明

展示平台和结果目录会读取以下实验输出：

- `outputs/fakeavceleb`
- `outputs/lavdf`
- `outputs/ffplusplus`
- `outputs/cremad`
- `outputs/ablation/fakeavceleb`
- `outputs/ablation/lavdf`
- `baseline-avff/outputs`

具体指标请以各目录下的 `metrics.csv`、`ablation.csv` 和可视化图表为准。

## 使用前提

- 上传视频检测与 LAV-DF 数据读取依赖本机可用的 `ffmpeg`。
- 如果需要重新训练，请将对应数据集放回 `configs/` 中配置的路径。
