# OpenLY

**基于 PySide6 + Ultralytics 的 YOLO 桌面工具。** 标注、数据集、实验、训练、验证、预测和导出都在一个窗口里完成。

当前版本 `3.0.0`｜Windows｜AGPL-3.0

![OpenLY 主界面](resources/images/show1.png)

> 光伏板缺陷检测项目：中间是画布，左上是实验列表，左下是图像列表，右侧是训练指标、损失曲线和混淆矩阵。

新建项目时选定任务类型，标注工具、数据格式和训练器随之切换。

| 任务 | 说明 |
|---|---|
| 目标检测 | 水平矩形框，也支持 RT-DETR |
| 实例分割 | 多边形 / 掩膜 |
| 开放词汇分割（YOLOE） | 文本或视觉提示 |
| 语义分割 | 含 `background` / `ignore` |
| 图像分类 | 按类别给整张图打标 |
| 旋转框 | 带角度的四边形 |
| 关键点 | 关键点骨架 |

## 功能

**标注。** 按任务提供矩形、多边形、旋转框、关键点，以及钢笔和铅笔。快速选区支持阈值、漫水填充，并可交给 SAM2 用框或点细化。色阶用于拉亮低对比度图像。预测结果可转成真实标注，支持撤销和重做。

**数据集。** 添加本地图片，或导入、导出 YOLO、COCO、VOC、PNG 掩码、海康（HK）数据集。图像列表显示标注状态、训练 / 验证划分，以及每张图的 TP / FP / FN，并可按文件名、类别、标注状态、划分和指标筛选。类别可增删改、拖拽排序。批量操作可中途取消，删除先进入回收区。

**实验与训练。** 一个项目下可建多个实验，参数、权重、指标和预测结果互相独立，支持复制、重命名和排序。训练参数按初学 / 熟练 / 专业分层，并提供精度、小目标、工业缺陷、类别不均衡、低显存等预设。训练和验证过程中可查看损失曲线、mAP、Precision / Recall、F1、过杀率、漏检率和混淆矩阵，双击矩阵格子可查看对应图像。验证指标回写到图像列表。支持 SAHI 在线切片，以及导出 ONNX 等格式。

**界面。** 实验、画布、图像列表、训练四块面板可拖拽分隔、按需显隐。提供 `Technology` 与 `Cute` 两套主题，中英文可在菜单中切换。

## 环境与启动

- Windows 10 / 11 64 位
- Python 3.12
- NVIDIA GPU + CUDA 12.4（无 GPU 时可标注和管理数据，训练使用 CPU）

```bash
git clone https://github.com/Q-qqq/OpenLY-pro.git
cd OpenLY-pro
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python OpenLY.py
```

`python -m openly` 与 `python OpenLY.py` 等价。`flash_attn` 装不上可跳过，常规训练和推理不依赖它。

## 许可证

本项目基于 **GNU AGPL-3.0** 发布，详见 [LICENSE](LICENSE)。内置的 Ultralytics 源码同样遵循 AGPL-3.0。

## 致谢

- [Ultralytics](https://github.com/ultralytics/ultralytics) —— 训练、推理、导出，以及 SAM / YOLOE
- [PySide6](https://www.qt.io/qt-for-python) / Qt —— 桌面界面
- SAM2、MobileCLIP —— 快速选区预标注和 YOLOE 视觉提示
