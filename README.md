# OpenLY

**基于 PySide6 + Ultralytics 的 YOLO 全流程桌面工具**：标注、数据集管理、实验管理、训练 / 验证 / 预测 / 导出都在一个窗口里完成。

当前版本 `3.0.0`｜Windows 桌面应用｜AGPL-3.0

![OpenLY 主界面](resources/images/show1.png)

> 上图：光伏板缺陷检测项目，中间为画布标注区，左上实验列表，左下图像列表（带标注 / 划分 / 指标徽章），右侧为训练指标、损失曲线与混淆矩阵。

## 功能特性

### 覆盖 7 种任务类型

| 任务 | 标识 | 说明 |
|---|---|---|
| 目标检测 | `detect` | 水平矩形框，兼容 RT-DETR |
| 实例分割 | `segment` | 多边形 / 掩膜 |
| 开放词汇分割 | `yoloe` | 文本或视觉提示，标注格式同分割 |
| 语义分割 | `semantic` | 含 `background` / `ignore` 类别 |
| 图像分类 | `classify` | 按类别分目录 |
| 旋转框 | `obb` | 带角度的四边形 |
| 关键点 | `pose` | 关键点骨架 |

任务在**新建项目时选定**，之后数据集目录结构、标注工具、训练器都跟着切换，无需手动改配置。

### 标注

- 三种模式：**新增（CREATE）/ 编辑（EDIT）/ 禁止（DISABLED）**，右键菜单可切换类别、删除实例
- 画布工具：矩形、多边形、旋转框、关键点，适配不同任务自动切换
- **铅笔**：自由笔刷绘制多边形区域，可调笔刷大小
- **快速选区**：矩形阈值 / 漫水填充一键出选区，可再调 **SAM2 预标注**（框或点提示）
- **色阶**：实时 LUT 调亮度对比度，方便弱对比工业图像
- 预测标注可一键「转真实」（`Ctrl+T`），撤销 / 重做 50 步
- 图像切换、缩放平移、平滑滚轮，方向键连续切图

快捷键：

| 快捷键 | 功能 | 快捷键 | 功能 |
|---|---|---|---|
| `E` | 编辑模式 | `W` | 新增模式 |
| `Esc` | 禁止模式 | `P` | 钢笔 |
| `B` | 铅笔 | `Ctrl+T` | 预测转真实 |
| `Ctrl+Z` | 撤销 | `Ctrl+Y` / `Ctrl+Shift+Z` | 重做 |
| `←` / `→` | 上一张 / 下一张 | | |

### 数据集管理

- 图像索引落在 SQLite，缩略图缓存在磁盘，几万张图也能秒切列表
- 列表直接显示标注状态、train/val 划分、每张图的 TP / FP / FN 徽章
- 筛选：文件名搜索、类别、标注状态、划分、导入日期、指标区间
- 类别管理：增删改、拖拽排序、重命名（训练前后不会打乱标签索引）
- 导入 / 导出：**YOLO、COCO、VOC、PNG 掩码、HK（海康）**，导入时可选类别合并 / 追加 / 跳过，任务类型不匹配会提前拦住
- 批量操作（加图、转划分、改标签、删图删类别、导入导出）**可中途取消**；删除先进 `.trash` 软回收区，确认后才真正清理

### 实验与训练

- 一个项目下多个实验，各自独立的参数、权重、指标和预测库，互不污染；支持复制、重命名、拖拽排序
- **参数分层**：按「初学 / 熟练 / 专业」经验等级只显示该等级需要的参数，避免一上手就是几十项
- **38 组参数预设**：精度优先、小目标航拍、工业小缺陷、类别不均衡、低显存、CPU、可复现、各类增强组合等，一键套用
- 训练产物齐全：`params_*.json`、`train_cfg.yaml`、损失 CSV、`val_metrics.json`、混淆矩阵与对应的图像清单
- 界面实时给：训练 / 验证损失曲线、mAP@0.5、Precision / Recall、F1、过杀率、漏检率、混淆矩阵（**双击格子可翻出该格对应的图像清单**，直接定位误判样本）
- **每张图的 TP / FP / FN 回写图像列表**，按指标筛选就能直接捞漏检和误检的样本补标
- 预测结果按实验隔离存 `predictions.db`，切实验即切视图
- **SAHI 在线切片**：大图小目标直接切块训练 / 推理，不用先落盘切图
- 导出 ONNX 等格式，附带 `onnxslim` 简化
- 训练日志面板实时滚动，长日志可单独弹窗看全文

### 界面

- 无边框窗口 + 自定义标题栏，四块面板可拖拽分隔、按需显隐
- 两套主题：`technology`（深蓝底 + 青蓝霓虹）/ `cute`（浅紫底 + 圆角柔和），菜单里随时切换
- **中英双语**，菜单「Language」实时切换，无需重启
- 列表和滚动区域按像素平滑滚动

## 环境要求

- **Windows 10 / 11 64 位**（当前安装包仅提供 Windows 版本）
- **Python 3.12**（依赖中的 `cp312` wheel 按此版本准备）
- **NVIDIA GPU + CUDA 12.4**，训练建议 8 GB 显存以上；无 GPU 也能启动和标注，训练会退回 CPU
- 磁盘：依赖 + 内置 ultralytics 源码 + 随包权重，建议预留 15 GB 以上

## 快速开始

```bash
git clone https://github.com/Q-qqq/OpenLY-pro.git
cd OpenLY-pro

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

国内网络请务必带上清华镜像 `-i https://pypi.tuna.tsinghua.edu.cn/simple`，否则容易超时。

启动（两个入口等价）：

```bash
python OpenLY.py
# 或
python -m openly
```

首次启动会弹对话框：选已有项目或**新建项目**，新建时选任务类型，程序自动建好目录结构并写默认设置。

`requirements.txt` 里的 `flash_attn` 是预编译 wheel（`cu124torch2.5.1cxx11abiFALSE-cp312-win_amd64`），版本必须与本机 torch / CUDA / Python 完全对应。装不上时可以先跳过，除少数需要它的注意力后端外，常规训练和推理不受影响。

## 使用流程

1. **新建项目**，选任务类型（如目标检测）
2. **导入图像**：本地文件夹，或用「导入数据集」吃进现成的 YOLO / COCO / VOC / PNG 掩码 / HK 数据集
3. **标注**：框选或画笔，右侧类别列表切换类别，铅笔 / 快速选区 / 色阶处理难样本
4. **新建实验**，选经验等级、套参数预设、挑内置权重（YOLO26 / YOLO11 / YOLOE / RT-DETR 等）
5. **开始训练**，看损失曲线和混淆矩阵
6. **验证 / 预测**，把指标回写到图像列表，按 FP / FN 筛选补标或调参，再训下一轮
7. **导出**模型（ONNX 等）交付部署

## 目录结构

```
OpenLY-pro/
├── OpenLY.py                  # 启动入口
├── openly/
│   ├── shell/                 # 应用壳：引导、主窗口、项目生命周期、跨模块连线
│   ├── modules/
│   │   ├── annotation/        # 标注：画布工具、铅笔、快速选区、色阶
│   │   ├── datasets/          # 图像库、类别、划分、导入导出
│   │   ├── experiments/       # 实验 CRUD 与切换
│   │   └── training/          # 训练 / 验证 / 预测 / 导出、参数、指标
│   ├── ui/                    # 与业务无关的界面框架、控件、图表、QSS
│   ├── share/                 # 日志、路径、枚举、文件 IO、标注数据结构
│   └── core/                  # Observable、设置基类
├── resources/                 # 主题 QSS、图标、i18n、YOLO 参数预设
├── weights/                   # 随包权重（SAM2、YOLOE、YOLO26 等）
├── docs/                      # 架构与子模块文档
├── installer/                 # Inno Setup 打包脚本
├── tools/                     # 版本资源、i18n 等构建辅助脚本
└── OpenLY.spec                # PyInstaller 配置
```

代码按 **MVVM 分层**（Shell / View / ViewModel / Model / Contract），模块之间只走信号，互不持有对方的 ViewModel。

## 数据落在哪

```
<project>/
├── SETTINGS.json                  # 项目设置（任务、模型类型）
├── data/
│   ├── data.db                    # 图像索引
│   ├── thumbnails/                # 缩略图缓存
│   ├── dataset/                   # YOLO 目录布局 + data.yaml
│   └── yoloe_prompts.json         # YOLOE 提示
└── experiments/<name>/
    ├── SETTINGS.json              # 实验设置（等级、描述）
    ├── weights/                   # 权重与 checkpoint
    ├── cfgs/                      # params_train.json、train_cfg.yaml
    ├── metrics/                   # 损失 CSV、val_metrics.json、混淆矩阵
    └── predictions.db             # 该实验的预测结果
```

应用自身的设置（主题、语言、项目列表）在仓库根 `SETTINGS.json`，运行日志在 `logs/app_YYYY-MM-DD.log`。

## 打包发布

界面用 Qt Designer 出的 `.ui` 转 Python，改完 `.ui` 要重新生成（不要手改 `*_ui.py`）：

```bash
pyside6-uic openly/shell/views/workspaceQT.ui -o openly/shell/views/workspaceQT_ui.py
```

打包分两步：

```bash
pyinstaller OpenLY.spec          # 生成 dist/，版本号从 openly/share/version.py 自动写入
```

再用 `installer/OpenLY.iss`（或分卷版 `OpenLY-Split.iss`）在 Inno Setup 里编译成安装包。版本号只在 `openly/share/version.py` 的 `__version__` 改一处，PyInstaller 版本资源和安装包都会跟着走。

中英翻译资源需要重新生成时用 `tools/build_i18n.py`，产出 `resources/i18n/openly_en.ts/.qm`。

## 文档

| 文档 | 内容 |
|---|---|
| [CLAUDE.md](CLAUDE.md) | 索引与始终遵守的编码规则 |
| [项目架构](docs/architecture.md) | 目录划分、启动流程、分层、跨模块信号、落盘路径 |
| [标注模块](docs/modules/annotation.md) | 会话状态、画布工具、插件、快捷键 |
| [数据集模块](docs/modules/datasets.md) | 图像库、任务模型、导入导出、可取消操作 |
| [实验模块](docs/modules/experiments.md) | 实验目录、切换锁 |
| [训练模块](docs/modules/training.md) | 训练器层次、参数 schema、指标文件、切片 |
| [Shell](docs/modules/shell.md) | 应用引导、主窗口、菜单、项目切换 |
| [UI 框架](docs/modules/ui.md) | 无边框窗口、通用控件、画布、QSS |
| [跨模块交互](docs/cross-module.md) | 信号允许与禁止的连线 |
| [命名规范](docs/naming.md) / [注释规范](docs/comments.md) / [日志与反馈](docs/logging.md) | 编码细则 |

## 常见问题

**打包后没有控制台，训练 / 验证会崩？**
`console=False` 时 `sys.stdout` 是 `None`，ultralytics 进度条收尾写 stdout 会中断。入口已经用 `ensure_stdio()` 兜住，自己改入口时不要删。

**打包后点一次弹出两个窗口？**
DataLoader 子进程会重入入口文件，`multiprocessing.freeze_support()` 必须在创建界面之前调用。

**启动后界面没有样式？**
按 `SETTINGS.json` 的 `style` 去 `resources/styles/<style>.qss` 找主题，文件缺失会退回 Qt 默认样式。打包时确认 `resources/` 已随包进入 `_internal`。

**pip 装依赖一直超时？**
加清华镜像 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。

**训练参数里的 yaml 模型和打包模式冲突？**
PyInstaller 冻结后不能再按 yaml 现场构建模型，请改用 `.pt` 权重微调。

## 许可证

本项目基于 **GNU AGPL-3.0** 发布，详见 [LICENSE](LICENSE)。

内置的 **Ultralytics** 源码同样遵循 AGPL-3.0；使用本项目（含其训练产物、二次开发、网络服务化）需一并遵守该协议。

## 致谢

- [Ultralytics](https://github.com/ultralytics/ultralytics) —— 训练、推理、导出与 SAM / YOLOE 实现
- [PySide6](https://www.qt.io/qt-for-python) / Qt —— 桌面界面
- SAM2、MobileCLIP —— 快速选区预标注与 YOLOE 视觉提示
