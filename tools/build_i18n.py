"""抽取并编译界面英文翻译。

用法::

    .\\.venv\\Scripts\\python.exe tools\\build_i18n.py

步骤：pyside6-lupdate → 填入 TRANSLATIONS → pyside6-lrelease。
"""

from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv" / "Scripts"
TS_PATH = ROOT / "resources" / "i18n" / "openly_en.ts"
QM_PATH = ROOT / "resources" / "i18n" / "openly_en.qm"

# 源中文 → 英文。未列出的条目保留未翻译（界面回退中文）。
TRANSLATIONS: dict[str, str] = {
    # ── 菜单 / 壳 ──
    "文件": "File",
    "返回开始界面": "Back to Start",
    "退出": "Exit",
    "编辑": "Edit",
    "数据集": "Dataset",
    "添加": "Add",
    "加载": "Load",
    "导出": "Export",
    "种类": "Classes",
    "视图": "View",
    "实验操作面板": "Experiments",
    "训练面板": "Training",
    "筛选图像面板": "Image Filter",
    "管理": "Manage",
    "主题": "Theme",
    "选择需要添加的文件": "Select files to add",
    "关闭实验面板": "Close experiments panel",
    "关闭训练面板": "Close training panel",
    "严重错误": "Critical Error",
    "错误": "Error",
    "警告": "Warning",
    "提示": "Info",
    # ── 任务（英文不直译，用任务标识）──
    "目标检测": "detect",
    "实例分割": "segment",
    "YOLOE 开放词汇分割": "yoloe",
    "语义分割": "semantic",
    "旋转框检测": "obb",
    "关键点检测": "pose",
    "图像分类": "classify",
    "未知任务": "Unknown Task",
    "无法识别所选任务": "Unrecognized task",
    "任务未知": "Unknown task",
    # ── 训练面板 ──
    "训练": "Train",
    "验证": "Val",
    "预测": "Predict",
    "导出": "Export",
    "停止": "Stop",
    "训练损失": "Train Loss",
    "验证损失": "Val Loss",
    "过杀率/漏检率 (%)": "Overkill / Miss (%)",
    "过杀率: -": "Overkill: -",
    "漏检率: -": "Miss: -",
    "过杀率: %1": "Overkill: %1",
    "漏检率: %1": "Miss: %1",
    "混淆矩阵": "Confusion Matrix",
    "训练日志": "Train Log",
    "训练曲线": "Training Curves",
    # ── 等级 / 参数分组 ──
    "初学": "Beginner",
    "熟练": "Intermediate",
    "专业": "Advanced",
    "任务与模型": "Task & Model",
    "基础参数": "Basic",
    "切分参数": "Slicing",
    "超参数": "Hyperparameters",
    "数据增强": "Augmentation",
    "验证参数": "Validation",
    "预测参数": "Prediction",
    "导出参数": "Export",
    "高级参数": "Advanced",
    # ── 参数对话框 UI ──
    "综合": "Hybrid",
    "功能": "Functional",
    "收敛速度": "Speed",
    "自定义": "Custom",
    "（暂无预设）": "(No presets)",
    "套用预设": "Apply Preset",
    "添加到预设": "Add to Preset",
    "覆盖预设": "Overwrite Preset",
    "无法添加预设": "Cannot Add Preset",
    "请填写预设名称。": "Please enter a preset name.",
    "是否继续？": "Continue?",
    "选择目录": "Select Folder",
    "浏览本地文件": "Browse File",
    "选择文件": "Select File",
    "选择 %1": "Select %1",
    "所有文件 (*)": "All Files (*)",
    "恢复此参数的默认值": "Reset this parameter",
    "全部参数为默认值": "All parameters are default",
    "全部展开": "Expand All",
    "全部折叠": "Collapse All",
    "参数提醒": "Parameter Notice",
    "模型任务不匹配": "Model Task Mismatch",
    "参数错误": "Parameter Error",
    "覆盖已有模型": "Overwrite Existing Model",
    "是否保存当前已编辑参数": "Save the edited parameters?",
    "已恢复全部默认值": "All defaults restored",
    "已修改 %1 项参数": "%1 parameters modified",
    "匹配 %1 项参数": "%1 parameters matched",
    "%1 · %2 参数配置": "%1 · %2 Parameters",
    "当前参数已与预设「%1」一致，无需套用。":
        "Parameters already match preset \"%1\".",
    "套用预设「%1」将修改以下 %2 项参数：":
        "Applying preset \"%1\" will change %2 parameters:",
    "已套用预设「%1」（改 %2 项），可点「重置」撤销":
        "Applied preset \"%1\" (%2 changed). Reset to undo.",
    "当前参数均为默认值，没有可写入预设的改动。\n图像宽高不会写入预设。":
        "All parameters are default; nothing to save.\n"
        "Image width/height are not written to presets.",
    "将把 %1 项改动保存到「自定义」。请输入预设名称：":
        "Save %1 changes to Custom. Enter preset name:",
    "自定义预设「%1」已存在。\n覆盖后原内容会被替换。是否继续？":
        "Custom preset \"%1\" exists.\nOverwrite?",
    "已添加预设「%1」（%2 项参数）":
        "Added preset \"%1\" (%2 parameters)",
    "当前实验的 weights 目录里已有同名导出模型：\n%1\n\n是否覆盖？":
        "Export model already exists in weights:\n%1\n\nOverwrite?",
    "未找到预设：resources/cfg/yolo/{functional,hybrid,speed,augment}/":
        "No presets found under resources/cfg/yolo/{functional,hybrid,speed,augment}/",
    # ── 数据集 / 标注 / 实验常用 ──
    "删除": "Delete",
    "复制": "Copy",
    "总样本集": "All",
    "训练集": "Train",
    "验证集": "Val",
    "非训练集": "Not Train",
    "转训练集": "To Train",
    "转验证集": "To Val",
    "转非训练集": "To Not Train",
    "转非训练": "To Not Train",
    "删除样本": "Delete Samples",
    "设置标签": "Set Tag",
    "导出原图": "Export Images",
    "选择导出目录": "Select Export Folder",
    "选择项目文件夹": "Select Project Folder",
    "选择数据集文件夹": "Select Dataset Folder",
    "选择导出文件夹": "Select Export Folder",
    "请稍候": "Please wait",
    "确认撤销": "Confirm Undo",
    "确认中止": "Confirm Abort",
    "确认删除": "Confirm Delete",
    "确认删除实验": "Confirm Delete Experiment",
    "在文件资源管理器中显示": "Show in Explorer",
    "切换实验": "Switch Experiment",
    "添加种类": "Add Class",
    "重命名种类": "Rename Class",
    "解析失败": "Parse Failed",
    "无法导入": "Cannot Import",
    "无法导出": "Cannot Export",
    "合并到现有": "Merge into Existing",
    "新增种类": "Add as New Class",
    "（当前任务无可用格式）": "(No formats for this task)",
    "操作失败": "Operation Failed",
    "请先打开项目或数据集": "Open a project or dataset first",
    "请先打开项目": "Open a project first",
    "训练完成": "Training Finished",
    "验证完成": "Validation Finished",
    "预测完成": "Prediction Finished",
    "导出完成": "Export Finished",
    "训练失败": "Training Failed",
    "验证失败": "Validation Failed",
    "预测失败": "Prediction Failed",
    "导出失败": "Export Failed",
    "训练已停止": "Training Stopped",
    "验证已停止": "Validation Stopped",
    "预测已停止": "Prediction Stopped",
    "用户中断": "Interrupted by user",
    "操作进行中": "Busy",
    "无法打开": "Cannot Open",
    "打开失败": "Open Failed",
    "删除失败": "Delete Failed",
    "移除记录": "Remove Entry",
    "移除失败": "Remove Failed",
    "项目路径为空，请选择项目文件夹": "Project path is empty. Select a folder.",
    "检测任务": "Detect",
    "选择项目任务": "Select Project Task",
    "编辑模式": "Edit Mode",
    "禁止模式": "Lock Mode",
    "新增模式": "Add Mode",
    "显示类别面板": "Show class panel",
    "隐藏类别面板": "Hide class panel",
    # ── 标注面板 ──
    "点击类别即可写入当前图像的分类标签": "Click a class to label this image",
    "编辑模式：在右侧类别列表中点选即可完成分类标注":
        "Edit: click a class in the list to label this image",
    "禁止模式：不修改分类标签": "Lock: classification label stays unchanged",
    "请先切换到编辑模式再将预测转为真实标签":
        "Switch to Edit before converting predictions to labels",
    "当前工具不支持快速选择功能": "Quick Select is not available for this tool",
    "快速选择功能只能在新增模式下使用，请先切换到新增模式":
        "Quick Select works only in Add mode",
    "请先加载图像和标注工具": "Load an image and the annotation tool first",
    "当前工具不支持铅笔设置功能": "Pencil settings are not available for this tool",
    "铅笔模式 (分割任务)": "Pencil mode (segmentation)",
    "铅笔": "Pencil",
    "钢笔模式 (分割描点)": "Pen mode (polygon)",
    "钢笔": "Pen",
    "快速选择工具 (阈值/floodfill)": "Quick Select (threshold / flood fill)",
    "快速选择": "Quick Select",
    "色阶增强": "Levels",
    "色阶": "Levels",
    "显示/隐藏预测标签": "Show or hide predictions",
    "显示/隐藏真实标签": "Show or hide labels",
    "将预测结果转为真实标签": "Convert predictions to labels",
    "禁止": "Lock",
    "新增": "Add",
    "自适应": "Fit",
    "十字线": "Crosshair",
    "清空提示": "Clear Prompts",
    "删除点": "Delete Point",
    "删除标签": "Delete Label",
    "矩形框": "Boxes",
    "清空": "Clear",
    "显示种类": "Show Classes",
    "可见": "Visible",
    "阈值分割": "Threshold",
    "漫水填充": "Flood Fill",
    "通道": "Channels",
    "输入色阶": "Input Levels",
    "输出色阶": "Output Levels",
    "隐藏色阶增强，标注窗口恢复显示原图":
        "Hide levels and show the original image",
    "图像颜色通道": "Image color channel",
    "初始化": "Init",
    "隐藏": "Hide",
    "输入黑场阈值：黑的更黑": "Input black point: darker shadows",
    "输入灰场值：灰的变亮或变暗": "Input gamma: lighten or darken midtones",
    "输入白场阈值：白的更白": "Input white point: brighter highlights",
    "图像灰阶图": "Histogram",
    "输出黑场阈值：黑的变白": "Output black point: lift shadows",
    "输出白场阈值：白的变黑": "Output white point: dim highlights",
    "圆形": "Circle",
    "正方形": "Square",
    "三角形": "Triangle",
    "绘制": "Draw",
    "擦除": "Erase",
    "自动计算": "Auto",
    "反转": "Invert",
    "最大分割数": "Max regions",
    "吸取颜色": "Pick Color",
    "颜色通道": "Channel",
    "容差下限": "Tolerance min",
    "容差上限": "Tolerance max",
    "选取种子点": "Pick seeds",
    "左键添加正点，右键添加负点，拖拽画框。提示可叠加。首次使用会加载模型，同一张图后续会复用图像特征。":
        "Left-click positive points, right-click negative points, drag a box. "
        "Prompts can stack. The model loads once; later prompts on the same image reuse features.",
    "清除提示": "Clear Prompts",
    "等待框选": "Waiting for a box",
    "轮廓外扩": "Expand outline",
    "完成": "Done",
    # ── 种类管理 ──
    "种类管理": "Classes",
    "拖拽列表项可调整顺序；双击可重命名。": "Drag to reorder. Double-click to rename.",
    "重命名": "Rename",
    "↑ 上移": "↑ Up",
    "↓ 下移": "↓ Down",
    "共 0 个种类": "0 classes",
    "确定": "OK",
    "取消": "Cancel",
    "分类任务按名称字母序排列；双击可重命名。":
        "Classification classes are sorted by name. Double-click to rename.",
    "background 固定首位、ignore 固定末位，不可删除 / 重命名 / 移动；其余种类可拖拽排序，双击可重命名。":
        "background stays first and ignore stays last. They cannot be deleted, renamed, or moved. "
        "Other classes can be dragged. Double-click to rename.",
    "共 %1 个种类": "%1 classes",
    "请输入种类名称：": "Enter class name:",
    "添加失败": "Add Failed",
    "种类名称不能为空。": "Class name cannot be empty.",
    "种类 \"%1\" 已存在。": "Class \"%1\" already exists.",
    "\"%1\" 为语义分割保留种类，请使用其他名称。":
        "\"%1\" is reserved for semantic segmentation. Use another name.",
    "请先选中要删除的种类。": "Select a class to delete.",
    "默认种类 \"%1\" 禁止删除。": "Built-in class \"%1\" cannot be deleted.",
    "确定要删除种类 \"%1\" 吗？\n\n这将同时清理所有标签文件中对该种类的引用。":
        "Delete class \"%1\"?\n\nReferences in all label files will be removed.",
    "无法删除种类 \"%1\"。": "Cannot delete class \"%1\".",
    "请先选中要重命名的种类。": "Select a class to rename.",
    "默认种类 \"%1\" 禁止重命名。": "Built-in class \"%1\" cannot be renamed.",
    "请输入新名称：": "Enter a new name:",
    "重命名失败": "Rename Failed",
    "请先选中要上移的种类。": "Select a class to move up.",
    "默认种类 \"%1\" 禁止移动。": "Built-in class \"%1\" cannot be moved.",
    "已到达可移动范围顶部，无法继续上移。": "Already at the top of the movable range.",
    "请先选中要下移的种类。": "Select a class to move down.",
    "已到达可移动范围底部，无法继续下移。": "Already at the bottom of the movable range.",
    "background / ignore 位置固定，无法拖拽到锁定位置。":
        "background and ignore are locked and cannot be dragged into those slots.",
    "排序失败": "Reorder Failed",
    "拖拽调整种类顺序失败，已尝试恢复列表。":
        "Could not reorder classes. The list was restored.",
    # ── 数据集筛选 ──
    "数据集筛选": "Dataset Filter",
    "序号：": "Index:",
    "搜索文件名...": "Search filename...",
    "标注：": "Labels:",
    "有种类为已标注，无种类为未标注": "With a class: labeled. Without: unlabeled",
    "已标注": "Labeled",
    "未标注": "Unlabeled",
    "刷新图像列表": "Refresh images",
    "筛选": "Filter",
    "时间：": "Date:",
    "种类：": "Class:",
    "预测类别：": "Pred class:",
    "TP/FP/FN：": "TP/FP/FN:",
    "标签：": "Tag:",
    "删除当前筛选的全部图像": "Delete all images in the current filter",
    "将当前筛选的全部图像转为训练集": "Move all filtered images to Train",
    "将当前筛选的全部图像转为验证集": "Move all filtered images to Val",
    "将当前筛选的全部图像转为非训练集": "Move all filtered images to Not Train",
    "重置所有筛选条件": "Reset all filters",
    "重置": "Reset",
    "确认%1": "Confirm %1",
    "确定要对当前筛选的全部 %1 张图像执行【%2】吗？":
        "Apply [%2] to all %1 images in the current filter?",
    "数据转移至训练集": "Move to Train",
    "数据转移至验证集": "Move to Val",
    "给图像贴上标签": "Tag the images",
    "导出所选图像的原图": "Export the original images",
    "请输入标签名称（留空表示清除标签）：": "Tag name (leave empty to clear):",
    "序号无效": "Invalid Index",
    "「%1」不是有效的数字，请输入 1 到 %2 之间的序号。":
        "\"%1\" is not a number. Enter an index from 1 to %2.",
    "序号越界": "Index Out of Range",
    "序号 %1 超出范围，当前共 %2 张图像。": "Index %1 is out of range. There are %2 images.",
    "确定要撤销吗？本次已完成的所有修改都会被恢复。":
        "Undo? All changes made in this run will be restored.",
    "确定要中止吗？已处理的部分会保留，不再继续后续图像。":
        "Stop? Finished items are kept. Remaining images will be skipped.",
    "  无标注": "  unlabeled",
    "时间：%1": "Date: %1",
    "图像: %1": "Image: %1",
    "路径: %1": "Path: %1",
    "数据集：%1": "Split: %1",
    "种类：%1": "Classes: %1",
    "预测种类：%1": "Pred classes: %1",
    "尺寸：%1": "Size: %1",
    # ── 开始 / 实验 ──
    "开始": "Start",
    "项目路径：": "Project path:",
    "项目名称：": "Project name:",
    "创建": "Create",
    "打开": "Open",
    "进度条": "Progress",
    "%1\n任务类型：%2%3": "%1\nTask: %2%3",
    "项目路径不存在：%1\n可在右键菜单中移除该记录":
        "Project path does not exist: %1\nRemove it from the context menu",
    "%1 是软件运行目录，不能作为项目目录，请选择其他文件夹":
        "%1 is the application folder and cannot be a project. Choose another folder.",
    "%1 路径下存在其他文件，请重新选择空白文件夹":
        "%1 is not empty. Choose an empty folder.",
    "项目路径不存在：\n%1\n\n可在右键菜单中移除该记录":
        "Project path does not exist:\n%1\n\nRemove it from the context menu",
    "%1 不是一个完整的项目，是否将其删除？":
        "%1 is not a complete project. Delete it?",
    "%1 路径不存在": "Path does not exist: %1",
    "%1 是软件运行目录，不是项目目录": "%1 is the application folder, not a project",
    "%1 不是完整的项目": "%1 is not a complete project",
    "无法打开项目：\n%1": "Cannot open project:\n%1",
    "是否删除项目 %1？\n此操作不可恢复": "Delete project %1?\nThis cannot be undone",
    "无法删除项目：\n%1\n\n该项目可能正在使用中":
        "Cannot delete project:\n%1\n\nIt may be in use",
    "项目路径不存在：\n%1\n\n是否仅移除该记录？":
        "Project path does not exist:\n%1\n\nRemove the entry only?",
    "无法移除记录：\n%1": "Cannot remove entry:\n%1",
    "实验列表": "Experiments",
    "选择实验查看详情": "Select an experiment",
    "双击编辑描述": "Double-click to edit the description",
    "＋ 新建": "+ New",
    "确定要删除实验「%1」吗？\n此操作将从磁盘移除实验目录，不可恢复。":
        "Delete experiment \"%1\"?\nIts folder will be removed from disk. This cannot be undone.",
    "实验路径不存在: %1": "Experiment path does not exist: %1",
    # ── 导入 / 导出 ──
    "导出数据集": "Export Dataset",
    "导出路径": "Export path",
    "选择导出文件夹…": "Select export folder…",
    "浏览导出文件夹": "Browse export folder",
    "浏览": "Browse",
    "将导出当前项目的训练集与验证集（不含非训练集）。":
        "Exports the train and val splits. Not-train images are excluded.",
    "加载数据集": "Load Dataset",
    "数据集路径": "Dataset path",
    "选择外部数据集文件夹…": "Select an external dataset folder…",
    "浏览数据集文件夹": "Browse dataset folder",
    "数据集格式": "Format",
    "导入到": "Import into",
    "无源划分时，「保持源划分」按训练集处理":
        "When the source has no split, Keep Source Split imports into Train",
    "保持源划分": "Keep Source Split",
    "按所选格式解析种类": "Read classes from the selected format",
    "解析": "Parse",
    "种类映射（选择每种源类别的处理方式）":
        "Class mapping (choose what to do with each source class)",
    "源种类": "Source",
    "操作": "Action",
    "目标种类": "Target",
    "按映射合并到当前数据集": "Merge into the current dataset using this mapping",
    "不导入": "Skip",
    "当前项目任务：%1": "Project task: %1",
    "　数据集任务：%1": "  Dataset task: %1",
    "　图像数：%1": "  Images: %1",
    # ── 主窗口残留文案 / 参数对话框 ──
    "实验面板": "Experiments",
    "训练指标": "Metrics",
    "项目": "Project",
    "另存为": "Save As",
    "更多参数": "More Parameters",
    "输出信息显示器": "Output",
    "杂项显示器": "Misc",
    "实验": "Experiment",
    "新建实验": "New Experiment",
    "打开实验": "Open Experiment",
    "图像筛选器": "Image Filter",
    "参数初始化": "Init Parameters",
    "生成": "Generate",
    "导入压缩包": "Import Archive",
    "训练模型": "Model",
    "加载训练模型": "Load Model",
    "添加非训练数据": "Add not-train images",
    "VOC转YOLO": "VOC to YOLO",
    "COCO转YOLO": "COCO to YOLO",
    "PNG转YOLO": "PNG to YOLO",
    "参数配置": "Parameters",
    "参数": "Parameters",
    "经验等级": "Level",
    "搜索参数名称或键名…": "Search parameter name or key…",
    "按「综合 / 功能 / 收敛速度 / 数据增强 / 自定义」套用预设参数":
        "Apply a preset: Hybrid / Functional / Speed / Augmentation / Custom",
    "套用预设 ▾": "Presets ▾",
    "把当前相对默认值有改动的参数保存到「自定义」，只需填写名称":
        "Save changed parameters to Custom. Only a name is required.",
    "一次性折叠或展开全部参数分组": "Collapse or expand every group",
    "显示每个参数的类型标注与默认值，便于对照 Ultralytics 文档":
        "Show each parameter's type and default",
    "显示类型": "Show Types",
    "将所有参数恢复为默认值": "Restore every parameter to its default",
    "空": "empty",
    "\n\n仍要添加？": "\n\nAdd anyway?",
    "\n\n确认添加？": "\n\nAdd these images?",
    "\n\n仍要导入？": "\n\nImport anyway?",
    "\n\n确认导入？": "\n\nImport?",
    "\n\n已替换模型：\n%1": "\n\nReplaced model:\n%1",
    # ── 等待窗 / YOLOE 示例 / 日志 ──
    "正在处理…": "Working…",
    "中止": "Stop",
    "中止当前操作，已完成的部分保留": "Stop. Finished items are kept.",
    "撤销": "Undo",
    "中止并撤回本次已完成的所有修改": "Stop and undo every change in this run",
    "选择视觉示例": "Visual Prompts",
    "点击图像以选择视觉示例。没有标注的图像不能作为示例。":
        "Click images to use as visual prompts. Unlabeled images cannot be used.",
    "示例方式": "Prompt mode",
    "图像大小": "Thumbnail",
    "全选": "Select All",
    "取消全选": "Clear All",
    "新建": "New",
    "YOLOE 示例设置": "YOLOE Prompts",
    "无法全选": "Cannot Select All",
    "当前没有带标注的图像": "No labeled images",
    "无法新建提示": "Cannot Create Prompt",
    "请至少选择一张带标注的图像": "Select at least one labeled image",
    "新建提示": "New Prompt",
    "提示名称": "Prompt name",
    "无法删除提示": "Cannot Delete Prompt",
    "请先选择要删除的提示": "Select a prompt to delete",
    "无法生成示例": "Cannot Save Prompts",
    "文本示例：用数据集类别名生成文本嵌入。切换为「视觉」后可勾选带标注的图像。":
        "Text prompts use class names. Switch to Visual to pick labeled images.",
    "文本": "Text",
    "视觉": "Visual",
    "共 %1 张，其中 %2 张有标注，已选 %3 张。点击图像选择视觉示例，没有标注的图像不能选。":
        "%1 images, %2 labeled, %3 selected. Click a labeled image to use it as a visual prompt.",
    "请输入提示名称": "Enter a prompt name",
    "已有同名提示": "A prompt with this name already exists",
    "保存提示失败": "Could not save the prompt",
    "提示不存在": "Prompt does not exist",
    "训练日志详情": "Training Log",
    "背景": "BG",
}

def run_lupdate() -> None:
    TS_PATH.parent.mkdir(parents=True, exist_ok=True)
    lupdate = VENV / "pyside6-lupdate.exe"
    sources = [
        str(ROOT / "openly" / "shell"),
        str(ROOT / "openly" / "share"),
        str(ROOT / "openly" / "ui"),
        str(ROOT / "openly" / "modules" / "annotation"),
        str(ROOT / "openly" / "modules" / "datasets"),
        str(ROOT / "openly" / "modules" / "experiments"),
        str(ROOT / "openly" / "modules" / "training" / "views"),
        str(ROOT / "openly" / "modules" / "training" / "viewmodels"),
        str(ROOT / "openly" / "modules" / "training" / "contracts"),
    ]
    cmd = [
        str(lupdate),
        "-extensions", "py,ui",
        "-no-obsolete",
        *sources,
        "-ts", str(TS_PATH),
    ]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(ROOT))


def _merge_extra_dicts() -> None:
    """合并参数与 Dialog 英文字典。"""
    py = str(ROOT / ".venv" / "Scripts" / "python.exe")
    for gen in (
        ROOT / "tools" / "_gen_param_en.py",
        ROOT / "tools" / "_gen_preset_en.py",
        ROOT / "tools" / "_gen_dialog_en.py",
    ):
        if gen.exists():
            subprocess.check_call([py, str(gen)])
    from tools._param_en import (  # type: ignore
        PARAM_DESC_EN,
        PARAM_NAME_EN,
        PARAM_SECTION_EN,
    )
    from tools._dialog_en import DIALOG_EN  # type: ignore
    from tools._preset_en import PRESET_EN  # type: ignore

    TRANSLATIONS.update(PARAM_NAME_EN)
    TRANSLATIONS.update(PARAM_SECTION_EN)
    TRANSLATIONS.update(PARAM_DESC_EN)
    TRANSLATIONS.update(DIALOG_EN)
    TRANSLATIONS.update(PRESET_EN)


def fill_translations() -> int:
    """用 TRANSLATIONS 填充 .ts，返回填入条数。"""
    tree = ET.parse(TS_PATH)
    root = tree.getroot()
    filled = 0
    for context in root.findall("context"):
        for message in context.findall("message"):
            source_el = message.find("source")
            translation_el = message.find("translation")
            if source_el is None or translation_el is None:
                continue
            source = source_el.text or ""
            # ElementTree 可能把换行源文案拆成 text/tail；拼回来
            if source_el.text is None:
                source = ""
            en = TRANSLATIONS.get(source)
            if not en or en == source:
                continue
            translation_el.text = en
            if "type" in translation_el.attrib:
                del translation_el.attrib["type"]
            filled += 1
    tree.write(TS_PATH, encoding="utf-8", xml_declaration=True)
    return filled


def run_lrelease() -> None:
    lrelease = VENV / "pyside6-lrelease.exe"
    cmd = [str(lrelease), str(TS_PATH), "-qm", str(QM_PATH)]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(ROOT))


def main() -> int:
    if not (VENV / "pyside6-lupdate.exe").exists():
        print("找不到 pyside6-lupdate，请确认 .venv", file=sys.stderr)
        return 1
    sys.path.insert(0, str(ROOT))
    _merge_extra_dicts()
    run_lupdate()
    n = fill_translations()
    unfinished = _count_unfinished()
    print(f"Filled {n} translations; unfinished={unfinished}")
    run_lrelease()
    print(f"Wrote {QM_PATH}")
    return 0


def _count_unfinished() -> int:
    tree = ET.parse(TS_PATH)
    n = 0
    for message in tree.getroot().iter("message"):
        tr_el = message.find("translation")
        if tr_el is not None and tr_el.get("type") == "unfinished":
            n += 1
    return n


if __name__ == "__main__":
    raise SystemExit(main())
