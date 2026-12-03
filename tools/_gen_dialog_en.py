"""从 QCoreApplication.translate(\"Dialog\", ...) 生成英文字典。"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tools" / "_dialog_en.py"

# 完整手工英译（key 为源中文，含换行）
DIALOG_EN: dict[str, str] = {
    "严重错误": "Critical Error",
    "错误": "Error",
    "警告": "Warning",
    "提示": "Info",
    "操作失败": "Operation Failed",
    "操作进行中": "Busy",
    "请先打开项目": "Open a project first",
    "请先打开项目或数据集": "Open a project or dataset first",
    "删除": "Delete",
    "转训练集": "Move to Train",
    "转验证集": "Move to Val",
    "转非训练集": "Move to Not-Train",
    "转未标注集": "Move to Unlabeled",
    "设置标签": "Set Tag",
    "撤销失败": "Undo Failed",
    "已撤销": "Undone",
    "已中止": "Aborted",
    "操作已中止，但部分修改可能未能完全撤回，请检查数据集。":
        "Aborted; some changes may remain. Check the dataset.",
    "操作已撤销，本次已完成的修改已全部恢复。":
        "Undone; completed changes were restored.",
    "操作已中止，此前已完成的修改保持不变。":
        "Aborted; completed changes were kept.",
    "添加种类失败": "Add Class Failed",
    "无法添加种类 %1": "Cannot add class %1",
    "删除种类失败": "Delete Class Failed",
    "无法删除种类 %1\n%2": "Cannot delete class %1\n%2",
    "重命名种类失败": "Rename Class Failed",
    "无法重命名种类到 %1": "Cannot rename class to %1",
    "调整种类排序失败": "Reorder Classes Failed",
    "无法调整种类排序": "Cannot reorder classes",
    "保存标签失败": "Save Label Failed",
    "无法保存 %1 的标签\n%2": "Cannot save label for %1\n%2",
    "批量操作失败": "Batch Operation Failed",
    "确认删除": "Confirm Delete",
    "确定要删除这些图像吗？\n\n%1": "Delete these images?\n\n%1",
    "确认转换": "Confirm Convert",
    "确定要转换这些图像吗？\n\n%1": "Convert these images?\n\n%1",
    "确认设置标签": "Confirm Set Tag",
    "确定要设置标签吗？\n\n%1": "Set tag on these images?\n\n%1",
    "确认添加图像": "Confirm Add Images",
    "确认加载数据集": "Confirm Load Dataset",
    "无需转换": "Nothing to Convert",
    "无需添加": "Nothing to Add",
    "无需导入": "Nothing to Import",
    "无需设置": "Nothing to Set",
    "转换完成": "Convert Done",
    "加载完成": "Load Done",
    "导出完成": "Export Done",
    "添加图像失败": "Add Images Failed",
    "导出图像失败": "Export Images Failed",
    "导出失败": "Export Failed",
    "导出图像": "Export Images",
    "当前筛选条件下没有图像。": "No images match the current filter.",
    "外部数据集中没有可导入的图像。": "No importable images in the dataset.",
    "当前数据集没有训练集或验证集图像。": "No train/val images in the dataset.",
    "当前没有可用种类，请先在类别管理中创建种类后再添加图像。":
        "No classes available. Create classes before adding images.",
    "（无标签）": "(No tag)",
    "（已跳过 %1 张已为 %2 的图像）": "(%1 images already %2 were skipped)",
    "（已跳过 %1 张已为该标签的图像）": "(%1 already-tagged images were skipped)",
    "共 %1 张图像将转为 %2": "%1 images will be moved to %2",
    "共 %1 张图像将设置标签为「%2」。": "%1 images will be tagged \"%2\".",
    "已成功将 %1 张图像转为 %2。": "Moved %1 images to %2.",
    "已成功将 %1 张图像设置标签为「%2」。": "Tagged %1 images as \"%2\".",
    "已成功导入 %1 张图像。": "Imported %1 images.",
    "已导出 %1 张图像到 %2": "Exported %1 images to %2",
    "已导出 %1 张图像（格式 %2）到\n%3":
        "Exported %1 images (format %2) to\n%3",
    "所选 %1 张图像已全部为 %2，无需转换。":
        "All %1 selected images are already %2.",
    "所选 %1 张图像已全部为标签「%2」，无需重复设置。":
        "All %1 selected images already have tag \"%2\".",
    "所选 %1 张图像全部已存在，无需添加。":
        "All %1 selected images already exist.",
    "所选 %1 张图像全部已存在，无需导入。":
        "All %1 selected images already exist.",
    "待添加: %1 张": "To add: %1",
    "待导入: %1 张": "To import: %1",
    "已存在(跳过): %1": "Already present (skipped): %1",
    "删除失败（%1 张图像）\n%2": "Delete failed (%1 images)\n%2",
    "设置标签失败（%1 张图像，标签「%2」）":
        "Set tag failed (%1 images, tag \"%2\")",
    "%1 失败（%2 张图像）\n%3": "%1 failed (%2 images)\n%3",
    "查询待%1的图像失败": "Failed to query images for %1",
    "加载数据集失败": "Load Dataset Failed",
    "导入外部数据集失败\n%1": "Import dataset failed\n%1",
    "导出数据集失败": "Export Dataset Failed",
    "导出 %1 张图像到 %2 失败\n%3": "Export %1 images to %2 failed\n%3",
    "导出到 %1 失败\n%2": "Export to %1 failed\n%2",
    "无法添加 %1 张图像\n%2": "Cannot add %1 images\n%2",
    "无法添加图像": "Cannot add images",
    "数据集任务不匹配": "Dataset Task Mismatch",
    "文件不存在: %1": "File not found: %1",
    "新增种类: %1": "New class: %1",
    "合并种类: %1": "Merge class: %1",
    "跳过种类: %1": "Skip class: %1",
    "种类: %1": "Class: %1",
    "选择种类": "Select Class",
    "请选择图像所属种类:": "Select class for images:",
    "请选择导出格式": "Select export format",
    "请选择导出目录": "Select export folder",
    "仍要添加？\n\n确认添加？": "Still add?\n\nConfirm?",
    "仍要导入？\n\n确认导入？": "Still import?\n\nConfirm?",
    "切换实验": "Switch Experiment",
    "添加实验": "Add Experiment",
    "删除实验": "Delete Experiment",
    "重命名实验": "Rename Experiment",
    "复制实验": "Copy Experiment",
    "重排实验": "Reorder Experiments",
    "添加实验失败": "Add Experiment Failed",
    "删除实验失败": "Delete Experiment Failed",
    "重命名实验失败": "Rename Experiment Failed",
    "复制实验失败": "Copy Experiment Failed",
    "重排实验失败": "Reorder Experiments Failed",
    "切换实验失败": "Switch Experiment Failed",
    "无法创建实验 %1，可能已存在同名实验":
        "Cannot create experiment %1; name may already exist",
    "实验 %1 不存在": "Experiment %1 does not exist",
    "无法删除唯一的实验": "Cannot delete the only experiment",
    "无法删除实验 %1": "Cannot delete experiment %1",
    "无法复制实验 %1": "Cannot copy experiment %1",
    "无法将 %1 重命名为 %2": "Cannot rename %1 to %2",
    "无法切换到实验 %1，目录不存在":
        "Cannot switch to experiment %1; folder missing",
    "无法保存实验列表顺序": "Cannot save experiment order",
    "正在切换实验，无法%1。请稍候完成后再试。":
        "Switching experiment; cannot %1. Try again later.",
    "当前正在训练/验证/预测/导出，无法%1。请等待完成或先停止后再试。":
        "Busy with train/val/predict/export; cannot %1.",
    "训练完成": "Training Finished",
    "验证完成": "Validation Finished",
    "预测完成": "Prediction Finished",
    "训练失败": "Training Failed",
    "验证失败": "Validation Failed",
    "预测失败": "Prediction Failed",
    "训练已停止": "Training Stopped",
    "验证已停止": "Validation Stopped",
    "预测已停止": "Prediction Stopped",
    "训练已成功完成。": "Training completed successfully.",
    "验证已成功完成。": "Validation completed successfully.",
    "预测已成功完成，共 %1 张图像。":
        "Prediction completed for %1 images.",
    "模型已导出。": "Model exported.",
    "模型已导出到：\n%1": "Model exported to:\n%1",
    "无法验证": "Cannot validate",
    "无法预测": "Cannot predict",
    "无法导出": "Cannot export",
    "当前任务类型不支持钢笔模式": "Pen mode is not supported for this task",
    "当前任务类型不支持铅笔模式": "Pencil mode is not supported for this task",
    "当前项目没有类别，无法进入标注模式":
        "No classes in project; cannot annotate",
    "请先选择图像，再进入标注模式": "Select an image before annotating",
    "没有预测标签可转换为真实标签": "No predictions to convert",
    "禁止模式下无法使用铅笔，请先切换到编辑或新增模式":
        "Pencil disabled in lock mode; switch to edit or add",
    "禁止模式下无法修改分类标签，请先切换到编辑模式":
        "Cannot edit class labels in lock mode; switch to edit",
    "无法选中": "Cannot Select",
    "语义分割的 background 表示未覆盖区域，不可标注，请选择其他类别。":
        "In semantic seg, background is unlabeled area and cannot be painted.",
    "已替换模型：\n%1": "Replaced model:\n%1",
    "\n\n仍要添加？": "\n\nAdd anyway?",
    "\n\n确认添加？": "\n\nAdd these images?",
    "\n\n仍要导入？": "\n\nImport anyway?",
    "\n\n确认导入？": "\n\nImport?",
    "\n\n已替换模型：\n%1": "\n\nReplaced model:\n%1",
    "混淆矩阵文件种类与当前种类不匹配":
        "Confusion matrix classes do not match the current classes",
}


def main() -> None:
    pat = re.compile(
        r'QCoreApplication\.translate\(\s*"Dialog"\s*,\s*"((?:\\.|[^"\\])*)"',
        re.S,
    )
    found: set[str] = set()
    for path in (ROOT / "openly").rglob("*.py"):
        if "ultralytics" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for m in pat.finditer(text):
            found.add(m.group(1).replace("\\n", "\n"))

    missing = sorted(found - set(DIALOG_EN))
    mapping = dict(DIALOG_EN)
    for src in missing:
        # 未覆盖的仍写入中文占位，后续可补
        mapping[src] = src

    lines = [
        '"""Dialog 上下文英文字典（供 build_i18n 合并）。"""',
        "from __future__ import annotations",
        "",
        "DIALOG_EN = {",
    ]
    for k, v in sorted(mapping.items()):
        lines.append(f"    {k!r}: {v!r},")
    lines.append("}")
    lines.append("")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} total={len(mapping)} missing_en={len(missing)}")
    for s in missing[:30]:
        print("MISSING:", repr(s)[:120])


if __name__ == "__main__":
    main()
