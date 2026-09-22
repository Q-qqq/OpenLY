#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""semantic 标注 UI 逻辑验证（offscreen 无显示环境）。

覆盖：
1. VM：semantic 任务存储、禁选索引、默认索引
2. VM：on_class_selected(0) 拦截、on_classes_changed 修正 tool.cls
3. Tool：load_instances 后 ignore 调色板置灰（qcolors/colors）
4. EditableListWidget：disabled_rows → 不可选中 + select_item 拦截
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.modules.annotation.viewmodels.annotation_vm import AnnotationViewModel
from openly.modules.annotation.views.annotationtools.registry import (
    create_annotation_tool,
)
from openly.modules.annotation.views.annotationtools import SemanticTool
from openly.ui.widgets.editable_list import EditableListWidget


def _attach_tool_factory(vm: AnnotationViewModel) -> None:
    """测试里没有 Panel，把工厂接到 ``tool_create_requested``。"""
    def _on_create(task: str) -> None:
        vm.set_tool(create_annotation_tool(task, None))
    vm.tool_create_requested.connect(_on_create)


def test_vm_semantic() -> None:
    """VM 语义任务：task 存储、禁选、默认索引、拦截与修正。"""
    vm = AnnotationViewModel()
    _attach_tool_factory(vm)
    assert vm.get_disabled_class_indices() == set(), "非语义任务无禁用项"

    vm.on_project_loaded("semantic")
    assert vm.is_semantic_task
    assert isinstance(vm.tool, SemanticTool), "semantic 任务应创建 SemanticTool"
    assert vm.tool.task == "semantic", "tool.task 应为 semantic"
    assert vm.get_disabled_class_indices() == {0}, "语义任务应禁用 background"

    # 初始 tool.cls = 0 → on_classes_changed 修正为 1
    vm.on_classes_changed(["background", "A", "ignore"])
    assert vm.tool.cls == 1, f"tool.cls 应修正为 1，实际 {vm.tool.cls}"

    # 拦截 background 选中：cls 保持原值
    vm.on_class_selected(0)
    assert vm.tool.cls == 1, "on_class_selected(0) 应被拦截"

    # 正常选中 ignore（最后索引）与普通类
    vm.on_class_selected(2)
    assert vm.tool.cls == 2
    vm.on_class_selected(1)
    assert vm.tool.cls == 1
    print("  [PASS] VM 语义任务禁选/修正逻辑")


def test_project_load_sequence() -> None:
    """模拟 MainWindow 加载时序：classes_changed 先于 tool 创建。

    on_classes_changed 的修正分支在 tool 创建前不满足（tool 为 None），
    on_project_loaded 创建 tool 后必须自行兜底修正默认类别。
    """
    vm = AnnotationViewModel()
    _attach_tool_factory(vm)
    received: list[list[str]] = []
    vm.classes_changed.connect(lambda names: received.append(list(names)))
    # ① dataset_vm.on_project_loaded → classes_changed 发射（tool 尚未创建）
    vm.on_classes_changed(["background", "A", "ignore"])
    assert vm.tool is None, "加载时序中此时 tool 应尚未创建"

    # ② annotation_vm.on_project_loaded → 创建 tool
    vm.on_project_loaded("semantic")
    assert vm.tool is not None
    assert vm.tool.cls == 1, f"on_project_loaded 后 tool.cls 应为 1，实际 {vm.tool.cls}"
    assert len(received) == 2, "on_project_loaded 后应重发 classes_changed（禁用集需在 _task 更新后刷新）"

    # ③ 切换回 segment 项目：禁用集应随任务变更刷新
    vm.on_project_loaded("segment")
    assert not vm.is_semantic_task
    assert len(received) == 3, "任务变更后应重发 classes_changed 清除旧禁用集"
    print("  [PASS] 项目加载时序：tool 创建后默认类别兜底修正")


def test_tool_ignore_color() -> None:
    """Tool：load_instances 后 ignore 调色板置灰。"""
    vm = AnnotationViewModel()
    _attach_tool_factory(vm)
    vm.on_project_loaded("semantic")
    inst = AnnotationInstances(normalized=True, im_file="x.jpg",
                               class_names=["background", "A", "B", "ignore"])
    vm.load_instances(true_instances=inst)
    tool = vm.tool
    assert len(tool._qcolors) == 4
    assert tool._qcolors[-1] == QColor(96, 96, 96), f"ignore 应置灰，实际 {tool._qcolors[-1].name()}"
    assert tool._colors[-1] == [96, 96, 96], "colors 列表 ignore 应置灰"
    assert tool._qcolors[1] != QColor(96, 96, 96), "普通类不应置灰"

    # 非语义任务不受影响
    vm2 = AnnotationViewModel()
    _attach_tool_factory(vm2)
    vm2.on_project_loaded("segment")
    inst2 = AnnotationInstances(normalized=True, im_file="x.jpg",
                                class_names=["a", "b", "c"])
    vm2.load_instances(true_instances=inst2)
    assert vm2.tool._qcolors[-1] != QColor(96, 96, 96), "segment 任务的最后一类不应置灰"
    print("  [PASS] ignore 调色板置灰（仅 semantic）")


def test_editable_list_disabled() -> None:
    """EditableListWidget：disabled_rows 生效。"""
    w = EditableListWidget()
    w.set_items(["background", "A", "ignore"], None, disabled_rows={0})

    item0 = w._model.item(0)
    item1 = w._model.item(1)
    assert not (item0.flags() & Qt.ItemFlag.ItemIsEnabled), "行 0 应禁用"
    assert item1.flags() & Qt.ItemFlag.ItemIsEnabled, "行 1 应可用"

    # 填充后 currentIndex 不应落在禁用行（视觉上不高亮 background）
    assert w._list_view.currentIndex().row() == 1, \
        f"填充后 currentIndex 应移到第一个可用行，实际 {w._list_view.currentIndex().row()}"
    w.select_item(1)
    assert w._list_view.currentIndex().row() == 1

    # select_item 对禁用行无效果
    w.select_item(0)
    assert w._list_view.currentIndex().row() != 0 or w._list_view.currentIndex().row() < 0, \
        "禁用行不应被编程选中"
    w.select_item(1)
    assert w._list_view.currentIndex().row() == 1, "可用行应可选中"

    # 不传 disabled_rows 时全部可用（默认行为不变）
    w.set_items(["a", "b"], None)
    assert w._model.item(0).flags() & Qt.ItemFlag.ItemIsEnabled
    print("  [PASS] EditableListWidget 禁用项")


if __name__ == "__main__":
    try:
        test_vm_semantic()
        test_project_load_sequence()
        test_tool_ignore_color()
        test_editable_list_disabled()
        print("\n" + "=" * 50)
        print("[PASS] 全部标注 UI 逻辑测试通过！")
        print("=" * 50)
    except Exception:
        import traceback
        print(f"\n[FAIL] 测试失败")
        traceback.print_exc()
        sys.exit(1)
