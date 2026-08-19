"""数据集 ViewModel —— Qt 感知的外观层。

包装 ``DatasetModel``，提供 Qt 信号接口。
合并了原 ``SiftViewModel`` 的筛选/搜索/批量操作逻辑。
从 ``APP.Data.datasets.Dataset(QObject)`` 迁移。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import shutil

import qasync
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QDialogButtonBox, QFileDialog

from openly.core.observable import Observable
from openly.data.validation import format_im_files
from openly.modules.datasets.contracts.DataMutation import DataMutation
from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.dataset_model import DatasetModel
from openly.share import LOGGER, _run_in_thread
from openly.ui.framework.dialogs import InputDialog, MessageDialog
from openly.share.datamodel.AnnotationInstances import AnnotationInstances


class DatasetViewModel(Observable):
    """数据集 ViewModel —— 将纯 Python 模型连接到 Qt 信号/槽。

    包含筛选/搜索/批量操作逻辑（原 SiftViewModel）。
    """

    # ── 数据变更信号 ──
    data_mutated = Signal(DataMutation)   # 增/删/改后 emit，ImageListModel 精准更新
    classes_changed = Signal(list)        # 种类变更后 emit，View 刷新下拉框

    # ── 数据块就绪信号（供 View 连接 → ImageListModel.append_data）──
    total_count_ready = Signal(int)        # 查询总数就绪
    data_block_ready = Signal(list)        # 数据块就绪（list[ImageInfo]，已填充 full_path）

    # ── 生命周期信号 ──
    project_loaded = Signal()              # on_project_loaded 完成后 emit，View 做一次性 UI 设置
    experiment_loaded = Signal()           # on_experiment_loaded 完成后 emit，View 重置指标筛选

    # ── 选中图像信号 ──
    selection_changed = Signal(AnnotationInstances, AnnotationInstances)
    # true_instances, pred_instances
    selection_cleared = Signal()  # 选区变为空（全部删除/筛选无结果）→ 下游清空当前标注会话

    # ── 筛选相关信号 ──
    total_count_changed = Signal(int)       # 筛选总数变更
    filter_conditions_changed = Signal(str) # 筛选条件变更，View 连接以刷新图像列表
    metric_totals_changed = Signal(int, int, int)  # TP/FP/FN 总数变更
    reselect_requested = Signal()  # 预测完成 → 当前选中图像在更新列表中需重新选中
    # ── 日期哨兵值（等于该值时不筛选） ──
    DATE_MIN = "2000-01-01"
    DATE_MAX = "2099-12-31"

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._model = DatasetModel()
        self._busy = False  # 防重入

        # ── 筛选状态 ──
        self._selected_class: str = ""
        self._date_start: str = self.DATE_MIN
        self._date_end: str = self.DATE_MAX
        self._selected_tags: str = ""
        self._selected_metric: str = ""  # TP/FP/FN 筛选
        self._selected_dataset: str = "all"
        self._search_text: str = ""
        self._selected_id: str = ""
        self._selected_filename: str = ""  # 当前选中图像，供预测完成后判断是否需要重新选中
        self._selected_pred_cls: str = ""  # pred_cls 筛选（逗号分隔的类别 ID）

    # ═══════════════════════════════════════════════════════
    # ImageListModel 信号槽（供 View 直接连接，View 层无逻辑）
    # ═══════════════════════════════════════════════════════

    def on_count_requested(self, conditions: str) -> None:
        """响应 ImageListModel.CountRequested 信号。

        查询总数后通过 ``total_count_ready`` 信号发出，
        View 将其连接到 ``ImageListModel.set_total_count()``。

        ``conditions`` 为纯条件表达式（不含 WHERE 关键字），
        由 ``ImageListModel`` 从 ``filter_conditions_changed`` 信号接收后转发。

        Args:
            conditions: SQL WHERE 条件表达式（不含 "WHERE" 关键字）。
        """
        where = f"WHERE {conditions}" if conditions else ""
        count = self._model.query_count(where)
        self.total_count_ready.emit(count)

    def on_data_block_requested(self, offset: int, limit: int, conditions: str) -> None:
        """响应 ImageListModel.DataBlockRequested 信号。

        查询数据库、转换为 ImageInfo、填充 full_path 后
        通过 ``data_block_ready`` 信号发出，
        View 将其连接到 ``ImageListModel.append_data()``。

        ``conditions`` 为纯条件表达式（不含 WHERE 关键字），
        由 ``ImageListModel`` 从 ``filter_conditions_changed`` 信号接收后转发。

        Args:
            offset: 起始行号。
            limit: 最大返回行数。
            conditions: SQL WHERE 条件表达式（不含 "WHERE" 关键字）。
        """
        where = f"WHERE {conditions}" if conditions else ""
        rows = self._model.query_images(where, offset, limit)
        infos = [ImageInfo.from_dict(row) for row in rows]
        self.enrich_image_infos(infos)
        self.data_block_ready.emit(infos)

    # ═══════════════════════════════════════════════════════
    # 数据库查询委托（供外部直接调用，非信号路径）
    # ═══════════════════════════════════════════════════════

    def query_count(self, conditions: str = "") -> int:
        """查询符合条件的图像记录总数。委托给 Model。"""
        return self._model.query_count(conditions)

    def query_images(
        self, conditions: str = "", start_row: int = 0, load_count: int = 1_000_000_000
    ) -> list[dict]:
        """查询图像记录。委托给 Model。"""
        return self._model.query_images(conditions, start_row, load_count)

    # ═══════════════════════════════════════════════════════
    # 初始化（级联委托给 Model）
    # ═══════════════════════════════════════════════════════

    def on_project_loaded(self, init_task: str) -> None:
        """初始化项目数据集。委托给 Model，完成后通知 View。

        Args:
            init_task: 任务类型。
        """
        try:
            self._model.on_project_loaded(init_task)
            self.classes_changed.emit(list(self._model.class_names))
            self.project_loaded.emit()
            LOGGER.info(f"数据集项目加载完成 task={init_task} classes={len(self._model.class_names)}")
        except Exception:
            LOGGER.exception(f"数据集项目加载失败 task={init_task}")

    def on_experiment_loaded(self) -> None:
        """初始化实验混淆矩阵。委托给 Model，完成后通知 View。

        实验路径由 ``PATHES.set_experiment_dir()`` 在源头配置。
        """
        try:
            self._model.on_experiment_loaded()
            self.experiment_loaded.emit()
        except Exception:
            LOGGER.exception("数据集实验加载失败")

    # ═══════════════════════════════════════════════════════
    # 项目 & 实验状态（从 Model 读取，供 View 使用）
    # ═══════════════════════════════════════════════════════

    # ═══════════════════════════════════════════════════════
    # 委托方法（已有）
    # ═══════════════════════════════════════════════════════

    @property
    def task(self) -> str:
        return self._model.task

    @property
    def class_names(self) -> list[str]:
        return self._model.class_names

    def add_class(self, name: str) -> None:
        """添加新种类。"""
        try:
            self._model.addClass(name)
            self.classes_changed.emit(list(self._model.class_names))
            LOGGER.info(f"添加种类成功 name={name}")
        except Exception:
            LOGGER.exception(f"添加种类失败 name={name}")
            MessageDialog.critical(self.parent(), "添加种类失败", f"无法添加种类 {name}")

    @qasync.asyncSlot()
    async def delete_class(self, idx: int, on_completed=None) -> None:
        """删除指定索引的种类。"""
        if self._busy:
            LOGGER.warning(f"delete_class 调用时操作正忙，跳过")
            return
        self._busy = True
        try:
            await self._model.deleteClass(idx)
            LOGGER.info(f"删除种类成功 idx={idx} name={self.class_names[idx] if idx < len(self.class_names) else '?'}")
        except ValueError as e:
            # 业务校验失败（如锁定种类禁止删除）：warning 弹窗，无需 traceback
            LOGGER.warning(f"删除种类被拒绝 idx={idx} name={self.class_names[idx] if idx < len(self.class_names) else '?'}: {e}")
            MessageDialog.warning(self.parent(), "删除种类失败", str(e))
        except Exception as e:
            LOGGER.exception(f"删除种类失败 idx={idx} name={self.class_names[idx] if idx < len(self.class_names) else '?'}")
            MessageDialog.critical(self.parent(), "删除种类失败", f"无法删除种类 {self.class_names[idx] if idx < len(self.class_names) else '?'}\n{e}")
        finally:
            self._busy = False
            self.classes_changed.emit(list(self._model.class_names))
            if on_completed:
                on_completed()

    def rename_class(self, idx: int, new_name: str) -> None:
        """重命名指定索引的种类。"""
        try:
            self._model.renameClass(idx, new_name)
            self.classes_changed.emit(list(self._model.class_names))
            LOGGER.info(f"重命名种类成功 idx={idx} new_name={new_name}")
        except ValueError as e:
            # 业务校验失败（如锁定种类禁止重命名）：warning 弹窗，无需 traceback
            LOGGER.warning(f"重命名种类被拒绝 idx={idx} new_name={new_name}: {e}")
            MessageDialog.warning(self.parent(), "重命名种类失败", str(e))
        except Exception:
            LOGGER.exception(f"重命名种类失败 idx={idx} new_name={new_name}")
            MessageDialog.critical(self.parent(), "重命名种类失败", f"无法重命名种类到 {new_name}")

    def reorder_class(self, from_idx: int, to_idx: int) -> None:
        """调整种类排序。"""
        try:
            self._model.changeClass(from_idx, to_idx)
            self.classes_changed.emit(list(self._model.class_names))
            LOGGER.info(f"调整种类排序成功 from={from_idx} to={to_idx}")
        except ValueError as e:
            # 业务校验失败（如锁定种类禁止移动）：warning 弹窗，无需 traceback
            LOGGER.warning(f"调整种类排序被拒绝 from={from_idx} to={to_idx}: {e}")
            MessageDialog.warning(self.parent(), "调整种类排序失败", str(e))
        except Exception:
            LOGGER.exception(f"调整种类排序失败 from={from_idx} to={to_idx}")
            MessageDialog.critical(self.parent(), "调整种类排序失败", "无法调整种类排序")

    def img_infos(self) -> list[ImageInfo]:
        return self._model.img_infos()

    def read_label(self, im_file, width: int, height: int) -> AnnotationInstances:
        info = ImageInfo(filename=Path(im_file).name, width=width, height=height)
        return self._model.getLabel(info)[0]

    def get_image_full_path(self, info: ImageInfo) -> Path:
        """从 ImageInfo 推导图像全路径。"""
        return self._model.get_image_full_path(info)

    def enrich_image_infos(self, infos: list[ImageInfo]) -> list[ImageInfo]:
        """填充 ImageInfo 的 full_path 和标注数据字段。

        在从数据库查询后、传递给 ImageListModel 之前调用，
        使 ``ImageInfo.full_path`` 携带原图绝对路径，
        供 Delegate 通过 ``FilePathRole`` 获取。

        同步读取 YOLO 标签文件，将真实标签和预测标签分别挂载到
        ``info.annotations`` 和 ``info.pred_annotations`` 字段，
        供 Delegate 在缩略图上绘制以及 on_image_selected 直接使用。

        Args:
            infos: 从 DB 字典转换后的 ImageInfo 列表（full_path 为空）。

        Returns:
            已填充 full_path 和标注数据的同一批 ImageInfo 列表（原地修改）。
        """
        for info in infos:
            info.full_path = str(self._model.get_image_full_path(info))
            self._enrich_single_annotation(info)
        return infos

    def _enrich_single_annotation(self, info: ImageInfo) -> None:
        """为单个 ImageInfo 加载标注数据。

        调用 Model 的 getLabel 读取标签文件，将结果挂载到
        info.annotations 和 info.pred_annotations。
        空的 AnnotationInstances 也保留（包含 class_names、ori_shape 等信息）。
        失败时两字段保持 None（标签文件缺失是正常情况）。

        Args:
            info: 已填充 full_path 的 ImageInfo（原地修改）。
        """
        try:
            true_inst, pred_inst = self._model.getLabel(info)
            info.annotations = true_inst  # 即使为空也保留（含 class_names 等元信息）
            info.pred_annotations = pred_inst
        except Exception:
            LOGGER.exception(f"加载标注失败（可能无标签文件） filename={info.filename}")
            info.annotations = None
            info.pred_annotations = None

    def on_image_selected(self, info: ImageInfo) -> None:
        """图像列表选中项变更 → 重新从磁盘读取标注数据并发送。

        Args:
            info: 选中的 ImageInfo 实例（full_path 已填充）。
        """
        self._selected_filename = info.filename
        try:
            true_inst, pred_inst = self._model.getLabel(info)
        except Exception:
            true_inst = AnnotationInstances()
            pred_inst = None
        self.selection_changed.emit(true_inst, pred_inst)

    def on_selection_cleared(self) -> None:
        """图像列表选区变为空 → 通知下游清空当前标注会话。

        由 View 在 selectionChanged 得到空选区时调用（全部删除/筛选无结果）。
        不发射 selection_changed（None 语义模糊），改用专用信号。
        """
        self._selected_filename = None
        self.selection_cleared.emit()

    @property
    def selected_filename(self) -> str:
        """当前选中的图像文件名（供 View 修改操作后重新定位）。"""
        return self._selected_filename

    @qasync.asyncSlot()
    async def save_label(self, instances: AnnotationInstances) -> None:
        """保存标注标签。整个流程在后台线程执行，不阻塞主线程。

        包括文件 IO、数据库查询、信号发射全部移入后台线程，
        避免同步读盘操作导致界面卡顿。

        Args:
            instances: 已保存的标注数据（调用方已做深拷贝）。
        """
        try:
            await _run_in_thread(self._do_save_label, instances)
        except Exception as e:
            LOGGER.exception(f"保存标签失败 file={Path(instances.im_file).name}")
            MessageDialog.critical(self.parent(), "保存标签失败", f"无法保存 {Path(instances.im_file).name} 的标签\n{e}")

    def _do_save_label(self, instances: AnnotationInstances) -> None:
        """后台线程：保存标签 + 读回 + 发射 data_mutated。

        所有同步操作（DB 查询、enrich_image_infos 读盘、信号发射）均在
        后台线程执行，完成后主线程通过 queued signal 接收更新。
        """
        # 在后台线程中运行 async Save_label（asyncio.run 创建临时事件循环）
        asyncio.run(self._model.Save_label(instances))
        filename = Path(instances.im_file).name
        img_info = self._model.get_img_info(filename)
        self.enrich_image_infos([img_info])
        img_info.annotations = instances
        mutation = DataMutation(
            action="modified", filenames=[filename],
            new_infos=[img_info],
        )
        # 跨线程信号：Qt AutoConnection 自动以 QueuedConnection 排入主线程
        self.data_mutated.emit(mutation)

    # ═══════════════════════════════════════════════════════
    # 筛选参数 setter
    # ═══════════════════════════════════════════════════════

    def set_class_filter(self, cls: str) -> None:
        """设置类别筛选条件。

        下拉框显示名称，内部映射为索引，与 classes 字段的索引存储格式匹配。
        """
        val = cls.strip()
        if val and val != "all":
            try:
                idx = self._model.class_names.index(val)
                val = str(idx)
            except ValueError:
                val = ""  # 未找到对应名称，不筛选
        self._selected_class = val
        self._apply_filters()

    def set_date_range(self, start: str, end: str) -> None:
        """设置日期筛选范围。

        Args:
            start: 起始日期 "yyyy-MM-dd"，等于 DATE_MIN 时不限制。
            end: 结束日期 "yyyy-MM-dd"，等于 DATE_MAX 时不限制。
        """
        self._date_start = start
        self._date_end = end
        self._apply_filters()

    def set_dataset_filter(self, ds: str) -> None:
        self._selected_dataset = ds
        self._apply_filters()

    def set_tag_filter(self, tag: str) -> None:
        self._selected_tags = tag.strip()
        self._apply_filters()

    def set_metric_filter(self, value: str) -> None:
        """设置 TP/FP/FN 筛选条件。

        Args:
            value: 筛选值（"all" / "TP>0" / "FP>0" / "FN>0"）。
        """
        self._selected_metric = value.strip()
        self._apply_filters()

    def set_search(self, text: str) -> None:
        self._search_text = text.strip()
        self._apply_filters()

    def set_id_filter(self, id_text: str) -> None:
        self._selected_id = id_text.strip()
        self._apply_filters()

    def set_pred_cls_filter(self, value: str) -> None:
        """设置 pred_cls 筛选条件。

        Args:
            value: 筛选值（"all" / 类别名称）。
        """
        val = value.strip()
        if val and val != "all":
            try:
                idx = self._model.class_names.index(val)
                val = str(idx)
            except ValueError:
                val = ""  # 未找到对应名称，不筛选
        self._selected_pred_cls = val
        self._apply_filters()

    # ═══════════════════════════════════════════════════════
    # 筛选逻辑
    # ═══════════════════════════════════════════════════════

    def reset_filters(self) -> None:
        """重置所有筛选条件。"""
        self._selected_class = ""
        self._date_start = self.DATE_MIN
        self._date_end = self.DATE_MAX
        self._selected_tags = ""
        self._selected_metric = ""
        self._selected_dataset = "all"
        self._search_text = ""
        self._selected_id = ""
        self._selected_pred_cls = ""
        self._apply_filters()

    def refresh(self) -> None:
        """强制刷新筛选结果。"""
        self._apply_filters()

    def _apply_filters(self) -> None:
        """构建 SQL WHERE 条件并查询数据库。"""
        if self._model is None:
            return

        cond_str = self._build_conditions()
        where = f"WHERE {cond_str}" if cond_str else ""
        total = self._model.query_count(where)
        self.total_count_changed.emit(total)
        self.filter_conditions_changed.emit(cond_str)

        # ── 查询 TP/FP/FN 总数 ──
        tp, fp, fn = self._model.query_metric_totals(where)
        self.metric_totals_changed.emit(tp, fp, fn)

    def _refresh_total_count(self) -> None:
        """仅刷新筛选总数，不触发列表重载（数据变更后使用）。"""
        cond_str = self._build_conditions()
        where = f"WHERE {cond_str}" if cond_str else ""
        total = self._model.query_count(where)
        self.total_count_changed.emit(total)

    def _build_conditions(self) -> str:
        """构建当前筛选条件的 SQL WHERE 表达式（不含 WHERE 关键字）。"""
        conditions = []

        # id 过滤
        id_text = self._selected_id
        if id_text and id_text.isnumeric():
            conditions.append(f"id = {int(id_text)}")

        # 日期范围过滤
        if self._date_start and self._date_start != self.DATE_MIN:
            conditions.append(f"date(datetime(added_date, 'unixepoch')) >= date('{self._date_start}')")
        if self._date_end and self._date_end != self.DATE_MAX:
            conditions.append(f"date(datetime(added_date, 'unixepoch')) <= date('{self._date_end}')")

        # 数据集过滤
        ds = self._selected_dataset
        if ds and ds != "all" and ds != "总样本集":
            if ds == "训练集":
                conditions.append("train_val = 'train'")
            elif ds == "验证集":
                conditions.append("train_val = 'val'")
            elif ds in ("非训练集", "not_train"):
                conditions.append("train_val = 'not_train'")
            else:
                conditions.append(f"train_val = '{ds}'")

        # 类别过滤（classes 存储索引，格式 "0,1," 末尾带逗号，LIKE 精确匹配）
        cls = self._selected_class
        if cls and cls != "all":
            if "," in cls:
                sub_conditions = [
                    f"classes LIKE '%{c.strip()},%'"
                    for c in cls.split(",") if c.strip()
                ]
                if sub_conditions:
                    conditions.append("(" + " OR ".join(sub_conditions) + ")")
            else:
                conditions.append(f"classes LIKE '%{cls},%'")

        # TP/FP/FN 指标过滤
        metric = self._selected_metric
        if metric and metric != "all":
            if metric == "TP>0":
                conditions.append("tp > 0")
            elif metric == "FP>0":
                conditions.append("fp > 0")
            elif metric == "FN>0":
                conditions.append("fn > 0")

        # pred_cls 过滤（格式 "0,1," 末尾带逗号，LIKE 精确匹配）
        pred_cls = self._selected_pred_cls
        if pred_cls and pred_cls != "all":
            conditions.append(f"pred_cls LIKE '%{pred_cls},%'")

        # 标签过滤
        tag = self._selected_tags
        if tag:
            conditions.append(f"tags LIKE '%{tag}%'")

        # 搜索过滤
        search = self._search_text
        if search:
            conditions.append(f"filename LIKE '%{search}%'")

        return " AND ".join(conditions)

    # ═══════════════════════════════════════════════════════
    # 批量操作
    # ═══════════════════════════════════════════════════════

    @qasync.asyncSlot()
    async def batch_operation(
        self, ops: str, img_infos: list[ImageInfo], on_completed=None,
    ) -> None:
        """执行批量操作（后台执行）。

        Args:
            ops: 操作名称（"删除" / "转训练集" / "转验证集" / "转未标注集" / "设置标签"）。
            img_infos: 选中的图像信息列表。
            on_completed: 操作完成后的回调（可选，无参数）。
        """
        if not img_infos:
            return
        if self._busy:
            LOGGER.warning(f"batch_operation 调用时操作正忙 ops={ops}，跳过")
            return

        if ops == "删除":
            # 删除前确认，提供详细信息
            detail = f"共 {len(img_infos)} 张图像将被永久删除，此操作不可撤销。"
            result = MessageDialog.question(
                self.parent(), "确认删除", f"确定要删除这些图像吗？\n\n{detail}",
                buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
            )
            if result != QDialogButtonBox.Yes:
                return
            self._busy = True
            filenames = [info.filename for info in img_infos]
            try:
                await self._model.delete_image(filenames)
                LOGGER.info(f"批量删除完成 count={len(img_infos)}")
                mutation = DataMutation(action="deleted", filenames=filenames)
            except Exception as e:
                LOGGER.exception(f"批量删除失败 count={len(img_infos)}")
                MessageDialog.critical(self.parent(), "批量操作失败", f"删除失败（{len(img_infos)} 张图像）\n{e}")
                return
            finally:
                self._busy = False
            self.data_mutated.emit(mutation)
            self._refresh_total_count()
            if on_completed:
                on_completed()
            return

        if ops in ("转训练集", "转验证集", "转未标注集"):
            target = {
                "转训练集": "train", "转验证集": "val",
                "转非训练集": "not_train",
                "转未标注集": "not_train",  # 向后兼容旧 UI 字符串
            }[ops]

            # 过滤掉已为目标值的图像
            to_convert = [i for i in img_infos if i.train_val != target]
            skipped = len(img_infos) - len(to_convert)
            if not to_convert:
                MessageDialog.information(
                    self.parent(), "无需转换",
                    f"所选 {len(img_infos)} 张图像已全部为 {ops}，无需转换。",
                )
                return

            # 转换前确认
            detail = f"共 {len(to_convert)} 张图像将转为 {ops}"
            if skipped > 0:
                detail += f"（已跳过 {skipped} 张已为 {ops} 的图像）"
            result = MessageDialog.question(
                self.parent(), "确认转换", f"确定要转换这些图像吗？\n\n{detail}",
                buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
            )
            if result != QDialogButtonBox.Yes:
                return
            self._busy = True
            filenames = [info.filename for info in to_convert]
            try:
                await self._model.change_image(to_convert, target)
                LOGGER.info(f"批量转换完成 ops={ops} count={len(to_convert)}")
                infos = [self._model.get_img_info(fn) for fn in filenames]
                # 填充 full_path 和标注（train_val 变更不影响标注内容）
                self.enrich_image_infos(infos)
                mutation = DataMutation(
                    action="modified", filenames=filenames,
                    new_infos=infos,
                )
            except Exception as e:
                LOGGER.exception(f"批量转换失败 ops={ops} count={len(to_convert)}")
                MessageDialog.critical(self.parent(), "批量操作失败", f"{ops} 失败（{len(to_convert)} 张图像）\n{e}")
                return
            finally:
                self._busy = False
            self.data_mutated.emit(mutation)
            self._refresh_total_count()
            MessageDialog.information(
                self.parent(), "转换完成",
                f"已成功将 {len(to_convert)} 张图像转为 {ops}。",
            )
            if on_completed:
                on_completed()
            return

        if ops == "设置标签":
            # 从 img_infos 中提取统一的标签值（View 层已设置）
            tag = img_infos[0].tags
            tag_display = tag if tag else "（无标签）"

            # 从 DB 获取原始 tags，过滤掉已为该标签的图像
            filenames_all = [info.filename for info in img_infos]
            db_infos = {fn: self._model.get_img_info(fn) for fn in filenames_all}
            to_set = [i for i in img_infos if db_infos[i.filename].tags != tag]
            skipped = len(img_infos) - len(to_set)
            if not to_set:
                MessageDialog.information(
                    self.parent(), "无需设置",
                    f"所选 {len(img_infos)} 张图像已全部为标签「{tag_display}」，无需重复设置。",
                )
                if on_completed:
                    on_completed()
                return

            # 设置前确认
            detail = f"共 {len(to_set)} 张图像将设置标签为「{tag_display}」。"
            if skipped > 0:
                detail += f"（已跳过 {skipped} 张已为该标签的图像）"
            result = MessageDialog.question(
                self.parent(), "确认设置标签", f"确定要设置标签吗？\n\n{detail}",
                buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
            )
            if result != QDialogButtonBox.Yes:
                return

            self._busy = True
            filenames = [info.filename for info in to_set]
            try:
                self._model.setTags(to_set)
                LOGGER.info(f"批量设置标签完成 tag={tag_display} count={len(to_set)}")
                infos = [self._model.get_img_info(fn) for fn in filenames]
                # 填充 full_path 和标注（tags 变更不影响标注内容）
                self.enrich_image_infos(infos)
                mutation = DataMutation(
                    action="modified", filenames=filenames,
                    new_infos=infos,
                )
            except Exception:
                LOGGER.exception(f"设置标签失败 tag={tag_display} count={len(to_set)}")
                MessageDialog.critical(
                    self.parent(), "批量操作失败",
                    f"设置标签失败（{len(to_set)} 张图像，标签「{tag_display}」）",
                )
                return
            finally:
                self._busy = False
            self.data_mutated.emit(mutation)
            MessageDialog.information(
                self.parent(), "设置标签",
                f"已成功将 {len(to_set)} 张图像设置标签为「{tag_display}」。",
            )
            if on_completed:
                on_completed()
            return

    @qasync.asyncSlot()
    async def batch_operation_all(self, ops: str) -> None:
        """对当前筛选条件下的**全部**图像执行批量操作（需查询全部数据后执行）。

        Args:
            ops: 操作名称（"删除" / "转训练集" / "转验证集" / "转非训练集"）。
        """
        cond_str = self._build_conditions()
        where = f"WHERE {cond_str}" if cond_str else ""
        rows = self._model.query_images(where)  # 不限量，查询全部
        if not rows:
            MessageDialog.information(self.parent(), "提示", "当前筛选条件下没有图像。")
            return
        infos = [ImageInfo.from_dict(row) for row in rows]
        self.enrich_image_infos(infos)
        await self.batch_operation(ops, infos)

    @qasync.asyncSlot()
    async def add_images(
        self, im_files: list[str], train_val: str = "not_train",
        category: str = "",
    ) -> None:
        """批量添加图像到数据集（校验→确认→后台执行）。

        分类任务会弹出种类选择对话框。

        Args:
            im_files: 待添加的图像文件路径列表。
            train_val: 目标数据划分（"train" | "val" | "not_train"）。
            category: 类别名称（分类任务必须指定，其他任务忽略）。
        """
        if self._busy:
            LOGGER.warning("add_images 调用时操作正忙，跳过")
            return

        # ── 校验（同步，第一个 await 之前执行） ──
        im_files = format_im_files(im_files)
        if not im_files:
            LOGGER.warning("add_images 调用时文件列表为空")
            return

        valid_files = [f for f in im_files if Path(f).exists()]
        invalid_count = len(im_files) - len(valid_files)

        existing = self._model._batch_check_existing(valid_files)
        new_files = [f for f in valid_files if Path(f).name not in existing]
        dup_count = len(valid_files) - len(new_files)

        if not new_files:
            LOGGER.warning(f"add_images 无新文件可添加 total={len(im_files)} dup={dup_count}")
            MessageDialog.information(
                self.parent(), "无需添加",
                f"所选 {len(im_files)} 张图像全部已存在，无需添加。",
            )
            return

        # ── 分类任务：让用户指定种类 ──
        if self._model.task == "classify":
            names = self._model.class_names
            if not names:
                LOGGER.warning("classify 任务无可用种类，无法添加图像")
                MessageDialog.warning(
                    self.parent(), "无法添加图像",
                    "当前没有可用种类，请先在类别管理中创建种类后再添加图像。",
                )
                return
            if not category:
                category, ok = InputDialog.get_item(
                    self.parent(), "选择种类", "请选择图像所属种类:",
                    items=names, current=0,
                )
                if not ok or not category:
                    return

        # ── 用户确认 ──
        msg_parts = [f"待添加: {len(new_files)} 张"]
        if category:
            msg_parts.append(f"种类: {category}")
        if invalid_count:
            msg_parts.append(f"文件不存在: {invalid_count}")
        if dup_count:
            msg_parts.append(f"已存在(跳过): {dup_count}")
        reply = MessageDialog.question(
            self.parent(), "确认添加图像",
            "\n".join(msg_parts) + "\n\n确认添加？",
            buttons=QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No,
        )
        if reply != QDialogButtonBox.Yes:
            return

        self._busy = True
        try:
            await self._model.add_image(new_files, train_val, category)
            LOGGER.info(f"添加图像完成 count={len(new_files)} train_val={train_val}")
            # 查询新增记录以构建精准插入的 ImageInfo
            new_filenames = [Path(f).name for f in new_files]
            placeholders = ", ".join([f"'{fn}'" for fn in new_filenames])
            rows = self._model.db.query_images(
                f"WHERE filename IN ({placeholders})")
            new_infos = [ImageInfo.from_dict(r) for r in rows]
            self.enrich_image_infos(new_infos)
            mutation = DataMutation(action="added", new_infos=new_infos)
            self.data_mutated.emit(mutation)
            self._apply_filters()
        except Exception as e:
            LOGGER.exception(f"添加图像失败 count={len(new_files)} train_val={train_val}")
            MessageDialog.critical(self.parent(), "添加图像失败", f"无法添加 {len(new_files)} 张图像\n{e}")
        finally:
            self._busy = False

    def select_all(self) -> list:
        """返回当前筛选条件下的全部图像信息。"""
        self._apply_filters()
        return self._model.query_images()

    @qasync.asyncSlot()
    async def export_images(self, img_infos: list[ImageInfo]) -> None:
        """导出选中的图像到指定目录（后台执行）。

        Args:
            img_infos: 要导出的图像信息列表。
        """
        if not img_infos:
            return
        if self._busy:
            LOGGER.warning("export_images 调用时操作正忙，跳过")
            return
        self._busy = True

        parent_widget = self.parent()
        export_dir = QFileDialog.getExistingDirectory(
            parent_widget, "选择导出目录", str(Path.home()),
        )
        if not export_dir:
            self._busy = False
            return

        export_path = Path(export_dir)
        try:
            for info in img_infos:
                src = self._model.get_image_full_path(info)
                dst = export_path / src.name
                counter = 1
                while dst.exists():
                    dst = export_path / f"{src.stem}_{counter}{src.suffix}"
                    counter += 1
                await asyncio.to_thread(shutil.copy2, src, dst)
            LOGGER.info(f"导出图像完成 count={len(img_infos)} dir={export_dir}")
            MessageDialog.information(
                self.parent(), "导出图像",
                f"已导出 {len(img_infos)} 张图像到 {export_dir}",
            )
        except Exception as e:
            LOGGER.exception(f"导出图像失败 count={len(img_infos)} dir={export_dir}")
            MessageDialog.critical(self.parent(), "导出图像失败", f"导出 {len(img_infos)} 张图像到 {export_dir} 失败\n{e}")
        finally:
            self._busy = False

    def on_image_metrics_updated(self, metrics: dict[str, dict[str, int]]) -> None:
        """响应训练/验证的 per-image TP/FP/FN 更新。

        将指标批量写入数据库，并发射 data_mutated 通知 View 刷新。
        仅处理数据库中已存在的 filename。

        Args:
            metrics: {filename: {tp, fp, fn}} 映射。
        """
        if not metrics:
            return
        try:
            updated_filenames = self._model.update_image_metrics(metrics)
            if not updated_filenames:
                return
            # 查询更新后的 ImageInfo 以构建 DataMutation
            rows = self._model.db.query_images_by_filenames(list(updated_filenames))
            new_infos = [ImageInfo.from_dict(r) for r in rows]
            self.enrich_image_infos(new_infos)
            mutation = DataMutation(
                action="modified",
                filenames=list(updated_filenames),
                new_infos=new_infos,
            )
            self.data_mutated.emit(mutation)
            # ── 刷新 TP/FP/FN 总数标签 ──
            cond_str = self._build_conditions()
            where = f"WHERE {cond_str}" if cond_str else ""
            tp, fp, fn = self._model.query_metric_totals(where)
            self.metric_totals_changed.emit(tp, fp, fn)
            LOGGER.info(
                f"图像 TP/FP/FN 指标已同步到数据库 count={len(updated_filenames)}"
            )
        except Exception:
            LOGGER.exception("更新图像 TP/FP/FN 指标失败")

    def on_predicted_images_updated(self, pred_cls_map: dict[str, dict]) -> None:
        """预测完成后更新 pred_cls 并刷新图像列表。

        先将 pred_cls 批量写入数据库，再查询更新后的图像记录，
        发射 ``data_mutated`` 通知 View 刷新缩略图。

        Args:
            pred_cls_map: {filename: {pred_cls}} 映射。
        """
        if not pred_cls_map:
            return
        try:
            # ── 先更新 pred_cls 到 DB ──
            self._model.update_image_pred_cls(pred_cls_map)
            # ── 再查询更新后的完整 ImageInfo ──
            filenames = list(pred_cls_map.keys())
            rows = self._model.db.query_images_by_filenames(filenames)
            if not rows:
                return
            new_infos = [ImageInfo.from_dict(r) for r in rows]
            self.enrich_image_infos(new_infos)
            updated = [info.filename for info in new_infos]
            mutation = DataMutation(
                action="modified",
                filenames=updated,
                new_infos=new_infos,
            )
            self.data_mutated.emit(mutation)
            # ── 若当前选中图像在更新列表中 → 通知 View 重新选中 ──
            if self._selected_filename in pred_cls_map:
                self.reselect_requested.emit()
            LOGGER.info(f"预测标签已同步到数据集 count={len(updated)}")
        except Exception:
            LOGGER.exception(f"更新预测标签失败 count={len(pred_cls_map)}")


