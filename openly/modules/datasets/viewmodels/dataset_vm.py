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
from PySide6.QtCore import QCoreApplication, QObject, QTimer, Signal
from PySide6.QtWidgets import QDialogButtonBox

from openly.core.observable import Observable
from openly.modules.datasets.contracts.DataMutation import DataMutation
from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.dataset_filter import DatasetFilterSession
from openly.modules.datasets.models.dataset_model import DatasetModel
from openly.modules.datasets.models.operation_journal import (
    OperationAborted,
    OperationCancelled,
)
from openly.modules.datasets.models.importers.task_compat import (
    check_parsed_dataset_task,
)
from openly.modules.datasets.models.importers.types import (
    ClassAction,
    ClassMapping,
    ClassMappingEntry,
    ParsedDataset,
)
from openly.share import LOGGER, _run_in_thread
from openly.ui.framework.dialogs import InputDialog, MessageDialog
from openly.share.datamodel.AnnotationInstances import AnnotationInstances

# 筛选刷新被模态框阻塞时的重试间隔（毫秒）。模态框 exec() 打开嵌套 Qt
# 事件循环期间，asyncio 的 current-task 槽被占，此时不能 create_task。
_FILTER_SPAWN_RETRY_MS = 20


def _tr_ops(ops: str) -> str:
    """批量操作名显示文案（业务键仍为中文）。"""
    return {
        "删除": QCoreApplication.translate("Dialog", "删除"),
        "转训练集": QCoreApplication.translate("Dialog", "转训练集"),
        "转验证集": QCoreApplication.translate("Dialog", "转验证集"),
        "转非训练集": QCoreApplication.translate("Dialog", "转非训练集"),
        "转未标注集": QCoreApplication.translate("Dialog", "转未标注集"),
        "设置标签": QCoreApplication.translate("Dialog", "设置标签"),
    }.get(ops, ops)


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
    # 合并为单个 dict，避免 PySide6 同类型多参数互相覆盖
    selection_changed = Signal(dict)  # {"true": AnnotationInstances, "pred": ...}
    selection_cleared = Signal()  # 选区变为空（全部删除/筛选无结果）→ 下游清空当前标注会话

    # ── 筛选相关信号 ──
    total_count_changed = Signal(int)       # 筛选总数变更
    filter_conditions_changed = Signal(str) # 筛选条件变更，View 连接以刷新图像列表
    import_dates_changed = Signal(list)     # 导入日期列表变更，View 刷新下拉框
    metric_totals_changed = Signal(int, int, int)  # TP/FP/FN 总数变更
    reselect_requested = Signal()  # 预测完成 → 当前选中图像在更新列表中需重新选中
    # ── 耗时操作等待窗 ──
    busy_started = Signal(str)              # 操作开始，参数为提示文本
    busy_finished = Signal()                # 操作结束
    busy_progress = Signal(int, int, str)   # 已完成, 总数, 补充说明
    busy_mode_changed = Signal(bool)        # True=纯文本提示窗，False=带进度/按钮的完整窗

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._model = DatasetModel()
        self._busy = False  # 防重入
        self._cancel_requested = False  # 用户确认撤销
        self._aborted = False  # 用户确认中止（保留已完成）
        self._paused = False  # 取消确认弹窗期间暂停写入
        self._busy_total = 0  # 当前耗时操作的总量，供进度条使用
        self._busy_simple = False  # 当前等待窗是否为纯文本模式
        self._filter = DatasetFilterSession()

        # 当前选中图像，供预测完成后判断是否需要重新选中
        self._selected_filename: str = ""
        # 列表/筛选异步加载代数：新请求递增，过期的 to_thread 结果丢弃
        self._data_gen: int = 0

    def _begin_busy(
        self, message: str, total: int = 0, simple: bool = False,
    ) -> None:
        """进入忙碌状态并通知 View 弹出置顶等待窗。

        Args:
            message: 等待窗显示的操作描述。
            total: 待处理总量；> 0 时等待窗显示确定进度条。
            simple: True 表示弹出纯文本提示窗（无进度条、无按钮），
                用于准备/查询这类短暂且不可中断的阶段。
        """
        self._busy = True
        self._cancel_requested = False
        self._paused = False
        self._aborted = False
        self._busy_total = total
        self._busy_simple = simple
        self.busy_started.emit(message)
        if simple:
            self.busy_mode_changed.emit(True)
        elif total > 0:
            self.busy_progress.emit(0, total, f"0 / {total}")

    def _enter_progress_mode(self, message: str, total: int) -> None:
        """把已有的等待窗从纯文本切换为带进度条的完整模式。

        流程通常是「准备（纯文本）→ 实际处理（带进度）」，
        两个阶段共用一个等待窗，避免窗口闪烁。

        Args:
            message: 新阶段的提示文本。
            total: 待处理总量。
        """
        if not self._busy:
            self._begin_busy(message, total=total)
            return
        self._busy_total = total
        self._busy_simple = False
        self.busy_mode_changed.emit(False)
        self.busy_started.emit(message)
        self.busy_progress.emit(0, total, f"0 / {total}")

    def _report_progress(self, done: int, detail: str = "") -> None:
        """上报进度（主线程调用）。

        Args:
            done: 已完成数量。
            detail: 进度条下方的补充说明，为空则自动生成 ``done / total``。
        """
        if not self._busy:
            return
        self.busy_progress.emit(done, self._busy_total, detail)

    def _end_busy(self) -> None:
        """退出忙碌状态并通知 View 关闭等待窗。"""
        if not self._busy:
            return
        self._busy = False
        self._cancel_requested = False
        self._paused = False
        self._aborted = False
        self._busy_total = 0
        self.busy_finished.emit()

    @property
    def is_cancel_requested(self) -> bool:
        """是否已确认撤销（回滚本次全部修改）。"""
        return self._cancel_requested

    @property
    def is_aborted(self) -> bool:
        """是否已确认中止（停止后续，保留已完成）。"""
        return self._aborted

    @property
    def is_stopped(self) -> bool:
        """是否已请求停止（中止或撤销），供 Model 检查点使用。"""
        return self._cancel_requested or self._aborted

    @property
    def is_paused(self) -> bool:
        """取消确认弹窗期间是否暂停写入。"""
        return self._paused

    def begin_cancel_confirm(self) -> None:
        """进入取消确认：暂停写入，但不撤回。"""
        if not self._busy:
            return
        self._paused = True

    def confirm_cancel(self) -> None:
        """用户确认「撤销」：置位后由 Model 检查点抛出，走回滚路径。"""
        if not self._busy:
            return
        self._paused = False
        self._aborted = False
        self._cancel_requested = True
        LOGGER.info("用户确认撤销数据集耗时操作")

    def confirm_abort(self) -> None:
        """用户确认「中止」：停止后续处理，已完成部分保留。"""
        if not self._busy:
            return
        self._paused = False
        self._cancel_requested = False
        self._aborted = True
        LOGGER.info("用户确认中止数据集耗时操作（保留已完成部分）")

    def revoke_cancel(self) -> None:
        """用户放弃取消，继续当前操作。"""
        if not self._busy:
            return
        self._paused = False
        self._cancel_requested = False
        self._aborted = False

    async def _run_cancellable(self, op: str, work, snapshot: bool = True) -> bool:
        """执行可取消操作，成功 commit；撤销则回滚，中止则保留。

        Args:
            op: journal 操作名。
            work: 无参 async 协程函数。
            snapshot: 是否创建 DB/yaml 快照。默认 True；仅当操作完全不改 DB
                （例如只动磁盘的导出）时才可传 False。

        Returns:
            True 表示正常完成；False 表示被撤销或中止。
        """
        self._model.begin_cancellable(
            op,
            cancel_check=lambda: self.is_cancel_requested,
            pause_check=lambda: self.is_paused,
            snapshot=snapshot,
            abort_check=lambda: self.is_aborted,
        )
        try:
            await work()
            if self.is_cancel_requested:
                raise OperationCancelled()
            if self.is_aborted:
                raise OperationAborted()
            await self._model.commit_operation()
            return True
        except OperationCancelled:
            LOGGER.info(f"操作已撤销，开始回滚 op={op}")
            try:
                await self._model.rollback_operation()
            except Exception:
                LOGGER.exception(f"回滚失败 op={op}")
                self._end_busy()
                MessageDialog.critical(
                    self.parent(), QCoreApplication.translate("Dialog", "撤销失败"),
                    QCoreApplication.translate("Dialog", "操作已中止，但部分修改可能未能完全撤回，请检查数据集。"),
                )
                return False
            self._end_busy()
            MessageDialog.information(
                self.parent(), QCoreApplication.translate("Dialog", "已撤销"),
                QCoreApplication.translate("Dialog", "操作已撤销，本次已完成的修改已全部恢复。"),
            )
            return False
        except OperationAborted:
            # 中止：不提交也不回滚，保留已完成部分；只需清理快照与回收区
            LOGGER.info(f"操作已中止，保留已完成部分 op={op}")
            try:
                await self._model.commit_operation()
            except Exception:
                LOGGER.exception(f"中止后清理失败 op={op}")
            self._end_busy()
            MessageDialog.information(
                self.parent(), QCoreApplication.translate("Dialog", "已中止"),
                QCoreApplication.translate("Dialog", "操作已中止，此前已完成的修改保持不变。"),
            )
            return False
        except Exception:
            # 失败时若已有 SoftTrash / journal，尽量撤回避免半成品
            journal = self._model._journal
            if journal is not None and (
                journal.snapshot_dir
                or journal.trash is not None
                or journal.added_filenames
                or journal.imported_filenames
                or journal.convert_records
                or journal.exported_paths
                or journal.added_class_names
            ):
                try:
                    await self._model.rollback_operation()
                except Exception:
                    LOGGER.exception(f"失败后撤回失败 op={op}")
            raise
        finally:
            self._model.end_cancellable()

    @property
    def filter_session(self) -> DatasetFilterSession:
        """当前筛选会话。"""
        return self._filter

    def _current_filter_query(self) -> tuple[str, tuple]:
        """按 session 构建当前筛选的 WHERE 与绑定参数。"""
        return self._model.build_filter_query(self._filter)

    # ═══════════════════════════════════════════════════════
    # ImageListModel 信号槽（供 View 直接连接，View 层无逻辑）
    # ═══════════════════════════════════════════════════════

    @qasync.asyncSlot(str)
    async def on_count_requested(self, conditions: str) -> None:
        """响应 ImageListModel.CountRequested 信号。

        始终按当前 ``DatasetFilterSession`` 查询，忽略列表回传的 conditions 文本。
        计数在线程池执行，避免卡住 UI。
        """
        gen = self._data_gen
        where, params = self._current_filter_query()
        try:
            count = await asyncio.to_thread(self._model.query_count, where, params)
        except Exception:
            LOGGER.exception("图像列表计数查询失败")
            return
        if gen != self._data_gen:
            return
        self.total_count_ready.emit(count)

    @qasync.asyncSlot(int, int, str)
    async def on_data_block_requested(
        self, offset: int, limit: int, conditions: str,
    ) -> None:
        """响应 ImageListModel.DataBlockRequested 信号。

        始终按当前 ``DatasetFilterSession`` 查询。
        查库与 enrich 在线程池执行，主线程只回填列表。
        """
        gen = self._data_gen
        where, params = self._current_filter_query()

        def _load() -> list[ImageInfo]:
            rows = self._model.query_images(where, offset, limit, params)
            infos = [ImageInfo.from_dict(row) for row in rows]
            self.enrich_image_infos(infos)
            return infos

        try:
            infos = await asyncio.to_thread(_load)
        except Exception:
            LOGGER.exception(
                f"图像列表数据块加载失败 offset={offset} limit={limit}"
            )
            # 失败也要回填空列表，否则 ImageListModel._fetching 会卡死
            if gen == self._data_gen:
                self.data_block_ready.emit([])
            return
        if gen != self._data_gen:
            return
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
            self._refresh_import_dates()
            self.project_loaded.emit()
            LOGGER.info(f"数据集项目加载完成 task={init_task} classes={len(self._model.class_names)}")
        except Exception:
            LOGGER.exception(f"数据集项目加载失败 task={init_task}")

    async def on_experiment_loaded(self) -> None:
        """挂载实验预测库、加载混淆矩阵，并按新实验重筛。

        实验路径由 ``PATHES.set_experiment_dir()`` 在源头配置。
        耗时 I/O 与筛选计数在线程池执行；列表块加载走异步
        ``on_data_block_requested``，主线程不卡在 enrich。
        """
        try:
            await asyncio.to_thread(self._model.on_experiment_loaded)
            self.experiment_loaded.emit()
            await self._apply_filters_async()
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
            self._model.add_class(name)
            self.classes_changed.emit(list(self._model.class_names))
            LOGGER.info(f"添加种类成功 name={name}")
        except Exception:
            LOGGER.exception(f"添加种类失败 name={name}")
            MessageDialog.critical(self.parent(), QCoreApplication.translate("Dialog", "添加种类失败"), QCoreApplication.translate("Dialog", "无法添加种类 %1").replace("%1", name))

    @qasync.asyncSlot()
    async def delete_class(self, idx: int, on_completed=None) -> None:
        """删除指定索引的种类。"""
        if self._busy:
            LOGGER.warning(f"delete_class 调用时操作正忙，跳过")
            return
        name = self.class_names[idx] if idx < len(self.class_names) else "?"
        self._begin_busy(f"正在删除种类「{name}」...")
        cancelled = False
        try:
            async def _work() -> None:
                await self._model.delete_class(idx)

            ok = await self._run_cancellable("delete_class", _work)
            cancelled = not ok
            if ok:
                LOGGER.info(f"删除种类成功 idx={idx} name={name}")
        except ValueError as e:
            # 业务校验失败（如锁定种类禁止删除）：warning 弹窗，无需 traceback
            LOGGER.warning(f"删除种类被拒绝 idx={idx} name={name}: {e}")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "删除种类失败"), str(e))
        except Exception as e:
            LOGGER.exception(f"删除种类失败 idx={idx} name={name}")
            MessageDialog.critical(self.parent(), QCoreApplication.translate("Dialog", "删除种类失败"), QCoreApplication.translate("Dialog", "无法删除种类 %1\n%2").replace("%1", name).replace("%2", str(e)))
        finally:
            self._end_busy()
            self.classes_changed.emit(list(self._model.class_names))
            if cancelled:
                self._apply_filters()
            if on_completed:
                on_completed()

    def rename_class(self, idx: int, new_name: str) -> None:
        """重命名指定索引的种类。"""
        try:
            self._model.rename_class(idx, new_name)
            self.classes_changed.emit(list(self._model.class_names))
            LOGGER.info(f"重命名种类成功 idx={idx} new_name={new_name}")
        except ValueError as e:
            # 业务校验失败（如锁定种类禁止重命名）：warning 弹窗，无需 traceback
            LOGGER.warning(f"重命名种类被拒绝 idx={idx} new_name={new_name}: {e}")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "重命名种类失败"), str(e))
        except Exception:
            LOGGER.exception(f"重命名种类失败 idx={idx} new_name={new_name}")
            MessageDialog.critical(self.parent(), QCoreApplication.translate("Dialog", "重命名种类失败"), QCoreApplication.translate("Dialog", "无法重命名种类到 %1").replace("%1", new_name))

    def reorder_class(self, from_idx: int, to_idx: int) -> None:
        """调整种类排序。"""
        try:
            self._model.reorder_class(from_idx, to_idx)
            self.classes_changed.emit(list(self._model.class_names))
            LOGGER.info(f"调整种类排序成功 from={from_idx} to={to_idx}")
        except ValueError as e:
            # 业务校验失败（如锁定种类禁止移动）：warning 弹窗，无需 traceback
            LOGGER.warning(f"调整种类排序被拒绝 from={from_idx} to={to_idx}: {e}")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "调整种类排序失败"), str(e))
        except Exception:
            LOGGER.exception(f"调整种类排序失败 from={from_idx} to={to_idx}")
            MessageDialog.critical(self.parent(), QCoreApplication.translate("Dialog", "调整种类排序失败"), QCoreApplication.translate("Dialog", "无法调整种类排序"))

    def img_infos(self) -> list[ImageInfo]:
        return self._model.img_infos()

    def read_label(self, im_file, width: int, height: int) -> AnnotationInstances:
        info = ImageInfo(filename=Path(im_file).name, width=width, height=height)
        return self._model.get_label(info)[0]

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
        # 预测记录一次性批量取出：逐张 get_label 会为每张图新建 sqlite 连接，
        # 首屏 100 张就是 100 次 connect，是列表卡顿的主因。
        pred_records = self._model.get_prediction_records([i.filename for i in infos])
        use_batch = pred_records is not None
        for info in infos:
            path = self._model.get_image_full_path(info)
            if not path.exists():
                # 取消转换等操作可能导致 DB 划分与磁盘不一致，尝试校正
                self._model._align_train_val_with_disk(info)
                path = self._model.get_image_full_path(info)
                if path.exists():
                    try:
                        self._model.db.update_images_batch([{
                            "old_filename": info.filename,
                            "train_val": info.train_val,
                        }])
                    except Exception:
                        LOGGER.exception(
                            f"校正图像划分写库失败 filename={info.filename}"
                        )
            info.full_path = str(path)
            self._enrich_single_annotation(
                info,
                pred_record=pred_records.get(info.filename) if use_batch else None,
                use_batch_pred=use_batch,
            )
        return infos

    def _enrich_single_annotation(
        self,
        info: ImageInfo,
        pred_record: dict | None = None,
        use_batch_pred: bool = False,
    ) -> None:
        """为单个 ImageInfo 加载标注数据。

        调用 Model 的 get_label 读取标签文件，将结果挂载到
        info.annotations 和 info.pred_annotations。
        空的 AnnotationInstances 也保留（包含 class_names、ori_shape 等信息）。
        失败时两字段保持 None（标签文件缺失是正常情况）。

        Args:
            info: 已填充 full_path 的 ImageInfo（原地修改）。
            pred_record: 批量查好的预测记录，配合 ``use_batch_pred`` 使用。
            use_batch_pred: True 表示不再逐张回查预测库。
        """
        try:
            true_inst, pred_inst = self._model.get_label(
                info, pred_record=pred_record, use_batch_pred=use_batch_pred,
            )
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
            true_inst, pred_inst = self._model.get_label(info)
        except Exception:
            true_inst = AnnotationInstances()
            pred_inst = None
        self.selection_changed.emit({"true": true_inst, "pred": pred_inst})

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
            MessageDialog.critical(self.parent(), QCoreApplication.translate("Dialog", "保存标签失败"), QCoreApplication.translate("Dialog", "无法保存 %1 的标签\n%2").replace("%1", Path(instances.im_file).name).replace("%2", str(e)))

    def _do_save_label(self, instances: AnnotationInstances) -> None:
        """后台线程：保存标签 + 读回 + 发射 data_mutated。

        所有同步操作（DB 查询、enrich_image_infos 读盘、信号发射）均在
        后台线程执行，完成后主线程通过 queued signal 接收更新。
        """
        # 在后台线程中运行 async save_label（asyncio.run 创建临时事件循环）
        asyncio.run(self._model.save_label(instances))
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
        self._filter.selected_class = val
        self._apply_filters()

    def set_date_filter(self, value: str) -> None:
        """按导入日期筛选。``all`` 或空字符串表示不限制。

        Args:
            value: ``yyyy-MM-dd`` 或 ``all``。
        """
        val = value.strip()
        self._filter.selected_date = "" if val in ("", "all") else val
        self._apply_filters()

    def set_dataset_filter(self, ds: str) -> None:
        self._filter.selected_dataset = ds
        self._apply_filters()

    def set_tag_filter(self, tag: str) -> None:
        self._filter.selected_tags = tag.strip()
        self._apply_filters()

    def set_metric_filter(self, value: str) -> None:
        """设置 TP/FP/FN 筛选条件。

        Args:
            value: 筛选值（"all" / "TP>0" / "FP>0" / "FN>0"）。
        """
        self._filter.selected_metric = value.strip()
        self._apply_filters()

    def set_search(self, text: str) -> None:
        self._filter.search_text = text.strip()
        self._apply_filters()

    def set_id_filter(self, id_text: str) -> None:
        self._filter.selected_id = id_text.strip()
        self._apply_filters()

    def set_annotated_filter(self, value: str) -> None:
        """按是否存在种类筛选已标注 / 未标注图像。

        Args:
            value: 筛选值（"all" / "已标注" / "未标注"）。
        """
        text = value.strip()
        if text == "已标注":
            self._filter.selected_annotated = "annotated"
        elif text == "未标注":
            self._filter.selected_annotated = "unannotated"
        else:
            self._filter.selected_annotated = ""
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
        self._filter.selected_pred_cls = val
        self._apply_filters()

    # ═══════════════════════════════════════════════════════
    # 筛选逻辑
    # ═══════════════════════════════════════════════════════

    def reset_filters(self) -> None:
        """重置所有筛选条件。"""
        self._filter.reset()
        self._apply_filters()

    def refresh(self) -> None:
        """强制刷新筛选结果。"""
        self._apply_filters()

    def _apply_filters(self) -> None:
        """按 session 查询并通知列表刷新（调度到异步，避免卡住调用方）。

        用 ``QTimer.singleShot(0)`` 推迟到当前 Qt/asyncio 回调结束后再
        ``create_task``：qasync 下若在协程执行栈内直接创建并让新 Task 立刻
        步进，会与仍在执行的 Task 抢占 asyncio 的 current-task 槽。

        注意：推迟只解决「同一个回调内嵌套创建」的问题，并不能覆盖
        「模态框 exec() 打开嵌套事件循环」的情况——那种场景由
        ``FramelessDialog.exec()`` 摘除 current-task 占用来兜底。
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # 无事件循环时回退同步（测试/早期初始化）
            self._apply_filters_sync()
            return
        # 等到当前 Qt/asyncio 回调结束后再 create_task
        QTimer.singleShot(0, lambda: self._spawn_apply_filters(loop))

    def _spawn_apply_filters(self, loop: asyncio.AbstractEventLoop) -> None:
        """在事件循环空闲时启动筛选协程，失败写入日志。

        若此刻仍有 Task 占据 asyncio 的 current-task 槽（模态框 exec() 打开了
        嵌套 Qt 事件循环），就再推迟一拍——此时 ``create_task`` 后新任务一旦
        步进就会撞上 ``_enter_task`` 守卫。模态框关闭后条件自然满足，
        因此不设重试上限，保证刷新最终一定会发生。
        """
        try:
            if loop.is_closed():
                return
            if asyncio.current_task(loop) is not None:
                QTimer.singleShot(
                    _FILTER_SPAWN_RETRY_MS,
                    lambda: self._spawn_apply_filters(loop),
                )
                return
            task = loop.create_task(self._apply_filters_async())
            task.add_done_callback(self._on_apply_filters_done)
        except Exception:
            LOGGER.exception("调度筛选刷新失败")

    @staticmethod
    def _on_apply_filters_done(task: asyncio.Task) -> None:
        """把筛选 Task 未捕获的异常写入 LOGGER（否则只会出现在终端）。"""
        if task.cancelled():
            return
        try:
            task.result()
        except Exception:
            LOGGER.exception("筛选刷新任务失败")

    def _apply_filters_sync(self) -> None:
        """同步筛选刷新（无事件循环时的回退路径）。"""
        self._data_gen += 1
        where, params = self._current_filter_query()
        total = self._model.query_count(where, params)
        self.total_count_changed.emit(total)
        self.filter_conditions_changed.emit(where)
        tp, fp, fn = self._model.query_metric_totals(where, params)
        self.metric_totals_changed.emit(tp, fp, fn)

    async def _apply_filters_async(self) -> None:
        """线程池查询筛选总数/指标，主线程发射刷新信号。"""
        self._data_gen += 1
        gen = self._data_gen
        where, params = self._current_filter_query()

        def _query() -> tuple[int, int, int, int]:
            total = self._model.query_count(where, params)
            tp, fp, fn = self._model.query_metric_totals(where, params)
            return total, tp, fp, fn

        try:
            total, tp, fp, fn = await asyncio.to_thread(_query)
        except Exception:
            LOGGER.exception("筛选条件查询失败")
            return
        if gen != self._data_gen:
            return
        self.total_count_changed.emit(total)
        # ImageListModel 只把这段当刷新令牌；实际查询走 session
        self.filter_conditions_changed.emit(where)
        self.metric_totals_changed.emit(tp, fp, fn)

    def _refresh_import_dates(self) -> None:
        """重新查询样本导入日期并通知 View 刷新下拉框。"""
        self.import_dates_changed.emit(self._model.query_import_dates())

    def _refresh_total_count(self) -> None:
        """仅刷新筛选总数，不触发列表重载（数据变更后使用）。"""
        where, params = self._current_filter_query()
        total = self._model.query_count(where, params)
        self.total_count_changed.emit(total)

    def _filenames_in_current_filter(self, filenames: list[str]) -> set[str]:
        """返回文件名中仍落在当前筛选里的子集。"""
        if not filenames:
            return set()
        where, params = self._current_filter_query()
        marks = ",".join("?" for _ in filenames)
        fn_col = (
            "images.filename"
            if self._model.db.predictions_attached
            else "filename"
        )
        clause = f"{fn_col} IN ({marks})"
        if where:
            where = f"{where} AND {clause}"
            params = (*params, *filenames)
        else:
            where = f"WHERE {clause}"
            params = tuple(filenames)
        rows = self._model.query_images(where, params=params)
        return {row["filename"] for row in rows}

    def _apply_converted(self, img_infos: list[ImageInfo], target: str) -> list[ImageInfo]:
        """把转换结果就地写回传入的 ImageInfo，返回同一批对象。

        转换只改变 ``train_val``（以及随之而来的 ``full_path``），
        ``width/height/classes/tags/annotations`` 都没变，因此无需重新查库、
        更无需重读标签文件——实测重读 4500 个标签要 9 秒。

        目标目录只解析一次：``get_train_dir()`` / ``get_val_dir()`` 每次调用
        约 1.4ms（要读配置并拼多级路径），逐张调用 4500 次就是 6 秒；
        整批只算一次后降到 0.05 秒。

        Args:
            img_infos: 转换前的 ImageInfo 列表（已带 annotations）。
            target: 转换后的划分（train / val / not_train）。

        Returns:
            原地更新后的同一批 ImageInfo。
        """
        target_dir = self._model.get_split_images_dir(target)

        if not self._model.db.predictions_attached:
            # 无实验库时 DB 里没有需要刷新的字段，直接拼路径即可，连查库都省掉
            for info in img_infos:
                info.train_val = target
                info.full_path = str(target_dir / info.filename)
            return img_infos

        # 挂了实验预测库时，DB 的 tp/fp/fn/pred_cls 可能随实验切换而变化，
        # 仍需按批量 IN 查询取回这些列。
        # 真值标注（annotations）在转换中不会变——只有文件位置变了，
        # 而 AnnotationInstances 里的坐标是归一化的，因此原样复用即可，
        # 省掉一半的标签文件读取。
        filenames = [i.filename for i in img_infos]
        rows = self._model.query_images_by_filenames(filenames)
        fresh = {r["filename"]: ImageInfo.from_dict(r) for r in rows}
        pred_records = self._model.get_prediction_records(filenames)
        has_pred = pred_records is not None
        for info in img_infos:
            src = fresh.get(info.filename)
            if src is not None:
                info.tp, info.fp, info.fn = src.tp, src.fp, src.fn
                info.pred_cls = src.pred_cls
            info.train_val = target
            info.full_path = str(target_dir / info.filename)
            if not has_pred:
                continue
            # 只重读预测标签，真值标注沿用已有对象
            record = pred_records.get(info.filename)
            if record is None:
                info.pred_annotations = None
                continue
            try:
                pred_inst = self._model.get_pred_label_from_record(info, record)
            except Exception:
                LOGGER.exception(
                    f"刷新预测标签失败 filename={info.filename}",
                    show_popups=False,
                )
                pred_inst = None
            if pred_inst is not None:
                pred_inst.ori_shape = (info.height, info.width)
                pred_inst.class_names = self._model.class_names
            info.pred_annotations = pred_inst
        return img_infos

    def _publish_filtered_modifications(self, infos: list[ImageInfo]) -> None:
        """就地更新仍符合筛选的行，移出不再符合的行。

        不重载列表，已加载前缀的顺序不变，滚动位置得以保留。
        移出的行从已加载前缀中删除后，后续懒加载的 OFFSET 仍与库查询对齐。
        """
        matched = self._filenames_in_current_filter([info.filename for info in infos])
        kept = [info for info in infos if info.filename in matched]
        dropped = [info.filename for info in infos if info.filename not in matched]
        if kept:
            self.data_mutated.emit(DataMutation(
                action="modified",
                filenames=[info.filename for info in kept],
                new_infos=kept,
            ))
        if dropped:
            self.data_mutated.emit(DataMutation(
                action="deleted", filenames=dropped,
            ))
        where, params = self._current_filter_query()
        tp, fp, fn = self._model.query_metric_totals(where, params)
        self.metric_totals_changed.emit(tp, fp, fn)

    # ═══════════════════════════════════════════════════════
    # 批量操作
    # ═══════════════════════════════════════════════════════

    @qasync.asyncSlot()
    async def batch_operation(
        self, ops: str, img_infos: list[ImageInfo], on_completed=None,
        reload_list: bool = False,
    ) -> None:
        """执行批量操作（后台执行）。

        Args:
            ops: 操作名称（"删除" / "转训练集" / "转验证集" / "转非训练集" / "转未标注集" / "设置标签"）。
            img_infos: 选中的图像信息列表。
            on_completed: 操作完成后的回调（可选，无参数）。
            reload_list: 转换完成后是否按当前筛选整表重载。全部转换时为 True。
        """
        if not img_infos:
            return
        if self._busy:
            LOGGER.warning(f"batch_operation 调用时操作正忙 ops={ops}，跳过")
            return

        if ops == "删除":
            # 删除前确认；文件进入回收区，取消可完整恢复
            detail = tr(
                "Dialog",
                "共 %1 张图像及其标签将被删除，操作中可取消并恢复。",
            ).replace("%1", str(len(img_infos)))
            result = MessageDialog.question(
                self.parent(), QCoreApplication.translate("Dialog", "确认删除"),
                QCoreApplication.translate("Dialog", "确定要删除这些图像吗？\n\n%1").replace("%1", detail),
                buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
            )
            if result != QDialogButtonBox.Yes:
                return
            # 先弹纯文本提示窗：Model 内部还要查库、推导路径，
            # 真正开始删文件时才由 start_cb 切换为带进度条的完整窗
            self._begin_busy(
                f"正在准备删除（{len(img_infos)} 张）...", simple=True,
            )
            filenames = [info.filename for info in img_infos]
            try:
                async def _work() -> None:
                    await self._model.delete_image(
                        filenames,
                        progress_cb=self._report_progress,
                        start_cb=lambda total: self._enter_progress_mode(
                            f"正在删除图像（{total} 张）...", total,
                        ),
                    )

                # 需要整库快照：DB 行是直接删除的，磁盘靠 SoftTrash 恢复，
                # 取消时两者必须一起回滚才不会出现「记录没了、文件还在」
                ok = await self._run_cancellable("delete_images", _work)
                if not ok:
                    self._apply_filters()
                    return
                LOGGER.info(f"批量删除完成 count={len(img_infos)}")
                mutation = DataMutation(action="deleted", filenames=filenames)
            except Exception as e:
                LOGGER.exception(f"批量删除失败 count={len(img_infos)}")
                MessageDialog.critical(self.parent(), QCoreApplication.translate("Dialog", "批量操作失败"), QCoreApplication.translate("Dialog", "删除失败（%1 张图像）\n%2").replace("%1", str(len(img_infos))).replace("%2", str(e)))
                return
            finally:
                self._end_busy()
            self.data_mutated.emit(mutation)
            self._refresh_total_count()
            self._refresh_import_dates()
            if on_completed:
                on_completed()
            return

        if ops in ("转训练集", "转验证集", "转非训练集", "转未标注集"):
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
                    self.parent(), QCoreApplication.translate("Dialog", "无需转换"),
                    QCoreApplication.translate("Dialog", "所选 %1 张图像已全部为 %2，无需转换。")
                    .replace("%1", str(len(img_infos)))
                    .replace("%2", _tr_ops(ops)),
                )
                return

            # 转换前确认
            detail = QCoreApplication.translate("Dialog", "共 %1 张图像将转为 %2").replace(
                "%1", str(len(to_convert)),
            ).replace("%2", _tr_ops(ops))
            if skipped > 0:
                detail += QCoreApplication.translate("Dialog", "（已跳过 %1 张已为 %2 的图像）").replace(
                    "%1", str(skipped),
                ).replace("%2", _tr_ops(ops))
            result = MessageDialog.question(
                self.parent(), QCoreApplication.translate("Dialog", "确认转换"),
                QCoreApplication.translate("Dialog", "确定要转换这些图像吗？\n\n%1").replace("%1", detail),
                buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
            )
            if result != QDialogButtonBox.Yes:
                return
            # 先纯文本窗；进入实际移动文件时才切换为进度模式
            self._begin_busy(
                f"正在准备{ops}（{len(to_convert)} 张）...", simple=True,
            )
            filenames = [info.filename for info in to_convert]
            try:
                async def _work() -> None:
                    await self._model.change_image(
                        to_convert, target,
                        progress_cb=self._report_progress,
                        start_cb=lambda total: self._enter_progress_mode(
                            f"正在{ops}（{total} 张）...", total,
                        ),
                    )

                ok = await self._run_cancellable("convert", _work)
                if not ok:
                    self._apply_filters()
                    return
                LOGGER.info(f"批量转换完成 ops={ops} count={len(to_convert)}")
                if reload_list:
                    # 下面会整表重载，结果不会被使用——省掉读回与 enrich
                    infos = []
                else:
                    # 只增量更新已加载的行，就地写回 train_val 即可，
                    # 无需重新查库/重读标签（后者 4500 张要 9 秒）
                    infos = self._apply_converted(to_convert, target)
            except Exception as e:
                LOGGER.exception(f"批量转换失败 ops={ops} count={len(to_convert)}")
                MessageDialog.critical(self.parent(), QCoreApplication.translate("Dialog", "批量操作失败"), QCoreApplication.translate("Dialog", "%1 失败（%2 张图像）\n%3").replace("%1", _tr_ops(ops)).replace("%2", str(len(to_convert))).replace("%3", str(e)))
                return
            finally:
                self._end_busy()
            if reload_list:
                # 全部转换改的是整段筛选结果，直接重载，避免残留已转走的行
                self._apply_filters()
            else:
                self._publish_filtered_modifications(infos)
                self._refresh_total_count()
            MessageDialog.information(
                self.parent(), QCoreApplication.translate("Dialog", "转换完成"),
                QCoreApplication.translate("Dialog", "已成功将 %1 张图像转为 %2。")
                .replace("%1", str(len(to_convert)))
                .replace("%2", _tr_ops(ops)),
            )
            if on_completed:
                on_completed()
            return

        if ops == "设置标签":
            # 从 img_infos 中提取统一的标签值（View 层已设置）
            tag = img_infos[0].tags
            tag_display = tag if tag else QCoreApplication.translate("Dialog", "（无标签）")

            # 从 DB 获取原始 tags，过滤掉已为该标签的图像
            filenames_all = [info.filename for info in img_infos]
            rows = await asyncio.to_thread(
                self._model.query_images_by_filenames, filenames_all,
            )
            db_tags = {r["filename"]: r.get("tags", "") for r in rows}
            to_set = [i for i in img_infos if db_tags.get(i.filename, "") != tag]
            skipped = len(img_infos) - len(to_set)
            if not to_set:
                MessageDialog.information(
                    self.parent(), QCoreApplication.translate("Dialog", "无需设置"),
                    QCoreApplication.translate("Dialog", "所选 %1 张图像已全部为标签「%2」，无需重复设置。")
                    .replace("%1", str(len(img_infos)))
                    .replace("%2", tag_display),
                )
                if on_completed:
                    on_completed()
                return

            # 设置前确认
            detail = QCoreApplication.translate("Dialog", "共 %1 张图像将设置标签为「%2」。").replace(
                "%1", str(len(to_set)),
            ).replace("%2", tag_display)
            if skipped > 0:
                detail += QCoreApplication.translate("Dialog", "（已跳过 %1 张已为该标签的图像）").replace(
                    "%1", str(skipped),
                )
            result = MessageDialog.question(
                self.parent(), QCoreApplication.translate("Dialog", "确认设置标签"),
                QCoreApplication.translate("Dialog", "确定要设置标签吗？\n\n%1").replace("%1", detail),
                buttons=QDialogButtonBox.Yes | QDialogButtonBox.No,
            )
            if result != QDialogButtonBox.Yes:
                return

            self._begin_busy(f"正在设置标签（{len(to_set)} 张）...", total=len(to_set))
            filenames = [info.filename for info in to_set]
            try:
                async def _work() -> None:
                    await asyncio.to_thread(self._model.set_tags, to_set)

                ok = await self._run_cancellable("tags", _work)
                if not ok:
                    self._apply_filters()
                    return
                LOGGER.info(f"批量设置标签完成 tag={tag_display} count={len(to_set)}")
                # 只改了 tags 字段：直接就地写回，无需重新查库/重读标签
                self._report_progress(len(to_set), f"正在刷新 {len(to_set)} 行…")
                infos = to_set
                mutation = DataMutation(
                    action="modified", filenames=filenames,
                    new_infos=infos,
                )
            except Exception:
                LOGGER.exception(f"设置标签失败 tag={tag_display} count={len(to_set)}")
                MessageDialog.critical(
                    self.parent(), QCoreApplication.translate("Dialog", "批量操作失败"),
                    QCoreApplication.translate("Dialog", "设置标签失败（%1 张图像，标签「%2」）")
                    .replace("%1", str(len(to_set)))
                    .replace("%2", tag_display),
                )
                return
            finally:
                self._end_busy()
            self.data_mutated.emit(mutation)
            MessageDialog.information(
                self.parent(), QCoreApplication.translate("Dialog", "设置标签"),
                QCoreApplication.translate("Dialog", "已成功将 %1 张图像设置标签为「%2」。")
                .replace("%1", str(len(to_set)))
                .replace("%2", tag_display),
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
        if self._busy:
            LOGGER.warning(f"batch_operation_all 调用时操作正忙 ops={ops}，跳过")
            return
        # 查询阶段是纯准备动作，耗时短且不可中断 → 纯文本提示窗
        self._begin_busy(f"正在查询待{ops}的图像...", simple=True)
        # 让纯文本窗先绘制出来再开始查库
        await asyncio.sleep(0)
        try:
            where, params = self._current_filter_query()
            rows = await asyncio.to_thread(
                self._model.query_images, where, 0, 1_000_000_000, params,
            )
            if not rows:
                self._end_busy()
                MessageDialog.information(self.parent(), QCoreApplication.translate("Dialog", "提示"), QCoreApplication.translate("Dialog", "当前筛选条件下没有图像。"))
                return
            infos = [ImageInfo.from_dict(row) for row in rows]
            # 批量操作只用 filename / train_val / tags，不需要标注数据。
            # enrich 会逐张读标签文件（4500 张约 9 秒），这里跳过；
            # 需要的路径在 enrich 之外按需拼（_apply_converted / 删除时现算）。
        except Exception:
            LOGGER.exception(f"查询待{ops}图像失败")
            self._end_busy()
            MessageDialog.critical(self.parent(), QCoreApplication.translate("Dialog", "批量操作失败"), QCoreApplication.translate("Dialog", "查询待%1的图像失败").replace("%1", _tr_ops(ops)))
            return
        finally:
            self._end_busy()
        reload_list = ops in ("转训练集", "转验证集", "转非训练集", "转未标注集")
        await self.batch_operation(ops, infos, reload_list=reload_list)

    @staticmethod
    def _collect_image_shapes(files: list[str]) -> tuple[dict[tuple[int, int], int], int]:
        """读取图像宽高，不解码像素。

        Args:
            files: 图像路径列表。

        Returns:
            (尺寸计数字典, 无法读取的张数)。尺寸键为 ``(width, height)``。
        """
        shapes: dict[tuple[int, int], int] = {}
        unreadable = 0
        for path in files:
            try:
                w, h = DatasetModel._get_image_size_pil(path)
            except Exception:
                unreadable += 1
                # 批量读头失败只保留首条堆栈，其余计入 unreadable
                if unreadable == 1:
                    LOGGER.exception(
                        f"读取图像尺寸失败 path={path}", show_popups=False,
                    )
                continue
            shapes[(w, h)] = shapes.get((w, h), 0) + 1
        return shapes, unreadable

    @staticmethod
    def _classify_shape_notice(
        shapes: dict[tuple[int, int], int],
        unreadable: int,
        total: int,
    ) -> str:
        """分类任务中，非正方形图像的裁剪风险说明。

        YOLO 分类训练使用随机裁剪，验证和预测使用短边对齐后的中心裁剪。
        长方形图贴边的特征两边都可能看不到。全部为正方形时返回空字符串。

        Args:
            shapes: ``(width, height)`` → 张数。
            unreadable: 无法读取尺寸的张数。
            total: 本次待处理图像总数。

        Returns:
            给用户的提醒文本；无需提醒时为空字符串。
        """
        nonsquare = {size: count for size, count in shapes.items() if size[0] != size[1]}
        nonsquare_count = sum(nonsquare.values())
        if nonsquare_count == 0 and unreadable == 0:
            return ""

        lines: list[str] = []
        if nonsquare_count:
            lines.append(
                f"非正方形图像: {nonsquare_count} 张（共 {total} 张）。"
                "YOLO 分类训练会随机裁掉一块再缩放到输入尺寸，"
                "验证和预测则按短边对齐后做中心裁剪。"
                "长方形图贴边的特征，训练时经常被切掉，验证和预测时会固定被切掉。"
            )
            lines.append(
                "建议先把图像做成正方形，并把特征放在画面中间"
                "（按目标区域裁成正方形，或把长方形补成正方形）。"
                "线上推理必须使用同一套补方或裁方，不能把原始长方形直接送进分类模型。"
            )
            ranked = sorted(nonsquare.items(), key=lambda item: item[1], reverse=True)
            shown = ranked[:8]
            detail = "、".join(f"{w}×{h}（{count}张）" for (w, h), count in shown)
            hidden = len(ranked) - len(shown)
            if hidden > 0:
                detail += f"，另有 {hidden} 种尺寸"
            lines.append(f"非正方形尺寸: {detail}")
        if unreadable:
            lines.append(f"无法读取尺寸: {unreadable} 张，未能确认是否为正方形。")
        return "\n".join(lines)

    async def _classify_shape_notice_for(self, files: list[str]) -> str:
        """检查分类图像尺寸，返回需要展示的提醒。

        Args:
            files: 待添加或待导入的图像路径。

        Returns:
            提醒文本；全部为正方形或任务不是分类时为空字符串。
        """
        if self._model.task != "classify" or not files:
            return ""
        # 探测尺寸是准备动作，不显示进度条与按钮
        self._begin_busy(f"正在检查图像尺寸（{len(files)} 张）...", simple=True)
        try:
            shapes, unreadable = await _run_in_thread(self._collect_image_shapes, files)
        except Exception:
            LOGGER.exception(f"检查分类图像尺寸失败 count={len(files)}")
            return f"无法检查图像尺寸（共 {len(files)} 张），未能确认是否为正方形。"
        finally:
            self._end_busy()

        notice = self._classify_shape_notice(shapes, unreadable, len(files))
        if notice:
            nonsquare_count = sum(
                count for (w, h), count in shapes.items() if w != h
            )
            LOGGER.warning(
                f"分类图像尺寸检查 total={len(files)} "
                f"nonsquare={nonsquare_count} unreadable={unreadable}"
            )
        return notice

    @qasync.asyncSlot()
    async def add_images(
        self, im_files: list[str], train_val: str = "not_train",
        category: str = "",
    ) -> None:
        """批量添加图像到数据集（校验→确认→后台执行）。

        分类任务会弹出种类选择对话框，并检查待添加图像是否为正方形。
        非正方形图像会在确认框中提示 YOLO 分类的裁剪风险。

        Args:
            im_files: 待添加的图像文件路径列表。
            train_val: 目标数据划分（"train" | "val" | "not_train"）。
            category: 类别名称（分类任务必须指定，其他任务忽略）。
        """
        if self._busy:
            LOGGER.warning("add_images 调用时操作正忙，跳过")
            return

        # ── 校验（同步，第一个 await 之前执行） ──
        im_files = im_files if isinstance(im_files, list) else [im_files]
        im_files = [str(Path(f)) for f in im_files]
        if not im_files:
            LOGGER.warning("add_images 调用时文件列表为空")
            return

        # 存量比对可能扫描上千个文件名，期间需要给用户反馈。
        # 先弹纯文本提示窗并让出一次事件循环，窗口才能真正显示出来。
        self._begin_busy(
            f"正在校验所选图像（{len(im_files)} 个文件）...", simple=True,
        )
        await asyncio.sleep(0)
        try:
            valid_files = [f for f in im_files if Path(f).exists()]
            invalid_count = len(im_files) - len(valid_files)

            existing = self._model.batch_check_existing(valid_files)
            new_files = [f for f in valid_files if Path(f).name not in existing]
            dup_count = len(valid_files) - len(new_files)
        finally:
            self._end_busy()

        if not new_files:
            LOGGER.warning(f"add_images 无新文件可添加 total={len(im_files)} dup={dup_count}")
            MessageDialog.information(
                self.parent(), QCoreApplication.translate("Dialog", "无需添加"),
                QCoreApplication.translate("Dialog", "所选 %1 张图像全部已存在，无需添加。")
                .replace("%1", str(len(im_files))),
            )
            return

        # ── 分类任务：让用户指定种类 ──
        if self._model.task == "classify":
            names = self._model.class_names
            if not names:
                LOGGER.warning("classify 任务无可用种类，无法添加图像")
                MessageDialog.warning(
                    self.parent(), QCoreApplication.translate("Dialog", "无法添加图像"),
                    QCoreApplication.translate("Dialog", "当前没有可用种类，请先在类别管理中创建种类后再添加图像。"),
                )
                return
            if not category:
                category, ok = InputDialog.get_item(
                    self.parent(), QCoreApplication.translate("Dialog", "选择种类"), QCoreApplication.translate("Dialog", "请选择图像所属种类:"),
                    items=names, current=0,
                )
                if not ok or not category:
                    return

        shape_notice = await self._classify_shape_notice_for(new_files)

        # ── 用户确认 ──
        msg_parts = [QCoreApplication.translate("Dialog", "待添加: %1 张").replace("%1", str(len(new_files)))]
        if category:
            msg_parts.append(QCoreApplication.translate("Dialog", "种类: %1").replace("%1", category))
        if invalid_count:
            msg_parts.append(QCoreApplication.translate("Dialog", "文件不存在: %1").replace("%1", str(invalid_count)))
        if dup_count:
            msg_parts.append(QCoreApplication.translate("Dialog", "已存在(跳过): %1").replace("%1", str(dup_count)))
        if shape_notice:
            msg_parts.append(shape_notice)
        confirm_tail = (
            QCoreApplication.translate("Dialog", "\n\n仍要添加？") if shape_notice else QCoreApplication.translate("Dialog", "\n\n确认添加？")
        )
        reply = MessageDialog.question(
            self.parent(), QCoreApplication.translate("Dialog", "确认添加图像"),
            "\n".join(msg_parts) + confirm_tail,
            buttons=QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No,
        )
        if reply != QDialogButtonBox.Yes:
            return

        # 先纯文本窗；真正开始复制文件时才切换为进度模式
        self._begin_busy(
            f"正在准备添加（{len(new_files)} 张）...", simple=True,
        )
        try:
            async def _work() -> None:
                await self._model.add_image(
                    new_files, train_val, category,
                    progress_cb=self._report_progress,
                    start_cb=lambda total: self._enter_progress_mode(
                        f"正在添加图像（{total} 张）...", total,
                    ),
                )

            ok = await self._run_cancellable("add", _work)
            if not ok:
                await self._apply_filters_async()
                return
            LOGGER.info(f"添加图像完成 count={len(new_files)} train_val={train_val}")
            new_filenames = [Path(f).name for f in new_files]

            def _load_added() -> list[ImageInfo]:
                rows = self._model.query_images_by_filenames(new_filenames)
                infos = [ImageInfo.from_dict(r) for r in rows]
                self.enrich_image_infos(infos)
                return infos

            new_infos = await asyncio.to_thread(_load_added)
            mutation = DataMutation(action="added", new_infos=new_infos)
            self.data_mutated.emit(mutation)
            self._refresh_import_dates()
            await self._apply_filters_async()
        except Exception as e:
            LOGGER.exception(f"添加图像失败 count={len(new_files)} train_val={train_val}")
            MessageDialog.critical(self.parent(), QCoreApplication.translate("Dialog", "添加图像失败"), QCoreApplication.translate("Dialog", "无法添加 %1 张图像\n%2").replace("%1", str(len(new_files))).replace("%2", str(e)))
        finally:
            self._end_busy()

    @qasync.asyncSlot()
    async def import_external_dataset(
        self,
        parsed: ParsedDataset,
        mappings: ClassMapping,
        split_mode: str = "keep",
    ) -> None:
        """按种类映射将外部数据集合并到当前项目。

        分类任务会检查待导入图像是否为正方形，非正方形时在确认框中提示裁剪风险。

        Args:
            parsed: 解析后的外部数据集。
            mappings: 源种类 → 操作映射。
            split_mode: keep / train / val / not_train。
        """
        if self._busy:
            LOGGER.warning("import_external_dataset 调用时操作正忙，跳过")
            return
        if not parsed.items:
            MessageDialog.information(self.parent(), QCoreApplication.translate("Dialog", "提示"), QCoreApplication.translate("Dialog", "外部数据集中没有可导入的图像。"))
            return

        # ── 任务一致性兜底校验（解析阶段已拦截，此处防止绕过弹窗直调）──
        err = check_parsed_dataset_task(self._model.task, parsed)
        if err:
            LOGGER.warning(
                f"导入外部数据集任务不匹配 project_task={self._model.task} "
                f"dataset_task={parsed.task} path={parsed.path}"
            )
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "数据集任务不匹配"), err)
            return

        # ── 重复文件名过滤 ──
        # 存量比对可能扫描上千个文件名，期间需要给用户反馈
        self._begin_busy(
            f"正在校验待导入图像（{len(parsed.items)} 张）...", simple=True,
        )
        await asyncio.sleep(0)
        try:
            all_paths = [it.path for it in parsed.items]
            existing = self._model.batch_check_existing(all_paths)
            to_import = [
                it for it in parsed.items if Path(it.path).name not in existing
            ]
            dup_count = len(parsed.items) - len(to_import)
        finally:
            self._end_busy()
        if not to_import:
            MessageDialog.information(
                self.parent(), QCoreApplication.translate("Dialog", "无需导入"),
                QCoreApplication.translate("Dialog", "所选 %1 张图像全部已存在，无需导入。")
                .replace("%1", str(len(parsed.items))),
            )
            return

        # 同名已存在不允许新增，强制改为合并
        current_set = set(self._model.class_names)
        normalized: ClassMapping = {}
        for src, entry in mappings.items():
            name = entry.target_name or entry.src_name
            if entry.action == ClassAction.ADD and name in current_set:
                normalized[src] = ClassMappingEntry(
                    src_name=entry.src_name,
                    action=ClassAction.MERGE,
                    target_name=name,
                )
            else:
                normalized[src] = entry
        mappings = normalized

        # ── 确认 ──
        add_names = [
            m.src_name for m in mappings.values() if m.action == ClassAction.ADD
        ]
        merge_names = [
            m.src_name for m in mappings.values() if m.action == ClassAction.MERGE
        ]
        skip_names = [
            m.src_name for m in mappings.values() if m.action == ClassAction.SKIP
        ]
        msg_parts = [
            QCoreApplication.translate("Dialog", "待导入: %1 张").replace("%1", str(len(to_import))),
            QCoreApplication.translate("Dialog", "新增种类: %1").replace("%1", str(len(add_names))),
            QCoreApplication.translate("Dialog", "合并种类: %1").replace("%1", str(len(merge_names))),
            QCoreApplication.translate("Dialog", "跳过种类: %1").replace("%1", str(len(skip_names))),
        ]
        if dup_count:
            msg_parts.append(QCoreApplication.translate("Dialog", "已存在(跳过): %1").replace("%1", str(dup_count)))
        shape_notice = await self._classify_shape_notice_for(
            [it.path for it in to_import],
        )
        if shape_notice:
            msg_parts.append(shape_notice)
        confirm_tail = (
            QCoreApplication.translate("Dialog", "\n\n仍要导入？") if shape_notice else QCoreApplication.translate("Dialog", "\n\n确认导入？")
        )
        reply = MessageDialog.question(
            self.parent(), QCoreApplication.translate("Dialog", "确认加载数据集"),
            "\n".join(msg_parts) + confirm_tail,
            buttons=QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No,
        )
        if reply != QDialogButtonBox.Yes:
            return

        # 先纯文本窗（下面还要处理种类映射），导入开始时再切进度模式
        self._begin_busy(
            f"正在准备导入（{len(to_import)} 张）...", simple=True,
        )
        imported: list[str] = []
        try:
            async def _work() -> None:
                nonlocal imported
                # 1. 新增种类（同名已存在则视为合并）
                for m in mappings.values():
                    while self.is_paused:
                        await asyncio.sleep(0.05)
                    if self.is_stopped:
                        raise OperationCancelled()
                    if m.action != ClassAction.ADD:
                        continue
                    name = m.target_name or m.src_name
                    if name not in self._model.class_names:
                        self._model.add_class(name)
                        journal = self._model._journal
                        if journal is not None:
                            journal.added_class_names.append(name)

                current_names = list(self._model.class_names)
                name_to_dst = {n: i for i, n in enumerate(current_names)}

                # 2. 源索引 → 目标索引（None = 跳过）
                src_to_dst: dict[int, int | None] = {}
                for src_idx, src_name in enumerate(parsed.classes):
                    entry = mappings.get(src_name)
                    if entry is None or entry.action == ClassAction.SKIP:
                        src_to_dst[src_idx] = None
                        continue
                    if entry.action == ClassAction.MERGE:
                        tgt = entry.target_name or src_name
                        src_to_dst[src_idx] = name_to_dst.get(tgt)
                    else:  # ADD
                        tgt = entry.target_name or src_name
                        if tgt in name_to_dst:
                            src_to_dst[src_idx] = name_to_dst[tgt]
                        elif src_name in name_to_dst:
                            src_to_dst[src_idx] = name_to_dst[src_name]
                        else:
                            src_to_dst[src_idx] = None

                # 3. 导入
                imported = await self._model.import_external_items(
                    to_import, src_to_dst, current_names, split_mode,
                    progress_cb=self._report_progress,
                    start_cb=lambda total: self._enter_progress_mode(
                        f"正在导入图像（{total} 张）...", total,
                    ),
                )

            ok = await self._run_cancellable("import", _work)
            if not ok:
                self.classes_changed.emit(list(self._model.class_names))
                await self._apply_filters_async()
                return

            LOGGER.info(
                f"加载数据集完成 path={parsed.path} format={parsed.format} "
                f"imported={len(imported)} dup={dup_count}"
            )

            self.classes_changed.emit(list(self._model.class_names))
            # 不再逐张 enrich 后 emit "added"：紧随其后的 _apply_filters_async()
            # 会 reset 列表并按块从库里重新加载，这里的 4500 次查库/读标签/插入
            # 全会被丢弃，却足以把主线程钉死（等待窗因此无法重绘、拖不动）。
            self._refresh_import_dates()
            # 在当前 asyncSlot 内 await，避免 create_task 与 qasync 嵌套冲突
            await self._apply_filters_async()
        except Exception as e:
            LOGGER.exception(
                f"加载数据集失败 path={parsed.path} format={parsed.format}"
            )
            MessageDialog.critical(
                self.parent(), QCoreApplication.translate("Dialog", "加载数据集失败"),
                QCoreApplication.translate("Dialog", "导入外部数据集失败\n%1").replace("%1", str(e)),
            )
            return
        finally:
            self._end_busy()

        MessageDialog.information(
            self.parent(), QCoreApplication.translate("Dialog", "加载完成"),
            QCoreApplication.translate("Dialog", "已成功导入 %1 张图像。").replace("%1", str(len(imported))),
        )

    def select_all(self) -> list:
        """返回当前筛选条件下的全部图像信息。"""
        where, params = self._current_filter_query()
        return self._model.query_images(where, params=params)

    @qasync.asyncSlot()
    async def export_images(
        self, img_infos: list[ImageInfo], export_dir: str = "",
    ) -> None:
        """导出选中的图像到指定目录（后台执行）。

        Args:
            img_infos: 要导出的图像信息列表。
            export_dir: 目标目录（由 View 选择后传入）。
        """
        if not img_infos:
            return
        if not export_dir:
            LOGGER.warning("export_images 调用时未指定导出目录")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "操作失败"), QCoreApplication.translate("Dialog", "请选择导出目录"))
            return
        if self._busy:
            LOGGER.warning("export_images 调用时操作正忙，跳过")
            return
        self._begin_busy(f"正在导出图像（{len(img_infos)} 张）...", total=len(img_infos))

        export_path = Path(export_dir)
        try:
            async def _work() -> None:
                for idx, info in enumerate(img_infos, 1):
                    while self.is_paused:
                        await asyncio.sleep(0.05)
                    if self.is_stopped:
                        raise OperationCancelled()
                    src = self._model.get_image_full_path(info)
                    dst = export_path / src.name
                    counter = 1
                    while dst.exists():
                        dst = export_path / f"{src.stem}_{counter}{src.suffix}"
                        counter += 1
                    await asyncio.to_thread(shutil.copy2, src, dst)
                    journal = self._model._journal
                    if journal is not None:
                        journal.exported_paths.append(str(dst))
                    self._report_progress(idx, f"{idx} / {len(img_infos)}")

            ok = await self._run_cancellable("export", _work)
            if not ok:
                return
            LOGGER.info(f"导出图像完成 count={len(img_infos)} dir={export_dir}")
        except Exception as e:
            LOGGER.exception(f"导出图像失败 count={len(img_infos)} dir={export_dir}")
            MessageDialog.critical(self.parent(), QCoreApplication.translate("Dialog", "导出图像失败"), QCoreApplication.translate("Dialog", "导出 %1 张图像到 %2 失败\n%3").replace("%1", str(len(img_infos))).replace("%2", export_dir).replace("%3", str(e)))
            return
        finally:
            self._end_busy()
        MessageDialog.information(
            self.parent(), QCoreApplication.translate("Dialog", "导出图像"),
            QCoreApplication.translate("Dialog", "已导出 %1 张图像到 %2")
            .replace("%1", str(len(img_infos)))
            .replace("%2", export_dir),
        )

    @qasync.asyncSlot()
    async def export_dataset(self, export_dir: str, fmt: str) -> None:
        """将当前数据集的 train+val 导出为指定格式。

        Args:
            export_dir: 用户选择的导出目录。
            fmt: 格式标识（yolo / coco / voc / png / hk）。
        """
        if not export_dir:
            LOGGER.warning("export_dataset 调用时未指定导出目录")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "操作失败"), QCoreApplication.translate("Dialog", "请选择导出目录"))
            return
        if not fmt:
            LOGGER.warning("export_dataset 调用时未指定格式")
            MessageDialog.warning(self.parent(), QCoreApplication.translate("Dialog", "操作失败"), QCoreApplication.translate("Dialog", "请选择导出格式"))
            return
        if self._busy:
            LOGGER.warning("export_dataset 调用时操作正忙，跳过")
            return

        rows = self._model.query_images(
            "WHERE train_val IN ('train', 'val')",
        )
        img_infos = [ImageInfo.from_dict(r) for r in rows]
        if not img_infos:
            LOGGER.warning("export_dataset 无 train/val 图像可导出")
            MessageDialog.warning(
                self.parent(), QCoreApplication.translate("Dialog", "无法导出"),
                QCoreApplication.translate("Dialog", "当前数据集没有训练集或验证集图像。"),
            )
            return

        self._begin_busy(
            f"正在导出数据集（{len(img_infos)} 张）...", total=len(img_infos),
        )
        exported = 0
        try:
            async def _work() -> None:
                nonlocal exported
                exported = await self._model.export_dataset(
                    export_dir, fmt, img_infos,
                    progress_cb=self._report_progress,
                )

            ok = await self._run_cancellable("export", _work)
            if not ok:
                return
            LOGGER.info(
                f"导出数据集完成 format={fmt} dir={export_dir} count={exported}"
            )
        except Exception as e:
            LOGGER.exception(
                f"导出数据集失败 format={fmt} dir={export_dir}"
            )
            MessageDialog.critical(
                self.parent(), QCoreApplication.translate("Dialog", "导出数据集失败"),
                QCoreApplication.translate("Dialog", "导出到 %1 失败\n%2")
                .replace("%1", export_dir)
                .replace("%2", str(e)),
            )
            return
        finally:
            self._end_busy()

        MessageDialog.information(
            self.parent(), QCoreApplication.translate("Dialog", "导出完成"),
            QCoreApplication.translate("Dialog", "已导出 %1 张图像（格式 %2）到\n%3")
            .replace("%1", str(exported))
            .replace("%2", fmt)
            .replace("%3", export_dir),
        )

    def on_image_metrics_updated(self, metrics: dict[str, dict[str, int]]) -> None:
        """响应训练/验证的 per-image TP/FP/FN 更新。

        将指标写入当前实验 ``predictions.db``，并发射 data_mutated 刷新。

        Args:
            metrics: {filename: {tp, fp, fn}} 映射。
        """
        if not metrics:
            return
        try:
            updated_filenames = self._model.update_image_metrics(metrics)
            if not updated_filenames:
                return
            rows = self._model.query_images_by_filenames(list(updated_filenames))
            new_infos = [ImageInfo.from_dict(r) for r in rows]
            self.enrich_image_infos(new_infos)
            mutation = DataMutation(
                action="modified",
                filenames=list(updated_filenames),
                new_infos=new_infos,
            )
            self.data_mutated.emit(mutation)
            self._apply_filters()
            LOGGER.info(
                f"图像 TP/FP/FN 已同步到实验预测库 count={len(updated_filenames)}"
            )
        except Exception:
            LOGGER.exception("更新图像 TP/FP/FN 指标失败")

    def on_predicted_images_updated(self, records: dict[str, dict]) -> None:
        """预测完成后将结果写入实验库并刷新图像列表。

        Args:
            records: {filename: {task, yolo_lines, classify, pred_cls}}。
        """
        if not records:
            return
        try:
            updated_set = self._model.upsert_predictions(records)
            if not updated_set:
                return
            filenames = list(updated_set)
            rows = self._model.query_images_by_filenames(filenames)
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
            self._apply_filters()
            if self._selected_filename in updated_set:
                self.reselect_requested.emit()
            LOGGER.info(f"预测标签已同步到实验预测库 count={len(updated)}")
        except Exception:
            LOGGER.exception(f"更新预测标签失败 count={len(records)}")


