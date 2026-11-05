"""数据集纯 Python 模型。

从 ``APP.Data.datasets.Dataset(QObject)`` 完整迁移。
无 Qt 依赖。信号接口由 ``DatasetViewModel`` 提供。

本模块是数据集管理的核心数据层，负责：
- 图像文件的增删改查与磁盘 I/O
- YOLO 格式标签的读写与验证
- 类别（class）的 CRUD 及标签文件级联修改
- 数据集划分（train/val/not_train）管理
- 混淆矩阵的持久化
- 统计信息（各类别/各划分的图像数量）

所有耗时操作均通过 ``asyncio.to_thread`` 并行执行，
由上层 ``DatasetViewModel`` 通过 ``asyncio.ensure_future`` 调度。
"""

from __future__ import annotations

# ── 标准库 ──────────────────────────────────────────────
import glob as glob_module
import os
import threading
import time
from pathlib import Path
from typing import Any

# ── 第三方库 ────────────────────────────────────────────
from PIL import Image

# ── 本地模块 ────────────────────────────────────────────
from openly.share import IMG_FORMATS, LOGGER, _run_in_thread
from openly.share.enums.tasks import canonical_task
from openly.modules.datasets.models.image_db import ImageDatabase
from openly.modules.datasets.models.experiment_pred_db import ExperimentPredDatabase
from openly.share.file_io import write_yaml, fast_copy, read_image_size
from openly.share.Pathes import PATHES
from openly.modules.datasets.contracts.ConfusionMatrix import ConfusionMatrix
from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.cancellable_mixin import (
    CancellableOperationMixin,
    OperationCancelled,
)
from openly.modules.datasets.models.dataset_filter import DatasetFilterSession
from openly.modules.datasets.models.soft_trash import SoftTrash
from openly.modules.datasets.models.task_models import (
    TASK_MODEL_MAP, BaseTaskModel, DetectTaskModel,
)
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.share.ops.labels import img2label_paths
import shutil

# 批量操作的块大小：文件搬移与 DB 写库都按此分块。
# SQLite 单事务的 fsync 是主要开销，批量化后从 10.31ms/张 降到 0.07ms/张。
DB_BATCH = 100


class DatasetModel(CancellableOperationMixin):
    """数据集纯数据模型 —— 管理图像、标签、类别和数据库操作。

    职责边界：
    - 持有项目设置、实验设置与数据库引用
    - 提供所有数据操作的纯逻辑实现（无 Qt 依赖）
    - 通过回调机制向外部通知状态变化

    所有 Qt 信号已被移除，替换为可选的回调列表。
    Qt 信号接口由 ``DatasetViewModel`` 提供。

    ``self.data`` 由 ``BaseTaskModel`` 持有和管理，
    包括 data.yaml 的加载、持久化及类别 CRUD。

    线程安全：
    - ``self.lock`` 提供基础的线程互斥锁
    - 批量 I/O 操作通过 ``ThreadPool`` 并行化

    可取消操作能力由 ``CancellableOperationMixin`` 提供。
    """

    # ═══════════════════════════════════════════════════════
    # 构造函数 & 回调管理
    # ═══════════════════════════════════════════════════════

    def __init__(self, db: ImageDatabase | None = None) -> None:
        """初始化数据集模型。

        Args:
            db: 图像数据库实例，为 None 时自动创建默认实例。
        """
        # ── 外部依赖 ──
        self.db = db or ImageDatabase()
        self.pred_db = ExperimentPredDatabase()
        self._confusion_matrix: ConfusionMatrix | None = None  # 混淆矩阵，由 on_experiment_loaded 初始化

        # ── 任务状态 ──
        self.task: str = ""                        # 当前任务类型字符串
        self._task_model: BaseTaskModel | None = None  # 任务策略实例

        # ── 数据集状态 ──
        self.lock = threading.Lock()  # 线程安全锁

        # ── 可取消操作 ──
        self._init_cancellable()

    def on_experiment_loaded(self) -> None:
        """挂载实验预测库并初始化混淆矩阵。

        从 ``PATHES.get_confusion_matrix_imfiles_path()`` 加载混淆矩阵。
        实验路径由 ``PATHES.set_experiment_dir()`` 在源头配置。
        """
        try:
            if PATHES.experiment_dir:
                pred_path = PATHES.get_predictions_db_path()
                self.pred_db.set_db_path(pred_path)
                self.db.set_predictions_db_path(pred_path)
            else:
                self.pred_db.set_db_path("")
                self.db.set_predictions_db_path(None)
        except Exception:
            LOGGER.exception("挂载实验预测库失败")
            self.db.set_predictions_db_path(None)

        try:
            self._confusion_matrix = ConfusionMatrix.load(
                PATHES.get_confusion_matrix_imfiles_path(), self.class_names,
            )
        except FileNotFoundError:
            self._confusion_matrix = None
        except Exception:
            LOGGER.exception("数据集 Model 实验加载失败")
            self._confusion_matrix = None

    @property
    def confusion_matrix(self) -> ConfusionMatrix | None:
        """当前实验的混淆矩阵。

        由 ``on_experiment_loaded()`` 初始化，实验未设置时返回 None。
        """
        return self._confusion_matrix

    # ═══════════════════════════════════════════════════════
    # 初始化 & 任务配置
    # ═══════════════════════════════════════════════════════

    def on_project_loaded(self, task: str = "") -> None:
        """初始化项目数据集。

        设置任务类型、数据集根目录和数据库路径。
        数据集根目录由 task model 管理，各任务类型自行决定默认路径。
        项目路径从 ``PATHES.project_dir`` 读取。

        同时执行旧版项目数据迁移（no_label → not_train）。

        Args:
            task: 项目任务类型（"detect" | "segment" | "pose" | "obb" | "classify"）。
        """
        try:
            self.task = task
            task_cls = TASK_MODEL_MAP.get(canonical_task(task), DetectTaskModel)
            self._task_model = task_cls(str(PATHES.project_dir))
            self.db.set_db_path(str(PATHES.get_database_path()))
            # 切换项目时先卸下上一实验的预测库，等 on_experiment_loaded 再挂
            self.pred_db.set_db_path("")
            self.db.set_predictions_db_path(None)
            # 分类任务：names 必须与 ultralytics 字母序索引对齐
            self._sync_classify_class_order()
            # 清理上次异常退出遗留的 .trash 会话与快照（24 小时前的）
            SoftTrash.cleanup_stale_sessions()
        except Exception:
            LOGGER.exception(f"数据集 Model 项目加载失败 task={task}")

    # ═══════════════════════════════════════════════════════
    # 数据集属性（路径 & 元数据）
    # ═══════════════════════════════════════════════════════

    @property
    def class_names(self) -> list[str]:
        """类别名称列表。委托给 ``_task_model.class_names``。"""
        return self._task_model.class_names if self._task_model else []

    @staticmethod
    def _get_image_size_pil(file_path: str) -> tuple[int, int]:
        """仅读取图像尺寸，不加载像素数据。

        JPEG 走文件头扫描（比 PIL 快约 14 倍），其他格式回退 PIL。

        Args:
            file_path: 图像文件路径。

        Returns:
            (width, height) 元组。
        """
        return read_image_size(file_path)

    # ═══════════════════════════════════════════════════════
    # 图像 I/O
    # ═══════════════════════════════════════════════════════

    # ── 数据库查询委托（供 ViewModel 使用）────────────

    def query_images(
        self,
        conditions: str = "",
        start_row: int = 0,
        load_count: int = 1_000_000_000,
        params: tuple = (),
    ) -> list[dict]:
        """查询图像记录，返回原始字典列表。

        Args:
            conditions: SQL WHERE 条件字符串（含 "WHERE" 关键字）。
            start_row: 分页起始行。
            load_count: 最大返回行数。
            params: 与 ``conditions`` 中 ``?`` 对应的绑定参数。
        """
        return self.db.query_images(conditions, start_row, load_count, params)

    def query_count(self, conditions: str = "", params: tuple = ()) -> int:
        """查询符合条件的图像记录总数。

        Args:
            conditions: SQL WHERE 条件字符串（含 "WHERE" 关键字）。
            params: 与 ``conditions`` 中 ``?`` 对应的绑定参数。
        """
        return self.db.query_count(conditions, params)

    def query_import_dates(self) -> list[str]:
        """返回全部样本的导入日期（去重，新的在前）。"""
        return self.db.query_import_dates()

    def query_images_by_filenames(self, filenames: list[str]) -> list[dict]:
        """按文件名批量查询图像记录。"""
        return self.db.query_images_by_filenames(filenames)

    def get_prediction_records(
        self, filenames: list[str],
    ) -> dict[str, dict[str, Any]] | None:
        """批量获取实验预测记录（供列表批量 enrich 使用）。

        Args:
            filenames: 图像文件名（basename）列表。

        Returns:
            {filename: 记录字典}；当前无实验或预测库不可用时返回 None，
            表示调用方应跳过预测标签而不是逐张回查。
        """
        if not PATHES.experiment_dir or not self.pred_db.db_path:
            return None
        return self.pred_db.get_predictions(filenames)

    def img_infos(self) -> list[ImageInfo]:
        """从数据库查询所有图像信息并转换为 ImageInfo 列表。"""
        return [ImageInfo.from_dict(r) for r in self.db.query_images()]

    """原缩略图方法 ``_get_thumbnail_path`` / ``_save_thumbnail`` / ``_delete_thumbnail``
    已移除。图像现在由 ``image_list_delegate`` 通过 ``ImageInfo.full_path`` 加载原图并缩放显示。"""

    def get_img_info(self, filename: str) -> ImageInfo:
        """获取单张图像的完整信息。

        从数据库查询已有记录，并自动填充 full_path。

        Args:
            filename: 图像文件名。

        Returns:
            已填充 full_path 的 ImageInfo 实例。

        Raises:
            FileNotFoundError: 数据库中无该文件名记录。
        """
        old = self.db.query_images_by_filenames([filename])
        if old:
            info = ImageInfo.from_dict(old[0])
            info.full_path = str(self.get_image_full_path(info))
            return info
        raise FileNotFoundError(f"图像文件不存在: {filename}")

    def create_img_info(self, im_file: str, h: int, w: int, train_val: str = "not_train") -> ImageInfo:
        """为新添加的图像创建 ImageInfo。

        用于 ``add_image`` 中新复制文件的元数据初始化（此时文件尚未入库）。

        Args:
            im_file: 图像文件绝对路径。
            h: 原图高度。
            w: 原图宽度。
            train_val: 数据划分（"train" | "val" | "not_train"）。

        Returns:
            新创建的 ImageInfo 实例。
        """
        info = ImageInfo(
            filename=Path(im_file).name,
            width=w,
            height=h,
            last_modified=os.path.getmtime(im_file),
            classes="",
            train_val=train_val,
            added_date=time.time(),
        )
        return info

    def get_pred_label_from_record(
        self, info: ImageInfo, record: dict,
    ) -> AnnotationInstances | None:
        """从预测记录解析预测标注（委托给 ``_task_model``）。

        Args:
            info: 图像元数据。
            record: ``ExperimentPredDatabase`` 返回的记录字典。

        Returns:
            预测标注；任务不支持或无几何数据时返回 None。
        """
        if self._task_model is None:
            return None
        return self._task_model.get_pred_label_from_record(info, record)

    def get_split_images_dir(self, train_val: str) -> Path:
        """返回某个划分的图像目录（供批量路径拼接使用）。

        ``get_image_full_path`` 需要 train_val/classes 才能定位，逐张调用会
        反复走 task_model 的目录解析（每次约 1.4ms，含 mkdir 与 exists 检查）。
        批量场景下目标目录是固定的，整批只解析一次即可。

        Args:
            train_val: 数据划分（"train" | "val" | "not_train"）。

        Returns:
            该划分的图像目录。
        """
        tm = self._task_model
        if tm is None:
            return Path()
        if train_val == "not_train":
            return tm.get_not_train_images_dir()
        return tm.get_train_dir() if train_val == "train" else tm.get_val_dir()

    def get_image_full_path(self, info: ImageInfo) -> Path:
        """从 ImageInfo 的 filename 和 train_val 推导图像全路径。

        统一委托给 ``_task_model.get_image_full_path()``。

        Args:
            info: ImageInfo 实例（需包含 filename、train_val、classes）。

        Returns:
            图像文件的绝对 Path。
        """
        return self._task_model.get_image_full_path(
            info.filename, info.train_val, info.classes,
        )

    def get_img_files(self, img_path: str | list[str]) -> list[str]:
        """从目录或文件列表中提取所有符合格式的图像文件路径。

        支持三种输入：
        - 目录路径：递归搜索目录下所有图像
        - 文本文件：逐行读取路径（支持相对路径 ./ 转换）
        - 路径列表：逐个处理

        Args:
            img_path: 单个路径或路径列表。

        Returns:
            排序后的绝对路径列表（仅包含 IMG_FORMATS 中的格式）。

        Raises:
            FileNotFoundError: 路径不存在时抛出。
        """
        f = []
        for p in img_path if isinstance(img_path, list) else [img_path]:
            p = Path(p)
            if p.is_dir():
                # 目录 → 递归搜索所有文件
                f += glob_module.glob(str(p / "**" / "*.*"), recursive=True)
            elif p.is_file():
                # 文本文件 → 逐行读取路径
                with open(p, encoding="utf-8") as t:
                    lines = t.read().strip().splitlines()
                    parent = str(p.parent) + os.sep
                    # 将 ./ 开头的相对路径转换为绝对路径
                    f += [x.replace("./", parent) if x.startswith("./") else x for x in lines]
            else:
                raise FileNotFoundError(f"{p} does not exist")
        # 过滤：仅保留 IMG_FORMATS 中定义的有效图像格式
        return sorted(x.replace("/", os.sep) for x in f if x.split(".")[-1].lower() in IMG_FORMATS)

    # ═══════════════════════════════════════════════════════
    # 添加 / 移动 / 删除 图像数据
    # ═══════════════════════════════════════════════════════

    def batch_check_existing(self, im_files: list[str]) -> set[str]:
        """批量查询数据库中已存在的文件名集合。

        只取 filename 列（``SELECT filename``），不取回整行——
        调用方只关心存在性，没必要付 classes/tags 等十余列的解析成本。

        Args:
            im_files: 图像文件路径列表。

        Returns:
            已存在于数据库中的文件名字集合。
        """
        filenames = [Path(f).name for f in im_files]
        return self.db.query_existing_filenames(filenames)

    async def add_image(
        self, im_files: list[str], train_val: str = "not_train",
        category: str = "", progress_cb=None, start_cb=None,
    ) -> list[str]:
        """异步批量添加已验证的图像（可取消）。

        逐条处理以便检查取消标志；成功的文件名写入 journal。

        Args:
            im_files: 已验证的图像文件路径列表。
            train_val: 目标数据划分（"train" | "val" | "not_train"）。
            category: 类别名称（分类任务由用户指定）。
            progress_cb: 可选进度回调 ``(done, total)``。
            start_cb: 可选回调，真正开始添加前触发，参数为待处理总数。

        Returns:
            成功添加的文件名列表。

        Raises:
            OperationCancelled: 用户确认撤销。
            OperationAborted: 用户确认中止（已完成部分保留）。
        """
        if not im_files:
            return []

        cats = category
        added_names: list[str] = []
        total = len(im_files)
        if start_cb is not None:
            start_cb(total)

        # 目标目录整批只解析一次（get_train_dir 每次约 1.3ms，含 mkdir 与 exists）
        target_dir = self._task_model.resolve_add_dir(train_val, cats)

        def _add_chunk(chunk: list[str]) -> list[dict]:
            """线程内：整块添加，只做一次线程切换。

            逐张 ``_run_in_thread`` 每张要付 3 次线程切换 + 事件循环往返，
            整块交给线程池后每块只付一次。
            """
            out: list[dict] = []
            for f in chunk:
                try:
                    w, h = self._get_image_size_pil(f)
                    new_path = self._task_model.add_image(
                        f, train_val, cats, target_dir=target_dir,
                    )
                except Exception:
                    LOGGER.exception(f"添加图像失败 path={f}", show_popups=False)
                    continue

                filename = Path(new_path).name
                classes_field = cats
                try:
                    # 标签刚由 add_image 写出，路径已知，直接从文件解析类别，
                    # 省掉 get_classes 里的路径推导与 exists 探测
                    label_file = img2label_paths([new_path])[0]
                    label_cats = self._task_model.get_classes_from_label(label_file)
                    if label_cats:
                        classes_field = label_cats
                except Exception:
                    pass

                out.append(ImageInfo(
                    filename=filename,
                    width=w, height=h,
                    last_modified=os.path.getmtime(new_path),
                    classes=classes_field,
                    train_val=train_val,
                    added_date=time.time(),
                ).to_dict())
            return out

        batch_size = DB_BATCH
        done = 0
        for start in range(0, total, batch_size):
            await self._checkpoint()
            chunk = im_files[start:start + batch_size]
            results = await _run_in_thread(_add_chunk, chunk)
            done += len(chunk)

            if results:
                await _run_in_thread(self.db.add_images_batch, results)
                for r in results:
                    added_names.append(r["filename"])
                    if self._journal is not None:
                        self._journal.added_filenames.append(r["filename"])

            if progress_cb is not None:
                progress_cb(done, total)

        return added_names

    async def change_image(
        self, img_infos: list[ImageInfo], train_val: str,
        progress_cb=None, start_cb=None,
    ) -> list[str]:
        """异步批量移动图像（可取消）。

        Args:
            img_infos: 待移动图像。
            train_val: 目标划分。
            progress_cb: 可选进度回调 ``(done, total)``。
            start_cb: 可选回调，真正开始移动前触发，参数为待处理总数。
        """
        return await self._change_image_core(
            img_infos, train_val, record=True,
            progress_cb=progress_cb, start_cb=start_cb,
        )

    async def _change_image_core(
        self,
        img_infos: list[ImageInfo],
        train_val: str,
        record: bool = True,
        progress_cb=None,
        start_cb=None,
    ) -> list[str]:
        """移动图像核心逻辑。

        每块（``DB_BATCH`` 张）移动完成后批量写回一次 DB。

        取消一致性：取消由整库快照保证（``begin_cancellable`` 建的 data.db），
        ``rollback_operation`` 会整库覆盖恢复。因此无需逐张写库——
        实测逐张提交 10.31ms/张、批量 0.07ms/张，4500 张差 46 秒。

        Args:
            img_infos: 待移动图像。
            train_val: 目标划分。
            record: 是否写入 journal（撤回回转时为 False）。
            progress_cb: 可选进度回调 ``(done, total)``，每块完成后调用。
        """
        filtered = [i for i in img_infos if i.train_val != train_val]
        if not filtered:
            return []

        done: list[ImageInfo] = []
        total = len(filtered)
        if start_cb is not None:
            start_cb(total)
        batch_size = DB_BATCH
        for start in range(0, total, batch_size):
            await self._checkpoint()
            chunk = filtered[start:start + batch_size]

            def _move_chunk(items: list[ImageInfo]) -> None:
                """线程内：逐张移文件并收集旧的划分值。"""
                for info in items:
                    old_tv = info.train_val
                    self._task_model.change_image(info, train_val)
                    info.train_val = train_val
                    if record and self._journal is not None:
                        self._journal.convert_records.append(
                            (info.filename, old_tv)
                        )

            await _run_in_thread(_move_chunk, chunk)
            done.extend(chunk)

            # 每块一次事务，而非每张一次
            updates = []
            for info in chunk:
                d = info.to_dict()
                d["old_filename"] = info.filename
                updates.append(d)
            await _run_in_thread(self.db.update_images_batch, updates)

            if progress_cb is not None:
                progress_cb(len(done), total)

        return [str(self.get_image_full_path(i)) for i in done]

    async def delete_image(
        self, filenames: list[str], progress_cb=None, start_cb=None,
    ) -> None:
        """异步软删除图像（可取消，取消可完整恢复）。

        文件移入 ``SoftTrash`` 回收区，DB 行删除；取消时 restore，成功时 commit。

        性能：回收区搬移走 ``move_file_to``（硬链接，约 0.2ms/张，绕开过滤
        驱动对 rename 的 35ms 惩罚），manifest 每块只落盘一次。
        实测 200 张从 10.79ms/张 降到 0.21ms/张。

        取消语义：``_checkpoint()`` 在每块开始前检查；撤销走
        ``rollback_operation`` → ``trash.restore()`` 完整移回，中止则保留。

        Args:
            filenames: 待删除的文件名列表。
            progress_cb: 可选进度回调 ``(done, total)``，每块完成后调用。
            start_cb: 可选回调，在查库/准备完成、真正开始删文件前触发，
                参数为实际处理总数。用于让等待窗从纯文本切到进度模式。
        """
        if not filenames:
            return

        rows = await _run_in_thread(self.db.query_images_by_filenames, filenames)
        infos = [ImageInfo.from_dict(r) for r in rows]
        if not infos:
            return

        trash = SoftTrash()
        journal = self._journal
        if journal is not None:
            journal.trash = trash
            journal.op = "delete_images"

        has_label = self.task != "classify"
        # 路径推导放在主线程（纯字符串拼接，无 I/O）
        items = [
            (info.filename, self.get_image_full_path(info), row)
            for info, row in zip(infos, rows)
        ]

        def _stage_chunk(chunk: list) -> None:
            """线程内：移入回收区后批量删库（单事务提交）。"""
            names = trash.stage_images(chunk, has_label=has_label)
            if names:
                self.db.delete_images_batch(names)

        total = len(items)
        if start_cb is not None:
            start_cb(total)
        batch_size = DB_BATCH
        for start in range(0, total, batch_size):
            await self._checkpoint()
            chunk = items[start:start + batch_size]
            await _run_in_thread(_stage_chunk, chunk)
            if progress_cb is not None:
                progress_cb(min(start + batch_size, total), total)

    def _delete_one_image(self, info: ImageInfo) -> None:
        """在线程池中执行：删除图像及标签文件。委托给 ``_task_model``。"""
        self._task_model.delete_image(info)

    # ═══════════════════════════════════════════════════════
    # 标签读取与解析（委托给 TaskModel）
    # ═══════════════════════════════════════════════════════

    def get_label(
        self,
        info: ImageInfo,
        pred_record: dict[str, Any] | None = None,
        use_batch_pred: bool = False,
    ) -> tuple[AnnotationInstances, AnnotationInstances | None]:
        """获取单张图像的完整标签数据。委托给 ``_task_model``。

        这是标注画布加载图像时的**主要入口**。

        Args:
            info: 图像元数据（包含 filename、width、height、classes、train_val）。
            pred_record: 已批量查好的预测记录；``use_batch_pred=True`` 时
                直接采用（``None`` 表示库里确实没有该行，不再回查）。
            use_batch_pred: True 表示 ``pred_record`` 已是权威结果，
                跳过一次单条 sqlite 查询。
        """
        # ── 真实标签 ──
        true_label = self._task_model.get_true_label(info)
        true_label.ori_shape = (info.height, info.width)
        true_label.class_names = self.class_names
        # ── 预测标签（实验 predictions.db）──
        pred_label = None
        if use_batch_pred:
            record = pred_record
        elif PATHES.experiment_dir:
            record = self.pred_db.get_prediction(info.filename)
        else:
            record = None
        if record is not None:
            pred_label = self._task_model.get_pred_label_from_record(
                info, record,
            )
        if pred_label is not None:
            pred_label.ori_shape = (info.height, info.width)
            pred_label.class_names = self.class_names

        return true_label, pred_label

    # ═══════════════════════════════════════════════════════
    # 标签保存
    # ═══════════════════════════════════════════════════════

    async def save_label(self, instances: AnnotationInstances) -> str:
        """保存标注标签。委托给 ``_task_model.save_label()``。

        保存后更新 img_info 的 classes 字段并持久化到数据库。

        Args:
            instances: 标注实例数据（需设置 ``im_file``）。

        Returns:
            更新后的 classes 字符串（末尾带逗号），供 ViewModel 发射 DataMutation。
        """
        img_info = self.get_img_info(Path(instances.im_file).name)

        await _run_in_thread(self._task_model.save_label, img_info, instances)

        # ── 更新 classes 字段到数据库 ──
        # 注意：不能从 img_info 读取 classes，因为它是 save_label 之前的旧状态。
        # classify 任务 save_label 会移动文件到新类别目录，
        # YOLO 任务 save_label 会写入新标签文件，
        # 统一从 instances（本次保存的新数据）中提取类别索引。
        new_classes = self._extract_classes(instances)
        img_info.classes = new_classes
        self.db.update_classes(img_info.filename, new_classes)
        return new_classes

    @staticmethod
    def _extract_classes(instances: AnnotationInstances) -> str:
        """从 instances 提取类别索引字符串。

        末尾逗号用于 SQL LIKE '%idx,%' 精确匹配。

        Args:
            instances: 标注实例数据。

        Returns:
            逗号分隔的类别索引字符串，无类别时返回空字符串。
        """
        cls_list = instances.get_cls_list()
        if not cls_list:
            return ""
        # 去重，保持首次出现顺序
        seen: set[int] = set()
        unique_ids: list[str] = []
        for c in cls_list:
            if c < 0:
                continue
            if c not in seen:
                seen.add(c)
                unique_ids.append(str(c))
        return ",".join(unique_ids) + "," if unique_ids else ""

    # ═══════════════════════════════════════════════════════
    # 数据集管理（划分、导入、标签索引）
    # ═══════════════════════════════════════════════════════

    

    def parse_external_dataset(self, dataset_path: str) -> tuple[list[str] | None, list[str] | None]:
        """解析外部数据集。委托给 ``_task_model.parse_external_dataset()``。"""
        return self._task_model.parse_external_dataset(dataset_path, self.class_names)

    async def load_dataset(self, data_path: str) -> None:
        """异步导入外部数据集。

        先解析并验证数据集结构，再将 train/val 图像分别添加到对应划分。

        Args:
            data_path: 外部数据集根路径。
        """
        train, val = self.parse_external_dataset(data_path)
        if train:
            await self.add_image(train, "train")
        if val:
            await self.add_image(val, "val")

    async def import_external_items(
        self,
        items: list,
        src_to_dst: dict[int, int | None],
        class_names: list[str],
        split_mode: str = "keep",
        progress_cb=None,
        start_cb=None,
    ) -> list[str]:
        """按种类映射导入已解析的外部图像（可取消）。

        自行复制图像并写入重映射后的 YOLO 标签（含 not_train），
        不走 ``add_image`` 的源标签复制逻辑。

        Args:
            items: ``ParsedItem`` 列表。
            src_to_dst: 源种类索引 → 目标索引；值为 None 表示跳过该种类标注。
            class_names: 当前项目种类名称列表（用于分类目录与 DB classes）。
            split_mode: keep / train / val / not_train。
            progress_cb: 可选进度回调 ``(done, total)``。

        Returns:
            成功导入的文件名列表。

        Raises:
            OperationCancelled: 用户确认撤销。
            OperationAborted: 用户确认中止（已完成部分保留）。
        """
        from openly.data.formats.labels import write_label_file
        from openly.modules.datasets.models.importers.types import ParsedItem
        import numpy as np

        if not items:
            return []

        is_classify = self.task == "classify"

        # 三个划分的目标目录整批只解析一次：get_train_dir() 每次调用要
        # mkdir + 多级 exists 探测，实测 1.95ms/次，逐张调用 4500 次就是 8.8 秒。
        _split_dirs: dict[str, Path] = {}
        if not is_classify:
            for tv in ("train", "val", "not_train"):
                d = (
                    self._task_model.get_not_train_images_dir()
                    if tv == "not_train"
                    else (
                        self._task_model.get_train_dir()
                        if tv == "train"
                        else self._task_model.get_val_dir()
                    )
                )
                d.mkdir(parents=True, exist_ok=True)
                _split_dirs[tv] = d

        def _resolve_split(item: ParsedItem) -> str:
            if split_mode == "keep":
                return item.split if item.split in ("train", "val", "not_train") else "train"
            if split_mode in ("train", "val", "not_train"):
                return split_mode
            return "train"

        # 标签目录也预先建好，写标签时不再逐张探测/创建
        if not is_classify:
            for d in _split_dirs.values():
                lbl_dir = d.parent / "labels"
                lbl_dir.mkdir(parents=True, exist_ok=True)

        def _remap_labels(item: ParsedItem) -> list:
            rows = []
            for lab in item.labels:
                dst = src_to_dst.get(lab.cls_idx)
                if dst is None:
                    continue
                row = np.array([float(dst), *lab.coords], dtype=np.float32)
                rows.append(row)
            return rows

        def _import_one(item: ParsedItem) -> dict | None:
            src = Path(item.path)
            if not src.exists():
                LOGGER.warning(f"导入跳过，源文件不存在 path={item.path}")
                return None

            train_val = _resolve_split(item)

            if is_classify:
                src_cls = item.class_idx
                if src_cls < 0 and item.labels:
                    src_cls = item.labels[0].cls_idx
                dst_cls = src_to_dst.get(src_cls)
                if dst_cls is None:
                    return None
                if dst_cls < 0 or dst_cls >= len(class_names):
                    return None
                category = class_names[dst_cls]
                new_path = self._task_model.add_image(
                    str(src), train_val, category,
                )
                classes_field = category
            else:
                remapped = _remap_labels(item)
                target_dir = _split_dirs[train_val]
                new_path = str(target_dir / src.name)
                fast_copy(src, new_path)
                label_path = img2label_paths([new_path])[0]
                write_label_file(label_path, remapped, ensure_dir=False)
                unique_ids = sorted({int(r[0]) for r in remapped})
                classes_field = (
                    ",".join(str(c) for c in unique_ids) + "," if unique_ids else ""
                )

            w, h = read_image_size(str(src))
            return ImageInfo(
                filename=Path(new_path).name,
                width=w, height=h,
                last_modified=os.path.getmtime(new_path),
                classes=classes_field,
                train_val=train_val,
                added_date=time.time(),
            ).to_dict()

        imported: list[str] = []
        batch_dicts: list[dict] = []
        total = len(items)
        if start_cb is not None:
            start_cb(total)

        def _import_chunk(chunk: list) -> list[dict]:
            """线程内：整块导入，只做一次线程切换。"""
            out: list[dict] = []
            for it in chunk:
                r = _import_one(it)
                if r is not None:
                    out.append(r)
            return out

        # 按块处理：逐张 _run_in_thread 每张都要线程切换 + 事件循环往返，
        # 几百张累计可观；整块交给线程池后每块只付一次调度成本。
        batch_size = DB_BATCH
        done = 0
        for start in range(0, total, batch_size):
            await self._checkpoint()
            chunk = items[start:start + batch_size]
            results = await _run_in_thread(_import_chunk, chunk)
            done += len(chunk)

            if results:
                batch_dicts.extend(results)
                for r in results:
                    imported.append(r["filename"])
                    if self._journal is not None:
                        self._journal.imported_filenames.append(r["filename"])
                        self._journal.added_filenames.append(r["filename"])
            # 每块一次写库
            if batch_dicts:
                await _run_in_thread(self.db.add_images_batch, batch_dicts)
                batch_dicts = []

            if progress_cb is not None:
                progress_cb(done, total)

        return imported

    async def export_dataset(
        self,
        export_dir: str,
        fmt: str,
        img_infos: list[ImageInfo],
        progress_cb=None,
    ) -> int:
        """将图像与真实标签导出为指定格式数据集。

        Args:
            export_dir: 导出根目录。
            fmt: 格式标识（yolo / coco / voc / png / hk）。
            img_infos: 待导出图像（应为 train/val）。
            progress_cb: 可选进度回调 ``(done, total)``。

        Returns:
            成功写出的图像张数。

        Raises:
            OperationCancelled: 用户确认取消。
            ValueError: 格式与任务不兼容或路径无效。
        """
        from openly.modules.datasets.models.exporters import get_exporter

        if not img_infos:
            return 0
        if self._task_model is None:
            raise ValueError("任务模型未初始化，无法导出")

        exporter = get_exporter(fmt, self.task)
        await _run_in_thread(exporter.prepare, export_dir, list(self.class_names))

        total = len(img_infos)
        done = 0
        for info in img_infos:
            await self._checkpoint()
            src = self.get_image_full_path(info)
            if not Path(src).exists():
                LOGGER.warning(
                    f"导出跳过，源图像不存在 path={src} file={info.filename}"
                )
                continue

            def _export_one(
                _info: ImageInfo = info,
                _src: Path = Path(src),
            ) -> list[str]:
                try:
                    instances = self._task_model.get_true_label(_info)
                except Exception:
                    LOGGER.exception(
                        f"读取真实标签失败 file={_info.filename}，导出空标注"
                    )
                    instances = AnnotationInstances(
                        normalized=True, im_file=str(_src),
                    )
                instances.ori_shape = (_info.height, _info.width)
                instances.class_names = list(self.class_names)
                before = len(exporter.written_paths)
                exporter.write_item(_info, _src, instances)
                return exporter.written_paths[before:]

            new_paths = await _run_in_thread(_export_one)
            if self._journal is not None:
                self._journal.exported_paths.extend(new_paths)
            done += 1
            if progress_cb is not None:
                progress_cb(done, total)

        await _run_in_thread(exporter.finalize)
        if self._journal is not None:
            tracked = set(self._journal.exported_paths)
            for p in exporter.written_paths:
                if p not in tracked:
                    self._journal.exported_paths.append(p)

        LOGGER.info(f"格式导出完成 format={fmt} dir={export_dir} count={done}")
        return done

    def set_tags(self, img_infos: list[ImageInfo]) -> None:
        """设置图像的标签（tag）并批量更新数据库。

        取消时由操作前 DB 快照整库恢复，无需逐条记录旧 tags。

        Args:
            img_infos: 待更新标签的图像信息列表。
        """
        if not img_infos:
            return

        updates: list[dict] = []
        for info in img_infos:
            while self._should_pause():
                time.sleep(0.05)
            self._raise_if_cancelled()
            updates.append({"old_filename": info.filename, "tags": info.tags})

        self.db.update_images_batch(updates)

    # ═══════════════════════════════════════════════════════
    # 类别 CRUD（增删改插）—— 协调 DB 与 TaskModel
    # ═══════════════════════════════════════════════════════
    # 类别操作会影响：
    # 1. data.yaml 中的 names 和 nc 字段（TaskModel 负责）
    # 2. 所有标签文件中的类别索引（TaskModel 负责，DatasetModel 提供 im_files）
    # 3. 数据库中的 classes 字段（DatasetModel 负责）
    # 4. 分类任务中的目录结构（TaskModel 负责，DatasetModel 协调图像迁移）

    # ── 辅助：解析 YOLO 图像路径 ──────────────────────────

    def _get_train_val_img_infos(self) -> list[ImageInfo]:
        """获取所有有标签的图像元数据列表。

        用于类别 CRUD 时批量重写标签文件。
        包含 train、val 和 not_train 划分。
        """
        img_dicts = self.db.query_images(
            "WHERE train_val IN ('train', 'val', 'not_train')")
        return [ImageInfo.from_dict(d) for d in img_dicts]

    def _sync_classify_class_order(self) -> None:
        """分类任务：将 names 按字母序对齐，并重写数据库 classes 索引。"""
        if self.task != "classify" or self._task_model is None:
            return
        ensure = getattr(self._task_model, "ensure_names_sorted", None)
        if ensure is None:
            return
        old_names = ensure()
        self._remap_db_classes_by_names(old_names, list(self.class_names))

    def _remap_db_classes_by_names(
        self,
        old_names: list[str],
        new_names: list[str],
    ) -> None:
        """按旧/新种类名映射重写数据库 ``classes`` 字段。

        不在新列表中的旧索引（已删除种类）会被移除。
        ``pred_cls`` 来自模型输出，本身已是字母序索引，不在此重写。

        Args:
            old_names: 变更前的种类名称列表。
            new_names: 变更后的种类名称列表。
        """
        if old_names == new_names:
            return
        old_to_new: dict[int, int] = {}
        for i, name in enumerate(old_names):
            if name in new_names:
                old_to_new[i] = new_names.index(name)
        # 旧种类全部保留且索引未变（例如在末尾追加且无需插入重排）
        if len(old_to_new) == len(old_names) and all(
            old_to_new[i] == i for i in range(len(old_names))
        ):
            return

        img_infos = self._get_train_val_img_infos()
        updates: list[dict] = []
        for info in img_infos:
            cats = (info.classes or "").rstrip(",").split(",")
            new_parts: list[str] = []
            changed = False
            for c in cats:
                c = c.strip()
                if not c:
                    continue
                if c.isdigit():
                    old_idx = int(c)
                    if old_idx in old_to_new:
                        new_idx = old_to_new[old_idx]
                        if new_idx != old_idx:
                            changed = True
                        new_parts.append(str(new_idx))
                    else:
                        changed = True  # 种类已删除，丢弃该索引
                else:
                    new_parts.append(c)
            if changed:
                info.classes = (",".join(new_parts) + ",") if new_parts else ""
                u = info.to_dict()
                u["old_filename"] = info.filename
                updates.append(u)
        if updates:
            self.db.update_images_batch(updates)
            LOGGER.info(
                f"分类种类索引已重映射 count={len(updates)} "
                f"old={old_names} new={new_names}"
            )

    def add_class(self, cls_name: str) -> None:
        """添加新类别。委托给 ``_task_model.on_add_class()``。"""
        old_names = list(self.class_names)
        self._task_model.on_add_class(cls_name)
        if self.task == "classify":
            self._remap_db_classes_by_names(old_names, list(self.class_names))

    async def delete_class(self, cls: int) -> None:
        """异步删除指定索引的类别（可取消，先备份到 SoftTrash）。

        协调流程：
        1. SoftTrash 备份 yaml / 标签 / DB（分类额外移走将被删的图像）
        2. TaskModel 处理标签文件 / 目录
        3. 批量更新数据库 classes 字段
        """
        old_names = list(self.class_names)
        img_infos = self._get_train_val_img_infos()
        db_rows = [info.to_dict() for info in img_infos]

        trash = SoftTrash()
        if self._journal is not None:
            self._journal.trash = trash
            self._journal.op = "delete_class"

        yaml_path = PATHES.get_dataset_yaml_path()
        label_files: list[Path] = []
        classify_images: list[tuple[str, Path]] | None = None

        if self.task == "classify":
            cls_str = str(cls)
            classify_images = []
            for info in img_infos:
                if info.classes == cls_str + ",":
                    classify_images.append(
                        (info.filename, self.get_image_full_path(info))
                    )
        else:
            im_files = [
                str(self.get_image_full_path(i)) for i in img_infos
            ]
            label_files = [Path(p) for p in img2label_paths(im_files)]

        await _run_in_thread(
            lambda: trash.stage_class_delete_backup(
                yaml_path=yaml_path,
                class_names_before=old_names,
                db_rows=db_rows,
                label_files=label_files,
                classify_images=classify_images,
            )
        )

        await self._checkpoint()

        # ── 任务特定操作（标签重写 / 目录清理）──
        await _run_in_thread(self._task_model.on_delete_class, cls, img_infos)

        if self.task == "classify":
            self._remap_db_classes_by_names(old_names, list(self.class_names))
            return

        # ── 批量更新数据库 classes（搜索索引 "cls,"）──
        cls_str = str(cls)
        img_dicts = await _run_in_thread(
            self.db.query_images,
            "WHERE classes LIKE ?",
            0,
            1_000_000_000,
            (f"%{cls_str},%",),
        )

        if not img_dicts:
            return

        updates: list[dict] = []
        for d in img_dicts:
            info = ImageInfo.from_dict(d)
            info.classes = info.classes.replace(cls_str + ",", "")
            u = info.to_dict()
            u["old_filename"] = info.filename
            updates.append(u)

        await _run_in_thread(self.db.update_images_batch, updates)

    def rename_class(self, cls: int, cls_name: str) -> None:
        """重命名指定索引的类别。

        detect 等任务 classes 存储索引，重命名只影响名称映射。
        分类任务重命名可能导致字母序变化，需同步重写数据库索引。
        """
        old_names = list(self.class_names)
        self._task_model.on_rename_class(cls, cls_name)
        if self.task == "classify":
            self._remap_db_classes_by_names(old_names, list(self.class_names))

    def reorder_class(self, cls: int, clsed: int) -> None:
        """调整类别排序。"""
        img_infos = self._get_train_val_img_infos()
        self._task_model.on_reorder_class(cls, clsed, img_infos)

    def insert_class(self, index: int, cls_name: str) -> None:
        """在指定位置插入新类别。"""
        img_infos = self._get_train_val_img_infos()
        self._task_model.on_insert_class(index, cls_name, img_infos)

    # ═══════════════════════════════════════════════════════
    # 统计信息
    # ═══════════════════════════════════════════════════════

    def get_class_counts(self) -> dict[str, int]:
        """统计各类别的图像数量。

        遍历数据库中的所有图像信息，解析 classes 字段（存储索引）。
        索引映射为名称，非数字值（如 "not_train"）归类到 "not_train" 组。

        Returns:
            {类别名: 图像数量} 映射，包含 "not_train" 类别。
        """
        counts: dict[str, int] = {}
        names = self.class_names
        for info in self.img_infos():
            cats = info.classes if info.classes else "not_train"
            for c in (cats.split(",") if cats else ["not_train"]):
                c = c.strip()
                if not c:
                    continue
                if c.isdigit():
                    idx = int(c)
                    name = names[idx] if idx < len(names) else c
                else:
                    name = "not_train"  # 旧数据或特殊值
                counts[name] = counts.get(name, 0) + 1
        return counts

    def get_train_val_counts(self) -> dict[str, int]:
        """统计各数据划分的图像数量。

        Returns:
            {"train": N, "val": N, "not_train": N} 映射。
        """
        counts = {"train": 0, "val": 0, "not_train": 0}
        for info in self.img_infos():
            tv = info.train_val if info.train_val else "not_train"
            if tv == "no_label":  # 处理未迁移的旧数据
                tv = "not_train"
            counts[tv] = counts.get(tv, 0) + 1
        return counts

    def update_image_metrics(self, metrics: dict[str, dict[str, int]]) -> set[str]:
        """批量更新实验库中的 TP/FP/FN 指标，返回被更新的 filename 集合。

        Args:
            metrics: {filename: {tp, fp, fn}} 映射。

        Returns:
            成功更新的文件名集合。
        """
        if not PATHES.experiment_dir:
            LOGGER.warning("更新图像指标失败：未设置实验目录")
            return set()
        # 确保路径与 ATTACH 指向当前实验
        pred_path = PATHES.get_predictions_db_path()
        if self.pred_db.db_path != str(pred_path):
            self.pred_db.set_db_path(pred_path)
            self.db.set_predictions_db_path(pred_path)
        updated = self.pred_db.upsert_metrics(metrics)
        if updated:
            return set(metrics.keys())
        return set()

    def upsert_predictions(self, records: dict[str, dict]) -> set[str]:
        """将预测结果写入当前实验 predictions.db。

        Args:
            records: {filename: {task, yolo_lines, classify, pred_cls}}。

        Returns:
            写入的文件名集合。
        """
        if not records:
            return set()
        if not PATHES.experiment_dir:
            LOGGER.warning("写入预测结果失败：未设置实验目录")
            return set()
        pred_path = PATHES.get_predictions_db_path()
        if self.pred_db.db_path != str(pred_path):
            self.pred_db.set_db_path(pred_path)
            self.db.set_predictions_db_path(pred_path)
        updated = self.pred_db.upsert_predictions(records)
        if updated:
            return set(records.keys())
        return set()

    def query_metric_totals(
        self, conditions: str = "", params: tuple = (),
    ) -> tuple[int, int, int]:
        """查询当前筛选条件下的 TP/FP/FN 总数。

        Args:
            conditions: SQL WHERE 条件字符串（含 "WHERE" 关键字）。
            params: 与 ``conditions`` 中 ``?`` 对应的绑定参数。

        Returns:
            (tp_sum, fp_sum, fn_sum) 三元组。
        """
        return self.db.query_metric_totals(conditions, params)

    def build_filter_query(
        self, session: DatasetFilterSession,
    ) -> tuple[str, tuple]:
        """根据筛选会话构建参数化 WHERE 子句。

        已挂载实验预测库时，图像列加 ``images.`` 前缀，
        ``pred_cls`` / ``tp``/``fp``/``fn`` 使用 ``predictions.`` 前缀。

        Args:
            session: 当前筛选条件。

        Returns:
            ``(where_sql, params)``。无条件时 ``where_sql`` 为空字符串。
        """
        join = self.db.predictions_attached
        img = "images." if join else ""
        pred = "predictions." if join else ""

        conditions: list[str] = []
        params: list = []

        id_text = session.selected_id
        if id_text and id_text.isnumeric():
            conditions.append(f"{img}id = ?")
            params.append(int(id_text))

        added_day = session.selected_date
        if added_day and added_day != "all":
            conditions.append(
                f"date(datetime({img}added_date, 'unixepoch', 'localtime')) = date(?)"
            )
            params.append(added_day)

        ds = session.selected_dataset
        if ds and ds != "all" and ds != "总样本集":
            if ds == "训练集":
                conditions.append(f"{img}train_val = ?")
                params.append("train")
            elif ds == "验证集":
                conditions.append(f"{img}train_val = ?")
                params.append("val")
            elif ds in ("非训练集", "not_train"):
                conditions.append(f"{img}train_val = ?")
                params.append("not_train")
            else:
                conditions.append(f"{img}train_val = ?")
                params.append(ds)

        cls = session.selected_class
        if cls and cls != "all":
            if "," in cls:
                sub = [c.strip() for c in cls.split(",") if c.strip()]
                if sub:
                    conditions.append(
                        "(" + " OR ".join(f"{img}classes LIKE ?" for _ in sub) + ")"
                    )
                    params.extend(f"%{c},%" for c in sub)
            else:
                conditions.append(f"{img}classes LIKE ?")
                params.append(f"%{cls},%")

        metric = session.selected_metric
        if metric and metric != "all":
            if metric == "TP>0":
                conditions.append(f"{pred}tp > 0")
            elif metric == "FP>0":
                conditions.append(f"{pred}fp > 0")
            elif metric == "FN>0":
                conditions.append(f"{pred}fn > 0")

        pred_cls = session.selected_pred_cls
        if pred_cls and pred_cls != "all":
            conditions.append(f"{pred}pred_cls LIKE ?")
            params.append(f"%{pred_cls},%")

        # 有种类（去掉逗号后非空，且不是旧数据占位 not_train）视为已标注
        annotated = session.selected_annotated
        if annotated in ("annotated", "unannotated"):
            has_class = (
                f"TRIM(REPLACE(IFNULL({img}classes, ''), ',', '')) "
                "NOT IN ('', 'not_train')"
            )
            if annotated == "annotated":
                conditions.append(has_class)
            else:
                conditions.append(f"NOT ({has_class})")

        tag = session.selected_tags
        if tag:
            conditions.append(f"{img}tags LIKE ?")
            params.append(f"%{tag}%")

        search = session.search_text
        if search:
            conditions.append(f"{img}filename LIKE ?")
            params.append(f"%{search}%")

        if not conditions:
            return "", ()
        return "WHERE " + " AND ".join(conditions), tuple(params)
