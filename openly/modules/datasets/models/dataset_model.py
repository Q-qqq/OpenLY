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
import asyncio
import glob as glob_module
import os
import threading
import time
from pathlib import Path

# ── 第三方库 ────────────────────────────────────────────
from PIL import Image

# ── Ultralytics 工具 ────────────────────────────────────
from openly.modules.training.models.yolo.ultralytics.utils import NUM_THREADS
from openly.share import IMG_FORMATS, LOGGER, _run_in_thread

# ── 本地模块 ────────────────────────────────────────────
from openly.modules.datasets.models.image_db import ImageDatabase
from openly.share.file_io import write_yaml
from openly.share.Pathes import PATHES
from openly.modules.datasets.contracts.ConfusionMatrix import ConfusionMatrix
from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.task_models import (
    TASK_MODEL_MAP, BaseTaskModel, DetectTaskModel,
)
from openly.share.datamodel.AnnotationInstances import AnnotationInstances


class DatasetModel:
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
        self._confusion_matrix: ConfusionMatrix | None = None  # 混淆矩阵，由 on_experiment_loaded 初始化

        # ── 任务状态 ──
        self.task: str = ""                        # 当前任务类型字符串
        self._task_model: BaseTaskModel | None = None  # 任务策略实例

        # ── 数据集状态 ──
        self.lock = threading.Lock()  # 线程安全锁

    def on_experiment_loaded(self) -> None:
        """初始化混淆矩阵。

        从 ``PATHES.get_confusion_matrix_imfiles_path()`` 加载混淆矩阵。
        实验路径由 ``PATHES.set_experiment_dir()`` 在源头配置。
        """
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
            task_cls = TASK_MODEL_MAP.get(task, DetectTaskModel)
            self._task_model = task_cls(str(PATHES.project_dir))
            self.db.set_db_path(str(PATHES.get_database_path()))
            # 分类任务：names 必须与 ultralytics 字母序索引对齐
            self._sync_classify_class_order()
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

        使用 PIL ``Image.open()`` 仅解析文件头部，
        比 ``cv2.imread`` 更高效。

        Args:
            file_path: 图像文件路径。

        Returns:
            (width, height) 元组。
        """
        with Image.open(file_path) as img:
            return img.size  # (width, height)

    # ═══════════════════════════════════════════════════════
    # 图像 I/O
    # ═══════════════════════════════════════════════════════

    # ── 数据库查询委托（供 ViewModel 使用）────────────

    def query_images(
        self, conditions: str = "", start_row: int = 0, load_count: int = 1_000_000_000
    ) -> list[dict]:
        """查询图像记录，返回原始字典列表。

        对 ``self.db.query_images()`` 的薄封装，供 ViewModel 筛选逻辑使用。

        Args:
            conditions: SQL WHERE 条件字符串（含 "WHERE" 关键字）。
            start_row: 分页起始行。
            load_count: 最大返回行数。
        """
        return self.db.query_images(conditions, start_row, load_count)

    def query_count(self, conditions: str = "") -> int:
        """查询符合条件的图像记录总数。

        对 ``self.db.query_count()`` 的薄封装，供 ViewModel 筛选逻辑使用。

        Args:
            conditions: SQL WHERE 条件字符串（含 "WHERE" 关键字）。
        """
        return self.db.query_count(conditions)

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
        old = self.db.query_images(f"WHERE filename='{filename}'")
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

    def _batch_check_existing(self, im_files: list[str]) -> set[str]:
        """批量查询数据库中已存在的文件名集合。

        使用 SQL IN 子句一次性查询，避免 N 次独立查询。

        Args:
            im_files: 图像文件路径列表。

        Returns:
            已存在于数据库中的文件名字集合。
        """
        filenames = [Path(f).name for f in im_files]
        # 分批查询：单次 IN 子句不宜过长
        existing: set[str] = set()
        batch_size = 500
        for i in range(0, len(filenames), batch_size):
            batch = filenames[i:i + batch_size]
            placeholders = "','".join(batch)
            rows = self.db.query_images(f"WHERE filename IN ('{placeholders}')")
            existing.update(r["filename"] for r in rows)
        return existing

    async def add_image(
        self, im_files: list[str], train_val: str = "not_train",
        category: str = "",
    ) -> None:
        """异步批量添加已验证的图像。

        分两阶段并行执行：
        1. 读尺寸 + 构造 ImageInfo + 文件复制
        2. 批量 DB 写入（单连接 + 单事务）

        Args:
            im_files: 已验证的图像文件路径列表。
            train_val: 目标数据划分（"train" | "val" | "not_train"）。
            category: 类别名称（分类任务由用户指定）。
        """
        if not im_files:
            return

        sem = asyncio.Semaphore(NUM_THREADS)
        cats = category

        async def _add_one(f: str) -> dict:
            async with sem:
                cats_final = cats
                # 1. 读尺寸 + 复制到目标目录（YOLO 任务同步复制标签文件）
                w, h = await _run_in_thread(self._get_image_size_pil, f)
                new_path = await _run_in_thread(
                    self._task_model.add_image, f, train_val, cats_final)

                # 2. 尝试从已有标签文件获取正确的 classes
                #    YOLO 任务：add_image 已同步复制标签，get_classes 可解析
                #    分类任务：通过 temp_info.classes 传递名称 → 转换为索引
                filename = Path(new_path).name
                temp_info = ImageInfo(filename=filename, train_val=train_val,
                                      classes=cats_final)
                try:
                    label_cats = await _run_in_thread(
                        self._task_model.get_classes, temp_info)
                    if label_cats:
                        cats_final = label_cats
                except Exception:
                    pass  # 标签文件不存在或解析失败，使用默认 cats_final

                # 3. 构建数据库记录
                return ImageInfo(
                    filename=filename,
                    width=w, height=h,
                    last_modified=os.path.getmtime(new_path),
                    classes=cats_final,
                    train_val=train_val,
                    added_date=time.time(),
                ).to_dict()

        img_dicts = await asyncio.gather(*[_add_one(f) for f in im_files])
        await _run_in_thread(self.db.add_images_batch, img_dicts)

    async def change_image(
        self, img_infos: list[ImageInfo], train_val: str
    ) -> list[str]:
        """异步批量移动图像。

        分两阶段并行：
        1. 并行文件移动（asyncio.gather + Semaphore 限流）
        2. 批量 DB 更新（单连接 + 单事务）
        """
        # 过滤掉 train_val 已为目标值的图像
        filtered = [i for i in img_infos if i.train_val != train_val]
        if not filtered:
            return []

        sem = asyncio.Semaphore(NUM_THREADS)

        # ── Phase 1: 并行文件移动 ──
        async def _move(info: ImageInfo) -> str:
            async with sem:
                return await _run_in_thread(
                    self._task_model.change_image, info, train_val)

        new_paths = await asyncio.gather(*[_move(info) for info in filtered])

        # ── Phase 2: 批量 DB 更新（单事务，消除 N 次 connect/commit）──
        for info in filtered:
            info.train_val = train_val

        updates: list[dict] = []
        for info in filtered:
            d = info.to_dict()
            d["old_filename"] = info.filename
            updates.append(d)

        await _run_in_thread(self.db.update_images_batch, updates)

        return [str(self.get_image_full_path(i)) for i in filtered]

    async def delete_image(self, filenames: list[str]) -> None:
        """异步批量删除图像。

        分三阶段并行：
        1. 批量查询 ImageInfo（单次 IN 查询，消除 N 次独立查询）
        2. 并行文件删除（asyncio.gather + Semaphore 限流）
        3. 批量 DB 删除（单连接 + 单事务）
        """
        if not filenames:
            return

        # ── Phase 0: 批量查询（单次 DB 调用，替代 N 次独立查询）──
        rows = await _run_in_thread(self.db.query_images_by_filenames, filenames)
        infos = [ImageInfo.from_dict(r) for r in rows]

        if not infos:
            return

        sem = asyncio.Semaphore(NUM_THREADS)

        # ── Phase 1: 并行文件删除 ──
        async def _del(info: ImageInfo) -> None:
            async with sem:
                return await _run_in_thread(self._delete_one_image, info)

        await asyncio.gather(*[_del(info) for info in infos])

        # ── Phase 2: 批量 DB 删除（单事务，消除 N 次 connect/commit）──
        await _run_in_thread(
            self.db.delete_images_batch, [info.filename for info in infos])

    def _delete_one_image(self, info: ImageInfo) -> None:
        """在线程池中执行：删除图像及标签文件。委托给 ``_task_model``。"""
        self._task_model.delete_image(info)

    # ═══════════════════════════════════════════════════════
    # 标签读取与解析（委托给 TaskModel）
    # ═══════════════════════════════════════════════════════

    def getLabel(self, info: ImageInfo) -> tuple[AnnotationInstances, AnnotationInstances | None]:
        """获取单张图像的完整标签数据。委托给 ``_task_model``。

        这是标注画布加载图像时的**主要入口**。

        Args:
            info: 图像元数据（包含 filename、width、height、classes、train_val）。
        """
        # ── 真实标签 ──
        true_label = self._task_model.get_true_label(info)
        true_label.ori_shape = (info.height, info.width)
        true_label.class_names = self.class_names
        # ── 预测标签 ──
        pred_label = None
        if PATHES.experiment_dir:
            pred_label = self._task_model.get_pred_label(
                info, str(PATHES.get_predict_labels_dir()),
            )
            if pred_label is not None:
                pred_label.ori_shape = (info.height, info.width)
                pred_label.class_names = self.class_names

        return true_label, pred_label

    # ═══════════════════════════════════════════════════════
    # 标签保存
    # ═══════════════════════════════════════════════════════

    async def Save_label(self, instances: AnnotationInstances) -> str:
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

    def setTags(self, img_infos: list[ImageInfo]) -> None:
        """设置图像的标签（tag）并批量更新数据库。

        如果某个标签不再被任何图像使用，自动从数据集标签列表中移除。

        Args:
            img_infos: 待更新标签的图像信息列表。
        """
        if not img_infos:
            return

        modified: list[str] = []  # 记录本轮修改涉及的标签
        updates: list[dict] = []
        for info in img_infos:
            tag = info.tags
            if tag not in modified:
                modified.append(tag)
            updates.append({"old_filename": info.filename, "tags": tag})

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

    def addClass(self, cls_name: str) -> None:
        """添加新类别。委托给 ``_task_model.on_add_class()``。"""
        old_names = list(self.class_names)
        self._task_model.on_add_class(cls_name)
        if self.task == "classify":
            self._remap_db_classes_by_names(old_names, list(self.class_names))

    async def deleteClass(self, cls: int) -> None:
        """异步删除指定索引的类别。

        协调流程：
        1. TaskModel 处理标签文件 / 目录（传入 im_files）
        2. 批量更新数据库 classes 字段（单事务，按索引匹配）
        """
        old_names = list(self.class_names)
        # ── 任务特定操作（标签重写 / 目录清理）──
        img_infos = self._get_train_val_img_infos()
        await _run_in_thread(self._task_model.on_delete_class, cls, img_infos)

        if self.task == "classify":
            self._remap_db_classes_by_names(old_names, list(self.class_names))
            return

        # ── 批量更新数据库 classes（搜索索引 "cls,"）──
        cls_str = str(cls)
        img_dicts = await _run_in_thread(
            self.db.query_images, f"WHERE classes LIKE '%{cls_str},%'")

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

    def renameClass(self, cls: int, cls_name: str) -> None:
        """重命名指定索引的类别。

        detect 等任务 classes 存储索引，重命名只影响名称映射。
        分类任务重命名可能导致字母序变化，需同步重写数据库索引。
        """
        old_names = list(self.class_names)
        self._task_model.on_rename_class(cls, cls_name)
        if self.task == "classify":
            self._remap_db_classes_by_names(old_names, list(self.class_names))

    def changeClass(self, cls: int, clsed: int) -> None:
        """调整类别排序。"""
        img_infos = self._get_train_val_img_infos()
        self._task_model.on_reorder_class(cls, clsed, img_infos)

    def insertClass(self, index: int, cls_name: str) -> None:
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
        """批量更新图像的 TP/FP/FN 指标，返回被更新的 filename 集合。

        Args:
            metrics: {filename: {tp, fp, fn}} 映射。

        Returns:
            成功更新的文件名集合。
        """
        updated = self.db.update_image_metrics_batch(metrics)
        if updated:
            return set(metrics.keys())
        return set()

    def update_image_pred_cls(self, pred_cls_map: dict[str, dict]) -> set[str]:
        """批量更新图像的 pred_cls 字段，返回被更新的 filename 集合。

        Args:
            pred_cls_map: {filename: {pred_cls}} 映射。

        Returns:
            成功更新的文件名集合。
        """
        updated = self.db.update_image_pred_cls_batch(pred_cls_map)
        if updated:
            return set(pred_cls_map.keys())
        return set()

    def query_metric_totals(self, conditions: str = "") -> tuple[int, int, int]:
        """查询当前筛选条件下的 TP/FP/FN 总数。

        Args:
            conditions: SQL WHERE 条件字符串（含 "WHERE" 关键字）。

        Returns:
            (tp_sum, fp_sum, fn_sum) 三元组。
        """
        return self.db.query_metric_totals(conditions)
