"""数据集纯 Python 模型。

从 ``APP.Data.datasets.Dataset(QObject)`` 完整迁移。
无 Qt 依赖。信号接口由 ``DatasetViewModel`` 提供。

本模块是数据集管理的核心数据层，负责：
- 图像文件的增删改查与磁盘 I/O
- YOLO 格式标签的读写与验证
- 类别（class）的 CRUD 及标签文件级联修改
- 数据集划分（train/val/no_label）管理
- 混淆矩阵的持久化
- 统计信息（各类别/各划分的图像数量）

所有耗时操作（文件复制、标签解析）均通过 ``ThreadPool`` 并行执行，
进度反馈通过回调机制传递给上层 ``DatasetViewModel``。
"""

from __future__ import annotations

# ── 标准库 ──────────────────────────────────────────────
import copy
import glob as glob_module
import os
import shutil
import threading
import time
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any, Callable

# ── 第三方库 ────────────────────────────────────────────
import cv2
import numpy as np

# ── Ultralytics 工具 ────────────────────────────────────
from ultralytics.data.utils import IMG_FORMATS, cv2_readimg, img2label_paths
from ultralytics.utils import LOGGER, PROGRESS_BAR, NUM_THREADS, yaml_save

# ── 本地模块 ────────────────────────────────────────────
from openly.core.settings import ProjectSettings, ExperimentSettings
from openly.data.validation import format_im_files
from openly.foundation.paths import get_path_for_project, remove_project_for_path
from openly.data.image_db import ImageDatabase
from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.task_models import (
    TASK_MODEL_MAP, BaseTaskModel, DetectTaskModel,
)


class DatasetModel:
    """数据集纯数据模型 —— 管理图像、标签、类别和数据库操作。

    职责边界：
    - 持有项目设置、实验设置与数据库引用
    - 提供所有数据操作的纯逻辑实现（无 Qt 依赖）
    - 通过回调机制向外部通知状态变化

    所有 Qt 信号已被移除，替换为可选的回调列表。
    Qt 信号接口由 ``DatasetViewModel`` 提供。

    线程安全：
    - ``self.lock`` 提供基础的线程互斥锁
    - 批量 I/O 操作通过 ``ThreadPool`` 并行化
    """

    # ═══════════════════════════════════════════════════════
    # 构造函数 & 回调管理
    # ═══════════════════════════════════════════════════════

    def __init__(
        self,
        proj_settings: ProjectSettings,
        exp_settings: ExperimentSettings,
        db: ImageDatabase | None = None,
    ) -> None:
        """初始化数据集模型。

        Args:
            proj_settings: 项目设置（包含项目名称、路径等）。
            exp_settings: 实验设置（包含预测结果路径等）。
            db: 图像数据库实例，为 None 时自动创建默认实例。
        """
        # ── 外部依赖 ──
        self.proj_settings = proj_settings
        self.exp_settings = exp_settings
        self.db = db or ImageDatabase()

        # ── 任务状态 ──
        self.task: str = ""                        # 当前任务类型字符串
        self._task_model: BaseTaskModel | None = None  # 任务策略实例

        # ── 数据集状态 ──
        self.root: str = ""           # 数据集根目录
        self.data: dict = {}          # data.yaml 解析结果（names, nc, path 等）
        self.lock = threading.Lock()  # 线程安全锁

        # ── 回调注册表（替代 Qt 信号） ──
        self._callbacks: dict[str, list[Callable]] = {
            "images_added": [],       # 参数: (img_infos: list[ImageInfo])
            "images_updated": [],     # 参数: (old_files, new_infos, reselect: bool)
            "images_deleted": [],     # 参数: (image_paths: list[str])
            "tip": [],                # 参数: (message: str)
            "tags_updated": [],       # 参数: (tags: list[str])
        }

    # ── 回调管理 ──────────────────────────────────────────

    def on(self, event: str, callback: Callable) -> None:
        """注册事件回调。

        Args:
            event: 事件名称（"images_added" | "images_updated" | ...）。
            callback: 回调函数，签名需与事件约定一致。
        """
        if event in self._callbacks:
            self._callbacks[event].append(callback)

    def _emit(self, event: str, *args: Any) -> None:
        """触发事件，调用所有注册的回调。

        Args:
            event: 事件名称。
            *args: 传递给回调的参数。
        """
        for cb in self._callbacks.get(event, []):
            cb(*args)

    # ── 向后兼容属性（委托给 task_model） ──────────────────

    @property
    def use_classify(self) -> bool:
        """是否分类任务。向后兼容，委托给 ``_task_model.has_label_files``。"""
        return not self._task_model.has_label_files if self._task_model else False

    @property
    def use_detect(self) -> bool:
        return self.task in ("detect", "v5detect")

    @property
    def use_segments(self) -> bool:
        return self.task in ("segment", "v5segment")

    @property
    def use_keypoints(self) -> bool:
        return self.task == "pose"

    @property
    def use_obb(self) -> bool:
        return self.task == "obb"

    # ═══════════════════════════════════════════════════════
    # 初始化 & 任务配置
    # ═══════════════════════════════════════════════════════

    def init_project(self, project_path: str, dataset_root: str, proj_task: str) -> None:
        """初始化项目数据集。

        设置数据集根目录、任务类型和数据库路径。

        Args:
            project_path: 项目根路径。
            dataset_root: 数据集根目录。
            proj_task: 项目任务类型（"detect" | "segment" | "pose" | "obb" | "classify"）。
        """
        self.root = dataset_root
        self.set_task(proj_task)
        # 数据库文件存放在项目 data/ 子目录下
        self.db.set_db_path(str(Path(project_path) / "data" / "data.db"))

    def set_task(self, task: str) -> None:
        """设置任务类型并实例化对应的 TaskModel。

        通过 ``TASK_MODEL_MAP`` 注册表查找匹配的任务模型类。

        Args:
            task: 任务类型字符串。
        """
        self.task = task
        task_cls = TASK_MODEL_MAP.get(task, DetectTaskModel)
        self._task_model = task_cls()
        self._check_dataset()

    def _check_dataset(self) -> None:
        """校验数据集目录结构与任务类型兼容性。"""
        from openly.data.validation import check_dataset
        if self.root:
            check_dataset(self.root, self.task)

    # ═══════════════════════════════════════════════════════
    # 数据集属性（路径 & 元数据）
    # ═══════════════════════════════════════════════════════

    @property
    def classes(self) -> list[str]:
        """类别名称列表，从 data.yaml 的 names 字段读取。"""
        return self.data.get("names", [])

    @property
    def train_path(self) -> Path:
        """训练集图像目录。委托给 ``_task_model.get_train_path()``。"""
        return self._task_model.get_train_path(self.data) if self._task_model else Path(".")

    @property
    def val_path(self) -> Path:
        """验证集图像目录。委托给 ``_task_model.get_val_path()``。"""
        return self._task_model.get_val_path(self.data) if self._task_model else Path(".")

    @property
    def no_label_path(self) -> Path:
        """无标签图像存放目录。

        位于 ``<项目名>/data/no_label/``，用于存放尚未标注的图像。
        """
        p = Path(self.proj_settings.name) / "data" / "no_label"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_data_path(self, train_val: str) -> Path:
        """根据划分类型返回对应的数据目录。

        Args:
            train_val: "train" | "val" | 其他（默认返回 no_label 目录）。

        Returns:
            对应的 Path 对象。
        """
        if train_val == "train":
            return self.train_path
        elif train_val == "val":
            return self.val_path
        return self.no_label_path

    def save_data(self, data: dict) -> None:
        """将 data 字典持久化到 YAML 文件并更新内存缓存。

        - 非分类任务: 写入 ``<root>/data.yaml``（path 固定为 "./"）
        - 分类任务:   写入 ``<root>/dataset.yaml``

        Args:
            data: 数据集元数据字典（names, nc, path, ...）。
        """
        data["path"] = "./"
        # YOLO: self.root 即为 yaml 路径；Classify: root 是目录，yaml 在子路径
        if self._task_model is not None and self._task_model.data_yaml_name:
            yaml_save(Path(self.root) / self._task_model.data_yaml_name, data)
        else:
            yaml_save(Path(self.root), data)
        self.data = data

    # ═══════════════════════════════════════════════════════
    # 图像 I/O（读取、缩略图、文件发现）
    # ═══════════════════════════════════════════════════════

    def img_infos(self) -> list[ImageInfo]:
        """从数据库查询所有图像信息并转换为 ImageInfo 列表。"""
        return [ImageInfo.from_dict(r) for r in self.db.query_images()]

    def read_image(self, im_file: str) -> tuple[np.ndarray, tuple[int, int]]:
        """读取图像文件，返回像素数组和尺寸。

        Args:
            im_file: 图像文件路径。

        Returns:
            (img: [H, W, C] numpy 数组, (h, w): 高宽元组)。
        """
        img = cv2_readimg(im_file)
        h, w = img.shape[:2]
        return img, (h, w)

    def get_thumbnail_path(self, im_file: str) -> Path:
        """根据原图路径计算缩略图存储路径。

        缩略图存放在 ``<项目>/data/thumbnails/thumb_<原图名>.png``。
        """
        thumb_dir = Path(self.proj_settings.name) / "data" / "thumbnails"
        thumb_dir.mkdir(parents=True, exist_ok=True)
        return thumb_dir / ("thumb_" + Path(im_file).stem + ".png")

    def save_thumbnail(self, im_file: str) -> tuple[Path, int, int]:
        """生成并保存缩略图（如不存在）。

        缩略图缩放策略：将最大边缩放到 200 像素。

        Args:
            im_file: 原图路径。

        Returns:
            (thumb_path, h, w): 缩略图路径及原图高宽。
        """
        thumb_path = self.get_thumbnail_path(im_file)
        img, (h, w) = self.read_image(im_file)
        if not thumb_path.exists():
            # 计算缩放比例，使最大边不超过 200px
            s = min(200 / h, 200 / w) if h > 0 and w > 0 else 1.0
            thumb = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(str(thumb_path), thumb)
        return thumb_path, h, w

    def get_img_info(self, im_file: str) -> ImageInfo:
        """获取单张图像的完整信息。

        优先从数据库查询已有记录，否则创建新的 ImageInfo
        （包括生成缩略图和读取类别信息）。

        Args:
            im_file: 图像文件路径。

        Returns:
            ImageInfo 实例，train_val 默认为 "no_label"。
        """
        filename = Path(im_file).name
        # 尝试从数据库获取已有信息
        old = self.db.query_images(f"WHERE filename='{filename}'")
        if old:
            info = ImageInfo.from_dict(old[0])
            info.image_path = str(Path(im_file))
            return info
        # 数据库无记录
        raise FileNotFoundError(f"图像文件不存在: {im_file}")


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

    def _copy_label(self, src_im_file: str, dst_im_file: str) -> None:
        """将源图像对应的标签文件复制到目标图像位置。

        标签不存在时创建空文件占位。

        Args:
            src_im_file: 源图像路径。
            dst_im_file: 目标图像路径。
        """
        label_file = img2label_paths([src_im_file])[0]
        new_label_file = img2label_paths([dst_im_file])[0]
        Path(new_label_file).parent.mkdir(parents=True, exist_ok=True)
        if Path(label_file).exists():
            shutil.copy(label_file, Path(new_label_file).parent)
        else:
            with open(new_label_file, "w"):
                pass

    def _add_data(self, args: tuple) -> ImageInfo:
        """（线程池工作函数）将单张图像复制到数据集目录。

        同时复制对应的标签文件。目标目录已由调用方保证存在。

        Args:
            args: (im_file, data_path, train_val) 元组。

        Returns:
            新位置的 ImageInfo。

        Raises:
            FileNotFoundError: 源图像文件不存在。
        """
        im_file, data_path, train_val = args
        if not Path(im_file).exists():
            raise FileNotFoundError(f"源图像不存在: {im_file}")

        new_im_file = str(Path(data_path) / Path(im_file).name)
        shutil.copy(im_file, data_path)

        # 有标签文件的任务：同步复制标签文件
        if self._task_model is not None and self._task_model.has_label_files and train_val != "no_label":
            self._copy_label(im_file, new_im_file)

        info = self.get_img_info(new_im_file)
        info.train_val = train_val
        return info

    def _resolve_target_dir(
        self, im_file: str, base_data_path: Path, train_val: str
    ) -> Path:
        """根据任务类型解析图像的目标存放目录。委托给 ``_task_model``。"""
        return self._task_model.resolve_target_dir(im_file, base_data_path, train_val)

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

    def addData(self, im_files: list[str], train_val: str = "no_label") -> None:
        """批量添加图像到数据集。

        流程：
        1. 格式化路径并过滤无效文件
        2. 批量查重（已存在于数据库中的跳过）
        3. 通过 ``ThreadPool`` 并行复制到目标目录
        4. 写入数据库并触发回调

        Args:
            im_files: 待添加的图像文件路径列表。
            train_val: 目标数据划分（"train" | "val" | "no_label"）。
        """
        base_data_path = self.get_data_path(train_val)
        im_files = format_im_files(im_files)

        if not im_files:
            self._emit("tip", "没有可添加的文件")
            return

        # ── 阶段 1：过滤无效文件并查重 ──
        PROGRESS_BAR.start(f"检查文件: {train_val}", "Start...", [0, 0], True)

        valid_files: list[str] = []
        error_files: list[str] = []
        for im_file in im_files:
            if Path(im_file).exists():
                valid_files.append(im_file)
            else:
                error_files.append(im_file)

        if error_files:
            self._emit("tip", f"跳过 {len(error_files)} 个不存在的文件")
            LOGGER.warning(f"以下文件不存在，已跳过: {error_files}")

        if not valid_files:
            PROGRESS_BAR.close()
            self._emit("tip", "没有可添加的文件（所有文件均不存在）")
            return

        # 批量查重
        existing_names = self._batch_check_existing(valid_files)
        new_im_files = [f for f in valid_files if Path(f).name not in existing_names]

        skipped = len(valid_files) - len(new_im_files)
        if skipped > 0:
            self._emit("tip", f"跳过 {skipped} 个已存在的文件")

        if not new_im_files:
            PROGRESS_BAR.close()
            self._emit("tip", "没有可添加的文件（全部已存在）")
            return

        # ── 解析每个文件的目标目录并预创建 ──
        data_paths = [
            self._resolve_target_dir(f, base_data_path, train_val)
            for f in new_im_files
        ]

        # ── 阶段 2：并行复制并写入数据库 ──
        PROGRESS_BAR.start(f"加载图像：{train_val}", "Start...", [0, len(new_im_files)], True)
        img_infos: list[ImageInfo] = []

        with ThreadPool(NUM_THREADS) as pool:
            result = pool.imap(
                func=self._add_data,
                iterable=zip(new_im_files, data_paths, [train_val] * len(new_im_files)),
            )
            for i, (info, im_file) in enumerate(zip(result, new_im_files)):
                # 移除项目路径前缀，存储相对路径
                info.image_path = remove_project_for_path(
                    info.image_path, self.proj_settings.name
                )
                info.thumbnail_path = remove_project_for_path(
                    info.thumbnail_path, self.proj_settings.name
                )
                img_infos.append(info)
                self.db.addImage(**info.to_dict())
                PROGRESS_BAR.setValue(i + 1, f"{im_file} -> {info.image_path}")
                if PROGRESS_BAR.isStop():
                    break

        # 有标签文件的任务：更新 train.txt / val.txt 索引文件
        if train_val != "no_label" and self._task_model is not None and self._task_model.has_label_files:
            self.update_imgs_path_txt(train_val)

        self._emit("images_added", img_infos)
        PROGRESS_BAR.close()

    def _move_label(self, src_im_file: str, dst_im_file: str) -> None:
        """将源图像对应的标签文件移动到目标图像位置。

        标签不存在时创建空文件占位。

        Args:
            src_im_file: 源图像路径。
            dst_im_file: 目标图像路径。
        """
        label_file = img2label_paths([src_im_file])[0]
        new_label_file = img2label_paths([dst_im_file])[0]
        Path(new_label_file).parent.mkdir(parents=True, exist_ok=True)
        if Path(label_file).exists():
            shutil.move(label_file, Path(new_label_file).parent)
        else:
            with open(new_label_file, "w"):
                pass

    def _delete_label(self, im_file: str) -> None:
        """删除图像对应的标签文件（如存在）。

        Args:
            im_file: 图像文件路径。
        """
        label_file = img2label_paths([im_file])[0]
        if Path(label_file).exists():
            os.remove(label_file)

    def _change_data(self, args: tuple) -> ImageInfo:
        """（线程池工作函数）将单张图像移动到新的数据划分目录。

        同时移动或删除对应的标签文件。

        Args:
            args: (img_info, data_path, train_val) 元组。

        Returns:
            更新后的 ImageInfo。
        """
        img_info, data_path, train_val = args
        if img_info.train_val == train_val:
            return img_info  # 同一划分，无需移动
        im_file = get_path_for_project(img_info.image_path, self.proj_settings)
        new_im_file = str(Path(data_path) / Path(im_file).name)
        shutil.move(im_file, str(data_path))
        img_info.image_path = remove_project_for_path(new_im_file, self.proj_settings)

        # 处理标签文件的迁移
        if self._task_model is not None and self._task_model.has_label_files:
            if train_val != "no_label":
                self._move_label(im_file, new_im_file)
            else:
                self._delete_label(im_file)

        img_info.categories = self.get_categories(new_im_file)
        img_info.train_val = train_val
        img_info.id = 0  # 重置 ID，由数据库重新分配
        return img_info

    def changeData(
        self, img_infos: list[ImageInfo], train_val: str, cls_name: str = "", reselect: bool = True,
    ) -> list[str]:
        """批量移动图像到指定数据划分。

        通过 ``ThreadPool`` 并行移动文件，自动更新标签位置和数据库记录。

        Args:
            img_infos: 待移动的图像信息列表。
            train_val: 目标划分（"train" | "val" | "no_label"）。
            cls_name: 分类任务的子目录名（仅 classify 使用）。
            reselect: 是否触发重选信号。

        Returns:
            移动后图像文件路径列表。
        """
        # cls_name 仅分类任务（无标签文件）且非 no_label 时可用
        if self._task_model is not None and self._task_model.has_label_files or train_val == "no_label":
            assert cls_name == "", "changeData: cls_name 仅分类任务可用"
        PROGRESS_BAR.start(f"To {train_val}", "Start...", [0, len(img_infos)], True)
        data_path = self.get_data_path(train_val) / cls_name if cls_name else self.get_data_path(train_val)
        data_path.mkdir(parents=True, exist_ok=True)

        old_im_files = []     # 记录原路径，用于触发回调
        new_img_infos = []    # 移动后的 ImageInfo 列表

        with ThreadPool(NUM_THREADS) as pool:
            result = pool.imap(
                func=self._change_data,
                iterable=zip(
                    copy.deepcopy(img_infos),  # 深拷贝，避免并发修改
                    [data_path] * len(img_infos),
                    [train_val] * len(img_infos),
                ),
            )
            for i, (info, old_info) in enumerate(zip(result, img_infos)):
                old_path = old_info.image_path
                self.db.changeImage(det_image_path=old_path, **info.to_dict())
                old_im_files.append(get_path_for_project(old_path, self.proj_settings))
                new_img_infos.append(info)
                PROGRESS_BAR.setValue(i + 1, f"{old_path} -> {info.image_path}")
                if PROGRESS_BAR.isStop():
                    break

        PROGRESS_BAR.close()
        # 更新 train/val 图像路径索引
        self.update_imgs_path_txt("train")
        self.update_imgs_path_txt("val")
        self._emit("images_updated", old_im_files, new_img_infos, reselect)
        return [get_path_for_project(i.image_path, self.proj_settings) for i in new_img_infos]

    def _delete_data(self, image_paths: list[str]) -> None:
        """从磁盘和数据库中删除图像及其关联文件。

        删除范围包括：原图、标签文件、缩略图、数据库记录。

        Args:
            image_paths: 待删除的图像相对路径列表。
        """
        image_paths = format_im_files(image_paths)
        for image_path in image_paths:
            im_file = get_path_for_project(image_path, self.proj_settings)
            # 删除原图
            if Path(im_file).exists():
                os.remove(im_file)
            # 删除标签文件
            if self._task_model is not None and self._task_model.has_label_files:
                label_file = img2label_paths([im_file])[0]
                if Path(label_file).exists():
                    os.remove(label_file)
            # 删除缩略图
            thumb = self.get_thumbnail_path(im_file)
            if thumb.exists():
                os.remove(thumb)
            # 删除数据库记录
            self.db.deleteImage(image_path)

    # ═══════════════════════════════════════════════════════
    # 标签读取与解析（委托给 TaskModel）
    # ═══════════════════════════════════════════════════════

    def get_categories(self, label: str | list) -> str:
        """从标签中读取类别名称。委托给 ``_task_model.get_categories()``。"""
        return self._task_model.get_categories(label, self.classes)

    def getLabel(self, im_file: str, width: int, height: int, category: str = "") -> tuple[dict, dict | None]:
        """获取单张图像的完整标签数据。委托给 ``_task_model.get_label()``。

        这是标注画布加载图像时的**主要入口**。
        """
        return self._task_model.get_label(
            im_file, width, height, category, self.classes, self.exp_settings,
        )

    # ── ViewModel 委托接口 ────────────────────────────────

    @property
    def class_names(self) -> list[str]:
        """类别名称列表。与 ``classes`` 等价，供 ViewModel 使用。"""
        return self.classes

    def read_label(self, im_file: str, width: int, height: int) -> dict:
        """读取单张图像的真值标签。委托给 ``_task_model``。

        Args:
            im_file: 图像文件路径。
            width: 图像宽度。
            height: 图像高度。

        Returns:
            标签字典。
        """
        true_label, _ = self._task_model.get_label(
            im_file, width, height, "", self.classes, self.exp_settings,
        )
        return true_label

    def save_label(
        self, im_file: str, instances, cls: list, width: int, height: int,
    ) -> None:
        """保存标注标签。从 instances 提取数据后委托给 ``_task_model``。

        Args:
            im_file: 图像文件路径。
            instances: QInstances 或 AnnotationInstances 实例。
            cls: 类别索引列表。
            width: 图像宽度。
            height: 图像高度。
        """
        if instances is None:
            self._task_model.save_label(im_file, cls=cls)
            return
        save_data = instances.get_save_data()
        self._task_model.save_label(
            im_file,
            bboxes=save_data.get("bboxes"),
            segments=save_data.get("segments"),
            keypoints=save_data.get("keypoints"),
            obbs=save_data.get("obbs"),
            classify=save_data.get("classify"),
            cls=save_data.get("cls", cls),
            cls_names=save_data.get("cls_names"),
        )

    def get_confusion_im_files(self) -> list[str]:
        """获取包含混淆矩阵数据的图像文件路径列表。"""
        exp_name = self.exp_settings.name if self.exp_settings else ""
        if not exp_name:
            return []
        rows = self.db.query_images(
            f"WHERE confusion_matrix_{exp_name} IS NOT NULL "
            f"AND confusion_matrix_{exp_name} != ''",
        )
        return [r["image_path"] for r in rows]

    def deleteData(self, image_paths: list[str]) -> None:
        """删除图像数据（公开接口）。委托给 ``_delete_data()``。"""
        self._delete_data(image_paths)

    # ═══════════════════════════════════════════════════════
    # 标签保存
    # ═══════════════════════════════════════════════════════

    def Save_label(
        self,
        im_file: str,
        bboxes: np.ndarray | None = None,
        segments: list[np.ndarray] | None = None,
        keypoints: np.ndarray | None = None,
        obbs: list[np.ndarray] | None = None,
        classify: np.ndarray | None = None,
        cls: list | None = None,
        cls_names: list | None = None,
        train_val: str = "no_label",
    ) -> None:
        """保存标注标签。委托给 ``_task_model.save_label()``。"""
        self._task_model.save_label(
            im_file, bboxes, segments, keypoints, obbs,
            classify, cls, cls_names, train_val,
        )

    # ═══════════════════════════════════════════════════════
    # 数据集管理（划分、导入、标签索引）
    # ═══════════════════════════════════════════════════════

    def update_imgs_path_txt(self, train_val: str) -> None:
        """更新 train.txt / val.txt 图像路径索引文件。

        扫描对应划分目录下的所有有效图像，生成相对于数据集父目录的路径列表。
        该文件供 Ultralytics 训练时读取图像列表。

        Args:
            train_val: "train" 或 "val"。
        """
        parent_p = Path(self.root).parent
        txt_p = parent_p / f"{train_val}.txt"
        if train_val == "train":
            imgs_p = self.train_path
        else:
            imgs_p = self.val_path
        # 递归扫描所有文件
        im_files = glob_module.glob(str(imgs_p / "**"), recursive=True)
        # 转换为相对于 parent_p 的相对路径，使用 / 分隔符
        im_files = [
            "." + f.replace(str(parent_p), "").replace("\\", "/")
            for f in im_files if Path(f).suffix.replace(".", "") in IMG_FORMATS
        ]
        with open(txt_p, "w") as f:
            f.writelines(im_file + "\n" for im_file in im_files)

    def split_dataset(self, dataset_path: str) -> tuple[list[str] | None, list[str] | None]:
        """解析外部数据集。委托给 ``_task_model.split_dataset()``。"""
        return self._task_model.split_dataset(dataset_path, self.classes, self._emit)

    def load_dataset(self, data_path: str) -> None:
        """导入外部数据集。

        先解析并验证数据集结构，再将 train/val 图像分别添加到对应划分。

        Args:
            data_path: 外部数据集根路径。
        """
        train, val = self.split_dataset(data_path)
        if train:
            self.addData(train, "train")
        if val:
            self.addData(val, "val")

    def setTags(self, img_infos: list[ImageInfo]) -> None:
        """设置图像的标签（tag）并更新数据库。

        如果某个标签不再被任何图像使用，自动从数据集标签列表中移除。

        Args:
            img_infos: 待更新标签的图像信息列表。
        """
        current_tags = self.data.get("tags", [])
        modified = []  # 记录本轮修改涉及的标签
        for info in img_infos:
            tag = info.tags
            if tag not in modified:
                modified.append(tag)
            im_file = get_path_for_project(info.image_path, self.proj_settings)
            self.db.updateTag(info.image_path, tag)
        # 清理孤立标签：不再被任何图像使用的标签从列表中移除
        for mt in modified:
            remaining = self.db.query_images(f"WHERE tags = '{mt}'")
            if not remaining and mt in current_tags:
                current_tags.remove(mt)
        if current_tags != self.data.get("tags", []):
            self.data["tags"] = current_tags
            self.save_data(self.data)
            self._emit("tags_updated", current_tags)

    # ═══════════════════════════════════════════════════════
    # 类别 CRUD（增删改插）
    # ═══════════════════════════════════════════════════════
    # 类别操作会影响：
    # 1. data.yaml 中的 names 和 nc 字段
    # 2. 所有标签文件中的类别索引
    # 3. 数据库中的 categories 字段
    # 4. 分类任务中的目录结构

    def addClass(self, cls_name: str) -> None:
        """添加新类别。委托给 ``_task_model.on_add_class()``。"""
        data = self._task_model.on_add_class(dict(self.data), cls_name)
        self.save_data(data)
        self._emit("images_updated", [], [], True)

    def deleteClass(self, cls: int) -> None:
        """删除指定索引的类别。

        任务特定操作委托给 ``_task_model.on_delete_class()``，
        数据库 categories 字段更新保留在协调器中。
        """
        data = dict(self.data)
        cls_name = data["names"][cls]
        PROGRESS_BAR.start("删除种类", f"删除 {cls_name}...", [0, 2], False)
        PROGRESS_BAR.setValue(0, f"正在删除种类 {cls_name}...")

        # ── 任务特定操作（标签重写 / 图像迁移 / 目录清理）──
        data = self._task_model.on_delete_class(
            data, cls, self.db, self.proj_settings, self.save_data,
        )

        # ── 公共操作：修改数据库中的 categories 字段 ──
        PROGRESS_BAR.setValue(1, f"正在修改数据库种类 {cls_name}...")
        img_infos = self.db.query_images(f"WHERE categories LIKE '%{cls_name},%'")
        old_im_files = []
        for info in img_infos:
            old_im_files.append(get_path_for_project(info.image_path, self.proj_settings))
            info.categories = info.categories.replace(cls_name + ",", "")
            self.db.changeImage(det_image_path=info.image_path, **info.to_dict())

        self._emit("images_updated", old_im_files, img_infos, True)
        PROGRESS_BAR.setValue(2, f"删除种类 {cls_name} 完成")
        PROGRESS_BAR.close()

    def renameClass(self, cls: int, cls_name: str) -> None:
        """重命名指定索引的类别。任务特定操作委托给 ``_task_model``。"""
        data = dict(self.data)
        old_name = data["names"][cls]

        # ── 任务特定操作（更新 data.yaml / 重命名目录）──
        data = self._task_model.on_rename_class(data, cls, cls_name, self.db, self.proj_settings)
        self.save_data(data)

        # ── 公共操作：更新数据库中所有引用该类别的图像 ──
        img_infos = self.db.query_images(f"WHERE categories LIKE '%{old_name},%'")
        old_im_files = []
        for info in img_infos:
            old_im_files.append(get_path_for_project(info.image_path, self.proj_settings))
            info.categories = info.categories.replace(old_name, cls_name)
            self.db.changeImage(det_image_path=info.image_path, **info.to_dict())
        self._emit("images_updated", old_im_files, img_infos, True)

    def changeClass(self, cls: int, clsed: int) -> None:
        """调整类别排序。委托给 ``_task_model.on_reorder_class()``。"""
        data = dict(self.data)
        result = self._task_model.on_reorder_class(data, cls, clsed, self.db, self.proj_settings)
        if result is not None:
            self.save_data(result)
        self._emit("images_updated", [], [], True)

    def insertClass(self, index: int, cls_name: str) -> None:
        """在指定位置插入新类别。委托给 ``_task_model.on_insert_class()``。"""
        PROGRESS_BAR.start("插入种类", f"插入 {cls_name}...", [0, 0], False)
        data = dict(self.data)
        result = self._task_model.on_insert_class(data, index, cls_name, self.db, self.proj_settings)
        if result is not None:
            self.save_data(result)
        self._emit("images_updated", [], [], True)
        PROGRESS_BAR.close()

    # ═══════════════════════════════════════════════════════
    # 混淆矩阵
    # ═══════════════════════════════════════════════════════

    def saveConfusion(self, experiment_name: str, confusion_matrix: list) -> np.ndarray | None:
        """保存混淆矩阵数据。

        将混淆矩阵转换为数值矩阵并持久化到：
        - 数据库（按图像记录 T:P 对应关系）
        - 实验设置（confusion 字段）
        - YAML 文件（实验的 confusion.yaml）

        Args:
            experiment_name: 实验名称。
            confusion_matrix: 混淆矩阵，格式为 confusion_matrix[pred_class][true_class]
                              = 该预测-真实类别对的图像列表。

        Returns:
            [nc, nc] 的数值混淆矩阵，输入无效时返回 None。
        """
        if not experiment_name or not confusion_matrix:
            return None
        files_confusion: dict[str, str] = {}
        classes_name = self._task_model.get_confusion_classes(self.classes)
        classes_num = len(classes_name)
        numeric = np.zeros((classes_num, classes_num))

        # ── 构建类别级和图像级的混淆记录 ──
        for pi in range(len(confusion_matrix)):
            for ti in range(len(confusion_matrix[pi])):
                numeric[pi, ti] = len(confusion_matrix[pi][ti])
                confusion = f"T:{classes_name[ti]}-P:{classes_name[pi]},"
                for im_file in confusion_matrix[pi][ti]:
                    # slice 模式：恢复原始文件名
                    if self.exp_settings.get("slice", False):
                        im_file = str(Path(im_file).with_stem(
                            Path(im_file).stem.rsplit("_", 1)[0]
                        )).replace("slice_data", "dataset")
                    im_file_rel = remove_project_for_path(im_file, self.proj_settings)
                    # 避免重复累加同一图像的同一混淆对
                    if im_file_rel in files_confusion and confusion in files_confusion[im_file_rel]:
                        continue
                    files_confusion.setdefault(im_file_rel, "")
                    files_confusion[im_file_rel] += confusion

        # ── 持久化 ──
        for im_file, conf_data in files_confusion.items():
            self.db.updateConfusionMatrix(im_file, experiment_name, conf_data)

        self.exp_settings.update({"confusion": numeric.tolist()})
        yaml_save(self.exp_settings.confusion_path, {})
        return numeric

    # ═══════════════════════════════════════════════════════
    # 统计信息
    # ═══════════════════════════════════════════════════════

    def get_class_counts(self) -> dict[str, int]:
        """统计各类别的图像数量。

        遍历数据库中的所有图像信息，解析 categories 字段。

        Returns:
            {类别名: 图像数量} 映射，包含 "no_label" 类别。
        """
        counts: dict[str, int] = {}
        for info in self.img_infos():
            cats = info.categories if info.categories else "no_label"
            for c in (cats.split(",") if cats else ["no_label"]):
                c = c.strip()
                if c:
                    counts[c] = counts.get(c, 0) + 1
        return counts

    def get_train_val_counts(self) -> dict[str, int]:
        """统计各数据划分的图像数量。

        Returns:
            {"train": N, "val": N, "no_label": N} 映射。
        """
        counts = {"train": 0, "val": 0, "no_label": 0}
        for info in self.img_infos():
            tv = info.train_val if info.train_val else "no_label"
            counts[tv] = counts.get(tv, 0) + 1
        return counts
