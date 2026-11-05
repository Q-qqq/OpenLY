"""图像分类任务模型。

与 YOLO 系列有根本性差异：
- 无独立 .txt 标签文件 —— 类别由图像所在目录名决定
- 图像按类别子目录存放：``train/<class>/``、``val/<class>/``
- 使用 ``dataset.yaml`` 而非 ``data.yaml``
- 种类索引由程序按名称字母序自动排列，与 ultralytics ``ImageFolder`` /
  ``check_cls_dataset`` 一致；禁止手动重排或插入
"""

from __future__ import annotations

import os
from pathlib import Path

from openly.share import LOGGER, check_class_names, check_cls_dataset
from openly.share.file_io import read_yaml, move_file, fast_copy
from openly.share.Pathes import PATHES
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.modules.datasets.contracts import ImageInfo
from openly.modules.datasets.models.task_models.yolo_task_model import YoloTaskModel


class ClassifyTaskModel(YoloTaskModel):
    """图像分类任务模型。

    覆写所有 YOLO 默认属性与方法，实现基于目录结构的分类数据集管理。
    """

    task: str = "classify"

    # ═══════════════════════════════════════════════════════
    # 数据加载（覆写基类：从目录结构推断类别名）
    # ═══════════════════════════════════════════════════════

    def load_data(self) -> None:
        """从目录结构与 YAML 文件加载分类数据集元数据。

        类别名由 train/ 子目录名动态推断。
        加载后自动清理：移除 ``path`` 字段（ultralytics 自动以 yaml 父目录为根）。
        """
        yaml_path = PATHES.get_dataset_yaml_path()
        if yaml_path.exists():
            self.data = read_yaml(yaml_path)
            # ── 清理：移除 path 字段 ──
            self.data.pop("path", None)
        else:
            self.data = {"train": "train", "val": "val", "names": []}

    # ═══════════════════════════════════════════════════════
    # 路径解析
    # ═══════════════════════════════════════════════════════

    def get_train_dir(self) -> Path:
        """训练集图像目录：``<dataset>/train/``。"""
        p = self._resolve_data_path() / "train"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_val_dir(self) -> Path:
        """验证集图像目录：``<dataset>/val/``。

        优先 ``val/``，其次 ``validation/``，回退到 ``val/``。
        """
        base = self._resolve_data_path()
        val_set = (
            base / "val" if (base / "val").exists() else
            base / "validation" if (base / "validation").exists() else
            base / "val"
        )
        val_set.mkdir(parents=True, exist_ok=True)
        return val_set

    def get_not_train_images_dir(self) -> Path:
        """非训练集根目录：``<project>/dataset/not_train/``。

        分类任务按种类分子目录，无需 images/ 子层。
        """
        from openly.share.Pathes import PATHES
        p = PATHES.get_dataset_dir() / "not_train"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _resolve_category_name(self, category: str | None) -> str:
        """将 classes 字段（索引或名称）解析为种类名称。

        DB 中 ``classes`` 存储索引加末尾逗号（如 ``"0,"``），
        目录结构使用种类名称（如 ``ok``）。调用方可能传入任一格式。

        Args:
            category: 类别索引（``"0"`` / ``"0,"``）或类别名称。

        Returns:
            种类名称。

        Raises:
            ValueError: 未指定类别。
        """
        name = (category or "").rstrip(",")
        if not name:
            raise ValueError("分类任务需要指定类别名称")
        if name.isdigit():
            idx = int(name)
            names = self.class_names
            if 0 <= idx < len(names):
                return names[idx]
            LOGGER.warning(
                f"分类任务类别索引无法映射为名称 idx={idx} nc={len(names)}"
            )
        return name

    def get_image_full_path(self, fileName: str, train_val: str, category: str = None) -> Path:
        """从filename 和 train_val 推导图像全路径。

        训练图像不允许同名，通过 train_val 确定目录后拼接 filename。
        分类任务还需通过 classes 确定子目录。

        Args:
            fileName: 图像文件名。
            train_val: 训练/验证集标识（"train" | "val" | "not_train"）。
            category: 类别索引或名称（用于分类任务）。

        Returns:
            图像文件的绝对 Path。
        """
        category = self._resolve_category_name(category)
        if train_val == "not_train":
            return self.get_not_train_images_dir() / category / fileName
        base = self.get_train_dir() if train_val == "train" else self.get_val_dir()
        return base / category / fileName
    # ═══════════════════════════════════════════════════════
    # 标签 I/O
    # ════════════════════════════════════════════════════
    def get_classes(self, img_info: ImageInfo) -> str:
        """分类任务：将类别名称转换为索引，末尾逗号用于 SQL LIKE 精确匹配。"""
        cats = (img_info.classes or "").rstrip(",")
        if not cats:
            return ""
        try:
            idx = self.class_names.index(cats)
            return str(idx) + ","
        except ValueError:
            return ""  # 名称不在 class_names 中，不存储

    def get_true_label(self, img_info: ImageInfo) -> AnnotationInstances:
        """获取分类任务的真实标签。

        类别由图像父目录名决定。
        """
        category = (img_info.classes or "").rstrip(",")
        if not category:
            raise ValueError("分类任务需要指定类别名称")
        im_file = str(self.get_image_full_path(img_info.filename, img_info.train_val, category))

        # classes 存储索引时为纯数字，直接作为 cls_id；旧数据为名称则查找索引
        cls_id = int(category) if category.isdigit() else self.class_names.index(category) if category else -1
        return AnnotationInstances(
            classify=AnnotationInstances._to_classify(cls_id),
            class_names=list(check_class_names(self.class_names).values()),
            im_file=im_file,
        )

    def get_pred_label(self, img_info: ImageInfo, pred_label_dir: str) -> AnnotationInstances | None:
        """获取分类任务的预测标签。

        解析 "conf,cls_id" 文本格式（旧路径兼容）。
        ``im_file`` 始终设为对应图像路径（而非 .txt），以便后续保存/查库。
        """
        pred_path = Path(pred_label_dir) / f"{Path(img_info.filename).stem}.txt"
        if not pred_path.exists():
            return None

        with open(pred_path) as f:
            pred_lb = f.read()
        return self._pred_instances_from_classify_text(img_info, pred_lb)

    def get_pred_label_from_record(
        self,
        img_info: ImageInfo,
        record: dict,
    ) -> AnnotationInstances | None:
        """从实验预测库记录解析分类预测。"""
        classify = record.get("classify")
        if classify is None or classify == "":
            return None
        return self._pred_instances_from_classify_text(img_info, str(classify))

    def _pred_instances_from_classify_text(
        self,
        img_info: ImageInfo,
        pred_lb: str,
    ) -> AnnotationInstances:
        """解析 ``conf,cls_id`` 文本为 AnnotationInstances。"""
        conf, cls_name = pred_lb.split(",")
        cls_id = int(cls_name) if cls_name else -1
        conf_val = float(conf) if conf else 0.0
        category = (img_info.classes or "").rstrip(",")
        im_file = str(self.get_image_full_path(
            img_info.filename, img_info.train_val, category,
        ))
        return AnnotationInstances(
            classify=AnnotationInstances._to_classify(cls_id, conf_val),
            class_names=list(check_class_names(self.class_names).values()),
            im_file=im_file,
        )

    def save_label(
        self,
        img_info: ImageInfo,
        instances: AnnotationInstances,
    ) -> None:
        """分类任务：将图像移动到新类别对应的子目录中。

        类别由目录结构管理，无独立标签文件。
        当标注类别变更时，委托 ``change_image`` 将图像从旧类别目录移动到新类别目录。
        """
        old_category = (img_info.classes or "").rstrip(",")
        # classes 存储索引，映射为名称用于比较
        old_name = (self.class_names[int(old_category)]
                    if old_category.isdigit() and int(old_category) < len(self.class_names)
                    else old_category)

        cls_id = instances.classify_cls
        if cls_id < 0:
            return  # 未设置分类

        if cls_id >= len(instances.class_names):
            LOGGER.warning(
                f"分类任务 save_label: cls_id={cls_id} 超出 class_names 范围 "
                f"len={len(instances.class_names)}"
            )
            return

        new_category = instances.class_names[cls_id]
        if not new_category or new_category == old_name:
            return  # 类别未变，无需移动

        self.change_image(img_info, img_info.train_val, category=new_category)

    # ═══════════════════════════════════════════════════════
    # 数据增删改（文件级 I/O）
    # ═══════════════════════════════════════════════════════

    def add_image(
        self,
        im_file: str,
        train_val: str,
        category: str = "",
        target_dir: Path | None = None,
    ) -> str:
        """复制图像到数据集目录（分类任务按类别分子目录）。

        处理 train / val / not_train。必须指定类别名称。
        走 ``fast_copy``：同分区用硬链接（约快 5 倍），跨分区自动回退复制。

        Args:
            im_file: 源图像路径。
            train_val: 目标划分。
            category: 类别名称（必填）。
            target_dir: 已解析的目标目录。批量调用时传入可省掉每张一次的
                目录解析与 mkdir。
        """
        if not category:
            raise ValueError("分类任务需要指定类别名称")

        if target_dir is None:
            target_dir = self.resolve_add_dir(train_val, category)

        new_im_file = str(target_dir / Path(im_file).name)
        fast_copy(im_file, new_im_file)
        return new_im_file

    def resolve_add_dir(self, train_val: str, category: str = "") -> Path:
        """解析并创建 ``add_image`` 的目标目录（含类别子目录）。"""
        if train_val == "not_train":
            target_dir = self.get_not_train_images_dir()
        else:
            target_dir = self.get_train_dir() if train_val == "train" else self.get_val_dir()

        target = target_dir / category if category else target_dir
        target.mkdir(parents=True, exist_ok=True)
        return target



    def change_image(
        self,
        image_info: ImageInfo,
        train_val: str,
        category: str | None = None,
    ) -> str:
        """移动图像到新划分目录（分类任务按类别分子目录）。

        处理 train / val / not_train 之间的移动。

        Args:
            image_info: 图像元数据，其 ``classes`` 用作源路径类别。
            train_val: 目标训练/验证集标识。
            category: 目标类别名称，为 None 时沿用 ``image_info.classes``。

        Returns:
            新图像路径。
        """
        # DB 的 classes 存索引（如 "0,"），目录必须用种类名称（如 ok）
        target_cat = self._resolve_category_name(
            category if category is not None else image_info.classes,
        )

        if train_val == "not_train":
            target_dir = self.get_not_train_images_dir() / target_cat
        else:
            target_dir = self.get_train_dir() if train_val == "train" else self.get_val_dir()
            target_dir = target_dir / target_cat

        old_im_file = self.get_image_full_path(
            image_info.filename, image_info.train_val, image_info.classes,
        )
        move_file(old_im_file, target_dir)
        return str(target_dir / image_info.filename)
    
    def delete_image(self, image_info: ImageInfo) -> None:
        """删除图像（分类任务无标签文件）。

        缩略图由 ``DatasetModel`` 层负责删除。
        """
        import os
        im_file = self.get_image_full_path(
            image_info.filename, image_info.train_val, image_info.classes,
        )
        if Path(im_file).exists():
            os.remove(im_file)

    # ═══════════════════════════════════════════════════════
    # 数据集操作
    # ═══════════════════════════════════════════════════════

    def parse_external_dataset(
        self,
        dataset_path: str,
        classes: list[str],
    ) -> tuple[list[str] | None, list[str] | None]:
        """通过 ``check_cls_dataset`` 解析分类数据集。"""
        try:
            data = check_cls_dataset(dataset_path)

            load_names = data["names"]
            assert len(load_names) <= len(classes), (
                f"加载数据集种类数量{len(load_names)}需小于或等于现有数量{len(classes)}"
            )
            assert all(classes[c] == load_names[c] for c in load_names), (
                "加载数据集种类名称需与现有数据集种类名称一一对应"
            )

            from openly.data.formats.labels import get_im_files
            train_files = get_im_files(data["train"])
            val_files = get_im_files(data["val"])
            return train_files, val_files
        except Exception:
            LOGGER.exception(f"解析分类数据集失败 path={dataset_path}")
            return None, None

    def get_confusion_classes(self, classes: list[str]) -> list[str]:
        """分类混淆矩阵不含 "null" 背景类。"""
        return list(classes)

    # ═══════════════════════════════════════════════════════
    # 类别 CRUD（操作目录与 data.yaml，不访问数据库）
    # 种类索引按名称字母序自动排列，与 ultralytics 训练/预测一致
    # ═══════════════════════════════════════════════════════

    def _commit_names(self, names: list[str]) -> None:
        """按字母序写入 names，与 ultralytics ImageFolder 索引对齐。

        Args:
            names: 待提交的类别名称（未排序）。
        """
        self.data["names"] = sorted(names)
        self.data["nc"] = len(self.data["names"])
        self.save_data()

    def ensure_names_sorted(self) -> list[str]:
        """将 names 按字母序对齐训练侧索引。

        Returns:
            排序前的名称列表，供调用方重写数据库 classes 索引。
        """
        old = list(self.class_names)
        new = sorted(old)
        if old != new:
            self._commit_names(old)
            LOGGER.info(f"分类种类已按名称自动排序 old={old} new={new}")
        return old

    def on_add_class(self, cls_name: str) -> None:
        """添加类别：创建目录并将 names 按字母序重排。"""
        names = list(self.class_names)
        if cls_name not in names:
            names.append(cls_name)
        train_path = self.get_train_dir()
        (train_path / cls_name).mkdir(parents=True, exist_ok=True)
        self._commit_names(names)

    def on_delete_class(self, cls: int, img_infos: list[ImageInfo]) -> None:
        """删除类别：删除该类别下所有图像文件，并清理空目录。

        Args:
            cls: 待删除的类别索引。
            img_infos: 所有 train/val 图像元数据列表。
        """
        cls_name = self.get_class_name(cls)

        # ── 删除该类别下的所有图像文件（classes 存储索引，与 cls 比较）──
        cls_str = str(cls)
        for info in img_infos:
            if info.classes == cls_str + ",":
                im_file = self.get_image_full_path(info.filename, info.train_val, info.classes)
                if im_file.exists():
                    os.remove(im_file)

        # ── 清理空类别目录 ──
        train_path = self.get_train_dir()
        val_path = self.get_val_dir()
        for base in (train_path, val_path):
            try:
                os.rmdir(base / cls_name)
            except OSError:
                pass  # 目录非空时忽略

        names = list(self.class_names)
        if 0 <= cls < len(names):
            names.pop(cls)
        self._commit_names(names)

    def on_rename_class(self, cls: int, new_name: str) -> None:
        """重命名类别：同时重命名 train/<old>/ 和 val/<old>/ 目录，并按字母序重排。

        Args:
            cls: 类别索引。
            new_name: 新类别名称。
        """
        old_name = self.get_class_name(cls)
        names = list(self.class_names)
        names[cls] = new_name

        train_path = self.get_train_dir()
        val_path = self.get_val_dir()
        try:
            os.rename(train_path / old_name, train_path / new_name)
        except OSError:
            pass
        try:
            os.rename(val_path / old_name, val_path / new_name)
        except OSError:
            pass
        self._commit_names(names)

    def on_reorder_class(self, cls: int, to: int, img_infos: list[ImageInfo]) -> bool:
        """分类任务不支持手动重排种类。

        Raises:
            ValueError: 始终抛出，提示种类顺序由程序按名称自动排列。
        """
        _ = cls, to, img_infos
        raise ValueError(
            "分类任务的种类顺序由程序按名称字母序自动排列，"
            "与训练/预测索引一致，不支持手动调整"
        )

    def on_insert_class(self, index: int, cls_name: str, img_infos: list[ImageInfo]) -> bool:
        """分类任务不支持在指定位置插入种类。

        Raises:
            ValueError: 始终抛出，提示应使用添加种类（程序自动排序）。
        """
        _ = index, cls_name, img_infos
        raise ValueError(
            "分类任务不支持在指定位置插入种类，请使用添加种类（程序将按名称自动排序）"
        )
