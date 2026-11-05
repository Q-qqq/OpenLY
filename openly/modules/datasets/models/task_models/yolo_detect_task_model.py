"""YOLO 检测类任务模型的共享基类。

为 detect / segment / obb / keypoints 四类 YOLO 任务提供共同的：
- 路径布局（train/images/、val/images/）
- YOLO .txt 标签文件解析与写入
- 类别 CRUD 的标签文件级联修改
- 数据集验证与混淆矩阵

子类仅需覆写 ``_read_label()`` 和 ``save_label()``。

不持有数据库引用 —— 受影响的图像路径由 ``DatasetModel`` 注入。
"""

from __future__ import annotations

import glob as glob_module
from multiprocessing.pool import ThreadPool
from pathlib import Path
import numpy as np

from openly.share import IMG_FORMATS, LOGGER, NUM_THREADS, check_det_dataset
from openly.share.file_io import move_file, move_file_to, fast_copy
from openly.share.ops.labels import img2label_paths, read_label_file
from openly.share.datamodel.AnnotationInstances import AnnotationInstances
from openly.modules.datasets.contracts import ImageInfo
from openly.modules.datasets.models.task_models.yolo_task_model import YoloTaskModel


class YoloDetectTaskModel(YoloTaskModel):
    """YOLO 检测类任务模型共享基类。

    封装 detect / segment / obb / keypoints 的全部共同行为。
    """

    def get_image_full_path(self, fileName: str, train_val: str, category: str = None) -> Path:
        """从filename 和 train_val 推导图像全路径。

        训练图像不允许同名，通过 train_val 确定目录后拼接 filename。
        分类任务还需通过 classes 确定子目录。

        Args:
            fileName: 图像文件名。
            train_val: 训练/验证集标识（"train" | "val" | "not_train"）。
            category: 类别名称（用于分类任务）。

        Returns:
            图像文件的绝对 Path。
        """
        if train_val == "not_train":
            return self.get_not_train_images_dir() / fileName
        base = self.get_train_dir() if train_val == "train" else self.get_val_dir()
        return base / fileName

    # ═══════════════════════════════════════════════════════
    # 标签 I/O
    # ═══════════════════════════════════════════════════════

    def get_classes(self, img_info: ImageInfo) -> str:
        """从 YOLO .txt 标签文件解析类别索引。

        提取标签中所有唯一类别 ID，用逗号连接。
        末尾逗号用于 SQL LIKE '%idx,%' 精确匹配。
        """
        im_file = self.get_image_full_path(img_info.filename, img_info.train_val)
        return self.get_classes_from_label(img2label_paths([str(im_file)])[0])

    def get_classes_from_label(self, label_file: str | Path) -> str:
        """直接从标签文件路径解析类别索引（省掉路径推导与 exists 探测）。

        批量添加图像时，标签文件刚由本进程写出，路径已知，
        无需再走 ``get_image_full_path`` + ``img2label_paths`` + ``exists``。

        Args:
            label_file: 标签文件路径。

        Returns:
            逗号分隔的唯一类别索引（末尾带逗号）；无标签时返回空串。
        """
        try:
            text = Path(label_file).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return ""
        if not text.strip():
            return ""
        # 只需每行的首列（类别索引），不做 numpy 解析
        ids = set()
        for line in text.splitlines():
            head = line.split(None, 1)
            if head:
                try:
                    ids.add(int(float(head[0])))
                except ValueError:
                    continue
        if not ids:
            return ""
        return ",".join(str(c) for c in sorted(ids)) + ","

    def get_true_label(self, img_info: ImageInfo) -> AnnotationInstances:
        """获取 YOLO 任务的真实标签。

        从 .txt 标签文件读取。
        """
        im_file = str(self.get_image_full_path(img_info.filename, img_info.train_val))
        return self._read_label(im_file)

    def get_pred_label(self, img_info: ImageInfo, pred_label_dir: str) -> AnnotationInstances | None:
        """获取 YOLO 任务的预测标签。

        从预测目录读取 .txt 标签文件（旧路径兼容）。
        ``im_file`` 始终设为对应图像路径（而非 .txt），以便后续保存/查库。
        """
        im_file = str(self.get_image_full_path(img_info.filename, img_info.train_val))
        pred_path = Path(pred_label_dir) / f"{Path(img_info.filename).stem}.txt"
        if not pred_path.exists():
            return None
        instances = self._read_label(str(pred_path), pred=True)
        instances.im_file = im_file
        return instances

    def get_pred_label_from_record(
        self,
        img_info: ImageInfo,
        record: dict,
    ) -> AnnotationInstances | None:
        """从实验预测库记录解析 YOLO 预测标签。

        将 ``yolo_lines`` 写入临时文件后复用 ``_read_label(pred=True)``。
        """
        yolo_lines = record.get("yolo_lines")
        if yolo_lines is None:
            return None
        im_file = str(self.get_image_full_path(img_info.filename, img_info.train_val))
        if not yolo_lines:
            return AnnotationInstances(normalized=True, im_file=im_file)

        import tempfile

        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".txt",
                delete=False,
                encoding="utf-8",
            ) as tmp:
                tmp.write("\n".join(str(line) for line in yolo_lines))
                tmp.write("\n")
                tmp_path = tmp.name
            instances = self._read_label(tmp_path, pred=True)
            instances.im_file = im_file
            return instances
        except Exception:
            LOGGER.exception(
                f"从预测库解析标签失败 filename={img_info.filename}"
            )
            return None
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)

    def save_label(
        self,
        img_info: ImageInfo,
        instances: AnnotationInstances,
    ) -> None:
        """保存 YOLO 格式标签文件。

        子类必须覆写，以适配各自的任务格式。
        """
        raise NotImplementedError(f"{self.__class__.__name__} 必须覆写 save_label()")

    # ── save_label 共享辅助方法 ──────────────────────────────

    @staticmethod
    def _cls_as_list(cls: np.ndarray | list | int | None) -> list | None:
        """将 cls 统一转为 Python list，便于后续索引操作。"""
        if cls is None:
            return None
        if isinstance(cls, list):
            return cls
        return cls.tolist()

    @staticmethod
    def _nonzero_area_idx(bboxes: np.ndarray | None) -> np.ndarray | None:
        """返回非零面积 bbox 的索引。"""
        if bboxes is None or len(bboxes) == 0:
            return None
        good = bboxes[:, 2] * bboxes[:, 3] > 0
        if np.all(good):
            return None
        return np.where(good)[0]

    @staticmethod
    def _write_empty_label(label_file: str) -> None:
        """写入空标签文件（无有效标注时）。委托到 ``write_empty_txt``。"""
        from openly.share.file_io.txt_io import write_empty_txt
        write_empty_txt(label_file)

    @staticmethod
    def write_label_file(label_file: str | Path, lb: list) -> None:
        """将标签数据写入 YOLO 格式的标签文件。

        委托到 ``write_txt``，支持 ``list[list]`` 和 ``list[np.ndarray]`` 两种输入。

        Args:
            label_file: 输出标签文件路径。
            lb: 标签数据列表（嵌套列表 或 numpy 数组列表）。
        """
        from openly.share.file_io.txt_io import write_txt
        # 统一转为 list[list] 格式
        normalized: list[list] = []
        for line in lb:
            if isinstance(line, np.ndarray):
                line = line.reshape(-1).tolist()
            normalized.append(list(line))
        write_txt(label_file, normalized)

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
        """复制图像到数据集目录，同步复制标签文件。

        处理 train / val / not_train。
        走 ``fast_copy``：同分区用硬链接（约快 5 倍），跨分区自动回退复制。

        Args:
            im_file: 源图像路径。
            train_val: 目标划分。
            category: 类别名称（分类任务使用）。
            target_dir: 已解析的目标目录。批量调用时传入可省掉每张一次的
                ``get_train_dir()``（含 mkdir 与多级 exists 探测，约 1.3ms/次）。
        """
        if target_dir is None:
            target_dir = self.resolve_add_dir(train_val, category)

        if train_val == "not_train":
            new_im_file = str(target_dir / Path(im_file).name)
            fast_copy(im_file, new_im_file)
            # not_train 新添加的图像不复制标签
            return new_im_file

        new_im_file = str(target_dir / Path(im_file).name)
        fast_copy(im_file, new_im_file)
        self._copy_label(im_file, new_im_file)
        return new_im_file

    def resolve_add_dir(self, train_val: str, category: str = "") -> Path:
        """解析并创建 ``add_image`` 的目标目录（批量调用前解析一次）。"""
        if train_val == "not_train":
            target_dir = self.get_not_train_images_dir()
        else:
            target_dir = (
                self.get_train_dir() if train_val == "train" else self.get_val_dir()
            )
        target_dir.mkdir(parents=True, exist_ok=True)
        return target_dir



    def change_image(
        self,
        image_info: ImageInfo,
        train_val: str,
    ) -> str:
        """移动图像及标签文件到新划分目录。

        处理 train / val / not_train 之间的移动。
        走 ``move_file`` 而非 ``shutil.move``，规避过滤驱动对 rename 的放大开销。
        """
        if train_val == "not_train":
            target_dir = self.get_not_train_images_dir()
        else:
            target_dir = self.get_train_dir() if train_val == "train" else self.get_val_dir()

        old_im_file = self.get_image_full_path(
            image_info.filename, image_info.train_val, image_info.classes,
        )
        dst = str(target_dir / image_info.filename)
        move_file(old_im_file, target_dir)
        self._move_label(str(old_im_file), dst)
        return dst
    
    def delete_image(self, image_info: ImageInfo) -> None:
        """删除图像及关联的标签文件。

        缩略图由 ``DatasetModel`` 层负责删除。
        """
        import os
        im_file = self.get_image_full_path(
            image_info.filename, image_info.train_val, image_info.classes,
        )
        if Path(im_file).exists():
            os.remove(im_file)
        label_file = img2label_paths([str(im_file)])[0]
        if Path(label_file).exists():
            os.remove(label_file)

    # ── 标签文件辅助方法 ──────────────────────────────────

    def _copy_label(self, src_im_file: str, dst_im_file: str) -> None:
        """将源图像对应的标签文件复制到目标位置。"""
        label_file = img2label_paths([src_im_file])[0]
        new_label_file = img2label_paths([dst_im_file])[0]
        if Path(label_file).exists():
            Path(new_label_file).parent.mkdir(parents=True, exist_ok=True)
            fast_copy(label_file, new_label_file)
        else:
            from openly.share.file_io.txt_io import write_empty_txt
            write_empty_txt(new_label_file)

    def _move_label(self, src_im_file: str, dst_im_file: str) -> None:
        """将源图像对应的标签文件移动到目标位置。"""
        label_file = img2label_paths([src_im_file])[0]
        new_label_file = img2label_paths([dst_im_file])[0]
        if Path(label_file).exists():
            # move_file_to 内部只在父目录缺失时才 mkdir
            move_file_to(label_file, new_label_file)
        else:
            from openly.share.file_io.txt_io import write_empty_txt
            write_empty_txt(new_label_file)

    def _delete_label(self, im_file: str) -> None:
        """删除图像对应的标签文件。"""
        import os
        label_file = img2label_paths([im_file])[0]
        if Path(label_file).exists():
            os.remove(label_file)

    # ═══════════════════════════════════════════════════════
    # 数据集操作
    # ═══════════════════════════════════════════════════════

    def parse_external_dataset(
        self,
        dataset_path: str,
        classes: list[str],
    ) -> tuple[list[str] | None, list[str] | None]:
        """通过 ``check_det_dataset`` 解析 YOLO 数据集。"""
        try:
            yamls = glob_module.glob(
                str(Path(dataset_path) / "**" / "*.yaml"), recursive=True,
            )
            if len(yamls) > 1:
                LOGGER.warning(f"数据集无效, yaml参数文件超过1个: {dataset_path}")
                return None, None
            elif not yamls:
                LOGGER.warning(f"数据集无效, 不存在yaml参数文件: {dataset_path}")
                return None, None
            data = check_det_dataset(yamls[0])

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
            LOGGER.exception(f"解析外部数据集失败 path={dataset_path}")
            return None, None

    def get_confusion_classes(self, classes: list[str]) -> list[str]:
        """YOLO 混淆矩阵包含 "null" 背景类。"""
        return classes + ["null"]

    # ═══════════════════════════════════════════════════════
    # 类别 CRUD（操作标签文件，不访问数据库）
    # ═══════════════════════════════════════════════════════

    def on_add_class(self, cls_name: str) -> None:
        """添加类别：更新 names 并持久化。"""
        self.class_names = list(self.class_names) + [cls_name]
        self.save_data()

    def on_delete_class(self, cls: int, img_infos: list[ImageInfo]) -> None:
        """删除类别：重写所有标签文件，移除该类并递减后续索引。

        Args:
            cls: 待删除的类别索引。
            img_infos: 所有 train/val 图像元数据列表，用于定位标签文件。
        """
        im_files = [str(self.get_image_full_path(i.filename, i.train_val)) for i in img_infos]
        label_files = img2label_paths(im_files)
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(func=read_label_file, iterable=label_files)
            for label_file, lb in zip(label_files, results):
                new_lb = []
                changed = False
                for b in lb:
                    if b[0] != cls:
                        if b[0] > cls:
                            b[0] -= 1
                            changed = True
                        new_lb.append(b)
                if len(new_lb) != len(lb) or changed:
                    self.write_label_file(label_file, new_lb)
        self.class_names.pop(cls)
        self.save_data()

    def on_rename_class(self, cls: int, new_name: str) -> None:
        """重命名类别：更新 names 并持久化。

        仅修改 data.yaml 中的名称，标签文件（仅存类别索引）无需改动。

        Args:
            cls: 类别索引。
            new_name: 新类别名称。

        Raises:
            ValueError: cls 越界或 new_name 为空。
        """
        if cls < 0 or cls >= len(self.class_names):
            raise ValueError(f"类别索引 {cls} 越界（当前类别数 {len(self.class_names)}）")
        if not new_name or not new_name.strip():
            raise ValueError("类别名称不能为空")
        new_name = new_name.strip()
        if self.class_names[cls] == new_name:
            return  # 名称未变，无需保存
        self.class_names[cls] = new_name
        self.save_data()

    def on_reorder_class(self, cls: int, to: int, img_infos: list[ImageInfo]) -> bool:
        """调整类别排序：重排 names 并重写所有标签文件的类别索引。

        Args:
            cls: 源类别索引。
            to: 目标类别索引。
            img_infos: 所有 train/val 图像元数据列表。
        """
        names = list(self.class_names)
        cls_name = names.pop(cls)
        names.insert(to, cls_name)
        self.class_names = names

        im_files = [str(self.get_image_full_path(i.filename, i.train_val)) for i in img_infos]
        label_files = img2label_paths(im_files)
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(func=read_label_file, iterable=label_files)
            for label_file, lb in zip(label_files, results):
                new_lb = []
                changed = False
                for b in lb:
                    if b[0] == cls:
                        b[0] = to
                        changed = True
                    elif cls < to and cls <= b[0] <= to:
                        b[0] -= 1
                        changed = True
                    elif cls > to and to <= b[0] <= cls:
                        b[0] += 1
                        changed = True
                    new_lb.append(b)
                if changed:
                    self.write_label_file(label_file, new_lb)
        self.save_data()
        return True

    def on_insert_class(self, index: int, cls_name: str, img_infos: list[ImageInfo]) -> bool:
        """插入类别：在指定位置插入，后续索引 +1，重写所有标签文件。

        Args:
            index: 插入位置索引。
            cls_name: 新类别名称。
            img_infos: 所有 train/val 图像元数据列表。
        """
        names = list(self.class_names)
        names.insert(index, cls_name)
        self.class_names = names

        im_files = [str(self.get_image_full_path(i.filename, i.train_val)) for i in img_infos]
        label_files = img2label_paths(im_files)
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(func=read_label_file, iterable=label_files)
            for label_file, lb in zip(label_files, results):
                new_lb = []
                changed = False
                for b in lb:
                    if b[0] >= index:
                        b[0] += 1
                        changed = True
                    new_lb.append(b)
                if changed:
                    self.write_label_file(label_file, new_lb)
        self.save_data()
        return True

    # ═══════════════════════════════════════════════════════
    # 内部方法
    # ═══════════════════════════════════════════════════════

    def _read_label(
        self,
        im_file: str,
        pred: bool = False,
    ) -> AnnotationInstances:
        """解析标签文件。

        Args:
            im_file: 图像文件路径；``pred=True`` 时直接传入标签文件路径。
            pred: True 表示读取预测标签，False 表示读取真实标签。
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} 必须覆写 _read_label()",
        )

    def update_imgs_path_txt(self, train_val: str) -> None:
        """更新 train.txt / val.txt 图像路径索引文件。

        扫描对应划分目录下的所有有效图像，生成相对于数据集父目录的路径列表。
        该文件供 Ultralytics 训练时读取图像列表。

        Args:
            train_val: "train" 或 "val"。
        """
        txt_p = self.root / f"{train_val}.txt"
        if train_val == "train":
            imgs_p = self.get_train_dir()
        else:
            imgs_p = self.get_val_dir()
        # 递归扫描所有文件
        im_files = glob_module.glob(str(imgs_p / "**"), recursive=True)
        # 转换为相对于 data_root 的相对路径，使用 / 分隔符
        im_files = [
            "." + f.replace(str(self.root), "").replace("\\", "/")
            for f in im_files if Path(f).suffix.replace(".", "") in IMG_FORMATS
        ]
        with open(txt_p, "w") as f:
            f.writelines(im_file + "\n" for im_file in im_files)
