from pathlib import Path

from openly.share import LOGGER
from openly.share.file_io import read_yaml, write_yaml
from openly.share.Pathes import PATHES
from openly.modules.datasets.models.task_models.base_task_model import BaseTaskModel

class YoloTaskModel(BaseTaskModel):
    """YOLO 系列及 Classify 任务模型的共享基类。

    封装 data.yaml 的路径解析、加载、持久化以及类别元数据的访问。
    ``YoloDetectTaskModel`` 和 ``ClassifyTaskModel`` 均继承此类。
    """



    # ═══════════════════════════════════════════════════════
    # 识别属性（子类可覆写）
    # ═══════════════════════════════════════════════════════

    uses_keypoints: bool = False
    """标签解析是否启用关键点维度。仅 KeypointTaskModel 覆写为 True。"""

    # ═══════════════════════════════════════════════════════
    # 构造 & 数据管理
    # ═══════════════════════════════════════════════════════

    def __init__(self, project_path: str) -> None:
        super().__init__(project_path)
        self.data: dict = {}    # data.yaml 解析结果（names, nc, path 等）
        self.root: Path = PATHES.get_data_dir()  # 数据集根路径，统一从 PATHES 获取
        self.load_data()

    # ── 数据加载 & 持久化 ──────────────────────────────────

    def load_data(self) -> None:
        """从 YAML 文件加载数据集元数据。

        加载后自动清理：移除 ``path`` 字段（ultralytics 自动以 yaml 父目录为根），
        并将旧格式 ``images/train`` / ``images/val`` 修正为 ``train/images`` / ``val/images``。
        """
        yaml_path = PATHES.get_dataset_yaml_path()
        if yaml_path.exists():
            self.data = read_yaml(yaml_path)
            # ── 清理：移除 path 字段 ──
            self.data.pop("path", None)
            # ── 修正旧格式 train/val ──
            if self.data.get("train") == "images/train":
                self.data["train"] = "train/images"
            if self.data.get("val") == "images/val":
                self.data["val"] = "val/images"
            # ── 修正训练残留的 val 指向 train 的问题 ──
            if self.data.get("val") == "train/images":
                self.data["val"] = "val/images"
        else:
            LOGGER.warning(f"数据集 yaml 不存在: {yaml_path}，使用默认值")
            self.data = {"train": "train/images", "val": "val/images", "names": []}

    def save_data(self) -> None:
        """将 data 持久化到 YAML 文件。"""
        yaml_path = PATHES.get_dataset_yaml_path()
        try:
            write_yaml(yaml_path, self.data)
        except Exception as e:
            LOGGER.error(f"保存数据集 yaml 失败 path={yaml_path}: {e}")


    # ── data 字段访问器（DatasetModel 不直接访问 self.data） ──

    @property
    def class_names(self) -> list[str]:
        """类别名称列表。"""
        return self.data.get("names", [])

    @class_names.setter
    def class_names(self, value: list[str]) -> None:
        self.data["names"] = value

    # ═══════════════════════════════════════════════════════
    # 路径解析
    # ═══════════════════════════════════════════════════════

    def _resolve_data_path(self) -> Path:
        """解析数据集根目录的绝对路径。

        优先使用 data 中的 ``path`` 字段（绝对路径直接使用），
        否则以 ``PATHES.get_dataset_dir()`` 为基准解析相对路径。
        若无 ``path`` 字段则默认为 ``"."``（即数据集根目录本身）。

        Returns:
            数据集根目录的绝对路径。
        """
        raw = Path(self.data.get("path", "."))
        if raw.is_absolute():
            return raw
        return (PATHES.get_dataset_dir() / raw).resolve()

    def get_train_dir(self) -> Path:
        """训练集图像目录：``<dataset>/train/images/``。"""
        p = self._resolve_data_path() / "train" / "images"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_val_dir(self) -> Path:
        """验证集图像目录：``<dataset>/val/images/``。

        优先 ``val/``，其次 ``validation/``，最后回退到 ``val/``。
        """
        base = self._resolve_data_path()
        val_set = (
            base / "val" if (base / "val").exists() else
            base / "validation" if (base / "validation").exists() else
            base / "val"
        )
        val_set = val_set / "images"
        val_set.mkdir(parents=True, exist_ok=True)
        return val_set

    def get_not_train_images_dir(self) -> Path:
        """非训练集图像目录：``<project>/data/not_train/images/``。"""
        p = PATHES.get_dataset_dir() / "not_train" / "images"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_not_train_labels_dir(self) -> Path:
        """非训练集标签目录：``<project>/data/not_train/labels/``。"""
        p = PATHES.get_dataset_dir() / "not_train" / "labels"
        p.mkdir(parents=True, exist_ok=True)
        return p


    def get_class_name(self, cls: int) -> str:
        """获取指定索引的类别名称。

        Args:
            cls: 类别索引。

        Returns:
            类别名称字符串。
        """
        return self.class_names[cls]