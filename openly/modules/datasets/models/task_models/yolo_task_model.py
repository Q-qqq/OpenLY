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

    data_yaml_name: str = "dataset.yaml"
    """数据集配置文件名（相对于 root 的子路径）。

    YOLO 为空字符串（``self.root`` 直接指向 yaml 文件路径），
    Classify 为 ``"dataset.yaml"``（yaml 在 root 目录下）。
    """

    uses_keypoints: bool = False
    """标签解析是否启用关键点维度。仅 KeypointTaskModel 覆写为 True。"""

    # ═══════════════════════════════════════════════════════
    # 构造 & 数据管理
    # ═══════════════════════════════════════════════════════

    def __init__(self, project_path: str) -> None:
        super().__init__(project_path)
        self.data: dict = {}    # data.yaml 解析结果（names, nc, path 等）
        self.root: Path = PATHES.get_data_dir()  # 数据集根路径，统一从 PATHES 获取
        self.load_data(self.root / self.data_yaml_name)  # 加载 data.yaml 或 dataset.yaml

    # ── 数据加载 & 持久化 ──────────────────────────────────

    def load_data(self, yaml_path: Path) -> None:
        """从 YAML 文件加载数据集元数据。

        Args:
            yaml_path: YAML 文件路径。
        """
        if yaml_path.exists():
            self.data = read_yaml(yaml_path)
        else:
            LOGGER.warning(f"数据集 yaml 不存在: {yaml_path}，使用默认值")
            self.data = {"path": "./", "train": "images/train", "val": "images/val", "names": []}

    def save_data(self) -> None:
        """将 data 持久化到 YAML 文件。"""
        try:
            write_yaml(Path(self.root) / self.data_yaml_name, self.data)
        except Exception as e:
            LOGGER.error(f"保存数据集 yaml 失败 path={Path(self.root) / self.data_yaml_name}: {e}")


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
        """将 data.yaml 中的 ``path`` 字段解析为绝对路径。

        YOLO data.yaml 的 ``path`` 常为相对路径（如 ``"."``），
        以数据集根目录 ``PATHES.get_dataset_dir()`` 为基准解析。

        Returns:
            data.yaml ``path`` 字段对应的绝对路径。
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