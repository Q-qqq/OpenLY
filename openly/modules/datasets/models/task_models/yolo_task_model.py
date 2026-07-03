from ultralytics.utils import yaml_load, yaml_save
from pathlib import Path
from openly.modules.datasets.models.task_models.base_task_model import BaseTaskModel

class YoloTaskModel(BaseTaskModel):
    """YOLO 系列及 Classify 任务模型的共享基类。

    封装 data.yaml 的路径解析、加载、持久化以及类别元数据的访问。
    ``YoloDetectTaskModel`` 和 ``ClassifyTaskModel`` 均继承此类。
    """



    # ═══════════════════════════════════════════════════════
    # 识别属性（子类可覆写）
    # ═══════════════════════════════════════════════════════

    @classmethod
    def default_root(cls, project_path: str) -> str:
        """返回该任务类型的默认数据集根路径。

        YOLO 系列：根路径即为 data.yaml 文件路径。
        Classify：根路径为包含 dataset.yaml 的目录。

        Args:
            project_path: 项目根路径。

        Returns:
            默认数据集根路径字符串。
        """
        if cls.data_yaml_name:
            # Classify: root 是目录，yaml 在 root/dataset.yaml
            return str(Path(project_path) / "data" / "dataset")
        else:
            # YOLO: root 即为 yaml 文件路径
            return str(Path(project_path) / "data" / "dataset" / "data.yaml")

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
        self.root: Path = Path(self.project_path) / "data"     # 数据集根路径
        self.load_data(self.root / self.data_yaml_name)  # 加载 data.yaml 或 dataset.yaml

    # ── 数据加载 & 持久化 ──────────────────────────────────

    def load_data(self, yaml_path: Path) -> None:
        """从 YAML 文件加载数据集元数据。

        Args:
            yaml_path: YAML 文件路径。
        """
        if yaml_path.exists():
            self.data = yaml_load(yaml_path)
        else:
            self.data = {"path": "./", "train": "images/train", "val": "images/val", "names": []}

    def save_data(self) -> None:
        """将 data 持久化到 YAML 文件。"""
        yaml_save(Path(self.root) / self.data_yaml_name, self.data)


    # ── data 字段访问器（DatasetModel 不直接访问 self.data） ──

    @property
    def names(self) -> list[str]:
        """类别名称列表。"""
        return self.data.get("names", [])

    @names.setter
    def names(self, value: list[str]) -> None:
        self.data["names"] = value

    @property
    def nc(self) -> int:
        """类别数量。"""
        return self.data.get("nc", 0)

    @nc.setter
    def nc(self, value: int) -> None:
        self.data["nc"] = value

    @property
    def tags(self) -> list[str]:
        """标签列表。"""
        return self.data.get("tags", [])
    
    # ═══════════════════════════════════════════════════════
    # 路径解析
    # ═══════════════════════════════════════════════════════

    def get_train_dir(self) -> Path:
        """训练集图像目录：``<dataset>/images/train/``。"""
        p = Path(self.data.get("path", ".")) / "images" / "train"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_val_dir(self) -> Path:
        """验证集图像目录：``<dataset>/images/val/``。

        优先 ``val/``，其次 ``validation/``，最后回退到 ``val/``。
        """
        base = Path(self.data.get("path", "."))/ "images"
        val_set = (
            base / "val" if (base / "val").exists() else
            base / "validation" if (base / "validation").exists() else
            base / "val"
        )
        val_set.mkdir(parents=True, exist_ok=True)
        return val_set 
    
    def get_image_fill_path(self, fileName: str, train_val: str, categories: str = None) -> Path:
        """从filename 和 train_val 推导图像全路径。

        训练图像不允许同名，通过 train_val 确定目录后拼接 filename。
        分类任务还需通过 categories 确定子目录。

        Args:
            fileName: 图像文件名。
            train_val: 训练/验证集标识。
            categories: 类别名称（用于分类任务）。

        Returns:
            图像文件的绝对 Path。
        """
        base = self.get_train_dir() if train_val == "train" else self.get_val_dir()
        if self.task == "classify" and train_val != "no_label" and categories:
            base = base / categories
        return base / fileName

    def set_tags(self, tags: list[str]) -> None:
        """替换标签列表并持久化。

        Args:
            tags: 新的标签列表。
        """
        if self.data.get("tags") != tags:
            self.data["tags"] = tags
            self.save_data()

    def get_class_name(self, cls: int) -> str:
        """获取指定索引的类别名称。

        Args:
            cls: 类别索引。

        Returns:
            类别名称字符串。
        """
        return self.data["names"][cls]