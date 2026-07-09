"""混淆矩阵实体 —— 文件持久化格式与内存表示。

固定文件格式：YAML，路径由 ``ExperimentSettings.confusion_path`` 定义
（``{exp}/metrics/Confusion_Matrix_Imfiles.yaml``）。

YAML 结构::

    P_cat:          # 预测类别（行）
      T_cat:        # 真实类别（列） → 该 cell 的图像文件名列表
        - im1.jpg
        - im2.jpg
      T_dog:
        - im3.jpg
    P_dog:
      T_cat:
        - im4.jpg
      T_dog:
        - im5.jpg

Key 约定（用于数据库列 / 筛选）：``"T:{gt}-P:{pred}"``。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ConfusionMatrix:
    """混淆矩阵 —— 存储 N×N cell，每个 cell 存图像文件名列表。

    行 = 预测类别（pred），列 = 真实类别（gt）。
    ``_cells[pred_name][gt_name]`` → ``list[str]``。

    Usage::

        # 从 YAML 文件加载
        cm = ConfusionMatrix.load("confusion.yaml", ["cat", "dog"])

        # 查询
        cm.count("cat", "dog")          # 2  → 预测为 dog、实际为 cat 的图像数
        cm.filenames("cat", "dog")      # ["im1.jpg", "im3.jpg"]
        cm.counts()                     # [[10, 2], [1, 8]]

        # 保存
        cm.save("confusion.yaml")
    """

    classes: list[str] = field(default_factory=list)
    _cells: dict[str, dict[str, list[str]]] = field(
        default_factory=dict, repr=False,
    )

    # ═══════════════════════════════════════════════════════
    # 工厂方法
    # ═══════════════════════════════════════════════════════

    @classmethod
    def load(cls, yaml_path: str | Path, classes: list[str]) -> ConfusionMatrix:
        """从 YAML 文件加载混淆矩阵。

        Args:
            yaml_path: YAML 文件路径。
            classes: 类别名称列表。

        Returns:
            ConfusionMatrix 实例。文件不存在或为空时返回全空矩阵。

        Raises:
            FileNotFoundError: YAML 文件不存在。
        """
        from openly.foundation.file_io import read_yaml

        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"混淆矩阵文件不存在: {yaml_path}")

        raw = read_yaml(str(yaml_path))
        cm = cls(classes=list(classes))

        # 初始化所有 cell 为空列表
        for pred_name in classes:
            cm._cells[pred_name] = {gt_name: [] for gt_name in classes}

        if not raw:
            return cm

        for p_key, t_dict in raw.items():
            pred_name = p_key[2:] if p_key.startswith("P_") else p_key
            if pred_name not in cm._cells:
                continue
            for t_key, im_files in t_dict.items():
                gt_name = t_key[2:] if t_key.startswith("T_") else t_key
                if gt_name not in cm._cells[pred_name]:
                    continue
                cm._cells[pred_name][gt_name] = [
                    str(f) for f in (im_files or [])
                ]

        return cm

    @classmethod
    def from_numpy(cls, counts, classes: list[str] | None = None) -> ConfusionMatrix:
        """从 numpy 计数数组创建（仅填充计数，无文件名关联）。

        Args:
            counts: N×N 的 ndarray 或二维 list。
            classes: 类别名称列表。

        Returns:
            ConfusionMatrix 实例。
        """
        import numpy as np
        if isinstance(counts, np.ndarray):
            counts = counts.tolist()
        n = len(counts)
        if classes is None:
            classes = [str(i) for i in range(n)]
        cm = cls(classes=list(classes))
        for pi, pred_name in enumerate(classes):
            cm._cells[pred_name] = {}
            for gi, gt_name in enumerate(classes):
                # 存为占位列表，长度 = 计数值
                cm._cells[pred_name][gt_name] = [""] * int(counts[pi][gi])
        return cm

    # ═══════════════════════════════════════════════════════
    # 文件 I/O
    # ═══════════════════════════════════════════════════════

    def save(self, yaml_path: str | Path) -> None:
        """保存为 YAML 文件。

        自动创建父目录。输出格式与 Ultralytics 兼容：
        ``P_{class}: { T_{class}: [...] }``。

        Args:
            yaml_path: 输出路径。
        """
        from openly.foundation.file_io import write_yaml

        data: dict[str, dict[str, list[str]]] = {}
        for pred_name in self.classes:
            p_key = f"P_{pred_name}"
            data[p_key] = {}
            for gt_name in self.classes:
                t_key = f"T_{gt_name}"
                data[p_key][t_key] = list(
                    self._cells.get(pred_name, {}).get(gt_name, [])
                )

        yaml_path = Path(yaml_path)
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        write_yaml(str(yaml_path), data)

    # ═══════════════════════════════════════════════════════
    # 数据写入
    # ═══════════════════════════════════════════════════════

    def add(self, gt: str, pred: str, filename: str) -> None:
        """将一张图像追加到指定 cell。

        Args:
            gt: 真实类别名称。
            pred: 预测类别名称。
            filename: 图像文件名。
        """
        self._ensure_cell(pred, gt)
        self._cells[pred][gt].append(filename)

    def set_filenames(self, gt: str, pred: str, filenames: list[str]) -> None:
        """覆盖指定 cell 的文件名列表。

        Args:
            gt: 真实类别名称。
            pred: 预测类别名称。
            filenames: 文件名列表。
        """
        self._ensure_cell(pred, gt)
        self._cells[pred][gt] = list(filenames)

    # ═══════════════════════════════════════════════════════
    # 数据查询
    # ═══════════════════════════════════════════════════════

    def filenames(self, gt: str, pred: str) -> list[str]:
        """获取指定 cell 的文件名列表（副本）。

        Args:
            gt: 真实类别名称。
            pred: 预测类别名称。

        Returns:
            文件名列表。
        """
        return list(self._cells.get(pred, {}).get(gt, []))

    def count(self, gt: str, pred: str) -> int:
        """获取指定 cell 的图像数量。

        Args:
            gt: 真实类别名称。
            pred: 预测类别名称。

        Returns:
            图像数量。
        """
        return len(self.filenames(gt, pred))

    def counts(self) -> list[list[int]]:
        """返回 N×N 计数矩阵（纯数值）。

        ``result[pred_i][gt_i]`` = 该 cell 的图像数量。
        可直接传给 ``ConfusionMatrixLabel.load_confusion_matrix()``。
        """
        return [
            [self.count(gt, pred) for gt in self.classes]
            for pred in self.classes
        ]

    def all_filenames(self) -> list[str]:
        """获取所有 cell 中的文件名（去重并排序）。"""
        seen: set[str] = set()
        for pred_name in self.classes:
            for gt_name in self.classes:
                for f in self._cells.get(pred_name, {}).get(gt_name, []):
                    if f:  # 跳过 from_numpy 产生的空占位符
                        seen.add(f)
        return sorted(seen)

    # ═══════════════════════════════════════════════════════
    # 逐类指标
    # ═══════════════════════════════════════════════════════

    def tp_count(self, cls: str) -> int:
        """真正例数 —— 对角线元素。"""
        return self.count(cls, cls)

    def fp_count(self, cls: str) -> int:
        """假正例数 —— 该行非对角线之和（预测为 cls 但实际不是）。"""
        return sum(self.count(gt, cls) for gt in self.classes) - self.tp_count(cls)

    def fn_count(self, cls: str) -> int:
        """假负例数 —— 该列非对角线之和（实际为 cls 但预测不是）。"""
        return sum(self.count(cls, pred) for pred in self.classes) - self.tp_count(cls)

    def precision(self, cls: str) -> float:
        """精确率 = TP / (TP + FP)。"""
        tp = self.tp_count(cls)
        denom = tp + self.fp_count(cls)
        return float(tp / denom) if denom > 0 else 0.0

    def recall(self, cls: str) -> float:
        """召回率 = TP / (TP + FN)。"""
        tp = self.tp_count(cls)
        denom = tp + self.fn_count(cls)
        return float(tp / denom) if denom > 0 else 0.0

    def f1(self, cls: str) -> float:
        """F1 分数。"""
        p = self.precision(cls)
        r = self.recall(cls)
        return float(2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    def accuracy(self) -> float:
        """整体准确率 = 对角线之和 / 总和。"""
        total = sum(
            self.count(gt, pred) for pred in self.classes for gt in self.classes
        )
        if total == 0:
            return 0.0
        correct = sum(self.tp_count(c) for c in self.classes)
        return float(correct / total)

    # ═══════════════════════════════════════════════════════
    # Key 工具（兼容数据库 / 筛选格式）
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def make_key(gt: str, pred: str) -> str:
        """构造 cell 的字符串 key。

        Returns:
            ``"T:{gt}-P:{pred}"``。
        """
        return f"T:{gt}-P:{pred}"

    @staticmethod
    def parse_key(key: str) -> tuple[str, str]:
        """解析 key，返回 (gt, pred)。"""
        rest = key[2:] if key.startswith("T:") else key
        gt, pred = rest.split("-P:", 1)
        return gt, pred

    def key_filenames(self, key: str) -> list[str]:
        """通过 key 获取文件名列表。

        Args:
            key: ``"T:gt-P:pred"`` 格式的字符串。

        Returns:
            文件名列表。
        """
        gt, pred = self.parse_key(key)
        return self.filenames(gt, pred)

    # ═══════════════════════════════════════════════════════
    # 内部工具
    # ═══════════════════════════════════════════════════════

    def _ensure_cell(self, pred: str, gt: str) -> None:
        """确保 cell 存在（惰性初始化）。"""
        if pred not in self._cells:
            self._cells[pred] = {}
        if gt not in self._cells[pred]:
            self._cells[pred][gt] = []
