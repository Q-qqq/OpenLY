"""训练指标管理器 —— 训练指标数据的存储与持久化。

TrainModel 组合本类管理全部指标数据（损失、验证曲线、摘要、混淆矩阵）。
本类为纯 Python 类（无 Qt 依赖），仅负责内存数据与 CSV/JSON 持久化。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from openly.share import LOGGER
from openly.share.Pathes import PATHES


class MetricsModel:
    """训练指标管理器。

    管理以下数据：

    - 训练损失：train_loss.csv，每 epoch 一行追加
    - 验证损失：val_loss.csv，每 epoch 一行追加
    - 验证指标曲线：val_curve.csv，嵌套有序列表整文件重写
      （``{"map": {...}, "precision": {...}, "recall": {...},
      "accuracy": {...}, "miou": {...},
      "rates": {"overkill_rate": [...], "miss_rate": [...]}}``）
    - 摘要：val_metrics.json，仅最后 epoch、train、val 三条目
    - 混淆矩阵：仅存内存，随摘要条目持久化
    """

    # 曲线类别（除 rates 外均从 raw metrics 键名分流）
    CURVE_CATEGORIES: tuple[str, ...] = (
        "map", "precision", "recall", "accuracy", "miou", "rates",
    )

    def __init__(self) -> None:
        self._loss: dict[int, dict[str, float]] = {}       # {epoch: {loss_name: value}}
        self._val_loss: dict[int, dict[str, float]] = {}   # {epoch: {val/loss_name: value}}
        self._metrics: dict[str, dict[str, list]] = {}  # {类别: {指标名: [按验证顺序的值]}}，缺失补 None
        self._curve_points: int = 0  # 曲线点数量（每类内所有列表等长）
        self._val_metrics_summary: dict[str, dict] = {}  # val_metrics.json 摘要（最后 epoch + train/val）
        self._confusion: dict[str, Any] = {
            "names": [],        # 类别名称列表
            "matrix": [],       # 混淆矩阵（二维列表）
        }

    # ═══════════════════════════════════════════════════════
    # 属性
    # ═══════════════════════════════════════════════════════

    @property
    def loss(self) -> dict[int, dict[str, float]]:
        """各 epoch 的训练损失数据。{epoch: {loss_name: value, ...}}"""
        return self._loss

    @property
    def val_loss(self) -> dict[int, dict[str, float]]:
        """各 epoch 的验证损失数据。{epoch: {val/loss_name: value, ...}}"""
        return self._val_loss

    @property
    def metrics(self) -> dict[str, dict[str, list]]:
        """当前验证指标曲线数据。

        按类别分组，每类为 指标名 → 按验证顺序的值列表：
        ``{"map": {"metrics/mAP50(B)": [0.1, 0.3]}, "precision": {...},
        "recall": {...}, "accuracy": {...}, "miou": {...},
        "rates": {"overkill_rate": [...], "miss_rate": [...]}}``。

        每类内所有列表等长（``_curve_points``），本轮缺失的指标补 None；
        仅训练中验证写入，独立验证（split 键）不进入曲线。
        """
        return self._metrics

    @property
    def curve_points(self) -> int:
        """曲线点数量（每个指标列表的长度）。"""
        return self._curve_points

    @property
    def val_metrics_summary(self) -> dict[str, dict]:
        """val_metrics.json 摘要数据（仅最后 epoch、train、val 三条目）。

        键为 epoch 数字字符串或 split 名称（"train" / "val"），
        值为 ``build_val_metrics_dict`` 返回的完整指标条目。
        """
        return self._val_metrics_summary

    @property
    def confusion(self) -> dict[str, Any]:
        """当前混淆矩阵数据。

        Returns:
            {
                "names": [类别名称列表],
                "matrix": [[...], ...],  # 混淆矩阵二维列表
            }
        """
        return self._confusion

    # ═══════════════════════════════════════════════════════
    # 清空
    # ═══════════════════════════════════════════════════════

    def clear(self) -> None:
        """清空所有历史指标数据（内存 + 文件）。

        在训练开始时调用，确保新训练不会混入旧数据。
        """
        self._loss = {}
        self._val_loss = {}
        self._metrics = {}
        self._curve_points = 0
        self._val_metrics_summary = {}
        self._confusion = {"names": [], "matrix": []}

        for path in (PATHES.get_train_loss_path(), PATHES.get_val_loss_path(),
                     PATHES.get_val_metrics_path(), PATHES.get_val_curve_path()):
            try:
                if path.exists():
                    path.unlink()
                    LOGGER.info(f"已删除旧指标文件 path={path}")
            except Exception:
                LOGGER.exception(f"删除旧指标文件失败 path={path}")

    # ═══════════════════════════════════════════════════════
    # 加载
    # ═══════════════════════════════════════════════════════

    def load_loss(self) -> None:
        """从 train_loss.csv 加载历史训练损失。"""
        path = PATHES.get_train_loss_path()
        self._loss = self._load_csv_to_dict(path)
        if self._loss:
            LOGGER.info(f"训练损失加载完成 epochs={len(self._loss)} path={path}")

    def load_val_loss(self) -> None:
        """从 val_loss.csv 加载历史验证损失。"""
        path = PATHES.get_val_loss_path()
        self._val_loss = self._load_csv_to_dict(path)
        if self._val_loss:
            LOGGER.info(f"验证损失加载完成 epochs={len(self._val_loss)} path={path}")

    def load_val_metrics(self) -> None:
        """加载历史验证指标：曲线（val_curve.csv）+ 摘要（val_metrics.json）。

        曲线按验证顺序存入嵌套有序列表；摘要仅含最后 epoch 与 train/val split 条目。
        """
        from openly.share.file_io.json_io import read_json

        # ── 曲线：从 CSV 读入嵌套有序列表 ──
        self._load_val_curve_csv()

        # ── 摘要：从 JSON 读入 ──
        path = PATHES.get_val_metrics_path()
        summary: dict[str, dict] = {}
        if path.exists():
            try:
                loaded = read_json(path)
                if isinstance(loaded, dict):
                    summary = loaded
            except Exception:
                LOGGER.exception(f"加载验证指标摘要失败 path={path}")

        self._val_metrics_summary = summary

        # ── 混淆矩阵：取摘要中含混淆矩阵的条目 ──
        for entry in summary.values():
            confusion = entry.get("confusion")
            if confusion:
                self._confusion = confusion

        if self._metrics or summary:
            LOGGER.info(
                f"验证指标加载完成 curve_points={self._curve_points} "
                f"summary_entries={len(summary)} path={path}"
            )

    @staticmethod
    def _metric_category(col: str) -> str | None:
        """按列名分流指标类别。

        Args:
            col: CSV 列名（指标名）。

        Returns:
            类别名（map / precision / recall / accuracy / miou / rates），
            无法识别的列返回 None（加载时忽略）。
        """
        lower = col.lower()
        if lower in ("overkill_rate", "miss_rate"):
            return "rates"
        if "map" in lower:
            return "map"
        if "precision" in lower:
            return "precision"
        if "recall" in lower:
            return "recall"
        if "accuracy" in lower:
            return "accuracy"
        if "miou" in lower or "pixel_acc" in lower:
            return "miou"
        return None

    @classmethod
    def split_raw_metrics(cls, raw_metrics: dict[str, Any]) -> dict[str, dict[str, float]]:
        """将 raw metrics 按类别拆分为曲线/摘要子字典。

        Args:
            raw_metrics: ultralytics ``results_dict`` 或同类指标字典。

        Returns:
            各类别 → {指标名: 值}；不含 rates（由过杀/漏检单独写入）。
        """
        result: dict[str, dict[str, float]] = {
            c: {} for c in cls.CURVE_CATEGORIES if c != "rates"
        }
        for key, value in raw_metrics.items():
            if key == "fitness":
                continue
            category = cls._metric_category(key)
            if category is None or category == "rates":
                continue
            try:
                result[category][key] = float(value)
            except (TypeError, ValueError):
                continue
        return result

    def _load_val_curve_csv(self) -> None:
        """从 val_curve.csv 读取验证指标曲线，填充嵌套有序列表。

        列 = 指标名，按名称分流到 map / precision / recall / rates 类别，
        每列的值按验证顺序排列；空单元格（"" / None）转为 None 占位。
        """
        from openly.share.file_io.csv_io import read_csv

        path = PATHES.get_val_curve_path()
        try:
            raw = read_csv(path)
        except Exception:
            LOGGER.exception(f"读取验证指标曲线 CSV 失败 path={path}")
            return
        if not raw:
            return

        try:
            for col, values in raw.items():
                category = self._metric_category(col)
                if category is None:
                    continue  # 未知列（如旧格式的 epoch 列）不进入曲线
                self._metrics.setdefault(category, {})[col] = [
                    float(v) if v not in ("", None) else None for v in values
                ]
            self._curve_points = max(
                (len(v) for c in self._metrics.values() for v in c.values()),
                default=0,
            )
        except Exception:
            LOGGER.exception(f"解析验证指标曲线 CSV 失败 path={path}")

        if self._metrics:
            LOGGER.info(f"验证指标曲线加载完成 points={self._curve_points} path={path}")

    @staticmethod
    def _load_csv_to_dict(path: Path) -> dict[int, dict[str, float]]:
        """读取 CSV 文件并转为 {epoch: {col: value}} 结构。

        Args:
            path: CSV 文件路径。

        Returns:
            epoch → 指标字典的映射。文件不存在时返回空字典。
        """
        from openly.share.file_io.csv_io import read_csv

        try:
            raw = read_csv(path)
        except Exception:
            LOGGER.exception(f"读取 CSV 失败 path={path}")
            return {}
        if not raw or "epoch" not in raw:
            return {}

        result: dict[int, dict[str, float]] = {}
        epochs = raw["epoch"]
        for col_name, values in raw.items():
            if col_name == "epoch":
                continue
            for i, epoch_str in enumerate(epochs):
                epoch = int(float(epoch_str))
                if epoch not in result:
                    result[epoch] = {}
                result[epoch][col_name] = float(values[i])
        return result

    # ═══════════════════════════════════════════════════════
    # 更新
    # ═══════════════════════════════════════════════════════

    def update_loss(self, epoch: int, raw_metrics: dict) -> None:
        """提取 loss 分量，更新内存并持久化到 train_loss.csv。

        Args:
            epoch: 当前 epoch 编号。
            raw_metrics: 原始指标字典（训练时来自 trainer）。
        """
        loss_data = {k: v for k, v in raw_metrics.items()
                     if "loss" in k.lower()}
        if loss_data:
            self._loss[epoch] = loss_data
            self._save_train_loss_csv(epoch, loss_data)

    def update_val_loss(self, epoch: int, loss_data: dict) -> None:
        """更新验证损失内存 dict 并持久化到 val_loss.csv。

        与 ``update_loss`` 平行的验证损失专用路径，
        训练中验证完成时由 ``_cb_val_end`` 调用。

        Args:
            epoch: 当前 epoch 编号。
            loss_data: val/loss 分量字典 {val/loss_name: value}。
        """
        self._val_loss[epoch] = loss_data
        self._save_val_loss_csv(epoch, loss_data)

    def update_metrics(self, raw_metrics: dict, overkill_rate: float, miss_rate: float) -> None:
        """提取各任务主指标与过杀/漏检率，追加到曲线有序列表。

        更新后立即将曲线整文件持久化到 val_curve.csv，
        保证内存曲线与磁盘文件一致。

        Args:
            raw_metrics: 原始指标字典（detect: mAP/P/R；classify: accuracy；
                semantic: mIoU/pixel_acc）。
            overkill_rate: 过杀率（0~1）。
            miss_rate: 漏检率（0~1）。
        """
        round_data = self.split_raw_metrics(raw_metrics)
        round_data["rates"] = {
            "overkill_rate": overkill_rate,
            "miss_rate": miss_rate,
        }
        for category, data in round_data.items():
            series = self._metrics.setdefault(category, {})
            # 新出现的指标：先补 None 对齐既有曲线点
            for name, value in data.items():
                if name not in series:
                    series[name] = [None] * self._curve_points
                series[name].append(value)
            # 本轮未出现的旧指标：补 None 保持等长
            for name, values in series.items():
                if len(values) == self._curve_points:
                    values.append(None)
        self._curve_points += 1
        self._save_val_curve_csv()

    def update_confusion(self, names: list[str], matrix: list) -> None:
        """更新混淆矩阵，仅更新内存。

        持久化由 ``save_val_metrics`` 统一完成。

        Args:
            names: 类别名称列表。
            matrix: 混淆矩阵数据（list[list[int/float]]）。
        """
        self._confusion = {"names": names, "matrix": matrix}

    # ═══════════════════════════════════════════════════════
    # 持久化
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def _save_train_loss_csv(epoch: int, loss_data: dict) -> None:
        """将训练损失追加写入 train_loss.csv。

        Args:
            epoch: 当前 epoch 编号。
            loss_data: loss 分量字典 {loss_name: value}。
        """
        from openly.share.file_io.csv_io import write_csv
        path = PATHES.get_train_loss_path()
        try:
            write_csv(path, {"epoch": epoch, **loss_data})
        except Exception:
            LOGGER.exception(f"保存训练损失 CSV 失败 epoch={epoch} path={path}")

    @staticmethod
    def _save_val_loss_csv(epoch: int, loss_data: dict) -> None:
        """将验证损失追加写入 val_loss.csv。

        Args:
            epoch: 当前 epoch 编号。
            loss_data: val/loss 分量字典 {val/loss_name: value}。
        """
        from openly.share.file_io.csv_io import write_csv
        path = PATHES.get_val_loss_path()
        try:
            write_csv(path, {"epoch": epoch, **loss_data})
        except Exception:
            LOGGER.exception(f"保存验证损失 CSV 失败 epoch={epoch} path={path}")

    def save_val_metrics(self, key: int | str, data: dict) -> None:
        """将一次验证的指标摘要持久化到 val_metrics.json。

        曲线数据（val_curve.csv）由 ``update_metrics`` 自行持久化。

        - 训练中验证（key 为 epoch int）：仅保留最后 epoch、train、val 三条目
          （数值键只保留最新一个，旧 epoch 条目被移除）
        - 独立验证（key 为 split str）：仅更新对应 split 条目

        Args:
            key: 索引键 —— 训练中验证为 epoch 编号，独立验证为 split 名称。
            data: ``build_val_metrics_dict`` 返回的统一指标字典。
        """
        from openly.share.file_io.json_io import read_json, write_json

        # ── 摘要 JSON：读取 → 裁剪 → 写入 ──
        path = PATHES.get_val_metrics_path()
        all_metrics: dict[str, dict] = {}
        if path.exists():
            try:
                loaded = read_json(path)
                if isinstance(loaded, dict):
                    all_metrics = loaded
            except Exception:
                LOGGER.exception(f"读取 val_metrics.json 失败，将覆盖 path={path}")
        if isinstance(key, int):
            # 移除旧 epoch 条目，仅保留最新 epoch + split 条目
            all_metrics = {k: v for k, v in all_metrics.items() if not str(k).isdigit()}
        all_metrics[str(key)] = data
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, all_metrics)
        except Exception:
            LOGGER.exception(f"保存验证指标 JSON 失败 key={key} path={path}")

    def _save_val_curve_csv(self) -> None:
        """将内存中的验证指标有序列表整文件重写为 val_curve.csv。

        列 = 各指标名（并集，首次出现顺序），第 i 行 = 第 i 次验证的各指标值，
        缺失单元格写空字符串。
        """
        from openly.share.file_io.csv_io import write_csv_all

        rows: list[dict] = []
        for i in range(self._curve_points):
            row: dict[str, Any] = {}
            for category in self._metrics.values():
                for name, values in category.items():
                    row[name] = values[i] if i < len(values) and values[i] is not None else ""
            rows.append(row)
        if not rows:
            return
        try:
            write_csv_all(PATHES.get_val_curve_path(), rows)
        except Exception:
            LOGGER.exception(f"保存验证指标曲线 CSV 失败 path={PATHES.get_val_curve_path()}")

    # ═══════════════════════════════════════════════════════
    # 统一指标构建
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def build_val_metrics_dict(
        epoch: int,
        split: str,
        metrics_dict: dict[str, Any],
        confusion: dict[str, Any] | None,
        overkill_rate: float = 0.0,
        miss_rate: float = 0.0,
    ) -> dict[str, Any]:
        """用验证器返回的实时数据构建统一指标字典。

        由 ``_cb_val_end`` 调用，数据来自 validator 而非存储。

        Args:
            epoch: 当前 epoch 编号。
            split: 数据集划分（"train" / "val" / "test"）。
            metrics_dict: ``_metrics_obj_to_dict`` 返回的原始指标字典。
            confusion: 混淆矩阵 {"names": [...], "matrix": [[...]]} 或 None。
            overkill_rate: 过杀率（FP>0 图像占比）。
            miss_rate: 漏检率（FN>0 图像占比）。

        Returns:
            统一指标字典，VM 层追加 ``is_training`` 后转发给 View。
        """
        cats = MetricsModel.split_raw_metrics(metrics_dict)
        map_data = cats["map"]
        precision_data = cats["precision"]
        recall_data = cats["recall"]
        accuracy_data = cats["accuracy"]
        miou_data = cats["miou"]

        # ── 标量提取 ──
        def _scalar(d: dict) -> float:
            if not d:
                return 0.0
            return sum(d.values()) / len(d)

        def _get(d: dict, *keys: str) -> float:
            for key in keys:
                if key in d:
                    return float(d[key])
            return 0.0

        p = _scalar(precision_data)
        r = _scalar(recall_data)
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        top1 = _get(accuracy_data, "metrics/accuracy_top1")
        top5 = _get(accuracy_data, "metrics/accuracy_top5")
        miou_scalar = _get(miou_data, "metrics/mIoU")
        pixel_acc = _get(miou_data, "metrics/pixel_acc")

        return {
            "epoch":            epoch,
            "split":            split,
            "map":              map_data or None,
            "map_scalar":       _scalar(map_data),
            "precision":        precision_data or None,
            "precision_scalar": p,
            "recall":           recall_data or None,
            "recall_scalar":    r,
            "f1":               f1,
            "accuracy":         accuracy_data or None,
            "accuracy_top1":    top1,
            "accuracy_top5":    top5,
            "miou":             miou_data or None,
            "miou_scalar":      miou_scalar,
            "pixel_acc_scalar": pixel_acc,
            "overkill_rate":    overkill_rate,
            "miss_rate":        miss_rate,
            "confusion":        confusion,
            "raw":              metrics_dict,
        }
