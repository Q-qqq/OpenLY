"""实验设置数据实体 —— ExperimentSettings。

定义单个实验的持久化配置字段。从 ``openly.core.settings`` 迁移至
实验模块 contracts 层。

纯数据合约，无外部依赖注入。路径计算通过显式传入 ``proj_root`` 完成。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openly.core.constants import __version__


@dataclass
class ExperimentSettings:
    """单个实验的持久化配置。

    纯数据字段（映射 SETTINGS.yaml）。路径由外部通过
    显式参数 ``proj_root`` 计算，不持有项目引用。
    """

    name: str = ""
    version: str = __version__
    time: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    save_time: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
    description: str = "暂无描述"
    confusion: list[str] = field(default_factory=list)
    slice: bool = False
    level: str = "初学者"

    # ── 字典式访问（过渡期兼容） ──

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        if hasattr(self, key):
            setattr(self, key, value)
        else:
            raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self):
        return self.__dataclass_fields__.keys()

    def values(self):
        return (getattr(self, k) for k in self.keys())

    def set_description(self, des: str) -> None:
        self.description = des

    # ── 路径计算（显式参数，无注入）────────────────────────

    def path_for(self, proj_root: str | Path) -> Path:
        """实验目录路径。

        Args:
            proj_root: 项目根目录路径。
        """
        return Path(proj_root) / "experiments" / self.name

    def loss_path_for(self, proj_root: str | Path) -> Path:
        return self.path_for(proj_root) / "metrics" / "loss.csv"

    def pr_path_for(self, proj_root: str | Path) -> Path:
        return self.path_for(proj_root) / "metrics" / "PR.csv"

    def map_path_for(self, proj_root: str | Path) -> Path:
        return self.path_for(proj_root) / "metrics" / "map.csv"

    def confusion_path_for(self, proj_root: str | Path) -> Path:
        return self.path_for(proj_root) / "metrics" / "Confusion_Matrix_Imfiles.yaml"

    def train_cfg_path_for(self, proj_root: str | Path) -> Path:
        return self.path_for(proj_root) / "cfgs" / "train_cfg.yaml"

    def val_cfg_path_for(self, proj_root: str | Path) -> Path:
        return self.path_for(proj_root) / "cfgs" / "val_cfg.yaml"

    def predict_cfg_path_for(self, proj_root: str | Path) -> Path:
        return self.path_for(proj_root) / "cfgs" / "predict_cfg.yaml"

    def get_pred_path_for(self, im_file: str | Path, proj_root: str | Path) -> Path:
        im_name = Path(im_file).stem
        return self.path_for(proj_root) / "labels" / f"{im_name}.txt"
