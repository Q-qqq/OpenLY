"""可取消数据集操作的内存 journal。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openly.modules.datasets.models.soft_trash import SoftTrash


class OperationCancelled(Exception):
    """用户确认撤销后抛出，由 ViewModel 捕获并走撤回路径。"""


class OperationAborted(Exception):
    """用户确认中止后抛出：停止后续处理，**已完成的修改保留**。

    与 ``OperationCancelled`` 的区别是**不回滚**——批量操作里用户可能
    只想停下，不想丢掉已经转好的那部分。
    """


@dataclass
class OperationJournal:
    """记录一次可取消操作中已完成的变更，供撤回使用。

    数据库侧统一靠 ``snapshot_dir`` 中的 ``data.db`` / ``dataset.yaml`` 快照恢复；
    本结构只保留磁盘侧回滚所需的文件级记录。
    """

    op: str = ""  # add / convert / tags / delete_images / delete_class / import / export
    # 快照目录：内含 data.db（必有）、dataset.yaml（若存在）
    snapshot_dir: str = ""
    added_filenames: list[str] = field(default_factory=list)
    added_class_names: list[str] = field(default_factory=list)
    # (filename, old_train_val) —— 仅用于把文件移回原划分
    convert_records: list[tuple[str, str]] = field(default_factory=list)
    exported_paths: list[str] = field(default_factory=list)
    trash: SoftTrash | None = None
    imported_filenames: list[str] = field(default_factory=list)

    @property
    def db_snapshot_path(self) -> Path | None:
        if not self.snapshot_dir:
            return None
        p = Path(self.snapshot_dir) / "data.db"
        return p if p.exists() else None

    @property
    def yaml_snapshot_path(self) -> Path | None:
        if not self.snapshot_dir:
            return None
        p = Path(self.snapshot_dir) / "dataset.yaml"
        return p if p.exists() else None
