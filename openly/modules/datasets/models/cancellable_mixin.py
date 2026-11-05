"""可取消数据集操作 Mixin —— 快照、协作取消与撤回。

宿主类（如 ``DatasetModel``）需提供：
- ``self.db``：``ImageDatabase``
- ``self._task_model``：任务模型（可为 None）
- ``get_img_info(filename)`` / ``get_image_full_path(info)``
"""

from __future__ import annotations

import asyncio
import shutil
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Callable

from openly.modules.datasets.contracts.ImageInfo import ImageInfo
from openly.modules.datasets.models.operation_journal import (
    OperationAborted,
    OperationCancelled,
    OperationJournal,
)
from openly.share import LOGGER, _run_in_thread
from openly.share.Pathes import PATHES


class CancellableOperationMixin:
    """耗时操作的取消 / 快照 / 撤回能力。

    数据库与 yaml 在 ``begin_cancellable`` 时整份备份；
    取消时先回滚磁盘文件，再覆盖恢复快照。
    """

    # 由宿主 ``__init__`` 初始化；此处仅作类型提示
    _cancel_check: Callable[[], bool] | None
    _abort_check: Callable[[], bool] | None
    _pause_check: Callable[[], bool] | None
    _journal: OperationJournal | None

    def _init_cancellable(self) -> None:
        """初始化可取消操作状态（宿主 ``__init__`` 中调用）。"""
        self._cancel_check = None
        self._abort_check = None
        self._pause_check = None
        self._journal = None

    # ═══════════════════════════════════════════════════════
    # 公开 API
    # ═══════════════════════════════════════════════════════

    def begin_cancellable(
        self,
        op: str,
        cancel_check: Callable[[], bool] | None = None,
        pause_check: Callable[[], bool] | None = None,
        snapshot: bool = True,
        abort_check: Callable[[], bool] | None = None,
    ) -> OperationJournal:
        """开始一次可取消操作，按需创建 DB/yaml 快照并返回 journal。

        Args:
            op: journal 操作名。
            cancel_check: 撤销检查回调（命中则回滚本次全部修改）。
            pause_check: 暂停检查回调。
            snapshot: 是否创建 DB/yaml 快照。默认 True；仅当操作完全不改动
                DB（如只写磁盘的导出）时才可传 False。
            abort_check: 中止检查回调（命中则停止但保留已完成部分）。
        """
        self._cancel_check = cancel_check
        self._abort_check = abort_check
        self._pause_check = pause_check
        self._journal = OperationJournal(op=op)
        if snapshot:
            self._journal.snapshot_dir = str(self._create_operation_snapshot())
        return self._journal

    async def commit_operation(self) -> None:
        """操作成功完成：提交软删除并清理快照。"""
        journal = self._journal
        if journal and journal.trash is not None:
            journal.trash.commit()
            journal.trash = None
        self._cleanup_operation_snapshot(journal)
        if journal is not None:
            journal.snapshot_dir = ""

    async def rollback_operation(self) -> None:
        """取消后：先恢复磁盘文件，再整库恢复 DB/yaml 快照。"""
        journal = self._journal
        if journal is None:
            return
        try:
            # ── 1. 磁盘侧回滚（在恢复 DB 之前，便于按当前路径定位文件）──
            if journal.op in ("delete_images", "delete_class") and journal.trash is not None:
                journal.trash.restore()
                journal.trash = None
                LOGGER.info(f"撤回删除：磁盘文件已恢复 op={journal.op}")

            elif journal.op in ("add", "import"):
                names = list(journal.imported_filenames or journal.added_filenames)
                if names:
                    await self._hard_delete_filenames(names)
                LOGGER.info(
                    f"撤回添加/导入：已删除新增文件 count={len(names)} "
                    f"classes={len(journal.added_class_names)}"
                )

            elif journal.op == "convert" and journal.convert_records:
                await self._revert_convert_files(journal.convert_records)
                LOGGER.info(
                    f"撤回划分转换：文件已移回 count={len(journal.convert_records)}"
                )

            elif journal.op == "export" and journal.exported_paths:
                for p in journal.exported_paths:
                    try:
                        Path(p).unlink(missing_ok=True)
                    except Exception:
                        LOGGER.exception(f"撤回导出文件失败 path={p}")
                LOGGER.info(f"撤回导出完成 count={len(journal.exported_paths)}")

            # ── 2. 整库恢复 DB + yaml ──
            await _run_in_thread(self._restore_operation_snapshot, journal)
            LOGGER.info(f"操作已撤回（快照恢复） op={journal.op}")
        except Exception:
            LOGGER.exception(f"rollback_operation 失败 op={journal.op}")
            raise
        finally:
            self._cleanup_operation_snapshot(journal)
            self._journal = None
            self._cancel_check = None
            self._abort_check = None
            self._pause_check = None

    def end_cancellable(self) -> None:
        """清理可取消操作状态（不执行 commit/rollback）。"""
        journal = self._journal
        if journal and journal.snapshot_dir and Path(journal.snapshot_dir).exists():
            LOGGER.warning(
                f"end_cancellable 时清理残留快照 dir={journal.snapshot_dir}"
            )
            self._cleanup_operation_snapshot(journal)
        self._journal = None
        self._cancel_check = None
        self._abort_check = None
        self._pause_check = None

    # ═══════════════════════════════════════════════════════
    # 检查点
    # ═══════════════════════════════════════════════════════

    def _should_cancel(self) -> bool:
        return bool(self._cancel_check and self._cancel_check())

    def _should_abort(self) -> bool:
        return bool(self._abort_check and self._abort_check())

    def _should_pause(self) -> bool:
        return bool(self._pause_check and self._pause_check())

    async def _checkpoint(self) -> None:
        """暂停等待确认，若已确认撤销或中止则抛出对应异常。"""
        while self._should_pause():
            await asyncio.sleep(0.05)
        self._raise_if_cancelled()

    def _raise_if_cancelled(self) -> None:
        """按用户选择抛出撤销（回滚）或中止（保留）异常。"""
        if self._should_cancel():
            raise OperationCancelled()
        if self._should_abort():
            raise OperationAborted()

    # ═══════════════════════════════════════════════════════
    # 快照
    # ═══════════════════════════════════════════════════════

    def _create_operation_snapshot(self) -> Path:
        """创建本次操作的 DB + yaml 快照目录。

        Returns:
            快照目录路径（内含 ``data.db``，以及可选的 ``dataset.yaml``）。
        """
        snap_dir = (
            PATHES.get_data_dir()
            / ".trash"
            / f"snap_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        )
        snap_dir.mkdir(parents=True, exist_ok=True)
        db_path = Path(self.db.db_path) if self.db.db_path else PATHES.get_database_path()
        snap_db = snap_dir / "data.db"
        try:
            src = sqlite3.connect(str(db_path), timeout=10)
            try:
                dst = sqlite3.connect(str(snap_db))
                try:
                    src.backup(dst)
                finally:
                    dst.close()
            finally:
                src.close()
        except Exception:
            LOGGER.exception(f"创建 DB 快照失败 path={db_path}")
            raise

        yaml_path = PATHES.get_dataset_yaml_path()
        if yaml_path.exists():
            try:
                shutil.copy2(str(yaml_path), str(snap_dir / "dataset.yaml"))
            except Exception:
                LOGGER.exception(f"创建 yaml 快照失败 path={yaml_path}")

        LOGGER.info(f"操作快照已创建 dir={snap_dir}")
        return snap_dir

    def _restore_operation_snapshot(self, journal: OperationJournal) -> None:
        """从快照恢复 database 与 dataset.yaml。"""
        snap_db = journal.db_snapshot_path
        if snap_db is None:
            LOGGER.warning("操作快照缺失，跳过 DB 恢复")
            return

        db_path = Path(self.db.db_path) if self.db.db_path else PATHES.get_database_path()
        try:
            conn = sqlite3.connect(str(db_path), timeout=10)
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                conn.close()
        except Exception:
            LOGGER.exception(f"DB checkpoint 失败 path={db_path}")

        try:
            shutil.copy2(str(snap_db), str(db_path))
            for suffix in ("-wal", "-shm"):
                side = Path(str(db_path) + suffix)
                if side.exists():
                    side.unlink(missing_ok=True)
            LOGGER.info(f"DB 已从快照恢复 path={db_path}")
        except Exception:
            LOGGER.exception(f"从快照恢复 DB 失败 path={db_path}")
            raise

        yaml_snap = journal.yaml_snapshot_path
        yaml_path = PATHES.get_dataset_yaml_path()
        if yaml_snap is not None:
            try:
                shutil.copy2(str(yaml_snap), str(yaml_path))
                if self._task_model is not None:
                    self._task_model.load_data()
                LOGGER.info(f"yaml 已从快照恢复 path={yaml_path}")
            except Exception:
                LOGGER.exception(f"从快照恢复 yaml 失败 path={yaml_path}")

    def _cleanup_operation_snapshot(self, journal: OperationJournal | None) -> None:
        """删除快照目录。"""
        if journal is None or not journal.snapshot_dir:
            return
        snap = Path(journal.snapshot_dir)
        try:
            if snap.exists():
                shutil.rmtree(snap, ignore_errors=True)
        except Exception:
            LOGGER.exception(f"清理操作快照失败 path={snap}")

    # ═══════════════════════════════════════════════════════
    # 磁盘侧回滚辅助
    # ═══════════════════════════════════════════════════════

    async def _revert_convert_files(
        self, records: list[tuple[str, str]],
    ) -> None:
        """仅将已转换文件移回原划分，不写 DB（随后由快照恢复）。"""
        for filename, old_tv in records:
            try:
                info = self.get_img_info(filename)
            except FileNotFoundError:
                continue
            self._align_train_val_with_disk(info)
            if info.train_val == old_tv:
                continue
            try:
                await _run_in_thread(self._task_model.change_image, info, old_tv)
            except Exception:
                LOGGER.exception(
                    f"撤回转换移回文件失败 filename={filename} to={old_tv}"
                )

    def _align_train_val_with_disk(self, info: ImageInfo) -> None:
        """若 DB 中的划分与磁盘实际位置不一致，校正 ``info.train_val``。"""
        if self._task_model is None:
            return
        current = self.get_image_full_path(info)
        if current.exists():
            return
        for tv in ("train", "val", "not_train"):
            if tv == info.train_val:
                continue
            probe = ImageInfo(
                filename=info.filename,
                train_val=tv,
                classes=info.classes,
            )
            path = self.get_image_full_path(probe)
            if path.exists():
                LOGGER.warning(
                    f"划分与磁盘不一致，已校正 filename={info.filename} "
                    f"db={info.train_val} disk={tv}"
                )
                info.train_val = tv
                return

    async def _hard_delete_filenames(self, filenames: list[str]) -> None:
        """永久删除指定文件名的图像与标签（用于撤回新增）。"""
        if not filenames:
            return
        rows = await _run_in_thread(self.db.query_images_by_filenames, filenames)
        infos = [ImageInfo.from_dict(r) for r in rows]
        for info in infos:
            try:
                await _run_in_thread(self._task_model.delete_image, info)
            except Exception:
                LOGGER.exception(f"硬删除图像失败 filename={info.filename}")
        await _run_in_thread(self.db.delete_images_batch, filenames)


__all__ = [
    "CancellableOperationMixin",
    "OperationAborted",
    "OperationCancelled",
    "OperationJournal",
]
