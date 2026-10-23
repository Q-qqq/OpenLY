"""实验级预测结果数据库 —— 每实验一份 predictions.db。

由 Dataset 模块独占读写：训练侧通过 Signal 投递记录，Dataset 落库。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from openly.share import LOGGER


class ExperimentPredDatabase:
    """实验预测/指标 SQLite 库（纯 Python，无 Qt 依赖）。

    表 ``predictions`` 以 ``filename`` 为主键，按实验目录隔离。
    """

    def __init__(self, db_path: str | Path = "") -> None:
        self.db_path: str = str(db_path) if db_path else ""
        self._write_lock = threading.Lock()
        if self.db_path:
            self.ensure_schema()

    def set_db_path(self, db_path: str | Path) -> None:
        """设置数据库路径并确保表结构存在。"""
        self.db_path = str(db_path) if db_path else ""
        if self.db_path:
            self.ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        """创建带超时的数据库连接。"""
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def ensure_schema(self) -> None:
        """创建 predictions 表及索引（如尚不存在）。"""
        if not self.db_path:
            return
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            c = conn.cursor()
            c.execute("PRAGMA journal_mode=WAL")
            c.execute(
                """CREATE TABLE IF NOT EXISTS predictions (
                      filename   TEXT PRIMARY KEY,
                      task       TEXT NOT NULL DEFAULT '',
                      yolo_lines TEXT,
                      classify   TEXT,
                      pred_cls   TEXT NOT NULL DEFAULT '',
                      tp         INTEGER NOT NULL DEFAULT 0,
                      fp         INTEGER NOT NULL DEFAULT 0,
                      fn         INTEGER NOT NULL DEFAULT 0
                  )"""
            )
            c.execute(
                "CREATE INDEX IF NOT EXISTS idx_pred_cls ON predictions(pred_cls)"
            )
            conn.commit()
        except sqlite3.Error:
            LOGGER.exception(f"初始化实验预测库失败 path={self.db_path}")
        finally:
            conn.close()

    def upsert_predictions(self, records: dict[str, dict[str, Any]]) -> int:
        """按 filename upsert 预测几何与 pred_cls（不覆盖已有 tp/fp/fn）。

        Args:
            records: {filename: {task, yolo_lines, classify, pred_cls}}。

        Returns:
            成功写入的行数。
        """
        if not records or not self.db_path:
            return 0
        self.ensure_schema()
        with self._write_lock:
            conn = self._connect()
            try:
                c = conn.cursor()
                updated = 0
                for filename, vals in records.items():
                    yolo_lines = vals.get("yolo_lines")
                    if yolo_lines is not None and not isinstance(yolo_lines, str):
                        yolo_lines = json.dumps(yolo_lines, ensure_ascii=False)
                    classify = vals.get("classify")
                    if classify is None:
                        classify = None
                    else:
                        classify = str(classify)
                    c.execute(
                        """INSERT INTO predictions
                               (filename, task, yolo_lines, classify, pred_cls)
                           VALUES (?, ?, ?, ?, ?)
                           ON CONFLICT(filename) DO UPDATE SET
                               task = excluded.task,
                               yolo_lines = excluded.yolo_lines,
                               classify = excluded.classify,
                               pred_cls = excluded.pred_cls
                        """,
                        (
                            filename,
                            str(vals.get("task", "") or ""),
                            yolo_lines,
                            classify,
                            str(vals.get("pred_cls", "") or ""),
                        ),
                    )
                    updated += c.rowcount
                conn.commit()
                if updated:
                    LOGGER.info(
                        f"实验预测库 upsert 预测完成 updated={updated} "
                        f"path={self.db_path}"
                    )
                return updated
            except sqlite3.Error:
                LOGGER.exception(
                    f"实验预测库 upsert 预测失败 count={len(records)} "
                    f"path={self.db_path}"
                )
                return 0
            finally:
                conn.close()

    def upsert_metrics(self, metrics: dict[str, dict[str, int]]) -> int:
        """按 filename upsert tp/fp/fn（不覆盖已有几何 / pred_cls）。

        Args:
            metrics: {filename: {tp, fp, fn}}。

        Returns:
            成功写入的行数。
        """
        if not metrics or not self.db_path:
            return 0
        self.ensure_schema()
        with self._write_lock:
            conn = self._connect()
            try:
                c = conn.cursor()
                updated = 0
                for filename, vals in metrics.items():
                    tp = int(vals.get("tp", 0) or 0)
                    fp = int(vals.get("fp", 0) or 0)
                    fn = int(vals.get("fn", 0) or 0)
                    c.execute(
                        """INSERT INTO predictions (filename, tp, fp, fn)
                           VALUES (?, ?, ?, ?)
                           ON CONFLICT(filename) DO UPDATE SET
                               tp = excluded.tp,
                               fp = excluded.fp,
                               fn = excluded.fn
                        """,
                        (filename, tp, fp, fn),
                    )
                    updated += c.rowcount
                conn.commit()
                if updated:
                    LOGGER.info(
                        f"实验预测库 upsert 指标完成 updated={updated} "
                        f"path={self.db_path}"
                    )
                return updated
            except sqlite3.Error:
                LOGGER.exception(
                    f"实验预测库 upsert 指标失败 count={len(metrics)} "
                    f"path={self.db_path}"
                )
                return 0
            finally:
                conn.close()

    def get_prediction(self, filename: str) -> dict[str, Any] | None:
        """按文件名读取一条预测记录。

        Args:
            filename: 图像文件名（basename）。

        Returns:
            记录字典；不存在时返回 None。
            ``yolo_lines`` 已解析为 ``list[str] | None``。
        """
        if not self.db_path or not filename:
            return None
        if not Path(self.db_path).is_file():
            return None
        conn = self._connect()
        try:
            c = conn.cursor()
            c.execute(
                "SELECT filename, task, yolo_lines, classify, pred_cls, tp, fp, fn "
                "FROM predictions WHERE filename = ?",
                (filename,),
            )
            row = c.fetchone()
            if row is None:
                return None
            yolo_raw = row[2]
            yolo_lines: list[str] | None = None
            if yolo_raw:
                try:
                    parsed = json.loads(yolo_raw)
                    if isinstance(parsed, list):
                        yolo_lines = [str(x) for x in parsed]
                except (json.JSONDecodeError, TypeError):
                    LOGGER.warning(
                        f"预测 yolo_lines JSON 无效 filename={filename}"
                    )
            return {
                "filename": row[0],
                "task": row[1] or "",
                "yolo_lines": yolo_lines,
                "classify": row[3],
                "pred_cls": row[4] or "",
                "tp": int(row[5] or 0),
                "fp": int(row[6] or 0),
                "fn": int(row[7] or 0),
            }
        except sqlite3.Error:
            LOGGER.exception(f"读取实验预测失败 filename={filename}")
            return None
        finally:
            conn.close()
