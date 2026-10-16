"""图像元数据数据库模块 —— 纯 Python SQLite 封装。

从 ``APP.Data.data_db.ImageDataDB(QObject)`` 迁移，移除 QObject 基类。
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any

from openly.share import LOGGER


class ImageDatabase:
    """图像元数据的 SQLite 数据库（纯 Python，无 Qt 依赖）。

    管理 IMAGES 表及其 CRUD 操作和查询。
    """

    def __init__(self, db_path: str | Path = "") -> None:
        self.db_path: str = str(db_path) if db_path else ""
        self._write_lock = threading.Lock()  # SQLite 只允许一个写者，写操作需互斥
        if self.db_path:
            self._init_db()

    def set_db_path(self, db_path: str | Path) -> None:
        """设置数据库路径并初始化表结构。"""
        self.db_path = str(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        """创建带超时的数据库连接（支持并发）。"""
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_db(self) -> None:
        """创建 IMAGES 表及索引（如尚不存在）。"""
        if not self.db_path:
            return
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        c = conn.cursor()
        c.execute("PRAGMA journal_mode=WAL")  # WAL 模式支持并发读写
        c.execute("PRAGMA auto_vacuum = FULL")
        c.execute(
            """CREATE TABLE IF NOT EXISTS IMAGES(
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  filename TEXT UNIQUE NOT NULL,
                  last_modified REAL,
                  width INTEGER,
                  height INTEGER,
                  classes TEXT DEFAULT 'not_train',
                  train_val TEXT,
                  tags TEXT,
                  added_date REAL,
                  tp INTEGER DEFAULT 0,
                  fp INTEGER DEFAULT 0,
                  fn INTEGER DEFAULT 0,
                  pred_cls TEXT DEFAULT ''
                  )"""
        )
        for idx in ("filename", "classes", "train_val", "tags", "added_date"):
            c.execute(f"CREATE INDEX IF NOT EXISTS idx_{idx} ON images ({idx})")

        # ── 迁移：为旧数据库添加 tp/fp/fn/pred_cls 列 ──
        for col, col_type in [
            ("tp", "INTEGER DEFAULT 0"),
            ("fp", "INTEGER DEFAULT 0"),
            ("fn", "INTEGER DEFAULT 0"),
            ("pred_cls", "TEXT DEFAULT ''"),
        ]:
            try:
                c.execute(f"ALTER TABLE images ADD COLUMN {col} {col_type}")
            except sqlite3.OperationalError:
                pass  # 列已存在，忽略

        conn.commit()
        conn.close()

    # ── 图像 CRUD ──

    def add_image(
        self,
        filename: str,
        width: int,
        height: int,
        last_modified: float,
        classes: str,
        train_val: str,
        tags: str,
        added_date: float,
    ) -> int | None:
        """添加或更新图像记录。以 filename 为唯一键。"""
        with self._write_lock:
            conn = self._connect()
            c = conn.cursor()

            fields = [
                ("filename", filename),
                ("width", width),
                ("height", height),
                ("last_modified", last_modified),
                ("classes", classes),
                ("train_val", train_val),
                ("tags", tags),
                ("added_date", added_date),
            ]
            cols = [f[0] for f in fields]
            vals = [f[1] for f in fields]

            try:
                placeholders = ", ".join(["?" for _ in vals])
                c.execute(f"INSERT INTO IMAGES ({', '.join(cols)}) VALUES ({placeholders})", vals)
                image_id = c.lastrowid
                conn.commit()
                return image_id
            except sqlite3.IntegrityError:
                c.execute("SELECT id FROM images WHERE filename = ?", (filename,))
                row = c.fetchone()
                if row is not None:
                    image_id = row[0]
                    set_clause = ", ".join(f"{f[0]} = ?" for f in fields)
                    c.execute(f"UPDATE images SET {set_clause} WHERE filename = ?", vals + [filename])
                    conn.commit()
                    return image_id
                raise
            finally:
                conn.close()

    def change_image(
        self,
        old_filename: str,
        filename: str,
        width: int,
        height: int,
        last_modified: float,
        classes: str,
        train_val: str,
        tags: str,
        added_date: float,
    ) -> int | None:
        """修改或插入图像记录。以 filename 为唯一键。"""
        with self._write_lock:
            conn = self._connect()
            c = conn.cursor()
            try:
                c.execute("SELECT id FROM images WHERE filename = ?", (old_filename,))
                result = c.fetchone()

                fields = [
                    ("filename", filename),
                    ("width", width),
                    ("height", height),
                    ("last_modified", last_modified),
                    ("classes", classes),
                    ("train_val", train_val),
                    ("tags", tags),
                    ("added_date", added_date),
                ]

                if result:
                    set_clause = ", ".join(f"{f[0]} = ?" for f in fields)
                    vals = [f[1] for f in fields]
                    c.execute(f"UPDATE images SET {set_clause} WHERE filename = ?", vals + [old_filename])
                    conn.commit()
                    c.execute("SELECT id FROM images WHERE filename = ?", (filename,))
                    return c.fetchone()[0]
                else:
                    cols = [f[0] for f in fields]
                    vals = [f[1] for f in fields]
                    placeholders = ", ".join(["?" for _ in vals])
                    c.execute(f"INSERT INTO images ({', '.join(cols)}) VALUES ({placeholders})", vals)
                    conn.commit()
                    return c.lastrowid
            except Exception:
                LOGGER.exception(f"更新或插入图像记录失败 filename={filename}")
                return None
            finally:
                conn.close()

    def delete_image(self, filename: str) -> bool:
        """删除指定文件名的图像记录。"""
        with self._write_lock:
            conn = self._connect()
            try:
                c = conn.cursor()
                c.execute("DELETE FROM images WHERE filename = ?", (filename,))
                conn.commit()
                return c.rowcount > 0
            except sqlite3.Error:
                LOGGER.exception(f"删除图像记录失败 filename={filename}")
                return False
            finally:
                conn.close()

    # ── 查询 ──

    def query_images(
        self,
        conditions: str = "",
        start_row: int = 0,
        load_count: int = 1_000_000_000,
        params: tuple = (),
    ) -> list[dict]:
        """查询图像记录，返回字典列表。

        Args:
            conditions: SQL WHERE 片段（含 ``WHERE`` 关键字，可为空）。
            start_row: 分页起始行。
            load_count: 最大返回行数。
            params: 与 ``conditions`` 中 ``?`` 对应的绑定参数。
        """
        conn = self._connect()
        c = conn.cursor()
        c.execute("PRAGMA table_info(images)")
        col_names = [col[1] for col in c.fetchall()]
        query = (
            f"SELECT {', '.join(col_names)} FROM images {conditions} "
            f"ORDER BY added_date DESC LIMIT ? OFFSET ?"
        )
        c.execute(query, (*params, load_count, start_row))
        rows = []
        for row in c.fetchall():
            rows.append({col_names[i]: row[i] for i in range(len(col_names))})
        conn.close()
        return rows

    def query_import_dates(self) -> list[str]:
        """返回样本导入日期（本地日历日）的去重列表，新的在前。"""
        conn = self._connect()
        try:
            c = conn.cursor()
            c.execute(
                "SELECT DISTINCT date(datetime(added_date, 'unixepoch', 'localtime')) "
                "FROM images WHERE added_date > 0 ORDER BY 1 DESC"
            )
            return [row[0] for row in c.fetchall() if row[0]]
        except sqlite3.Error:
            LOGGER.exception("查询导入日期失败")
            return []
        finally:
            conn.close()

    def query_count(self, conditions: str = "", params: tuple = ()) -> int:
        """查询符合条件的记录总数。"""
        conn = self._connect()
        c = conn.cursor()
        c.execute(f"SELECT COUNT(*) FROM images {conditions}", params)
        count = c.fetchone()[0]
        conn.close()
        return count

    # ── 更新 ──

    def update_tag(self, filename: str, tag: str) -> bool:
        """更新图像的标签。"""
        with self._write_lock:
            conn = self._connect()
            try:
                c = conn.cursor()
                c.execute("UPDATE images SET tags = ? WHERE filename = ?", (tag, filename))
                conn.commit()
                return c.rowcount > 0
            except sqlite3.Error:
                LOGGER.exception(f"更新标签失败 filename={filename} tag={tag}")
                return False
            finally:
                conn.close()

    def update_classes(self, filename: str, classes: str) -> bool:
        """更新图像的类别字段。

        Args:
            filename: 图像文件名。
            classes: 逗号分隔的类别索引字符串（末尾带逗号）。

        Returns:
            成功更新返回 True，否则返回 False。
        """
        with self._write_lock:
            conn = self._connect()
            try:
                c = conn.cursor()
                c.execute("UPDATE images SET classes = ? WHERE filename = ?", (classes, filename))
                conn.commit()
                return c.rowcount > 0
            except sqlite3.Error:
                LOGGER.exception(f"更新类别失败 filename={filename} classes={classes}")
                return False
            finally:
                conn.close()

    # ── 批量操作（单连接 + 单事务，消除 N 次 connect/commit 开销）──

    def add_images_batch(self, images: list[dict[str, Any]]) -> None:
        """批量添加图像记录，单事务 ``executemany`` 执行。

        以 filename 为唯一键，已存在的记录被忽略（INSERT OR IGNORE）。

        Args:
            images: 图像字典列表，每个字典包含所有数据库列的值。
        """
        if not images:
            return
        with self._write_lock:
            conn = self._connect()
            try:
                c = conn.cursor()
                cols = list(images[0].keys())
                placeholders = ", ".join(["?" for _ in cols])
                sql = f"INSERT OR IGNORE INTO images ({', '.join(cols)}) VALUES ({placeholders})"
                rows = [tuple(img.get(col, "") for col in cols) for img in images]
                c.executemany(sql, rows)
                conn.commit()
                LOGGER.info(f"批量添加图像记录完成 count={len(images)}")
            except sqlite3.Error:
                LOGGER.exception(f"批量添加图像记录失败 count={len(images)}")
                raise
            finally:
                conn.close()

    def update_images_batch(self, updates: list[dict[str, Any]]) -> None:
        """批量更新图像记录，单事务执行。

        每条记录须包含 ``old_filename`` 字段标识目标行，
        其余字段为要更新的列值。单次 commit 消除 fsync 开销。

        Args:
            updates: 更新字典列表，每个字典含 old_filename 及要更新的字段。
        """
        if not updates:
            return
        with self._write_lock:
            conn = self._connect()
            try:
                c = conn.cursor()
                for u in updates:
                    old_filename = u.pop("old_filename")
                    cols = list(u.keys())
                    set_clause = ", ".join(f"{col} = ?" for col in cols)
                    vals = [u[col] for col in cols] + [old_filename]
                    c.execute(f"UPDATE images SET {set_clause} WHERE filename = ?", vals)
                conn.commit()
                LOGGER.info(f"批量更新图像记录完成 count={len(updates)}")
            except sqlite3.Error:
                LOGGER.exception(f"批量更新图像记录失败 count={len(updates)}")
                raise
            finally:
                conn.close()

    def delete_images_batch(self, filenames: list[str]) -> int:
        """批量删除图像记录，单事务 ``executemany`` 执行。

        Args:
            filenames: 待删除的文件名列表。

        Returns:
            实际删除的行数。
        """
        if not filenames:
            return 0
        with self._write_lock:
            conn = self._connect()
            try:
                c = conn.cursor()
                c.executemany(
                    "DELETE FROM images WHERE filename = ?",
                    [(f,) for f in filenames],
                )
                deleted = c.rowcount
                conn.commit()
                LOGGER.info(f"批量删除图像记录完成 deleted={deleted}")
                return deleted
            except sqlite3.Error:
                LOGGER.exception(f"批量删除图像记录失败 count={len(filenames)}")
                raise
            finally:
                conn.close()

    def query_images_by_filenames(self, filenames: list[str]) -> list[dict]:
        """批量按文件名查询图像记录。

        分批使用 IN 子句避免 SQL 语句过长。

        Args:
            filenames: 文件名列表。

        Returns:
            匹配的图像记录字典列表（顺序不保证与输入一致）。
        """
        if not filenames:
            return []
        conn = self._connect()
        try:
            c = conn.cursor()
            c.execute("PRAGMA table_info(images)")
            col_names = [col[1] for col in c.fetchall()]
            cols_str = ", ".join(col_names)

            results: list[dict] = []
            batch_size = 500
            for i in range(0, len(filenames), batch_size):
                batch = filenames[i:i + batch_size]
                placeholders = ",".join("?" * len(batch))
                sql = f"SELECT {cols_str} FROM images WHERE filename IN ({placeholders})"
                c.execute(sql, batch)
                for row in c.fetchall():
                    results.append({col_names[j]: row[j] for j in range(len(col_names))})
            return results
        finally:
            conn.close()

    def update_image_metrics_batch(self, metrics: dict[str, dict[str, int]]) -> int:
        """批量更新图像的 TP/FP/FN/pred_cls 指标值。

        单事务执行，以 filename 匹配目标行。

        Args:
            metrics: {filename: {tp, fp, fn, pred_cls}} 映射。

        Returns:
            成功更新的行数。
        """
        if not metrics:
            return 0
        with self._write_lock:
            conn = self._connect()
            try:
                c = conn.cursor()
                updated = 0
                for filename, vals in metrics.items():
                    tp = vals.get("tp", 0)
                    fp = vals.get("fp", 0)
                    fn = vals.get("fn", 0)
                    pred_cls = vals.get("pred_cls", "")
                    c.execute(
                        "UPDATE images SET tp = ?, fp = ?, fn = ?, pred_cls = ?"
                        " WHERE filename = ?",
                        (tp, fp, fn, pred_cls, filename),
                    )
                    updated += c.rowcount
                conn.commit()
                if updated:
                    LOGGER.info(f"批量更新图像 TP/FP/FN/pred_cls 完成 updated={updated}")
                return updated
            except sqlite3.Error:
                LOGGER.exception(f"批量更新图像 TP/FP/FN/pred_cls 失败 count={len(metrics)}")
                return 0
            finally:
                conn.close()

    def update_image_pred_cls_batch(self, pred_cls_map: dict[str, dict]) -> int:
        """批量更新图像的 pred_cls 字段（仅更新 pred_cls，不动 TP/FP/FN）。

        单事务执行，以 filename 匹配目标行。

        Args:
            pred_cls_map: {filename: {pred_cls}} 映射。

        Returns:
            成功更新的行数。
        """
        if not pred_cls_map:
            return 0
        with self._write_lock:
            conn = self._connect()
            try:
                c = conn.cursor()
                updated = 0
                for filename, vals in pred_cls_map.items():
                    pred_cls = vals.get("pred_cls", "")
                    c.execute(
                        "UPDATE images SET pred_cls = ? WHERE filename = ?",
                        (pred_cls, filename),
                    )
                    updated += c.rowcount
                conn.commit()
                if updated:
                    LOGGER.info(f"批量更新图像 pred_cls 完成 updated={updated}")
                return updated
            except sqlite3.Error:
                LOGGER.exception(f"批量更新图像 pred_cls 失败 count={len(pred_cls_map)}")
                return 0
            finally:
                conn.close()

    def query_metric_totals(
        self, conditions: str = "", params: tuple = (),
    ) -> tuple[int, int, int]:
        """查询 TP/FP/FN 的总和。

        Args:
            conditions: SQL WHERE 条件字符串（含 "WHERE" 关键字）。
            params: 与 ``conditions`` 中 ``?`` 对应的绑定参数。

        Returns:
            (tp_sum, fp_sum, fn_sum) 三元组。
        """
        conn = self._connect()
        try:
            c = conn.cursor()
            sql = (
                "SELECT COALESCE(SUM(tp), 0), COALESCE(SUM(fp), 0), "
                f"COALESCE(SUM(fn), 0) FROM images {conditions}"
            )
            c.execute(sql, params)
            row = c.fetchone()
            return (row[0], row[1], row[2]) if row else (0, 0, 0)
        except sqlite3.Error:
            LOGGER.exception(f"查询 TP/FP/FN 总数失败")
            return (0, 0, 0)
        finally:
            conn.close()

