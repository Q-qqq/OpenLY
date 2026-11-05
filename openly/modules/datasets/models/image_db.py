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

    # 实验预测库 ATTACH 别名；JOIN 时覆盖项目库中的 pred/metrics 列
    _PRED_ATTACH = "exp_pred"
    _PRED_METRIC_COLS = ("tp", "fp", "fn", "pred_cls")

    def __init__(self, db_path: str | Path = "") -> None:
        self.db_path: str = str(db_path) if db_path else ""
        self._pred_db_path: str = ""  # 当前 ATTACH 的实验 predictions.db
        self._write_lock = threading.Lock()  # SQLite 只允许一个写者，写操作需互斥
        if self.db_path:
            self._init_db()

    def set_db_path(self, db_path: str | Path) -> None:
        """设置数据库路径并初始化表结构。"""
        self.db_path = str(db_path)
        self._init_db()

    def set_predictions_db_path(self, pred_db_path: str | Path | None) -> None:
        """设置实验预测库路径（查询时 ATTACH）。

        Args:
            pred_db_path: ``predictions.db`` 路径；空则取消 ATTACH。
        """
        self._pred_db_path = str(pred_db_path) if pred_db_path else ""

    @property
    def predictions_attached(self) -> bool:
        """当前是否配置了实验预测库路径。"""
        return bool(self._pred_db_path)

    def _connect(self) -> sqlite3.Connection:
        """创建带超时的数据库连接（支持并发），并按需 ATTACH 实验库。"""
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.execute("PRAGMA busy_timeout=5000")
        if self._pred_db_path:
            # ATTACH 不支持占位符，路径内单引号加倍转义
            path = self._pred_db_path.replace("'", "''")
            try:
                conn.execute(
                    f"ATTACH DATABASE '{path}' AS {self._PRED_ATTACH}"
                )
            except sqlite3.Error:
                LOGGER.exception(
                    f"ATTACH 实验预测库失败 path={self._pred_db_path}"
                )
        return conn

    def _images_column_names(self, conn: sqlite3.Connection) -> list[str]:
        """返回 images 表列名。"""
        c = conn.cursor()
        c.execute("PRAGMA table_info(images)")
        return [col[1] for col in c.fetchall()]

    def _select_from_sql(self, col_names: list[str]) -> tuple[str, str]:
        """构建 SELECT / FROM 片段。

        已 ATTACH 实验库时用 LEFT JOIN，以实验库的 tp/fp/fn/pred_cls 覆盖项目列。

        Returns:
            ``(select_list, from_clause)``。
        """
        if not self._pred_db_path:
            return ", ".join(col_names), "FROM images"

        base_cols = [c for c in col_names if c not in self._PRED_METRIC_COLS]
        select_parts = [f"images.{c}" for c in base_cols]
        select_parts.extend(
            [
                "COALESCE(predictions.tp, 0) AS tp",
                "COALESCE(predictions.fp, 0) AS fp",
                "COALESCE(predictions.fn, 0) AS fn",
                "COALESCE(predictions.pred_cls, '') AS pred_cls",
            ]
        )
        from_clause = (
            f"FROM images LEFT JOIN {self._PRED_ATTACH}.predictions AS predictions "
            "ON images.filename = predictions.filename"
        )
        return ", ".join(select_parts), from_clause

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

        已 ATTACH 实验预测库时，``tp/fp/fn/pred_cls`` 取自实验库（LEFT JOIN）。

        Args:
            conditions: SQL WHERE 片段（含 ``WHERE`` 关键字，可为空）。
                JOIN 模式下列名须带 ``images.`` / ``predictions.`` 前缀。
            start_row: 分页起始行。
            load_count: 最大返回行数。
            params: 与 ``conditions`` 中 ``?`` 对应的绑定参数。
        """
        conn = self._connect()
        try:
            col_names = self._images_column_names(conn)
            select_list, from_clause = self._select_from_sql(col_names)
            order_col = (
                "images.added_date" if self._pred_db_path else "added_date"
            )
            query = (
                f"SELECT {select_list} {from_clause} {conditions} "
                f"ORDER BY {order_col} DESC LIMIT ? OFFSET ?"
            )
            c = conn.cursor()
            c.execute(query, (*params, load_count, start_row))
            # 结果列顺序：base_cols + tp/fp/fn/pred_cls（JOIN）或原表顺序
            if self._pred_db_path:
                out_cols = [
                    c for c in col_names if c not in self._PRED_METRIC_COLS
                ] + list(self._PRED_METRIC_COLS)
            else:
                out_cols = col_names
            rows = []
            for row in c.fetchall():
                rows.append({out_cols[i]: row[i] for i in range(len(out_cols))})
            return rows
        finally:
            conn.close()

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
        try:
            c = conn.cursor()
            if self._pred_db_path:
                from_clause = (
                    f"FROM images LEFT JOIN {self._PRED_ATTACH}.predictions "
                    "AS predictions ON images.filename = predictions.filename"
                )
                c.execute(f"SELECT COUNT(*) {from_clause} {conditions}", params)
            else:
                c.execute(f"SELECT COUNT(*) FROM images {conditions}", params)
            return c.fetchone()[0]
        finally:
            conn.close()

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
        已 ATTACH 时 ``tp/fp/fn/pred_cls`` 取自实验库。

        Args:
            filenames: 文件名列表。

        Returns:
            匹配的图像记录字典列表（顺序不保证与输入一致）。
        """
        if not filenames:
            return []
        conn = self._connect()
        try:
            col_names = self._images_column_names(conn)
            select_list, from_clause = self._select_from_sql(col_names)
            if self._pred_db_path:
                out_cols = [
                    c for c in col_names if c not in self._PRED_METRIC_COLS
                ] + list(self._PRED_METRIC_COLS)
                fn_col = "images.filename"
            else:
                out_cols = col_names
                fn_col = "filename"

            results: list[dict] = []
            batch_size = 500
            c = conn.cursor()
            for i in range(0, len(filenames), batch_size):
                batch = filenames[i:i + batch_size]
                placeholders = ",".join("?" * len(batch))
                sql = (
                    f"SELECT {select_list} {from_clause} "
                    f"WHERE {fn_col} IN ({placeholders})"
                )
                c.execute(sql, batch)
                for row in c.fetchall():
                    results.append(
                        {out_cols[j]: row[j] for j in range(len(out_cols))}
                    )
            return results
        finally:
            conn.close()

    def query_existing_filenames(self, filenames: list[str]) -> set[str]:
        """批量查询哪些文件名已存在于库中（只 SELECT filename）。

        专门给「导入前查重」这类只需判断存在性的场景用：不必取回整行
        （含 classes/tags/pred_cls 等十余列），也无需 PRAGMA 探测列名。
        实测比 ``query_images_by_filenames`` 快 3-5 倍。

        Args:
            filenames: 图像文件名（basename）列表。

        Returns:
            已存在的文件名集合。
        """
        if not filenames:
            return set()
        existing: set[str] = set()
        conn = self._connect()
        try:
            c = conn.cursor()
            batch_size = 500
            for i in range(0, len(filenames), batch_size):
                batch = filenames[i:i + batch_size]
                placeholders = ",".join("?" * len(batch))
                c.execute(
                    f"SELECT filename FROM images WHERE filename IN ({placeholders})",
                    batch,
                )
                existing.update(row[0] for row in c.fetchall())
        except sqlite3.Error:
            LOGGER.exception(f"查询已存在文件名失败 count={len(filenames)}")
            return set()
        finally:
            conn.close()
        return existing

    def query_metric_totals(
        self, conditions: str = "", params: tuple = (),
    ) -> tuple[int, int, int]:
        """查询 TP/FP/FN 的总和。

        已 ATTACH 实验库时从 ``predictions`` 汇总；否则回退项目库列。

        Args:
            conditions: SQL WHERE 条件字符串（含 "WHERE" 关键字）。
            params: 与 ``conditions`` 中 ``?`` 对应的绑定参数。

        Returns:
            (tp_sum, fp_sum, fn_sum) 三元组。
        """
        conn = self._connect()
        try:
            c = conn.cursor()
            if self._pred_db_path:
                from_clause = (
                    f"FROM images LEFT JOIN {self._PRED_ATTACH}.predictions "
                    "AS predictions ON images.filename = predictions.filename"
                )
                sql = (
                    "SELECT COALESCE(SUM(predictions.tp), 0), "
                    "COALESCE(SUM(predictions.fp), 0), "
                    f"COALESCE(SUM(predictions.fn), 0) {from_clause} {conditions}"
                )
            else:
                sql = (
                    "SELECT COALESCE(SUM(tp), 0), COALESCE(SUM(fp), 0), "
                    f"COALESCE(SUM(fn), 0) FROM images {conditions}"
                )
            c.execute(sql, params)
            row = c.fetchone()
            return (row[0], row[1], row[2]) if row else (0, 0, 0)
        except sqlite3.Error:
            LOGGER.exception("查询 TP/FP/FN 总数失败")
            return (0, 0, 0)
        finally:
            conn.close()

