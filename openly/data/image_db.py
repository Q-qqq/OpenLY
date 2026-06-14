"""图像元数据数据库模块 —— 纯 Python SQLite 封装。

从 ``APP.Data.data_db.ImageDataDB(QObject)`` 迁移，移除 QObject 基类。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from ultralytics.utils import LOGGER


class ImageDatabase:
    """图像元数据的 SQLite 数据库（纯 Python，无 Qt 依赖）。

    管理 IMAGES 表及其 CRUD 操作、实验列管理和查询。
    """

    def __init__(self, db_path: str | Path = "") -> None:
        self.db_path: str = str(db_path) if db_path else ""
        if self.db_path:
            self._init_db()

    def set_db_path(self, db_path: str | Path) -> None:
        """设置数据库路径并初始化表结构。"""
        self.db_path = str(db_path)
        self._init_db()

    def _init_db(self) -> None:
        """创建 IMAGES 表及索引（如尚不存在）。"""
        if not self.db_path:
            return
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("PRAGMA auto_vacuum = FULL")
        c.execute(
            """CREATE TABLE IF NOT EXISTS IMAGES(
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  image_path TEXT UNIQUE NOT NULL,
                  thumbnail_path TEXT UNIQUE NOT NULL,
                  filename TEXT UNIQUE NOT NULL,
                  last_modified REAL,
                  width INTEGER,
                  height INTEGER,
                  categories TEXT DEFAULT no_label,
                  train_val TEXT,
                  tags TEXT,
                  added_date REAL
                  )"""
        )
        for idx in ("image_path", "filename", "categories", "train_val", "tags", "added_date"):
            c.execute(f"CREATE INDEX IF NOT EXISTS idx_{idx} ON images ({idx})")
        conn.commit()
        conn.close()

    # ── 实验列管理 ──

    def add_experiment_column(self, experiment_name: str) -> bool:
        """为指定实验添加混淆矩阵列。"""
        conn = sqlite3.connect(self.db_path)
        try:
            c = conn.cursor()
            c.execute("PRAGMA table_info(images)")
            columns = [info[1] for info in c.fetchall()]
            col_name = f"confusion_matrix_{experiment_name}"
            if col_name not in columns:
                c.execute(f"ALTER TABLE images ADD COLUMN {col_name} TEXT")
                conn.commit()
                c.execute("VACUUM")
                c.execute("PRAGMA integrity_check")
                result = c.fetchone()
                if result and result[0] != "ok":
                    LOGGER.warning(f"数据库完整性检查失败: {result[0]}")
            return True
        except sqlite3.Error as e:
            LOGGER.error(f"添加实验列时发生错误: {e}")
            return False
        finally:
            conn.close()

    def remove_experiment_column(self, experiment_name: str) -> bool:
        """删除指定实验的混淆矩阵列（通过表重建）。"""
        conn = sqlite3.connect(self.db_path)
        try:
            c = conn.cursor()
            c.execute("PRAGMA table_info(images)")
            columns = c.fetchall()
            col_to_remove = f"confusion_matrix_{experiment_name}"

            col_names, col_defs = [], []
            for col in columns:
                if col[1] == col_to_remove:
                    continue
                col_names.append(col[1])
                def_str = f"{col[1]} {col[2]}"
                if col[3]:
                    def_str += " NOT NULL"
                if col[4] is not None:
                    val = col[4]
                    if isinstance(val, str):
                        def_str += f" DEFAULT '{val}'"
                    else:
                        def_str += f" DEFAULT {val}"
                if col[5]:
                    def_str += " PRIMARY KEY"
                col_defs.append(def_str)

            c.execute(f"CREATE TABLE images_new ({', '.join(col_defs)})")
            c.execute(f"INSERT INTO images_new ({', '.join(col_names)}) SELECT {', '.join(col_names)} FROM images")
            c.execute("DROP TABLE images")
            c.execute("ALTER TABLE images_new RENAME TO images")
            self._rebuild_indexes(c)
            conn.commit()
            c.execute("VACUUM")
            return True
        except sqlite3.Error as e:
            LOGGER.error(f"删除实验列时发生错误: {e}")
            return False
        finally:
            conn.close()

    def rename_experiment_column(self, old_name: str, new_name: str) -> bool:
        """重命名实验列（通过表重建）。"""
        conn = sqlite3.connect(self.db_path)
        try:
            c = conn.cursor()
            c.execute("PRAGMA table_info(images)")
            columns = c.fetchall()
            old_col = f"confusion_matrix_{old_name}"
            new_col = f"confusion_matrix_{new_name}"

            col_names, col_defs, old_cols = [], [], []
            for col in columns:
                cn = new_col if col[1] == old_col else col[1]
                col_names.append(cn)
                old_cols.append(col[1])
                def_str = f"{cn} {col[2]}"
                if col[3]:
                    def_str += " NOT NULL"
                if col[4] is not None:
                    val = col[4]
                    if isinstance(val, str):
                        def_str += f" DEFAULT '{val}'"
                    else:
                        def_str += f" DEFAULT {val}"
                if col[5]:
                    def_str += " PRIMARY KEY"
                col_defs.append(def_str)

            c.execute(f"CREATE TABLE images_new ({', '.join(col_defs)})")
            c.execute(f"INSERT INTO images_new ({', '.join(col_names)}) SELECT {', '.join(old_cols)} FROM images")
            c.execute("DROP TABLE images")
            c.execute("ALTER TABLE images_new RENAME TO images")
            self._rebuild_indexes(c)
            conn.commit()
            c.execute("VACUUM")
            return True
        except sqlite3.Error as e:
            LOGGER.error(f"重命名实验列时发生错误: {e}")
            return False
        finally:
            conn.close()

    def copy_experiment_column(self, source_name: str, target_name: str) -> bool:
        """复制实验列数据。"""
        conn = sqlite3.connect(self.db_path)
        try:
            c = conn.cursor()
            c.execute("PRAGMA table_info(images)")
            columns = [info[1] for info in c.fetchall()]
            src_col = f"confusion_matrix_{source_name}"
            tgt_col = f"confusion_matrix_{target_name}"
            if src_col not in columns:
                return False
            if tgt_col not in columns:
                c.execute(f"ALTER TABLE images ADD COLUMN {tgt_col} TEXT")
            c.execute(f"UPDATE images SET {tgt_col} = {src_col}")
            conn.commit()
            c.execute("VACUUM")
            return True
        except sqlite3.Error as e:
            LOGGER.error(f"复制实验列时发生错误: {e}")
            return False
        finally:
            conn.close()

    @staticmethod
    def _rebuild_indexes(cursor) -> None:
        for idx in ("image_path", "filename", "categories", "train_val", "tags", "added_date"):
            cursor.execute(f"CREATE INDEX IF NOT EXISTS idx_{idx} ON images ({idx})")

    # ── 图像 CRUD ──

    def add_image(
        self,
        image_path: str | Path,
        thumbnail_path: str | Path,
        filename: str,
        width: int,
        height: int,
        last_modified: float,
        categories: str,
        train_val: str,
        tags: str,
        added_date: float,
        **confusion_matrices: Any,
    ) -> int | None:
        """添加或更新图像记录。"""
        image_path = str(Path(image_path))
        thumbnail_path = str(Path(thumbnail_path))
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()

        basic_fields = [
            ("image_path", image_path),
            ("thumbnail_path", thumbnail_path),
            ("filename", filename),
            ("width", width),
            ("height", height),
            ("last_modified", last_modified),
            ("categories", categories),
            ("train_val", train_val),
            ("tags", tags),
            ("added_date", added_date),
        ]

        all_fields = list(basic_fields) + list(confusion_matrices.items())
        cols = [f[0] for f in all_fields]
        vals = [f[1] for f in all_fields]

        try:
            placeholders = ", ".join(["?" for _ in vals])
            c.execute(f"INSERT INTO IMAGES ({', '.join(cols)}) VALUES ({placeholders})", vals)
            image_id = c.lastrowid
            conn.commit()
            return image_id
        except sqlite3.IntegrityError:
            c.execute("SELECT id, image_path FROM images WHERE image_path = ?", (image_path,))
            row = c.fetchone()
            if row is None:
                c.execute(
                    "SELECT id, image_path FROM images WHERE thumbnail_path = ? OR filename = ?",
                    (thumbnail_path, filename),
                )
                row = c.fetchone()
            if row is not None:
                image_id, existing_path = row
                set_clause = ", ".join(f"{f[0]} = ?" for f in all_fields)
                c.execute(f"UPDATE images SET {set_clause} WHERE image_path = ?", vals + [existing_path])
                conn.commit()
                return image_id
            raise
        finally:
            conn.close()

    def change_image(
        self,
        det_image_path: str | Path,
        image_path: str | Path,
        thumbnail_path: str | Path,
        filename: str,
        width: int,
        height: int,
        last_modified: float,
        categories: str,
        train_val: str,
        tags: str,
        added_date: float,
        **confusion_matrices: Any,
    ) -> int | None:
        """修改或插入图像记录。"""
        det_image_path = str(Path(det_image_path))
        image_path = str(Path(image_path))
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        try:
            c.execute("SELECT id FROM images WHERE image_path = ?", (det_image_path,))
            result = c.fetchone()

            basic_fields = [
                ("image_path", image_path),
                ("thumbnail_path", thumbnail_path),
                ("filename", filename),
                ("width", width),
                ("height", height),
                ("last_modified", last_modified),
                ("categories", categories),
                ("train_val", train_val),
                ("tags", tags),
                ("added_date", added_date),
            ]
            all_fields = list(basic_fields) + list(confusion_matrices.items())

            if result:
                set_clause = ", ".join(f"{f[0]} = ?" for f in all_fields)
                vals = [f[1] for f in all_fields]
                c.execute(f"UPDATE images SET {set_clause} WHERE image_path = ?", vals + [det_image_path])
                conn.commit()
                c.execute("SELECT id FROM images WHERE image_path = ?", (image_path,))
                return c.fetchone()[0]
            else:
                cols = [f[0] for f in all_fields]
                vals = [f[1] for f in all_fields]
                placeholders = ", ".join(["?" for _ in vals])
                c.execute(f"INSERT INTO images ({', '.join(cols)}) VALUES ({placeholders})", vals)
                conn.commit()
                return c.lastrowid
        except Exception as e:
            LOGGER.error(f"更新或插入图像记录时发生错误: {e}")
            return None
        finally:
            conn.close()

    def delete_image(self, image_path: str | Path) -> bool:
        """删除指定路径的图像记录。"""
        image_path = str(Path(image_path))
        conn = sqlite3.connect(self.db_path)
        try:
            c = conn.cursor()
            c.execute("DELETE FROM images WHERE image_path = ?", (image_path,))
            conn.commit()
            return c.rowcount > 0
        except sqlite3.Error as e:
            LOGGER.error(f"删除图像记录时发生错误: {e}")
            return False
        finally:
            conn.close()

    # ── 查询 ──

    def query_images(
        self, conditions: str = "", start_row: int = 0, load_count: int = 1_000_000_000
    ) -> list[dict]:
        """查询图像记录，返回字典列表。"""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("PRAGMA table_info(images)")
        col_names = [col[1] for col in c.fetchall()]
        query = f"SELECT {', '.join(col_names)} FROM images {conditions} ORDER BY added_date DESC LIMIT {load_count} OFFSET {start_row}"
        c.execute(query)
        rows = []
        for row in c.fetchall():
            rows.append({col_names[i]: row[i] for i in range(len(col_names))})
        conn.close()
        return rows

    def query_count(self, conditions: str = "") -> int:
        """查询符合条件的记录总数。"""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute(f"SELECT COUNT(*) FROM images {conditions}")
        count = c.fetchone()[0]
        conn.close()
        return count

    # ── 更新 ──

    def update_confusion_matrix(self, image_path: str | Path, experiment_name: str, data: str) -> bool:
        """更新图像的混淆矩阵数据。"""
        image_path = str(Path(image_path))
        conn = sqlite3.connect(self.db_path)
        try:
            c = conn.cursor()
            col = f"confusion_matrix_{experiment_name}"
            c.execute(f"UPDATE images SET {col} = ? WHERE image_path = ?", (data, image_path))
            conn.commit()
            return c.rowcount > 0
        except sqlite3.Error as e:
            LOGGER.error(f"更新混淆矩阵数据时发生错误: {e}")
            return False
        finally:
            conn.close()

    def update_tag(self, image_path: str | Path, tag: str) -> bool:
        """更新图像的标签。"""
        image_path = str(Path(image_path))
        conn = sqlite3.connect(self.db_path)
        try:
            c = conn.cursor()
            c.execute("UPDATE images SET tags = ? WHERE image_path = ?", (tag, image_path))
            conn.commit()
            return c.rowcount > 0
        except sqlite3.Error as e:
            LOGGER.error(f"更新标签时发生错误: {e}")
            return False
        finally:
            conn.close()

    # 向后兼容别名
    queryImages = query_images
    queryCount = query_count
    addImage = add_image
    changeImage = change_image
    deleteImage = delete_image
    updateConfusionMatrix = update_confusion_matrix
    updateTag = update_tag
    add_experiment_column_legacy = add_experiment_column
    remove_experiment_column_legacy = remove_experiment_column
