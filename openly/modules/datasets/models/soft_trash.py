"""数据集操作临时回收区（软删除）。

删除图像 / 种类时先将文件移入 ``<project>/data/.trash/<session>/``，
取消时可完整恢复；操作成功结束后 ``commit()`` 真正清理。
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from openly.share import LOGGER
from openly.share.Pathes import PATHES
from openly.share.ops.labels import img2label_paths


class SoftTrash:
    """单次删除会话的软删除回收区。"""

    def __init__(self) -> None:
        self.session_id = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
        self.root = PATHES.get_data_dir() / ".trash" / self.session_id
        self.files_dir = self.root / "files"
        self.labels_dir = self.root / "labels"
        self.yaml_dir = self.root / "yaml"
        self.manifest_path = self.root / "manifest.json"
        self._manifest: dict[str, Any] = {
            "session_id": self.session_id,
            "images": [],  # [{filename, original_path, trash_path, label_original, label_trash, db_row}]
            "yaml_backup": None,
            "label_backups": [],  # [{original, trash}]
            "db_rows": [],  # 种类删除前全量 DB 快照
            "class_names_before": [],
            "kind": "",  # "images" | "class"
        }
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        self.yaml_dir.mkdir(parents=True, exist_ok=True)

    # ═══════════════════════════════════════════════════════
    # 图像软删除
    # ═══════════════════════════════════════════════════════

    def stage_image(
        self,
        *,
        filename: str,
        image_path: Path,
        db_row: dict[str, Any],
        has_label: bool = True,
    ) -> None:
        """将图像（及可选标签）移入回收区。

        Args:
            filename: 图像文件名。
            image_path: 当前磁盘路径。
            db_row: 数据库行快照。
            has_label: 是否尝试移动 YOLO 标签文件。
        """
        entry: dict[str, Any] = {
            "filename": filename,
            "original_path": str(image_path),
            "trash_path": None,
            "label_original": None,
            "label_trash": None,
            "db_row": db_row,
        }
        if image_path.exists():
            trash_img = self.files_dir / f"{len(self._manifest['images'])}_{filename}"
            trash_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(image_path), str(trash_img))
            entry["trash_path"] = str(trash_img)

        if has_label:
            label_path = Path(img2label_paths([str(image_path)])[0])
            if label_path.exists():
                trash_lb = self.labels_dir / f"{len(self._manifest['images'])}_{label_path.name}"
                shutil.move(str(label_path), str(trash_lb))
                entry["label_original"] = str(label_path)
                entry["label_trash"] = str(trash_lb)

        self._manifest["images"].append(entry)
        self._manifest["kind"] = "images"
        self._save_manifest()

    # ═══════════════════════════════════════════════════════
    # 种类删除备份
    # ═══════════════════════════════════════════════════════

    def stage_class_delete_backup(
        self,
        *,
        yaml_path: Path,
        class_names_before: list[str],
        db_rows: list[dict[str, Any]],
        label_files: list[Path],
        classify_images: list[tuple[str, Path]] | None = None,
    ) -> None:
        """备份种类删除所需的 yaml / 标签 / DB，分类任务额外移走将被删除的图像。

        Args:
            yaml_path: dataset.yaml 路径。
            class_names_before: 删除前的种类名列表。
            db_rows: 全部相关图像的 DB 行快照。
            label_files: YOLO 任务需备份的标签文件（拷贝，不移动）。
            classify_images: 分类任务将被删除的 ``(filename, path)`` 列表（移动）。
        """
        self._manifest["kind"] = "class"
        self._manifest["class_names_before"] = list(class_names_before)
        self._manifest["db_rows"] = list(db_rows)

        if yaml_path.exists():
            backup = self.yaml_dir / yaml_path.name
            shutil.copy2(str(yaml_path), str(backup))
            self._manifest["yaml_backup"] = {
                "original": str(yaml_path),
                "trash": str(backup),
            }

        for i, label_file in enumerate(label_files):
            if not label_file.exists():
                continue
            trash_lb = self.labels_dir / f"cls_{i}_{label_file.name}"
            shutil.copy2(str(label_file), str(trash_lb))
            self._manifest["label_backups"].append({
                "original": str(label_file),
                "trash": str(trash_lb),
            })

        if classify_images:
            for filename, image_path in classify_images:
                if not image_path.exists():
                    continue
                trash_img = self.files_dir / f"cls_{filename}"
                # 分类目录可能重名，加序号
                if trash_img.exists():
                    trash_img = self.files_dir / f"cls_{len(self._manifest['images'])}_{filename}"
                shutil.move(str(image_path), str(trash_img))
                self._manifest["images"].append({
                    "filename": filename,
                    "original_path": str(image_path),
                    "trash_path": str(trash_img),
                    "label_original": None,
                    "label_trash": None,
                    "db_row": None,
                })

        self._save_manifest()

    # ═══════════════════════════════════════════════════════
    # 恢复 / 提交
    # ═══════════════════════════════════════════════════════

    def restore(self) -> list[dict[str, Any]]:
        """按 manifest 恢复文件，返回需写回数据库的行列表。

        Returns:
            需要重新插入/更新的 DB 行字典列表。
        """
        restored_rows: list[dict[str, Any]] = []

        # ── yaml ──
        yb = self._manifest.get("yaml_backup")
        if yb and yb.get("trash") and Path(yb["trash"]).exists():
            try:
                Path(yb["original"]).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(yb["trash"], yb["original"])
            except Exception:
                LOGGER.exception(f"SoftTrash 恢复 yaml 失败 path={yb.get('original')}")

        # ── 标签备份（种类删除）──
        for lb in self._manifest.get("label_backups", []):
            try:
                Path(lb["original"]).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(lb["trash"], lb["original"])
            except Exception:
                LOGGER.exception(f"SoftTrash 恢复标签失败 path={lb.get('original')}")

        # ── 图像（及图像级标签）──
        for entry in self._manifest.get("images", []):
            trash_path = entry.get("trash_path")
            original = entry.get("original_path")
            if trash_path and original and Path(trash_path).exists():
                try:
                    Path(original).parent.mkdir(parents=True, exist_ok=True)
                    if Path(original).exists():
                        Path(original).unlink()
                    shutil.move(trash_path, original)
                except Exception:
                    LOGGER.exception(f"SoftTrash 恢复图像失败 path={original}")
            label_trash = entry.get("label_trash")
            label_original = entry.get("label_original")
            if label_trash and label_original and Path(label_trash).exists():
                try:
                    Path(label_original).parent.mkdir(parents=True, exist_ok=True)
                    if Path(label_original).exists():
                        Path(label_original).unlink()
                    shutil.move(label_trash, label_original)
                except Exception:
                    LOGGER.exception(f"SoftTrash 恢复标签失败 path={label_original}")
            if entry.get("db_row"):
                restored_rows.append(entry["db_row"])

        # 种类删除：用全量 DB 快照恢复 classes 等字段
        if self._manifest.get("kind") == "class":
            restored_rows = list(self._manifest.get("db_rows") or [])

        self.commit()  # 恢复后清理会话目录
        return restored_rows

    def commit(self) -> None:
        """真正删除回收区内容。"""
        try:
            if self.root.exists():
                shutil.rmtree(self.root, ignore_errors=True)
        except Exception:
            LOGGER.exception(f"SoftTrash commit 清理失败 path={self.root}")

    def _save_manifest(self) -> None:
        try:
            self.manifest_path.write_text(
                json.dumps(self._manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            LOGGER.exception(f"SoftTrash 写入 manifest 失败 path={self.manifest_path}")
