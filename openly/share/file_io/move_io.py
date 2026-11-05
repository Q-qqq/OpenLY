"""文件移动工具 —— 规避文件系统过滤驱动对 rename 的放大开销。

在装有实时防护类文件系统过滤驱动（如 Trend Micro 的 ``TmPreFilter`` /
``UniProtect``）的机器上，``os.rename`` / ``shutil.move`` 每次调用会有
数十毫秒的恒定开销，与文件大小无关，也无法靠多线程摊薄。

实测同一批 117KB 图片（N=100）：

===================  ============
方式                  单次耗时
===================  ============
``os.replace``        34.8 ms
``copy2`` + unlink     2.2 ms
``os.link`` + unlink   0.4 ms
===================  ============

``os.link`` 只增加一次目录项、不动数据块，既避开 rename 的检查路径，
也不像 copy 那样复制字节，是三者中最快的。同一分区内的「移动」语义
与重命名完全等价（原路径 unlink 后只剩新路径）。

因此：同分区优先硬链接，跨分区或文件系统不支持硬链接时回退到
「复制 + 删除」，最后才用 rename。
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from openly.share import LOGGER

# 「复制 + 删除」在该体积以下仍优于 rename（rename 有恒定开销）。
# 超过此体积复制本身成为瓶颈，此时 rename 反而更快。
SMALL_FILE_THRESHOLD = 8 * 1024 * 1024


def _same_volume(a: Path, b: Path) -> bool:
    """判断两个路径是否在同一卷（硬链接的前提）。

    用 ``os.stat`` 的 ``st_dev`` 比较；任一路径不存在时返回 False。

    Args:
        a: 源文件路径。
        b: 目标路径（其父目录须已存在）。

    Returns:
        同卷返回 True。
    """
    try:
        return a.stat().st_dev == b.parent.stat().st_dev
    except OSError:
        return False


def move_file_to(src: str | Path, dst: str | Path) -> Path:
    """将文件移动到指定的完整目标路径（可重命名）。

    策略优先级：硬链接 + 删除 → 复制 + 删除 → rename。
    同卷时硬链接几乎零成本（只加一条目录项，不动数据块）。

    Args:
        src: 源文件路径。
        dst: 目标文件完整路径，其父目录不存在时自动创建。

    Returns:
        目标文件路径。

    Raises:
        OSError: 源文件无法读取或目标无法写入。
    """
    src_path = Path(src)
    dst_path = Path(dst)
    dst_dir = dst_path.parent

    # 目标目录可能已存在（批量搬移时是常态），仅缺失时才建，
    # 避免每张图都付一次 mkdir 的路径探测开销。
    if not dst_dir.is_dir():
        dst_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. 硬链接 + 删除源：不复制数据，也避开 rename 的过滤驱动开销 ──
    if _same_volume(src_path, dst_path):
        try:
            if dst_path.exists():
                dst_path.unlink()
            os.link(src_path, dst_path)
            src_path.unlink()
            return dst_path
        except OSError as exc:
            # 非 NTFS、权限不足、文件被占用等：退回复制方案
            LOGGER.debug(
                f"硬链接失败，退回复制方案 path={src_path} reason={exc}"
            )
            if dst_path.exists():
                try:
                    dst_path.unlink()
                except OSError:
                    LOGGER.exception(f"清理残留目标文件失败 path={dst_path}")

    # ── 2. 复制 + 删除（小文件），或 rename（大文件）──
    try:
        if src_path.stat().st_size <= SMALL_FILE_THRESHOLD:
            shutil.copy2(src_path, dst_path)
            src_path.unlink()
            return dst_path
    except OSError:
        LOGGER.exception(f"体积探测失败，退回 rename path={src_path}")

    os.replace(src_path, dst_path)
    return dst_path


def move_file(src: str | Path, dst_dir: str | Path) -> Path:
    """将文件移动到目标目录，保留文件名。

    Args:
        src: 源文件路径。
        dst_dir: 目标目录（不存在时自动创建）。

    Returns:
        移动后的目标文件路径。

    Raises:
        OSError: 源文件无法读取或目标无法写入。
    """
    src_path = Path(src)
    return move_file_to(src_path, Path(dst_dir) / src_path.name)


__all__ = ["move_file", "move_file_to", "SMALL_FILE_THRESHOLD"]
