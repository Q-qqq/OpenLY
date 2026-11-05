"""海康（HK）cereal JSON 导出格式解析器。"""

from __future__ import annotations

import json
from pathlib import Path

from openly.modules.datasets.models.importers.base import BaseDatasetParser
from openly.modules.datasets.models.importers.task_compat import (
    DatasetTaskMismatchError,
    is_classify_task,
    task_display_name,
)
from openly.modules.datasets.models.importers.types import (
    ParsedDataset,
    ParsedItem,
    ParsedLabel,
)
from openly.share import IMG_FORMATS, LOGGER


class HkParser(BaseDatasetParser):
    """解析海康 AI 标注平台导出的 cereal JSON。

    结构要点：
    - ``calibInfo.VideoChannels[].VideoInfo.mapFrameInfos``
    - 目标在 ``mapTargets``，类别名在 ``PropertyPages[].PropertyPageDescript``
    - 框顶点在 ``Vertex[].fX / fY``（通常为 0~1 归一化）
    - 图像与 JSON 同目录，或 JSON 位于 ``Result/``
    """

    format_id = "hk"
    supported_tasks = frozenset({"detect", "segment", "yoloe", "semantic", "classify"})

    def parse(self, dataset_path: str | Path) -> ParsedDataset:
        """解析海康 JSON 数据集。

        Args:
            dataset_path: 含图像与 JSON 的目录。

        Returns:
            ``ParsedDataset``。
        """
        self.check_task_compatible()
        root = Path(dataset_path).resolve()
        if not root.is_dir():
            raise ValueError(f"路径不存在或不是目录：{root}")

        json_files = self._find_json_files(root)
        if not json_files:
            raise ValueError(f"未找到海康标注 JSON path={root}")

        class_set: set[str] = set()
        # (im_path, targets)  targets: list of (cls_name, coords_or_None)
        # coords: detect=xywh; segment=flat polygon; classify=None
        parsed_frames: list[tuple[str, list[tuple[str, list[float] | None]]]] = []
        has_geometry = False
        for jp in json_files:
            try:
                with open(jp, encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                LOGGER.exception(f"读取海康 JSON 失败 path={jp}")
                continue
            frames, geometry_found = self._extract_frames(data, jp, root)
            has_geometry = has_geometry or geometry_found
            for im_path, targets in frames:
                for cls_name, _coords in targets:
                    class_set.add(cls_name)
                parsed_frames.append((im_path, targets))

        if not class_set:
            raise ValueError(f"海康 JSON 中未找到种类 path={root}")

        if is_classify_task(self.project_task) and has_geometry:
            # JSON 内含框/多边形顶点 → 实际是检测/分割数据集，不能当分类导入
            raise DatasetTaskMismatchError(
                "数据集任务不匹配：该海康数据集包含目标框/多边形标注，属于"
                f"「{task_display_name('detect')}」等任务，"
                f"当前项目任务为「{task_display_name(self.project_task)}」，无法导入。"
            )

        classes = sorted(class_set)
        name_to_idx = {n: i for i, n in enumerate(classes)}

        items_by_path: dict[str, ParsedItem] = {}
        for im_path, targets in parsed_frames:
            if im_path not in items_by_path:
                items_by_path[im_path] = ParsedItem(
                    path=im_path, split="train", labels=[],
                )
            item = items_by_path[im_path]
            for cls_name, coords in targets:
                cls_idx = name_to_idx[cls_name]
                if coords is None:
                    # classify：整图类名
                    if item.class_idx < 0:
                        item.class_idx = cls_idx
                    item.labels.append(ParsedLabel(cls_idx=cls_idx, coords=[]))
                else:
                    item.labels.append(ParsedLabel(cls_idx=cls_idx, coords=coords))

        if not items_by_path:
            raise ValueError(f"海康数据集中未找到可导入图像 path={root}")

        return self.finalize(ParsedDataset(
            classes=classes,
            items=list(items_by_path.values()),
            format=self.format_id,
            path=str(root),
        ))

    def _find_json_files(self, root: Path) -> list[Path]:
        """查找 JSON 文件（含 Result/）。"""
        files = list(root.glob("*.json"))
        result_dir = root / "Result"
        if result_dir.is_dir():
            files.extend(result_dir.glob("*.json"))
        files.extend(root.rglob("*.json"))
        # 去重
        seen: set[Path] = set()
        unique: list[Path] = []
        for p in files:
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                unique.append(rp)
        return unique

    def _extract_frames(
        self, data: dict, json_path: Path, root: Path,
    ) -> tuple[list[tuple[str, list[tuple[str, list[float] | None]]]], bool]:
        """从 cereal JSON 提取 (图像路径, [(类名, coords|None), ...])。

        coords 含义：
        - detect：归一化 xywh
        - segment/semantic：归一化多边形扁平列表
        - classify：None（仅类名）

        Returns:
            (frames, has_geometry)：``has_geometry`` 表示 JSON 中是否
            实际存在目标框/多边形顶点（分类项目据此判断任务不匹配）。
        """
        results: list[tuple[str, list[tuple[str, list[float] | None]]]] = []
        has_geometry = False
        channels = (
            data.get("calibInfo", {}).get("VideoChannels")
            or data.get("VideoChannels")
            or []
        )
        if not channels:
            LOGGER.warning(f"海康 JSON 缺少 VideoChannels path={json_path}")
            return results, has_geometry

        want_poly = self.project_task in ("segment", "yoloe", "semantic")
        is_classify = self.project_task == "classify"

        for ch in channels:
            video_info = ch.get("VideoInfo") or ch
            file_path = video_info.get("FilePath") or ""
            frame_infos = video_info.get("mapFrameInfos") or []
            for fi in frame_infos:
                value = fi.get("value") if isinstance(fi, dict) else None
                if value is None and isinstance(fi, dict):
                    value = fi
                if not isinstance(value, dict):
                    continue
                frame_name = (
                    value.get("FrameName")
                    or value.get("ImageName")
                    or value.get("FileName")
                    or fi.get("key")
                    or ""
                )
                im_path = self._resolve_image(root, file_path, str(frame_name), json_path)
                if im_path is None:
                    continue

                targets_raw = value.get("mapTargets") or []
                targets: list[tuple[str, list[float] | None]] = []
                for t in targets_raw:
                    tval = t.get("value") if isinstance(t, dict) and "value" in t else t
                    if not isinstance(tval, dict):
                        continue
                    cls_name = self._get_class_name(tval)
                    if not cls_name:
                        continue
                    if is_classify:
                        # 分类模式仍需探测几何：JSON 里若真有框/多边形，
                        # 说明数据集实际是检测/分割数据集，需要拒绝导入
                        if not has_geometry and (
                            self._get_polygon(tval) is not None
                            or self._get_bbox(tval) is not None
                        ):
                            has_geometry = True
                        targets.append((cls_name, None))
                        continue
                    if want_poly:
                        poly = self._get_polygon(tval)
                        if poly is not None:
                            targets.append((cls_name, poly))
                            continue
                    box = self._get_bbox(tval)
                    if box is not None:
                        targets.append((cls_name, box))
                    elif is_classify:
                        targets.append((cls_name, None))
                results.append((im_path, targets))

        return results, has_geometry

    def _resolve_image(
        self,
        root: Path,
        file_path: str,
        frame_name: str,
        json_path: Path,
    ) -> str | None:
        """解析图像绝对路径。"""
        candidates: list[Path] = []
        if frame_name:
            name = Path(str(frame_name)).name
            candidates.append(root / name)
            if file_path:
                candidates.append(Path(file_path) / name)
                candidates.append(root / Path(file_path).name / name)
            candidates.append(json_path.parent / name)
            # 无扩展名时补全
            if "." not in name:
                for ext in IMG_FORMATS:
                    candidates.append(root / f"{name}.{ext}")
                    candidates.append(json_path.parent / f"{name}.{ext}")
        # 若 JSON 与单张图同名
        stem = json_path.stem
        for ext in IMG_FORMATS:
            candidates.append(root / f"{stem}.{ext}")
            candidates.append(json_path.parent / f"{stem}.{ext}")

        for c in candidates:
            try:
                if c.is_file():
                    return str(c.resolve())
            except Exception:
                continue
        LOGGER.warning(f"海康图像未找到 frame={frame_name} json={json_path}")
        return None

    @staticmethod
    def _get_class_name(target: dict) -> str | None:
        """从 PropertyPages 提取类名。"""
        pages = target.get("PropertyPages") or []
        for page in pages:
            desc = page.get("PropertyPageDescript") or page.get("PropertyPageDescription")
            if desc:
                return str(desc).strip()
        # 回退
        name = target.get("TargetType") or target.get("name")
        return str(name).strip() if name else None

    @staticmethod
    def _get_bbox(target: dict) -> list[float] | None:
        """从 Vertex 提取 YOLO xywh（归一化）。"""
        vertices = target.get("Vertex") or target.get("Vertices") or []
        if len(vertices) < 2:
            # 也可能直接有 Rect
            rect = target.get("Rect") or target.get("rect")
            if rect and all(k in rect for k in ("fX", "fY", "fWidth", "fHeight")):
                x, y = float(rect["fX"]), float(rect["fY"])
                w, h = float(rect["fWidth"]), float(rect["fHeight"])
                return [x + w / 2, y + h / 2, w, h]
            return None
        xs = [float(v.get("fX", v.get("x", 0))) for v in vertices]
        ys = [float(v.get("fY", v.get("y", 0))) for v in vertices]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        return [(x1 + x2) / 2, (y1 + y2) / 2, abs(x2 - x1), abs(y2 - y1)]

    @staticmethod
    def _get_polygon(target: dict) -> list[float] | None:
        """从 Vertex 提取归一化多边形扁平坐标。"""
        vertices = target.get("Vertex") or target.get("Vertices") or []
        if len(vertices) < 3:
            return None
        coords: list[float] = []
        for v in vertices:
            coords.append(float(v.get("fX", v.get("x", 0))))
            coords.append(float(v.get("fY", v.get("y", 0))))
        return coords if len(coords) >= 6 else None
