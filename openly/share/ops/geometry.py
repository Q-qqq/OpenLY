"""几何运算工具模块。

提供 bbox 坐标转换、OBB 转换、segment→box 等几何运算函数。
支持 numpy 和 torch 两种后端。
"""

from __future__ import annotations

import numpy as np
import torch


def _empty_like(x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """创建与输入同形状的空数组/张量（float32）。"""
    if isinstance(x, torch.Tensor):
        return torch.empty_like(x, dtype=torch.float32)
    return np.empty_like(x, dtype=np.float32)


def xywh2xyxy(x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """将 bbox 从 ``(cx, cy, w, h)`` 转换为 ``(x1, y1, x2, y2)``。

    Args:
        x: ``(..., 4)`` 格式的 bbox 坐标，支持 numpy 或 torch。

    Returns:
        ``(..., 4)`` 格式的 ``(x1, y1, x2, y2)`` 坐标。
    """
    assert x.shape[-1] == 4, f"最后一维期望为 4，实际为 {x.shape}"
    y = _empty_like(x)
    xy = x[..., :2]  # 中心点
    wh = x[..., 2:] / 2  # 半宽高
    y[..., :2] = xy - wh  # 左上角
    y[..., 2:] = xy + wh  # 右下角
    return y


def xyxy2xywh(x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """将 bbox 从 ``(x1, y1, x2, y2)`` 转换为 ``(cx, cy, w, h)``。

    Args:
        x: ``(..., 4)`` 格式的 bbox 坐标，支持 numpy 或 torch。

    Returns:
        ``(..., 4)`` 格式的 ``(cx, cy, w, h)`` 坐标。
    """
    assert x.shape[-1] == 4, f"最后一维期望为 4，实际为 {x.shape}"
    y = _empty_like(x)
    y[..., 0] = (x[..., 0] + x[..., 2]) / 2  # cx
    y[..., 1] = (x[..., 1] + x[..., 3]) / 2  # cy
    y[..., 2] = x[..., 2] - x[..., 0]  # w
    y[..., 3] = x[..., 3] - x[..., 1]  # h
    return y


def xywhr2xyxyxyxy(
    x: np.ndarray | torch.Tensor,
) -> np.ndarray | torch.Tensor:
    """将旋转 OBB 从 ``(cx, cy, w, h, angle)`` 转换为四角点 ``(4, 2)``。

    angle 单位为弧度，范围为 [0, pi/2)。

    Args:
        x: ``(..., 5)`` 格式的 OBB 坐标，最后一维为 ``(cx, cy, w, h, angle)``。

    Returns:
        ``(..., 4, 2)`` 格式的四角点坐标。
    """
    if isinstance(x, torch.Tensor):
        cos, sin, cat, stack = torch.cos, torch.sin, torch.cat, torch.stack
    else:
        cos, sin, cat, stack = np.cos, np.sin, np.concatenate, np.stack

    ctr = x[..., :2]
    w, h, angle = (x[..., i : i + 1] for i in range(2, 5))
    cos_val, sin_val = cos(angle), sin(angle)
    vec1 = [w / 2 * cos_val, w / 2 * sin_val]
    vec2 = [-h / 2 * sin_val, h / 2 * cos_val]
    vec1 = cat(vec1, -1)
    vec2 = cat(vec2, -1)
    pt1 = ctr + vec1 + vec2
    pt2 = ctr + vec1 - vec2
    pt3 = ctr - vec1 - vec2
    pt4 = ctr - vec1 + vec2
    return stack([pt1, pt2, pt3, pt4], -2)


def segments2boxes(segments: list[np.ndarray]) -> np.ndarray:
    """将分割多边形列表转换为 bbox 列表（xywh 格式）。

    每个 polygon 取 min/max x,y 作为外接矩形，
    返回 ``(N, 4)`` 的 ``(cx, cy, w, h)`` 数组。

    Args:
        segments: 多边形列表，每个为 ``(M, 2)`` 的 numpy 数组。

    Returns:
        ``(N, 4)`` 的 xywh bbox 数组。
    """
    boxes = []
    for s in segments:
        x, y = s.T
        boxes.append([x.min(), y.min(), x.max(), y.max()])  # xyxy
    return xyxy2xywh(np.array(boxes))  # 转为 xywh
