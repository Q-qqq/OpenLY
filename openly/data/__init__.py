"""OpenLY 数据模块 —— 纯 Python 数据格式工具。

包含：
- 图像元数据库（SQLite）
- 格式转换器（VOC/COCO/PNG → YOLO）
- 标签文件读写
- SAHI 图像切片
- 数据验证工具
"""

from openly.data.formats import (
    read_label_file,
    write_label_file,
    get_label_txt,
    split_label_txt,
    write_im_files,
    get_im_files,
    VOC2YOLO,
    COCO2YOLO,
    PNG2YOLO,
)
from openly.modules.datasets.models.image_db import ImageDatabase
from openly.data.slicing import (
    get_sahi_slices, slice_image, delete_extra_files,
    predicts2OriPredicts, segments2masks, segmentsNMS,
    overlapSegments, compare_ori_clip_instances,
    slice_apply_label, oneImageSlice, ParseToDataset, createSliceDataset,
)
from openly.data.validation import (
    get_default_dataset,
    verify_image,
    format_im_files,
    verify_pred_label,
    check_dataset,
    guess_dataset_task,
    get_models,
    guess_pt_task,
    guess_yaml_task,
)

__all__ = [
    # 数据库
    "ImageDatabase",
    # 标签
    "read_label_file",
    "write_label_file",
    "get_label_txt",
    "split_label_txt",
    "write_im_files",
    "get_im_files",
    # 转换器
    "VOC2YOLO",
    "COCO2YOLO",
    "PNG2YOLO",
    # 切片
    "get_sahi_slices",
    "slice_image",
    "delete_extra_files",
    "predicts2OriPredicts",
    "segments2masks",
    "segmentsNMS",
    "overlapSegments",
    "compare_ori_clip_instances",
    "slice_apply_label",
    "oneImageSlice",
    "ParseToDataset",
    "createSliceDataset",
    # 验证
    "get_default_dataset",
    "verify_image",
    "format_im_files",
    "verify_pred_label",
    "check_dataset",
    "guess_dataset_task",
    "get_models",
    "guess_pt_task",
    "guess_yaml_task",
]
