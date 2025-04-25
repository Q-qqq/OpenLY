import torch
import numpy as np
import cv2
import glob
from pathlib import Path

from ultralytics.utils import yaml_save, PROGRESS_BAR
from ultralytics.utils.ops import segments2boxes
from ultralytics.data.utils import cv2_readimg
from ultralytics.engine.results import Results

from APP.Data.datasets import DetectDataset
from APP.Data import writeLabelFile


def get_sahi_slicees(ori_w, ori_h, slice_w, slice_h, overlap_w_r, overlap_h_r):
    """
    根据输入原图尺寸、切割小图尺寸和切割小图数量，计算切割小图在原图上的坐标（xmin, ymin, xmax, ymax）
    Args:
        ori_w (int):原图宽度
        ori_h (int):原图高度
        slice_w (int):切割小图像宽度
        slice_h (int):切割小图像高度
        overlap_w_r (int):切割小图像在原图宽度方向上的重叠比例
        overlap_h_r (int):切割小图像在原图高度方向上的重叠比例
    Returns:
        slices (list): 切割小图在原图上的坐标列表， （xmin, ymin, xmax, ymax）"""
    #重叠尺寸
    overlap_x = int(slice_w * overlap_w_r)
    overlap_y = int(slice_h * overlap_h_r)
    
    y_min = y_max = 0
    slices = []
    while y_max < ori_h:
        y_max = y_min + slice_h
        x_min = x_max = 0
        while x_max < ori_w:
            x_max = x_min + slice_w
            if y_max > ori_h or x_max > ori_w:
                xmax = min(ori_w, x_max)
                ymax = min(ori_h, y_max)
                xmin = max(0, xmax - slice_w)
                ymin = max(0, ymax - slice_h)
                slices.append((xmin, ymin, xmax, ymax))
            else:
                slices.append((x_min, y_min, x_max, y_max))
            x_min = x_max - overlap_x
        y_min = y_max - overlap_y
    return slices


def slice_apply_boxes(boxes, classes, slices):
    """
    将标签boxes随同slices切割
    Args:
        boxes (torch.Tensor): 标签框列表, (x, y, w, h) shape(n, 4)
        slices (List): 切割小图在原图上的坐标列表， (xmin, ymin, xmax, ymax) shape(n,4)
    Returns:
        sliced_boxes (List): 各切割小图对应的标签boxes列表"""
    if not isinstance(classes, torch.Tensor):
        classes = torch.tensor(classes)
    sliced_boxes = []
    for slice in slices:
        _box = torch.zeros_like(boxes)
        if len(boxes):
            _box[:, [0, 2]] = boxes[:, [0, 2]].clip(slice[0], slice[2])
            _box[:, [1, 3]] = boxes[:, [1, 3]].clip(slice[1], slice[3])
            idx = remove_zero_area_labels(boxes=_box)
            _box = _box[idx]
            _classes = classes[idx]
            if len(_box):
                _box[:, [0, 2]] -= slice[0]
                _box[:, [1, 3]] -= slice[1]
                _box = torch.cat((_classes, _box), dim=1)
        sliced_boxes.append(_box)
    return sliced_boxes

def slice_apply_segments(segments, classes, slices):
    """
    将标签segments随同slices切割
    Args:
        segments (torch.Tensor): 分割标签 ((x1,y1), (x2,y2)...) shape(n,m,2) 
        slices (List): 切割小图在原图上的坐标列表， (xmin, ymin, xmax, ymax) shape(n,4)
    Returns:
        sliced_segments (List): 各切割小图对应的标签segments列表"""
    if not isinstance(classes, torch.Tensor):
        classes = torch.tensor(classes)
    sliced_segments = []
    for slice in slices:
        _seg = torch.zeros_like(segments)
        if len(segments):
            _seg[:, :, 0] = segments[:, :, 0].clip(slice[0], slice[2])
            _seg[:, :, 1] = segments[:, :, 1].clip(slice[1], slice[3])
            idx = remove_zero_area_labels(segments=_seg)
            _seg = _seg[idx]
            _classes = classes[idx]
            if len(_seg):
                _seg[:, :, 0] -= slice[0]
                _seg[:, :, 1] -= slice[1]
                _seg = torch.cat((_classes, _seg), dim=1)
        sliced_segments.append(_seg)
    return sliced_segments


def remove_zero_area_labels(boxes=None, segments=None):
    """
    Remove zero-area boxes, i.e. after clipping some boxes may have zero width or height.

    Returns:
        (np.ndarray): Boolean array indicating which boxes were kept.
    """
    assert boxes is not None or segments is not None, "sahi.remove_zero_zre_labels的boxes和segmeents最少输入一个"
    if segments is not None:
        boxes = segments2boxes(boxes)
    bbox_areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    good = bbox_areas > 0
    return good


def predicts2OriPredicts(predicts : list[Results], slices, ori_w, ori_h):
    """
    将切割小图的预测结果转换为原图的预测结果
    Args:
        predicts (List[Results]): 切割小图的预测结果
        slices (List): 切割小图在原图上的坐标列表，(xmin, ymin, xmax, ymax) shape(n ,4)
    Returns:
        ori_predicts (Results): 原图的预测结果"""
    boxes = []
    segments = []
    for predict, slice in zip(predicts, slices):
        if predict.boxes:
            _boxes = torch.zeros_like(predict.boxes.data) if isinstance(predict.boxes.data, torch.Tensor) else np.zeros_like(predict.boxes.data)
            _boxes[:, [0, 2]] = predict.boxes.data[:, [0, 2]] + slice[0]
            _boxes[:, [1, 3]] = predict.boxes.data[:, [1, 3]] + slice[1]
            np.concatenate()
            boxes.append(_boxes)
        if predict.masks:
            segs = predict.masks.xy
            for i in range(len(segs)):
                segs[i][:, 0] = segs[i][:, 0] + slice[0]
                segs[i][:, 1] = segs[i][:, 1] + slice[1]
                segments.append(segs[i])
    if len(boxes):
        boxes = torch.cat(boxes, dim=0) if isinstance(boxes[0], torch.Tensor) else np.concatenate(boxes, axis=0)
    if len(segments):
        masks, boxes = segments2masks(segments, classes=boxes[:, -1], conf=boxes[:, -2], mask_w=ori_w, mask_h=ori_h)
    
    return Results(None, None, None, boxes=boxes, masks=masks if masks else None)

def segments2masks(segments, classes, conf, mask_w, mask_h):
    """
    将分割标签转换为掩膜标签，并去除同种类重叠部分
    Args:
        segments (torch.Tensor|np.array): 分割标签 ((x1, y1), (x2,y2)...) shape(n, m, 2)
        classes (torch.Tensor | np.array): 分割标签对应的类别 shape(n, 1)
        conf (torch.Tensor | np.array): 分割标签对应的置信度 shape(n, 1)
        mask_w (int): 掩膜标签宽度
        mask_h (int): 掩膜标签高度
    Returns:
        masks (np.array): 掩膜标签 shape(k, mask_h, mask_w)
        classes (torch.Tensor | np.array), 掩膜标签对应的类别 shape(k, 1)"""
    max_c = max(classes)
    masks = []
    boxes = []
    for c in range(max_c):
        segs, f, cls = segmentsNMS(segments[classes == c], conf[classes == c], c, mask_w, mask_h)
        for seg, df, dc in zip(segs, f, cls):
            if len(seg) < 3:
                continue
            m = np.zeros((mask_h, mask_w), dtype=np.uint8)
            cv2.fillPoly(m, [seg], 1)
            masks.append(m)
            boxes.append(np.array([min(seg[:, 0]), min(seg[:, 1]), max(seg[:, 0]), max(seg[:, 1]), df, dc], dtype=np.float32))
    masks = np.array(masks)
    boxes = np.array(boxes)
    return masks, boxes


def segmentsNMS(segments, conf, cls, mask_w, mask_h):
    """
    对分割标签进行NMS处理
    Args:
        segments (torch.Tensor|np.array): 单一种类分割标签 ((x1, y1), (x2,y2)...) shape(n, m, 2)
        cls (int): 标签种类
        conf (torch.Tensor | np.array): 分割标签对应的置信度 shape(n, 1)
        mask_w (int): 掩膜标签宽度
        mask_h (int): 掩膜标签高度
    """
    order = conf.argsort()
    overlap_idx = []
    while len(order) > 0:
        idx = order[-1]
        order = order[:-1]
        if len(order) == 0:
            break
        
        ious = []
        for i in order:
            iou = cv2.contourArea(cv2.intersectConvexConvex(segments[idx], segments[i])) / (cv2.contourArea(segments[idx]) + cv2.contourArea(segments[i]))
            ious.append(iou)
        ious = np.array(ious)
        overlap_order = order[ious > 0]
        new_seg = overlapSegments(segments[overlap_order], mask_w, mask_h)
        new_conf = conf[overlap_order].mean()
        overlap_idx += overlap_order
        segments.append(new_seg)
        conf.append(new_conf)
        order = order[ious==0]
    segments = np.delete(segments, overlap_idx)
    conf = np.delete(conf, overlap_idx)
    classes = np.ones_like(conf) * cls
    return segments, conf, classes


def overlapSegments(segments, mask_w, mask_h):
    """
    对分割标签进行重叠处理
    Args:
        segments (torch.Tensor|np.array): 分割标签 ((x1, y1), (x2,y2)...) shape(n, m, 2)
        mask_w (int): 掩膜标签宽度
        mask_h (int): 掩膜标签高度
    """
    masks = np.zeros((mask_h, mask_w), dtype=np.uint8)
    for seg in segments:
        cv2.fillPoly(masks, [seg.astype(np.int32)], 1)
    segments = cv2.findContours(masks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    return segments

def sliceImage(im, im_name, slices, slice_imgs_dir, overlap_w_r, overlap_h_r):
    """
    对图像进行切片操作并保存到指定路径"""
    slice_imgs = []
    for i, slice in enumerate(slices):
        slice_im = im[slice[1]:slice[3], slice[0]:slice[2]]
        slice_name = im_name.split(".")[0] + f"_{overlap_w_r}_{overlap_h_r}_{i}.{im_name.split(".")[1]}"
        slice_path = slice_imgs_dir / slice_name
        cv2.imwrite(str(slice_path), slice_im)
        slice_imgs.append(slice_path)
    return slice_imgs

def sliceLabels(im_name, slices, slice_labels_dir, overlap_w_r, overlap_h_r, classes, boxes=None, segments=None):
    """
    对标签进行切片操作并保存到指定路径"""
    if segments:
        labels = slice_apply_segments(segments, classes)
    else:
        labels = slice_apply_boxes(boxes, slices)

    slice_labels = []
    for i, label in enumerate(labels):
        slice_name = im_name.split(".")[0] + f"_{overlap_w_r}_{overlap_h_r}_{i}.txt"
        slice_path = slice_labels_dir / slice_name
        writeLabelFile(slice_path, label)
        slice_labels.append(slice_path)
    return slice_labels
        

    
def deleteExtraFiles(ori_dir, files):
    """删除指定文件夹内非指定的的文件
    Args:
        ori_dir (str): 原始文件夹路径
        files (List): 指定的文件列表"""
    all_files = glob.glob(str(ori_dir / "*"), recursive=True)
    all_files = [Path(f) for f in all_files]
    for f in all_files:
        if f not in files:
            Path(f).unlink()


def saveToDataset(dataset: DetectDataset, slice_w, slice_h, overlap_w_r, overlap_h_r, slice_dir, train_val):
    """
    对数据集进行切割操作，并保存到指定数据集中
    Args:
        dataset (DetectDataset): 数据集对象
        slice_w (int): 切割小图宽度
        slice_h (int): 切割小图高度
        overlap_w_r (float): 切割小图在原图宽度方向上的重叠比例
        overlap_h_r (float): 切割小图在原图高度方向上的重叠比例
        slice__dir (str): 切割后数据集存储路径
        train_val (str): 数据集类型， train/val
    """
    slice_imgs_dir = Path(slice_dir) / "images" / train_val
    slice_labels_dir = Path(slice_dir) / "labels" / train_val
    slice_imgs_dir.mkdir(parents=True, exist_ok=True)
    slice_labels_dir.mkdir(parents=True, exist_ok=True)
    
    #生成slice数据集
    PROGRESS_BAR.start(f"切图：{train_val}", "Start...", range=[0, len(dataset)], permit_stop=True)
    slice_imgs = []
    slice_labels = []
    for i in range(len(dataset)):
        im_file = dataset.im_files[i]
        label = dataset.getLabel(im_file)
        im = cv2_readimg(im_file)
        im_h, im_w = im.shape[:2]
        slices = get_sahi_slicees(im_w, im_h, slice_w, slice_h, overlap_w_r, overlap_h_r)
        slice_imgs += sliceImage(im, Path(im_file).name, slices, overlap_w_r, overlap_h_r, slice_imgs_dir)
        slice_labels += sliceLabels(Path(im_file).name, slices, overlap_w_r, overlap_h_r, classes=label["cls"], boxes=label["bboxes"], segments=label["segments"])
        PROGRESS_BAR.setValue(i + 1, f"{im_file}:切图数量{len(slices)}")
        if PROGRESS_BAR.isStop():
            PROGRESS_BAR.stop()
            PROGRESS_BAR.close()
            raise ProcessLookupError("Interrupt: 中断切图操作")
    
    #删除多余数据
    deleteExtraFiles(slice_imgs_dir, slice_imgs)
    deleteExtraFiles(slice_labels_dir, slice_labels)
    #生成数据集总路径
    p = Path(slice_dir) / f"{train_val}.txt"
    imgs_dir = [str(img_dir).replace(str(Path(slice_dir)), ".").replace("\\", "/") for img_dir in slice_imgs]
    with open(p, "w") as f:
        f.writelines(img_dir + "\n" for img_dir in imgs_dir)
    PROGRESS_BAR.close()

def createSliceDataset(train_dataset:DetectDataset, val_daaset:DetectDataset, slice_w, slice_h, overlap_w_r, overlap_h_r, slice_dir):
    """
    创建切分图像数据集
    Args:
        train_dataset (DetectDataset): 训练数据集对象
        val_dataset (DetectDataset): 验证数据集对象
        slice_w (int): 切割小图像宽度
        slice_h (int): 切割小图像高度
        overlap_w_r (float): 切割小图像在宽度上的的重叠比例
        overlap_h_r (float): 切割小图像在高度上的的重叠比例
        slice_dir (str): 切割后数据集存储路径
    """
    saveToDataset(train_dataset, slice_w, slice_h, overlap_w_r, overlap_h_r, slice_dir, "train")
    saveToDataset(val_daaset, slice_w, slice_h, overlap_w_r, overlap_h_r, slice_dir, "val")

    #生成数据集参数
    dataset = {
        "names": train_dataset.data["names"],
        "path": './',
        "train": "train.txt",
        "val": "val.txt"
    }
    yaml_save(dataset, Path(slice_dir) / "dataset.yaml")
