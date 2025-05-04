from itertools import repeat
from multiprocessing.pool import ThreadPool
import torch
import numpy as np
import cv2
import glob
from pathlib import Path
import copy
import asyncio
from random import sample

from ultralytics.utils import NUM_THREADS, yaml_save, PROGRESS_BAR
from ultralytics.utils.ops import segments2boxes
from ultralytics.data.utils import cv2_readimg
from ultralytics.engine.results import Results

from APP.Data.datasets import DetectDataset
from APP.Data import writeLabelFile
from APP.Label.base import QInstances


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

def compare_ori_clip_instances(instances_ori:QInstances, instances_clip:QInstances, ori_w, ori_h):
    instances = []
    good = []
    for i in range(len(instances_clip)):
        instance_ori = instances_ori[i]
        instance_clip = instances_clip[i]
        w_clip = instance_clip.bboxes[:, 2] - instance_clip.bboxes[:, 0]
        h_clip = instance_clip.bboxes[:, 3] - instance_clip.bboxes[:, 1]
        if instance_clip.bbox_areas[0] < instance_ori.bbox_areas[0] / 20  and (w_clip < 10 or h_clip < 10):
            continue
        if instance_clip.segments is not None:
            if instance_clip.segments_area(ori_w, ori_h)[0] < instance_ori.segments_area(ori_w, ori_h)[0] / 20 and (w_clip < 10 or h_clip < 10):
                continue
        good.append(i)
        instances.append(instance_clip)
    return QInstances.concatenate(instances), good


def slice_apply_image(im, slices, im_name, slice_imgs_dir, overlap_w_r, overlap_h_r, aug_n):
    """
    对图像进行切片操作并保存到指定路径
    """
    slice_imgs = []
    for i, slice in enumerate(slices):
        slice_im = im[slice[1]:slice[3], slice[0]:slice[2]]
        slice_name = im_name.split(".")[0] + f"_{overlap_w_r}_{overlap_h_r}_{aug_n}_{i}.{im_name.split(".")[1]}"
        slice_path = Path(slice_imgs_dir) / slice_name
        cv2.imwrite(str(slice_path), slice_im)
        slice_imgs.append(slice_path)
    return slice_imgs


def slice_apply_label(instances:QInstances, 
                      im, 
                      ori_w, 
                      ori_h, 
                      classes, 
                      slices, 
                      im_name, 
                      slice_imgs_dir,
                      slice_labels_dir, 
                      overlap_w_r, 
                      overlap_h_r, 
                      aug_n):
    """
    对标签进行切片操作并保存到指定路径
    Args:
        instances (QInstances): 标签实例
        im (np.array): 原图像（经过transhformer）
        ori_w (int): 原图宽度
        ori_h (int): 原图高度
        classes (torch.Tensor): 标签类别
        slices (List): 切割小图在原图上的坐标列表，(xmin, ymin, xmax, ymax)
        im_name (str): 原图像名称
        slice_imgs_dir (str): 切割小图存储路径
        slice_labels_dir (str): 切割标签存储路径
        overlap_w_r (float): 切割小图在原图宽度方向上的重叠比例
        overlap_h_r (float): 切割小图在原图高度方向上的重叠比例
        aug_n (int): 切割小图的增强数量序号
    Returns:
        slice_img_ps (List): 切割小图路径列表
        slice_label_ps (List): 切割标签路径列表
        bg_img_ps (List): 背景图路径列表
        bg_label_ps (List): 背景标签路径列表
        bg_imgs (List): 背景图列表
        """
    if not isinstance(classes, torch.Tensor):
        classes = torch.tensor(classes)
    instances.denormalize(ori_w, ori_h)
    instances.convert_bbox("xyxy")
    bg_img_ps = []
    bg_label_ps = []
    slice_img_ps = []
    slice_label_ps = []
    bg_imgs = {}
    for i, slice in enumerate(slices):
        instance = copy.deepcopy(instances)
        _classes = copy.deepcopy(classes)
        slice_w = slice[2] - slice[0]
        slice_h = slice[3] - slice[1]
        if len(instance):
            instance.clipMinMax(slice[0], slice[2], slice[1], slice[3])
            instance, good = compare_ori_clip_instances(instances, instance, ori_w, ori_h)
            slice_label_path  = im_name.split(".")[0] + f"_{overlap_w_r}_{overlap_h_r}_{aug_n}_{i}.txt"
            slice_label_path = Path(slice_labels_dir) / slice_label_path
            slice_img_path = im_name.split(".")[0] + f"_{overlap_w_r}_{overlap_h_r}_{aug_n}_{i}.{im_name.split(".")[1]}"
            slice_img_path = Path(slice_imgs_dir) / slice_img_path
            if good:
                #cls
                _classes = _classes[good]
                #label
                instance.add_padding(-slice[0], -slice[1])
                instance.normalize(slice_w, slice_h)
                instance.save(slice_label_path, _classes, slice_w, slice_h)
                slice_label_ps.append(slice_label_path)
                #img
                slice_im = im[slice[1]:slice[3], slice[0]:slice[2]]
                cv2.imwrite(str(slice_img_path), slice_im)
                slice_img_ps.append(slice_img_path)
            else:
                slice_img_ps.remove(slice_img_path)
                bg_img_ps.append(slice_img_path)
                bg_label_ps.append(slice_label_path)
                bg_imgs[str(slice_img_path)] = im[slice[1]:slice[3], slice[0]:slice[2]]
    return slice_img_ps, slice_label_ps, bg_img_ps, bg_label_ps, bg_imgs

    
def deleteExtraFiles(ori_dir, files):
    """删除指定文件夹内非指定的的文件
    Args:
        ori_dir (str): 原始文件夹路径
        files (List): 指定的文件列表"""
    PROGRESS_BAR.start(f"切图：删除额外数据", "Start...", range=[0, len(files)], permit_stop=True)
    all_files = glob.glob(str(ori_dir / "*"), recursive=True)
    all_files = [Path(f) for f in all_files]
    for i, f in enumerate(all_files):
        delete = f not in files
        if delete:
            Path(f).unlink()
        PROGRESS_BAR.setValue(i+1, f"{f}" + "：删除"* delete)
    PROGRESS_BAR.close()

def oneImageSlice(args):
    im_file, dataset, slice_imgs_dir, slice_labels_dir, slice_w, slice_h, overlap_w_r, overlap_h_r, aug_n = args
    label = dataset.getLabel(im_file)
    im = label["img"]
    im_h, im_w = label["ori_shape"]
    slices = get_sahi_slicees(im_w, im_h, slice_w, slice_h, overlap_w_r, overlap_h_r)
    slice_img_ps, slice_label_ps, bg_img_ps, bg_label_ps, bg_imgs = slice_apply_label(label["instances"], 
                                                                                        im,
                                                                                        im_w,
                                                                                        im_h,
                                                                                        label["cls"], 
                                                                                        slices, 
                                                                                        Path(im_file).name, 
                                                                                        slice_imgs_dir,
                                                                                        slice_labels_dir,
                                                                                        overlap_w_r,
                                                                                        overlap_h_r, 
                                                                                        aug_n)
    return im_file, slices, slice_img_ps, slice_label_ps, bg_img_ps, bg_label_ps, bg_imgs


def saveToDataset(dataset: DetectDataset, slice_w, slice_h, overlap_w_r, overlap_h_r, slice_dir,train_val, bg_scale, hyp, augment_num):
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
    all_img_ps = []
    all_label_ps = []
    
    #生成slice数据集
    PROGRESS_BAR.start(f"切图：{train_val}", "Start...", range=[0, len(dataset)*augment_num], permit_stop=True)
    
    im_files = dataset.im_files
    if train_val == "train" or augment_num > 1:
        dataset. build_transforms(hyp)
    else:
        dataset.build_transforms()  #无增强
    for n in range(augment_num):
        slice_img_ps = []
        slice_label_ps = []
        bg_img_ps = []
        bg_label_ps = []
        bg_imgs= {}
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(
                func=oneImageSlice,
                iterable=zip(
                    im_files,
                    repeat(dataset),
                    repeat(slice_imgs_dir),
                    repeat(slice_labels_dir),
                    repeat(slice_w),
                    repeat(slice_h),
                    repeat(overlap_w_r),
                    repeat(overlap_h_r),
                    repeat(n)
                ),
            )
            for i, (im_file, slices, slice_img_p, slice_label_p, bg_img_p, bg_label_p, bg_img) in enumerate(results):
                slice_img_ps += slice_img_p
                slice_label_ps += slice_label_p
                bg_img_ps += bg_img_p
                bg_label_ps += bg_label_p
                bg_imgs.update(bg_img)
                PROGRESS_BAR.setValue(i + 1 + n*len(dataset) , f"{im_file}:切图数量{len(slices)}")
                if PROGRESS_BAR.isStop():
                    PROGRESS_BAR.stop()
                    PROGRESS_BAR.close()
                    raise ProcessLookupError("Interrupt: 中断切图操作")
        
        all_img_ps += slice_img_ps
        all_label_ps += slice_label_ps
        bg_num = int(bg_scale * len(slice_img_ps)) if bg_scale != -1 else len(bg_img_ps)
        for img_p in sample(bg_img_ps, bg_num if len(bg_img_ps) > bg_num else len(bg_img_ps)):
            idx = bg_imgs.index(img_p)
            label_p = bg_label_ps[idx]
            im = bg_imgs[str(img_p)]
            cv2.imwrite(img_p, im)       #save img
            writeLabelFile(label_p, [])  #save label
            all_img_ps.append(img_p)
            all_label_ps.append(label_p)
            PROGRESS_BAR.setValue(i + 1 + n*len(dataset) , f"背景图：{im_file}")
    PROGRESS_BAR.close()

    #删除多余数据
    deleteExtraFiles(slice_imgs_dir, all_img_ps)
    deleteExtraFiles(slice_labels_dir, all_label_ps)
    #生成数据集总路径
    p = Path(slice_dir) / f"{train_val}.txt"
    imgs_dir = [str(img_dir).replace(str(Path(slice_dir)), ".").replace("\\", "/") for img_dir in all_img_ps]
    with open(p, "w") as f:
        f.writelines(img_dir + "\n" for img_dir in imgs_dir)
    


def createSliceDataset(train_dataset:DetectDataset, val_dataset:DetectDataset, slice_w, slice_h, overlap_w_r, overlap_h_r, slice_dir, bg_scale, hyp, aug_num):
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
        bg_scale (float): 切割子图无标签背景数据占有标签数据比例
    """
    saveToDataset(train_dataset, slice_w, slice_h, overlap_w_r, overlap_h_r, slice_dir, "train", bg_scale, hyp, aug_num)
    saveToDataset(val_dataset, slice_w, slice_h, overlap_w_r, overlap_h_r, slice_dir, "val", -1, None, 1)

    #生成数据集参数
    dataset = {
        "names": train_dataset.data["names"],
        "path": './',
        "train": "train.txt",
        "val": "val.txt"
    }
    yaml_save( Path(slice_dir) / "dataset.yaml", dataset)

