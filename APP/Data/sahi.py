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

from APP.Data.datasets import Dataset
from APP.Data.utils import writeLabelFile
from APP.Label.base import QInstances


def get_sahi_slices(ori_w, ori_h, slice_w, slice_h, overlap_w_r, overlap_h_r):
    """
    根据输入原图尺寸、切割小图尺寸和切割小图数量，计算切割小图在原图上的坐标（xmin, ymin, xmax, ymax）
    """
    # 重叠尺寸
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
    """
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
    """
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
    """
    masks = np.zeros((mask_h, mask_w), dtype=np.uint8)
    for seg in segments:
        cv2.fillPoly(masks, [seg.astype(np.int32)], 1)
    segments = cv2.findContours(masks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
    return segments


def compare_ori_clip_instances(instances_ori:QInstances, instances_clip:QInstances, ori_w, ori_h):
    """
    比较原始实例和切片实例，筛选有效的切片实例
    """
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


def slice_apply_label(instances:QInstances, 
                      im_file, 
                      ori_w, 
                      ori_h, 
                      classes, 
                      slices, 
                      slice_imgs_dir,
                      slice_labels_dir, 
                      overlap_w_r, 
                      overlap_h_r
                      ):
    """
    对标签进行切片操作并保存到指定路径
    """
    if not isinstance(classes, torch.Tensor):
        classes = torch.tensor(classes)
    instances.denormalize(ori_w, ori_h)
    if len(instances._bboxes):
        instances.convert_bbox("xyxy")  
    bg_img_ps = []
    bg_label_ps = []
    slice_img_ps = []
    slice_label_ps = []
    bg_imgs = {}
    im = cv2_readimg(im_file)
    im_name = Path(im_file).name
    for i, slice in enumerate(slices):
        instance = copy.deepcopy(instances)
        _classes = copy.deepcopy(classes)
        slice_w = slice[2] - slice[0]
        slice_h = slice[3] - slice[1]
        if len(instance):
            instance.clipMinMax(slice[0], slice[2], slice[1], slice[3])
            instance, good = compare_ori_clip_instances(instances, instance, ori_w, ori_h)
            slice_label_path  = im_name.split(".")[0] + f"_{overlap_w_r}_{overlap_h_r}_{i}.txt"
            slice_label_path = Path(slice_labels_dir) / slice_label_path
            slice_img_path = im_name.split(".")[0] + f"_{overlap_w_r}_{overlap_h_r}_{i}.{im_name.split(".")[1]}"
            slice_img_path = Path(slice_imgs_dir) / slice_img_path
            if good:   # 存在标注
                # cls
                _classes = _classes[good]
                # label
                instance.add_padding(-slice[0], -slice[1])
                instance.normalize(slice_w, slice_h)
                instance.save(slice_label_path, _classes, slice_w, slice_h)
                slice_label_ps.append(slice_label_path)
                # img
                slice_im = im[slice[1]:slice[3], slice[0]:slice[2]]
                cv2.imwrite(str(slice_img_path), slice_im)
                slice_img_ps.append(slice_img_path)
            else:   # 背景
                bg_img_ps.append(slice_img_path)
                bg_label_ps.append(slice_label_path)
                bg_imgs[str(slice_img_path)] = im[slice[1]:slice[3], slice[0]:slice[2]]
    return slice_img_ps, slice_label_ps, bg_img_ps, bg_label_ps, bg_imgs


def deleteExtraFiles(ori_dir, files):
    """
    删除指定文件夹内非指定的的文件
    """
    PROGRESS_BAR.start(f"切图：删除额外数据", "Start...", range=[0, len(files)], permit_stop=True)
    all_files = glob.glob(str(ori_dir / "*"), recursive=True)
    all_files = [Path(f) for f in all_files]
    for i, f in enumerate(all_files):
        delete = f not in files
        if delete:
            Path(f).unlink()
        PROGRESS_BAR.setValue(i+1, f"{f}" + "：删除"* delete)
    


def oneImageSlice(args):
    """
    对单张图片进行切片处理
    """
    img_info, dataset, slice_imgs_dir, slice_labels_dir, slice_w, slice_h, overlap_w_r, overlap_h_r = args
    label = dataset.getLabel(img_info["image_path"], img_info["pred_label"], img_info["width"], img_info["height"], img_info["categories"])[0]
    im_h, im_w = label["ori_shape"]
    slices = get_sahi_slices(im_w, im_h, slice_w, slice_h, overlap_w_r, overlap_h_r)

    slice_img_ps, slice_label_ps, bg_img_ps, bg_label_ps, bg_imgs = slice_apply_label(copy.deepcopy(label["instances"]), 
                                                                                        label["im_file"],
                                                                                        im_w,
                                                                                        im_h,
                                                                                        label["cls"], 
                                                                                        slices,  
                                                                                        slice_imgs_dir,
                                                                                        slice_labels_dir,
                                                                                        overlap_w_r,
                                                                                        overlap_h_r, 
                                                                                        )
    return img_info, slices, slice_img_ps, slice_label_ps, bg_img_ps, bg_label_ps, bg_imgs


def ParseToDataset(dataset:Dataset, slice_w, slice_h, overlap_w_r, overlap_h_r, slice_dir, bg_scale, train_val):
    """
    对数据集进行切割操作，并保存到指定数据集中
    """
    slice_imgs_dir = Path(slice_dir) /  train_val / "images"
    slice_labels_dir = Path(slice_dir) / train_val / "labels"
    slice_imgs_dir.mkdir(parents=True, exist_ok=True)
    slice_labels_dir.mkdir(parents=True, exist_ok=True)
    
    # 生成slice数据集
    PROGRESS_BAR.start(f"切图", "Start...", range=[0, 0], permit_stop=True)
    
    img_infos = dataset.image_data_db.queryImages(f"WHERE train_val = '{train_val}'",)

    PROGRESS_BAR.start(f"切图:{train_val}", "Start...", range=[0, len(img_infos)], permit_stop=True)
    slice_img_ps = []
    slice_label_ps = []
    bg_img_ps = []
    bg_label_ps = []
    bg_imgs= {}
    with ThreadPool(NUM_THREADS) as pool:
        results = pool.imap(
            func=oneImageSlice,
            iterable=zip(
                img_infos,
                repeat(dataset),
                repeat(slice_imgs_dir),
                repeat(slice_labels_dir),
                repeat(slice_w),
                repeat(slice_h),
                repeat(overlap_w_r),
                repeat(overlap_h_r),
            ),
        )
        for i, (img_info, slices, slice_img_p, slice_label_p, bg_img_p, bg_label_p, bg_img) in enumerate(results):
            slice_img_ps += slice_img_p
            slice_label_ps += slice_label_p
            bg_img_ps += bg_img_p
            bg_label_ps += bg_label_p
            bg_imgs.update(bg_img)
            
            PROGRESS_BAR.setValue(i + 1 , f"{img_info["image_path"]}:切图数量{len(slices)}")
            if PROGRESS_BAR.isStop():
                PROGRESS_BAR.stop()
                PROGRESS_BAR.close()
                raise ProcessLookupError("Interrupt: 中断切图操作")
        
    #保存无标签背景图像
    bg_num = int(bg_scale * len(slice_img_ps))
    bg_num = bg_num if len(bg_img_ps) > bg_num else len(bg_img_ps)
    PROGRESS_BAR.start("无标签背景:train", "start save...", [0, bg_num], True)
    for img_p in sample(bg_img_ps, bg_num):
        idx = bg_img_ps.index(img_p)
        label_p = bg_label_ps[idx]
        im = bg_imgs[str(img_p)]
        cv2.imwrite(img_p, im)       # save img
        writeLabelFile(label_p, [])  # save label
        slice_img_ps.append(img_p)
        slice_label_ps.append(label_p)
        PROGRESS_BAR.setValue(i + 1 , f"背景图：{img_p}")
        if PROGRESS_BAR.isStop():
            PROGRESS_BAR.stop()
            PROGRESS_BAR.close()
            raise ProcessLookupError("Interrupt: 中断切图操作")
    

    # 删除多余数据
    deleteExtraFiles(slice_imgs_dir, slice_img_ps)
    deleteExtraFiles(slice_labels_dir, slice_label_ps)
    # 生成数据集总路径
    p = Path(slice_dir) / f"{train_val}.txt"
    imgs_dir = [str(img_dir).replace(str(Path(slice_dir)), ".").replace("\\", "/") for img_dir in slice_img_ps]
    with open(p, "w") as f:
        f.writelines(img_dir + "\n" for img_dir in imgs_dir)
    

    

def createSliceDataset(dataset:Dataset, slice_w, slice_h, overlap_w_r, overlap_h_r, slice_dir, bg_scale):
    ParseToDataset(dataset, slice_w, slice_h, overlap_w_r, overlap_h_r, slice_dir, bg_scale, "train")
    ParseToDataset(dataset, slice_w, slice_h, overlap_w_r, overlap_h_r, slice_dir, 1, "val")
    # 生成数据集参数
    dataset = {
        "names": dataset.data["names"],
        "path": './',
        "train": "train.txt",
        "val": "val.txt",
        "slice_w": slice_w,
        "slice_h": slice_h,
        "overlap_w_r": overlap_w_r,
        "overlap_h_r": overlap_h_r,
        "bg_scale": bg_scale,
    }
    yaml_save( Path(slice_dir) / "dataset.yaml", dataset)
    PROGRESS_BAR.close()
    

def slice_image(im, slices):
    """
    对图像进行切片操作并返回切好的图像
    """
    slice_imgs = []
    for i, slice in enumerate(slices):
        slice_img = im[slice[1]:slice[3], slice[0]:slice[2]]
        slice_imgs.append(slice_img)
    return slice_imgs

