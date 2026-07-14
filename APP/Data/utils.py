import os
from pathlib import Path

import numpy as np
import torch

from APP import PROJ_SETTINGS
from APP.Data import getDefaultDataset
from ultralytics_old.utils import LOGGER, yaml_load, yaml_save
from ultralytics_old.utils.ops import segments2boxes


def check_dataset(root, task):
    """构建检测数据集"""
    if root == None or root == "" or not Path(root).exists():
        LOGGER.warning(f"数据集{root}不存在，默认使用{PROJ_SETTINGS['name']}//data//dataset数据集")
        
        root = Path(PROJ_SETTINGS["name"]) / "data"/ "dataset"
        if task != "classify":
            root = root / "dataset.yaml"
        if not root.parent.exists():
            root.parent.mkdir(parents=True, exist_ok=True)
    if(task == "classify"):
        root = Path(root) / "dataset.yaml"
    if not Path(root).exists():
        yaml_save(root, getDefaultDataset(root.parent, task))
    
    data = yaml_load(root)
    if not Path(data["path"]).is_absolute():
        path = (Path(root).parent / data["path"]).resolve()
        if not path.exists():
            raise FileNotFoundError(f"数据集路径{data['path']}和{path}不存在")
    elif not Path(data["path"]).exists():
        raise FileNotFoundError(f"数据集路径{data['path']}不存在")
    return root

def get_im_files(img_pathes):
    """获取所有图像文件路径"""
    f = []
    with open(img_pathes) as t:
        t = t.read().strip().splitlines()
        parent = str(Path(img_pathes).parent) + os.sep  # 上级路径
        f += [x.replace("./", parent) if x.startswith("./") else x for x in t]  # local to global path
    im_files = [str(Path(file)) for file in f]
    return im_files

def write_im_files(img_paths, im_files):
    """将图像文件路径写入txt文件"""
    parent = str(Path(img_paths).parent)
    im_files = ["." + f.replace(parent, "").replace("\\", "/") for f in im_files]
    with open(img_paths, "w") as f:
        f.writelines(im_file + "\n" for im_file in im_files)

def readLabelFile(label_file):
    with open(label_file) as f:
        lb = [x.split() for x in f.read().strip().splitlines() if len(x)]
        lb = [np.array(b, dtype=np.float32) for b in lb]
    return lb

def writeLabelFile(label_file, lb):
    """将list(np.array(1,m))或shape（n,k,m,）格式的数据保存为标签文件txt"""
    if not Path(label_file).parent.exists():
        Path(label_file).parent.mkdir(parents=True, exist_ok=True)
    with open(label_file, "w") as f:
        f.write(get_label_txt(lb))

def get_label_txt(lb):
    """
    将标签数据转换为文本格式
    
    Args:
        lb: 标签数据列表，每个元素可以是torch.Tensor或numpy数组
        
    Returns:
        str: 格式化后的标签文本，每行一个标签数据
    """
    texts = []
    for line in lb:
        # 将每行数据展平并转换为列表格式
        line = (line.view(-1) if isinstance(line, torch.Tensor) else line.reshape(-1)).tolist()
        line[0] = int(line[0])
        # 将数值格式化为字符串
        texts.append(("%g " * len(line)).rstrip() % tuple(line))
    label = ""
    for text in texts:
        label += text + "\n" 
    return label

def split_label_txt(label):
    """
    将标签文本解析为numpy数组列表
    
    Args:
        label: 包含标签数据的字符串，每行表示一个标签，各数值间以空格分隔
        
    Returns:
        list: 包含numpy数组的列表，每个数组表示一个标签数据，数据类型为float32
    """
    lb = [x.split() for x in label.strip().splitlines() if len(x)]
    lb = [np.array(b, dtype=np.float32) for b in lb]
    return lb

def verify_pred_label(im_file, lb, num_cls, keypoint, nkpt, ndim, prefix,):
    # Verify labels
    try:
        segments, keypoints, msg = [], None, ""
        lb = [x.split() for x in lb.strip().splitlines() if len(x)]
        if any(len(x) > 7 for x in lb) and (not keypoint):  # is segment
            classes = np.array([x[0] for x in lb], dtype=np.float32)
            segments = [np.array(x[1:-1], dtype=np.float32).reshape(-1, 2) for x in lb]  # (cls, xy1...)
            confs = np.array([x[-1] for x in lb], dtype=np.float32)
            lb = np.concatenate(( classes.reshape(-1, 1), segments2boxes(segments)), confs.reshape(-1, 1), 1)  # (cls, xywh)
        lb = np.array(lb, dtype=np.float32)
        
        if nl := len(lb):
            if keypoint:
                assert lb.shape[1] == (6 + nkpt * ndim), f"labels require {(6 + nkpt * ndim)} columns each"
                points = lb[:, 6:].reshape(-1, ndim)[:, :2]
            else:
                assert lb.shape[1] == 6, f"labels require 6 columns, {lb.shape[1]} columns detected"
                points = lb[:, 2:]
            assert points.max() <= 1, f"non-normalized or out of bounds coordinates {points[points > 1]}"
            assert lb.min() >= 0, f"negative label values {lb[lb < 0]}"

            # All labels
            max_cls = lb[:, 1].max()  # max label count
            assert max_cls < num_cls, (
                f"Label class {int(max_cls)} exceeds dataset class count {num_cls}. "
                f"Possible class labels are 0-{num_cls - 1}"
            )
            _, i = np.unique(lb, axis=0, return_index=True)
            if len(i) < nl:  # duplicate row check
                lb = lb[i]  # remove duplicates
                if segments:
                    segments = [segments[x] for x in i]
                msg = f"{prefix}WARNING ⚠️ {im_file}: {nl - len(i)} duplicate labels removed"
           
        else:
            lb = np.zeros((0, (6 + nkpt * ndim) if keypoint else 6), dtype=np.float32)

        if keypoint:
            keypoints = lb[:, 6:].reshape(-1, nkpt, ndim)
            if ndim == 2:
                kpt_mask = np.where((keypoints[..., 0] < 0) | (keypoints[..., 1] < 0), 0.0, 1.0).astype(np.float32)
                keypoints = np.concatenate([keypoints, kpt_mask[..., None]], axis=-1)  # (nl, nkpt, 3)
        lb = lb[:, :6]
        return lb,  segments, keypoints, msg
    except Exception as e:
        msg = f"{prefix}WARNING ⚠️ {im_file}: ignoring corrupt image/label: {e}"
        return [None, None, None, msg]