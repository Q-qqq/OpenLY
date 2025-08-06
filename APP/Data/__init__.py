from pathlib import  Path
import numpy as np
import torch
from PIL import Image, ImageOps

from ultralytics.utils import LOGGER, yaml_load
from ultralytics.data.utils import IMG_FORMATS, check_det_dataset, exif_size
from ultralytics.data.utils import img2label_paths
from APP  import PROJ_SETTINGS

def getDefaultDataset(root, task):
    """获取默认数据集"""
    if task != "classify":
        with open(Path(root) / "train.txt", "w") as f:
            pass  #创建空白训练集txt文件
        with open(Path(root) / "val.txt", "w") as f:
            pass #创建空白验证集txt文件
        return {"names": [],
                "path": "./",
                "train": "train.txt",
                "val": "val.txt"}
    else:
        (Path(root) / "train").mkdir(parents=True, exist_ok=True)  # 创建训练集目录
        (Path(root) / "val").mkdir(parents=True, exist_ok=True)
        return {
            "names": [],
            "path": "./",
        }


def getNoLabelPath():
    project_p = PROJ_SETTINGS["name"]
    return str(Path(project_p) / "data" / "no_label")


def format_im_files(im_files):
    im_files = im_files if isinstance(im_files, list) else [im_files]
    im_files = [str(Path(f)) for f in im_files]
    return im_files




def verify_image(args):
    """Verify one image."""
    (im_file, cls), prefix = args
    # Number (found, corrupt), message
    nf, nc, msg = 0, 0, ""
    try:
        im = Image.open(im_file)
        im.verify()  # PIL verify
        shape = exif_size(im)  # image size
        shape = (shape[1], shape[0])  # hw
        assert (shape[0] > 9) & (shape[1] > 9), f"image size {shape} <10 pixels"
        assert im.format.lower() in IMG_FORMATS, f"Invalid image format {im.format}. {FORMATS_HELP_MSG}"
        if im.format.lower() in {"jpg", "jpeg"}:
            with open(im_file, "rb") as f:
                f.seek(-2, 2)
                if f.read() != b"\xff\xd9":  # corrupt JPEG
                    ImageOps.exif_transpose(Image.open(im_file)).save(im_file, "JPEG", subsampling=0, quality=100)
                    msg = f"{prefix}WARNING ⚠️ {im_file}: corrupt JPEG restored and saved"
        nf = 1
    except Exception as e:
        nc = 1
        msg = f"{prefix}WARNING ⚠️ {im_file}: ignoring corrupt image/label: {e}"
    return (im_file, cls), nf, nc, msg, shape
                
