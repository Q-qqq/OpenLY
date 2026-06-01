# OpenLY 分类任务不兼容问题 - 代码位置和修复指南

## 问题代码详细对照表

### 问题 1: 预测结果保存完全故障

**位置**: `APP/DeepLearning/base.py` - `save_pred_label()` 方法

**现有代码**:
```python
def save_pred_label(self, label_file, conf, cls, bboxes=None, segments=None, keypoints=None):
    if bboxes is None:  # ❌ 第 49 行：分类任务的 bboxes 为 None，导致直接返回
        return
    if not Path(label_file).parent.exists():
        Path(label_file).parent.mkdir(parents=True, exist_ok=True)
    if not self.dataset.use_classify:
        # 检测任务代码（可以执行）
        texts = []
        for i in range(len(bboxes)):
            line = (cls[i], *(bboxes[i].view(-1) if isinstance(bboxes[i], torch.Tensor) else bboxes[i].reshape(-1)))
            # ... 省略 ...
            texts.append(...)
        with open(label_file, "w") as f:
            f.writelines(text + "\n" for text in texts)
    else:  # ❌ 分类任务代码（永远无法执行，因为已经返回）
        with open(label_file, "w") as f:
            f.write(f"{conf},{cls}")
```

**问题原因**:
1. 第 49 行的检查 `if bboxes is None: return` 过早返回
2. 没有考虑到分类任务的 `bboxes` 必然为 `None` 的情况
3. 分类任务的保存代码永远无法执行

**正确的修复方案**:
```python
def save_pred_label(self, label_file, conf, cls, bboxes=None, segments=None, keypoints=None):
    # ✅ 修改：先检查是否分类任务，分类任务有特殊处理
    if self.dataset.use_classify:
        # 分类任务：保存 "conf,cls" 格式
        if not Path(label_file).parent.exists():
            Path(label_file).parent.mkdir(parents=True, exist_ok=True)
        # conf 和 cls 是标量，需要转换为 Python 类型
        conf_val = conf.item() if isinstance(conf, torch.Tensor) else float(conf)
        cls_val = int(cls.item()) if isinstance(cls, torch.Tensor) else int(cls)
        with open(label_file, "w") as f:
            f.write(f"{conf_val},{cls_val}")
        return
    
    # 检测/分割/姿态任务
    if bboxes is None:  # ✅ 现在只在非分类任务中检查
        return
    
    # 原有的检测/分割代码...
```

---

### 问题 2: 预测结果转换逻辑缺陷

**位置**: `APP/DeepLearning/yolo.py` - `results2labels()` 方法 (第 490-530 行)

**现有代码**:
```python
def results2labels(self, results, source):
    """将预测的结果转换为可显示的label"""
    predict_ims = []
    
    for i, result in enumerate(results):
        if i==0:
            PROGRESS_BAR.start("Infrence", "Start...", [0, len(source) if isinstance(source, (list,tuple)) else 0], True)
        
        boxes = result.boxes.xywhn if result.boxes is not None else None
        segments = result.masks.xyn if result.masks is not None else None
        keypoints = result.keypoints.xyn if result.keypoints is not None else None
        obbs = result.obb.xyxyxyxyn if result.obb is not None else None
        prob = result.probs.top1 if result.probs is not None else None  # ✓ 获取分类结果
        
        # ❌ 问题：这里的逻辑处理有缺陷
        if boxes is not None:
            conf = result.boxes.conf      # 数组: shape (n,)
            cls = result.boxes.cls        # 数组: shape (n,)
        elif obbs is not None:
            conf = result.obb.conf        # 数组: shape (n,)
            cls = result.obb.cls          # 数组: shape (n,)
        elif prob is not None:
            conf = result.probs.top1conf  # ❌ 标量: shape ()
            cls = prob                    # ❌ 标量: shape ()
        else:
            raise SyntaxError("置信度缺失")
        
        # ... keypoints 处理 ...
        
        # ❌ 调用 save_pred_label，但分类时 conf/cls 是标量，boxes=None
        self.save_pred_label(EXPERIMENT_SETTINGS.get_pred_path(result.path),
                            conf,        # 标量数据！
                            cls,         # 标量数据！
                            boxes,       # None (分类时)
                            segments or obbs,
                            keypoints)
        predict_ims.append(str(Path(result.path)))
        PROGRESS_BAR.setValue(i+1, f"{result.path}: {result.speed['inference']:.1f}ms")
        if PROGRESS_BAR.isStop():
            break
    PROGRESS_BAR.close()
    return predict_ims
```

**问题原因**:
- 分类模型的 `conf` 和 `cls` 是标量，其他模型是数组
- 直接传递给 `save_pred_label()` 会导致问题（配合问题 1）

**正确的修复方案**:
```python
def results2labels(self, results, source):
    """将预测的结果转换为可显示的label"""
    predict_ims = []
    
    for i, result in enumerate(results):
        if i==0:
            PROGRESS_BAR.start("Infrence", "Start...", [0, len(source) if isinstance(source, (list,tuple)) else 0], True)
        
        boxes = result.boxes.xywhn if result.boxes is not None else None
        segments = result.masks.xyn if result.masks is not None else None
        keypoints = result.keypoints.xyn if result.keypoints is not None else None
        obbs = result.obb.xyxyxyxyn if result.obb is not None else None
        prob = result.probs.top1 if result.probs is not None else None
        
        # ✅ 改进的逻辑
        if boxes is not None:
            conf = result.boxes.conf
            cls = result.boxes.cls
        elif obbs is not None:
            conf = result.obb.conf
            cls = result.obb.cls
        elif prob is not None:
            # ✅ 分类任务：保持为标量，因为 save_pred_label 现在可以处理
            conf = result.probs.top1conf  # 保持为标量
            cls = prob                    # 保持为标量
        else:
            raise SyntaxError("置信度缺失")
        
        # ... keypoints 处理 ...
        
        # ✅ 现在 save_pred_label 能处理分类任务
        self.save_pred_label(EXPERIMENT_SETTINGS.get_pred_path(result.path),
                            conf,
                            cls,
                            boxes,
                            segments or obbs,
                            keypoints)
        predict_ims.append(str(Path(result.path)))
        PROGRESS_BAR.setValue(i+1, f"{result.path}: {result.speed['inference']:.1f}ms")
        if PROGRESS_BAR.isStop():
            break
    PROGRESS_BAR.close()
    return predict_ims
```

---

### 问题 5: SAHI 切片推理不支持分类

**位置**: `APP/DeepLearning/yolo.py` - `sahiPredict()` 方法 (第 530-570 行)

**现有代码**:
```python
def sahiPredict(self, model, source, slice_w, slice_h, slice_overlap_w_r, slice_overlap_h_r, **kwargs):
    PROGRESS_BAR.start("Inference", "Start...", [0, len(source) if isinstance(source, (list,tuple)) else 0], True)
    predict_ims = []
    for i, img_p in enumerate(source):
        img = cv2_readimg(img_p)
        ori_h, ori_w = img.shape[:2]
        slices = get_sahi_slices(ori_w, ori_h, slice_w, slice_h, slice_overlap_w_r, slice_overlap_h_r)
        slice_results = []
        speed = 0
        for slice in slices:
            slice_img = img[slice[1]:slice[3], slice[0]:slice[2]]
            result = model.predict(slice_img, stream=False, predictor=None, **kwargs)[0]
            
            # ❌ 以下代码假设检测任务
            boxes = result.boxes.xywh if result.boxes is not None else None  # 分类时为 None
            segments = result.masks.xy if result.masks is not None else None   # 分类时为 None
            conf = result.boxes.conf  # ❌ AttributeError: 分类模型没有 boxes 属性
            cls = result.boxes.cls
            slice_results.append(SliceResults(boxes, segments, conf, cls, slice))
            speed += result.speed["inference"]
        results = SliceResults.concate(slice_results, ori_w, ori_h)
        # ...
```

**问题原因**:
- 分类模型没有 `boxes` 属性，只有 `probs`
- 第 548 行直接访问 `result.boxes.conf` 会抛出 `AttributeError`
- SliceResults 类不支持分类任务的数据格式

**正确的修复方案**:
```python
def sahiPredict(self, model, source, slice_w, slice_h, slice_overlap_w_r, slice_overlap_h_r, **kwargs):
    # ✅ 分类任务不应该使用 SAHI（切片推理）
    if self.dataset.use_classify:
        # 分类任务不支持切片，使用普通推理
        results = model.predict(source=source, stream=True, **kwargs)
        labels = self.results2labels(results, source)
        return labels
    
    PROGRESS_BAR.start("Inference", "Start...", [0, len(source) if isinstance(source, (list,tuple)) else 0], True)
    predict_ims = []
    for i, img_p in enumerate(source):
        img = cv2_readimg(img_p)
        ori_h, ori_w = img.shape[:2]
        slices = get_sahi_slices(ori_w, ori_h, slice_w, slice_h, slice_overlap_w_r, slice_overlap_h_r)
        slice_results = []
        speed = 0
        for slice in slices:
            slice_img = img[slice[1]:slice[3], slice[0]:slice[2]]
            result = model.predict(slice_img, stream=False, predictor=None, **kwargs)[0]
            
            # ✅ 现在只处理检测任务
            boxes = result.boxes.xywh if result.boxes is not None else None
            segments = result.masks.xy if result.masks is not None else None
            conf = result.boxes.conf
            cls = result.boxes.cls
            slice_results.append(SliceResults(boxes, segments, conf, cls, slice))
            speed += result.speed["inference"]
        results = SliceResults.concate(slice_results, ori_w, ori_h)
        # ...
```

---

### 问题 7: 切片参数不验证

**位置**: `APP/DeepLearning/yolo.py` - `train()` 方法 (第 425-445 行)

**现有代码**:
```python
@threaded
def train(self):
    try:
        LOGGER.training = True
        train_configs = self.configs.copy()
        train_configs["data"] = str(Path(PROJ_SETTINGS["name"]) / "data" / "dataset" / "dataset.yaml")
        
        # ... 模型加载 ...
        
        # ❌ 设置切片参数，没有检查任务类型
        slice = train_configs.pop("slice", False)
        slice_w = train_configs.pop("slice_w", max(256, train_configs["imgsz"]))
        slice_h = train_configs.pop("slice_h", max(256, train_configs["imgsz"]))
        slice_overlap_w_r = train_configs.pop("slice_overlap_w_r", 0.25)
        slice_overlap_h_r = train_configs.pop("slice_overlap_h_r", 0.25)
        bg_scale = train_configs.pop("bg_scale", 0.5)
        
        if slice:  # ❌ 分类任务可能进入这个分支
            if train_configs["resume"]:
                slice_data = yaml_load(self.slice_dataset)
                slice_sz = max(slice_data.get("slice_w", 256), slice_data.get("slice_h", 256))
                train_configs["imgsz"] = slice_sz
                train_configs["data"] = self.slice_dataset
            else:
                if self.sliceDataset(slice_w, slice_h, slice_overlap_w_r, slice_overlap_h_r, bg_scale):
                    train_configs["imgsz"] = max(slice_w, slice_h)
                    train_configs["data"] = self.slice_dataset
                else:
                    LOGGER.warning(self.parent(), "提示", "切分数据集失败，将默认不使用切分数据集")
                    train_configs["slice"] = False
```

**问题原因**:
- 没有检查任务类型，分类任务不需要切片
- 如果用户启用切片，会导致配置错误

**正确的修复方案**:
```python
@threaded
def train(self):
    try:
        LOGGER.training = True
        train_configs = self.configs.copy()
        train_configs["data"] = str(Path(PROJ_SETTINGS["name"]) / "data" / "dataset" / "dataset.yaml")
        
        # ... 模型加载 ...
        
        # ✅ 分类任务禁用切片
        task = train_configs.get("task", "detect")
        if task == "classify":
            train_configs["slice"] = False  # 强制禁用分类任务的切片
        
        # 设置切片参数
        slice = train_configs.pop("slice", False)
        slice_w = train_configs.pop("slice_w", max(256, train_configs["imgsz"]))
        slice_h = train_configs.pop("slice_h", max(256, train_configs["imgsz"]))
        slice_overlap_w_r = train_configs.pop("slice_overlap_w_r", 0.25)
        slice_overlap_h_r = train_configs.pop("slice_overlap_h_r", 0.25)
        bg_scale = train_configs.pop("bg_scale", 0.5)
        
        if slice:  # ✅ 现在分类任务不会进入这个分支
            # ... 切片逻辑 ...
```

---

## 完整修复清单

### 1️⃣ 修复 `save_pred_label()` (优先级：🔴 最高)

**文件**: `APP/DeepLearning/base.py`

**改动**:
- 移动分类检查到 `bboxes is None` 检查之前
- 处理标量的 conf 和 cls 数据

**代码行**: 49-68

---

### 2️⃣ 修复 `sahiPredict()` (优先级: 🟡 高)

**文件**: `APP/DeepLearning/yolo.py`

**改动**:
- 在函数开始检查任务类型
- 分类任务直接使用 `results2labels()` 而不是 SAHI

**代码行**: 530-570

---

### 3️⃣ 修复 `train()` 切片禁用 (优先级: 🟡 高)

**文件**: `APP/DeepLearning/yolo.py`

**改动**:
- 在模型加载后添加分类任务的切片禁用检查

**代码行**: 425-445

---

## 数据流示意

### 修复前（分类推理流程）

```
输入图像
  ↓
model.predict() 
  ↓
result.probs.top1 ✓    (分类结果)
result.probs.top1conf ✓ (置信度)
  ↓
results2labels()
  ├─ prob is not None
  ├─ conf = result.probs.top1conf (标量)
  ├─ cls = prob (标量)
  └─ boxes = None
  ↓
save_pred_label(conf, cls, boxes=None)
  ├─ if bboxes is None: return  ❌
  └─ 预测文件不保存 ❌
  ↓
getLabel() 
  └─ pred_path.exists() = False ❌
  └─ 标签无法加载 ❌
```

### 修复后（分类推理流程）

```
输入图像
  ↓
model.predict()
  ↓
result.probs.top1 ✓    (分类结果)
result.probs.top1conf ✓ (置信度)
  ↓
results2labels()
  ├─ prob is not None
  ├─ conf = result.probs.top1conf (标量)
  ├─ cls = prob (标量)
  └─ boxes = None
  ↓
save_pred_label(conf, cls, boxes=None)
  ├─ if self.dataset.use_classify: ✓
  │   ├─ conf_val = conf.item()
  │   ├─ cls_val = int(cls.item())
  │   └─ write(f"{conf_val},{cls_val}") ✓
  └─ 预测文件保存成功 ✓
  ↓
getLabel()
  └─ pred_path.exists() = True ✓
  └─ pred_label["cls"] = int(cls)
  └─ pred_label["conf"] = float(conf) ✓
  └─ 标签加载成功 ✓
```

---

## 测试验证检查清单

- [ ] 检测任务推理仍然正常工作
- [ ] 分类任务推理能保存预测文件
- [ ] 分类任务能加载预测标签进行对比
- [ ] 分割任务推理正常
- [ ] 姿态任务推理正常
- [ ] 启用 SAHI 的检测任务正常
- [ ] 分类任务无法启用 SAHI 切片（被禁用）
- [ ] 分类任务的训练不受切片参数影响

