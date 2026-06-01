# OpenLY 分类任务不兼容问题 - 快速参考

## 📋 问题概览

| # | 问题标题 | 文件 | 行号 | 严重性 | 状态 |
|---|---------|------|------|--------|------|
| 1 | 预测结果保存完全故障 | `APP/DeepLearning/base.py` | 49 | 🔴 严重 | 需要修复 |
| 2 | 预测结果转换逻辑缺陷 | `APP/DeepLearning/yolo.py` | 504-505 | 🔴 严重 | 需要修复 |
| 3.1 | 标签获取格式不兼容 | `APP/Data/datasets.py` | 128-143 | 🟡 中等 | 已有处理 |
| 3.2 | 数据添加目录结构不兼容 | `APP/Data/datasets.py` | 485-487 | 🟡 中等 | 已有处理 |
| 3.3 | 数据验证函数不兼容 | `APP/Data/datasets.py` | 377 | 🟡 中等 | 已有处理 |
| 4 | 推理结果类型不匹配 | `APP/DeepLearning/yolo.py` | 504-505 | 🟡 中等 | 需要修复 |
| 5 | SAHI 不支持分类 | `APP/DeepLearning/yolo.py` | 548 | 🟡 中等 | 需要修复 |
| 6 | 标签读写格式不兼容 | `APP/Data/datasets.py` | 320-350 | 🟡 中等 | 已有处理 |
| 7 | 切片参数不验证 | `APP/DeepLearning/yolo.py` | 425-445 | 🔵 低 | 需要修复 |

---

## 🔥 严重问题详情

### 问题 1: 预测结果保存完全故障

```
文件: APP/DeepLearning/base.py
行号: 49
函数: save_pred_label()

当前代码:
    if bboxes is None:
        return  # ❌ 分类任务 bboxes 为 None，导致直接返回

分类任务的预期代码（第 60-62 行）永远无法执行:
    else:
        with open(label_file, "w") as f:
            f.write(f"{conf},{cls}")
```

**影响**: 分类推理结果无法保存到文件

---

### 问题 2: 预测结果转换逻辑缺陷

```
文件: APP/DeepLearning/yolo.py
行号: 504-530
函数: results2labels()

分类任务的数据:
  conf = result.probs.top1conf  (标量值，不是数组！)
  cls = prob                    (标量值，不是数组！)
  boxes = None

传入 save_pred_label():
  save_pred_label(..., conf, cls, boxes=None)
  
问题 1 会导致函数返回，预测结果不保存
```

**影响**: 分类推理结果无法被保存和加载

---

## 🟡 中等问题详情

### 问题 5: SAHI 切片推理不支持分类

```
文件: APP/DeepLearning/yolo.py
行号: 548
函数: sahiPredict()

当前代码:
    conf = result.boxes.conf  # ❌ 分类模型没有 boxes 属性
    
分类模型有:
    result.probs.top1         (类别索引)
    result.probs.top1conf     (置信度)
    
不有:
    result.boxes              (❌ AttributeError)
    result.masks              (❌ AttributeError)
```

**影响**: 如果启用 SAHI 切片，分类推理会崩溃

---

### 问题 7: 切片参数不验证

```
文件: APP/DeepLearning/yolo.py
行号: 425-445
函数: train()

当前代码:
    if slice:
        # 切片设置...
        
分类任务不应该使用切片，但代码没有检查 task 类型

结果: 分类任务可能被错误地配置为使用 SAHI 切片
```

**影响**: 用户体验不佳，可能导致问题 5 的崩溃

---

## 📊 文件关系图

```
推理流程:
┌─────────────────────────────┐
│  APP/Ops/run.py             │ (预测按钮)
│  predict_clicked()          │
└──────────┬──────────────────┘
           ↓
┌─────────────────────────────┐
│  APP/DeepLearning/yolo.py   │
│  predict()                  │
│  sahiPredict() / results... │ ⚠️ 问题 5, 7
└──────────┬──────────────────┘
           ↓
┌─────────────────────────────┐
│  APP/DeepLearning/yolo.py   │
│  results2labels()           │ ⚠️ 问题 2
└──────────┬──────────────────┘
           ↓
┌─────────────────────────────┐
│  APP/DeepLearning/base.py   │
│  save_pred_label()          │ ⚠️ 问题 1
└──────────┬──────────────────┘
           ↓
    预测文件保存 (或失败)
           ↓
┌─────────────────────────────┐
│  APP/Data/datasets.py       │
│  getLabel()                 │ ⚠️ 问题 6
└─────────────────────────────┘
           ↓
    标签加载 (或失败)
```

---

## 🔧 修复优先级

### 第 1 优先级 (立即修复) 🔴

**问题 1 + 2**: 修复 `save_pred_label()` 支持分类任务

```python
# 在 APP/DeepLearning/base.py 的 save_pred_label() 方法中：

def save_pred_label(self, label_file, conf, cls, bboxes=None, segments=None, keypoints=None):
    # ✅ 修改：分类任务优先处理
    if self.dataset.use_classify:
        if not Path(label_file).parent.exists():
            Path(label_file).parent.mkdir(parents=True, exist_ok=True)
        conf_val = conf.item() if isinstance(conf, torch.Tensor) else float(conf)
        cls_val = int(cls.item()) if isinstance(cls, torch.Tensor) else int(cls)
        with open(label_file, "w") as f:
            f.write(f"{conf_val},{cls_val}")
        return
    
    # 其他任务的现有代码...
    if bboxes is None:
        return
    # ... 检测/分割/姿态代码
```

**工作量**: 30 分钟

---

### 第 2 优先级 (本周修复) 🟡

**问题 5**: 禁用分类的 SAHI 推理

```python
# 在 APP/DeepLearning/yolo.py 的 sahiPredict() 方法开始处：

def sahiPredict(self, model, source, slice_w, slice_h, slice_overlap_w_r, slice_overlap_h_r, **kwargs):
    # ✅ 添加分类检查
    if self.dataset.use_classify:
        results = model.predict(source=source, stream=True, **kwargs)
        return self.results2labels(results, source)
    
    # 原有的检测任务 SAHI 代码...
```

**工作量**: 20 分钟

---

**问题 7**: 禁用分类的切片配置

```python
# 在 APP/DeepLearning/yolo.py 的 train() 方法中：

# 在模型加载后添加：
task = train_configs.get("task", "detect")
if task == "classify":
    train_configs.pop("slice", None)  # 禁用切片
```

**工作量**: 15 分钟

---

## 📝 测试场景

### 场景 1: 分类任务推理

```
步骤:
1. 创建分类任务项目
2. 训练分类模型
3. 在标签工具中打开图像
4. 点击 [预测] 按钮
5. 观察预测结果是否显示

预期结果:
✓ 预测标签文件被创建
✓ 标签工具显示预测结果
✓ 置信度和类别显示正确
```

### 场景 2: 检测任务推理（验证未破坏）

```
步骤:
1. 创建检测任务项目
2. 训练检测模型
3. 点击 [预测] 按钮

预期结果:
✓ 预测框显示正确
✓ 置信度显示正确
✓ 功能完全不受影响
```

### 场景 3: 分类任务启用 SAHI

```
步骤:
1. 创建分类任务项目
2. 在训练配置中启用 SAHI 切片
3. 尝试训练或推理

预期结果:
✓ SAHI 被自动禁用（对分类任务）
✓ 使用普通推理
✓ 没有错误信息
```

---

## 🎯 核心修复代码片段

### base.py 修复 (49 行附近)

```python
def save_pred_label(self, label_file, conf, cls, bboxes=None, segments=None, keypoints=None):
    if not Path(label_file).parent.exists():
        Path(label_file).parent.mkdir(parents=True, exist_ok=True)
    
    # ✅ 分类任务优先处理
    if self.dataset.use_classify:
        conf_val = conf.item() if isinstance(conf, torch.Tensor) else float(conf)
        cls_val = int(cls.item()) if isinstance(cls, torch.Tensor) else int(cls)
        with open(label_file, "w") as f:
            f.write(f"{conf_val},{cls_val}")
        return
    
    # ✅ 检测/分割任务
    if bboxes is None:
        return
    
    # ... 原有代码继续
```

---

## 📞 相关文件列表

### 核心问题文件

| 文件 | 问题数 | 优先级 |
|------|--------|--------|
| `APP/DeepLearning/base.py` | 1 | 🔴 严重 |
| `APP/DeepLearning/yolo.py` | 4 | 🔴 严重 + 🟡 中等 |
| `APP/Data/datasets.py` | 4 | 🟡 中等 (已有处理) |

### 相关测试文件

| 文件 | 用途 |
|------|------|
| `APP/Make/trainM.py` | 分类任务 UI |
| `APP/Label/labels.py` | 标签显示 |
| `APP/Ops/run.py` | 运行管理 |

---

## 📚 参考资源

### Ultralytics YOLO 分类结果结构

```python
# 检测任务结果
result.boxes        # <Boxes object>
result.boxes.conf   # torch.Tensor shape=(n,)
result.boxes.cls    # torch.Tensor shape=(n,)

# 分类任务结果
result.probs        # <Probs object>
result.probs.top1   # int (类别索引)
result.probs.top1conf  # float (置信度)
```

### 预测文件格式

```
# 检测任务 (txt 格式)
class_id x y w h confidence
class_id x y w h confidence

# 分类任务 (txt 格式)
confidence,class_id
```

---

## ✅ 修复验证清单

修复前:
- [ ] 复现问题 1: 分类推理无法保存结果
- [ ] 复现问题 5: SAHI 分类推理崩溃
- [ ] 复现问题 7: 分类被错误配置为 SAHI

修复后:
- [ ] 分类推理结果保存成功
- [ ] 预测标签文件包含正确格式
- [ ] 标签工具可以加载预测结果
- [ ] 检测任务不受影响
- [ ] SAHI 检测任务正常工作
- [ ] 分类任务无法启用 SAHI

---

## 📈 预期影响

| 修复 | 影响范围 | 风险 |
|------|---------|------|
| 问题 1+2 | 分类任务推理 | 低 (隔离改动) |
| 问题 5 | 分类 SAHI 推理 | 低 (添加检查) |
| 问题 7 | 分类训练配置 | 低 (强制禁用) |

**总体风险**: 🟢 低 - 所有改动都很隔离，不会影响检测任务

